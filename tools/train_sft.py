"""Full-parameter SFT of GameScaling-0.8B-S3 on the SEMA data (step 4; Q52, Q53, Q61, Q62, Q76).

    # GPU node (do not run without an approved budget):
    torchrun --nproc_per_node 8 tools/train_sft.py --config configs/sft/v1_msg.json
    torchrun --nproc_per_node 8 tools/train_sft.py --config configs/sft/v1_nomsg.json      # paired checkpoint
    # Mac smoke test (scripts/04_sft_smoke.command wraps it):
    python tools/train_sft.py --config configs/sft/smoke_mac.json

Samples come from tools/build_sft.py (results/sft/<v>/{msg,nomsg}.jsonl) and are rendered with tools/sema_format.py
through the checkpoint's own chat template, exactly as tools/eval_sema.py sends them at test time:

  - one sample = system + 5 past turns (occluded frame, text block, assistant turn with only its <msg>) + current
    user turn + target assistant turn; frames resized to 853x480 (sema_format.IMAGE_HEIGHT)
  - loss only on the target assistant turn; per-token weight w_msg on the "<think>..</think>\\n\\n" part and
    w_action on "<|action_start|>..<|action_end|><|im_end|>" (idle-audit weights, Q68/Q73); loss = sum(w * ce) /
    number of target tokens, so a down-weighted step counts less instead of being renormalised
  - action mask (Q39/Q40): on every position from the token after "</think>" through "<|action_end|>" the softmax
    runs only over the tokens tools/action_grammar.py allows there (W/A/D groups, mouse "0 0 0"), the same mask the
    sampler applies at inference; the target token must be allowed (checked)
  - samples are repeated by their `repeat` field (key frames + response frames ~15%, Q51) and shuffled with the seed
  - only the last (target + 1) positions get logits (logits_to_keep), so the 150k-vocab head stays small
The msg and no-msg runs differ only in `data` and `output_dir` (Q62).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sema_format as sf  # noqa: E402
from action_grammar import THINK_END, ActionGrammar  # noqa: E402

ASSISTANT_TAG = "<|im_start|>assistant\n"
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"

DEFAULTS = {
    "model": None, "data": None, "output_dir": None, "seed": 0,
    "epochs": 2, "max_steps": -1, "lr": 1e-5, "warmup_ratio": 0.03, "weight_decay": 0.0, "lr_scheduler": "cosine",
    "per_device_batch": 1, "grad_accum": 8, "max_grad_norm": 1.0,
    "dtype": "bfloat16",             # weights dtype when not using mixed precision (Mac); GPU: "float32" + bf16 autocast
    "bf16_autocast": False, "gradient_checkpointing": True, "freeze_vision": False,
    "freeze_embeddings": False,      # freeze the (tied) token embedding / lm_head: ~250M params of grads + optimizer
                                     # state, which a 24 GB Mac cannot hold next to fp32 weights
    "action_mask": True, "image_height": sf.IMAGE_HEIGHT, "crop_viewport": False,
    "repeat_mode": "expand",         # "expand": duplicate rows by repeat; "weight": single pass with loss weight
    "loss_norm": "all",              # "all": divide by all target tokens; "active": divide by decision tokens only
    "cot_weight": None,              # Step 2: weight multiplier for spatial CoT tokens in <think> (e.g. 0.5); None=w_msg
    "max_samples": None, "only_keys": False,
    "save_steps": 2000, "logging_steps": 10, "num_workers": 2, "report_to": "none",
    "cudnn_sdp": False,              # cuDNN SDPA rebuilds its plan for every new sequence length (~10x slower steps)
    # held-out split + sliced decision metrics (tools/sft_eval.py); all off by default
    "levels": None,                  # train/eval only on these levels
    "heldout_per_level": 0,          # most recent episodes per level kept out of training (with their mirror copies)
    "eval_steps": 0,                 # 0 = no sliced eval
    "eval_heldout_per_slice": 48, "eval_train_per_slice": 24, "eval_max_new_tokens": 48,
    "optim": "adamw_torch",          # "adafactor" keeps no fp32 first moment: fits fp32 weights on a 24 GB Mac
    "eval_seed": None,               # seed for picking the eval sets (default: `seed`); fix it to compare seeds
    "eval_data": None,               # rows the eval sets are picked from (default: `data`); fix it to compare
                                     # runs whose builds flag slices differently (e.g. transition under --air-idle-weight)
}


def load_config(path: str | None, overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for k in ("model", "data", "output_dir"):
        if not cfg.get(k):
            raise SystemExit(f"config needs `{k}`")
    if str(cfg["model"]).startswith("@"):                          # "@model_dir.txt": path stored by the scripts
        cfg["model"] = (ROOT / cfg["model"][1:]).read_text().strip()
    return cfg


def read_rows(path: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    """(training rows, held-out rows) after the `levels` filter and the per-level episode hold-out."""
    import sft_eval
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return sft_eval.split_rows(rows, cfg.get("levels"), int(cfg.get("heldout_per_level") or 0))


def read_samples(path: Path, cfg: dict, rows: list[dict] | None = None) -> list[dict]:
    if rows is None:
        rows = read_rows(path, cfg)[0]
    if cfg.get("only_keys"):
        rows = [r for r in rows if r["key"] or r["response"]] + [r for r in rows if not (r["key"] or r["response"])]
    if cfg.get("max_samples"):
        rows = rows[: int(cfg["max_samples"])]
    mode = cfg.get("repeat_mode", "expand")
    if mode == "weight":
        reps = [max(1.0, float(r.get("repeat", 1))) for r in rows]
        mean_rep = (sum(reps) / len(reps)) if reps else 1.0
        out = [dict(r, sample_w=rep / mean_rep) for r, rep in zip(rows, reps)]
    elif mode == "expand":
        out = []
        for r in rows:
            out += [r] * int(r.get("repeat", 1))
    else:
        raise ValueError(f"unknown repeat_mode: {mode!r}")
    random.Random(cfg["seed"]).shuffle(out)
    return out


# ------------------------------------------------------------------ rendering + labels

def load_image(path: str, height: int, mirror: bool = False, crop: bool = False):
    from PIL import Image
    im = Image.open(ROOT / path).convert("RGB")
    return sf.preprocess_image(im, height=height, crop=crop, mirror=mirror)


def chat(sample: dict, height: int, crop: bool = False) -> list[dict]:
    msgs, target = sf.to_chat(sample)
    use_crop = bool(crop or sample.get("crop"))
    use_mirror = bool(sample.get("mirror"))
    for m in msgs:
        if isinstance(m["content"], list):
            for p in m["content"]:
                if p["type"] == "image":
                    p["image"] = load_image(p["image"], height, use_mirror, use_crop)
    return msgs + [{"role": "assistant", "content": target}]


def find_last(seq: list[int], sub: list[int]) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


class Labeller:
    """Token-level weights and action-mask candidates for one rendered sample.

    The action tags are plain text in GameScaling-0.8B-S3 (several tokens each, no single-token id), so segments
    are located by character offsets in the decoded target, not by token ids."""

    def __init__(self, tokenizer, action_mask: bool):
        self.tok = tokenizer
        self.tag = tokenizer.encode(ASSISTANT_TAG, add_special_tokens=False)
        self.grammar = None
        if action_mask:
            strings = [tokenizer.decode([i], skip_special_tokens=False) for i in range(len(tokenizer))]
            self.grammar = ActionGrammar(strings, ("W", "A", "D"))
            if self.grammar.missing_chars:
                raise SystemExit(f"action mask impossible: missing single-char tokens {self.grammar.missing_chars}")

    def __call__(self, ids: list[int], target: str, w_msg: float, w_action: float,
                 w_cot: float | None = None) -> dict:
        start = find_last(ids, self.tag)
        if start < 0:
            raise ValueError("assistant tag not found")
        t0 = start + len(self.tag)
        tgt = ids[t0:]
        # pref[j] = length of the decoded text of tgt[:j]
        pref = [len(self.tok.decode(tgt[:j], skip_special_tokens=False)) for j in range(len(tgt) + 1)]
        text = self.tok.decode(tgt, skip_special_tokens=False)
        if not text.startswith(target):
            raise ValueError(f"target mismatch: rendered {text[:120]!r} vs expected {target[:120]!r}")
        a_char = text.find(ACTION_START)
        e_char = text.find(ACTION_END, a_char)
        if a_char < 0 or e_char < 0:
            raise ValueError("no action tags in target")
        e_end = e_char + len(ACTION_END)
        a = next(j for j in range(len(tgt)) if pref[j + 1] > a_char)        # token holding the first tag char
        th_open = text.find("<think>")
        th_end_open = (th_open + len("<think>")) if th_open >= 0 else 0
        te = text.rfind(THINK_END, 0, a_char)
        if w_cot is None:
            weights = [w_msg] * a + [w_action] * (len(tgt) - a)
        else:
            m0 = text.find("<msg>", 0, a_char)
            m1_end = text.find("</msg>", m0, a_char) if m0 >= 0 else -1
            m1 = (m1_end + len("</msg>")) if m1_end >= 0 else -1
            # Keep </think> closing token at full max(w_cot, w_action) so CoT always closes cleanly.
            weights = [
                (w_msg if (m0 >= 0 and m1 > m0 and pref[j] < m1 and pref[j + 1] > m0)
                 else (max(w_cot, w_action) if (te >= 0 and pref[j + 1] > te) else w_cot))
                for j in range(a)
            ] + [w_action] * (len(tgt) - a)
        semi = text.find(";", a_char, e_char)
        slots_start = (semi + 1) if semi >= 0 else (a_char + len(ACTION_START))
        # Decision tokens: inside <think>...</think> (msg vs silent) or inside the 6 key slots (after "0 0 0 ;").
        active = [((te > th_end_open and pref[j] < te and pref[j + 1] > th_end_open)
                   or (pref[j] < e_char and pref[j + 1] > slots_start))
                  for j in range(len(tgt))]
        allowed: list[list[int] | None] = [None] * len(tgt)
        if self.grammar is not None:
            te_end = te + len(THINK_END) if te >= 0 else 0
            for j in range(len(tgt)):
                if pref[j] < te_end:
                    continue                                    # still inside the reasoning (unconstrained)
                if pref[j] >= e_end:
                    break                                       # <|im_end|> and after
                tail = text[te_end:pref[j]]
                cand = self.grammar.allowed(tail)
                if tgt[j] not in cand:
                    raise ValueError(f"target token {self.tok.decode([tgt[j]])!r} not allowed after {tail!r}")
                allowed[j] = cand
        return {"t0": t0, "weights": weights, "allowed": allowed, "active": active}


class SFTDataset:
    def __init__(self, samples: list[dict], processor, labeller: Labeller, height: int, crop: bool = False,
                 cot_weight: float | None = None):
        self.samples, self.proc, self.lab, self.h, self.crop = samples, processor, labeller, height, crop
        self.cot_weight = cot_weight

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch
        s = self.samples[i]
        msgs = chat(s, self.h, self.crop)
        enc = self.proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                            add_generation_prompt=False)
        ids = enc["input_ids"][0].tolist()
        wa = float(s["w_action"])
        w_cot = (max(wa, 1.0 if s.get("key") else 0.0) * float(self.cot_weight)) \
            if (self.cot_weight is not None and s.get("cot")) else None
        lab = self.lab(ids, msgs[-1]["content"], float(s["w_msg"]), wa, w_cot=w_cot)
        n_t = len(ids) - lab["t0"]
        item = {k: v for k, v in enc.items()}
        item["target_ids"] = torch.tensor(ids[lab["t0"]:])
        item["target_w"] = torch.tensor(lab["weights"], dtype=torch.float32)
        cand = lab["allowed"]
        width = max([len(c) for c in cand if c] or [1])
        mask_ids = torch.full((n_t, width), -1, dtype=torch.long)
        for j, c in enumerate(cand):
            if c:
                mask_ids[j, :len(c)] = torch.tensor(c)
        item["mask_ids"] = mask_ids
        item["active_mask"] = torch.tensor(lab["active"], dtype=torch.bool)
        item["t0"] = torch.tensor(lab["t0"], dtype=torch.long)
        item["sample_w"] = torch.tensor(float(s.get("sample_w", 1.0)), dtype=torch.float32)
        return item


def make_collate(pad_id: int = 0):
    """Right-pad sequence tensors for batch_size > 1 (bit-exact with bs=1 on Qwen3.5-VL GatedDeltaNet + MRoPE)."""
    def _collate(batch: list[dict]) -> dict:
        import torch
        if len(batch) == 1:
            return batch[0]
        b = len(batch)
        max_len = max(x["input_ids"].shape[1] for x in batch)

        def rpad(t, val):
            p = max_len - t.shape[1]
            return torch.nn.functional.pad(t, (0, p), value=val) if p else t

        out = {
            "input_ids": torch.cat([rpad(x["input_ids"], pad_id) for x in batch], dim=0),
            "attention_mask": torch.cat([rpad(x["attention_mask"], 0) for x in batch], dim=0),
        }
        if "mm_token_type_ids" in batch[0]:
            out["mm_token_type_ids"] = torch.cat([rpad(x["mm_token_type_ids"], 0) for x in batch], dim=0)
        if any("pixel_values" in x for x in batch):
            out["pixel_values"] = torch.cat([x["pixel_values"] for x in batch if "pixel_values" in x], dim=0)
        if any("image_grid_thw" in x for x in batch):
            out["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in batch if "image_grid_thw" in x], dim=0)

        max_t = max(x["target_ids"].numel() for x in batch)
        max_w = max(x["mask_ids"].shape[1] for x in batch)
        tgt_ids = torch.zeros((b, max_t), dtype=torch.long)
        tgt_w = torch.zeros((b, max_t), dtype=torch.float32)
        mask_ids = torch.full((b, max_t, max_w), -1, dtype=torch.long)
        active_mask = torch.zeros((b, max_t), dtype=torch.bool)
        has_active = all("active_mask" in x for x in batch)
        tgt_len = torch.zeros(b, dtype=torch.long)
        t0 = torch.zeros(b, dtype=torch.long)
        sample_w = torch.ones(b, dtype=torch.float32)
        for i, x in enumerate(batch):
            n = x["target_ids"].numel()
            w = x["mask_ids"].shape[1]
            tgt_ids[i, :n] = x["target_ids"]
            tgt_w[i, :n] = x["target_w"]
            mask_ids[i, :n, :w] = x["mask_ids"]
            if has_active:
                active_mask[i, :n] = x["active_mask"]
            tgt_len[i] = n
            t0[i] = x["t0"] if "t0" in x else (x["input_ids"].shape[1] - n)
            if "sample_w" in x:
                sample_w[i] = x["sample_w"]
        out.update(target_ids=tgt_ids, target_w=tgt_w, mask_ids=mask_ids, target_len=tgt_len, t0=t0, sample_w=sample_w)
        if has_active:
            out["active_mask"] = active_mask
        return out
    return _collate


collate = make_collate(0)


def weighted_loss(logits, target_ids, target_w, mask_ids, loss_norm: str = "all", active_mask=None):
    """logits: (n_t, V) predicting target_ids (n_t,). Masked rows use log-softmax over their allowed ids only.
    loss_norm='active' divides only by true decision positions (inside <think>...</think> or the 6 key slots;
    falls back to unmasked or multi-candidate positions when active_mask is not supplied)."""
    import torch
    logits = logits.float()
    lse_full = torch.logsumexp(logits, dim=-1)
    picked = logits.gather(1, target_ids[:, None])[:, 0]
    has = mask_ids[:, 0] >= 0
    lse = lse_full
    if has.any():
        idx = mask_ids.clamp(min=0)
        sub = logits.gather(1, idx).masked_fill(mask_ids < 0, float("-inf"))
        lse = torch.where(has, torch.logsumexp(sub, dim=-1), lse_full)
    ce = lse - picked
    if loss_norm == "active":
        if active_mask is not None:
            denom = active_mask.sum().clamp(min=1)
        else:
            multi = (mask_ids[:, 1] >= 0) if mask_ids.shape[1] > 1 else torch.zeros_like(has)
            denom = ((~has) | multi).sum().clamp(min=1)
    elif loss_norm == "all":
        denom = max(1, target_ids.numel())
    else:
        raise ValueError(f"unknown loss_norm: {loss_norm!r}")
    return (target_w * ce).sum() / denom, ce


def setup_backends(cfg: dict) -> None:
    """CUDA attention backend. cuDNN SDPA builds a new execution plan for every unseen sequence length (CPU-bound,
    ~2.6 s per new length on H100 vs ~0.27 s per sample once built); our lengths vary sample to sample, so use
    PyTorch's flash / mem-efficient SDPA kernels instead (measured 2026-12-04, logs in _local_ops/logs/)."""
    import torch
    if torch.cuda.is_available() and not cfg.get("cudnn_sdp", False):
        torch.backends.cuda.enable_cudnn_sdp(False)


META_KEYS = ("target_ids", "target_w", "mask_ids", "active_mask", "t0", "target_len", "sample_w")


def model_forward(model, item: dict):
    """Logits for the target positions only (single-sample dict)."""
    target_ids = item["target_ids"]
    n_t = target_ids.numel()
    inputs = {k: v for k, v in item.items() if k not in META_KEYS}
    out = model(**inputs, logits_to_keep=n_t + 1, use_cache=False)
    return out.logits[0, :-1]                                       # positions predicting the n_t target tokens


def batch_loss(model, inputs: dict, loss_norm: str = "all"):
    """Forward + weighted loss for batch size 1 or >1 (right-padded)."""
    if inputs["target_ids"].dim() == 1:
        logits = model_forward(model, inputs)
        loss, _ = weighted_loss(logits, inputs["target_ids"], inputs["target_w"], inputs["mask_ids"],
                                loss_norm=loss_norm, active_mask=inputs.get("active_mask"))
        sw = inputs.get("sample_w")
        return loss * sw if sw is not None else loss
    b, max_len = inputs["input_ids"].shape
    t0 = inputs["t0"]
    tlen = inputs["target_len"]
    keep_from = max(0, int(t0.min().item()) - 1)
    keep = max_len - keep_from
    model_in = {k: v for k, v in inputs.items() if k not in META_KEYS}
    logits = model(**model_in, logits_to_keep=keep, use_cache=False).logits
    am_all = inputs.get("active_mask")
    total = None
    for i in range(b):
        n = int(tlen[i].item())
        off = int(t0[i].item()) - 1 - keep_from
        am_i = am_all[i, :n] if am_all is not None else None
        l_i, _ = weighted_loss(logits[i, off:off + n], inputs["target_ids"][i, :n], inputs["target_w"][i, :n],
                               inputs["mask_ids"][i, :n], loss_norm=loss_norm, active_mask=am_i)
        l_i = l_i * inputs["sample_w"][i]
        total = l_i if total is None else (total + l_i)
    return total / b


# ------------------------------------------------------------------ training

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--output_dir")
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--max_samples", type=int)
    ap.add_argument("--check", action="store_true", help="render + label every sample, no model forward")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {"model": a.model, "data": a.data, "output_dir": a.output_dir,
                                 "max_steps": a.max_steps, "max_samples": a.max_samples})

    import torch
    from transformers import (AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments,
                              set_seed)
    set_seed(cfg["seed"])
    setup_backends(cfg)
    processor = AutoProcessor.from_pretrained(cfg["model"])
    labeller = Labeller(processor.tokenizer, cfg["action_mask"])
    train_rows, heldout_rows = read_rows(ROOT / cfg["data"], cfg)
    samples = read_samples(ROOT / cfg["data"], cfg, train_rows)
    print(json.dumps({"train_rows": len(train_rows), "train_expanded": len(samples), "heldout_rows": len(heldout_rows),
                      "heldout_episodes": sorted({r["episode"] for r in heldout_rows})}), flush=True)
    ds = SFTDataset(samples, processor, labeller, cfg["image_height"], crop=bool(cfg.get("crop_viewport")),
                    cot_weight=cfg.get("cot_weight"))
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "sema_sft_config.json").write_text(json.dumps(cfg, indent=1))
    if a.check:
        t = time.time()
        lens = []
        for i in range(len(ds)):
            lens.append(int(ds[i]["input_ids"].shape[1]))
        print(json.dumps({"checked": len(ds), "seconds": round(time.time() - t, 1), "tokens_max": max(lens),
                          "tokens_mean": round(sum(lens) / len(lens))}))
        return 0

    dtype = getattr(torch, cfg["dtype"])
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], dtype=dtype)
    if cfg["freeze_vision"]:
        for n, p in model.named_parameters():
            if "visual" in n:
                p.requires_grad_(False)
    if cfg.get("freeze_embeddings"):
        model.get_input_embeddings().weight.requires_grad_(False)
        model.get_output_embeddings().weight.requires_grad_(False)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    loss_norm = cfg.get("loss_norm", "all")
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0

    class SemaTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = batch_loss(model, inputs, loss_norm=loss_norm)
            return (loss, None) if return_outputs else loss

    args = TrainingArguments(
        output_dir=str(out), seed=cfg["seed"], optim=cfg["optim"], num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        learning_rate=cfg["lr"], warmup_steps=float(cfg["warmup_ratio"]), weight_decay=cfg["weight_decay"],
        lr_scheduler_type=cfg["lr_scheduler"], per_device_train_batch_size=int(cfg["per_device_batch"]),
        gradient_accumulation_steps=cfg["grad_accum"], max_grad_norm=cfg["max_grad_norm"],
        bf16=bool(cfg["bf16_autocast"]), logging_steps=cfg["logging_steps"], save_steps=cfg["save_steps"],
        save_total_limit=2, dataloader_num_workers=cfg["num_workers"], remove_unused_columns=False,
        report_to=cfg["report_to"], gradient_checkpointing=False, dataloader_pin_memory=False,
        disable_tqdm=False,
    )
    callbacks = []
    if cfg["eval_steps"]:
        import sft_eval
        ev_train, ev_held = (read_rows(ROOT / cfg["eval_data"], cfg) if cfg.get("eval_data")
                             else (train_rows, heldout_rows))
        es = cfg["seed"] if cfg.get("eval_seed") is None else int(cfg["eval_seed"])
        eval_sets = {"train": sft_eval.pick_eval(ev_train, cfg["eval_train_per_slice"], es)}
        if ev_held:
            eval_sets["heldout"] = sft_eval.pick_eval(ev_held, cfg["eval_heldout_per_slice"], es)
        print(json.dumps({"eval_rows": {k: len(v) for k, v in eval_sets.items()}}), flush=True)
        callbacks.append(sft_eval.make_callback(eval_sets, SFTDataset, processor, labeller, cfg["image_height"], out,
                                                cfg["eval_steps"], cfg["eval_max_new_tokens"],
                                                crop=bool(cfg.get("crop_viewport"))))
    trainer = SemaTrainer(model=model, args=args, train_dataset=ds, data_collator=make_collate(pad_id),
                          callbacks=callbacks)
    # our loss is already a per-sample mean: let Trainer divide by the accumulation steps, never rescale by tokens
    trainer.model_accepts_loss_kwargs = False
    trainer.loss_is_scaled_for_ga = False
    trainer.train(resume_from_checkpoint=cfg.get("resume"))
    for cb in callbacks:
        cb.final(trainer.model, trainer.state)
    final = out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"saved {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
