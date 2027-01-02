"""Full-parameter SFT of GameScaling-0.8B-S3 on SEMA v3.1 data (docs/ARCHITECTURE_V3.md §4.2, §5.4).

Supports BOTH:
  - **v3.1 trajectory chunks (`M=16` steps/chunk, `history=1`)**:
    Each user turn carries uniform `[Global_t (448x320), Ego_t (256x256)]` dual-scale images (204 visual
    tokens/turn -> 4 images / 408 visual tokens per step). A chunk is what is stored, shuffled and normalised over;
    in the model every step is a sequence of its own: system prompt, turn k-1, turn k. That is the context the policy
    gets when it plays. One long sequence cannot give it: 18 of the 24 layers of Qwen3.5-0.8B are linear attention,
    whose recurrent and convolution states carry every earlier turn along, and no attention mask reaches them.
    One forward pass (a batch of `M` right-padded windows) supervises all `M` steps with:
      * Native `CCG-10` 2-branch token trie masks (`tools/ccg10.py`), zero regex overhead.
      * `L0-L3` `<msg>` loss weighting (`msg_tier_weights`) and silent-negative weighting.
      * Paired baseline modes (`sema`, `no_comm`, `equal_compute_no_comm`).
  - **Legacy single-step SFT** (backwards-compatible with existing configs and `tests/test_sft_eval.py`).

    torchrun --nproc_per_node 8 tools/train_sft.py --config <config with model, data, output_dir> [--baseline-mode no_comm]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import pack_sft as ps  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
from action_grammar import THINK_END, ActionGrammar  # noqa: E402

ASSISTANT_TAG = "<|im_start|>assistant\n"
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
GLOBAL_SIZE = (448, 320)
EGO_SIZE = (256, 256)

DEFAULT_MSG_TIER_WEIGHTS: dict[str, float] = {
    "L0": 1.0,
    "L1": 1.0,
    "L2": 1.0,
    "L3": 1.0,
}

DEFAULTS = {
    "model": None, "data": None, "output_dir": None, "seed": 0,
    "epochs": 2, "max_steps": -1, "lr": 1e-5, "warmup_ratio": 0.03, "weight_decay": 0.0, "lr_scheduler": "cosine",
    "per_device_batch": 1, "grad_accum": 8, "max_grad_norm": 1.0,
    # Weights and optimizer in float32, the forward in bf16. With pure bf16 weights an AdamW step of 1e-5 is rounded away
    # for 75% of the parameters of GameScaling-0.8B-S3: they never change (tests/test_smoke_stage2.py).
    "dtype": "float32",
    "bf16_autocast": True, "gradient_checkpointing": True, "freeze_vision": False,
    "freeze_embeddings": False,
    "action_mask": True,
    "action_space": "ccg10",         # "ccg10" (v3.1 native 2-branch trie) or "keys" (legacy regex grammar)
    "baseline_mode": "sema",         # "sema" | "no_comm" | "equal_compute_no_comm"
    "pack_trajectories": True,       # group contiguous steps into chunks of pack_chunk_size
    "pack_chunk_size": 16,           # M=16 steps/chunk = windows in one forward pass; smaller needs less memory
    "history_window": 1,             # past turns a step sees, as when playing (prompt_contract.V31)
    "dual_scale": True,              # uniform [Global_t (448x320), Ego_t (256x256)]
    "msg_tier_weights": dict(DEFAULT_MSG_TIER_WEIGHTS),
    "silent_neg_weight": 1.0,        # weight on anti-hallucination silent negative turns
    "allow_holdout": False,          # STRICT REDLINE: never train on holdout levels unless explicitly overridden
    "image_height": sf.IMAGE_HEIGHT, "crop_viewport": False,
    "repeat_mode": "expand",
    "loss_norm": "all",
    "cot_weight": None,
    "max_samples": None, "only_keys": False,
    "save_steps": 2000, "logging_steps": 10, "num_workers": 2, "report_to": "none",
    "cudnn_sdp": False,
    "levels": None,
    "heldout_per_level": 0,
    "eval_steps": 0,
    "eval_heldout_per_slice": 48, "eval_train_per_slice": 24, "eval_max_new_tokens": 48,
    "optim": "adamw_torch",
    "eval_seed": None,
    "eval_data": None,
    "device": "auto",                # "auto" (what the Trainer finds) | "cpu" | "mps" | "cuda"
    "prompt_style": pc.V31["prompt_style"],   # system prompt for all rows, whatever they say; None: what the rows say
    "allow_smoke_data": False,       # rows marked `not_for_training` are refused unless this is a smoke run
    "verify_reload": False,          # after saving, load `final` again and compare its logits
}


def load_config(path: str | None, overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    cfg["msg_tier_weights"] = dict(DEFAULT_MSG_TIER_WEIGHTS)
    if path:
        loaded = json.loads(Path(path).read_text())
        if "msg_tier_weights" in loaded and isinstance(loaded["msg_tier_weights"], dict):
            tw = dict(DEFAULT_MSG_TIER_WEIGHTS)
            tw.update({str(k): float(v) for k, v in loaded["msg_tier_weights"].items()})
            loaded["msg_tier_weights"] = tw
        cfg.update(loaded)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for k in ("model", "data", "output_dir"):
        if not cfg.get(k):
            raise SystemExit(f"config needs `{k}`")
    if str(cfg["model"]).startswith("@"):
        cfg["model"] = (ROOT / cfg["model"][1:]).read_text().strip()
    if cfg["baseline_mode"] not in ps.BASELINE_MODES:
        raise ValueError(f"invalid baseline_mode: {cfg['baseline_mode']!r}")
    return cfg


def read_rows(path: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    """(training rows, held-out rows) with strict 8-holdout-level guard."""
    import sft_eval

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    allow_holdout = bool(cfg.get("allow_holdout", False))
    marked = sum(1 for r in rows if r.get("not_for_training"))
    if marked and not cfg.get("allow_smoke_data"):
        raise SystemExit(f"{path}: {marked} of {len(rows)} rows are smoke-run data (not_for_training)")
    for r in rows:
        cs.assert_not_holdout(int(r["level"]), allow_holdout=allow_holdout)
    return sft_eval.split_rows(rows, cfg.get("levels"), int(cfg.get("heldout_per_level") or 0))


def prompt_of_rows(rows: Sequence[dict[str, Any]], cfg: dict) -> dict[str, Any]:
    """The prompt these rows or chunks are trained with. v3.1 data has to give the v3.1 prompt, in every row."""
    seen = {}
    for r in rows:
        v31, cur = str(r.get("schema_version", "")).startswith("v3.1"), r.get("current") or {}
        packed = isinstance(r.get("steps"), list)
        dual = bool(cfg.get("dual_scale", True)) and (r.get("dual_scale", True) if packed else bool(cur.get("global_image") and cur.get("ego_image")))
        turns = int(r.get("history_window", 1)) if packed else len(r.get("history") or [])
        if v31 and not packed:                             # the first step of an episode has no past; packing takes the window
            turns = int(cfg.get("history_window", 1)) if cfg.get("pack_trajectories") else max(1, turns)
        c = pc.contract(cfg.get("prompt_style") or r.get("prompt_style", "v3"), r.get("hist_actions", "full"), turns, "dual" if dual else "legacy",
                        r.get("image_version") or pc.OLD_IMAGES, r.get("cot_version") or pc.OLD_COT,
                        r.get("message_version") or pc.OLD_MESSAGES)
        seen[json.dumps(c)] = (c, v31)
    if not seen:
        raise SystemExit("no rows")
    for c, v31 in seen.values():
        if v31:
            pc.require_v31(c, "SFT data")
    longest = max(c["history"] for c, _ in seen.values())  # legacy rows: the first steps of an episode have fewer turns
    prompts = {json.dumps({**c, "history": longest}) for c, _ in seen.values()}
    if len(prompts) > 1:
        raise pc.PromptMismatch(f"the rows are not all trained with one prompt: {sorted(prompts)}")
    return json.loads(prompts.pop())


def read_samples(path: Path, cfg: dict, rows: list[dict] | None = None) -> list[dict]:
    if rows is None:
        rows = read_rows(path, cfg)[0]
    mode = cfg.get("baseline_mode", "sema")
    is_packed_input = bool(rows and "steps" in rows[0] and isinstance(rows[0]["steps"], list))
    if is_packed_input:
        other = {r.get("baseline_mode", "sema") for r in rows} - {mode}
        if other:                                          # the mode was fixed when packing; it cannot be changed here
            raise SystemExit(f"{path} was packed as {sorted(other)}, but baseline_mode is {mode!r}")
        if cfg.get("prompt_style"):
            rows = [dict(r, prompt_style=cfg["prompt_style"]) for r in rows]
    else:
        rows = [ps.apply_baseline_mode(r, mode) for r in rows]
        if cfg.get("prompt_style"):
            rows = [dict(r, prompt_style=cfg["prompt_style"]) for r in rows]
    if cfg.get("only_keys") and not is_packed_input:
        rows = [r for r in rows if r.get("key") or r.get("response")] + [
            r for r in rows if not (r.get("key") or r.get("response"))
        ]
    if cfg.get("max_samples"):
        rows = rows[: int(cfg["max_samples"])]
    if is_packed_input:
        out = list(rows)
        random.Random(cfg["seed"]).shuffle(out)
        return out

    rmode = cfg.get("repeat_mode", "expand")
    if rmode == "weight":
        reps = [max(1.0, float(r.get("repeat", 1))) for r in rows]
        mean_rep = (sum(reps) / len(reps)) if reps else 1.0
        out = [dict(r, sample_w=rep / mean_rep) for r, rep in zip(rows, reps)]
    elif rmode == "expand":
        out = []
        for r in rows:
            out += [r] * int(r.get("repeat", 1))
    else:
        raise ValueError(f"unknown repeat_mode: {rmode!r}")
    random.Random(cfg["seed"]).shuffle(out)
    return out


# ------------------------------------------------------------------ dual-scale image loading & chat rendering

def _resolve_img_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def load_image(path: str, height: int, mirror: bool = False, crop: bool = False,
               exact_size: tuple[int, int] | None = None):
    from PIL import Image, ImageOps

    im = Image.open(_resolve_img_path(path)).convert("RGB")
    if exact_size is not None:
        if mirror:
            im = ImageOps.mirror(im)
        if im.size != exact_size:
            im = im.resize(exact_size, Image.BILINEAR)
        return im
    return sf.preprocess_image(im, height=height, crop=crop, mirror=mirror)


def _dual_user_content(step: dict[str, Any], height: int, mirror: bool = False, crop: bool = False,
                       dual_scale: bool = True) -> list[dict[str, Any]]:
    """Build uniform `[Global_t, Ego_t]` (or legacy single-image) user turn content."""
    if dual_scale and step.get("global_image") and step.get("ego_image"):
        g_im = load_image(step["global_image"], height=0, mirror=mirror, crop=False, exact_size=GLOBAL_SIZE)
        e_im = load_image(step["ego_image"], height=0, mirror=mirror, crop=False, exact_size=EGO_SIZE)
        parts: list[dict[str, Any]] = [
            {"type": "text", "text": sf.USER_TURN_TEXT},
            {"type": "image", "image": g_im},
            {"type": "image", "image": e_im},
        ]
    else:
        img_path = step.get("image") or step.get("global_image")
        im = load_image(img_path, height=height, mirror=mirror, crop=crop)
        parts = [{"type": "text", "text": sf.USER_TURN_TEXT}, {"type": "image", "image": im}]
    extra = step.get("extra") or ""
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return parts


def chat(sample: dict, height: int, crop: bool = False, dual_scale: bool = True) -> list[dict]:
    """Render one single-step sample (supports both v3.1 `[Global_t, Ego_t]` and legacy single-image)."""
    cur = sample.get("current") or {}
    is_dual = dual_scale and bool(cur.get("global_image") and cur.get("ego_image"))
    if not is_dual:
        msgs, target = sf.to_chat(sample)
        use_crop = bool(crop or sample.get("crop"))
        use_mirror = bool(sample.get("mirror"))
        for m in msgs:
            if isinstance(m["content"], list):
                for p in m["content"]:
                    if p["type"] == "image":
                        p["image"] = load_image(p["image"], height, use_mirror, use_crop)
        return msgs + [{"role": "assistant", "content": target}]

    style = sample.get("prompt_style", "v3")
    use_comm = sf.comm_enabled(sample.get("comm_prompt", True))
    use_eq = bool(sample.get("equal_compute", sample.get("baseline_mode") == "equal_compute_no_comm"))
    use_mirror = bool(sample.get("mirror"))
    with_action = sample.get("hist_actions", "full") != "none"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sf.system_prompt(sample["role"], sample["level"], use_comm, style=style, equal_compute=use_eq)}
    ]
    for h in sample.get("history") or []:
        msgs.append({"role": "user", "content": _dual_user_content(h, height, use_mirror, crop, dual_scale=True)})
        msgs.append({"role": "assistant", "content": sf.history_text(h["action"], h.get("msg"), with_action, cot=h.get("cot"))})
    msgs.append({"role": "user", "content": _dual_user_content(cur, height, use_mirror, crop, dual_scale=True)})
    target = sf.assistant_text(sample["action"], sample.get("msg"), sample.get("cot"))
    msgs.append({"role": "assistant", "content": target})
    return msgs


def chunk_windows(chunk: dict[str, Any], height: int = 0, crop: bool = False, dual_scale: bool = True
                  ) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """One conversation per step of a chunk: system prompt, the `history_window` turns before it, the step itself.

    Returns `[(messages, spec)]`; only the last turn of each conversation is supervised, with the weights in `spec`. The turns
    before the first step are the chunk's `prefix_steps`.
    """
    style = chunk.get("prompt_style", "v3")
    use_comm = sf.comm_enabled(chunk.get("comm_prompt", chunk.get("baseline_mode", "sema") == "sema"))
    use_eq = bool(chunk.get("equal_compute", chunk.get("baseline_mode") == "equal_compute_no_comm"))
    use_mirror = bool(chunk.get("mirror", False))
    use_dual = bool(dual_scale and chunk.get("dual_scale", True))
    system = {"role": "system", "content": sf.system_prompt(chunk["role"], int(chunk["level"]), use_comm, style=style, equal_compute=use_eq)}
    turns = [*(chunk.get("prefix_steps") or []), *chunk["steps"]]
    texts = [sf.assistant_text(st["action"], st.get("msg"), st.get("cot")) for st in turns]
    # As a turn of the past, a step shows what was really said there, also if that is no label.
    past = [sf.assistant_text(st["action"], st.get("msg") or st.get("unlabelled_msg"), st.get("cot")) for st in turns]
    users = [{"role": "user", "content": _dual_user_content(st, height, use_mirror, crop, dual_scale=use_dual)} for st in turns]
    window, n_prefix = int(chunk.get("history_window", 1)), len(turns) - len(chunk["steps"])

    out = []
    for i in range(n_prefix, len(turns)):
        msgs = [system]
        for j in range(max(0, i - window), i + 1):
            msgs += [users[j], {"role": "assistant", "content": texts[j] if j == i else past[j]}]
        st = turns[i]
        out.append((msgs, {
            "target": texts[i],
            "w_action": float(st.get("w_action", 1.0)),
            "w_msg": float(st.get("w_msg", 1.0)),
            "msg_tier": st.get("msg_tier"),
            "has_msg": bool(st.get("msg")),
            "has_cot": bool(st.get("cot")),
            "key": bool(st.get("key", False)),
            "is_silent_negative": bool(st.get("is_silent_negative", False)),
            "msg_unlabelled": bool(st.get("unlabelled_msg")),
            "ccg10_id": st.get("ccg10_id"),
        }))
    return out


# ------------------------------------------------------------------ token labellers (CCG-10 2-branch trie & legacy)

def find_last(seq: list[int], sub: list[int]) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def find_all(seq: list[int], sub: list[int]) -> list[int]:
    if not sub:
        return []
    out: list[int] = []
    m = len(sub)
    i = 0
    while i <= len(seq) - m:
        if seq[i:i + m] == sub:
            out.append(i)
            i += m
        else:
            i += 1
    return out


def effective_msg_weight(
    base_w_msg: float,
    msg_tier: str | None,
    has_msg: bool,
    is_silent_negative: bool,
    tier_weights: dict[str, float] | None = None,
    silent_neg_weight: float = 1.0,
) -> float:
    if is_silent_negative and not has_msg:
        return float(base_w_msg) * float(silent_neg_weight)
    if has_msg and msg_tier and tier_weights:
        return float(base_w_msg) * float(tier_weights.get(msg_tier, 1.0))
    return float(base_w_msg)


class Labeller:
    """Token-level weights and action-mask candidates for one rendered turn or packed multi-turn sequence.

    Supports both:
      - `action_space="ccg10"`: O(1) native 2-branch `CCG10ActionGate` / `CCG10TokenTrie` from `tools/ccg10.py`.
      - `action_space="keys"`: legacy regex `ActionGrammar` (backwards compatible).
    """

    def __init__(
        self,
        tokenizer,
        action_mask: bool,
        *,
        action_space: str = "keys",
        msg_tier_weights: dict[str, float] | None = None,
        silent_neg_weight: float = 1.0,
    ):
        self.tok = tokenizer
        self.tag = tokenizer.encode(ASSISTANT_TAG, add_special_tokens=False)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        else:
            enc_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
            self.im_end_id = enc_end[0] if len(enc_end) == 1 else -1
        self.action_space = action_space
        self.msg_tier_weights = dict(msg_tier_weights or DEFAULT_MSG_TIER_WEIGHTS)
        self.silent_neg_weight = float(silent_neg_weight)
        self.grammar = None
        self.ccg10_gate: ccg10.CCG10ActionGate | None = None
        self.think_end_id: int | None = None

        if action_mask:
            if action_space == "ccg10":
                self.ccg10_gate, self.think_end_id = ccg10.build_gate(tokenizer, separator="required")
            elif action_space == "keys":
                strings = [tokenizer.decode([i], skip_special_tokens=False) for i in range(len(tokenizer))]
                self.grammar = ActionGrammar(strings, ("W", "A", "D"))
                if self.grammar.missing_chars:
                    raise SystemExit(
                        f"action mask impossible: missing single-char tokens {self.grammar.missing_chars}"
                    )
            else:
                raise ValueError(f"unknown action_space: {action_space!r}")

    def label_span(
        self,
        tgt: list[int],
        target: str,
        w_msg: float,
        w_action: float,
        *,
        w_cot: float | None = None,
        msg_tier: str | None = None,
        has_msg: bool = False,
        is_silent_negative: bool = False,
        msg_unlabelled: bool = False,
    ) -> dict[str, Any]:
        """Compute per-token weights, action masks, and active decision positions for one assistant turn.

        `msg_unlabelled`: whether to speak is no label here, so the tokens that end the reasoning without a <msg> weigh nothing."""
        pref = [len(self.tok.decode(tgt[:j], skip_special_tokens=False)) for j in range(len(tgt) + 1)]
        text = self.tok.decode(tgt, skip_special_tokens=False)
        if not text.startswith(target):
            raise ValueError(f"target mismatch: rendered {text[:120]!r} vs expected {target[:120]!r}")
        a_char = text.find(ACTION_START)
        e_char = text.find(ACTION_END, a_char)
        if a_char < 0 or e_char < 0:
            raise ValueError("no action tags in target")
        e_end = e_char + len(ACTION_END)
        a = next(j for j in range(len(tgt)) if pref[j + 1] > a_char)
        th_open = text.find("<think>")
        th_end_open = (th_open + len("<think>")) if th_open >= 0 else 0
        te = text.rfind(THINK_END, 0, a_char)

        eff_w_msg = effective_msg_weight(
            w_msg, msg_tier, has_msg, is_silent_negative,
            tier_weights=self.msg_tier_weights,
            silent_neg_weight=self.silent_neg_weight,
        )

        if w_cot is None:
            weights = [eff_w_msg] * a + [w_action] * (len(tgt) - a)
        else:
            m0 = text.find("<msg>", 0, a_char)
            m1_end = text.find("</msg>", m0, a_char) if m0 >= 0 else -1
            m1 = (m1_end + len("</msg>")) if m1_end >= 0 else -1
            weights = [
                (eff_w_msg if (m0 >= 0 and m1 > m0 and pref[j] < m1 and pref[j + 1] > m0)
                 else (max(w_cot, w_action) if (te >= 0 and pref[j + 1] > te) else w_cot))
                for j in range(a)
            ] + [w_action] * (len(tgt) - a)

        if msg_unlabelled:
            if te < 0 or "<msg>" in text[:a_char]:
                raise ValueError("an unlabelled message needs a turn with reasoning and without <msg>")
            said = len(text[:te].rstrip())                 # the end of the CoT, or of <think>
            for j in range(a):
                if pref[j] >= said and pref[j] < te + len(THINK_END):
                    weights[j] = 0.0

        semi = text.find(";", a_char, e_char)
        slots_start = (semi + 1) if semi >= 0 else (a_char + len(ACTION_START))
        active = [
            ((te > th_end_open and pref[j] < te and pref[j + 1] > th_end_open)
             or (pref[j] < e_char and pref[j + 1] > slots_start))
            for j in range(len(tgt))
        ]

        allowed: list[list[int] | None] = [None] * len(tgt)
        if self.ccg10_gate is not None:
            action_substr = text[a_char:e_end]
            if ccg10.parse_ccg10_id(action_substr) is None:
                raise ValueError(f"target action is not canonical CCG-10: {action_substr!r}")
            # Locate </think> token index and walk the 2-branch CCG10ActionGate token-by-token.
            te_idx = None
            for j in range(len(tgt)):
                if tgt[j] == self.think_end_id:
                    te_idx = j
            if te_idx is None:
                raise ValueError("missing </think> token id in target")
            tail: list[int] = []
            for j in range(te_idx + 1, len(tgt)):
                cand = list(self.ccg10_gate.allowed(tail))
                if not cand:
                    break
                if tgt[j] not in cand:
                    raise ValueError(
                        f"CCG-10 target token {self.tok.decode([tgt[j]])!r} not in trie allowed {cand}"
                    )
                allowed[j] = cand
                # In CCG-10 mode, branch decision positions are the true action decisions
                if len(cand) > 1:
                    active[j] = True
                tail.append(tgt[j])
        elif self.grammar is not None:
            te_end = te + len(THINK_END) if te >= 0 else 0
            for j in range(len(tgt)):
                if pref[j] < te_end:
                    continue
                if pref[j] >= e_end:
                    break
                tail_str = text[te_end:pref[j]]
                cand = self.grammar.allowed(tail_str)
                if tgt[j] not in cand:
                    raise ValueError(f"target token {self.tok.decode([tgt[j]])!r} not allowed after {tail_str!r}")
                allowed[j] = cand

        return {"weights": weights, "allowed": allowed, "active": active}

    def __call__(
        self,
        ids: list[int],
        target: str,
        w_msg: float,
        w_action: float,
        w_cot: float | None = None,
        *,
        msg_tier: str | None = None,
        has_msg: bool = False,
        is_silent_negative: bool = False,
        msg_unlabelled: bool = False,
    ) -> dict[str, Any]:
        start = find_last(ids, self.tag)
        if start < 0:
            raise ValueError("assistant tag not found")
        t0 = start + len(self.tag)
        res = self.label_span(
            ids[t0:],
            target,
            w_msg,
            w_action,
            w_cot=w_cot,
            msg_tier=msg_tier,
            has_msg=has_msg,
            is_silent_negative=is_silent_negative,
            msg_unlabelled=msg_unlabelled,
        )
        res["t0"] = t0
        return res

    def label_window(self, ids: list[int], spec: dict[str, Any], *, cot_weight: float | None = None) -> dict[str, Any]:
        """Label the last assistant turn of a window of `chunk_windows`, up to and including its <|im_end|>."""
        start = find_last(ids, self.tag)
        if start < 0:
            raise ValueError("assistant tag not found")
        t0 = start + len(self.tag)
        t1 = next((p + 1 for p in range(t0, len(ids)) if ids[p] == self.im_end_id), len(ids))
        wa = float(spec["w_action"])
        wc = (max(wa, 1.0 if spec.get("key") else 0.0) * float(cot_weight)) \
            if (cot_weight is not None and spec.get("has_cot")) else None
        span = self.label_span(ids[t0:t1], spec["target"], float(spec["w_msg"]), wa, w_cot=wc, msg_tier=spec.get("msg_tier"),
                               has_msg=bool(spec.get("has_msg")), is_silent_negative=bool(spec.get("is_silent_negative")),
                               msg_unlabelled=bool(spec.get("msg_unlabelled")))
        return {**span, "t0": t0, "t1": t1, "target_ids": ids[t0:t1]}


# ------------------------------------------------------------------ datasets

class SFTDataset:
    def __init__(
        self,
        samples: list[dict],
        processor,
        labeller: Labeller,
        height: int,
        crop: bool = False,
        cot_weight: float | None = None,
        dual_scale: bool = True,
    ):
        self.samples, self.proc, self.lab, self.h, self.crop = samples, processor, labeller, height, crop
        self.cot_weight = cot_weight
        self.dual_scale = dual_scale

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch

        s = self.samples[i]
        msgs = chat(s, self.h, self.crop, dual_scale=self.dual_scale)
        enc = self.proc.apply_chat_template(
            msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False
        )
        ids = enc["input_ids"][0].tolist()
        wa = float(s.get("w_action", 1.0))
        w_cot = (max(wa, 1.0 if s.get("key") else 0.0) * float(self.cot_weight)) \
            if (self.cot_weight is not None and s.get("cot")) else None
        lab = self.lab(
            ids,
            msgs[-1]["content"],
            float(s.get("w_msg", 1.0)),
            wa,
            w_cot=w_cot,
            msg_tier=s.get("msg_tier"),
            has_msg=bool(s.get("msg")),
            is_silent_negative=bool(s.get("is_silent_negative")),
            msg_unlabelled=bool(s.get("unlabelled_msg")),
        )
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


class PackedTrajectoryDataset:
    """One item per chunk: its steps as a batch of right-padded windows, and the supervised tokens of all of them in one row.

    Target j is token `target_ids[j]` at position `packed_positions[j]` of window `packed_rows[j]`.
    """

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        processor,
        labeller: Labeller,
        height: int = 0,
        crop: bool = False,
        cot_weight: float | None = None,
        dual_scale: bool = True,
    ):
        self.chunks = chunks
        self.proc = processor
        self.lab = labeller
        self.h = height
        self.crop = crop
        self.cot_weight = cot_weight
        self.dual_scale = dual_scale
        self.pad_id = getattr(processor.tokenizer, "pad_token_id", None) or 0

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch

        ch = self.chunks[i]
        row_list: list[int] = []
        pos_list: list[int] = []
        tgt_list: list[int] = []
        w_list: list[float] = []
        act_list: list[bool] = []
        cand_list: list[list[int] | None] = []
        encs = []
        for row, (msgs, spec) in enumerate(chunk_windows(ch, height=self.h, crop=self.crop, dual_scale=self.dual_scale)):
            enc = self.proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False)
            turn = self.lab.label_window(enc["input_ids"][0].tolist(), spec, cot_weight=self.cot_weight)
            encs.append(dict(enc.items()))
            row_list += [row] * len(turn["target_ids"])
            pos_list += range(turn["t0"], turn["t1"])
            tgt_list += turn["target_ids"]
            w_list += turn["weights"]
            act_list += turn["active"]
            cand_list += turn["allowed"]

        n_t = len(tgt_list)
        width = max([len(c) for c in cand_list if c] or [1])
        mask_ids = torch.full((n_t, width), -1, dtype=torch.long)
        for j, c in enumerate(cand_list):
            if c:
                mask_ids[j, :len(c)] = torch.tensor(c, dtype=torch.long)

        item = pad_inputs(encs, self.pad_id)
        item["packed_rows"] = torch.tensor(row_list, dtype=torch.long)
        item["packed_positions"] = torch.tensor(pos_list, dtype=torch.long)
        item["target_ids"] = torch.tensor(tgt_list, dtype=torch.long)
        item["target_w"] = torch.tensor(w_list, dtype=torch.float32)
        item["mask_ids"] = mask_ids
        item["active_mask"] = torch.tensor(act_list, dtype=torch.bool)
        item["t0"] = torch.tensor(pos_list[0], dtype=torch.long)
        item["sample_w"] = torch.tensor(float(ch.get("sample_w", 1.0)), dtype=torch.float32)
        item["num_turns"] = torch.tensor(len(encs), dtype=torch.long)
        return item


# ------------------------------------------------------------------ collation & loss

def pad_inputs(encs: Sequence[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    """The model inputs of several (batches of) sequences as one right-padded batch; pictures in the order of the rows."""
    import torch

    width = max(x["input_ids"].shape[1] for x in encs)
    out = {}
    for k, fill in (("input_ids", pad_id), ("attention_mask", 0), ("mm_token_type_ids", 0)):
        if k in encs[0]:
            out[k] = torch.cat([torch.nn.functional.pad(x[k], (0, width - x[k].shape[1]), value=fill) for x in encs], dim=0)
    for k in ("pixel_values", "image_grid_thw"):
        if any(k in x for x in encs):
            out[k] = torch.cat([x[k] for x in encs if k in x], dim=0)
    return out


def make_collate(pad_id: int = 0):
    """Right-pad for batch_size > 1 (single steps, or chunks: then the rows of the batch are the windows of all chunks)."""
    def _collate(batch: list[dict]) -> dict:
        import torch

        if len(batch) == 1:
            return batch[0]
        b = len(batch)
        out = pad_inputs(batch, pad_id)

        max_t = max(x["target_ids"].numel() for x in batch)
        max_w = max(x["mask_ids"].shape[1] for x in batch)
        tgt_ids = torch.zeros((b, max_t), dtype=torch.long)
        tgt_w = torch.zeros((b, max_t), dtype=torch.float32)
        mask_ids = torch.full((b, max_t, max_w), -1, dtype=torch.long)
        active_mask = torch.zeros((b, max_t), dtype=torch.bool)
        has_active = all("active_mask" in x for x in batch)
        has_packed = all("packed_positions" in x for x in batch)
        packed_pos = torch.full((b, max_t), -1, dtype=torch.long) if has_packed else None
        packed_rows = torch.zeros((b, max_t), dtype=torch.long)
        first_row = 0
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
            if has_packed and packed_pos is not None:
                packed_pos[i, :n] = x["packed_positions"]
                packed_rows[i, :n] = first_row + x["packed_rows"]
                first_row += x["input_ids"].shape[0]
            tgt_len[i] = n
            t0[i] = x["t0"] if "t0" in x else (x["input_ids"].shape[1] - n)
            if "sample_w" in x:
                sample_w[i] = x["sample_w"]
        out.update(target_ids=tgt_ids, target_w=tgt_w, mask_ids=mask_ids, target_len=tgt_len, t0=t0, sample_w=sample_w)
        if has_active:
            out["active_mask"] = active_mask
        if packed_pos is not None:
            out["packed_positions"] = packed_pos
            out["packed_rows"] = packed_rows
        return out
    return _collate


collate = make_collate(0)


def weighted_loss(logits, target_ids, target_w, mask_ids, loss_norm: str = "all", active_mask=None):
    """logits: (n_t, V) predicting target_ids (n_t,). Masked rows use log-softmax over their allowed ids only."""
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
    import torch

    if torch.cuda.is_available() and not cfg.get("cudnn_sdp", False):
        torch.backends.cuda.enable_cudnn_sdp(False)


META_KEYS = (
    "target_ids", "target_w", "mask_ids", "active_mask", "t0", "target_len",
    "sample_w", "packed_positions", "packed_rows", "num_turns",
)


def _packed_logits(model, inputs: dict, rows, pos):
    """Logits that predict the tokens at (rows, pos). Only the positions that some window needs go through the output layer."""
    import torch

    keep, at = torch.unique(pos - 1, return_inverse=True)
    out = model(**{k: v for k, v in inputs.items() if k not in META_KEYS}, logits_to_keep=keep, use_cache=False)
    return out.logits[rows, at]


def model_forward(model, item: dict):
    """Logits for the target positions only (single-sample dict, supports packed multi-turn positions)."""
    if "packed_positions" in item:
        return _packed_logits(model, item, item["packed_rows"], item["packed_positions"])
    inputs = {k: v for k, v in item.items() if k not in META_KEYS}
    target_ids = item["target_ids"]
    n_t = target_ids.numel()
    out = model(**inputs, logits_to_keep=n_t + 1, use_cache=False)
    return out.logits[0, :-1]


def batch_loss(model, inputs: dict, loss_norm: str = "all"):
    """Forward + weighted loss for batch size 1 or >1 (single-turn or packed multi-turn)."""
    if inputs["target_ids"].dim() == 1:
        logits = model_forward(model, inputs)
        loss, _ = weighted_loss(
            logits, inputs["target_ids"], inputs["target_w"], inputs["mask_ids"],
            loss_norm=loss_norm, active_mask=inputs.get("active_mask"),
        )
        sw = inputs.get("sample_w")
        return loss * sw if sw is not None else loss

    b, max_len = inputs["target_ids"].shape[0], inputs["input_ids"].shape[1]
    t0 = inputs["t0"]
    tlen = inputs["target_len"]
    am_all = inputs.get("active_mask")
    packed_all = inputs.get("packed_positions")
    if packed_all is not None:
        real = packed_all >= 0
        per_chunk = _packed_logits(model, inputs, inputs["packed_rows"][real], packed_all[real]).split(tlen.tolist())
    else:
        keep_from = max(0, int(t0.min().item()) - 1)
        model_in = {k: v for k, v in inputs.items() if k not in META_KEYS}
        logits = model(**model_in, logits_to_keep=max_len - keep_from, use_cache=False).logits
    total = None
    for i in range(b):
        n = int(tlen[i].item())
        am_i = am_all[i, :n] if am_all is not None else None
        if packed_all is not None:
            li_logits = per_chunk[i]
        else:
            off = int(t0[i].item()) - 1 - keep_from
            li_logits = logits[i, off:off + n]
        l_i, _ = weighted_loss(
            li_logits, inputs["target_ids"][i, :n], inputs["target_w"][i, :n],
            inputs["mask_ids"][i, :n], loss_norm=loss_norm, active_mask=am_i,
        )
        l_i = l_i * inputs["sample_w"][i]
        total = l_i if total is None else (total + l_i)
    return total / b


# ------------------------------------------------------------------ checks

def audit_packed(ds: "PackedTrajectoryDataset", i: int) -> dict[str, int]:
    """Compare one rendered chunk, token by token, with the rows it was made from; raises ValueError on any difference.

    Image files and image tokens have the sizes of section 4.2, every supervised turn decodes to its CCG-10 action, the
    CoT agrees with that action, only the action is masked (to one to four candidates), and nothing else is supervised.
    """
    import gen_teacher_data as gtd
    from PIL import Image

    ch, item, tok = ds.chunks[i], ds[i], ds.proc.tokenizer
    cid = ch.get("chunk_id")

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"{cid}: {what}")

    turns = list(ch.get("prefix_steps") or []) + list(ch["steps"])
    for st in turns:
        for key, size in (("global_image", GLOBAL_SIZE), ("ego_image", EGO_SIZE)):
            with Image.open(_resolve_img_path(st[key])) as im:
                need(im.size == size, f"{st[key]} is {im.size}, not {size}")
    grid = [[1, GLOBAL_SIZE[1] // 16, GLOBAL_SIZE[0] // 16], [1, EGO_SIZE[1] // 16, EGO_SIZE[0] // 16]]
    n_prefix, window = len(turns) - len(ch["steps"]), int(ch.get("history_window", 1))
    seen = [min(window, n_prefix + k) + 1 for k in range(len(ch["steps"]))]      # turns in the window of each step
    need(item["image_grid_thw"].tolist() == grid * sum(seen), "image grid")
    all_ids = [r[:n] for r, n in zip(item["input_ids"].tolist(), item["attention_mask"].sum(1).tolist())]
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    need([r.count(pad) for r in all_ids] == [204 * n for n in seen], "image tokens")
    for k, r in enumerate(all_ids):                        # every window holds its own turns, and none from before them
        text = tok.decode(r, skip_special_tokens=False)
        said = [t.split("<|im_end|>")[0] for t in text.split(ASSISTANT_TAG)[1:]]
        want = [sf.assistant_text(st["action"], st.get("msg") or (st.get("unlabelled_msg") if st is not ch["steps"][k] else None), st.get("cot"))
                for st in turns[n_prefix + k + 1 - seen[k]:n_prefix + k + 1]]
        need(said == want, f"t={ch['steps'][k]['t']}: the window shows other turns")

    rows, pos, tgt, mask = (item[k].tolist() for k in ("packed_rows", "packed_positions", "target_ids", "mask_ids"))
    need([all_ids[r][p] for r, p in zip(rows, pos)] == tgt, "targets are not the tokens at their positions")
    cands = [[c for c in row if c >= 0] for row in mask]
    need(all(not c or t in c for t, c in zip(tgt, cands)), "target outside its mask")
    need(max(map(len, cands)) <= 4, "mask wider than the CCG-10 trie")
    spans, start = [], 0
    for j in range(1, len(pos) + 1):
        if j == len(pos) or rows[j] != rows[j - 1] or pos[j] != pos[j - 1] + 1:
            spans.append((start, j))
            start = j
    need(len(spans) == len(ch["steps"]), f"{len(spans)} supervised turns for {len(ch['steps'])} steps")
    for (a, b), st in zip(spans, ch["steps"]):
        text = tok.decode(tgt[a:b], skip_special_tokens=False)
        need(ccg10.parse_ccg10_id(text[text.rfind("</think>") + len("</think>"):].removesuffix("<|im_end|>")) == st["ccg10_id"],
             f"t={st['t']}: action {text!r}")
        need((sf.extract_msg(text) or None) == (st.get("msg") or None), f"t={st['t']}: message")
        end = tgt[a:b].index(ds.lab.think_end_id) + 1
        need(bool(item["target_w"][a + end - 1] == 0) or not st.get("unlabelled_msg"), f"t={st['t']}: silence is trained where the teacher spoke")
        masked = [bool(c) for c in cands[a:b]]
        need(not any(masked[:end]) and masked[end], f"t={st['t']}: mask does not start after </think>")
        n_choice = sum(len(c) > 1 for c in cands[a:b])
        need(n_choice in (1, 2), f"t={st['t']}: {n_choice} decisions in one action")
        if st.get("cot") and ch.get("baseline_mode", "sema") != "equal_compute_no_comm":
            ok, why = gtd.verify_cot_ccg10_alignment(st["cot"], int(st["ccg10_id"]), st["action"])
            need(ok, f"t={st['t']}: {why}")
    return {"turns": len(ch["steps"]), "supervised_tokens": len(tgt), "masked_tokens": sum(map(bool, cands)),
            "decisions": sum(len(c) > 1 for c in cands), "messages": sum(bool(st.get("msg")) for st in ch["steps"])}


def reload_difference(model, saved: Path, item: dict) -> float:
    """Largest absolute difference between the logits of `model` and of the checkpoint that was written from it."""
    import torch
    from transformers import AutoModelForImageTextToText

    p = next(model.parameters())
    item = {k: (v.to(p.device) if hasattr(v, "to") else v) for k, v in item.items()}
    was_training = model.training
    model.eval()
    again = AutoModelForImageTextToText.from_pretrained(str(saved), dtype=p.dtype).to(p.device).eval()
    with torch.no_grad():
        diff = (model_forward(model, item).float() - model_forward(again, item).float()).abs().max().item()
    model.train(was_training)
    return diff


# ------------------------------------------------------------------ training CLI

def cost_of(step_ends: list[float], items: int, per_step: int, epochs: float, peak: dict[str, float]) -> dict[str, Any]:
    """Seconds of an optimizer step, waiting for the data included, and what the whole training would take. The first two steps are left out:
    they compile and allocate."""
    took = [b - a for a, b in zip(step_ends, step_ends[1:])]
    used = took[2:] or took[-1:]
    sec = sorted(used)[len(used) // 2] if used else None
    steps = math.ceil(math.ceil(items / per_step) * epochs)
    return {"steps_timed": len(used), "seconds_per_step": sec and round(sec, 3), "slowest_step": used and round(max(used), 3) or None,
            "train_items": items, "items_per_step": per_step, "steps_of_whole_training": steps,
            "hours_of_whole_training": sec and round(steps * sec / 3600, 2), **peak}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--output_dir")
    ap.add_argument("--baseline-mode", choices=ps.BASELINE_MODES)
    ap.add_argument("--action-space", choices=("ccg10", "keys"))
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--max_samples", type=int)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--resume", help="continue from this checkpoint-<step> directory")
    ap.add_argument("--check", action="store_true",
                    help="render + label every sample and compare packed chunks with their rows; no model forward")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {
        "model": a.model, "data": a.data, "output_dir": a.output_dir,
        "baseline_mode": a.baseline_mode, "action_space": a.action_space,
        "max_steps": a.max_steps, "max_samples": a.max_samples, "device": a.device, "resume": a.resume,
    })

    import torch
    from transformers import (AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments, set_seed)

    set_seed(cfg["seed"])
    setup_backends(cfg)
    processor = AutoProcessor.from_pretrained(cfg["model"])
    labeller = Labeller(
        processor.tokenizer,
        cfg["action_mask"],
        action_space=cfg["action_space"],
        msg_tier_weights=cfg.get("msg_tier_weights"),
        silent_neg_weight=float(cfg.get("silent_neg_weight", 1.0)),
    )
    train_rows, heldout_rows = read_rows(ROOT / cfg["data"], cfg)
    is_packed_input = bool(train_rows and "steps" in train_rows[0] and isinstance(train_rows[0]["steps"], list))
    prompt = prompt_of_rows(train_rows, cfg)
    if pc.is_smoke(cfg["model"]) and not cfg["allow_smoke_data"]:
        raise SystemExit(f"{cfg['model']} was trained with smoke-run data (not_for_training)")
    if pc.is_smoke(cfg["model"]) or any(r.get("not_for_training") for r in train_rows):
        prompt[pc.SMOKE] = True                            # train_grpo.py refuses these weights unless it is a smoke run too

    if cfg.get("pack_trajectories") and not is_packed_input and train_rows and train_rows[0].get("schema_version") == "v3.1":
        chunks = ps.pack_trajectories(
            train_rows,
            chunk_size=int(cfg.get("pack_chunk_size", 16)),
            history_window=int(cfg.get("history_window", 1)),
            mode=cfg["baseline_mode"],
            require_ccg10=(cfg["action_space"] == "ccg10"),
            allow_holdout=bool(cfg.get("allow_holdout", False)),
            prompt_style=cfg.get("prompt_style"),
        )
        if cfg.get("max_samples"):
            chunks = chunks[: int(cfg["max_samples"])]
        random.Random(cfg["seed"]).shuffle(chunks)
        ds = PackedTrajectoryDataset(
            chunks, processor, labeller,
            height=cfg["image_height"], crop=bool(cfg.get("crop_viewport")),
            cot_weight=cfg.get("cot_weight"), dual_scale=bool(cfg.get("dual_scale", True)),
        )
        n_train_items = len(chunks)
    elif is_packed_input:
        chunks = read_samples(ROOT / cfg["data"], cfg, train_rows)
        ds = PackedTrajectoryDataset(
            chunks, processor, labeller,
            height=cfg["image_height"], crop=bool(cfg.get("crop_viewport")),
            cot_weight=cfg.get("cot_weight"), dual_scale=bool(cfg.get("dual_scale", True)),
        )
        n_train_items = len(chunks)
    else:
        samples = read_samples(ROOT / cfg["data"], cfg, train_rows)
        ds = SFTDataset(
            samples, processor, labeller, cfg["image_height"],
            crop=bool(cfg.get("crop_viewport")), cot_weight=cfg.get("cot_weight"),
            dual_scale=bool(cfg.get("dual_scale", True)),
        )
        n_train_items = len(samples)

    print(json.dumps({
        "train_rows": len(train_rows),
        "train_items": n_train_items,
        "packed": isinstance(ds, PackedTrajectoryDataset),
        "baseline_mode": cfg["baseline_mode"],
        "action_space": cfg["action_space"],
        "prompt": prompt,
        "heldout_rows": len(heldout_rows),
        "heldout_episodes": sorted({r["episode"] for r in heldout_rows}),
    }), flush=True)

    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "sema_sft_config.json").write_text(json.dumps(cfg, indent=1))
    if a.check:
        t = time.time()
        lens = [int(ds[i]["attention_mask"].sum()) for i in range(len(ds))]      # of a chunk: all its windows, without padding
        print(json.dumps({
            "checked": len(ds), "seconds": round(time.time() - t, 1),
            "tokens_max": max(lens) if lens else 0,
            "tokens_mean": round(sum(lens) / max(1, len(lens))),
        }))
        if isinstance(ds, PackedTrajectoryDataset) and cfg["action_space"] == "ccg10" and cfg["action_mask"]:
            seen = [audit_packed(ds, i) for i in range(len(ds))]
            print(json.dumps({"audited_chunks": len(seen), **{k: sum(s[k] for s in seen) for k in seen[0]}}))
        return 0

    dev = cfg.get("device") or "auto"
    if dev == "cuda" and not torch.cuda.is_available() or dev == "mps" and not torch.backends.mps.is_available():
        raise SystemExit(f"device {dev!r} is not available here")
    if dev == "mps" and torch.cuda.is_available():
        raise SystemExit("the Trainer takes CUDA when there is one; device 'mps' is for Macs")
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
        output_dir=str(out), seed=cfg["seed"], use_cpu=dev == "cpu", optim=cfg["optim"], num_train_epochs=cfg["epochs"],
        max_steps=cfg["max_steps"], learning_rate=cfg["lr"], warmup_steps=float(cfg["warmup_ratio"]),
        weight_decay=cfg["weight_decay"], lr_scheduler_type=cfg["lr_scheduler"],
        per_device_train_batch_size=int(cfg["per_device_batch"]), gradient_accumulation_steps=cfg["grad_accum"],
        max_grad_norm=cfg["max_grad_norm"], bf16=bool(cfg["bf16_autocast"]), logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"], save_total_limit=2, dataloader_num_workers=cfg["num_workers"],
        remove_unused_columns=False, report_to=cfg["report_to"], gradient_checkpointing=False,
        dataloader_pin_memory=False, disable_tqdm=False,
    )
    class SavePrompt(TrainerCallback):
        def on_save(self, args, state, control, **_kw):
            pc.write(out / f"checkpoint-{state.global_step}", prompt)

    class Cost(TrainerCallback):
        ends: list[float] = []

        def _now(self) -> None:
            if torch.cuda.is_available() and dev != "cpu":
                torch.cuda.synchronize()
            self.ends.append(time.time())

        def on_train_begin(self, args, state, control, **_kw):
            self.ends = []
            if torch.cuda.is_available() and dev != "cpu":
                torch.cuda.reset_peak_memory_stats()
            self._now()

        def on_step_end(self, args, state, control, **_kw):
            self._now()

        def write(self) -> None:
            import resource
            peak = {"peak_process_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
            if torch.cuda.is_available() and dev != "cpu":
                peak.update(gpu=torch.cuda.get_device_name(), gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
                            peak_gpu_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                            peak_gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
            res = cost_of(self.ends, n_train_items, int(cfg["per_device_batch"]) * int(cfg["grad_accum"]), float(cfg["epochs"]), peak)
            (out / "cost.json").write_text(json.dumps(res, indent=1))
            print(json.dumps({"cost": res}), flush=True)

    cost = Cost()
    callbacks = []
    if cfg["eval_steps"] and not is_packed_input:
        import sft_eval
        ev_train, ev_held = (read_rows(ROOT / cfg["eval_data"], cfg) if cfg.get("eval_data")
                             else (train_rows, heldout_rows))
        es = cfg["seed"] if cfg.get("eval_seed") is None else int(cfg["eval_seed"])
        eval_sets = {"train": sft_eval.pick_eval(ev_train, cfg["eval_train_per_slice"], es)}
        if ev_held:
            eval_sets["heldout"] = sft_eval.pick_eval(ev_held, cfg["eval_heldout_per_slice"], es)
        if cfg.get("prompt_style"):                        # scored with the prompt of the training
            eval_sets = {k: [dict(r, prompt_style=cfg["prompt_style"]) for r in v] for k, v in eval_sets.items()}
        print(json.dumps({"eval_rows": {k: len(v) for k, v in eval_sets.items()}}), flush=True)
        callbacks.append(sft_eval.make_callback(
            eval_sets, SFTDataset, processor, labeller, cfg["image_height"], out,
            cfg["eval_steps"], cfg["eval_max_new_tokens"], crop=bool(cfg.get("crop_viewport")),
        ))
    trainer = SemaTrainer(
        model=model, args=args, train_dataset=ds, data_collator=make_collate(pad_id), callbacks=[*callbacks, SavePrompt(), cost]
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.loss_is_scaled_for_ga = False
    trainer.train(resume_from_checkpoint=cfg.get("resume"))
    cost.write()
    for cb in callbacks:
        cb.final(trainer.model, trainer.state)
    final = out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    pc.write(final, prompt)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"saved {final}")
    if cfg.get("verify_reload"):
        trainer.model.zero_grad(set_to_none=True)          # room for the second copy
        getattr(trainer.optimizer, "optimizer", trainer.optimizer).state.clear()
        # accelerate leaves bf16_autocast wrapped around the forward of the trained model; compare the bare models.
        diff = reload_difference(trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False), final, ds[0])
        print(json.dumps({"reload_max_logit_diff": diff}), flush=True)
        if diff:
            raise SystemExit(f"{final} does not give the outputs of the model it was saved from")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
