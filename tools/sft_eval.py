"""Held-out split and sliced decision metrics for SFT runs (training-curve review, 2026-12-07).

The SFT train loss is a per-token mean over ~33 target tokens, of which only one or two carry the real decision
(which way to move, whether to jump); it flattens at ~0.035 within a quarter epoch while the policy still picks a
near-random direction in the view probe. This module measures the decision directly.

  split_rows     keep only `levels`; per level hold out the `heldout_per_level` most recent episodes (their mirror
                 copies too, which share the episode id). The held-out episodes never reach the trainer.
  slices_of      start / hazard / hazard_jump / transition (idle -> move) / change (target intent differs from the
                 previous step) / msg (target sends a message) / steady (none of these)
  pick_eval      a stratified, deterministic subset: up to `per_slice` samples per slice
  SliceEval      TrainerCallback; every `eval_steps`, at step 0, and via .final() after training each rank scores its shard:
                   ce          mean CE over all target tokens (the logged train loss, unweighted)
                   act_nll     summed CE over action positions with more than one allowed token (nats / sample)
                   intent      greedy grammar-constrained decode of the action (think block teacher-forced);
                               match of (horizontal = A / D / AD / none, jump = any W) over the whole action
                   first       the same intent on the first key group only
                   exact       the 6 key groups match exactly (spaces ignored)
                 results are all-reduced and rank 0 appends one JSON line per eval to <output_dir>/eval_slices.jsonl
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import sema_format as sf

SLICES = ("start", "hazard", "hazard_jump", "transition", "change", "msg", "steady")
METRICS = ("n", "ce", "act_nll", "intent", "first", "exact", "move", "dir_n", "dir",
           "cot_n", "cot_role", "cot_dir", "cot_cell")
# move   predicted idle-vs-moving agrees with the target (timing; for `transition` = "did it start now")
# dir_n  samples where both prediction and target move (summed, not averaged)
# dir    of those, the horizontal direction (A / D / AD / none) matches; reported as dir / dir_n


# ------------------------------------------------------------------ action intent

def groups(action: str | None) -> list[str]:
    """The 6 key groups of an action string ("" for an empty group); [] when unparsable."""
    m = sf.ACTION_RE.search(action or "")
    if not m:
        return []
    keys = m.group(2).partition(";")[2]
    return [" ".join(g.split()) for g in keys.split(";")]


def intent_of(gs: list[str]) -> tuple[str, bool]:
    ks = set(" ".join(gs).split())
    horiz = "".join(k for k in ("A", "D") if k in ks) or "-"
    return horiz, "W" in ks


def intent(action: str | None) -> tuple[str, bool]:
    return intent_of(groups(action))


# ------------------------------------------------------------------ split + slices

def split_rows(rows: list[dict], levels: list[int] | None, heldout_per_level: int) -> tuple[list[dict], list[dict]]:
    if levels:
        keep = set(int(x) for x in levels)
        rows = [r for r in rows if int(r["level"]) in keep]
    if heldout_per_level <= 0:
        return rows, []
    eps: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        eps[int(r["level"])].add(r["episode"])
    held = set()
    for lv, es in eps.items():
        es = sorted(es)                                # episode ids start with the recording time
        if len(es) > heldout_per_level:                # never hold out a level's only episodes
            held.update(es[-heldout_per_level:])
    return [r for r in rows if r["episode"] not in held], [r for r in rows if r["episode"] in held]


def slices_of(r: dict) -> list[str]:
    out = []
    if r.get("start"):
        out.append("start")
    if r.get("hazard"):
        out.append("hazard")
    if r.get("hazard_jump"):
        out.append("hazard_jump")
    if r.get("transition"):
        out.append("transition")
    prev = intent(r["history"][-1]["action"]) if r.get("history") else ("-", False)
    if intent(r["action"]) != prev:
        out.append("change")
    if r.get("msg"):
        out.append("msg")
    return out or ["steady"]


def pick_eval(rows: list[dict], per_slice: int, seed: int = 0) -> list[dict]:
    """Up to per_slice samples for every slice (a sample may count toward several slices). Deterministic."""
    rng = random.Random(seed)
    order = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(order)
    count: dict[str, int] = defaultdict(int)
    out = []
    for r in order:
        sl = slices_of(r)
        if any(count[s] < per_slice for s in sl):
            out.append(r)
            for s in sl:
                count[s] += 1
    return out


# ------------------------------------------------------------------ scoring

def score_item(model, item: dict, tokenizer, grammar, im_end_id: int, max_new: int,
               free_think: bool | None = None) -> dict:
    """Teacher-forced CE + greedy constrained decode for one rendered sample (batch 1, no grad).
    When the target contains a spatial CoT (or free_think=True), generates from the start of the assistant turn
    (unconstrained inside <think>, grammar-constrained after </think>) so the ground-truth CoT never leaks into
    the action metrics, and also scores CoT role/dir/cell accuracy."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    from action_grammar import constrained_tail
    from train_sft import model_forward

    target_ids, mask_ids = item["target_ids"], item["mask_ids"]
    logits = model_forward(model, item).float()
    lse_full = torch.logsumexp(logits, -1)
    picked = logits.gather(1, target_ids[:, None])[:, 0]
    ce_full = lse_full - picked
    has = mask_ids[:, 0] >= 0
    sub = logits.gather(1, mask_ids.clamp(min=0)).masked_fill(mask_ids < 0, float("-inf"))
    ce_mask = torch.logsumexp(sub, -1) - picked
    ce = torch.where(has, ce_mask, ce_full)
    free = has & (mask_ids[:, 1] >= 0) if mask_ids.shape[1] > 1 else torch.zeros_like(has)
    out = {"ce": float(ce.mean()), "act_nll": float(ce[free].sum()),
           "cot_n": 0.0, "cot_role": 0.0, "cot_dir": 0.0, "cot_cell": 0.0}

    tgt = tokenizer.decode(target_ids.tolist(), skip_special_tokens=False)
    tgt_cot = sf.parse_spatial_cot(tgt)
    use_free = (tgt_cot is not None) if free_think is None else bool(free_think)

    if not bool(has.any()):
        return out | {"intent": 0.0, "first": 0.0, "exact": 0.0, "move": 0.0, "dir_n": 0.0, "dir": 0.0}
    n_t = target_ids.numel()
    ids = item["input_ids"]
    # When CoT is present, start generation right after <think> (token 1 of target) so CoT is self-generated.
    a = 1 if (use_free and n_t > 1) else int(has.nonzero()[0, 0])
    cut = ids.shape[1] - n_t + a
    prefix = ids[:, :cut]
    gen_inputs = {}
    for k, v in item.items():
        if k in ("input_ids", "attention_mask", "target_ids", "target_w", "mask_ids", "active_mask", "t0", "target_len", "sample_w"):
            continue
        if hasattr(v, "dim") and v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == ids.shape[1]:
            v = v[:, :cut]                              # per-token side inputs (e.g. mm_token_type_ids)
        gen_inputs[k] = v

    class Constrain(LogitsProcessor):
        def __call__(self, input_ids, scores):
            gen_txt = tokenizer.decode(input_ids[0, cut:].tolist(), skip_special_tokens=False)
            tail = constrained_tail(gen_txt) if use_free else gen_txt
            if tail is None:
                return scores                           # still inside <think> (unconstrained)
            allowed = [im_end_id] if grammar.complete(tail) else grammar.allowed(tail)
            if not allowed:
                allowed = [im_end_id]
            m = torch.full_like(scores, float("-inf"))
            m[:, allowed] = 0
            return scores + m

    gen = model.generate(input_ids=prefix, attention_mask=torch.ones_like(prefix), **gen_inputs,
                         max_new_tokens=max_new, do_sample=False, logits_processor=LogitsProcessorList([Constrain()]),
                         eos_token_id=im_end_id, pad_token_id=im_end_id, use_cache=True)
    pred = tokenizer.decode(gen[0, cut:].tolist(), skip_special_tokens=False)
    if tgt_cot is not None:
        pc = sf.parse_spatial_cot(pred)
        out["cot_n"] = 1.0
        if pc is not None:
            out["cot_role"] = float(pc["role"] == tgt_cot["role"])
            out["cot_dir"] = float(pc["dir"] == tgt_cot["dir"])
            out["cot_cell"] = float(pc["cell"] == tgt_cot["cell"])
    pg, tg = groups(pred), groups(tgt)
    p_move, t_move = bool(pg) and intent_of(pg) != ("-", False), intent_of(tg) != ("-", False)
    both = p_move and t_move
    out |= {"move": float(bool(pg) and p_move == t_move), "dir_n": float(both),
            "dir": float(both and intent_of(pg)[0] == intent_of(tg)[0])}
    return out | {"intent": float(bool(pg) and intent_of(pg) == intent_of(tg)),
                  "first": float(bool(pg) and intent_of(pg[:1]) == intent_of(tg[:1])),
                  "exact": float(bool(pg) and pg == tg)}


def make_callback(eval_sets: dict[str, list[dict]], dataset_cls, processor, labeller, height: int, out_dir: Path,
                  every: int, max_new: int = 48, crop: bool = False):
    """eval_sets: name -> rows. dataset_cls(rows, processor, labeller, height) renders like the trainer does."""
    import torch
    import torch.distributed as dist
    from transformers import TrainerCallback

    keys = [(name, s, m) for name in eval_sets for s in SLICES + ("all",) for m in METRICS]
    data = {name: (dataset_cls(rows, processor, labeller, height, crop=crop), [slices_of(r) for r in rows])
            for name, rows in eval_sets.items()}
    tok = processor.tokenizer
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    done: set[int] = set()

    def run(model, state):
        if state.global_step in done:
            return
        done.add(state.global_step)
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        dev = next(model.parameters()).device
        acc = defaultdict(float)
        was_training = model.training
        model.eval()
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for name, (ds, sls) in data.items():
                for i in range(rank, len(ds), world):
                    item = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in ds[i].items()}
                    r = score_item(model, item, tok, labeller.grammar, im_end_id, max_new)
                    for s in sls[i] + ["all"]:
                        acc[(name, s, "n")] += 1
                        for m in METRICS[1:]:
                            acc[(name, s, m)] += r[m]
        if was_training:
            model.train()
        # float64 sums; only put them on the model device when NCCL needs it (MPS has no float64)
        vec = torch.tensor([acc[k] for k in keys], dtype=torch.float64, device=dev if world > 1 else "cpu")
        if world > 1:
            dist.all_reduce(vec)
        if rank == 0:
            tot = dict(zip(keys, vec.tolist()))
            res = {"step": state.global_step, "epoch": state.epoch}
            for name in eval_sets:
                for s in SLICES + ("all",):
                    n = tot[(name, s, "n")]
                    if n:
                        d = {"n": int(n)} | {m: round(tot[(name, s, m)] / n, 4) for m in METRICS[1:]
                                             if m not in ("dir_n", "dir", "cot_n", "cot_role", "cot_dir", "cot_cell")}
                        dn = tot[(name, s, "dir_n")]
                        d |= {"dir_n": int(dn), "dir": round(tot[(name, s, "dir")] / dn, 4) if dn else None}
                        cn = tot[(name, s, "cot_n")]
                        if cn:
                            d |= {"cot_n": int(cn), "cot_role": round(tot[(name, s, "cot_role")] / cn, 4),
                                  "cot_dir": round(tot[(name, s, "cot_dir")] / cn, 4),
                                  "cot_cell": round(tot[(name, s, "cot_cell")] / cn, 4)}
                        res[f"{name}/{s}"] = d
            with open(out_dir / "eval_slices.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            brief = {k: (v["intent"], v["act_nll"]) for k, v in res.items() if isinstance(v, dict) and k.endswith("/all")}
            print(f"[slice-eval] step {state.global_step} intent/act_nll {brief}", flush=True)

    class SliceEval(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            if state.global_step == 0:
                run(model, state)

        def on_step_end(self, args, state, control, model=None, **kw):
            if every and state.global_step % every == 0:
                run(model, state)

        def final(self, model, state):
            """Call on every rank after trainer.train() returns (not from on_train_end: on 2026-12-07 the
            end-of-training all_reduce got out of step with the trainer's own collectives and returned garbage)."""
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            run(model, state)

    return SliceEval()


def summary_table(path: Path) -> str:
    """Markdown table of intent accuracy per slice over the eval lines in eval_slices.jsonl."""
    lines = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if not lines:
        return ""
    cols = [k for k in lines[-1] if isinstance(lines[-1][k], dict)]
    head = "| step | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    rows = "".join(f"| {l['step']} | " + " | ".join(
        f"{l[c]['intent']:.2f}" if c in l else "" for c in cols) + " |\n" for l in lines)
    return head + rows


if __name__ == "__main__":                       # print the split/eval sizes for a config without a model
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--levels", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--heldout", type=int, default=1)
    ap.add_argument("--per-slice", type=int, default=48)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    tr, ho = split_rows(rows, [int(x) for x in a.levels.split(",")], a.heldout)
    ev = pick_eval(ho, a.per_slice)
    cnt = defaultdict(int)
    for r in ev:
        for s in slices_of(r):
            cnt[s] += 1
    print(json.dumps({"train_rows": len(tr), "train_expanded": sum(int(r.get("repeat", 1)) for r in tr),
                      "heldout_rows": len(ho), "heldout_episodes": sorted({r["episode"] for r in ho}),
                      "eval_rows": len(ev), "eval_slices": dict(cnt)}, indent=1))
