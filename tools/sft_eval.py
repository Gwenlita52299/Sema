"""Held-out split, sliced decision metrics, CCG-10 closed-form probabilities, and grounding checks for SEMA v3.1 SFT.

Supports both:
  - Legacy single-image SFT evaluation (`tests/test_sft_eval.py` 100% backwards-compatible).
  - SEMA v3.1 uniform `[Global_t (448x320), Ego_t (256x256)]` dual-scale evaluation:
      * Closed-form 2-branch `CCG-10` action distribution `Pi_act(c | h_t)` via `tools/ccg10.py`
        (`ccg10_acc`, `ccg10_nll`, `ccg10_entropy`, `prohibit_jump_lock_rate`).
      * Compact single-line v3.1 CoT (`role@c,r [haz:...] aim:<subgoal>@c,r`) parsing, 0% airborne
        `go:?` audit, and 100% `aim <-> CCG-10` consistency verification.
      * `tools/mech_validator.py` grounding checks (valid message rate, false `DONE`/`RELEASE` rate).
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402

SLICES = ("start", "hazard", "hazard_jump", "transition", "change", "msg", "counterfactual", "silent_neg", "steady")
LEGACY_SLICES = ("start", "hazard", "hazard_jump", "transition", "change", "msg", "steady")
METRICS = (
    "n", "ce", "act_nll", "intent", "first", "exact", "move", "dir_n", "dir",
    "cot_n", "cot_role", "cot_dir", "cot_cell",
    "ccg10_n", "ccg10_acc", "ccg10_nll", "ccg10_entropy", "cot_aligned", "airborne_go_q",
)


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

def split_rows(
    rows: list[dict],
    levels: list[int] | None,
    heldout_per_level: int,
    *,
    enforce_no_holdout_levels: bool = False,
) -> tuple[list[dict], list[dict]]:
    if enforce_no_holdout_levels:
        for r in rows:
            cs.assert_not_holdout(int(r["level"]), allow_holdout=False)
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
        es = sorted(es)
        if len(es) > heldout_per_level:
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
    if r.get("is_counterfactual"):
        out.append("counterfactual")
    if r.get("is_silent_negative"):
        out.append("silent_neg")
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


# ------------------------------------------------------------------ closed-form CCG-10 2-branch probabilities

def ccg10_action_probs_from_model(
    model,
    prefix_inputs: dict[str, Any],
    trie: ccg10.CCG10TokenTrie,
    *,
    sep_id: int | None = None,
) -> list[float]:
    """Exact closed-form 10-way probability distribution `Pi_act(c | h_t)` via the 2-branch token trie.

    `prefix_inputs` must end right after `</think>` (if `sep_id` is provided, it is fed before the trie's
    common prefix). Uses `ccg10.CachedDecoder` so each branch evaluation takes a single cached forward pass
    (only 1 root forward + up to 3 branch forwards to compute all 10 probabilities exactly!).
    """
    import torch

    base_dec = ccg10.CachedDecoder(model, prefix_inputs)
    _ = base_dec.feed()  # prime prompt cache

    def _log_softmax_allowed(logits_1d, allowed_ids: Sequence[int]) -> list[float]:
        idx = torch.tensor(list(allowed_ids), dtype=torch.long)
        sub = logits_1d.detach().float().cpu()[idx]
        lsm = torch.log_softmax(sub, dim=-1)
        return lsm.tolist()

    def branch_logprobs(prefix_tokens: tuple[int, ...], allowed_next: tuple[int, ...]) -> list[float]:
        # Re-run cleanly from prefix_inputs + optional sep_id + prefix_tokens (only 2-4 calls total).
        dec = ccg10.CachedDecoder(model, prefix_inputs)
        logits = dec.feed()
        feed_ids = ([sep_id] if sep_id is not None else []) + list(prefix_tokens)
        if feed_ids:
            logits = dec.feed(feed_ids)
        return _log_softmax_allowed(logits, allowed_next)

    probs = trie.action_probs(branch_logprobs)
    tot = sum(probs)
    return [p / tot for p in probs] if tot > 0 else [0.1] * 10


def ccg10_action_probs_from_fn(
    trie: ccg10.CCG10TokenTrie,
    branch_logits_fn: Callable[[tuple[int, ...], tuple[int, ...]], Sequence[float]],
) -> list[float]:
    """Closed-form 10-way probabilities from a pure `branch_logits_fn(prefix, allowed_ids) -> raw_logits`."""
    def _branch_lp(prefix: tuple[int, ...], allowed: tuple[int, ...]) -> list[float]:
        logits = [float(x) for x in branch_logits_fn(prefix, allowed)]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        lse = m + math.log(sum(exps))
        return [x - lse for x in logits]

    probs = trie.action_probs(_branch_lp)
    tot = sum(probs)
    return [p / tot for p in probs] if tot > 0 else [0.1] * 10


def ccg10_metrics_from_probs(probs: Sequence[float], target_action_id: int) -> dict[str, float]:
    """Compute top-1 accuracy, NLL, and entropy from closed-form CCG-10 probabilities."""
    if len(probs) != 10:
        raise ValueError(f"expected 10 CCG-10 probs, got {len(probs)}")
    eps = 1e-12
    pred = max(range(10), key=lambda i: probs[i])
    p_true = max(float(probs[int(target_action_id)]), eps)
    ent = -sum(float(p) * math.log(max(float(p), eps)) for p in probs if p > 0)
    return {
        "pred_id": float(pred),
        "ccg10_acc": float(pred == int(target_action_id)),
        "ccg10_nll": float(-math.log(p_true)),
        "ccg10_entropy": float(ent),
        "prohibit_jump_lock_risk": float(ccg10.has_prohibit_jump_lock_risk(ccg10.ccg10_slots(pred))),
    }


# ------------------------------------------------------------------ CoT + mech_validator grounding checks

def _parse_any_cot(text: str) -> dict[str, Any] | None:
    """Parse v3.1 `role@c,r [haz:...] aim:<subgoal>@c,r` first, falling back to legacy `go:` CoT."""
    v3 = gtd.parse_v3_cot(text)
    if v3 is not None:
        return v3
    return sf.parse_spatial_cot(text)


def audit_predictions_grounding(
    records: Sequence[dict[str, Any]],
    *,
    sidecars: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit predicted CoT/CCG-10 alignment and `mech_validator.py` message grounding across evaluation records.

    Each record may contain:
      - `level`, `role`, `pred_text` (or `pred_action`, `pred_cot`, `pred_msg`),
      - optional `steps`, `emit_step`, `task_info` for full 4-stage `mech_validator` verification.
    """
    n_total = len(records)
    n_ccg10_valid = 0
    n_jump_lock = 0
    n_airborne_go_q = 0
    n_cot_aligned = 0
    n_cot_present = 0

    n_msgs = 0
    n_msgs_valid = 0
    n_done_rel = 0
    n_false_done_rel = 0
    reports = {"total": 0, "wrong_state": 0, "not_seen": 0}
    reasons: dict[str, int] = defaultdict(int)

    for rec in records:
        pred_text = rec.get("pred_text") or ""
        action_str = rec.get("pred_action")
        if not action_str and pred_text:
            m = sf.ACTION_RE.search(pred_text)
            action_str = m.group(0) if m else ""
        aid = ccg10.parse_ccg10_id(action_str or "")
        if aid is not None:
            n_ccg10_valid += 1
            if ccg10.has_prohibit_jump_lock_risk(ccg10.ccg10_slots(aid)):
                n_jump_lock += 1

        cot = rec.get("pred_cot")
        if cot is None and pred_text:
            head = pred_text[: pred_text.rfind("</think>")] if "</think>" in pred_text else pred_text
            lines = [ln.strip() for ln in head.replace("<think>", "").splitlines() if ln.strip() and not ln.strip().startswith("<msg>")]
            cot = lines[0] if lines else None
        if cot:
            n_cot_present += 1
            if "go:?" in cot:
                n_airborne_go_q += 1
            if aid is not None:
                ok, _ = gtd.verify_cot_ccg10_alignment(cot, aid, action_str or "")
                if ok:
                    n_cot_aligned += 1

        msg = rec.get("pred_msg")
        if msg is None and pred_text:
            msg = sf.extract_msg(pred_text)
        if msg:
            n_msgs += 1
            parsed = mv.parse_msg_header(msg)
            mtype = parsed["type"] if parsed else None
            if mtype in ("DONE", "READY", "RELEASE"):
                n_done_rel += 1
            steps = rec.get("steps")
            lv = int(rec.get("level", 1))
            sc = (sidecars or {}).get(lv)
            if sc is None and steps is not None:
                try:
                    import sidecar_events as se_mod
                    sc = se_mod.load_sidecar(lv)
                except Exception:
                    sc = {}
            if steps is not None and sc is not None:
                vres = mv.validate_message(
                    msg,
                    rec.get("role", "fb"),
                    int(rec.get("emit_step", 0)),
                    steps,
                    sc,
                    task_info=rec.get("task_info"),
                    conflict=rec.get("conflict"),
                )
                if mtype == "REPORT":
                    reports["total"] += 1
                    reports["wrong_state"] += vres.stages.get("state_true") is False
                    reports["not_seen"] += not vres.stages.get("sender_sees_it")
                if vres.valid:
                    n_msgs_valid += 1
                else:
                    reasons[vres.reason] += 1
                    if mtype in ("DONE", "READY", "RELEASE"):
                        n_false_done_rel += 1
            elif parsed is not None:
                n_msgs_valid += 1
            else:
                reasons["malformed_header"] += 1

    return {
        "n_records": n_total,
        "ccg10_valid_rate": round(n_ccg10_valid / max(1, n_total), 4),
        "prohibit_jump_lock_rate": round(n_jump_lock / max(1, n_total), 4),
        "cot_present": n_cot_present,
        "cot_ccg10_aligned_rate": round(n_cot_aligned / max(1, n_cot_present), 4) if n_cot_present else None,
        "airborne_go_q_rate": round(n_airborne_go_q / max(1, n_cot_present), 4) if n_cot_present else 0.0,
        "n_msgs": n_msgs,
        "msg_valid_rate": round(n_msgs_valid / max(1, n_msgs), 4) if n_msgs else None,
        "n_done_release": n_done_rel,
        "false_done_release_rate": round(n_false_done_rel / max(1, n_done_rel), 4) if n_done_rel else 0.0,
        "reports": reports,
        "invalid_reasons": dict(reasons),
    }


# ------------------------------------------------------------------ scoring

def score_item(
    model,
    item: dict,
    tokenizer,
    grammar,
    im_end_id: int,
    max_new: int,
    free_think: bool | None = None,
    *,
    ccg10_gate: ccg10.CCG10ActionGate | None = None,
    think_end_id: int | None = None,
) -> dict:
    """Teacher-forced CE + greedy constrained decode + closed-form CCG-10 probabilities for one rendered sample."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    from action_grammar import constrained_tail
    from train_sft import META_KEYS, model_forward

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
    out: dict[str, float] = {
        "ce": float(ce.mean()), "act_nll": float(ce[free].sum()),
        "cot_n": 0.0, "cot_role": 0.0, "cot_dir": 0.0, "cot_cell": 0.0,
        "ccg10_n": 0.0, "ccg10_acc": 0.0, "ccg10_nll": 0.0, "ccg10_entropy": 0.0,
        "cot_aligned": 0.0, "airborne_go_q": 0.0,
    }

    tgt = tokenizer.decode(target_ids.tolist(), skip_special_tokens=False)
    tgt_cot = _parse_any_cot(tgt)
    tgt_act_m = sf.ACTION_RE.search(tgt)
    tgt_ccg10 = ccg10.parse_ccg10_id(tgt_act_m.group(0)) if tgt_act_m else None
    use_free = (tgt_cot is not None) if free_think is None else bool(free_think)

    if not bool(has.any()):
        return out | {"intent": 0.0, "first": 0.0, "exact": 0.0, "move": 0.0, "dir_n": 0.0, "dir": 0.0}

    n_t = target_ids.numel()
    ids = item["input_ids"]
    a = 1 if (use_free and n_t > 1) else int(has.nonzero()[0, 0])
    cut = ids.shape[1] - n_t + a
    prefix = ids[:, :cut]
    gen_inputs = {}
    for k, v in item.items():
        if k in ("input_ids", "attention_mask") or k in META_KEYS:
            continue
        if hasattr(v, "dim") and v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == ids.shape[1]:
            v = v[:, :cut]
        gen_inputs[k] = v

    # Closed-form CCG-10 2-branch action probability evaluation (when gate is available & target is CCG-10)
    if ccg10_gate is not None and think_end_id is not None and tgt_ccg10 is not None:
        te_rel = next((j for j, tid in enumerate(target_ids.tolist()) if tid == think_end_id), None)
        if te_rel is not None:
            te_cut = ids.shape[1] - n_t + te_rel + 1
            p_in = {"input_ids": ids[:, :te_cut]}
            for k, v in item.items():
                if k in ("input_ids", "attention_mask") or k in META_KEYS:
                    continue
                if hasattr(v, "dim") and v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == ids.shape[1]:
                    p_in[k] = v[:, :te_cut]
                else:
                    p_in[k] = v
            probs = ccg10_action_probs_from_model(model, p_in, ccg10_gate.trie, sep_id=ccg10_gate.sep_id)
            cm = ccg10_metrics_from_probs(probs, tgt_ccg10)
            out.update(ccg10_n=1.0, ccg10_acc=cm["ccg10_acc"], ccg10_nll=cm["ccg10_nll"], ccg10_entropy=cm["ccg10_entropy"])

    if ccg10_gate is not None and think_end_id is not None:
        proc = ccg10.make_ccg10_logits_processor(ccg10_gate, think_end_id, [im_end_id], prompt_len=cut)
        lp_list = LogitsProcessorList([proc])
    else:
        class Constrain(LogitsProcessor):
            def __call__(self, input_ids, scores):
                gen_txt = tokenizer.decode(input_ids[0, cut:].tolist(), skip_special_tokens=False)
                tail = constrained_tail(gen_txt) if use_free else gen_txt
                if tail is None:
                    return scores
                allowed = [im_end_id] if grammar.complete(tail) else grammar.allowed(tail)
                if not allowed:
                    allowed = [im_end_id]
                m = torch.full_like(scores, float("-inf"))
                m[:, allowed] = 0
                return scores + m
        lp_list = LogitsProcessorList([Constrain()])

    gen = model.generate(
        input_ids=prefix, attention_mask=torch.ones_like(prefix), **gen_inputs,
        max_new_tokens=max_new, do_sample=False, logits_processor=lp_list,
        eos_token_id=im_end_id, pad_token_id=im_end_id, use_cache=True,
    )
    pred = tokenizer.decode(gen[0, cut:].tolist(), skip_special_tokens=False)
    if tgt_cot is not None:
        pc = _parse_any_cot(pred)
        out["cot_n"] = 1.0
        if "go:?" in pred:
            out["airborne_go_q"] = 1.0
        if pc is not None:
            out["cot_role"] = float(pc["role"] == tgt_cot["role"])
            out["cot_dir"] = float(pc["dir"] == tgt_cot["dir"])
            out["cot_cell"] = float(pc["cell"] == tgt_cot["cell"])
        pred_act_m = sf.ACTION_RE.search(pred)
        pred_aid = ccg10.parse_ccg10_id(pred_act_m.group(0)) if pred_act_m else None
        head_lines = [ln.strip() for ln in pred.split("</think>")[0].replace("<think>", "").splitlines()
                      if ln.strip() and not ln.strip().startswith("<msg>")]
        if pred_aid is not None and head_lines:
            ok, _ = gtd.verify_cot_ccg10_alignment(head_lines[0], pred_aid, pred_act_m.group(0))
            out["cot_aligned"] = float(ok)

    pg, tg = groups(pred), groups(tgt)
    p_move, t_move = bool(pg) and intent_of(pg) != ("-", False), intent_of(tg) != ("-", False)
    both = p_move and t_move
    out |= {
        "move": float(bool(pg) and p_move == t_move),
        "dir_n": float(both),
        "dir": float(both and intent_of(pg)[0] == intent_of(tg)[0]),
    }
    return out | {
        "intent": float(bool(pg) and intent_of(pg) == intent_of(tg)),
        "first": float(bool(pg) and intent_of(pg[:1]) == intent_of(tg[:1])),
        "exact": float(bool(pg) and pg == tg),
    }


def make_callback(
    eval_sets: dict[str, list[dict]],
    dataset_cls,
    processor,
    labeller,
    height: int,
    out_dir: Path,
    every: int,
    max_new: int = 48,
    crop: bool = False,
):
    """TrainerCallback scoring stratified eval slices with dual-scale + CCG-10 closed-form metrics."""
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
                    r = score_item(
                        model, item, tok, labeller.grammar, im_end_id, max_new,
                        ccg10_gate=getattr(labeller, "ccg10_gate", None),
                        think_end_id=getattr(labeller, "think_end_id", None),
                    )
                    for s in sls[i] + ["all"]:
                        acc[(name, s, "n")] += 1
                        for m in METRICS[1:]:
                            acc[(name, s, m)] += r[m]
        if was_training:
            model.train()
        vec = torch.tensor([acc[k] for k in keys], dtype=torch.float64, device=dev if world > 1 else "cpu")
        if world > 1:
            dist.all_reduce(vec)
        if rank == 0:
            tot = dict(zip(keys, vec.tolist()))
            res = {"step": state.global_step, "epoch": state.epoch}
            special = {"dir_n", "dir", "cot_n", "cot_role", "cot_dir", "cot_cell",
                       "ccg10_n", "ccg10_acc", "ccg10_nll", "ccg10_entropy", "cot_aligned", "airborne_go_q"}
            for name in eval_sets:
                for s in SLICES + ("all",):
                    n = tot[(name, s, "n")]
                    if n:
                        d = {"n": int(n)} | {
                            m: round(tot[(name, s, m)] / n, 4)
                            for m in METRICS[1:] if m not in special
                        }
                        dn = tot[(name, s, "dir_n")]
                        d |= {"dir_n": int(dn), "dir": round(tot[(name, s, "dir")] / dn, 4) if dn else None}
                        cn = tot[(name, s, "cot_n")]
                        if cn:
                            d |= {
                                "cot_n": int(cn),
                                "cot_role": round(tot[(name, s, "cot_role")] / cn, 4),
                                "cot_dir": round(tot[(name, s, "cot_dir")] / cn, 4),
                                "cot_cell": round(tot[(name, s, "cot_cell")] / cn, 4),
                                "cot_aligned": round(tot[(name, s, "cot_aligned")] / cn, 4),
                                "airborne_go_q": round(tot[(name, s, "airborne_go_q")] / cn, 4),
                            }
                        gn = tot[(name, s, "ccg10_n")]
                        if gn:
                            d |= {
                                "ccg10_n": int(gn),
                                "ccg10_acc": round(tot[(name, s, "ccg10_acc")] / gn, 4),
                                "ccg10_nll": round(tot[(name, s, "ccg10_nll")] / gn, 4),
                                "ccg10_entropy": round(tot[(name, s, "ccg10_entropy")] / gn, 4),
                            }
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
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            run(model, state)

    return SliceEval()


def summary_table(path: Path) -> str:
    lines = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if not lines:
        return ""
    cols = [k for k in lines[-1] if isinstance(lines[-1][k], dict)]
    head = "| step | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    rows = "".join(f"| {l['step']} | " + " | ".join(
        f"{l[c]['intent']:.2f}" if c in l else "" for c in cols) + " |\n" for l in lines)
    return head + rows


def score_checkpoint(model_dir: str, eval_sets: dict[str, list[dict]], out: Path, device: str, dtype: str,
                     max_new: int) -> dict:
    """What the training callback measures, for a saved checkpoint. Returns the line added to `<out>/eval_slices.jsonl`."""
    from types import SimpleNamespace

    import torch
    import train_sft as ts
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=getattr(torch, dtype)).to(device).eval()
    labeller = ts.Labeller(processor.tokenizer, True, action_space="ccg10")
    out.mkdir(parents=True, exist_ok=True)
    cb = make_callback(eval_sets, ts.SFTDataset, processor, labeller, sf.IMAGE_HEIGHT, out, 0, max_new)
    cb.final(model, SimpleNamespace(global_step=0, epoch=None))
    return json.loads((out / "eval_slices.jsonl").read_text(encoding="utf-8").splitlines()[-1])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Show the held-out split of an SFT jsonl; with --model, score a checkpoint on it.")
    ap.add_argument("data")
    ap.add_argument("--levels", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--heldout", type=int, default=1)
    ap.add_argument("--per-slice", type=int, default=48)
    ap.add_argument("--model", help="v3.1 checkpoint to score (one history turn, as it is served)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--prompt-style", choices=("full", "compact", "v3"), default=pc.V31["prompt_style"], help="as in training")
    pc.add_unchecked_flag(ap)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", type=Path, help="with --model: where eval_slices.jsonl goes")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    rows = [dict(r, prompt_style=a.prompt_style) for r in rows]
    tr, ho = split_rows(rows, [int(x) for x in a.levels.split(",")], a.heldout, enforce_no_holdout_levels=bool(a.model))
    ev = pick_eval(ho, a.per_slice)
    cnt = defaultdict(int)
    for r in ev:
        for s in slices_of(r):
            cnt[s] += 1
    print(json.dumps({
        "train_rows": len(tr),
        "train_expanded": sum(int(r.get("repeat", 1)) for r in tr),
        "heldout_rows": len(ho),
        "heldout_episodes": sorted({r["episode"] for r in ho}),
        "eval_rows": len(ev),
        "eval_slices": dict(cnt),
    }, indent=1))
    if a.model:
        if not a.out:
            ap.error("--model needs --out")
        pc.check_checkpoint(a.model, pc.contract(a.prompt_style, True, 1, "dual"), unchecked=a.unchecked_prompt)
        sets = {"train": pick_eval(tr, a.per_slice), "heldout": ev}
        print(json.dumps(score_checkpoint(a.model, {k: v for k, v in sets.items() if v}, a.out, a.device, a.dtype,
                                          a.max_new_tokens), indent=1))
