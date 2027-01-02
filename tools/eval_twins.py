"""Stage 2 gate: how much more likely a student takes the teacher's action because the message arrived (`Delta P >= +0.50`).

    python tools/eval_twins.py results/sft/v33_twins_heldout/stage1_twins.jsonl --model checkpoints/sft_v33/final --device cuda --out results/eval/twins

Each twin of Stage 1 is asked once in both branches: at the first step at which the teacher of the receiver acts differently. The pictures
and the history up to there must be the same bytes in both branches; a twin where they are not is counted and left out. P is the closed-form
probability of the ten actions after the model's own reasoning, averaged over `--samples` answers (the same seeds in both branches).

Use twins of other episodes than those of the training data: make them with another `--seed` of gen_teacher_data.py. REPORTs are most of
the twins, so the result is given by kind of message too; "(no label)": the gate still looked the other way when it was said.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import counterfactual as cf  # noqa: E402
import prompt_contract as pc  # noqa: E402

FRAMES = ("global_image", "ego_image")


def pictures(row: dict[str, Any]) -> list[bytes]:
    return [(ROOT / x[k]).read_bytes() for x in (*(row["history"] or [])[-pc.V31["history"]:], row["current"]) for k in FRAMES]


def pairs_of(rows: Sequence[dict[str, Any]], manifest: Sequence[dict[str, Any]], same: Callable[[dict, dict], bool] | None = None
             ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One question for each twin, and how many twins had none."""
    same = same or (lambda a, b: pictures(a) == pictures(b))
    by: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cs.assert_not_holdout(int(r["level"]), allow_holdout=False)
        by[r["twin_id"]][r["id"].split("/")[-3]][int(r["t"])] = r
    out, left = [], Counter()
    for m in manifest:
        a, b = (by[m["twin_id"]][m[k]] for k in ("branch_a_label", "branch_b_label"))
        t = next((t for t in sorted(set(a) & set(b)) if a[t]["ccg10_id"] != b[t]["ccg10_id"]), None)
        if t is None:
            left["the same actions in the steps that both have"] += 1
        elif not same(a[t], b[t]):
            left["the pictures differ before the actions do"] += 1
        else:
            out.append({"twin_id": m["twin_id"], "kind": m["msg_a"].split()[0] + (" (no label)" if m.get("trigger_unlabelled") else ""), "sample_deliver": a[t], "sample_drop": b[t]})
    return out, dict(left)


def model_probs(path: str, device: str, dtype: str, samples: int, max_tokens: int, unchecked: bool) -> Callable[..., list[float]]:
    import ccg10
    import matrix_runner as mr
    import torch
    from serve_gamescaling_mps import _convert_messages

    p = mr.Policy(path, {**mr.DEFAULTS, "device": device, "dtype": dtype, "max_tokens": max_tokens, "prompt_unchecked": unchecked})

    def probs(messages: list[dict[str, Any]], _row: dict[str, Any]) -> list[float]:
        inputs = p.processor.apply_chat_template(
            _convert_messages(messages + [{"role": "assistant", "content": "<think>"}]), tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=False, continue_final_message=True).to(p.model.device)
        total = [0.0] * 10
        for seed in range(samples):
            record: dict[str, Any] = {}
            with torch.inference_mode():
                ccg10.generate_ccg10(p.model, inputs, p.gate, p.think_end, p.eos, temperature=1.0, max_new_tokens=max_tokens, seed=seed,
                                     close_think=True, record=record)
            if record["pi_act"] is None:
                raise RuntimeError("an answer without an action")
            total = [x + y / samples for x, y in zip(total, record["pi_act"])]
        return total

    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twins", type=Path, help="stage1_twins.jsonl; twins_manifest.jsonl lies next to it")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-pairs", type=int)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    pc.add_unchecked_flag(ap)
    a = ap.parse_args(argv)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]  # noqa: E731
    rows = read(a.twins)
    pairs, left = pairs_of(rows, read(a.twins.with_name("twins_manifest.jsonl"))[:a.max_pairs])
    if not pairs:
        raise SystemExit(f"no twin to ask about: {left}")
    res = cf.evaluate_twin_pairs(pairs, model_probs(a.model, a.device, a.dtype, a.samples, a.max_tokens, a.unchecked_prompt))
    kinds = defaultdict(list)
    for p, r in zip(pairs, res["pairs"]):
        r["kind"] = p["kind"]
        kinds[p["kind"]].append(r["delta_p"])
    res.update(left_out=left, by_kind={k: {"pairs": len(v), "mean_delta_p": round(sum(v) / len(v), 4)} for k, v in kinds.items()}, model=a.model)
    if pc.is_smoke(a.model) or any(r.get("not_for_training") for r in rows):
        res.update(stage2_gate_pass=None, note="试跑，不作结论")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "twins.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
