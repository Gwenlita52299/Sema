"""Stages 2 to 4 of the small strict-v3.3 run (scripts/smoke_v33.sh): configs, small batches, and what came out about REPORT.

    python tools/smoke_v33.py setup  --run results/v33_smoke --model models/GameScaling-0.8B-S3
    python tools/smoke_v33.py batch  --run results/v33_smoke
    python tools/smoke_v33.py matrix --run results/v33_smoke
    python tools/smoke_v33.py report --run results/v33_smoke

Interfaces only: nothing here says how good a model or a teacher is.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import sema_format as sf  # noqa: E402
import smoke_stage3 as s3  # noqa: E402
import strict_v3 as sv  # noqa: E402

NOTE = "试跑，不可用于训练或结论"
# At the first request of the reference on level 27 Fireboy stands at the gate that may be turned round, and Watergirl, who operates it, is
# not told where it is: the same REPORT is true or false by theta from the one, and not seen from the other.
LEVEL = 27
GATE = "white platform @5,6"


def setup(run: Path, model: str) -> None:
    import smoke_models as sm

    autocast = sm.bf16_autocast("cpu")
    sft = {"allow_smoke_data": True, "device": "cpu", "num_workers": 0, "warmup_ratio": 0, "dtype": "float32", "bf16_autocast": autocast,
           "save_steps": 10**6, "logging_steps": 1, "grad_accum": 1}
    rl = {**{k: v for k, v in json.loads((ROOT / "configs/rl/ctde_ccg_v3.json").read_text()).items() if k != "_note"},
          "device": "cpu", "conflict_mechanism": "mech2", "allow_smoke_model": True, "smoke_level": LEVEL, "smoke_ref_prefix": True,
          "verify_forks": True, "smoke_partners": s3.PARTNERS, "save_every": 1, "keep_rollout_frames": True, "group_size": 4,
          "rollout_workers": 2, "voi_max_extra_ratio": 10.0, "max_tokens": 96}
    configs = {
        "check": {**sft, "model": model, "data": f"{run}/stage1/packed_sema.jsonl", "output_dir": f"{run}/check"},
        "check_merged": {**sft, "model": model, "data": f"{run}/merged/packed_sema.jsonl", "output_dir": f"{run}/check_merged"},
        # On 16 GB only the language layers fit with AdamW in float32; the vision tower and the embeddings stay as they are.
        "sft_real": {**sft, "model": model, "data": f"{run}/batch_real.jsonl", "output_dir": f"{run}/sft_real", "max_steps": 6, "lr": 1e-4,
                     "freeze_vision": True, "freeze_embeddings": True, "verify_reload": True},
        "sft_tiny": {**sft, "model": f"{run}/tiny_model", "data": f"{run}/batch_tiny.jsonl", "output_dir": f"{run}/sft_tiny", "max_steps": 160,
                     "lr": 6e-3, "logging_steps": 20, "gradient_checkpointing": False},
        "rl_tiny": {**rl, "model": f"{run}/sft_tiny_sharp", "output_dir": f"{run}/rl_tiny", "bf16_autocast": False, "lr": 1e-4, "cap": 10,
                    "voi_h_star": 5, "num_iterations": 3},
        "rl_real": {**rl, "model": f"{run}/sft_real/final", "output_dir": f"{run}/rl_real", "bf16_autocast": autocast, "trainable_last_layers": 2,
                    "lr": 1e-5, "cap": 3, "voi_h_star": 2, "num_iterations": 1, "group_size": 2, "gradient_checkpointing": False,
                    "rollout_workers": 1, "rollout_batch_size": 1},
    }
    for c in configs.values():
        if "stage" in c:
            c["ref_model"] = c["frozen_sft_partner"] = c["model"]
    (run / "configs").mkdir(parents=True, exist_ok=True)
    (run / "NOT_FOR_TRAINING").write_text(NOTE + "\n", encoding="utf-8")
    for name, c in configs.items():
        (run / "configs" / f"{name}.json").write_text(json.dumps(c, indent=1), encoding="utf-8")


def single(c: dict[str, Any], i: int, msg: str | None, n: int) -> dict[str, Any]:
    """Step i of a packed chunk as a chunk of its own, with another message or none."""
    s, before = dict(c["steps"][i]), ([*c["prefix_steps"][-1:], *c["steps"]])[i if c["prefix_steps"] else max(0, i - 1)]
    s["msg"] = msg
    return {**c, "chunk_id": f"{c['chunk_id']}/{s['t']}/{n}", "chunk_size": 1, "prefix_steps": [before], "steps": [s], "t_start": s["t"], "t_end": s["t"]}


def batches(run: Path) -> None:
    chunks = s3.read_jsonl(run / "stage1" / "packed_sema.jsonl")
    said = lambda c, i: c["steps"][i]["msg"] or ""  # noqa: E731
    find = lambda ok: next((c, i) for c in chunks for i in range(len(c["steps"])) if (i or c["prefix_steps"]) and ok(c, i))  # noqa: E731
    # The real model: a chunk of four steps with a REPORT in it.
    real = next(c for c in chunks if len(c["steps"]) == 4 and any(said(c, i).startswith("REPORT") for i in range(4)))
    (run / "batch_real.jsonl").write_text(json.dumps(real, ensure_ascii=False) + "\n", encoding="utf-8")
    # The tiny model, which RL starts from: it is to say both REPORTs about one gate, and nothing. All to one prompt: with a silent step of
    # its own it learns the prompts by heart, and is silent at every other one. The texts are put in here.
    c, i = find(lambda c, i: c["level"] == LEVEL and said(c, i).startswith("REPORT"))
    rows = [single(c, i, msg, n) for n, msg in enumerate((f"REPORT {GATE} closed", f"REPORT {GATE} open", None, None))]
    (run / "batch_tiny.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(real["chunk_id"], [said(real, k) for k in range(4)], "|", [x["steps"][0]["msg"] for x in rows])


def matrix(run: Path) -> None:
    cfg = json.loads((run / "configs" / "rl_tiny.json").read_text(encoding="utf-8"))
    ckpt = f"{run}/rl_tiny/checkpoint-iter-0003"
    start = next(f for f in sorted((run / "rl_tiny" / "rollouts").glob("iter_*/*_g*.json")))
    steps = json.loads(start.read_text(encoding="utf-8"))["prefix"]["steps"]
    c = {"note": NOTE, "device": "cpu", "dtype": "float32", "max_tokens": 96, "temperature": 1.0, "levels": [LEVEL], "mechanisms": ["mech2"],
         "seeds": [0], "episodes": 2, "cap": steps + 8, "teacher": str(run.parent / "trial_teachers"), "trial_teachers": True,
         "prefix": {str(LEVEL): [str(start), steps]},
         "models": {**{b: ckpt for b in ("sema", "no_comm", "equal_compute_no_comm", "sham_comm", "frozen_comm_rule_rl", "prompt_evolved")},
                    "sft_dagger": cfg["model"]}}
    (run / "configs" / "matrix.json").write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")


def rl_reports(rl: Path) -> dict[str, Any]:
    """Every REPORT the policy said, against the game's own record and the scenario, and what the estimator made of it."""
    out: dict[str, Any] = {"messages": 0, "reports": 0, "verdicts": Counter(), "disagree": [], "forked": 0, "forks_replayed": 0, "voi": [],
                           "opened_a_task": 0, "heard_after": 0}
    for f in sorted((rl / "rollouts").glob("iter_*/L*_g*.json")):
        ep = json.loads(f.read_text(encoding="utf-8"))
        steps = {s["t"]: s for s in ep["steps_log"]}
        hidden = cs.ConflictConfig.from_dict(ep["conflict"])
        group = cs.select_mech2_flip_group(ep["level"])[0]
        for m in ep["critic"]["messages"]:
            out["messages"] += 1
            head = sf.parse_header(m["msg"]) or {}
            if head.get("type") != "REPORT":
                continue
            out["reports"] += 1
            gates = [d for d in steps[m["t"]]["mech"]["devices"] if d.get("g") == group and not d.get("trig")]
            truth = bool(gates[0]["state"]) == head["open"]
            named = f"REPORT {GATE}" == " ".join(m["msg"].split(":")[0].split()[:4])
            me = steps[m["t"]]["mech"]["chars"][m["role"]]
            far = min(math.dist((me["x"], me["y"]), (d["x"], d["y"])) for d in gates) > sv.RADIUS_PX
            want = "target_not_found" if not named else "report_not_seen" if far or group in hidden.hidden_gates(m["role"]) else "ok" if truth else "false_report"
            out["verdicts"][f"{m['reason']}"] += 1
            if m["reason"] != "duplicate_within_window" and (m["reason"] if m["invalid"] else "ok") != want:
                out["disagree"].append([f.name, m["t"], m["role"], m["msg"], m["reason"], want])
            if m["forked"]:
                out["forked"] += 1
                out["voi"].append(round(m["voi"], 5))
                out["forks_replayed"] += all(m["check"].get(k) for k in ("same_start", "same_rewards", "same_critic_states", "same_tokens", "same_pictures"))
        out["opened_a_task"] += sum(e.get("event") == "enqueued" and "REPORT" in str(e.get("msg")) for e in ep["queue_log"])
        out["heard_after"] += sum(e.get("event") == "report" for e in ep["queue_log"])
    return {**out, "verdicts": dict(out["verdicts"])}


def report(run: Path) -> int:
    out: dict[str, Any] = {}
    for name in ("rl_tiny", "rl_real"):
        if (run / name / "metrics.jsonl").exists():
            ms = s3.read_jsonl(run / name / "metrics.jsonl")
            out[name] = {**rl_reports(run / name), "iterations": len(ms), "check": s3.check_rl(run / name, run / ("sft_tiny_sharp" if name == "rl_tiny" else "sft_real/final"))}
    if (run / "matrix" / "oral_summary.json").exists():
        s = json.loads((run / "matrix" / "oral_summary.json").read_text(encoding="utf-8"))
        out["matrix"] = json.loads((run / "matrix" / "run.json").read_text(encoding="utf-8"))["baselines"]
        out["matrix_reports"] = _find(s, "reports")
    (run / "report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return int(any(out[k]["disagree"] for k in out if k.startswith("rl_")))


def _find(x: Any, key: str) -> list[Any]:
    if isinstance(x, dict):
        return [v for k, v in x.items() if k == key] + [h for v in x.values() for h in _find(v, key)]
    return [h for v in x for h in _find(v, key)] if isinstance(x, list) else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("setup", "batch", "sharpen", "matrix", "report"))
    ap.add_argument("--run", type=Path, default=Path("results/v33_smoke"))
    ap.add_argument("--model", default="models/GameScaling-0.8B-S3")
    a = ap.parse_args(argv)
    if a.what == "report":
        return report(a.run)
    setup(a.run, a.model) if a.what == "setup" else {"batch": batches, "sharpen": s3.sharpen, "matrix": matrix}[a.what](a.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
