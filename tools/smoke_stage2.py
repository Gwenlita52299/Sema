"""The parts of scripts/smoke_stage2.sh that are not a tool of their own.

    python tools/smoke_stage2.py setup  --run DIR --model DIR --device cpu --scale tiny     training configs of this run
    python tools/smoke_stage2.py batch  --run DIR                                           the fixed batch to overfit
    python tools/smoke_stage2.py report --run DIR                                           check the results, write report.md

`report` ends with 1 unless every step ran and did what it is there to show. None of it is a Stage 2 acceptance test.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

NOTE = "试跑，不可用于训练或结论"
OVERFIT_STEPS = {"tiny": 10, "small": 20}


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def setup(run: Path, model: str, device: str, scale: str, full: bool) -> None:
    import smoke_models as sm

    settings = {"note": NOTE, "model": model, "device": device, "scale": scale, "full_params": full}
    f = run / "settings.json"
    if f.exists() and json.loads(f.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{run} holds a run with other settings; start with --fresh, or choose another --run")
    common = {
        "allow_smoke_data": True, "verify_reload": True, "device": device, "num_workers": 0, "warmup_ratio": 0,
        "dtype": "float32",
        "bf16_autocast": sm.bf16_autocast(device),
    }
    configs = {
        "check": {"model": model, "data": f"{run}/stage1/packed_sema.jsonl", "output_dir": f"{run}/check"},
        "check_merged": {"model": model, "data": f"{run}/merged/packed_sema.jsonl", "output_dir": f"{run}/check_merged"},
        "tiny": {"model": f"{run}/tiny_model", "data": f"{run}/stage1/packed_sema.jsonl", "output_dir": f"{run}/tiny",
                 "max_samples": 4, "max_steps": 8, "save_steps": 4, "logging_steps": 1, "grad_accum": 2, "lr": 3e-3},
        # On <= 16 GB only the language layers fit with AdamW in float32; the vision tower and the embeddings stay as they are.
        "overfit": {"model": model, "data": f"{run}/fixed_batch.jsonl", "output_dir": f"{run}/overfit",
                    "max_steps": OVERFIT_STEPS[scale], "save_steps": 10**6, "logging_steps": 1, "grad_accum": 1, "lr": 1e-4,
                    "freeze_vision": not full, "freeze_embeddings": not full},
    }
    (run / "configs").mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(settings, indent=1, ensure_ascii=False), encoding="utf-8")
    (run / "NOT_FOR_TRAINING").write_text(NOTE + "\n", encoding="utf-8")
    for name, c in configs.items():
        (run / "configs" / f"{name}.json").write_text(json.dumps({**common, **c}, indent=1), encoding="utf-8")


def fixed_batch(run: Path) -> None:
    """One packed chunk in which a role sends a request: action, CoT and message tokens are all in the loss."""
    chunks = read_jsonl(run / "stage1" / "packed_sema.jsonl")
    ch = next((c for c in chunks if any((s["msg"] or "").startswith("NEED") for s in c["steps"])), None)
    if ch is None:
        raise SystemExit("no chunk with a request")
    (run / "fixed_batch.jsonl").write_text(json.dumps(ch, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"fixed batch: {ch['chunk_id']}, {len(ch['steps'])} steps")


def last_json(log: str, key: str) -> dict[str, Any]:
    """The last one-line JSON object with `key` in a log."""
    hits = [m for m in re.findall(r"^\{.*\}\s*$", log.replace("\r", "\n"), re.M) if f'"{key}"' in m]
    return json.loads(hits[-1]) if hits else {}


def max_weight_difference(a: Path, b: Path) -> float:
    from safetensors.torch import load_file

    x, y = load_file(a / "model.safetensors"), load_file(b / "model.safetensors")
    if x.keys() != y.keys():
        return float("inf")
    return max((x[k] - y[k]).abs().max().item() for k in x)


def check(run: Path) -> list[tuple[str, bool, str]]:
    """(step, does it show what it should, what it showed)"""
    out: list[tuple[str, bool, str]] = []
    log = lambda n: (run / "logs" / f"{n}.log").read_text(encoding="utf-8", errors="replace")  # noqa: E731
    js = lambda p: json.loads((run / p).read_text(encoding="utf-8"))  # noqa: E731

    s = js("stage1/summary.json")
    out.append(("stage1", s["not_for_training"] and s["twin_pairs"] > 0 and s["cot_ccg10_aligned_rate"] == 1.0
                and not s["airborne_go_q_rate"] and not s["holdout_touched"],
                f"{s['env_steps']} 步，{s['main_samples']} 条主样本，{s['twin_pairs']} 组孪生（{s['twin_samples']} 条），CoT 与动作一致率 {s['cot_ccg10_aligned_rate']}"))
    c = {**last_json(log("check"), "checked"), **last_json(log("check"), "audited_chunks")}
    out.append(("check", c.get("audited_chunks", 0) == c.get("checked", -1) and c.get("messages", 0) > 0,
                f"{c.get('audited_chunks')} 块逐 token 核对，{c.get('turns')} 轮，监督 {c.get('supervised_tokens')} token，最长 {c.get('tokens_max')} token"))
    diff = max_weight_difference(run / "tiny/final", run / "tiny_resumed/final")
    out.append(("tiny_resume", diff == 0.0, f"中断后续训与不中断的权重最大差 {diff}"))
    h = [x for x in js("overfit/log_history.json") if "loss" in x]
    rel = last_json(log("overfit"), "reload_max_logit_diff").get("reload_max_logit_diff")
    finite = all(x["loss"] == x["loss"] and abs(x["loss"]) < 1e9 for x in h)
    out.append(("overfit", finite and h[-1]["loss"] < 0.5 * h[0]["loss"] and rel == 0.0,
                f"loss {h[0]['loss']:.3f} → {h[-1]['loss']:.3f}（{len(h)} 步），重载后 logits 最大差 {rel}"))
    e = read_jsonl(run / "sft_eval/eval_slices.jsonl")[-1]["train/all"]
    out.append(("sft_eval", e["ccg10_n"] == e["n"] > 0, f"{e['n']} 条，ce {e['ce']}，ccg10_nll {e['ccg10_nll']}"))
    ep = js("play/summary.json")["episodes"][0]
    legal = not any(ep["errors"].get(k) for k in ("request", "unparsed", "illegal_keys", "not_ccg10"))
    cuts = log("play.serve").count("reasoning cut")
    out.append(("play", legal and ep["steps"] > 0, f"L{ep['level']} 走 {ep['steps']} 步，{2 * ep['steps']} 次请求，其中 {cuts} 次思考段被截断并补上 </think>，错误 {ep['errors']}"))
    d = js("dagger/summary.json")
    # The teacher is untrained: a takeover has to happen, and what is no recovery has to be counted and leave no samples.
    out.append(("dagger", d["takeovers"] > 0 and d["samples"] == 2 * d["recovery_steps"] and d["not_for_training"] and not d["failed_loads"]
                and (d["accepted"] == d["takeovers"] or bool(d["reject_reasons"])),
                f"{d['episodes']} 局，触发 {d['triggers']}，接管 {d['takeovers']} 次，合格 {d['accepted']} 次，{d['samples']} 条纠偏样本，"
                f"拒绝 {d['rejected_steps']} 步，原因 {d['reject_reasons']}"))
    m = js("merged/merged_r1_merge_summary.json")
    a = last_json(log("check_merged"), "audited_chunks")
    out.append(("merge", m["recovery_samples"] == s["twin_samples"] + d["samples"] and a.get("audited_chunks", 0) > 0
                and a.get("turns") == m["total_samples"],
                f"合并后 {m['total_samples']} 条，重新打包并逐 token 核对 {a.get('audited_chunks')} 块"))
    v = js("voi/voi_summary.json")
    fit = v.get("critic") or {}
    hs = sorted((v.get("gate") or {}).get("per_horizon") or {})
    out.append(("voi", v["not_for_conclusions"] and hs == sorted(["8", "32", "64", "tau_event"])
                and fit["critic_loss_total"] < fit["critic_loss_initial"],
                f"{v['events']} 个事件，结论“{v['gate']['verdict']}”（{v['events_with_effect']} 个 ΔJ≠0），H={hs}，Critic 损失 {fit['critic_loss_initial']:.3f} → {fit['critic_loss_total']:.3f}"))
    return out


def report(run: Path) -> int:
    rows = check(run)
    steps = sorted((json.loads(p.read_text(encoding="utf-8")) for p in (run / "steps").glob("*.json")), key=lambda r: r["started_at"])
    lines = [f"# Stage 2 / 2.5 链路试跑（{NOTE}）", "", f"{platform.platform()}，设置 {(run / 'settings.json').read_text(encoding='utf-8')}", "",
             "| 环节 | 结果 | 实测 |", "|---|---|---|"]
    lines += [f"| {n} | {'通过' if ok else '**未通过**'} | {what} |" for n, ok, what in rows]
    lines += ["", "| 命令 | 耗时 s | 峰值内存 MB |", "|---|---|---|"]
    lines += [f"| {s['name']} | {s['seconds']} | {s['peak_mb']} |" for s in steps if s["name"] != "report"]
    text = "\n".join(lines) + "\n"
    (run / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(ok for _, ok, _ in rows) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("setup", "batch", "report"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scale", choices=tuple(OVERFIT_STEPS), default="tiny")
    ap.add_argument("--full-params", action="store_true")
    a = ap.parse_args()
    if a.what == "setup":
        setup(a.run, a.model, a.device, a.scale, a.full_params)
    elif a.what == "batch":
        fixed_batch(a.run)
    else:
        return report(a.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
