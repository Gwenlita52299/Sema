"""Stage 3 sampling in the real game with several pages and batch sizes: is it the same, and how much faster is it?

    python tools/bench_sampler.py --config results/smoke_stage3/cpu-tiny/configs/rl_tiny.json --settings 1x1 2x4 4x8 --group 4 \
        --cap 12 --out results/bench_sampler

Every setting PAGESxBATCH plays the same group (ctde_rollout.collect_group, forks included, `verify_forks` off: it plays every fork
twice). `1x1` asks for one answer at a time and is what the others are compared with: the token ids of every answer, its log
probabilities, and what every message was worth. Prints and writes answers per second. The numbers are those of this machine
and this model; they say nothing about a GPU.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def compare(ref: list, got: list) -> dict:
    """Two groups, episode by episode."""
    answers = same = 0
    worst = 0.0
    voi = []
    for (a, _), (b, _) in zip(ref, got):
        for x, y in zip(a["steps_log"], b["steps_log"]):
            for r in ("fb", "wg"):
                if x[r].get("token_ids") is None:
                    continue
                answers += 1
                if x[r]["token_ids"] == y[r]["token_ids"]:
                    same += 1
                    worst = max([worst, *(abs(p - q) for p, q in zip(x[r]["logps"], y[r]["logps"]))])
        ma, mb = a["critic"]["messages"], b["critic"]["messages"]
        voi.append(len(ma) == len(mb) and all((m["msg"], m["reason"], m["forked"]) == (n["msg"], n["reason"], n["forked"])
                                              and abs(m["voi"] - n["voi"]) < 1e-3 for m, n in zip(ma, mb)))
    return {"answers": answers, "same_tokens": same, "max_logp_diff": worst, "episodes_with_the_same_voi": sum(voi),
            "same_length": [len(a["steps_log"]) for a, _ in ref] == [len(b["steps_log"]) for b, _ in got]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="a config of train_grpo.py")
    ap.add_argument("--settings", nargs="+", default=["1x1", "2x4", "4x8"], help="PAGESxBATCH")
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--repeat", type=int, default=1, help="play every setting so often, in turns; the fastest counts")
    ap.add_argument("--wait-ms", type=float, help="rollout_batch_wait_ms; default: what the config says")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="bfloat16: autocast, as in training")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import batch_sampler as bs
    import critic_ccg as cc
    import ctde_rollout as cr
    import live_env
    import rl_grpo as rg
    import train_grpo as tg
    import voi_estimator as ve
    from train_sft import Labeller

    cfg = tg.load_config(a.config, {"group_size": a.group, "cap": a.cap, "verify_forks": False,
                                    **({} if a.wait_ms is None else {"rollout_batch_wait_ms": a.wait_ms})})
    device = torch.device(cfg.device)
    proc = AutoProcessor.from_pretrained(cfg.model)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model, dtype=torch.float32, use_kernels=False).to(device).eval()
    lab = Labeller(proc.tokenizer, action_mask=True, action_space="ccg10")
    torch.manual_seed(cfg.seed)
    critic = cc.CCGPrivilegedCritic(state_dim=cc.AugmentedStateEncoder().dim, hidden_dim=cfg.critic_hidden_dim).to(device)
    rows, groups = [], {}
    for rep in range(a.repeat):
        for s in a.settings:
            pages, batch = map(int, s.split("x"))
            out = a.out / s
            shutil.rmtree(out, ignore_errors=True)
            est = ve.OnlineVoIEstimator(ve.VoIConfig(h_star=cfg.voi_h_star, max_extra_rollout_ratio=cfg.voi_max_extra_ratio,
                                                     enforce_rollout_budget=True), critic=critic)
            with bs.BatchService(batch, cfg.rollout_batch_wait_ms) as service, live_env.LivePool(pages) as pool:
                policy = bs.BatchedPolicy(service, bs.BatchedCCG10(
                    model, lab.ccg10_gate, lab.think_end_id, rg._tokenizer_eos_ids(proc.tokenizer), temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens, bf16_autocast=a.dtype == "bfloat16", pad_id=proc.tokenizer.pad_token_id or 0),
                    proc, image_loader=cr.open_image)
                for i in range(pages):                     # starting the browsers is not sampling
                    pool.open(i, cfg.smoke_level or cfg.levels[0], 0)
                t0, report = time.perf_counter(), {}
                group = cr.collect_group(pool, cfg.smoke_level or cfg.levels[0], cfg, policy, None, critic, est, out, 0, device, report)
                took = time.perf_counter() - t0
                rows.append({"setting": s, "repeat": rep, "seconds": round(took, 2), "answers": policy.calls, "tokens": policy.tokens,
                             "answers_per_s": round(policy.calls / took, 3), "forks": est.fork_count, "fork_steps": est.total_fork_steps,
                             "main_steps": est.total_main_steps, **{k: v for k, v in service.stats().items() if k != "batch_shrunk"}, **report})
            groups.setdefault(s, group)
            print(json.dumps(rows[-1]), flush=True)
    best = {s: max(r["answers_per_s"] for r in rows if r["setting"] == s) for s in a.settings}
    base = a.settings[0]
    res = {"dtype": a.dtype, "torch_threads": torch.get_num_threads(), "wait_ms": cfg.rollout_batch_wait_ms, "group": a.group, "cap": a.cap, "rows": rows,
           "speedup": {s: round(best[s] / best[base], 2) for s in a.settings},
           "against_" + base: {s: compare(groups[base], groups[s]) for s in a.settings[1:]}}
    (a.out / f"bench_{a.dtype}_wait{cfg.rollout_batch_wait_ms:g}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
