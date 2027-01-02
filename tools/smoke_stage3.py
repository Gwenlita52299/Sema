"""The parts of scripts/smoke_stage3.sh that are not a tool of their own.

    python tools/smoke_stage3.py setup   --run DIR --model DIR --device cpu     the configs of this run
    python tools/smoke_stage3.py batch   --run DIR                              the chunks the start weights are fitted to
    python tools/smoke_stage3.py sharpen --run DIR                              the tiny start weights, less random
    python tools/smoke_stage3.py sampler --run DIR                              Other-Play and PLR over all 24 training levels
    python tools/smoke_stage3.py matrix  --run DIR                              the config of matrix_runner.py
    python tools/smoke_stage3.py report  --run DIR                              check the results, write report.md

`report` ends with 1 unless every step ran and did what it is there to show. None of it is a Stage 3 or 4 acceptance test.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from smoke_stage2 import NOTE, last_json, read_jsonl  # noqa: E402

LEVEL = 5
LAMBDAS = ("0", "0.05")                                    # one short update each, for the rate-distortion curve
PARTNERS = ["self_play", "frozen_sft", "historical"]       # one iteration each


SHARPER = 4.0                                              # the tiny model samples as if at temperature 1/4


def sharpen(run: Path) -> None:
    """Scale the last norm of the tiny start weights, and so all logits.

    A few minutes of fitting leave a random model a long tail over 248 thousand tokens: at temperature 1 most answers are
    noise, no message is ever well formed, and nothing downstream of a message runs. Sampling, reference and update all use
    the same scaled model, at temperature 1.
    """
    from safetensors.torch import load_file, save_file

    src, dst = run / "sft_tiny" / "final", run / "sft_tiny_sharp"
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.name != "model.safetensors":
            (dst / f.name).write_bytes(f.read_bytes())
    w = load_file(src / "model.safetensors")
    name = [k for k in w if k.endswith("language_model.norm.weight")]
    if len(name) != 1:
        raise SystemExit(f"which of these is the last norm? {name}")
    w[name[0]] = w[name[0]] * SHARPER
    save_file(w, dst / "model.safetensors", metadata={"format": "pt"})
    print(json.dumps({"scaled": name[0], "by": SHARPER}))


def setup(run: Path, model: str, device: str, scale: str) -> None:
    import smoke_models as sm

    settings = {"note": NOTE, "model": model, "device": device, "scale": scale}
    f = run / "settings.json"
    if f.exists() and json.loads(f.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{run} holds a run with other settings; start with --fresh, or choose another --run")
    small = scale == "small"
    autocast = sm.bf16_autocast(device)
    sft = {"allow_smoke_data": True, "verify_reload": False, "device": device, "num_workers": 0, "warmup_ratio": 0,
           "dtype": "float32", "bf16_autocast": autocast, "save_steps": 10**6, "logging_steps": 1, "grad_accum": 1,
           "data": f"{run}/fixed_batch.jsonl"}
    rl = {**{k: v for k, v in json.loads((ROOT / "configs/rl/ctde_ccg_v3.json").read_text()).items() if k != "_note"},
          "device": device, "bf16_autocast": autocast, "gradient_checkpointing": False, "conflict_mechanism": "none",
          "allow_smoke_model": True, "smoke_level": LEVEL, "smoke_ref_prefix": True, "verify_forks": True,
          "smoke_partners": PARTNERS, "num_iterations": 3, "save_every": 1, "keep_rollout_frames": True, "group_size": 2,
          "voi_max_extra_ratio": 10.0}                     # episodes of a few steps: every message is forked regardless
    configs = {
        "check": {**sft, "model": model, "data": f"{run}/stage1/packed_sema.jsonl", "output_dir": f"{run}/check"},
        "sft_tiny": {**sft, "model": f"{run}/tiny_model", "output_dir": f"{run}/sft_tiny", "max_steps": 240, "lr": 6e-3,
                     "logging_steps": 20, "gradient_checkpointing": False},
        "sft_real": {**sft, "model": model, "output_dir": f"{run}/sft_real", "max_steps": 20, "lr": 1e-4,
                     "freeze_vision": True, "freeze_embeddings": True},
        # Float32 throughout, so that a resumed run can be compared bit by bit.
        "rl_tiny": {**rl, "model": f"{run}/sft_tiny_sharp", "output_dir": f"{run}/rl_tiny", "bf16_autocast": False, "lr": 1e-4,
                    "cap": 40 if small else 12, "voi_h_star": 32 if small else 6, "max_tokens": 96, "gradient_checkpointing": True},
        "rl_real": {**rl, "model": f"{run}/sft_real/final", "output_dir": f"{run}/rl_real", "trainable_last_layers": 2,
                    "lr": 1e-5, "cap": 20 if small else 4, "voi_h_star": 32 if small else 3, "max_tokens": 96,
                    # In bf16 the other answers of a batch change the last bits and now and then a token, and a fork played again
                    # would not be the same: one answer at a time there.
                    **({"rollout_batch_size": 1} if autocast else {})},
    }
    configs["rl_replay"] = {**configs["rl_tiny"], "output_dir": f"{run}/rl_replay", "smoke_replay": f"{run}/rl_tiny"}
    for lam in LAMBDAS:
        configs[f"rl_lambda_{lam}"] = {**configs["rl_tiny"], "output_dir": f"{run}/rl_lambda_{lam}", "lambda_tok": float(lam), "num_iterations": 1}
    for c in configs.values():
        if "stage" in c:
            c["ref_model"] = c["frozen_sft_partner"] = c["model"]
    (run / "configs").mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(settings, indent=1, ensure_ascii=False), encoding="utf-8")
    (run / "NOT_FOR_TRAINING").write_text(NOTE + "\n", encoding="utf-8")
    for name, c in configs.items():
        (run / "configs" / f"{name}.json").write_text(json.dumps(c, indent=1), encoding="utf-8")


def fixed_batch(run: Path) -> None:
    """What the start weights are fitted to, so that they ask by themselves: the first request of the reference, and a silent step."""
    chunks = [c for c in read_jsonl(run / "stage1" / "packed_sema.jsonl") if not c.get("twin_id")]
    ask = next((c for c in chunks if any((s["msg"] or "").startswith("NEED") for s in c["steps"])), None)
    if ask is None:
        raise SystemExit("no chunk with a request")
    ts = [s["t"] for s in ask["steps"]]
    other = next(c for c in chunks if c["role"] != ask["role"] and [s["t"] for s in c["steps"]] == ts)
    # One step to a chunk, to choose two steps.
    single = [{**c, "chunk_id": f"{c['chunk_id']}/{s['t']}", "chunk_size": 1, "prefix_steps": [before], "steps": [s], "t_start": s["t"],
               "t_end": s["t"]} for c in (ask, other) for before, s in zip(c["prefix_steps"][-1:] + c["steps"], c["steps"])]
    # Two answers, asking and saying nothing. With an ACK among them the few steps of fitting mix its header with the request,
    # and the tiny model, which hardly looks at the prompt, answers too rarely with a request where asking is right.
    two = [next(c for c in single if (c["steps"][0]["msg"] or "").startswith("NEED")), single[-1]]
    (run / "fixed_batch.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in two), encoding="utf-8")
    for c in (ask, other):
        print(c["chunk_id"], [(s["t"], s["msg"]) for s in c["steps"]])


def sampler(run: Path) -> None:
    """Other-Play and PLR over all 24 training levels, without a game: no level may get more than 0.15."""
    import conflict_scenarios as cs
    import rl_grpo as rg

    rng, draws = random.Random(0), 4000
    pool = rg.OtherPlayPartnerPool("sft")
    pool.add_checkpoint("checkpoint-iter-0001")
    partners = Counter(pool.sample_partner(rng).mode for _ in range(draws))
    plr, top, levels = rg.PLRLevelSampler(), 0.0, Counter()
    for _ in range(1000):
        lv = plr.sample(rng)
        levels[lv] += 1
        plr.update(lv, 100.0 if lv == LEVEL else 0.0)      # one level that always looks best runs into the cap
        top = max(top, *plr.probs().values())
    out = {"partners": {k: v / draws for k, v in partners.items()}, "levels_drawn": len(levels), "max_prob_seen": top,
           "share_of_the_best_level": levels[LEVEL] / 1000, "holdout_drawn": sorted(set(levels) & set(cs.HOLDOUT_LEVELS))}
    (run / "sampler.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


def checkpoint(run: Path, name: str, i: int) -> str:
    return f"{run}/{name}/checkpoint-iter-{i:04d}"


def matrix(run: Path) -> None:
    """The config of matrix_runner.py. SEMA's two "seeds" are two checkpoints of the same run, which is no cross-seed result."""
    cfg = json.loads((run / "configs" / "rl_tiny.json").read_text(encoding="utf-8"))
    rl = {"0": checkpoint(run, "rl_tiny", 3), "1": checkpoint(run, "rl_tiny", 2)}
    start = next((run / "rl_tiny" / "rollouts").glob(f"iter_0000_L{LEVEL:02d}/*_g00.json"))
    c = {"note": NOTE, "device": cfg["device"], "dtype": cfg["dtype"], "max_tokens": cfg["max_tokens"], "temperature": 1.0,
         "prompt_style": "v3", "hist_actions": "full", "levels": [LEVEL], "mechanisms": ["mech1", "mech2"], "seeds": [0, 1],
         "episodes": 1, "cap": 10, "cross_seed": True, "teacher": f"{run}/teacher.pt",
         "prefix": {str(LEVEL): [str(start), json.loads(start.read_text())["prefix"]["steps"]]},
         "models": {**{b: rl for b in ("sema", "no_comm", "equal_compute_no_comm", "sham_comm", "frozen_comm_rule_rl", "prompt_evolved")},
                    "sft_dagger": cfg["model"]},
         "lambda_models": {lam: checkpoint(run, f"rl_lambda_{lam}", 1) for lam in LAMBDAS}}
    shutil.rmtree(run / "matrix", ignore_errors=True)      # episodes of earlier weights
    (run / "configs" / "matrix.json").write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")


def weights_differ(a: Path, b: Path) -> tuple[int, int, float]:
    """(tensors that differ, tensors, largest difference)"""
    from safetensors.torch import load_file

    x, y = load_file(a / "model.safetensors"), load_file(b / "model.safetensors")
    if x.keys() != y.keys():
        return -1, len(x), float("inf")
    d = [(x[k].float() - y[k].float()).abs().max().item() for k in x]
    return sum(v > 0 for v in d), len(d), max(d)


def state_differs(a: Any, b: Any) -> float:
    """Largest difference between two nested states of tensors and numbers; inf where the structure differs."""
    import torch

    if isinstance(a, torch.Tensor):
        return (a.float() - b.float()).abs().max().item() if a.shape == b.shape and a.numel() else float(a.shape != b.shape)
    if isinstance(a, dict):
        return max((state_differs(v, b[k]) for k, v in a.items()), default=0.0) if a.keys() == b.keys() else float("inf")
    if isinstance(a, (list, tuple)):
        return max((state_differs(x, y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else float("inf")
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(a - b)
    return 0.0 if a == b else float("inf")


def episodes_of(rl: Path) -> list[dict[str, Any]]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((rl / "rollouts").glob("iter_*/L*_g*.json"))]


def check_buckets(rl: Path, eps: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Hold the three buckets of every answer the learner sampled against its text. (answers, that spoke, that do not match)"""
    import ccg10
    import rl_grpo as rg
    import sema_format as sf
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(max(rl.glob("checkpoint-iter-*")))
    grammar, end = ccg10.build_gate(tok, "required")
    n = spoke = wrong = 0
    for e in eps:
        for step in e["steps_log"]:
            for role in ("fb", "wg"):
                ids = step[role].get("token_ids")
                if ids is None or step.get("partner") == role:
                    continue
                gate, msg = rg.comm_token_indices(ids, tok)
                start, allowed = rg._label_ccg10_tokens(ids, grammar, end)
                act = [j for j, c in enumerate(allowed) if c is not None and len(c) > 1]
                said = sf.extract_msg(tok.decode(ids)) or ""
                ok = not (set(gate) & set(msg) or set(act) & (set(gate) | set(msg))) and all(j >= start for j in act)
                ok &= len(gate) == (1 if said or end in ids else 0) and (not gate or tok.decode([ids[gate[0]]]).startswith("<"))
                ok &= tok.decode([ids[j] for j in msg]).strip().startswith(said) and bool(msg) == bool(said)
                ok &= len(act) in ((1, 2) if step[role]["action"] and not step[role]["no_action"] else (0, 1, 2))
                n, spoke, wrong = n + 1, spoke + bool(said), wrong + (not ok)
    return n, spoke, wrong


def check_rl(rl: Path, start: Path) -> tuple[bool, str]:
    ms, eps = read_jsonl(rl / "metrics.jsonl"), episodes_of(rl)
    msgs = [m for e in eps for m in e["critic"]["messages"]]
    forks = [m for m in msgs if m["forked"]]
    same = all(m["check"].get(k) for m in forks for k in ("same_start", "same_rewards", "same_critic_states", "same_tokens", "same_pictures"))
    last = max(rl.glob("checkpoint-iter-*"))
    changed, n, size = weights_differ(start, last)
    finite = all(abs(m[k]) < 1e9 for m in ms for k in ("loss_total", "grad_norm", "critic_loss_total", "kl_act", "kl_gate", "kl_msg"))
    replay = max(m["logp_replay_max_diff"] for m in ms)
    mean = sum(m["logp_replay_mean_diff"] * m["logp_replay_tokens"] for m in ms) / sum(m["logp_replay_tokens"] for m in ms)
    # Token by token with a cache against all at once: the same up to rounding. bf16 rounds logits near 20 to 1/8, so single
    # tokens differ by some 1e-2; `logp` repeats that comparison in float32.
    bf16 = json.loads((rl / "grpo_config.json").read_text())["bf16_autocast"]
    buckets = [sum(m[f"{b}_tokens"] for m in ms) for b in ("act", "gate", "msg")]
    ok = (finite and changed > 0 and bool(forks) and same and all(buckets) and [m["partner_mode"] for m in ms] == PARTNERS[:len(ms)]
          and buckets[1] + sum(m["no_action_steps"] for m in ms) >= sum(m["n_steps"] for m in ms))
    answers, spoke, wrong = check_buckets(rl, eps)
    ok = ok and wrong == 0 and 0 < spoke < answers and (mean < 5e-3 if bf16 else replay < 1e-4)
    voi = "、".join(f"{m['voi']:+.4f}" for m in forks[:4])
    return ok, (f"{len(ms)} 次迭代，搭档 {[m['partner_mode'] for m in ms]}；{len(msgs)} 条消息，{len(forks)} 条做了真实分叉（VoI {voi}），"
                f"分叉重放与主轨迹{'一致' if same else '**不一致**'}；动作/门控/内容 token {[int(b) for b in buckets]}，{answers} 条回答（{spoke} 条发言）逐条对照原文，{wrong} 条不符；"
                f"{changed}/{n} 个张量有变化，最大 {size:.2e}；重算 logprob 最大差 {replay:.1e}、平均差 {mean:.1e}（{'bf16' if bf16 else 'float32'}）；"
                f"没有动作的回答 {sum(e['errors'].get('no_action', 0) for e in eps)} 次")


def logp_precision(run: Path, answers: int = 2) -> None:
    """The longest recorded answers of the real model, scored as the sampler does and as the update does, in bf16 and float32."""
    import torch
    import ccg10
    import rl_grpo as rg
    import train_grpo as tg
    from train_sft import Labeller
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = tg.load_config(run / "configs" / "rl_real.json")
    proc = AutoProcessor.from_pretrained(cfg.model)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model, dtype=torch.float32, use_kernels=False).eval()
    group = tg.recorded_group(run / "rl_real" / "rollouts" / "iter_0000_L05")
    labeller = Labeller(proc.tokenizer, action_mask=True, action_space="ccg10")
    _, by_ep, _ = tg.build_group_batch(group, cfg, proc, labeller, cfg.grpo_cfg())
    steps = sorted((s for ss in by_ep.values() for s in ss), key=lambda s: -s.target_ids.numel())[:answers]
    diffs: dict[str, list[float]] = {"bf16": [], "float32": []}
    for st in steps:
        n, ids = st.target_ids.numel(), st.item["input_ids"][0].tolist()
        prompt = {k: v[:, :-n] if v.dim() == 2 and v.shape[1] == len(ids) else v for k, v in st.item.items()}
        for name, bf16 in (("bf16", True), ("float32", False)):
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=bf16):
                dec = ccg10.CachedDecoder(model, prompt)
                one = torch.stack([dec.feed()] + [dec.feed([t]) for t in ids[-n:-1]])
                whole = tg._make_forward_fn("cpu", bf16)(model, st.item, n)
            a, b = (rg.masked_token_logprobs(x, st.target_ids, st.mask_ids, temperature=cfg.temperature)[0] for x in (one, whole))
            diffs[name] += (a - b).abs().tolist()
    out = {"answers": len(steps), "tokens": len(diffs["bf16"]), **{k: {"max": max(v), "mean": sum(v) / len(v)} for k, v in diffs.items()}}
    (run / "logp_real.json").write_text(json.dumps(out), encoding="utf-8")
    print(out)


def check(run: Path) -> list[tuple[str, bool, str]]:
    import torch

    js = lambda p: json.loads((run / p).read_text(encoding="utf-8"))  # noqa: E731
    out = [("Stage 3，极小模型", *check_rl(run / "rl_tiny", run / "sft_tiny_sharp"))]
    load = lambda d, i, f: torch.load(run / d / f"checkpoint-iter-{i:04d}" / f, map_location="cpu", weights_only=False)  # noqa: E731
    critic = state_differs(*(load(d, 3, "critic.pt")["critic"] for d in ("rl_tiny", "rl_resumed")))
    last, before = (weights_differ(*(Path(checkpoint(run, d, i)) for d in ("rl_tiny", "rl_resumed")))[2] for i in (3, 1))
    tokens = [[s[r].get("token_ids") for e in episodes_of(run / d) for s in e["steps_log"] for r in ("fb", "wg")] for d in ("rl_tiny", "rl_resumed")]
    pictures = sum(f.read_bytes() != (run / "rl_resumed" / f.relative_to(run / "rl_tiny")).read_bytes() for f in (run / "rl_tiny").rglob("*.jpg"))
    said = "全部相同" if tokens[0] == tokens[1] else "**不同**"
    # Moving decoration starts when the page has loaded, at another moment each time; everything else is the same bit by bit.
    out.append(("Stage 3，中断后续训，重新采样", critic == 0 and tokens[0] == tokens[1] and (last == 0 or pictures > 0),
                f"第 1 次迭代后停下再续到第 3 次，与不中断相比：采样 token {said}，Critic 最大差 {critic}，策略权重最大差 {last:.1e}"
                f"（还没有续训的第 1 次迭代已差 {before:.1e}：{pictures} 张画面的装饰动画相位不同）"))
    pol, opt = weights_differ(Path(checkpoint(run, "rl_tiny", 3)), Path(checkpoint(run, "rl_replay", 3)))[2], state_differs(
        *(load(d, 3, "optimizer.pt") for d in ("rl_tiny", "rl_replay")))
    # Not the counts of steps played: a replay plays none.
    crit = state_differs(*({k: load(d, 3, "critic.pt")[k] for k in ("critic", "optimizer")} for d in ("rl_tiny", "rl_replay")))
    out.append(("Stage 3，中断后续训，同一批轨迹", pol == opt == crit == 0,
                f"读回不中断那次录下的轨迹和画面，第 1 次迭代后停下再续到第 3 次：策略权重最大差 {pol}，优化器 {opt}，Critic {crit}"))
    if (run / "rl_real" / "metrics.jsonl").exists():
        out.append(("Stage 3，真实 0.8B", *check_rl(run / "rl_real", run / "sft_real" / "final")))
        lp = js("logp_real.json")
        out.append(("Stage 3，真实 0.8B 的 logprob 用 float32 复算", lp["float32"]["max"] < 1e-4 and lp["tokens"] > 0,
                    f"{lp['answers']} 条真实回答 {lp['tokens']} 个 token，逐 token 走缓存与整段一次算：float32 最大差 {lp['float32']['max']:.1e}，"
                    f"bf16 最大差 {lp['bf16']['max']:.1e}、平均差 {lp['bf16']['mean']:.1e}，即差别来自 bf16 舍入"))
    s = js("sampler.json")
    out.append(("Other-Play 与 PLR 抽样", len(s["partners"]) == 3 and s["levels_drawn"] == 24 and s["max_prob_seen"] <= 0.15 + 1e-9
                and not s["holdout_drawn"], f"搭档 {s['partners']}；24 关抽到 {s['levels_drawn']} 关，单关概率最高 {s['max_prob_seen']:.4f}"))
    v = js("voi/voi_summary.json")["terminal_potential"]
    out.append(("终局势能对比", bool(v), json.dumps(v, ensure_ascii=False)[:600]))
    m, rep = js("matrix/run.json"), js("matrix/oral_summary.json")
    bl, al, d = m["baselines"], m["compute_alignment"], m["compute_alignment"]["per_decision"]
    said = [x for xs in m["sham_messages"].values() for x in xs]
    silent = [k for k in ("no_comm", "equal_compute_no_comm") if bl[k]["messages"]]
    out.append(("Stage 4，8 组对照", len(bl) == 8 and len({(str(x["condition"]), str(x["checkpoint"])) for x in bl.values()}) == 8 and not silent,
                "；".join(f"{k}：条件 {x['condition']}，消息 {x['messages']}" for k, x in bl.items())))
    out.append(("Stage 4，算力对齐", al["paired_decisions"] == al["with_equal_think_tokens"] > 0,
                f"配对的 {al['paired_decisions']} 次决策思考 token 数全部相同；每次决策前向次数 SEMA {d['sema']['forwards']}，对照 {d['equal_compute_no_comm']['forwards']}"))
    out.append(("Stage 4，假消息", bool(said) and all(x["said"] != x["sent"] for x in said),
                f"{len(said)} 条，例：{said[0]['said']!r} 发出 {said[0]['sent']!r}" if said else "没有消息可替换"))
    out.append(("Stage 4，统计与曲线", rep["rate_distortion_pareto"] is not None and rep["cross_seed_matrix"] is not None
                and (run / "matrix" / "rate_distortion.png").exists() and not rep["is_holdout_evaluation"], f"{m['episodes']} 局，未测量 {rep['not_measured']}"))
    return out


def report(run: Path) -> int:
    rows = check(run)
    steps = sorted((json.loads(p.read_text(encoding="utf-8")) for p in (run / "steps").glob("*.json")), key=lambda r: r["started_at"])
    text = "\n".join([
        f"# Stage 3 / 4 链路试跑（{NOTE}）", "", f"{platform.platform()}，设置 {(run / 'settings.json').read_text(encoding='utf-8')}", "",
        "| 环节 | 结果 | 实测 |", "|---|---|---|", *(f"| {n} | {'通过' if ok else '**未通过**'} | {what} |" for n, ok, what in rows), "",
        "| 命令 | 耗时 s | 峰值内存 MB |", "|---|---|---|", *(f"| {s['name']} | {s['seconds']} | {s['peak_mb']} |" for s in steps)]) + "\n"
    (run / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(ok for _, ok, _ in rows) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("setup", "batch", "sharpen", "sampler", "matrix", "logp", "report"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scale", choices=("tiny", "small"), default="tiny")
    a = ap.parse_args()
    if a.what == "setup":
        setup(a.run, a.model, a.device, a.scale)
    elif a.what == "batch":
        fixed_batch(a.run)
    elif a.what == "sharpen":
        sharpen(a.run)
    elif a.what == "sampler":
        sampler(a.run)
    elif a.what == "matrix":
        matrix(a.run)
    elif a.what == "logp":
        logp_precision(a.run)
    else:
        return report(a.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
