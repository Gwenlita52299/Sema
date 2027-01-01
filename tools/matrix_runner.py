"""Plays the Stage 4 matrix in the real game and writes the records that eval_matrix.py aggregates.

    python tools/matrix_runner.py --config matrix.json --out results/matrix/x                 # training levels only
    python tools/matrix_runner.py --config matrix.json --out results/matrix/x --allow-holdout # the final evaluation, once

config: {"models": {baseline: checkpoint or {seed: checkpoint}}, "teacher": directory of a Stage 0.5 run, or one checkpoint, "levels": [...],
"mechanisms": [...], "seeds": [...], "episodes": 1, "cap": null, "cross_seed": true, "lambda_models": {"0.01": checkpoint},
"device", "dtype", "max_tokens", "temperature", "prompt_style", "hist_actions", "note", "prefix": {level: [episode file, steps]}}

`oracle_comm` (the teacher) is played on training levels only, as the reference upper bound there. A holdout matrix has the other
seven baselines, takes no "teacher", and its CCR is "not measured". Training and holdout levels do not go into one config.

What makes the eight baselines different is in BASELINES. Checkpoints that baselines share are given twice in the config;
which ones were used is written to run.json. `equal_compute_no_comm` is paired: for every decision of the SEMA episode with
the same level, mechanism, seed and episode it writes exactly as many reasoning tokens as SEMA did there, and the mean of that
episode where SEMA's was over already. Finished episodes are kept in <out>/episodes, so a run that stops half way continues.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import json
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "tools", ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld", ROOT / "third_party/GameScaling"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import behavior_metrics as bm  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import eval_matrix as em  # noqa: E402
import eval_sema as es  # noqa: E402
import prompt_contract as pc  # noqa: E402
import rl_grpo as rg  # noqa: E402

# baseline -> condition of eval_sema.run_episode; None = the privileged teacher, which sees no pictures
BASELINES: dict[str, str | None] = {
    "sema": "sema",
    "no_comm": "no_comm",
    "equal_compute_no_comm": "equal_compute_no_comm",
    "sham_comm": "sham_comm",
    "frozen_comm_rule_rl": "frozen_rule",
    "prompt_evolved": "prompt_evolved",
    "sft_dagger": "sema",
    "oracle_comm": None,
}
DEFAULTS = {"episodes": 1, "cap": None, "cross_seed": False, "lambda_models": {}, "device": "cuda", "dtype": "bfloat16",
            "max_tokens": 256, "temperature": 1.0, **{k: pc.V31[k] for k in ("prompt_style", "hist_actions")},
            "prompt_unchecked": False, "note": "", "trial_teachers": False, "prefix": {}, "hiding": cs.HIDING_RULE}


def load_config(path: Path, allow_holdout: bool) -> dict[str, Any]:
    c = {**DEFAULTS, **json.loads(path.read_text(encoding="utf-8"))}
    missing = {"models", "levels", "mechanisms", "seeds"} - c.keys()
    if missing:
        raise SystemExit(f"{path}: missing {sorted(missing)}")
    for lv in c["levels"]:
        cs.assert_not_holdout(lv, allow_holdout=allow_holdout)
    if c["prefix"] and set(c["levels"]) & set(cs.HOLDOUT_LEVELS):
        raise SystemExit("an evaluation on holdout levels starts at the start of the level")
    if c["cap"] and any(c["cap"] <= n for _, n in c["prefix"].values()):
        raise SystemExit(f"{path}: 'cap' counts the steps of 'prefix' too, so no model would play a step")
    lacking = [b for b in BASELINES if BASELINES[b] is not None and b not in c["models"]]
    held = set(c["levels"]) & set(cs.HOLDOUT_LEVELS)
    if held and set(c["levels"]) - held:
        raise SystemExit(f"{path}: training and holdout levels in one matrix; oracle_comm is played on training levels only")
    if held and c["hiding"] == cs.HIDING_RULE and set(c["mechanisms"]) - {"none"}:
        raise SystemExit(f"{path}: {cs.HIDING_RULE} needs a list of operators, which holdout levels do not have; how they are tested is not "
                         f"decided. \"hiding\": \"{cs.PLAIN_FOG}\" plays them with the fog alone, and the results say so")
    if held and c.get("teacher"):
        raise SystemExit(f"{path}: 'teacher' is oracle_comm, which is not played on holdout levels; leave it out")
    if not held and not c.get("teacher"):
        lacking.append("oracle_comm (teacher)")
    if lacking:
        raise SystemExit(f"{path}: no checkpoint for {lacking}")
    return c


def model_of(c: dict[str, Any], baseline: str, seed: int) -> str:
    m = c["models"][baseline]
    return m[str(seed)] if isinstance(m, dict) else m


class Policy:
    """A model in this process, asked like the server of eval_sema.HttpPolicy; also says what the answer cost."""

    def __init__(self, path: str, c: dict[str, Any]):
        import ccg10
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        pc.check_checkpoint(path, pc.contract(c["prompt_style"], c["hist_actions"], pc.V31["history"], pc.V31["vision_mode"]),
                            unchecked=c["prompt_unchecked"])
        self.path, self.temperature, self.max_tokens = path, float(c["temperature"]), int(c["max_tokens"])
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=getattr(torch, c["dtype"]), use_kernels=False).to(c["device"]).eval()
        self.tok = self.processor.tokenizer
        self.gate, self.think_end = ccg10.build_gate(self.tok, "required")
        self.eos = rg._tokenizer_eos_ids(self.tok)
        self.lock = threading.Lock()
        self.budget: Callable[[int], int] | None = None    # request seed -> reasoning tokens
        self._no_msg = None

    def __call__(self, messages: list[dict], seed: int, *, active_task_ids=None, allow_msg: bool | None = None):
        import ccg10
        import torch
        from serve_gamescaling_mps import _convert_messages

        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            _convert_messages(messages + [{"role": "assistant", "content": "<think>"}]), tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=False, continue_final_message=True).to(self.model.device)
        hook = None
        if allow_msg is False:                             # no channel: `<msg>` cannot be written either
            if self._no_msg is None:
                from action_grammar import SemaGrammar
                self._no_msg = SemaGrammar(self.tok, allow_msg=False, ccg10_separator="required")
            hook = self._no_msg.score_hook_think
        budget = self.budget(seed) if self.budget else None
        with self.lock, torch.inference_mode():
            ids, stats = ccg10.generate_ccg10(
                self.model, inputs, self.gate, self.think_end, self.eos, temperature=self.temperature,
                max_new_tokens=self.max_tokens, seed=seed, score_hook=hook, close_think=budget is None, think_budget=budget)
        text = self.tok.decode(ids, skip_special_tokens=False)
        compute = {"seed": seed, "prompt_tokens": int(inputs["input_ids"].shape[1]), "new_tokens": len(ids),
                   "think_tokens": ids.index(self.think_end) if self.think_end in ids else len(ids), "budget": budget,
                   "forwards": stats["forwards"], "decisions": stats["decisions"], "think_closed": stats["think_closed"]}
        return text, time.perf_counter() - t0, None, {"token_ids": ids, "compute": compute}


class Models:
    """The last two checkpoints asked for (cross-seed pairs need two)."""

    def __init__(self, c: dict[str, Any]):
        self.c, self.loaded = c, OrderedDict()

    def __call__(self, path: str) -> Policy:
        if path in self.loaded:
            self.loaded.move_to_end(path)
        else:
            while len(self.loaded) >= 2:
                self.loaded.popitem(last=False)
            print(f"[matrix] loading {path}", flush=True)
            self.loaded[path] = Policy(path, self.c)
        self.loaded[path].budget = None
        return self.loaded[path]


def costs(ep: dict[str, Any]) -> list[dict[str, Any]]:
    return [s[r]["compute"] for s in ep["steps_log"] for r in ("fb", "wg") if s.get(r, {}).get("compute")]


def paired_budget(sema: dict[str, Any]) -> Callable[[int], int]:
    by_seed = {c["seed"]: c["think_tokens"] for c in costs(sema)}
    mean = round(sum(by_seed.values()) / len(by_seed))
    return lambda seed: by_seed.get(seed, mean)


def to_record(ep: dict[str, Any], *, baseline: str, mechanism: str, seed: int, level: int, tok: Any, **kw) -> em.EpisodeEvalRecord:
    msgs = [s[r]["msg"] for s in ep["steps_log"] for r in ("fb", "wg") if s.get(r, {}).get("msg")]
    keep = [{"t": s["t"], "pos": s.get("pos"), "mech": s.get("mech"), **{r: {"msg": (s.get(r) or {}).get("msg")} for r in ("fb", "wg")}}
            for s in ep["steps_log"]]
    raw = {"level": level, "outcome": ep["outcome"], "steps_log": keep, "queue_log": ep.get("queue_log") or [], "n_messages": len(msgs),
           "conflict": ep.get("conflict")}                 # who is not told what, and which groups are flipped: a REPORT is judged by it
    audit = bm.mech_validator_audit(raw)
    return em.EpisodeEvalRecord(
        baseline=baseline, mechanism=mechanism, seed=seed, level=level, success=ep["outcome"] == "success", steps=ep["steps"],
        comm_tokens=sum(rg.count_text_tokens(m, tok) for m in msgs), n_messages=len(msgs), died=ep["outcome"] == "death",
        false_done_release_count=audit["false_done_release_count"], done_release_total=audit["done_release_total"],
        grounding_pass_rate=audit["grounding_pass_rate"], raw_episode=raw, **kw)


class Runner:
    def __init__(self, c: dict[str, Any], out: Path, allow_holdout: bool):
        self.c, self.out, self.allow_holdout = c, out, allow_holdout
        self.models = Models(c)
        self.episodes = out / "episodes"
        self.episodes.mkdir(parents=True, exist_ok=True)
        self.mgr = None

    async def __aenter__(self) -> "Runner":
        from env.game_launcher import GameLauncher
        from record_demo import free_port

        self.launcher = GameLauncher("12_fireboy-and-watergirl", port=free_port())
        self.base = self.launcher.start()
        self.pool = cf.ThreadPoolExecutor(max_workers=2)
        return self

    async def __aexit__(self, *exc) -> None:
        self.pool.shutdown(wait=False)
        if self.mgr is not None:
            await self.mgr.close()
        self.launcher.stop()

    async def play(self, name: str, spec: em.MatrixCellSpec, k: int, condition: str, policy: Any) -> dict[str, Any]:
        """One episode of eval_sema.run_episode, or the one a run before this one finished."""
        from env.game_launcher import append_url_suffix
        from record_demo import make_manager

        f = self.episodes / f"{name}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        c = self.c
        seed = es.episode_seed(spec.seed, spec.level, k)
        url = append_url_suffix(self.base, f"?level={spec.level}&sema_seed={seed}&sema_clock=fixed")
        first = self.mgr is None
        if first:
            self.mgr = make_manager(url, None, 1280, 720)
            self.mgr.config.headless = True
        prefix = c["prefix"].get(str(spec.level), (None, 0))  # smoke runs only: start where there is something to say
        args = SimpleNamespace(
            comm="msg", condition=condition, view="occluded", vision_mode="dual", mechanism=spec.mechanism, clock="fixed",
            softlock="stop", cap=c["cap"], history=1, hist_actions=c["hist_actions"], image_height=320, crop_viewport=True,
            prompt_style=c["prompt_style"], temperature=c["temperature"], max_tokens=c["max_tokens"], action_space="ccg10",
            trace="basic", prefix=prefix[0], prefix_steps=prefix[1], prefix_keep=None, allow_holdout=self.allow_holdout)
        ep = await es.run_episode(self.mgr, url, spec.level, args, policy, first, self.pool, None, seed=seed,
                                  conflict_cfg=spec.to_conflict_config())
        ep["checkpoint"] = {r: p.path for r, p in policy.items()} if isinstance(policy, dict) else policy.path
        f.write_text(json.dumps(ep, ensure_ascii=False), encoding="utf-8")
        print(f"[matrix] {name}: {ep['outcome']} {ep['steps']} steps, {ep['n_messages']} messages, {ep['errors']}", flush=True)
        return ep


# Not how the teacher speaks in the data, in DAgger and in VoI, where its messages are drawn: do not compare the win rates.
TEACHER_MESSAGES = "always its first choice (in the training data they are drawn at the selected temperature; win rates do not compare)"


def play_teacher(c: dict[str, Any], specs: list[tuple[str, em.MatrixCellSpec, int]], out: Path) -> dict[str, dict[str, Any]]:
    """The oracle_comm cells. The teacher needs the level's DAG skeleton and live_env.py, which exist for training levels only."""
    import gen_teacher_data as gtd
    import live_env
    import torch
    import voi_offline as vo

    done, todo = {}, []
    for name, spec, k in specs:
        f = out / "episodes" / f"{name}.json"
        if f.exists():
            done[name] = json.loads(f.read_text(encoding="utf-8"))
        else:
            todo.append((name, spec, k))
    if not todo:
        return done
    threads = torch.get_num_threads()
    default = c["cap"] or gtd.DEFAULT_MAX_STEPS
    make = gtd.load_teacher(c["teacher"], max_steps=default, levels=sorted({spec.level for _, spec, _ in todo}),
                            trial=c["trial_teachers"])   # smoke runs only (gen_teacher_data.TRIAL_HELP)
    try:
        with live_env.LivePool(1) as pool:
            for name, spec, k in todo:
                seed, conflict = es.episode_seed(spec.seed, spec.level, k), spec.to_conflict_config()
                env = pool.open(0, spec.level, seed, conflict=conflict)
                _, info = vo.play_episode(env, vo.teacher_decider(env, *make(env, conflict), 0.0, draw=False), episode=name, k=0,
                                          max_steps=min(make.horizon(spec.level), c["cap"] or make.horizon(spec.level)), seed=seed, max_events=0)
                ep = {**info, "condition": "oracle_comm", "conflict": conflict.to_dict(), "teacher_messages": TEACHER_MESSAGES, "checkpoint": (make.manifest.get(str(spec.level)) or make.manifest["all"])["path"], "errors": {}, "n_messages": sum(
                    bool(s[r]["msg"]) for s in info["steps_log"] for r in ("fb", "wg"))}
                (out / "episodes" / f"{name}.json").write_text(json.dumps(ep, ensure_ascii=False), encoding="utf-8")
                print(f"[matrix] {name}: {ep['outcome']} {ep['steps']} steps, {ep['n_messages']} messages", flush=True)
                done[name] = ep
    finally:
        torch.set_num_threads(threads)
    return done


def compute_alignment(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Reasoning tokens of SEMA and of its paired equal-compute episode, decision by decision; and the whole cost of both."""
    same = shared = 0
    total: dict[str, dict[str, float]] = {}
    sides = {"sema": [x for a, _ in pairs for x in costs(a)], "equal_compute_no_comm": [x for _, b in pairs for x in costs(b)]}
    for a, b in pairs:
        want = {x["seed"]: x["think_tokens"] for x in costs(a)}
        for x in costs(b):
            if x["seed"] in want:
                shared += 1
                same += x["think_tokens"] == want[x["seed"]]
    for name, xs in sides.items():
        total[name] = {"decisions": len(xs), **{k: round(sum(x[k] for x in xs) / max(1, len(xs)), 2)
                                                for k in ("prompt_tokens", "think_tokens", "new_tokens", "forwards")}}
    s, e = total["sema"], total["equal_compute_no_comm"]
    return {"paired_decisions": shared, "with_equal_think_tokens": same, "per_decision": total,
            "forwards_ratio": round(e["forwards"] / s["forwards"], 4) if s["forwards"] else None}


async def run(c: dict[str, Any], out: Path, allow_holdout: bool) -> dict[str, Any]:
    models = c["models"]
    plan = em.build_oral_matrix_plan(mechanisms=c["mechanisms"], seeds=c["seeds"], levels=c["levels"], allow_holdout=allow_holdout,
                                     hiding=c["hiding"])
    name = lambda s, k, tag="": f"{tag or s.baseline}_{s.mechanism}_s{s.seed}_L{s.level:02d}_e{k}"  # noqa: E731
    # SEMA first: its episodes set the budget of equal_compute_no_comm. Then by checkpoint, to load each one once.
    todo = sorted(((s, k) for s in plan for k in range(c["episodes"]) if BASELINES[s.baseline] is not None),
                  key=lambda x: (x[0].baseline != "sema", model_of(c, x[0].baseline, x[0].seed)))
    main: list[em.EpisodeEvalRecord] = []
    eps: dict[str, dict[str, Any]] = {}
    tok = None

    def add(ep: dict[str, Any], n: str, s: em.MatrixCellSpec, into: list, **kw) -> None:
        eps[n] = ep
        into.append(to_record(ep, baseline=s.baseline, mechanism=s.mechanism, seed=s.seed, level=s.level, tok=tok, **kw))

    cross: list[em.EpisodeEvalRecord] = []
    sweep: list[em.EpisodeEvalRecord] = []
    async with Runner(c, out, allow_holdout) as runner:
        for s, k in todo:
            policy = runner.models(model_of(c, s.baseline, s.seed))
            tok = policy.tok
            if s.baseline == "equal_compute_no_comm":
                policy.budget = paired_budget(eps[name(em.MatrixCellSpec("sema", s.mechanism, s.seed, s.level), k)])
            add(await runner.play(name(s, k), s, k, BASELINES[s.baseline], policy), name(s, k), s, main)
        if c["cross_seed"]:
            for x in em.build_cross_seed_plan(seeds=c["seeds"], mechanisms=c["mechanisms"], levels=c["levels"]):
                s = em.MatrixCellSpec("sema", x["mechanism"], x["seed_fb"], x["level"], allow_holdout, c["hiding"])
                pair = {r: runner.models(model_of(c, "sema", x[f"seed_{r}"])) for r in ("fb", "wg")}
                for k in range(c["episodes"]):
                    n = name(s, k, f"cross_fb{x['seed_fb']}_wg{x['seed_wg']}")
                    add(await runner.play(n, s, k, "sema", pair), n, s, cross, seed_fb=x["seed_fb"], seed_wg=x["seed_wg"])
        for lam, path in c["lambda_models"].items():
            for s in (p for p in plan if p.baseline == "sema"):
                for k in range(c["episodes"]):
                    n = name(s, k, f"lambda{lam}")
                    add(await runner.play(n, s, k, "sema", runner.models(path)), n, s, sweep, lambda_tok=float(lam))
    teacher = [(name(s, k), s, k) for s in plan if BASELINES[s.baseline] is None for k in range(c["episodes"])]
    # Own thread: the teacher's page driver waits for its loop, which must not be this one. Holdout levels have no such cells.
    for n, ep in (await asyncio.to_thread(play_teacher, c, teacher, out) if teacher else {}).items():
        add(ep, n, next(s for m, s, _ in teacher if m == n), main)
    for f, recs in (("records", main), ("cross_seed", cross), ("pareto", sweep)):
        (out / f"{f}.json").write_text(json.dumps([asdict(r) for r in recs], ensure_ascii=False), encoding="utf-8")

    sent = defaultdict(list)
    for n, ep in eps.items():
        for x in ep["steps_log"]:
            for r in ("fb", "wg"):
                if (x.get(r) or {}).get("msg_sampled"):
                    sent[n].append({"t": x["t"], "role": r, "said": x[r]["msg_sampled"], "sent": x[r]["msg"]})
    first = {s.baseline: name(s, 0) for s in reversed(plan)}
    info = {
        "note": c["note"], "models": models, "teacher": c.get("teacher"), "levels": c["levels"], "holdout_allowed": allow_holdout,
        "hiding": c["hiding"],
        "episodes": len(eps),
        "baselines": {b: {"condition": eps[n].get("condition"), "checkpoint": eps[n].get("checkpoint"),
                          **({"teacher_messages": eps[n]["teacher_messages"]} if "teacher_messages" in eps[n] else {}),
                          "messages": sum(r.n_messages for r in main if r.baseline == b),
                          "prompt_tokens_first_step": (costs(eps[n]) or [{}])[0].get("prompt_tokens")} for b, n in first.items()},
        "compute_alignment": compute_alignment([(eps[n], eps[n.replace("sema_", "equal_compute_no_comm_", 1)])
                                                for n in eps if n.startswith("sema_")]),
        "sham_messages": dict(sent),
    }
    (out / "run.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-holdout", action="store_true", help="ONLY for the final Stage 4 evaluation")
    a = ap.parse_args(argv)
    c = load_config(a.config, a.allow_holdout)
    a.out.mkdir(parents=True, exist_ok=True)
    settings, f = json.dumps(c, indent=1, sort_keys=True), a.out / "config.json"
    if f.exists() and f.read_text(encoding="utf-8") != settings:
        raise SystemExit(f"{a.out} holds a run with other settings; choose another --out")
    f.write_text(settings, encoding="utf-8")
    info = asyncio.run(run(c, a.out, a.allow_holdout))
    if any("teacher_messages" in b for b in info["baselines"].values()):
        print(f"[matrix] the messages of the oracle_comm teacher: {TEACHER_MESSAGES}", flush=True)
    print(json.dumps({k: info[k] for k in ("episodes", "baselines", "compute_alignment")}, indent=1, ensure_ascii=False))
    args = ["--records", str(a.out / "records.json"), "--out-dir", str(a.out), "--note", c["note"]]
    for name, flag in (("cross_seed", "--cross-seed"), ("pareto", "--pareto")):
        if json.loads((a.out / f"{name}.json").read_text(encoding="utf-8")):
            args += [flag, str(a.out / f"{name}.json")]
    return em.main(args)


if __name__ == "__main__":
    sys.exit(main())
