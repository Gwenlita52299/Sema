"""The trial of plan.md: under the hiding rule, does a team without a channel stay below 70 % when it is trained on, and does a channel help?

  python trial.py check                 before training: C starts as the very same player as N, and what may be said tells nothing hidden
  python trial.py run ARM LEVEL SEED    one run (ARM: N or C)
  python trial.py all                   all runs, 4 at a time; finished ones are skipped
  python trial.py play                  the games on the trial seeds, after all runs

The rule is `decider-is-blind-v1` with the files pinned by diagnose_nocomm/retrain/inputs.sha256; every run checks them. kernel.patch is
applied in the page only: `shuffle` (off unless asked for) and one line on what may be said about a hidden group (plan.md, section 3).
Weights go to trial/<arm>/s<seed>/<family>/, never to teachers_v31.
"""
import asyncio
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools")]
import batch_rollout as br  # noqa: E402
import diag_train as dt  # noqa: E402
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

T, RETRAIN, OUT = ROOT / "experiments/stage05/teachers_v31", HERE.parent / "diagnose_nocomm/retrain", HERE / "trial"
BASES = Path(os.environ.get("HIDDEN_COMM_BASES", RETRAIN / "weights"))     # s<seed>/no_comm_gru/level_XX.last.pt of the hiding-rule retraining
ARMS, SEEDS = {"N": "no_comm_gru", "C": "oracle_comm_gru"}, (1, 2)
UNITS = {5: ("mech1",), 9: ("mech2",), 16: ("mech2",), 31: ("mech1", "mech2")}
STEPS, SEED0, CHECK_SEED0, PAIRS = 8e5, 9_300_000, 9_250_000, 128
QUEUE = slice(to.OBS_DIM_V1, to.OBS_DIM_V1 + to.TASK_QUEUE_DIM)


def verify_inputs() -> None:
    for line in (RETRAIN / "inputs.sha256").read_text().splitlines() + (HERE / "bases.sha256").read_text().splitlines():
        want, name = line.split()
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name} is not the file fixed before the trial")


def patched_kernel() -> str:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "tools/recorder/batch_rollout.js"
        f.parent.mkdir(parents=True)
        f.write_bytes((ROOT / "tools/recorder/batch_rollout.js").read_bytes())
        subprocess.run(["patch", "-p1", "--fuzz=0", "-s", "-i", str(HERE / "kernel.patch")], cwd=d, check=True)
        return f.read_text()


def install() -> None:
    """From now on every page plays with the patched kernel and every game under the hiding rule."""
    verify_inputs()
    js, load = patched_kernel(), br.RolloutPool.load

    async def patched(self, i, *a, **kw):
        await load(self, i, *a, **kw)
        await self.pages[i].evaluate(js)
    br.RolloutPool.load = patched
    dt.install(json.loads((RETRAIN / "rule.json").read_text())["levels"])


def base(level: int, seed: int) -> Path:
    return BASES / f"s{seed}/no_comm_gru/level_{level:02d}.last.pt"


def warm_start(ln: s5.Learner, arm: str, level: int, seed: int) -> None:
    """The no_comm_gru at the end of its first 8e5 steps. With a channel: messages heard have weight 0, messages said start at NONE + 2."""
    st = torch.load(base(level, seed), map_location="cpu", weights_only=False)
    old, new = st["actor"], ln.actor.state_dict()
    with torch.no_grad():
        for k in new:
            if arm != "N" and k.startswith("act_head"):
                new[k].zero_()
                new[k][:to.N_ACTIONS] = old[k]
            else:
                new[k].copy_(old[k])
        if arm != "N":
            new["act_head.bias"][to.N_ACTIONS] = 2.0
        new["enc.0.weight"][:, QUEUE] = 0.0                # N reads zeros there, so for it this changes nothing
    ln.actor.load_state_dict(new)
    ln.critic.load_state_dict(st["critic"])
    with torch.no_grad():
        ln.V[0].weight[:, s5.CRITIC_TQ_SLICE] = 0.0
    ln.mean, ln.var = st["norm"]


async def check(levels=tuple(UNITS), seeds=SEEDS, n: int = 32) -> int:
    results, sem = [], asyncio.Semaphore(4)

    async def one(lv, seed):
        async with sem, s5.LevelEnv(lv, points=1) as env:
            for m in ("none", *UNITS.get(lv, ("mech1", "mech2"))):
                for temp in s5.TEMPERATURES:
                    by = {}
                    for arm in ARMS:
                        ln = s5.Learner(ARMS[arm], 0)
                        warm_start(ln, arm, lv, seed)
                        by[arm] = await env.play(s5.at_temperature(s5.merged(ln.actor, ln.k, ln.c), temp), [e for e, _ in s5.eval_set(lv, m, n, CHECK_SEED0)],
                                                 comm=arm == "C", greedy=not temp, obs=False, protocol=s5.PROTOCOL_STRICT if arm == "C" else None)
                    same = sum(a["outcome"] == b["outcome"] and np.array_equal(a["actions"], b["actions"]) and np.array_equal(a["states"], b["states"])
                               for a, b in zip(by["N"], by["C"]))
                    results.append(same == n)
                    print(f"level {lv} seed {seed} {m} T{temp:g}: {same} of {n} games the same, {sum(len(e['messages']) for e in by['C'])} messages delivered", flush=True)
    await asyncio.gather(*[one(lv, s) for lv in levels for s in seeds])
    print("PASSED" if results and all(results) else "FAILED", flush=True)
    return 0 if results and all(results) else 1


async def run(arm: str, level: int, seed: int, steps: float = STEPS) -> None:
    async def no_distill(ln, *_, **__):
        warm_start(ln, arm, level, seed)
    s5.distill = no_distill
    fam, out = ARMS[arm], OUT / arm / f"s{seed}"
    assert "teachers_v31" not in str(out)
    res = await s5.train(level, fam, out, max_steps=steps, seed=100 + seed, batch=4000, init=T / "view" / f"level_{level:02d}.raw.pt",
                         log=lambda s: print(s, flush=True))
    (out / fam / f"level_{level:02d}.done").write_text(json.dumps(res))


def jobs(levels=tuple(UNITS)) -> list[tuple[str, int, int]]:
    return [(a, lv, s) for lv in sorted(levels, key=lambda v: v != 16) for s in SEEDS for a in ARMS]


def where(j) -> Path:
    return OUT / j[0] / f"s{j[2]}" / ARMS[j[0]] / f"level_{j[1]:02d}"


def run_all(levels) -> int:
    todo, going, bad = [j for j in jobs(levels) if not where(j).with_suffix(".done").exists()], [], []
    print(time.strftime("%H:%M:%S"), len(todo), "runs to do", flush=True)
    while todo or going:
        while todo and len(going) < 4:
            j = todo.pop(0)
            where(j).parent.mkdir(parents=True, exist_ok=True)
            going.append((subprocess.Popen([sys.executable, __file__, "run", *map(str, j)], stdout=where(j).with_suffix(".log").open("w"), stderr=subprocess.STDOUT), j))
            print(time.strftime("%H:%M:%S"), "start", j, flush=True)
        time.sleep(5)
        for p, j in list(going):
            if p.poll() is not None:
                going.remove((p, j))
                bad += [j] if p.returncode else []
                print(time.strftime("%H:%M:%S"), "end", j, "exit", p.returncode, flush=True)
    print(time.strftime("%H:%M:%S"), "all ended, failed:", bad, flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------- the games on the trial seeds
def end_weights(family: str, stem: Path, level: int):
    """The weights at the end of training, at the temperature with the best screening score there."""
    ln = s5.Learner(family)
    ln.actor.load_state_dict(torch.load(stem.with_suffix(".last.pt"), map_location="cpu", weights_only=False)["actor"])
    c = json.loads(stem.with_suffix(".json").read_text())["selection"]["candidates"]
    end = [x for x in c if x["steps"] == max(y["steps"] for y in c)]
    best = max(end, key=lambda x: (s5.family_selection_score(x["win"], level, nominal_floor=s5.SCREEN_FLOOR), -x["temp"]))
    return s5.merged(ln.actor, ln.k, ln.c), float(best["temp"])


def pools(rows: list[dict]) -> dict:
    out = {"req": [[], []], "rep": [[], []]}
    for r in rows:
        for _, sender, cid, group, _ in r["messages"]:
            out["req" if cid in (1, 2) else "rep"][sender].append([cid, group] if cid in (1, 2) else cid)
    return out


def branch(js: dict) -> int:
    """0 or 1: which game of its pair (tau 0 / 80, or theta A / B)"""
    return int(js["phase_theta"] == "B" or max(js["private_delay_fb"], js["private_delay_wg"]) > 0)


def with_speech(eps: list[dict], said: dict, other: bool, H: int, pairs: int) -> list[dict]:
    """Every game gets all that was said in the game of the next seed: of the same branch, or of the other one. Movement stays free."""
    out = []
    for e in eps:
        say = said[SEED0 + (e["seed"] - SEED0 + 1) % pairs, branch(e["conflict"]) ^ int(other)]
        out.append(dict(e, commActions=np.vstack([say, np.zeros((H - len(say), 2), np.uint8)]).tolist()))
    return out


async def play_all(levels, pairs: int = PAIRS) -> None:
    lines, sem = [], asyncio.Semaphore(4)

    async def one(arm, lv, seed):
        fam = ARMS.get(arm, "no_comm_gru")
        comm, stem = arm == "C", base(lv, seed).with_name(f"level_{lv:02d}") if arm == "base" else where((arm, lv, seed))
        budget, t_nom = sb._load_frozen_budget(lv, T)
        pol = tt.TeacherPolicy.from_checkpoint(stem.with_suffix(".pt"), device="cpu")
        players = {"last": end_weights(fam, stem, lv), "chosen": (pol.actor, float(pol.metadata["temperature"]))}
        async with sem, s5.LevelEnv(lv, points=1) as env:
            real_play, real_page = env.play, env.pool.run_page
            for m in ("none", *UNITS[lv]):
                seen, said = [], {}
                for which, cond in [("last", "normal"), ("chosen", "normal")] + ([("last", c) for c in ("muted", "shuffled", "speech_same", "speech_other")] if comm else []):
                    if m == "none" and cond.startswith(("speech", "shuffled")):
                        continue

                    async def play(w, eps, _c=cond, **kw):
                        if _c.startswith("speech"):
                            eps = with_speech(eps, said, _c == "speech_other", env.H, pairs)
                        E = await real_play(w, eps, **kw)
                        if (which, _c) == ("last", "normal") and comm:
                            said.update({(x["seed"], branch(x["conflict"])): e["commActions"] for x, e in zip(eps, E)})
                        return E

                    async def page(i, w, cfg, _p=pools(seen) if cond == "shuffled" else None):
                        return await real_page(i, w, dict(cfg, shuffle=_p) if _p else cfg)
                    env.play, env.pool.run_page = play, page
                    try:
                        actor, temp = players[which]
                        res = (await s5.evaluate(env, actor, comm, {m: pairs if m == "none" else 2 * pairs}, SEED0, temp, cut=cond == "muted", active_budget=budget,
                                                 t_nom=t_nom, protocol=s5.PROTOCOL_STRICT if comm else None))[m]
                    finally:
                        env.play, env.pool.run_page = real_play, real_page
                    if (which, cond) == ("last", "normal"):
                        seen = res
                    lines.extend({"arm": arm, "level": lv, "train_seed": seed, "weights": which, "cond": cond, "temp": temp, "mech": m, "seed": r["seed"], "tau": r["tau"],
                                  "theta": r["theta"], "win": bool(r["active_win"] if m == "mech1" else r["win"]), "outcome": r["outcome"], "steps": r["steps"],
                                  "msgs": r["msgs"]} for r in res)
        print("played", arm, lv, seed, flush=True)
    await asyncio.gather(*[one(a, lv, s) for lv in levels for s in SEEDS for a in ("base", *ARMS)])
    lines.sort(key=lambda r: [str(r[k]) for k in ("level", "arm", "train_seed", "weights", "cond", "mech", "seed", "tau", "theta")])
    (HERE / "trial_games.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines).encode(), mtime=0))


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    install()
    if what == "run":
        asyncio.run(run(rest[0], int(rest[1]), int(rest[2])))
    else:
        lvs = tuple(int(x) for x in rest) or tuple(UNITS)     # only levels of UNITS, see plan.md, section 1
        assert set(lvs) <= set(UNITS)
        if what == "check":
            sys.exit(asyncio.run(check(lvs)))
        if what == "all":
            sys.exit(run_all(lvs))
        if what == "play":
            asyncio.run(play_all(lvs))
