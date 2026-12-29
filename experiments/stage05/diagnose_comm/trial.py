"""The small training trial of plan.md: arms N, C and D from one common start, arm L from scratch.

  python trial.py check                 C and D have to start as the very same players as N; nothing is trained
  python trial.py run ARM LEVEL SEED    one run (ARM: N, C, D, or a family for L)
  python trial.py all                   the 20 runs, 4 at a time; finished ones are skipped
  python trial.py play                  the games on the trial seeds, after all runs

Weights go to trial/<arm>/s<seed>/<family>/, never to teachers_v31. The final test seeds and the selection seeds are not touched.
"""
import asyncio
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(HERE)]
import play as dg  # noqa: E402
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

T, OUT = ROOT / "experiments/stage05/teachers_v31", HERE / "trial"
SEEDS, LEVELS, WARM, SEED0 = (1, 2), (15, 24), {"N": "no_comm_gru", "C": "oracle_comm_gru", "D": "oracle_comm_gru"}, 9_100_000
CHECK_SEED0 = 9_050_000
QUEUE = slice(to.OBS_DIM_V1, to.OBS_DIM_V1 + to.TASK_QUEUE_DIM)


class DetachedMessages(tt.OracleCommGRUActor):
    """Arm D: the same outputs, but no loss on the messages reaches the shared network."""

    def forward(self, obs, hidden=None):
        squeeze = obs.dim() == 2
        x = self._mask_comm_channels(obs.unsqueeze(1) if squeeze else obs)
        feat = self.enc(x)
        out, h = self.gru(feat, self.init_hidden(feat.shape[0], feat.device) if hidden is None else hidden)
        a, c = self.act_head(out)[..., :self.n_actions], self.act_head(out.detach())[..., self.n_actions:]
        return (a.squeeze(1), c.squeeze(1), h) if squeeze else (a, c, h)


def warm_start(ln: s5.Learner, arm: str, level: int) -> None:
    """The no_comm_gru at the end of its training. With a channel: messages heard have weight 0, messages said start at NONE + 2."""
    st = torch.load(T / "no_comm_gru" / f"level_{level:02d}.last.pt", map_location="cpu", weights_only=False)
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


def learner(arm: str, level: int, seed: int = 0) -> s5.Learner:
    ln = s5.Learner(WARM[arm], seed, lr=3e-4)
    if arm == "D":
        make_d(ln)
    warm_start(ln, arm, level)
    return ln


def make_d(ln: s5.Learner) -> None:
    ln.actor.__class__, ln.split_comm = DetachedMessages, True


async def check() -> int:
    """The same seeds with every arm at its start: every action and every position of every step has to be the same."""
    results, sem = [], asyncio.Semaphore(4)

    async def one(lv, temp):
        async with sem, s5.LevelEnv(lv, points=1) as env:
            for m in ("none", "mech1", "mech2"):
                by = {}
                for arm in WARM:
                    ln, comm = learner(arm, lv), arm != "N"
                    w = s5.at_temperature(s5.merged(ln.actor, ln.k, ln.c), temp)
                    by[arm] = await env.play(w, [e for e, _ in s5.eval_set(lv, m, 32, CHECK_SEED0)], comm=comm, greedy=not temp, obs=False,
                                             protocol=s5.PROTOCOL_STRICT if comm else None)
                for arm in ("C", "D"):
                    same = sum(a["steps"] == b["steps"] and a["outcome"] == b["outcome"] and np.array_equal(a["actions"], b["actions"])
                               and np.array_equal(a["states"], b["states"]) for a, b in zip(by["N"], by[arm]))
                    said = sum(len(e["messages"]) for e in by[arm])
                    results.append(same == 32)
                    print(f"level {lv} T{temp:g} {m} {arm}: {same} of 32 games the same as N, {said} messages delivered", flush=True)
    await asyncio.gather(*[one(lv, t) for lv in LEVELS for t in s5.TEMPERATURES])
    print("PASSED" if len(results) == 36 and all(results) else "FAILED", flush=True)
    return 0 if all(results) else 1


async def run(arm: str, level: int, seed: int) -> None:
    fam = WARM.get(arm, arm)
    out = OUT / (arm if arm in WARM else "L") / f"s{seed}"
    steps = 8e5 if arm in WARM else 1.2e6
    if arm in WARM:
        async def no_distill(ln, *_, **__):
            if arm == "D":
                make_d(ln)
            warm_start(ln, arm, level)
        s5.distill = no_distill
    res = await s5.train(level, fam, out, max_steps=steps, seed=seed, batch=4000, init=T / "view" / f"level_{level:02d}.raw.pt",
                         log=lambda s: print(s, flush=True))
    (out / fam / f"level_{level:02d}.done").write_text(json.dumps(res))


def jobs() -> list[tuple[str, int, int]]:
    long = [(f, 15, s) for f in ("no_comm_gru", "oracle_comm_gru", "oracle_comm", "no_comm_mlp") for s in SEEDS]
    return long + [(a, lv, s) for lv in LEVELS for s in SEEDS for a in WARM]


def where(j: tuple[str, int, int]) -> Path:
    return OUT / (j[0] if j[0] in WARM else "L") / f"s{j[2]}" / WARM.get(j[0], j[0]) / f"level_{j[1]:02d}"


def run_all() -> int:
    todo, going, bad = [j for j in jobs() if not where(j).with_suffix(".done").exists()], [], []
    print(time.strftime("%H:%M:%S"), len(todo), "runs to do", flush=True)
    while todo or going:
        while todo and len(going) < 4:
            j = todo.pop(0)
            where(j).parent.mkdir(parents=True, exist_ok=True)
            log = where(j).with_suffix(".log").open("w")
            going.append((subprocess.Popen([sys.executable, __file__, "run", *map(str, j)], stdout=log, stderr=subprocess.STDOUT), j))
            print(time.strftime("%H:%M:%S"), "start", j, flush=True)
        time.sleep(5)
        for p, j in list(going):
            if p.poll() is not None:
                going.remove((p, j))
                bad += [j] if p.returncode else []
                print(time.strftime("%H:%M:%S"), "end", j, "exit", p.returncode, flush=True)
    print(time.strftime("%H:%M:%S"), "all ended, failed:", bad, flush=True)
    return 1 if bad else 0


def end_weights(j) -> tuple[nn.Module, float]:
    ln = s5.Learner(WARM.get(j[0], j[0]))
    ln.actor.load_state_dict(torch.load(where(j).with_suffix(".last.pt"), map_location="cpu", weights_only=False)["actor"])
    c = json.loads(where(j).with_suffix(".json").read_text())["selection"]["candidates"]
    end = [x for x in c if x["steps"] == max(y["steps"] for y in c)]
    best = max(end, key=lambda x: (s5.family_selection_score(x["win"], j[1], nominal_floor=s5.SCREEN_FLOOR), -x["temp"]))
    return s5.merged(ln.actor, ln.k, ln.c), float(best["temp"])


async def play_all() -> None:
    lines, sem = [], asyncio.Semaphore(4)

    async def one(j):
        arm, lv, seed = j
        fam = WARM.get(arm, arm)
        comm = fam in s5.COMM
        budget, t_nom = sb._load_frozen_budget(lv, T)
        pol = tt.TeacherPolicy.from_checkpoint(where(j).with_suffix(".pt"), device="cpu")
        chosen = (pol.actor, float(pol.metadata["temperature"]))
        async with sem, s5.LevelEnv(lv, points=1) as env:
            real_play, real_page, seen = env.play, env.pool.run_page, {}
            for which, cond, (actor, temp) in [("last", "normal", end_weights(j)), ("chosen", "normal", chosen)] + (
                    [("last", "muted", end_weights(j)), ("last", "shuffled", end_weights(j))] if arm in "CD" else []):
                for m, n in (("none", 128), ("mech1", 256), ("mech2", 256)):
                    if cond == "shuffled":
                        async def page(i, w, cfg, _p=dg.pools(seen[m])):
                            return await real_page(i, w, dict(cfg, shuffle=_p))
                        env.pool.run_page = page
                    try:
                        res = await s5.evaluate(env, actor, comm, {m: n}, SEED0, temp, cut=cond == "muted", active_budget=budget, t_nom=t_nom,
                                                protocol=s5.PROTOCOL_STRICT if comm else None)
                    finally:
                        env.pool.run_page = real_page
                    if (which, cond) == ("last", "normal"):
                        seen[m] = res[m]
                    lines.extend({"arm": arm, "level": lv, "train_seed": seed, "weights": which, "cond": cond, "temp": temp, "mech": m, "seed": r["seed"],
                                  "tau": r["tau"], "theta": r["theta"], "win": bool(r["active_win"] if m == "mech1" else r["win"]),
                                  "outcome": r["outcome"], "steps": r["steps"], "msgs": r["msgs"]} for r in res[m])
            assert env.play == real_play
        print("played", j, flush=True)
    await asyncio.gather(*[one(j) for j in jobs()])
    lines.sort(key=lambda r: [str(r[k]) for k in ("level", "arm", "train_seed", "weights", "cond", "mech")])
    (HERE / "trial_games.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines).encode(), mtime=0))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        sys.exit(asyncio.run(check()))
    if what == "run":
        asyncio.run(run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
    if what == "all":
        sys.exit(run_all())
    if what == "play":
        asyncio.run(play_all())
