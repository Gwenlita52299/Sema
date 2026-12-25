"""SEMA v3.1 Stage 0.5: can the inverted gates (Mechanism II, theta = B) of a level be won at all?

  .venv/bin/python tools/stage05_solvable.py --levels 4 8 11 [--steps 800000] [--jobs 2]

Trains the oracle from the skill of the level in the same scenarios with the fog taken away, then plays theta = A and theta = B
separately. A win shows that theta = B has a solution. No win is no proof that it has none, only a strong hint: whoever sees
everything did not find one in that budget. The answer says nothing about communication and must not depend on Delta J.
Writes experiments/stage05/solvable/level_NN.json.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

SEED0, N = 1_600_000, 48                                   # neither the seeds of model selection nor those of the table


async def probe(level: int, steps: float, work: Path, out: Path) -> dict:
    build = s5.cs.build_conflict_scenario

    def clear_view(lv: int, mechanism: str = "mech1", **k):
        c = build(lv, mechanism, **k)
        return dataclasses.replace(c, fog_enabled=False) if mechanism == "mech2" else c

    s5.cs.build_conflict_scenario, s5.MIX = clear_view, (("none", 0.1), ("mech1", 0.0), ("mech2", 0.9))
    init = s5.ROOT / "checkpoints" / "stage05" / "skill" / f"level_{level:02d}.raw.pt"
    path = work / "oracle_comm" / f"level_{level:02d}.pt"
    if not path.exists():
        await s5.train(level, "oracle_comm", work, max_steps=steps, seed=0, batch=4000, init=init, log=lambda x: print(x, flush=True))
    pol = tt.TeacherPolicy.from_checkpoint(path, device="cpu")
    actor, res = s5.at_temperature(pol.actor, float(pol.metadata["temperature"])), {}
    async with s5.LevelEnv(level, points=1) as env:
        sets = s5.eval_set(level, "mech2", N, SEED0)
        for (_, cc), ep in zip(sets, await env.play(actor, [e for e, _ in sets], comm=True)):
            res.setdefault(cc.phase_theta, []).append(ep["outcome"] == "success")
        flip = next(list(cc.flip_groups) for _, cc in sets if cc.phase_theta == "B")
    row = {"level": level, "flip_groups": flip, "steps": steps, "wins": {k: [sum(v), len(v)] for k, v in sorted(res.items())}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"level_{level:02d}.json").write_text(json.dumps(row))
    print(json.dumps(row), flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=float, default=800_000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--work", type=Path, default=s5.ROOT / "checkpoints" / "stage05_solvable")
    ap.add_argument("--out", type=Path, default=s5.ROOT / "experiments" / "stage05" / "solvable")
    a = ap.parse_args()
    if len(a.levels) == 1:
        asyncio.run(probe(a.levels[0], a.steps, a.work, a.out))
        return 0
    todo, run, bad = list(a.levels), [], 0
    a.work.mkdir(parents=True, exist_ok=True)
    while todo or run:
        while todo and len(run) < a.jobs:
            lv = todo.pop(0)
            log = (a.work / f"level_{lv:02d}.log").open("w")
            run.append(subprocess.Popen([sys.executable, __file__, "--levels", str(lv), "--steps", str(a.steps), "--work", str(a.work),
                                         "--out", str(a.out)], stdout=log, stderr=subprocess.STDOUT))
        run[0].wait()
        bad += run.pop(0).returncode != 0
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
