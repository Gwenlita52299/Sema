"""More training seeds of `view` for levels just short of 90 % (diagnosis only; teachers_v31 stays as it is). stage05_train.py unchanged:
the same start (the archived skill), steps, batch and choice of checkpoint as the seeds 0-2 of teachers_v31/view_seeds.

  .venv/bin/python tools/diag_train_view.py --level 23 --seed 3 --out DIR
  .venv/bin/python tools/diag_train_view.py --judge DIR --levels 19 23 28 --file OUT.json     evaluation on seeds used for nothing else
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_nocomm as dn
import diag_retrain_eval as de
import stage05_train as s5

ROOT = Path(__file__).resolve().parents[1]
OLD = dn.TEACHERS / "view_seeds"
SEED0, PAIRS, OLD_SEEDS, NEW_SEEDS = 1_299_506_000, 128, (0, 1, 2), (3, 4)


def weights(d: Path, lv: int, s: int) -> Path:
    return (OLD if s in OLD_SEEDS else d) / f"s{s}" / s5.VIEW / f"level_{lv:02d}.pt"


async def judge(d: Path, lv: int) -> dict:
    """The seed that the approved rule picks from its confirmation games, and how every seed does on the games of SEED0"""
    runs = []
    for s in OLD_SEEDS + NEW_SEEDS:
        j = json.loads(weights(d, lv, s).with_suffix(".json").read_text())
        runs.append({"seed": s, "confirm": j["chosen"]["confirm"], "steps": j["chosen"]["steps"], "temp": j["chosen"]["temp"], "budget": j["active_budget"]})
    out = {"level": lv, "picked": s5.pick_view(runs)["seed"], "picked_before": s5.pick_view(runs[:3])["seed"], "seed0": SEED0, "pairs": PAIRS, "seeds": {}}
    async with s5.LevelEnv(lv, points=1) as env:
        for r in runs:
            w, res = de.weights(weights(d, lv, r["seed"])), {}
            for m in s5.selection_scenarios(lv):
                S = [s5.lift(c) for _, c in s5.eval_set(lv, m, PAIRS if m == "none" else 2 * PAIRS, SEED0)]
                for c, e in zip(S, await de.games(env, w, S, None)):
                    t = max(c.private_delay_fb, c.private_delay_wg)
                    win = s5.active_budget_win(e["outcome"], e["steps"], t, r["budget"]) if m == "mech1" else e["outcome"] == "success"
                    res.setdefault(m if m == "none" else f"{m}_{t if m == 'mech1' else c.phase_theta}", []).append(bool(win))
            out["seeds"][str(r["seed"])] = {**r, "result": {k: float(np.mean(v)) for k, v in res.items()}}
    return out


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--levels", type=int, nargs="+")
    ap.add_argument("--file", type=Path)
    a = ap.parse_args()
    if a.judge:
        a.file.write_text(json.dumps(await asyncio.gather(*[judge(a.judge, lv) for lv in a.levels]), indent=1))
        return
    assert a.seed not in OLD_SEEDS and "teachers_v31" not in str(a.out.resolve())
    s5.cs.assert_not_holdout(a.level)
    out = a.out / f"s{a.seed}"
    done = out / s5.VIEW / f"level_{a.level:02d}.done"
    if done.exists():
        return
    res = await s5.train_view(a.level, s5.VIEW, out, max_steps=5e5, seed=a.seed, batch=4000, rounds=18,
                              init=ROOT / f"experiments/stage05/teachers/skill/level_{a.level:02d}.raw.pt", log=lambda s: print(s, flush=True))
    done.write_text(json.dumps(res))


if __name__ == "__main__":
    asyncio.run(main())
