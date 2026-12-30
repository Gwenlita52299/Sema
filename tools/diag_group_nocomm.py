"""Condition 5 of hideable/PLAN_B.md: the present families without a channel under the rule, with another flip group.
.venv/bin/python tools/diag_group_nocomm.py --units 17:1 27:0 --out FILE        same seeds as diag_hideable.py"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_hideable as dh
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import stage05_train as s5


async def one(u: str, rules: dict, sem) -> dict:
    lv, g = map(int, u.split(":"))
    async with sem, s5.LevelEnv(lv, points=1) as env:
        S, rule = [dh.flipped(c, g) for _, c in s5.eval_set(lv, "mech2", 2 * dh.PAIRS, dh.SEED0)], dh.rule_for(lv, "mech2", g, rules)
        out = {"level": lv, "group": g}
        for fam in dt.FAMILIES:
            G = await de.games(env, de.weights(dn.TEACHERS / fam / f"level_{lv:02d}.pt"), S, rule)
            out[fam] = [float(np.mean([e["outcome"] == "success" for e, c in zip(G, S) if c.phase_theta == b])) for b in "AB"]
        print(out, flush=True)
        return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rules, sem = json.loads((de.D / "rule.json").read_text())["levels"], asyncio.Semaphore(4)
    a.out.write_text(json.dumps(await asyncio.gather(*[one(u, rules, sem) for u in a.units]), indent=1))


asyncio.run(main())
