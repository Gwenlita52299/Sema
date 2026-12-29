"""The rule exactly as in training (diag_train.with_rule), with given weights: `view` and both families without a channel.

  .venv/bin/python tools/diag_rule_replay.py --rule RULE.json --cases mech1:5 ... --out DIR [--seed0 N --pairs 64]
"""
import argparse
import asyncio
import json
from pathlib import Path

import diag_nocomm as dn
import diag_train as dt
import diag_variants as dv
import stage05_train as s5


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dt.install(json.loads(a.rule.read_text())["levels"])
    sem = asyncio.Semaphore(4)

    async def one(case: str) -> None:
        mech, lv = case.split(":")
        f = a.out / f"{mech}_{int(lv):02d}.json"
        if f.exists():
            return
        async with sem, s5.LevelEnv(int(lv), points=1) as env:
            cas = dn.Case(env, mech, 64)
            for fam in dv.FAMS:
                cas.w[fam] = cas.weights(fam)
            f.write_text(json.dumps({"level": int(lv), "mech": mech, "budget": cas.budget, "horizon": env.H,
                                     "cells": {"rule": await dv.cell(cas, cas.sets, None, 0)}}))
    await asyncio.gather(*map(one, a.cases))

asyncio.run(main())
