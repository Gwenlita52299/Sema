"""Settings that follow from who operates a group (operators.json), with the present weights; no training, seeds of diag_nocomm.py.

  .venv/bin/python tools/diag_rule.py --operators FILE --out DIR

Of every group with a single operator:
  other_hide   the other character is told nothing of the group (buttons and gates)            = "only the operator knows"
  other_start  the other character is shown the group as at the start
  own_start    the operator itself is shown the gates as at the start, i.e. as if its lever had done nothing (control for L21)
  own_hide     the operator is not told where the gates of its groups are, the other one sees them
mech2 only, for the flipped group alone: flip_other_hide, flip_own_hide (gates only; the button stays in view).
"""
import argparse
import asyncio
import json
from pathlib import Path

import diag_nocomm as dn
import diag_variants as dv
import stage05_conflict_set as scs
import stage05_train as s5


def settings(cas: dn.Case, hidden: dict) -> dict:
    trig = {}
    for i, d in enumerate(cas.env.devices):
        if d["g"] is not None and d["trig"]:
            trig.setdefault(d["g"], []).append(i)
    other = [hidden["fb"], hidden["wg"]]                     # groups that the other one operates
    own = other[::-1]
    gates = lambda gs: [i for g in gs for i in cas.recv.get(g, [])]                    # noqa: E731
    all_ = lambda gs: gates(gs) + [i for g in gs for i in trig.get(g, [])]             # noqa: E731
    start = lambda ix: {i: cas.start[i] for i in ix}                                   # noqa: E731
    hide = lambda ix: {i: "hide" for i in ix}                                          # noqa: E731
    out = {"other_hide": [hide(all_(x)) for x in other], "other_start": [start(all_(x)) for x in other],
           "own_start": [start(gates(x)) for x in own], "own_hide": [hide(gates(x)) for x in own]}
    if cas.mech == "mech2":
        f = set(s5.select_mech2_flip_group(cas.lv))
        out = {"flip_other_hide": [hide(all_([g for g in x if g in f])) for x in other],
               "flip_own_hide": [hide(gates([g for g in x if g in f])) for x in own]} | {k: out[k] for k in ("other_hide", "own_hide")}
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--operators", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ops, sem = json.loads(a.operators.read_text())["levels"], asyncio.Semaphore(4)

    async def one(lv: int) -> None:
        mechs = [m for m in scs.CANDIDATES if lv in scs.candidates(m)]
        async with sem:
            if not mechs:
                return
            async with s5.LevelEnv(lv, points=1) as env:
                for mech in mechs:
                    f = a.out / f"{mech}_{lv:02d}.json"
                    if f.exists():
                        continue
                    cas = dn.Case(env, mech, 64)
                    for fam in dv.FAMS:
                        cas.w[fam] = cas.weights(fam)
                    await cas.measure_poses()
                    d = {"level": lv, "mech": mech, "budget": cas.budget, "horizon": env.H, "cells": {}}
                    for name, (fb, wg) in settings(cas, ops[str(lv)]["hidden_from"]).items():
                        dg = cas.diag(fb, wg)                # None = the rule changes nothing here
                        d["cells"][name] = await dv.cell(cas, cas.sets, [dg] * len(cas.sets), 0) if dg else None
                    f.write_text(json.dumps(d))
                    print(mech, lv, flush=True)
    await asyncio.gather(*[one(lv) for lv in s5.dp.TRAIN_LEVELS])


if __name__ == "__main__":
    asyncio.run(main())
