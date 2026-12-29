"""What would other settings of the two mechanisms do? The present weights of `view` and of both families without a channel, no training.

  .venv/bin/python tools/diag_variants.py --pairs 64 --out DIR

Diagnosis only; same seeds as diag_nocomm.py. No family with a channel is loaded or looked at. Every candidate level of a mechanism is
played, not only those over the limit. Every game is stored with its steps, so that tighter time limits can be counted afterwards.
All policies meet settings they were not trained for: the families would adapt if trained again (these numbers flatter a change), and
`view` may fail for want of practice only.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
from pathlib import Path

import diag_nocomm as dn
import conflict_scenarios as cs
import stage05_conflict_set as scs
import stage05_train as s5

FAMS = (s5.VIEW, "no_comm_mlp", "no_comm_gru")
RADII = (4, 3, 2)


def variants(cas: dn.Case) -> dict[str, tuple[list, list | None, int]]:
    """name -> (scenarios, diag of each, extra steps of the horizon)"""
    S, mech, lv, env = cas.sets, cas.mech, cas.lv, cas.env
    out = {"base": (S, None, 0)}
    for r in RADII:
        out[f"radius_{r}"] = ([dataclasses.replace(c, fog_radius_tiles=r) for c in S], None, 0)
    gates = [i for g in cas.recv for i in cas.recv[g]]     # what buttons and levers move; the buttons themselves stay in view
    if mech == "mech1":
        for tau in (120, 160):
            out[f"delay_{tau}"] = ([dataclasses.replace(c, private_delay_fb=tau * (c.private_delay_fb > 0), private_delay_wg=tau * (c.private_delay_wg > 0))
                                    for c in S], None, tau - 80)
        for mode in ("start", "hide"):                     # nobody is told whether a gate has moved: only who presses its button knows
            show = {i: cas.start[i] if mode == "start" else "hide" for i in gates}
            out[f"gates_{mode}"] = (S, [cas.diag(show, show)] * len(S), 0)
    else:
        now = s5.select_mech2_flip_group(lv)
        for g in sorted(cas.recv):
            if any(d["g"] == g and d["trig"] for d in env.devices) and (g,) != tuple(now):
                out[f"flip_g{g}"] = ([dataclasses.replace(c, flip_groups=(g,) if c.phase_theta == "B" else (),
                                                          group_phase_overrides={str(g): int(c.phase_theta == "B")}) for c in S], None, 0)
        flips = {i: "hide" for i in cas.recv[now[0]]}
        for r, name in enumerate(("fb", "wg")):            # only the other one can see the state of the flipped group
            out[f"hidden_from_{name}"] = (S, [cas.diag(*((flips, None) if r == 0 else (None, flips)))] * len(S), 0)
        _, t_nom = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        for part in (0.25, 0.5):                           # turned round on the way instead of before the start
            late = [dataclasses.replace(c, flip_groups=(), group_phase_overrides={str(now[0]): 0}) for c in S]
            dg = {"flip_at": int(part * t_nom), "flip_groups": [str(now[0])]}
            out[f"flip_at_{part}"] = (late, [dg if c.phase_theta == "B" else None for c in S], 0)
    return out


async def cell(cas: dn.Case, confs: list, diag: list | None, extra: int) -> dict:
    res, h = {}, cas.env.H
    cas.env.H = h + extra
    try:
        for fam in FAMS:
            clear = fam == s5.VIEW
            dg = [({k: v for k, v in d.items() if k in ("flip_at", "flip_groups")} or None) if d and clear else d for d in diag] if diag else None
            eps = await cas.play(fam, [s5.lift(c) if clear else c for c in confs], diag=dg)
            res[fam] = [[("B" if c.phase_theta == "B" else "A") if cas.mech == "mech2" else max(c.private_delay_fb, c.private_delay_wg),
                         e["outcome"][0], e["steps"]] for e, c in zip(eps, confs)]
    finally:
        cas.env.H = h
    return res


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--levels", type=int, nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = {lv: [m for m in scs.CANDIDATES if lv in scs.candidates(m)] for lv in s5.dp.TRAIN_LEVELS}
    sem = asyncio.Semaphore(a.jobs)

    async def one(lv: int) -> None:
        cs.assert_not_holdout(lv)
        async with sem:
            async with s5.LevelEnv(lv, points=1) as env:
                for mech in todo[lv]:
                    f = a.out / f"{mech}_{lv:02d}.json"
                    d = json.loads(f.read_text()) if f.exists() else None
                    cas, t0 = dn.Case(env, mech, a.pairs), time.time()
                    for fam in FAMS:
                        cas.w[fam] = cas.weights(fam)
                    await cas.measure_poses()
                    budget, t_nom = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
                    d = d or {"level": lv, "mech": mech, "seed0": dn.SEED0, "pairs": a.pairs, "horizon": env.H, "budget": budget, "p90": t_nom,
                              "flip_group": list(s5.select_mech2_flip_group(lv)) if mech == "mech2" else [],
                              "cells": {}}
                    for name, (confs, diag, extra) in variants(cas).items():
                        if name not in d["cells"]:
                            d["cells"][name] = await cell(cas, confs, diag, extra)
                            f.write_text(json.dumps(d))
                    print(mech, lv, len(d["cells"]), "cells", round(time.time() - t0), "s", flush=True)
    await asyncio.gather(*[one(lv) for lv in (a.levels or todo) if todo[lv]])


if __name__ == "__main__":
    asyncio.run(main())
