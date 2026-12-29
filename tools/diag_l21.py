"""L21, mech1: why do the games go on being won with the partner's groups hidden, and are lost when they are shown as at the start?

Replay only. Which character, which group, which part of the observation (device rows, or the way point derived from them), and where the
losers stand. Writes FILE.
"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_nocomm as dn
import stage05_train as s5


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {}
    async with s5.LevelEnv(21, points=1) as env:
        cas = dn.Case(env, "mech1", 64)
        cas.w = {f: cas.weights(f) for f in dn.s5.FAMILIES if f.startswith("no_comm")}
        await cas.measure_poses()
        dev = {g: [i for i, d in enumerate(env.devices) if d["g"] == g] for g in (1, 3, 4)}
        res["devices"] = [{"g": d["g"], "type": d["type"], "trig": d["trig"], "x": round(d["x"]), "y": round(d["y"]), "start": cas.start[i]}
                          for i, d in enumerate(env.devices)]
        for fam in cas.w:
            for name, (fb, wg, mode) in {"as it is": ((), (), None), "fb: 3+4 hidden": ((3, 4), (), "hide"), "fb: 3+4 start": ((3, 4), (), "start"),
                                         "fb: 3 start": ((3,), (), "start"), "fb: 4 start": ((4,), (), "start"), "wg: 1 hidden": ((), (1,), "hide"),
                                         "wg: 1 start": ((), (1,), "start"), "all three hidden from the other": ((3, 4), (1,), "hide"),
                                         "all three start": ((3, 4), (1,), "start")}.items():
                sh = [{i: "hide" if mode == "hide" else cas.start[i] for g in x for i in dev[g]} for x in (fb, wg)]
                dg = cas.diag(*sh)
                eps = await cas.play(fam, cas.sets, diag=[dg] * len(cas.sets), obs=True)
                row = {}
                for tau in (0, 80):
                    E = [(e, c) for e, c in zip(eps, cas.sets) if max(c.private_delay_fb, c.private_delay_wg) == tau]
                    lost = [e for e, c in E if not cas.won(e, c)]
                    row[tau] = {"won": round(1 - len(lost) / len(E), 2), "outcomes": {k: sum(e["outcome"] == k for e, _ in E) for k in ("success", "death", "timeout")},
                                "lost_end_fb_wg": np.median([[*e["states"][-1][:2], *e["states"][-1][4:6]] for e in lost], 0).round().tolist() if lost else None,
                                "waypoint_kind_last": [np.bincount([int(e["obs"][-1, r, 378:382].argmax()) for e, _ in E], minlength=4).tolist() for r in (0, 1)],
                                "steps_median": float(np.median([e["steps"] - tau for e, _ in E]))}
                res[f"{fam} | {name}"] = row
                print(fam, "|", name, json.dumps(row), flush=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")

asyncio.run(main())
