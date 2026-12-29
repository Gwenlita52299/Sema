"""Who operates which group in the games `view` wins, and the one rule for who is told its state (diagnosis branch only).

  .venv/bin/python tools/diag_operators.py --out FILE

RULE `operator-knows-v1`, written down before any result of it was seen; the same for both mechanisms and every level:
  - An operation is a button or lever of the group changing its state while a character stands within 96 px of it; it counts for the
    nearer one. Changes with nobody that near (a ball, a box) count for nobody.
  - Counted over the games won by `view` on 32 pairs each of mech1 (tau 0 / 80) and mech2 without fog (theta A / B; of levels without
    a flip group: 64 nominal games), so on both branches of each mechanism alike.
  - A character with >= 80 % of the operations is the operator. The other one is told nothing about the group in games with a mask: not
    where its gates are, nor whether its buttons are pressed.
  - No single operator (shared), or fewer than 5 operations in all (unused): both see it as before.
No game of any family goes in.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_nocomm as dn
import stage05_train as s5

SHARE, LEAST, REACH, PAIRS = 0.80, 5, 96, 32
RULE = "operator-knows-v1"


def hidden_from(counts: dict) -> dict:
    out = {"fb": [], "wg": []}
    for g, (fb, wg, _) in counts.items():
        if fb + wg < LEAST:
            continue
        if fb >= SHARE * (fb + wg):
            out["wg"].append(int(g))
        elif wg >= SHARE * (fb + wg):
            out["fb"].append(int(g))
    return out


async def one(lv: int, sem: asyncio.Semaphore) -> tuple[int, dict]:
    async with sem:
        async with s5.LevelEnv(lv, points=1) as env:
            pol = s5.tt.TeacherPolicy.from_checkpoint(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt", device="cpu")
            t = float(pol.metadata.get("temperature", 0.0))
            sets = [s5.lift(c) for m in ("mech1", "open") for _, c in s5.eval_set(lv, m, 2 * PAIRS, dn.SEED0)]
            eps, dev, count, wins = [], env.devices, {}, 0
            for i in range(0, len(sets), 16):
                eps += await env.play(s5.at_temperature(pol.actor, t), [{"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, c.seed)}
                                                                      for c in sets[i:i + 16]], comm=False, greedy=not t, obs=False, protocol=None)
            for d in dev:
                if d["g"] is not None and d["trig"]:
                    count[d["g"]] = [0, 0, 0]
            for e in eps:
                if e["outcome"] != "success":
                    continue
                wins += 1
                P = np.vstack([e["states"][:1], e["states"]])
                for step, _f, k, _v in e["events"]:
                    if dev[k]["trig"] and dev[k]["g"] is not None:
                        near = [float(np.hypot(P[step, 4 * r] - dev[k]["x"], P[step, 4 * r + 1] - dev[k]["y"])) for r in (0, 1)]
                        count[dev[k]["g"]][2 if min(near) > REACH else int(near[1] < near[0])] += 1
            return lv, {"games": len(eps), "won": wins, "operations_fb_wg_nobody": {str(g): c for g, c in sorted(count.items())},
                        "hidden_from": hidden_from(count), "flip_group": list(s5.select_mech2_flip_group(lv))}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sem = asyncio.Semaphore(4)
    res = dict(await asyncio.gather(*[one(lv, sem) for lv in s5.dp.TRAIN_LEVELS]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rule": RULE, "seed0": dn.SEED0, "levels": {str(k): v for k, v in sorted(res.items())}}, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
