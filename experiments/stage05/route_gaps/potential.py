"""The shaping of the training reward where route_plan finds no way. Reads only; nothing of the training is changed.

  .venv/bin/python experiments/stage05/route_gaps/potential.py --weights <dir with view/level_NN.pt> [--levels ...] [--games 8]

theta = A, none and Mechanism I: the reward follows the reference (Shaping.trace: route, stray, events, doors); no distance of the graph is in it.
theta = B: the reward follows b_distances(). Three kinds of games: the reference as it is; the witness that won the level with theta = B
(experiments/stage05/witness_v31); games of `view` on diagnostic seeds. Per game, in units of reward (BETA = 0.05 per unit of distance, before it is
split 0.7 / 0.3 between the characters):

  curve      the potential phi of the critic, without the reward for winning and without the cost of a step
  falls      steps in which it falls by more than 0.01, and the largest single fall and rise
  no way     steps in which a character's own goal (next errand or door) has no way under the doors as they are, and
  gap        those in which it has none even with every door open: a hole of route_plan, not a closed door
  constant   gap steps in which the character moved > 4 px on the ground and its distance did not change
  nearer     gap steps in which the distance got smaller / `farther` larger
  280 + guide  gap steps in which the distance is D_BLOCKED + min(80, d), d = way to the next node of the DAG with every door open, or the straight
             line in tiles if there is none; `net_reward_there` = what the shaping paid in these steps, `most_lost_there` = the deepest dip on the way
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import stage05_train as s5  # noqa: E402

ROLES = ("fb", "wg")


def watch(shape) -> list:
    """Keeps for every call of b_distances: position, distances that count, own goal reachable, reachable with every door open."""
    log, real = [], shape.b_distances

    def b_distances(row, on, flipped, errand, wind_flipped, held):
        d = real(row, on, flipped, errand, wind_flipped, held)
        xy = [(float(row[4 * c]), float(row[4 * c + 1])) for c in (0, 1)]
        way = lambda c, doors: (shape.to_point(ROLES[c], *xy[c], doors, errand[c][3]) if errand[c] else shape.to_door(ROLES[c], *xy[c], doors)) is not None  # noqa: E731
        log.append((xy, list(d), [way(c, on) for c in (0, 1)], [way(c, None) for c in (0, 1)], [errand[c] is not None for c in (0, 1)], [float(h) for h in held]))
        return d

    shape.b_distances = b_distances
    return log


def numbers(shape, ep, cc, log) -> dict:
    log.clear()
    phi = shape.trace(ep, None, cc)["phi"]
    d = np.diff(phi)
    out = {"steps": int(ep["steps"]), "outcome": ep["outcome"], "phi": [round(float(phi[0]), 2), round(float(phi[-1]), 2)], "falls": int((d < -0.01).sum()),
           "largest_fall": round(float(d.min()), 2), "fall_at": int(d.argmin()) + 1, "largest_rise": round(float(d.max()), 2), "rise_at": int(d.argmax()) + 1,
           "sum_of_falls": round(float(d[d < 0].sum()), 2)}
    if log:
        eff = np.array([x[1] for x in log])
        for c, r in enumerate(ROLES):
            now, open_ = np.array([x[2][c] for x in log]), np.array([x[3][c] for x in log])
            gap, step, xy = ~open_, np.diff(eff[:, c]), np.array([x[0][c] for x in log])
            inside, moved = gap[1:] & gap[:-1], np.hypot(*np.diff(xy, axis=0).T) > 4
            jump = np.flatnonzero(np.diff(now.astype(int)) != 0)
            line = gap & np.array([abs(x[1][c] - (shape.D_BLOCKED + min(80.0, x[5][c]))) < 1e-6 for x in log])
            on_line = line[1:] & line[:-1]
            out[r] = {"gap_as_280_plus_guide": int(line.sum()), "net_reward_there": round(float(-shape.BETA * step[on_line].sum()), 2),
                      "most_lost_there": round(float((np.maximum.accumulate(c0 := np.cumsum(np.r_[0, -shape.BETA * step * on_line])) - c0).max()), 2),
                      "no_way": int((~now).sum()), "gap": int(gap.sum()), "gap_on_the_way_to_the_door": int(sum(g and not x[4][c] for g, x in zip(gap, log))),
                      "constant": int((inside & moved & (np.abs(step) < 1e-6)).sum()), "nearer": int((inside & (step < -1e-6)).sum()), "farther": int((inside & (step > 1e-6)).sum()),
                      "way_appears_or_ends": len(jump), "largest_change_then": round(float(shape.BETA * np.abs(step[jump]).max()), 2) if len(jump) else 0.0,
                      "distance": [round(float(eff[:, c].min()), 1), round(float(eff[:, c].max()), 1)]}
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=list(s5.dp.TRAIN_LEVELS))
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=1_034_000)
    ap.add_argument("--out", type=Path, default=HERE / "potential.json")
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for level in a.levels:
        if str(level) in res:
            continue
        async with s5.LevelEnv(level) as env:
            kw, log = {"comm": False, "protocol": None}, watch(env.shape)
            sp = {r: env.shape.spawn[4 * c:4 * c + 2] for c, r in enumerate(ROLES)}
            row = {"way_from_the_start_with_every_door_open": {r: env.shape.to_door(r, *map(float, sp[r]), None) is not None for r in ROLES}}
            ref = (await env.play(None, [{"seed": 0, "actions": env.ref["actions"]}], **kw))[0]
            row["A, reference"] = numbers(env.shape, ref, None, log)
            if "mech2" in s5.selection_scenarios(level):
                e, cc = s5.scenario(level, "open_B", a.seed0)
                row["B, reference"] = numbers(env.shape, (await env.play(None, [dict(e, actions=env.ref["actions"])], **kw))[0], cc, log)
                f = ROOT / "experiments" / "stage05" / "witness_v31" / f"level_{level:02d}.json"
                w = json.loads(f.read_text()) if f.exists() else {}
                if w.get("replay"):
                    ep = (await env.play(None, [w["replay"]], **kw))[0]
                    row["B, witness"] = numbers(env.shape, ep, cc, log)
                pol = s5.tt.TeacherPolicy.from_checkpoint(a.weights / "view" / f"level_{level:02d}.pt", device="cpu")
                t = float(pol.metadata.get("temperature", 0.0))
                sets = [s5.scenario(level, "open_B", a.seed0 + k) for k in range(a.games)]
                eps = await env.play(s5.at_temperature(pol.actor, t), [dict(x) for x, _ in sets], greedy=not t, **kw)
                row["B, view"] = [numbers(env.shape, ep, c, log) for ep, (_, c) in zip(eps, sets)]
        res[str(level)] = row
        a.out.write_text(json.dumps(res, indent=1))
        print(level, json.dumps({k: v for k, v in row.items() if k != "B, view"}), flush=True)


asyncio.run(main())
