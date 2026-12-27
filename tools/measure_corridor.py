#!/usr/bin/env python3
"""How far may a character be from the reference route before DAgger calls it lost? Training levels only.

The rule was fixed before measuring. The threshold is the smallest multiple of 16 px at which
  - the 24 reference runs raise no alarm, and
  - at most 5% of the episodes won by trained teachers do (nominal gates: Mechanism I, and II with theta = A).
A level where more than 20% of at least 10 such episodes still raise one has no reliable reference: DAgger switches the trigger
off there, as it does for theta = B, where the gates start the other way round and another way may be right.

Detection is measured on deliberate detours: the reference up to a random step, then one character keeps to a single action for
35 steps while the other stands. It counts as a detour if nobody died and that character ends, for 5 steps, at a place from which
walking back to its route costs at least 4 tiles on the walking graph (all gates open). That is not the distance being judged,
which is the straight one to the nearest point of the route. Going back along the route is not a detour in this sense.

    python tools/measure_corridor.py routes                                    # configs/stage0/ref_routes.json
    python tools/measure_corridor.py play --levels 1 2 --teachers DIR... --out part.json
    python tools/measure_corridor.py choose part*.json --out experiments/train_prep/corridor.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import route_plan as rp  # noqa: E402
import stage05_train as st  # noqa: E402
import train_teacher as tt  # noqa: E402

XY = {"fb": slice(0, 2), "wg": slice(4, 6)}                # columns of the recorded states
GRID = tuple(range(32, 513, 16))
FAMILIES = ("oracle_comm", "oracle_comm_gru", "no_comm_gru")
DETOUR_STEPS, BACK_TILES, SEED0 = 35, 4.0, 990_000


def worst_run(d: np.ndarray, persist: int = dr.DEFAULT_CORRIDOR_PERSIST) -> float:
    """The largest threshold below which `persist` steps in a row are too far: an alarm at every threshold under it."""
    return max((float(d[i:i + persist].min()) for i in range(len(d) - persist + 1)), default=0.0)


def farthest(states: np.ndarray, routes: dict[str, np.ndarray]) -> float:
    return max(worst_run(np.array([dr.route_distance(routes[r], p) for p in states[:, XY[r]]])) for r in XY)


async def routes() -> None:
    out = {}
    for lv in cs.TRAIN_LEVELS:
        async with st.LevelEnv(lv) as env:
            way = env.shape.route                          # spawn first, then the state after every step
            out[lv] = {r: [[round(float(x), 1) for x in p] for p in way[:, c]] for r, c in (("fb", [0, 1]), ("wg", [2, 3]))}
    dr.REF_ROUTES.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def way_back(level: int, role: str, route: np.ndarray) -> Any:
    grid = rp.graph(level, role, None)[0]
    on = {n for n in (grid.node_of(*p) for p in route) if n is not None}
    dist = rp._dijkstra(level, role, None, tuple(on))[0]
    return lambda p: None if (n := grid.node_of(*p)) is None else 0.0 if n in on else float(dist.get(n, np.inf))


async def play(level: int, teachers: list[Path], per_mech: int, detours: int) -> dict[str, Any]:
    route = {r: np.array(xy) for r, xy in dr.reference_route(level).items()}
    res: dict[str, Any] = {"level": level, "won": [], "detours": []}
    async with st.LevelEnv(level) as env:
        ref = env.ref["actions"]
        ep = (await env.play(None, [{"seed": 0, "actions": ref}], comm=False, obs=False))[0]
        res["reference"] = farthest(np.asarray(ep["states"]), route)
        for d in teachers:
            for fam in FAMILIES:
                f = d / fam / f"level_{level:02d}.pt"
                if not f.exists():
                    continue
                pol = tt.TeacherPolicy.from_checkpoint(f, device="cpu")
                w = st.at_temperature(pol.actor, pol.metadata["temperature"])
                for mech in ("mech1", "mech2"):
                    sets = st.eval_set(level, mech, per_mech, SEED0)
                    for e, (_, cc) in zip(await env.play(w, [x for x, _ in sets], comm=pol.comm_enabled, obs=False), sets):
                        if e["outcome"] == "success":
                            res["won"].append({"teacher": fam, "mech": mech, "theta": cc.phase_theta,
                                               "px": round(farthest(np.asarray(e["states"]), route), 1)})
        rng, runs = np.random.default_rng(level), []
        for k in range(detours):
            t0, who, act = int(rng.integers(5, max(6, len(ref) - 5))), k % 2, int(rng.choice([1, 2, 6, 7]))
            pair = [act if i == who else 0 for i in range(2)]
            runs.append((t0, "fb" if who == 0 else "wg", act, {"seed": 0, "actions": [*ref[:t0], *[pair] * DETOUR_STEPS]}))
        back = {r: way_back(level, r, route[r]) for r in XY}
        for (t0, role, act, _), e in zip(runs, await env.play(None, [r[3] for r in runs], comm=False, obs=False)):
            s = np.asarray(e["states"])
            if e["outcome"] in ("death", "success") or len(s) < t0 + DETOUR_STEPS:
                continue
            costs = [c for c in map(back[role], s[-5:, XY[role]]) if c is not None]
            if len(costs) == 5 and min(costs) >= BACK_TILES:
                res["detours"].append({"role": role, "action": act, "t0": t0, "back_tiles": round(min(min(costs), 999.0), 1),
                                       "px": round(farthest(s[t0:], route), 1)})
    print(level, "reference", res["reference"], "won", len(res["won"]), "detours", len(res["detours"]), flush=True)
    return res


def choose(parts: list[Path]) -> dict[str, Any]:
    levels = sorted((r for p in parts for r in json.loads(p.read_text())), key=lambda r: r["level"])
    share = lambda xs, t: round(sum(x["px"] > t for x in xs) / len(xs), 4) if xs else None  # noqa: E731
    won = [w for r in levels for w in r["won"]]
    nominal, flipped = [w for w in won if w["theta"] != "B"], [w for w in won if w["theta"] == "B"]
    detours = [d for r in levels for d in r["detours"]]
    table = {t: {"reference_runs": sum(r["reference"] > t for r in levels), "won_nominal": share(nominal, t),
                 "won_theta_B": share(flipped, t), "detours_found": share(detours, t)} for t in GRID}
    pick = next((t for t, x in table.items() if not x["reference_runs"] and x["won_nominal"] <= 0.05), None)
    per_level = {}
    for r in levels:
        mine = [w for w in r["won"] if w["theta"] != "B"]
        per_level[r["level"]] = {"won_nominal": len(mine), "false_alarms": share(mine, pick or GRID[-1]),
                                 "detours": len(r["detours"]), "detours_found": share(r["detours"], pick or GRID[-1])}
    off = [lv for lv, x in per_level.items() if x["won_nominal"] >= 10 and x["false_alarms"] > 0.20]
    return {"threshold_px": pick, "levels_without_reliable_reference": off, "levels_with_teachers": sum(bool(r["won"]) for r in levels),
            "episodes": {"won_nominal": len(nominal), "won_theta_B": len(flipped), "detours": len(detours)},
            "by_threshold": table, "by_level": per_level}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("routes", "play", "choose"))
    ap.add_argument("parts", nargs="*", type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=list(cs.TRAIN_LEVELS))
    ap.add_argument("--teachers", type=Path, nargs="*", default=[])
    ap.add_argument("--episodes", type=int, default=24, help="per teacher and mechanism")
    ap.add_argument("--detours", type=int, default=60, help="tried per level")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.what == "routes":
        return asyncio.run(routes())

    async def every() -> list[dict[str, Any]]:
        return [await play(lv, a.teachers, a.episodes, a.detours) for lv in a.levels]

    res = asyncio.run(every()) if a.what == "play" else choose(a.parts)
    a.out.write_text(json.dumps(res, indent=1))
    if a.what == "choose":
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
