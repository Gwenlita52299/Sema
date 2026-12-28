"""For which groups can the asker of a NEED or HOLD never say RELEASE, on the training levels?

    python tools/check_release_reach.py --out experiments/train_prep/strict_v3/release_reach.json

The answer depends on the map alone (`strict_v3.zone_of`, `crossed`). Two bounds:
  room   the places a character could stand if it could fly and every gate were open: all of the map that is connected to its
         start, with GAP px between its centre and a wall. A group without a pair (place of the request, place beyond) here can never
         be released: its tasks only end by expiry. `share` is the share of the places of a request from which there is one.
  route  the reference run: is there a step on it from which the character could ask, and a later one at which it could release?
A NEED, and a HOLD outside Mechanism I, can be asked within 192 px of a gate of the group. In Mechanism I a HOLD of a group with a
button that has to be held, or of a pulley, can be asked anywhere. `start`: asked at the start, as by a frozen character.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_rollout as br  # noqa: E402
import live_env as le  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402

GRID, GAP = 4, 12                                          # px; centres come to 12.8 px of a wall in the reference runs


def room(level: int, start: tuple[float, float]) -> np.ndarray:
    """Points `(x, y)` on a grid that are connected to `start`."""
    solid = to.load_tile_arrays(level)[0] >= 1
    free = np.zeros((to.MAP_H * 32 // GRID, to.MAP_W * 32 // GRID), bool)
    for j in range(free.shape[0]):
        for i in range(free.shape[1]):
            x, y = i * GRID, j * GRID
            c0, c1, r0, r1 = (x - GAP) // 32, (x + GAP) // 32, (y - GAP) // 32, (y + GAP) // 32
            free[j, i] = c0 >= 0 and r0 >= 0 and c1 < to.MAP_W and r1 < to.MAP_H and not solid[r0:r1 + 1, c0:c1 + 1].any()
    todo, seen = [min(zip(*np.nonzero(free)), key=lambda p: (p[1] * GRID - start[0]) ** 2 + (p[0] * GRID - start[1]) ** 2)], np.zeros_like(free)
    seen[todo[0]] = True
    while todo:
        j, i = todo.pop()
        for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                todo.append((a, b))
    j, i = np.nonzero(seen)
    return np.stack([i * GRID, j * GRID], 1).astype(float)


def pairs(level: int, group: int | None, places: np.ndarray, anywhere: bool, later_only: bool) -> tuple[int, int]:
    """How many of `places` allow a request, and from how many of these some place (a later one) is beyond the gate."""
    gates, asked, good = sv.level_of(level).passages[group], 0, 0
    lo, hi = places.min(0), places.max(0)
    for k, p in enumerate(places):
        if not anywhere and min(np.hypot(p[0] - g[0], p[1] - g[1]) for g in gates) > sv.RADIUS_PX:
            continue
        asked += 1
        zone = sv.zone_of(sv.level_of(level).passages, group, tuple(p))
        # beyond is a half-plane: with free choice, only the extreme places matter
        there = places[k + 1:] if later_only else [(hi[0], p[1]), (lo[0], p[1]), (p[0], hi[1]), (p[0], lo[1])]
        good += any(sv.crossed(zone, tuple(q)) for q in there)
    return asked, good


def reach(pool: le.LivePool, page: int, level: int) -> list[dict]:
    lv, side, out = sv.level_of(level), se.load_sidecar(level), []
    ref = json.loads(s5.REFS.read_text())[str(level)]["actions"]
    env = pool.open(page, level, br.level_seed(level))
    states = br.decode(env._call("c => window.__semaBatchRollout(null, c)", {"episodes": [{"seed": 0, "actions": ref}], "maxSteps": len(ref)})["episodes"][0])["states"]
    for i, role in enumerate(le.ROLES):
        start = tuple(map(float, side["spawn"][role]))
        points, route = room(level, start), np.vstack([start, states[:, 4 * i:4 * i + 2]]).astype(float)
        for group, gates in lv.passages.items():
            g = lv.groups.get(group)
            if g is not None and not g.triggers:
                continue                                    # no request can be about it
            for kind in ("NEED", "HOLD", "HOLD in Mechanism I"):
                if (kind == "NEED" and g is None) or (kind != "NEED" and g is not None and not g.has_pusher) or (kind == "HOLD" and g is None):
                    continue
                anywhere = kind.endswith("I")
                asked, good = pairs(level, group, points, anywhere, False)
                on_route, released = pairs(level, group, route, anywhere, True)
                out.append({"level": level, "role": role, "group": "pulley" if group is None else group, "gates": gates, "kind": kind,
                            "possible": good > 0, "share": round(good / max(1, asked), 3), "route_asks": on_route, "route_releases": released,
                            "start": bool(pairs(level, group, np.vstack([route[:1], points]), True, False)[1] and sv.zone_of(lv.passages, group, start)
                                          and any(sv.crossed(sv.zone_of(lv.passages, group, start), tuple(p)) for p in points))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="+", default=list(se.TRAIN_LEVELS))
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows: list[dict] = []
    with le.LivePool(a.pages) as pool:
        failed = pool.run(a.levels, lambda i, lv: reach(pool, i, lv), lambda _j, r: rows.extend(r) and False)
    rows.sort(key=lambda r: (r["level"], str(r["group"]), r["kind"], r["role"]))
    a.out.write_text(json.dumps(rows, indent=1))
    print(len(rows), "never possible:", [(r["level"], r["group"], r["kind"], r["role"]) for r in rows if not r["possible"]])
    print("never on the reference route:", [(r["level"], r["group"], r["kind"], r["role"]) for r in rows if r["route_asks"] and not r["route_releases"]])
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
