"""Milestone events of one episode, from its sidecar and per-step mechanism snapshots (step 5; Q48 rule 3, Q55).

    python3 tools/sidecar_events.py results/demos/level_05/<episode>      # prints {event id: first step}

Library use: first_steps(sidecar, steps) -> {event_id: step index or None}. `steps` are steps.jsonl rows; each needs
`mechanisms` (tools/recorder/mechanisms.js) and `state` (getState()). The same code serves R_task at RL time.

Event kinds (tools/make_sidecars.py writes them):
  group_on     mechanisms.groups[g] == 1
  group_open   every receiver of the group has moved >= fraction of its open travel from where it started
               (sliding: displacement along (open_dx, open_dy); rotating: |angle change| vs |open_dtheta|;
               fans: running). This is "the path is open", the DONE anchor.
  pulley_used  either pulley platform moved >= platform_moved_px from its start
  exit         the role's distance to its exit < 1 (getState)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIDECARS = ROOT / "configs" / "sidecars"
HOLDOUT = frozenset({10, 13, 14, 18, 22, 25, 29, 32})  # Q65 strict zero-touch held-out levels
TRAIN_LEVELS = tuple(lv for lv in range(1, 33) if lv not in HOLDOUT)
GROUP_COLOR = {1: 'red', 2: 'green', 3: 'blue', 4: 'yellow', 5: 'pink', 6: 'cyan', 7: 'purple'}


def group_color(g) -> str:
    try:
        return GROUP_COLOR.get(int(str(g)[0]), 'white')
    except ValueError:
        return 'white'


def load_sidecar(level: int) -> dict:
    return json.loads((SIDECARS / f"level_{int(level):02d}.json").read_text())


def _devices(mech: dict | None) -> dict[str, dict]:
    return {d["id"]: d for d in (mech or {}).get("devices") or [] if "id" in d}


def _match(dev: dict, live: dict[str, dict]) -> dict | None:
    """Live device for a sidecar device: by id, else (balls, small offsets) nearest of the same type within 48 px."""
    if dev["id"] in live:
        return live[dev["id"]]
    best, bd = None, 48.0
    for d in live.values():
        if d.get("type") == dev["type"] and "x" in d:
            dist = math.dist((d["x"], d["y"]), (dev["x"], dev["y"]))
            if dist <= bd:
                best, bd = d, dist
    return best


def receiver_fraction(dev: dict, start: dict, now: dict) -> float:
    """How far a receiver has travelled towards its open position, 0..1+."""
    if "open_dtheta" in dev:
        return abs((now.get("a") or 0) - (start.get("a") or 0)) / abs(dev["open_dtheta"])
    if dev.get("open_dx") or dev.get("open_dy"):
        ox, oy = dev.get("open_dx") or 0.0, dev.get("open_dy") or 0.0
        mx, my = (now.get("x", 0) - start.get("x", 0)), (now.get("y", 0) - start.get("y", 0))
        return (mx * ox + my * oy) / (ox * ox + oy * oy)
    if dev["type"] == "wind":
        return 1.0 if now.get("running") else 0.0
    return 1.0 if now.get("state") else 0.0


def first_steps(sidecar: dict, steps: list[dict]) -> dict[str, int | None]:
    by_id = {d["id"]: d for d in sidecar["devices"]}
    out: dict[str, int | None] = {e["id"]: None for e in sidecar["events"]}
    start: dict[str, dict] = {}
    for k, s in enumerate(steps):
        mech = s.get("mechanisms")
        live = _devices(mech)
        if live:
            for dev in sidecar["devices"]:
                if dev["id"] not in start:
                    m = _match(dev, live)
                    if m is not None:
                        start[dev["id"]] = m
        gs = ((s.get("state") or {}).get("game_state")) or {}
        for e in sidecar["events"]:
            if out[e["id"]] is not None:
                continue
            kind, det = e["kind"], e.get("detect") or {}
            hit = False
            if kind == "exit":
                dist = gs.get("fireboy_distance_to_goal" if e["who"] == "fb" else "watergirl_distance_to_goal")
                hit = dist is not None and dist < 1.0
            elif not live:
                continue
            elif kind == "group_on":
                hit = all(int((mech.get("groups") or {}).get(g, 0)) == int(v) for g, v in det["groups"].items())
            elif kind == "group_open":
                fr = []
                for rid in det["receivers_moved"]:
                    m = _match(by_id[rid], live)
                    if m is None or rid not in start:
                        fr.append(0.0)
                    else:
                        fr.append(receiver_fraction(by_id[rid], start[rid], m))
                hit = bool(fr) and min(fr) >= det.get("fraction", 0.9)
            elif kind == "pulley_used":
                m, s0 = _match(by_id[det["device"]], live), start.get(det["device"])
                if m and s0 and "p1" in m and "p1" in s0:
                    hit = max(abs(m["p1"][1] - s0["p1"][1]), abs(m["p2"][1] - s0["p2"][1])) >= det["platform_moved_px"]
            if hit:
                out[e["id"]] = k
    return out


def main(argv: list[str]) -> int:
    for p in argv:
        ep = Path(p)
        meta = json.loads((ep / "meta.json").read_text())
        steps = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
        res = first_steps(load_sidecar(meta["level"]), steps)
        print(ep.name, json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
