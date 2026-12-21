"""Per-episode skill metrics that separate the two things a SEMA policy must learn (user decision 2026-12-06):

  (a) hazards  -- getting past liquid pools that kill you: approaches, safe crossings, deaths in the pool
  (b) switches -- operating mechanisms: which lever/button/pulley events happened, at which step, and by whom

Inputs are per-step records {"state": gameAPI.getState(), "mechanisms": __semaMechanisms(), "dying": {fb, wg}}
as written by tools/record_demo.py (steps.jsonl) and collected by tools/eval_sema.py, so demos and policy
episodes are scored the same way. Pools come from the level's Tiled map (Ground layer): gid 6 water (kills
Fireboy), gid 7 lava (kills Watergirl), gid 8 goo (kills both) -- checked on levels 2, 6, 7 against screenshots.

    python3 tools/skill_metrics.py results/demos/level_07/<episode>     # one demo episode
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sidecar_events import first_steps, load_sidecar  # noqa: E402

GAME = ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld/games/gameworld-games/benchmark/12_fireboy-and-watergirl"
TILE = 32
LIQUID = {6: "water", 7: "lava", 8: "goo"}
DEADLY = {"water": ("fb",), "lava": ("wg",), "goo": ("fb", "wg")}
BAND_ABOVE = 160            # px above the pool surface still counted as "at the pool" (covers a jump arc)
BAND_BELOW = 32
EDGE = 8                    # px beyond the pool edges that count as being on one side
APPROACH = 64               # px from an edge that counts as an approach
TRIGGER_NEAR = 128          # px: max distance for attributing a switch event to a character
ROLE_KEY = {"fb": "player", "wg": "watergirl"}


@lru_cache(maxsize=None)
def pools(level: int) -> tuple[dict, ...]:
    """Contiguous horizontal runs of one liquid in one tile row: {liquid, deadly_to, y (surface), x0, x1 (px)}."""
    m = json.loads((GAME / load_sidecar(level)["map"]).read_text())
    g = next(L for L in m["layers"] if L["type"] == "tilelayer")
    w = g["width"]
    out, cur = [], None
    for i, gid in enumerate(g["data"] + [0]):
        r, c = divmod(i, w)
        liq = LIQUID.get(gid)
        if cur and (liq != cur["liquid"] or r != cur["row"] or c == 0):
            out.append(cur); cur = None
        if liq and cur is None:
            cur = {"liquid": liq, "row": r, "c0": c, "c1": c}
        elif liq:
            cur["c1"] = c
    return tuple({"liquid": p["liquid"], "deadly_to": DEADLY[p["liquid"]], "y": p["row"] * TILE,
                  "x0": p["c0"] * TILE, "x1": (p["c1"] + 1) * TILE} for p in out)


def _pos(state: dict | None, role: str):
    c = (((state or {}).get("game_state") or {}).get(ROLE_KEY[role])) or {}
    return (c["x"], c["y"]) if "x" in c and "y" in c else None


def hazard_metrics(level: int, steps: list[dict]) -> dict:
    """Per role, over the pools that are deadly to it: approaches, safe crossings, deaths."""
    res = {}
    for role in ("fb", "wg"):
        mine = [p for p in pools(level) if role in p["deadly_to"]]
        stat = {"pools": len(mine), "approaches": 0, "crossings": 0, "deaths": 0, "death_pool": None}
        side = [None] * len(mine)          # last side ("L"/"R") while in the pool band
        near = [False] * len(mine)
        dead = False
        for s in steps:
            p = _pos(s.get("state"), role)
            dying = bool((s.get("dying") or {}).get(role))
            if p is None:
                continue
            x, y = p
            for j, pl in enumerate(mine):
                in_band = pl["y"] - BAND_ABOVE <= y <= pl["y"] + BAND_BELOW
                if not in_band:
                    side[j], near[j] = None, False
                    continue
                if not near[j] and pl["x0"] - APPROACH <= x <= pl["x1"] + APPROACH:
                    near[j] = True
                    stat["approaches"] += 1
                sd = "L" if x < pl["x0"] - EDGE else "R" if x > pl["x1"] + EDGE else None
                if sd and side[j] and sd != side[j] and not dying:
                    stat["crossings"] += 1
                if sd:
                    side[j] = sd
                if dying and not dead and pl["x0"] - EDGE <= x <= pl["x1"] + EDGE and y >= pl["y"] - TILE:
                    stat["deaths"] += 1
                    stat["death_pool"] = f"{pl['liquid']}@{pl['x0']}-{pl['x1']},{pl['y']}"
            dead = dead or dying
        res[role] = stat
    return res


def switch_metrics(level: int, steps: list[dict], firsts: dict[str, int | None] | None = None) -> dict:
    """Mechanism events (sidecar ids) reached, the step, and the character nearest to a trigger of the group.
    firsts: {event_id: step} from elsewhere (demos recorded before live mechanisms: stuck_points.final_events)."""
    sc = load_sidecar(level)
    by_id = {d["id"]: d for d in sc["devices"]}
    if firsts is None:
        firsts = first_steps(sc, steps)
    events = []
    for e in sc["events"]:
        if e["kind"] in ("exit",):
            continue
        k = firsts.get(e["id"])
        by = None
        if k is not None and e["kind"] == "group_on":
            trig = [by_id[t] for t in (sc["groups"].get(str(e["group"])) or {}).get("triggers", []) if t in by_id]
            best = None
            for role in ("fb", "wg"):
                p = _pos(steps[k].get("state"), role)
                if p is None:
                    continue
                for t in trig:
                    d = ((p[0] - t["x"]) ** 2 + (p[1] - t["y"]) ** 2) ** 0.5
                    if best is None or d < best[0]:
                        best = (d, role)
            by = best[1] if best and best[0] <= TRIGGER_NEAR else "unknown"
        events.append({"id": e["id"], "kind": e["kind"], "milestone": bool(e.get("milestone")), "step": k, "by": by})
    reached = [e for e in events if e["step"] is not None]
    return {"events": events, "n_events": len(events), "reached": len(reached),
            "milestones": sum(e["milestone"] for e in events), "milestones_reached": sum(e["milestone"] for e in reached),
            "by_role": {r: sum(e["by"] == r for e in reached) for r in ("fb", "wg")}}


def episode_metrics(level: int, steps: list[dict], firsts: dict[str, int | None] | None = None) -> dict:
    return {"hazards": hazard_metrics(level, steps), "switches": switch_metrics(level, steps, firsts)}


def demo_metrics(ep: Path) -> tuple[int, dict]:
    """Demos: live mechanisms when recorded (recorder >= 0.2), else the backfilled event steps."""
    lv, steps = load_demo_steps(ep)
    return lv, episode_metrics(lv, steps, None)


def load_demo_steps(ep: Path) -> tuple[int, list[dict]]:
    meta = json.loads((ep / "meta.json").read_text())
    steps = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
    return int(meta["level"]), steps


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        lv, m = demo_metrics(Path(arg))
        print(json.dumps({"episode": arg, "level": lv, **m}, indent=1))
