"""The place that the CoT of a character names: `aim:<subgoal>@c,r`, the coarse cell it gets into next.

Until 2026-12-28 it was the cell of the far goal, so that in four of ten moves the text said "go right" and named a cell on the left.
Now: the first coarse cell that the way to the goal enters after the one the character is in (`next_place`). The way is worked out from the
teacher's observation alone, on the map with all doors open: equal observations give equal texts, and no text says which door is shut.
Where the best action goes against the way (`aim_cell`), or there is none, it is the cell next to it that the action goes to. But a character
that presses against something and does not move (`standing`) stays where it is, and says so: its own cell. All of that is counted.
`fits` says which cells a text may name for an action. It is the one rule for data, DAgger, the checks of SFT and the evaluation.
"""
from __future__ import annotations

import heapq
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import route_plan as rp
import sema_format as sf
import sidecar_events as se
import teacher_obs as to

MAP_W, MAP_H = 1248.0, 928.0                               # what observations are scaled by
VERSION = "next-cell/own-sight-v3.1"                       # prompt_contract.COT: the rule of this file / the memory rule behind the goal
SIDE = {a: -1 if a in (1, 3, 6, 8) else 1 if a else 0 for a in (0, 1, 2, 3, 4, 6, 7, 8, 9)} | {5: 0}      # CCG-10: left -1, right 1
STILL = 0.005                                              # of obs[2], the speed: 0.3 px in a step. The same on all levels


def goal_seen(obs: Sequence[float]) -> tuple[float, float]:
    """The goal in a teacher's observation. observeV2 works it out from the map, the character's own place and the mechanisms as it
    sees them, or as its memory has them (what it saw last, and what triggers in sight tell about a door out of sight; never seen: as on
    the map), so neither a hidden device nor theta gets into it."""
    if len(obs) != to.OBS_DIM_V3:                          # the waypoint stood elsewhere before strict-v3.3
        raise ValueError(f"an observation of {len(obs)} numbers, not of {to.OBS_DIM_V3}")
    return round((obs[0] + obs[to.WAYPOINT_AT]) * MAP_W, 1), round((obs[1] + obs[to.WAYPOINT_AT + 1]) * MAP_H, 1)


def standing(obs: Sequence[float]) -> bool:
    """On the ground and not moving sideways, by the teacher's own observation. In the air it is never standing."""
    return obs[4] > 0 and abs(obs[2]) < STILL


# Buttons that only a ball or a box presses: level -> {goal: what presses it}, by their ids on the map. The goal in the observation is the
# button (on level 8, since the retraining, the place where the ball starts), but the character has to get to the object, wherever that is
# by now: there the way of the aim ends. From played episodes (experiments/stage05/waypoints on
# claude/stage05-memory-fix) and of the teachers. Not here: level 24 group 3, level 27 group 3 and level 30 group 0, on which a character steps as well; level 7,
# where the balls take each other's place: teachers press groups 1 and 2 with other balls than the reference, and group 5 never.
# With several objects for a button, the way ends at the one nearest to the character.
PRESSED_BY: dict[int, dict[str, tuple[str, ...]]] = {
    8: {"ball@992,352": ("ball@992,352",), "ball@1088,160": ("ball@1088,160",)},
    19: {"pusher@64,896": ("ball@160,416",)},
    20: {"pusher@352,896": ("ball@384,672",), "pusher@768,896": ("ball@96,608",), "pusher@192,896": ("ball@480,672",)},
    30: {"pusher@592,480": ("box@336,544",)},
}
_SLOTS, _SLOT, _TYPE = 218, 7, {"box": 4, "ball": 7}       # devices in the observation, in the order of the map: type, dx, dy, ...


def _place(device: str) -> tuple[float, float]:
    x, _, y = device.partition("@")[2].partition(",")
    return float(x), float(y)


def end_of_way(level: int, obs: Sequence[float]) -> tuple[float, float]:
    """The goal in the observation, or the ball or box that has to press it: where it is now if the character sees it (the observation
    leaves out what is out of its sight), otherwise where the map has it at the start. Never where it really is unseen."""
    goal = goal_seen(obs)
    things = next((t for target, t in PRESSED_BY.get(level, {}).items() if math.dist(_place(target), goal) < 1), ())
    ids, places = [d["id"] for d in se.load_sidecar(level)["devices"]], []
    for thing in things:
        i = _SLOTS + _SLOT * ids.index(thing)
        seen = round(obs[i]) == _TYPE[thing.partition("@")[0]]
        places.append(((obs[0] + obs[i + 1]) * MAP_W, (obs[1] + obs[i + 2]) * MAP_H) if seen else _place(thing))
    return min(places, key=lambda p: math.dist(p, (obs[0] * MAP_W, obs[1] * MAP_H)), default=goal)


# Where the graph has no way from the start to the exit: ways that the reference went, by level and role (tools/aim_links.py). Nothing of the
# present episode is in them.
LINKS_FILE = Path(__file__).resolve().parents[1] / "configs" / "aim_links.json"


def tile(x: float, y: float) -> tuple[int, int]:
    """The tile of a character with its middle at (x, y), as in `route_plan.Level.node_of`."""
    return int(x // rp.TILE), int((y + rp.FEET - 1) // rp.TILE)


@lru_cache(maxsize=None)
def _links(level: int, role: str) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    """The extra steps of the way, from tile to tile."""
    links = json.loads(LINKS_FILE.read_text())["levels"].get(str(level), {}).get(role, ())
    return tuple((tuple(a), tuple(b)) for x in links for a, b in zip(x["tiles"], x["tiles"][1:]))


@lru_cache(maxsize=None)
def _next(level: int, role: str, goal: tuple[int, int], linked: bool = False) -> dict[tuple[int, int], tuple[int, int]]:
    """Of every place from which there is a way to `goal`: the next place on it.

    route_plan has no edges for stepping off a ledge onto the platform of a pulley in its shaft (level 4 starts with that): added here."""
    L, out, rev = rp.graph(level, role, None)
    dist, nxt = rp._dijkstra(level, role, None, (goal,))
    way = {n: t for n, (t, _kind) in nxt.items()}
    drop: dict[tuple[int, int], tuple[float, tuple[int, int]]] = {}
    for c, r in out if L.shaft_only else ():
        if (c, r) in dist:
            continue
        for d in (-1, 1):
            if L.stand(c + d, r) or L.stand(c + d, r - 1) or not L.body_free(c + d, r):
                continue
            for t in L.fall_targets(c + d, r):
                if t in L.shaft_only and t in dist:
                    drop[c, r] = min(drop.get((c, r), (math.inf, t)), (dist[t] + 1.5 + 1.1 * abs(t[0] - c) + 0.5 * (t[1] - r), t))
    far = {n: v for n, (v, _t) in drop.items()}
    more = {n: t for n, (_v, t) in drop.items()}
    todo = [(v, n) for n, v in far.items()]
    heapq.heapify(todo)
    while todo:
        v, n = heapq.heappop(todo)
        if v > far[n]:
            continue
        for p, cost in rev.get(n, ()):
            if p not in dist and v + cost < far.get(p, math.inf):
                far[p], more[p] = v + cost, n
                heapq.heappush(todo, (v + cost, p))
    base = {**more, **way}
    links = _links(level, role) if linked else ()
    if not links:
        return base
    best, back, new = {**dist, **far, goal: 0.0}, {n: list(ps) for n, ps in rev.items()}, {}
    for a, b in links:
        back.setdefault(b, []).append((a, math.dist(a, b)))
    todo = [(v, n) for n, v in best.items()]
    heapq.heapify(todo)
    while todo:
        v, n = heapq.heappop(todo)
        if v > best[n]:
            continue
        for p, cost in back.get(n, ()):
            if p != goal and p not in base and v + cost < best.get(p, math.inf):       # a way that the graph has stays as it is
                best[p], new[p] = v + cost, n
                heapq.heappush(todo, (v + cost, p))
    return {**new, **base}


def _enters(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float] | None:
    """Where the straight line from a to b gets into another coarse cell (just inside it), or None."""
    here, best = sf.cell_clamped(*a), None
    for k in (0, 1):
        d = b[k] - a[k]
        if d:
            edge = (a[k] // sf.CELL + (d > 0)) * sf.CELL
            s = (edge - a[k]) / d
            while 0 <= s <= 1:
                p = tuple(a[i] + s * (b[i] - a[i]) if i != k else edge + (0.5 if d > 0 else -0.5) for i in (0, 1))
                if sf.cell_clamped(*p) != here:            # the last column and row are wider than the map
                    if best is None or s < best[0]:
                        best = (s, p)
                    break
                edge += math.copysign(sf.CELL, d)
                s = (edge - a[k]) / d
    return best and best[1]


def next_place(level: int, role: str, obs: Sequence[float]) -> tuple[float, float] | None:
    """Where the character with this observation gets into the next coarse cell on its way; its own place if the way ends before that.

    The observation keeps a pulley as the goal after the ride. From where there is no way back to it the way is that to the own exit.
    Only if the graph has no way to either, the links of the reference are used as well (`_links`). None: no way even so."""
    at = (float(obs[0]) * MAP_W, float(obs[1]) * MAP_H)
    L = rp.graph(level, role, None)[0]
    node, here = L.node_of(*at), tile(*at)
    goals = (end_of_way(level, obs), se.load_sidecar(level)["exits"][role])
    for linked, goal in [(k, goal) for k in (False, True) for goal in goals]:
        n = here if linked and any(here in link for link in _links(level, role)) else node
        g = L.near(int(goal[0] // rp.TILE), int(goal[1] // rp.TILE), rad=3)
        way = _next(level, role, g, linked) if g is not None else {}
        if g is None or n is None or (n != g and n not in way):
            continue
        a, seen = at, set()
        while n not in seen:
            seen.add(n)
            b = ((n[0] + 0.5) * rp.TILE, (n[1] + 1) * rp.TILE - rp.FEET)                # the character standing there
            p = _enters(a, b)
            if p:
                return round(p[0], 1), round(p[1], 1)
            if n == g:
                break
            a, n = b, way[n]
        return round(at[0], 1), round(at[1], 1)
    return None


def fits(here: tuple[int, int], aim: tuple[int, int], action: int) -> bool:
    """May a character in the cell `here` whose action is `action` say that it aims at the cell `aim`?

    All: `here` or one of the eight cells around it. Moving left or right, on the ground or with a jump: not in a column on the other
    side (rows are free: a slope, a ledge and a jump lead up and down). Jumping straight up: not in a row below. Standing still:
    no more than that, it says where the way goes on. There is no action for falling; in the air the rule is that of the action."""
    dc, dr = aim[0] - here[0], aim[1] - here[1]
    return abs(dc) <= 1 and abs(dr) <= 1 and dc * SIDE[action] >= 0 and not (action == 5 and dr > 0)


def aim_cell(here: tuple[int, int], action: int, place: tuple[float, float] | None, still: bool = False) -> tuple[tuple[int, int], str]:
    """The cell to name, and why: "way"; "waiting": it goes against the way but does not move (`still`); or for a fallback to where the
    action goes "no way" or "against the way"."""
    if place is not None:
        cell = sf.cell_clamped(*place)
        if fits(here, cell, action):
            return cell, "way"
        if still and SIDE[action]:
            return here, "waiting"
    return sf.clamp_cell(here[0] + SIDE[action], here[1] - (action == 5)), "no way" if place is None else "against the way"


def why_against(level: int, role: str, at: tuple[float, float], action: int, obs: Sequence[float]) -> str:
    """For reports: what is going on where the best action goes against the way."""
    if not obs[4] > 0:
        return "in the air"
    if obs[365] > 0:                                       # an open request of the partner
        task = list(obs)
        task[to.WAYPOINT_AT], task[to.WAYPOINT_AT + 1] = obs[368], obs[369]
        place = next_place(level, role, task)
        if place and fits(sf.cell_clamped(*at), sf.cell_clamped(*place), action):
            return "on the way to what the partner asked for"
    return "other"


def at_wall(level: int, role: str, at: tuple[float, float], action: int) -> bool:
    """Is there a wall of the map on the side the action goes to? Otherwise it is a shut door, a platform or the partner."""
    L, c, r = rp.graph(level, role, None)[0], int(at[0] // rp.TILE), int((at[1] + rp.FEET - 1) // rp.TILE)
    return all(not L.free(c + SIDE[action], r - k) for k in (0, 1))


def reasons(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """`aim_from` of the samples, counted (for the summary of a data set)."""
    out: dict[str, int] = {}
    for r in rows:
        k = r.get("aim_from")
        if k:
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))
