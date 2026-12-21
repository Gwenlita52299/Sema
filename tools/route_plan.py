"""Tile-grid physics + goal-stack route planner for Forest Temple levels.

Used to synthesize self-view spatial CoT (`sema_format.spatial_cot`) and route hints. Only the role's own position,
the static map, observable device/mechanism states (and lawful partner message beliefs in SFT) are used — never the
hidden partner's position.

Key physics & planning rules (calibrated on L1-L8 demos and step2b temp=0.6 audits):
  - Grid: 39 x 29 tiles of 32 px. `_cells` uses a 4 px overlap tolerance so 1 px object bleed never walls off a corridor.
  - Standing cells (c, r): feet on top of row r + 1 (solid, slope, platform, or non-deadly liquid); rows r, r - 1 free.
  - Walk: flat (c +- 1, r), 1-tile step up (c +- 1, r - 1), and 1-tile downward slope/step (c +- 1, r + 1).
  - Jump: max vertical rise JUMP_UP = 3 (4 only when landing on a floor slope 2/3 within dx <= 3); horizontal span up to
    JUMP_DX_LIQUID = 6 across liquid pools and JUMP_DX_CHASM = 5 across empty chasms; per-dy upward dx caps; jump cost
    strictly penalizes horizontal span (`3.0 + 1.4*|dx| + 1.5*|dy|`) so routes walk to the ledge edge before jumping.
  - Wind (L3): only active inside the actual fan columns c0..c1; while rising far below the exit ledge, dir is "none".
  - Pulley (L4, L5): modeled as a coupled two-end physical device (no static floor on empty shaft rows; jump forbidden
    inside empty shaft cells; riding up requires opposite end weighted by a box or partner; two-player balance on L5).
  - Triggers (3 occupancy modes):
      * latch      (lever): stays open once triggered.
      * ball_latch (pusher triggered by a rolling ball, e.g. L8): stays open once the ball drops onto it.
      * hold       (player-reachable pusher, e.g. L1 g5, L2 g0/g2, L4 g5): momentary, requires holding while partner acts.
  - Goal-subgoal dependency stack: traces blockers backward from exit through closed gates/lifts, ball triggers (with
    prerequisites), pushable step/counterweight boxes, and unweighted pulleys.
  - Takeoff separation: `waypoint()` reports `kind="walk"` while > 1 tile away from the takeoff cell and switches to
    `kind="jump"/"fall"/"wind"/"lift"` inside the takeoff zone.

    python3 tools/route_plan.py 1 fb 96 860 [open groups...]
"""
from __future__ import annotations

import heapq
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sidecar_events import load_sidecar  # noqa: E402
from skill_metrics import DEADLY, GAME, LIQUID, TILE  # noqa: E402

SOLID = {1, 2, 3}       # full block (1) and the two floor slopes (2, 3): walls and floors
FLOOR_SLOPE = {2, 3}    # half-empty floor slopes (effective landing height ~0.5 tile lower than full block)
SLOPE = {4, 5}          # ceiling slopes (upper corner solid): floor from above, never blocks body
FEET = 35.45            # px from character centre (game y) down to feet
CLEAR = 2               # free rows a standing character needs
MAP_W = 39 * TILE

# Calibrated reach constants (verified on L1-L8 maps & demos)
JUMP_UP = 3
JUMP_UP_SLOPE = 4       # landing on a floor slope (2/3) reaches ~3.5 tiles (e.g. L2 bottom-right (37,23)->(34,19))
JUMP_DX_UP = {1: 5, 2: 5, 3: 5, 4: 3}
JUMP_DX_LIQUID = 6      # 5-tile liquid pools (L1, L8) -> 6 tiles centre-to-centre
JUMP_DX_CHASM = 5       # empty chasms (blocks illegal 6-tile jump over L2 top bridge)
JUMP_DOWN = 3
FALL_DRIFT = 6          # columns of air control while falling off a ledge
WIND_SIDE = 3           # columns beside a fan column you can drift onto near the top
WIND_STEER_ROWS = 3     # in a fan, steer toward the landing ledge once feet are within this many rows of it
CELL_EPS = 4.0          # px overlap threshold for _cells (prevents 1 px bleed walling off corridors like L8 (19,12))
JUMP_LEAD_PX = 112.0    # 3.5 tiles (~1.5-2 full-speed action steps): calibrated peak F1 (0.631) & 96.8% hazard-jump recall
MANEUVER_LEAD_PX = 64.0 # 2 tiles lead for fall / lift / wind approaches


# Declarative dynamic-object couplings (supplementing sidecar data; can also be overridden via sidecar keys).
# ball_triggers: level -> {group: {ball_id, pos:(x,y), stand:(c,r), push_dir:"L"/"R", prereq:(groups...)}}
DEFAULT_BALL_TRIGGERS: dict[int, dict[int, dict]] = {
    8: {
        5: {"ball_id": "ball@992,352", "pos": (992.0, 352.0), "stand": (30, 11), "push_dir": "R", "prereq": (), "prefer_role": "wg"},
        0: {"ball_id": "ball@1088,160", "pos": (1088.0, 160.0), "stand": (33, 5), "push_dir": "R", "prereq": (5,), "prefer_role": "wg"},
    },
}

# box_tasks: level -> [{box_id, kind:"step"/"pulley", push_dir, target_x, target_cells:((c,r),...),
#                       pulley_id, lifts_end, role_hint}]
DEFAULT_BOX_TASKS: dict[int, tuple[dict, ...]] = {
    1: (
        {
            "box_id": "box@736,256",
            "kind": "step",
            "push_dir": "L",
            "target_x": 208.0,
            "target_cells": ((6, 9), (7, 9)),     # box top at row 9 -> standing row 8 -> climbs 10->8->6
            "min_y": 200.0,
            "max_y": 360.0,
        },
    ),
    4: (
        {
            "box_id": "box@1087,127",
            "kind": "pulley",
            "push_dir": "L",
            "target_x": 912.0,
            "target_cells": (),
            "pulley_id": "pulley@80,890",
            "lifts_end": 0,                       # pushing onto right end (1) lifts left end (0)
            "role_hint": "wg",
            "min_y": 60.0,
            "max_y": 220.0,
        },
    ),
}

# Two-player balance pulleys where roles ride outer shafts to mid-shaft exits (L5).
DEFAULT_BALANCE_PULLEYS: dict[int, dict] = {
    5: {
        "pulley_id": "pulley@144,832",
        "role_end": {"wg": 0, "fb": 1},           # wg rides left shaft (end 0), fb rides right shaft (end 1)
        "exit_row": {"wg": 16, "fb": 16},
        "shaft_cols": {"wg": (2, 6), "fb": (31, 36)},
    },
}


@dataclass(frozen=True)
class PlanState:
    """Observable + lawful-belief dynamic state for one planning query (hashable for caching)."""
    pulley_dy: tuple[tuple[str, float, float], ...] = ()          # ((pulley_id, dy0_up_px, dy1_up_px), ...)
    pulley_weighted: frozenset[tuple[str, int]] = frozenset()     # {(pulley_id, lifted_end_idx)}
    boxes_placed: frozenset[str] = frozenset()                    # {box_id} already at target
    box_pos: tuple[tuple[str, float, float], ...] = ()            # live ((box_id, x, y), ...)
    hold_groups: frozenset[int] = frozenset()                     # groups this role is actively assigned to hold
    partner_hold_groups: frozenset[int] = frozenset()             # groups partner is holding (via msg/visible state)
    partner_done_groups: frozenset[int] = frozenset()             # groups partner has reported DONE/cleared


def _props(o: dict) -> dict:
    p = o.get("properties") or {}
    return {q["name"]: q["value"] for q in p} if isinstance(p, list) else dict(p)


@lru_cache(maxsize=None)
def grid(level: int) -> tuple[tuple[int, ...], int, int]:
    m = json.loads((GAME / load_sidecar(level)["map"]).read_text())
    g = next(L for L in m["layers"] if L["type"] == "tilelayer")
    return tuple(g["data"]), g["width"], g["height"]


@lru_cache(maxsize=None)
def ball_triggers(level: int) -> dict[int, dict]:
    sc = load_sidecar(level)
    raw = sc.get("ball_triggers")
    if raw:
        return {int(g): v for g, v in raw.items()}
    return dict(DEFAULT_BALL_TRIGGERS.get(level, {}))


@lru_cache(maxsize=None)
def box_tasks(level: int) -> tuple[dict, ...]:
    sc = load_sidecar(level)
    raw = sc.get("box_tasks")
    if raw:
        return tuple(raw)
    return DEFAULT_BOX_TASKS.get(level, ())


@lru_cache(maxsize=None)
def trigger_mode(level: int, group: int) -> str:
    """Occupancy mode of a group's trigger: 'latch' (lever), 'ball_latch' (ball->pusher), or 'hold' (player pusher)."""
    if group in ball_triggers(level):
        return "ball_latch"
    sc = load_sidecar(level)
    by_id = {d["id"]: d for d in sc.get("devices", [])}
    tids = (sc.get("groups", {}).get(str(group)) or {}).get("triggers", [])
    types = {by_id[t]["type"] for t in tids if t in by_id}
    if "lever" in types:
        return "latch"
    if "pusher" in types:
        return "hold"
    return "latch"


@lru_cache(maxsize=None)
def devices(level: int) -> tuple[dict, ...]:
    """Map objects that change the graph."""
    sc = load_sidecar(level)
    group_of = {r: int(g) for g, v in sc.get("groups", {}).items() for r in v.get("receivers", [])}
    by_id = {d["id"]: d for d in sc.get("devices", [])}
    m = json.loads((GAME / sc["map"]).read_text())
    out = []
    for L in m["layers"]:
        if L.get("type") != "objectgroup" or L.get("name") != "Objects":
            continue
        for o in L["objects"]:
            p, kind = _props(o), (o.get("type") or o.get("name") or "")
            x, y, w, h = o["x"], o["y"], o["width"], o["height"]
            if o.get("gid"):
                y -= h                                    # tile objects are anchored at bottom-left
            if kind == "platform":
                cid = f"platform@{round(x + w / 2)},{round(y + h / 2)}"
                g = group_of.get(cid, p.get("group"))
                dx, dy = int(p.get("dx", 0)), int(p.get("dy", 0))
                sd = by_id.get(cid) or {}
                if sd.get("open_dx") is not None or sd.get("open_dy") is not None:
                    dx, dy = round((sd.get("open_dx") or 0) / TILE), round((sd.get("open_dy") or 0) / TILE)
                out.append({
                    "id": cid,
                    "kind": "lift" if w > h else "gate",
                    "rect": (x, y, w, h),
                    "group": int(g) if g is not None else None,
                    "dx": dx,
                    "dy": dy,
                })
            elif kind == "hanging":
                out.append({
                    "id": f"hanging@{round(x)},{round(y)}",
                    "kind": "hanging",
                    "rect": (x - 3 * TILE, (int(y // TILE) + 3) * TILE, 6 * TILE, 2 * TILE),
                    "group": None,
                })
    for d in sc.get("devices", []):
        if d["type"] == "wind" and (d.get("props") or {}).get("length"):
            w = d["h"] if abs(abs(d.get("rot", 0)) - 90) < 10 else d["w"]
            out.append({
                "id": d["id"],
                "kind": "wind",
                "rect": (d["x"] - w / 2, d["y"] - TILE / 2, w, TILE),
                "group": None,
                "length": int(d["props"]["length"]),
            })
        if d["type"] == "pulley" and d.get("ends"):
            out.append({
                "id": d["id"],
                "kind": "pulley",
                "ends": tuple((float(ex), float(ey)) for ex, ey in d["ends"]),
                "top": float(d.get("top", 0.0)),
                "group": None,
            })
        if d["type"] == "box":
            out.append({
                "id": d["id"],
                "kind": "box",
                "rect": (d["x"] - TILE, d["y"] - TILE, 2 * TILE, 2 * TILE),
                "x": float(d["x"]),
                "y": float(d["y"]),
                "group": None,
            })
    return tuple(out)


@lru_cache(maxsize=None)
def triggers(level: int) -> tuple[tuple[int, str, float, float], ...]:
    """(group, device id, x, y) of every lever / button / pusher."""
    sc = load_sidecar(level)
    by_id = {d["id"]: d for d in sc.get("devices", [])}
    return tuple((int(g), t, by_id[t]["x"], by_id[t]["y"]) for g, v in sc.get("groups", {}).items()
                 for t in v.get("triggers", []) if t in by_id)


def _cells(rect, eps: float = CELL_EPS) -> set:
    x, y, w, h = rect
    ex = eps if w > 2 * eps else 0.0
    ey = eps if h > 2 * eps else 0.0
    c0, c1 = int((x + ex) // TILE), int((x + max(w, 1) - ex - 1e-6) // TILE)
    r0, r1 = int((y + ey) // TILE), int((y + max(h, 1) - ey - 1e-6) // TILE)
    return {(c, r) for c in range(c0, max(c0, c1) + 1) for r in range(r0, max(r0, r1) + 1)}


class Level:
    def __init__(self, level: int, role: str, opened: frozenset | None = None, clear: int = CLEAR,
                 state: PlanState | None = None):
        self.level, self.role, self.clear, self.opened = level, role, clear, opened
        self.state = state or PlanState()
        self.data, self.w, self.h = grid(level)
        self.plat: set[tuple[int, int]] = set()
        self.wall: set[tuple[int, int]] = set()
        self.shaft_only: set[tuple[int, int]] = set()     # mid-shaft nodes reachable only via lift, never jump
        self.lift_edges: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        self.winds: list[tuple[int, int, int, int]] = []
        self.cell_group: dict[tuple[int, int], int] = {}  # maps device cells to their controlling group
        self.pulley_info: list[dict] = []

        is_open = (lambda g: True) if opened is None else (lambda g: g is None or g in opened)
        pulley_dy_map = {pid: (d0, d1) for pid, d0, d1 in self.state.pulley_dy}
        box_pos_map = {bid: (bx, by) for bid, bx, by in self.state.box_pos}
        btasks = {bt["box_id"]: bt for bt in box_tasks(level)}

        for d in devices(level):
            k = d["kind"]
            if k == "lift":
                x, y, w, h = d["rect"]
                c0, r0, wt = int(round(x / TILE)), int(round(y / TILE)), max(1, round(w / TILE))
                c1, r1 = c0 + d["dx"], r0 + d["dy"]
                g = d["group"]
                if opened is None or g is None:
                    ends = [(c0, r0), (c1, r1)]
                else:
                    ends = [(c1, r1)] if g in opened else [(c0, r0)]
                for c, r in ends:
                    for i in range(wt):
                        self.plat.add((c + i, r))
                        if g is not None:
                            self.cell_group[(c + i, r)] = g
                if len(ends) == 2:
                    for i in range(wt):
                        a, b = (c0 + i, r0 - 1), (c1 + i, r1 - 1)
                        if a != b:
                            cost = 2.0 + abs(c1 - c0) + abs(r1 - r0)
                            self.lift_edges += [(a, b, cost), (b, a, cost)]
                elif g is not None and g in opened and d["dy"] > 0 and trigger_mode(level, g) == "hold":
                    # Momentary pusher lowering lift (e.g. L1 purple lift): while held down at (c1,r1),
                    # player steps onto it and rides up to (c0,r0) when partner releases.
                    for i in range(wt):
                        self.plat.add((c0 + i, r0))
                        self.shaft_only.add((c0 + i, r0 - 1))
                        a, b = (c1 + i, r1 - 1), (c0 + i, r0 - 1)
                        self.lift_edges.append((a, b, 2.0 + abs(d["dy"])))
            elif k == "gate":
                g = d["group"]
                cells = _cells(d["rect"])
                if not is_open(g):
                    self.wall |= cells
                if g is not None:
                    for cell in cells:
                        self.cell_group[cell] = g
            elif k == "hanging":
                self.plat |= _cells(d["rect"])
            elif k == "box":
                bid = d["id"]
                bt = btasks.get(bid)
                if bt and bt["kind"] == "step" and (opened is None or bid in self.state.boxes_placed):
                    for cell in bt["target_cells"]:
                        self.plat.add(cell)
                else:
                    bx, by = box_pos_map.get(bid, (d["x"], d["y"]))
                    rect = (bx - TILE, by - TILE, 2 * TILE, 2 * TILE)
                    top_r = int(round((by - TILE) / TILE))
                    self.plat |= {(c, r) for c, r in _cells(rect, eps=2.0) if r == top_r}
            elif k == "pulley":
                pid = d["id"]
                dy0, dy1 = pulley_dy_map.get(pid, (0.0, 0.0))
                dys = (dy0, dy1)
                top_r = max(1, int(d["top"] // TILE))
                # Pre-compute shaft vertical bounds for both ends to enforce chain-length conservation
                bounds = []
                for ex, ey in d["ends"]:
                    mid = int(ex // TILE)
                    r_lo = top_r
                    while r_lo < self.h and self.data[r_lo * self.w + mid] != 0:
                        r_lo += 1
                    r_hi = r_lo
                    while r_hi + 1 < self.h and self.data[(r_hi + 1) * self.w + mid] == 0:
                        r_hi += 1
                    start_r = max(r_lo + 1, min(r_hi, int(round(ey / TILE))))
                    bounds.append((mid, r_lo, r_hi, start_r))
                ends_info = []
                for ei, (ex, ey) in enumerate(d["ends"]):
                    mid, r_lo, r_hi, start_r = bounds[ei]
                    _, _, o_r_hi, o_start_r = bounds[1 - ei]
                    # Chain-length conservation: this end can rise at most as far as the other end can drop
                    max_rise = max(0, o_r_hi - o_start_r)
                    phys_lo = max(r_lo + 1, start_r - max_rise - 1)
                    cur_r = max(phys_lo, min(r_hi, int(round((ey - dys[ei]) / TILE))))
                    can_up = (opened is None) or ((pid, ei) in self.state.pulley_weighted) or (dys[ei] > 48.0)
                    can_down = True
                    span_lo = phys_lo if can_up else cur_r
                    span_hi = r_hi if can_down else cur_r
                    for r in range(span_lo, span_hi + 1):
                        cols = [c for c in (mid - 1, mid, mid + 1)
                                if 0 <= c < self.w and self.data[r * self.w + c] == 0]
                        for c in cols:
                            self.plat.add((c, r))
                            if r != cur_r:
                                self.shaft_only.add((c, r - 1))
                        if r > span_lo:
                            for c in cols:
                                self.lift_edges.append(((c, r - 2), (c, r - 1), 1.5))
                                if can_up:
                                    self.lift_edges.append(((c, r - 1), (c, r - 2), 1.5))
                    ends_info.append({
                        "end": ei, "mid": mid, "cur_r": cur_r, "r_lo": phys_lo, "r_hi": r_hi,
                        "can_up": can_up, "dy_up": dys[ei],
                    })
                self.pulley_info.append({"id": pid, "ends": ends_info})
            elif k == "wind":
                x, y, w, h = d["rect"]
                c0, c1 = int((x + 2) // TILE), int((x + w - 2) // TILE)
                base = int(y // TILE)
                self.winds.append((c0, c1, max(0, base - d["length"]), base))

    def gid(self, c: int, r: int) -> int:
        if c < 0 or c >= self.w or r < 0 or r >= self.h:
            return 1
        if (c, r) in self.wall:
            return 1
        return self.data[r * self.w + c]

    def free(self, c: int, r: int) -> bool:
        return self.gid(c, r) == 0 or self.gid(c, r) in SLOPE

    def deadly(self, c: int, r: int) -> bool:
        liq = LIQUID.get(self.gid(c, r))
        return bool(liq) and self.role in DEADLY[liq]

    def body_free(self, c: int, r: int) -> bool:
        return all(self.free(c, r - k) for k in range(self.clear))

    def stand(self, c: int, r: int) -> bool:
        g = self.gid(c, r + 1)
        return self.body_free(c, r) and (g in SOLID or g in SLOPE or (c, r + 1) in self.plat
                                         or (g in LIQUID and not self.deadly(c, r + 1)))

    def drop(self, c: int, r: int) -> tuple[int, int] | None:
        while self.free(c, r) and r < self.h:
            if self.stand(c, r):
                return c, r
            if self.deadly(c, r + 1):
                return None
            r += 1
        return None

    def fall_targets(self, x0: int, y0: int) -> set:
        out, front = set(), {x0}
        y = y0
        while front and y < self.h:
            nxt = set()
            for x in front:
                if self.stand(x, y):
                    out.add((x, y))
                    continue
                if self.deadly(x, y + 1):
                    continue
                for nx in (x - 1, x, x + 1):
                    if abs(nx - x0) <= FALL_DRIFT and self.body_free(nx, y + 1) and self.body_free(nx, y):
                        nxt.add(nx)
            front, y = nxt, y + 1
        return out

    def col_free(self, c: int, r0: int, r1: int) -> bool:
        lo, hi = min(r0, r1), max(r0, r1)
        return all(self.free(c, r) for r in range(lo, hi + 1))

    def edges(self, c: int, r: int):
        """(target node, cost, kind) out of standing cell (c, r)."""
        for a, b, cost in self.lift_edges:
            if a == (c, r) and self.stand(*b):
                yield b, cost, "lift"
        for c0, c1, top, base in self.winds:
            # Strictly require being INSIDE the fan column c0..c1 (fixes L3 wrong-direction wind entry)
            if c0 <= c <= c1 and top <= r <= base:
                for tc in range(c0 - WIND_SIDE, c1 + WIND_SIDE + 1):
                    for tr in range(max(top, 0), r):
                        if self.stand(tc, tr) and self.col_free(min(max(tc, c0), c1), tr, r - 1):
                            yield (tc, tr), 2.0 + (r - tr) * 0.5 + abs(tc - c), "wind"
        for d in (-1, 1):
            if self.stand(c + d, r):
                yield (c + d, r), 1.0, "walk"
            if self.stand(c + d, r - 1):
                yield (c + d, r - 1), 1.5, "walk"
            if not self.stand(c + d, r) and not self.stand(c + d, r - 1):
                if self.stand(c + d, r + 1) and self.body_free(c + d, r):
                    # Downward slope / 1-tile step walk (fixes L6 downward slopes & L8 col 19 corridor)
                    yield (c + d, r + 1), 1.2, "walk"
                elif self.body_free(c + d, r):
                    for t in self.fall_targets(c + d, r):
                        if t != (c, r) and t not in self.shaft_only:
                            yield t, 1.5 + 1.1 * abs(t[0] - c) + 0.5 * (t[1] - r), "fall"

        for dx in range(-JUMP_DX_LIQUID, JUMP_DX_LIQUID + 1):
            for dy in range(-JUMP_DOWN, JUMP_UP_SLOPE + 1):      # dy > 0: target is higher
                if dx == 0 and dy <= 0:
                    continue
                if abs(dx) <= 1 and abs(dy) <= 1:
                    continue                                     # covered by walk / step
                if dy > 0 and abs(dx) > JUMP_DX_UP.get(dy, 0):
                    continue
                tc, tr = c + dx, r - dy
                # Never jump INTO a virtual mid-shaft pulley cell, and never jump vertically inside a shaft
                if (tc, tr) in self.shaft_only or not self.stand(tc, tr):
                    continue
                if (c, r) in self.shaft_only and abs(dx) <= 1:
                    continue
                # dy == 4 only allowed when landing on a floor slope (effective rise ~3.5 tiles, e.g. L2 right climb)
                if dy == JUMP_UP_SLOPE and self.gid(tc, tr + 1) not in FLOOR_SLOPE:
                    continue
                # Distinguish 5-tile empty chasm (L2 top bridge, max dx=5) vs liquid pool (L1/L8, max dx=6)
                if dy <= 0 and abs(dx) > JUMP_DX_CHASM and dx != 0:
                    s = 1 if dx > 0 else -1
                    mid_cols = range(c + s, tc, s)
                    floor_r = max(r, tr) + 1
                    has_liquid = any(self.gid(x, floor_r) in LIQUID for x in mid_cols)
                    has_chasm = any(self.gid(x, floor_r) == 0 and (x, floor_r) not in self.plat for x in mid_cols)
                    if has_chasm and not has_liquid:
                        continue
                top = min(r, tr) - self.clear + 1
                if not self.col_free(c, r, top):
                    continue
                s = 1 if dx > 0 else -1
                if dx and not all(self.col_free(x, min(r, tr), top) for x in range(c + s, tc + s, s)):
                    continue
                if not self.col_free(tc, top, tr):
                    continue
                # Penalize horizontal jump span > walk cost so routes walk to ledge edge before jumping
                yield (tc, tr), 3.0 + 1.4 * abs(dx) + 1.5 * abs(dy), "jump"

    def near(self, c: int, r: int, rad: int = 2) -> tuple[int, int] | None:
        cands = [(abs(dc) + abs(dr), c + dc, r + dr) for dc in range(-rad, rad + 1) for dr in range(-rad, rad + 1)
                 if self.stand(c + dc, r + dr) and (c + dc, r + dr) not in self.shaft_only]
        return (min(cands)[1], min(cands)[2]) if cands else None

    def node_of(self, x: float, y: float) -> tuple[int, int] | None:
        c, r = int(x // TILE), int((y + FEET - 1) // TILE)
        if self.stand(c, r):
            return c, r
        if self.free(c, r):
            t = self.drop(c, r)
            if t:
                return t
        for rad in (1, 2):
            for dc in range(-rad, rad + 1):
                for dr in range(-rad, rad + 1):
                    if self.stand(c + dc, r + dr):
                        return c + dc, r + dr
        return None


@lru_cache(maxsize=256)
def graph(level: int, role: str, opened: frozenset | None = None, clear: int = CLEAR,
          state: PlanState | None = None):
    L = Level(level, role, opened, clear, state)
    nodes = [(c, r) for r in range(L.h) for c in range(L.w) if L.stand(c, r)]
    out = {n: list(L.edges(*n)) for n in nodes}
    rev: dict = {n: [] for n in nodes}
    for n, es in out.items():
        for t, cost, kind in es:
            if t in rev:
                rev[t].append((n, cost))
    return L, out, rev


@lru_cache(maxsize=512)
def _dijkstra(level: int, role: str, opened, goals: tuple, clear: int = CLEAR,
              state: PlanState | None = None):
    L, out, rev = graph(level, role, opened, clear, state)
    dist = {g: 0.0 for g in goals}
    pq = [(0.0, g) for g in goals]
    while pq:
        d, n = heapq.heappop(pq)
        if d > dist.get(n, 1e18):
            continue
        for p, cost in rev.get(n, []):
            nd = d + cost
            if nd < dist.get(p, 1e18):
                dist[p] = nd
                heapq.heappush(pq, (nd, p))
    nxt = {}
    for n, es in out.items():
        best = min(((cost + dist.get(t, 1e18), t, kind) for t, cost, kind in es), default=None)
        if best and best[0] < 1e17:
            nxt[n] = (best[1], best[2])
    return dist, nxt


def exit_node(level: int, role: str, opened=None, clear: int = CLEAR, state: PlanState | None = None):
    L = graph(level, role, opened, clear, state)[0]
    ex, ey = load_sidecar(level)["exits"][role]
    return L.near(int(ex // TILE), int(ey // TILE))


def trigger_nodes(level: int, role: str, opened, groups=None, clear: int = CLEAR,
                  state: PlanState | None = None) -> tuple:
    """Standing cells at triggers of closed groups (optionally restricted to `groups`)."""
    L = graph(level, role, opened, clear, state)[0]
    bt = ball_triggers(level)
    out = []
    for g, _tid, x, y in triggers(level):
        if (opened is not None and g in opened) or (groups is not None and g not in groups):
            continue
        if g in bt:
            # Ball-triggered pusher: the reachable trigger action is pushing the ball at stand_node
            sn = tuple(bt[g]["stand"])
            n = sn if L.stand(*sn) else L.near(*sn)
        else:
            n = L.near(int(x // TILE), int(y // TILE))
        if n:
            out.append(n)
    return tuple(sorted(set(out)))


def plan(level: int, role: str, clear: int = CLEAR):
    g = exit_node(level, role, None, clear)
    dist, nxt = _dijkstra(level, role, None, (g,), clear)
    return graph(level, role, None, clear)[0], g, dist, nxt


@lru_cache(maxsize=None)
def diamonds(level: int) -> tuple[tuple[str, float, float], ...]:
    m = json.loads((GAME / load_sidecar(level)["map"]).read_text())
    return tuple(({20: "fb", 21: "wg"}[o["gid"]], o["x"] + o["width"] / 2, o["y"] - o["height"] / 2)
                 for L in m["layers"] for o in (L.get("objects") or []) if o.get("gid") in (20, 21))


DIAMOND_R = 40.0
DIAMOND_DETOUR = 6.0
WAIT_DIST = None


@lru_cache(maxsize=None)
def _episode_diamonds(level: int, episode: str) -> dict:
    ep = _episode_dir(level, episode)
    D = diamonds(level)
    out = {"fb": [], "wg": []}
    got = {"fb": set(), "wg": set()}
    prev = {"fb": 0, "wg": 0}
    for line in (ep / "steps.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        g = (q.get("state") or {}).get("game_state") or {}
        dd = g.get("diamonds") or {}
        for role, key, k in (("fb", "player", "fireboy"), ("wg", "watergirl", "watergirl")):
            c = (dd.get(k) or {}).get("collected")
            if c is not None and c < prev[role]:
                got[role] = set()
            if c is not None:
                prev[role] = c
            me = g.get(key) or {}
            if me.get("x"):
                for i, (r, dx, dy) in enumerate(D):
                    if r == role and (me["x"] - dx) ** 2 + (me["y"] - dy) ** 2 < DIAMOND_R ** 2:
                        got[role].add(i)
            out[role].append((q["step"], frozenset(got[role])))
    return out


def taken_at(level: int, episode: str, role: str, step: int) -> frozenset:
    seq = _episode_diamonds(level, episode)[role]
    best = frozenset()
    for t, g in seq:
        if t > step:
            break
        best = g
    return best


def _reachable_set(level: int, role: str, opened, n, clear: int = CLEAR,
                   state: PlanState | None = None) -> set:
    if n is None:
        return set()
    _, out, _ = graph(level, role, opened, clear, state)
    reach, fr = {n}, [n]
    while fr:
        nf = []
        for a in fr:
            for t, _c, _k in out.get(a, []):
                if t not in reach:
                    reach.add(t)
                    nf.append(t)
        fr = nf
    return reach


def _find_first_blocker(level: int, role: str, n, targets: tuple, opened: frozenset,
                        clear: int = CLEAR, state: PlanState | None = None):
    """Compare all-open route from `n` to `targets` against current concrete graph to find the first blocker.

    Returns one of:
      ("group", group_id, wait_cell)
      ("pulley", pulley_id, end_idx, board_cell)
      ("box", box_task, wait_cell)
      None
    """
    L_cur, out_cur, _ = graph(level, role, opened, clear, state)
    L_all, _, _ = graph(level, role, None, clear, None)
    reach = _reachable_set(level, role, opened, n, clear, state)
    _dist, nxt = _dijkstra(level, role, None, targets, clear, None)
    if n not in nxt:
        return None

    cur, seen = n, set()
    btasks = box_tasks(level)
    step_boxes = {cell: bt for bt in btasks if bt["kind"] == "step" for cell in bt["target_cells"]}

    while cur in nxt and cur not in targets and cur not in seen:
        seen.add(cur)
        t, k = nxt[cur]
        if t not in reach:
            # 1. Check if stepping onto a placed step-box floor (e.g. L1 box@736,256)
            if (t[0], t[1] + 1) in step_boxes:
                bt = step_boxes[(t[0], t[1] + 1)]
                if bt["box_id"] not in (state.boxes_placed if state else ()):
                    return ("box", bt, cur)

            # 2. Check if stepping onto/riding an unweighted pulley shaft (e.g. L4 left pulley)
            if k == "lift":
                for p in L_cur.pulley_info:
                    for e in p["ends"]:
                        if abs(cur[0] - e["mid"]) <= 1 and e["r_lo"] - 1 <= cur[1] <= e["r_hi"]:
                            if not e["can_up"] and t[1] < cur[1]:
                                return ("pulley", p["id"], e["end"], cur)

            # 3. Check if a closed gate lies between cur and t (or at t)
            c0, c1 = min(cur[0], t[0]), max(cur[0], t[0])
            r0, r1 = min(cur[1], t[1]) - clear + 1, max(cur[1], t[1]) + 1
            for cc in range(c0, c1 + 1):
                for rr in range(r0, r1 + 1):
                    if (cc, rr) in L_cur.wall and (cc, rr) in L_cur.cell_group:
                        g = L_cur.cell_group[(cc, rr)]
                        if g not in opened:
                            return ("group", g, cur)

            # 4. Check if target or takeoff uses a closed lift/bridge platform (e.g. L1 yellow/purple lift, L2 bridge, L5 slides)
            for check in ((t[0], t[1] + 1), (cur[0], cur[1] + 1)):
                if check in L_all.cell_group:
                    g = L_all.cell_group[check]
                    if g not in opened:
                        return ("group", g, cur)
            # Check nearby columns between cur and t for a closed horizontal bridge/lift (e.g. L2 row 5 gap)
            for cc in range(c0, c1 + 1):
                for rr in (t[1] + 1, cur[1] + 1):
                    if (cc, rr) in L_all.cell_group:
                        g = L_all.cell_group[(cc, rr)]
                        if g not in opened:
                            return ("group", g, cur)
            return None
        cur = t
    return None


def _box_push_node(level: int, role: str, bt: dict, opened: frozenset, clear: int = CLEAR,
                   state: PlanState | None = None):
    """Standing node right behind a box to push it in `bt['push_dir']`."""
    L = graph(level, role, opened, clear, state)[0]
    bmap = {bid: (bx, by) for bid, bx, by in (state.box_pos if state else ())}
    if bt["box_id"] in bmap:
        bx, by = bmap[bt["box_id"]]
    else:
        dev = next((d for d in devices(level) if d.get("id") == bt["box_id"]), None)
        if not dev:
            return None
        bx, by = dev["x"], dev["y"]
    # Stand on the side opposite push_dir (push L -> stand to the right of box)
    off = 1.5 * TILE if bt["push_dir"] == "L" else -1.5 * TILE
    return L.near(int((bx + off) // TILE), int((by + TILE / 2) // TILE), rad=3)


def _check_balance_pulley(level: int, role: str, x: float, y: float, opened: frozenset | None,
                          clear: int = CLEAR, state: PlanState | None = None):
    """L5 two-player outer pulley balance control once role has entered its pulley shaft."""
    bp = DEFAULT_BALANCE_PULLEYS.get(level)
    if not bp or opened is None:
        return None
    # Only activate after all central levers are open (exit path reaches top)
    sc = load_sidecar(level)
    all_groups = {int(g) for g in sc.get("groups", {})}
    if not all_groups.issubset(opened):
        return None
    c, r = int(x // TILE), int((y + FEET - 1) // TILE)
    c_lo, c_hi = bp["shaft_cols"][role]
    if not (c_lo <= c <= c_hi and 4 <= r <= 26):
        return None
    exit_r = bp["exit_row"][role]
    L = graph(level, role, opened, clear, state)[0]
    n = L.node_of(x, y)
    if n is None:
        return None
    if abs(r - exit_r) <= 2:
        # Near exit ledge (rows 14..18): let normal exit routing steer off onto exit
        return None
    if r > exit_r + 2:
        # Below exit: jump to lighten this side so pulley rises
        return ("pulley_jump", opened, (n,), n)
    # Well above exit: stay on platform to weigh it down toward exit_r
    return ("pulley_ride", opened, (n,), n)


def _choose_base(level: int, role: str, x: float, y: float, opened=None, clear: int = CLEAR,
                 state: PlanState | None = None):
    """Stack-based goal solver -> (goal_kind, opened_for_graph, goal_nodes, start_node).

    goal_kind in:
      'exit', 'trigger', 'hold', 'push_ball', 'push_box', 'wait', 'wait_pulley',
      'pulley_jump', 'pulley_ride', 'blocked'
    """
    opened = frozenset(opened) if opened is not None else None
    st = state or PlanState()
    if opened is None:
        L = graph(level, role, None, clear, None)[0]
        ex = exit_node(level, role, None, clear, None)
        return "exit", None, (ex,), L.node_of(x, y)

    # 0. Active two-player balance pulley check (L5)
    bp_res = _check_balance_pulley(level, role, x, y, opened, clear, st)
    if bp_res is not None:
        return bp_res

    L = graph(level, role, opened, clear, st)[0]
    n = L.node_of(x, y)
    if n is None:
        L_all = graph(level, role, None, clear, None)[0]
        ex = exit_node(level, role, None, clear, None)
        return "blocked", None, (ex,), L_all.node_of(x, y)

    reach = _reachable_set(level, role, opened, n, clear, st)
    ex = exit_node(level, role, opened, clear, st)
    sc = load_sidecar(level)
    bt_map = ball_triggers(level)

    # 1. Active hold assignment (momentary pusher held by this role until partner reports DONE/clears)
    for g in sorted(st.hold_groups):
        if g in st.partner_done_groups:
            continue
        tg = trigger_nodes(level, role, opened - {g}, frozenset({g}), clear, st)
        rtg = tuple(t for t in tg if t in reach)
        if rtg:
            if n in rtg:
                return "hold", opened, rtg, n
            return "trigger", opened, rtg, n

    # 2. Counterweight box helper task (e.g. L4 WG pushing box onto right pulley before pressing pink button)
    for bt in box_tasks(level):
        if bt["kind"] != "pulley" or bt["box_id"] in st.boxes_placed:
            continue
        if bt.get("role_hint") and bt["role_hint"] != role:
            continue
        pid, lifts_end = bt["pulley_id"], bt["lifts_end"]
        # Skip if pulley already lifted/weighted
        p_dy = next((d0 if lifts_end == 0 else d1 for p, d0, d1 in st.pulley_dy if p == pid), 0.0)
        if (pid, lifts_end) in st.pulley_weighted or p_dy > 48.0:
            continue
        bn = _box_push_node(level, role, bt, opened, clear, st)
        if bn and bn in reach:
            # Target is the pulley boarding edge in push_dir
            tx_c = int(bt["target_x"] // TILE)
            tn = L.near(tx_c, bn[1], rad=3) or bn
            return "push_box", opened, (tn,), n

    # 3. Confirmed stuck_point helper duties (note L7 optional white-diamond task is outside stuck_points)
    helper_groups = {
        int(s["group"]) for s in sc.get("stuck_points", [])
        if s.get("helper_role") == role and s.get("group") is not None
    }
    for g in sorted(helper_groups):
        mode = trigger_mode(level, g)
        # For a momentary hold helper duty (e.g. L4 WG holding pink button g5 so FB pulls yellow lever g4):
        # once partner has reported DONE OR all latch groups are already open and exit is reachable, duty is done!
        if mode == "hold":
            latch_groups = [int(gg) for gg in sc.get("groups", {})
                            if int(gg) != g and trigger_mode(level, int(gg)) == "latch"]
            all_latches_open = bool(latch_groups) and all(lg in opened for lg in latch_groups)
            if g in st.partner_done_groups or (all_latches_open and ex and ex in reach):
                continue
        if g in opened:
            if mode == "hold":
                tg = trigger_nodes(level, role, opened - {g}, frozenset({g}), clear, st)
                rtg = tuple(t for t in tg if t in reach)
                if rtg and n in rtg:
                    return "hold", opened, rtg, n
            continue
        if mode == "ball_latch":
            pref = bt_map[g].get("prefer_role")
            if pref and pref != role:
                continue
            # Respect ball prerequisites (e.g. L8 g0 requires g5 first)
            prereqs = bt_map[g].get("prereq", ())
            rem = [pg for pg in prereqs if pg not in opened]
            target_g = rem[0] if rem else g
            tg = trigger_nodes(level, role, opened, frozenset({target_g}), clear, st)
            rtg = tuple(t for t in tg if t in reach)
            if rtg:
                return "push_ball", opened, rtg, n
        else:
            tg = trigger_nodes(level, role, opened, frozenset({g}), clear, st)
            rtg = tuple(t for t in tg if t in reach)
            if rtg:
                return ("hold" if (mode == "hold" and n in rtg) else "trigger"), opened, rtg, n

    # 4. If exit is directly reachable now -> go to exit!
    if ex and ex in reach:
        return "exit", opened, (ex,), n

    # 5. Goal-subgoal dependency stack: unwind blockers starting from exit
    ex_all = exit_node(level, role, None, clear, None)
    if ex_all is None:
        return "blocked", None, (ex,), n
    stack: list[tuple[str, tuple]] = [("exit", (ex_all,))]
    visited_groups: set[int] = set()
    visited_boxes: set[str] = set()

    for _depth in range(8):
        if not stack:
            break
        cur_kind, cur_targets = stack[-1]
        # If current stack top is already reachable on concrete graph -> execute it!
        rt = tuple(t for t in cur_targets if t in reach)
        if rt:
            return cur_kind, opened, rt, n

        blocker = _find_first_blocker(level, role, n, cur_targets, opened, clear, st)
        if blocker is None:
            break

        btype = blocker[0]
        if btype == "pulley":
            pid, end_idx, board_cell = blocker[1], blocker[2], blocker[3]
            # Wait on the pulley platform for partner to weigh the other end
            p_info = next((p for p in L.pulley_info if p["id"] == pid), None)
            if p_info:
                e = p_info["ends"][end_idx]
                if abs(n[0] - e["mid"]) <= 1 and abs(n[1] - e["cur_r"]) <= 1:
                    return "wait_pulley", opened, (n,), n
                plat_cell = L.near(e["mid"], e["cur_r"] - 1, rad=2)
                if plat_cell and plat_cell in reach:
                    return "wait_pulley", opened, (plat_cell,), n
            return "wait_pulley", opened, (board_cell,), n

        if btype == "box":
            bt, wait_cell = blocker[1], blocker[2]
            if bt["box_id"] in visited_boxes:
                break
            visited_boxes.add(bt["box_id"])
            bn = _box_push_node(level, role, bt, opened, clear, st)
            if bn and bn in reach:
                tx_c = int(bt["target_x"] // TILE)
                tn = L.near(tx_c, bn[1], rad=3) or bn
                return "push_box", opened, (tn,), n
            # Box itself is blocked -> unwind what blocks reaching the box
            bn_all = _box_push_node(level, role, bt, None, clear, None)
            if bn_all:
                stack.append(("push_box", (bn_all,)))
                continue
            return "wait", opened, (wait_cell,), n

        if btype == "group":
            g, wait_cell = blocker[1], blocker[2]
            if g in visited_groups:
                break
            visited_groups.add(g)
            mode = trigger_mode(level, g)

            if mode == "ball_latch":
                pref = bt_map[g].get("prefer_role")
                if pref and pref != role:
                    # Partner's safer role should push this ball (e.g. L8 WG crosses water pools safely)
                    return "blocked", None, (ex_all,), L.node_of(x, y)
                # Check prerequisites first (e.g. L8 g0 -> prereq g5!)
                prereqs = [pg for pg in bt_map[g].get("prereq", ()) if pg not in opened]
                if prereqs:
                    pg = prereqs[0]
                    ptg_cur = trigger_nodes(level, role, opened, frozenset({pg}), clear, st)
                    prt = tuple(t for t in ptg_cur if t in reach)
                    if prt:
                        return "push_ball", opened, prt, n
                    ptg_all = trigger_nodes(level, role, None, frozenset({pg}), clear, None)
                    if ptg_all:
                        stack.append(("push_ball", ptg_all))
                        continue
                tg_cur = trigger_nodes(level, role, opened, frozenset({g}), clear, st)
                rtg = tuple(t for t in tg_cur if t in reach)
                if rtg:
                    return "push_ball", opened, rtg, n
                tg_all = trigger_nodes(level, role, None, frozenset({g}), clear, None)
                if tg_all:
                    stack.append(("push_ball", tg_all))
                    continue

            # Standard lever / pusher trigger
            # If this is a momentary hold group where `role` is the designated stuck/crosser role
            # (partner holds the button while `role` crosses, e.g. L4 FB at pink gate g5), wait at gate!
            stuck_for_g = any(
                int(s["group"]) == g and s.get("stuck_role") == role and s.get("helper_role") not in (None, role)
                for s in sc.get("stuck_points", []) if s.get("group") is not None
            )
            if mode == "hold" and stuck_for_g:
                if wait_cell in reach:
                    return "wait", opened, (wait_cell,), n
                return "blocked", None, (ex_all,), L.node_of(x, y)

            tg_cur = trigger_nodes(level, role, opened, frozenset({g}), clear, st)
            rtg = tuple(t for t in tg_cur if t in reach)
            if rtg:
                if mode == "hold":
                    # If partner is already holding this momentary button, cross/wait rather than holding too
                    if g in st.partner_hold_groups:
                        return "wait", opened, (wait_cell,), n
                    return ("hold" if n in rtg else "trigger"), opened, rtg, n
                return "trigger", opened, rtg, n

            # Trigger is NOT reachable now — check if it is reachable on the all-open graph (multi-stage stack!)
            tg_all = trigger_nodes(level, role, None, frozenset({g}), clear, None)
            if tg_all:
                dist_all = _dijkstra(level, role, None, tg_all, clear, None)[0]
                if n in dist_all:
                    stack.append(("trigger", tg_all))
                    continue

            # Trigger is unreachable even on all-open graph -> partner's job!
            # Cross-role check: if this role still has a closed partner-helping lever/trigger reachable on
            # the all-open graph (e.g. L8 WG pulls green lever g2 for FB; FB pulls red lever g1 for WG),
            # push that onto the stack so we unwind its prerequisites (e.g. L8 balls g5 -> g0) instead of giving up!
            if cur_kind == "exit":
                pushed_cross = False
                for cg_str in sorted(sc.get("groups", {})):
                    cg = int(cg_str)
                    if cg in opened or cg in visited_groups or trigger_mode(level, cg) == "ball_latch":
                        continue
                    ctg_all = trigger_nodes(level, role, None, frozenset({cg}), clear, None)
                    if ctg_all and n in _dijkstra(level, role, None, ctg_all, clear, None)[0]:
                        stack.append(("trigger", ctg_all))
                        pushed_cross = True
                        break
                if pushed_cross:
                    continue

            # Strictly waiting on partner (e.g. L4 FB at pink gate (9,4), L5 FB/WG after pulling lever)
            if cur_kind == "trigger" and wait_cell in reach and wait_cell != n:
                return "wait", opened, (wait_cell,), n
            if cur_kind == "trigger" and wait_cell == n:
                return "wait", opened, (n,), n
            return "blocked", None, (ex_all,), L.node_of(x, y)

    # 6. Fallback: any reachable closed non-partner-preferred trigger
    for g_str in sorted(sc.get("groups", {})):
        g = int(g_str)
        if g in opened:
            continue
        if trigger_mode(level, g) == "ball_latch":
            pref = bt_map[g].get("prefer_role")
            if pref and pref != role:
                continue
            if any(pg not in opened for pg in bt_map[g].get("prereq", ())):
                continue
            tg = trigger_nodes(level, role, opened, frozenset({g}), clear, st)
            rtg = tuple(t for t in tg if t in reach)
            if rtg:
                return "push_ball", opened, rtg, n
        else:
            tg = trigger_nodes(level, role, opened, frozenset({g}), clear, st)
            rtg = tuple(t for t in tg if t in reach)
            if rtg:
                return "trigger", opened, rtg, n

    L_all = graph(level, role, None, clear, None)[0]
    return "blocked", None, (ex_all,), L_all.node_of(x, y)


def choose(level: int, role: str, x: float, y: float, opened=None, clear: int = CLEAR, got=None,
           state: PlanState | None = None):
    goal, op, goals, n = _choose_base(level, role, x, y, opened, clear, state)
    if got is None or n is None or DIAMOND_DETOUR is None:
        return goal, op, goals, n
    if goal in ("hold", "wait", "wait_pulley", "pulley_jump", "pulley_ride", "push_ball", "push_box"):
        return goal, op, goals, n
    if goal == "blocked":
        w = _wait_spot(level, role, x, y, opened, goals, clear, state)
        if w is not None:
            return w
        Lb = graph(level, role, opened, clear, state)[0]
        nb = Lb.node_of(x, y)
        best = None
        for i, (r, dx, dy) in enumerate(diamonds(level)):
            if r != role or i in got or nb is None:
                continue
            dn = Lb.near(int(dx // TILE), int(dy // TILE))
            d_to = _dijkstra(level, role, opened, (dn,), clear, state)[0].get(nb) if dn and dn != nb else None
            if d_to is not None and (best is None or d_to < best[0]):
                best = (d_to, dn)
        if best:
            return "diamond", opened, (best[1],), nb
        return goal, op, goals, n
    L = graph(level, role, op, clear, state)[0]
    to_goal = _dijkstra(level, role, op, goals, clear, state)[0]
    base = to_goal.get(n)
    best = None
    for i, (r, dx, dy) in enumerate(diamonds(level)):
        if r != role or i in got:
            continue
        dn = L.near(int(dx // TILE), int(dy // TILE))
        if dn is None or dn == n:
            continue
        d_to = _dijkstra(level, role, op, (dn,), clear, state)[0].get(n)
        if d_to is None:
            continue
        d_on = to_goal.get(dn)
        detour = d_to + d_on - base if (base is not None and d_on is not None) else None
        if detour is not None and detour <= DIAMOND_DETOUR and (best is None or detour < best[0]):
            best = (detour, dn)
    if best:
        return "diamond", op, (best[1],), n
    return goal, op, goals, n


def _wait_spot(level: int, role: str, x: float, y: float, opened, goals, clear: int = CLEAR,
               state: PlanState | None = None):
    if WAIT_DIST is None or opened is None:
        return None
    Lo, out_o, _ = graph(level, role, opened, clear, state)
    n = Lo.node_of(x, y)
    if n is None:
        return None
    reach = _reachable_set(level, role, opened, n, clear, state)
    _dist, nxt = _dijkstra(level, role, None, goals, clear, None)
    cur, cost, seen = n, 0.0, set()
    out_all = graph(level, role, None, clear, None)[1]
    while cur in nxt and cur not in seen:
        seen.add(cur)
        t, _k = nxt[cur]
        if t not in reach:
            return ("wait", opened, (cur,), n) if cost <= WAIT_DIST else None
        cost += min(c for tt, c, _ in out_all[cur] if tt == t)
        cur = t
    return None


def waypoint(level: int, role: str, x: float, y: float, opened=None, clear: int = CLEAR, got=None,
             state: PlanState | None = None) -> dict | None:
    """Next waypoint with crisp approach vs takeoff separation."""
    goal, op, goals, n = choose(level, role, x, y, opened, clear, got, state)
    if n is None:
        return None

    # Special stationary / vertical pulley states
    if goal == "pulley_jump":
        return {"dir": "none", "dx_px": 0.0, "dy_rows": 0, "kind": "pulley_jump", "goal": goal, "at_goal": False}
    if goal == "pulley_ride":
        return {"dir": "none", "dx_px": 0.0, "dy_rows": 0, "kind": "pulley_ride", "goal": goal, "at_goal": False}
    if goal == "hold" and n in goals:
        return {"dir": "none", "dx_px": 0.0, "dy_rows": 0, "kind": "hold", "goal": "hold", "at_goal": True}

    dist, nxt = _dijkstra(level, role, op, goals, clear, state if op is not None else None)
    if n not in dist:
        return None
    if n in goals:
        # At a ball/box push standing spot -> push in the configured direction!
        if goal == "push_ball":
            bt = ball_triggers(level)
            for info in bt.values():
                if abs(n[0] - info["stand"][0]) <= 2 and abs(n[1] - info["stand"][1]) <= 2:
                    d = info["push_dir"]
                    return {"dir": d, "dx_px": 32.0 if d == "R" else -32.0, "dy_rows": 0,
                            "kind": "push", "goal": goal, "at_goal": False}
        if goal == "push_box":
            for bt in box_tasks(level):
                d = bt["push_dir"]
                return {"dir": d, "dx_px": 32.0 if d == "R" else -32.0, "dy_rows": 0,
                        "kind": "push", "goal": goal, "at_goal": False}
        return {"dir": "none", "dx_px": 0.0, "dy_rows": 0, "kind": "goal", "goal": goal, "at_goal": True}

    cur, kind, seen, first_dir = n, None, set(), None
    walk_steps = 0
    while cur in nxt and cur not in goals and cur not in seen:
        seen.add(cur)
        t, k = nxt[cur]
        d = (t[0] > cur[0]) - (t[0] < cur[0])
        if first_dir is None and d:
            first_dir = d
        if k != "walk" or (first_dir and d and d != first_dir):
            if cur == n:
                cur, kind = t, k
            else:
                kind = k
            break
        cur = t
        walk_steps += 1

    # Approach vs takeoff separation (empirically calibrated on L1-L8 demos):
    # - jump: switch from walk -> jump within JUMP_LEAD_PX (112px = 3.5 tiles, ~1.5-2 full-speed steps; 96.8% hazard-jump recall, peak F1=0.631)
    # - fall/lift/wind: switch within MANEUVER_LEAD_PX (64px = 2 tiles)
    dx_takeoff = abs(cur[0] * TILE + TILE / 2 - x)
    if kind == "jump" and walk_steps >= 1 and dx_takeoff > JUMP_LEAD_PX:
        kind = "walk"
    elif kind in ("fall", "lift", "wind") and walk_steps >= 1 and dx_takeoff > MANEUVER_LEAD_PX:
        kind = "walk"

    # Wind vertical rise: suppress horizontal steering while still low in the shaft. Measured from the
    # character's ACTUAL feet row, not n: airborne in the fan, n stays anchored to the fan-bottom cell, which
    # used to blank the direction for the whole ascent/hover so nobody ever drifted onto the landing ledge.
    if kind == "wind" and walk_steps == 0 and (int((y + FEET - 1) // TILE) - cur[1]) > WIND_STEER_ROWS:
        first_dir = None

    if first_dir is None and kind != "wind":
        p, seen2 = cur, set()
        while p in nxt and p not in goals and p not in seen2 and first_dir is None:
            seen2.add(p)
            t = nxt[p][0]
            first_dir = ((t[0] > p[0]) - (t[0] < p[0])) or None
            p = t

    tx = cur[0] * TILE + TILE / 2
    return {
        "dir": {1: "R", -1: "L", None: "none", 0: "none"}[first_dir],
        "dx_px": tx - x,
        "dy_rows": n[1] - cur[1],
        "kind": kind or "walk",
        "goal": goal,
        "at_goal": False,
    }


THEN = {
    "jump": ", then jump",
    "fall": ", then drop",
    "lift": ", then ride the platform",
    "wind": ", then ride the wind",
    "push": ", then push",
    "pulley_jump": ", jump on pulley to rise",
    "pulley_ride": ", stay on pulley to descend",
    "walk": "",
}
GOAL = {
    "exit": "",
    "trigger": " (switch first)",
    "hold": " (hold switch for partner)",
    "push_ball": " (push ball)",
    "push_box": " (push box)",
    "blocked": " (path blocked: needs your partner)",
    "wait": " (wait there: your partner must open the way)",
    "wait_pulley": " (wait on pulley for partner counterweight)",
    "pulley_jump": " (jump on pulley)",
    "pulley_ride": " (ride pulley)",
    "diamond": " (diamond)",
}


def hint(level: int, role: str, x: float, y: float, mirror: bool = False, opened=None, clear: int = CLEAR,
         got=None, state: PlanState | None = None) -> str:
    w = waypoint(level, role, x, y, opened, clear, got, state)
    if w is None:
        return "next waypoint: unknown"
    if w["at_goal"]:
        return {
            "trigger": "next waypoint: at the switch",
            "hold": "next waypoint: hold the switch for your partner",
            "diamond": "next waypoint: at the diamond",
            "wait": "next waypoint: wait here, your partner must open the way",
            "wait_pulley": "next waypoint: wait on the pulley for counterweight",
        }.get(w["goal"], "next waypoint: at your exit")
    dx = -w["dx_px"] if mirror else w["dx_px"]
    h = "here" if abs(dx) < 16 else f"{'right' if dx > 0 else 'left'} {abs(dx):.0f}px"
    v = "same row" if w["dy_rows"] == 0 else f"{'up' if w['dy_rows'] > 0 else 'down'} {abs(w['dy_rows'])} rows"
    return f"next waypoint: {h}, {v}{THEN.get(w['kind'], '')}{GOAL.get(w['goal'], '')}"


def direction(level: int, role: str, x: float, y: float, mirror: bool = False, opened=None,
              clear: int = CLEAR, got=None, state: PlanState | None = None) -> str:
    w = waypoint(level, role, x, y, opened, clear, got, state)
    d = (w or {}).get("dir", "none")
    if d == "none":
        return "-"
    if mirror:
        d = "L" if d == "R" else "R"
    return "A" if d == "L" else "D"


# ------------------------------------------------------------------ Episode mechanism & belief state

def _episode_dir(level: int, episode: str) -> Path:
    p = Path(episode)
    return p if p.is_dir() else ROOT / f"results/demos/level_{int(level):02d}/{episode}"


@lru_cache(maxsize=None)
def episode_open_steps(level: int, episode: str) -> dict | None:
    ep = _episode_dir(level, episode)
    sc = load_sidecar(level)
    mb = ep / "mech_backfill.json"
    if mb.exists():
        ev = json.loads(mb.read_text())["final"]
    else:
        steps = [json.loads(s) for s in (ep / "steps.jsonl").read_text().splitlines() if s.strip()]
        ev = first_steps(sc, steps)
    out = {}
    for g in sc.get("groups", {}):
        e = ev.get(f"group{g}_open")
        step = e.get("step") if isinstance(e, dict) else e
        out[int(g)] = step
    return out


@lru_cache(maxsize=None)
def episode_group_states(level: int, episode: str) -> dict | None:
    """{step: frozenset of groups open at that exact step} (non-latched, no future)."""
    import sidecar_events as se
    ep = _episode_dir(level, episode)
    sc = load_sidecar(level)
    opens = [(int(e["group"]), e["detect"]["receivers_moved"], e["detect"].get("fraction", 0.9))
             for e in sc.get("events", []) if e["kind"] == "group_open"]
    mb = ep / "mech_backfill.json"
    if mb.exists():
        tracks = json.loads(mb.read_text()).get("tracks") or {}
        if any(r not in tracks for _g, rs, _f in opens for r in rs):
            return None
        steps = sorted({int(k) for t in tracks.values() for k in t["series"]})
        return {t: frozenset(g for g, rs, f in opens
                             if all((tracks[r]["series"].get(str(t)) or [0.0])[0] >= (min(f, 0.25) if trigger_mode(level, g) == "hold" else f)
                                    for r in rs)) for t in steps}
    meta = json.loads((ep / "meta.json").read_text())
    if meta.get("recorder_version", "0.1") < "0.2":
        return None
    by_id = {d["id"]: d for d in sc.get("devices", [])}
    out, start = {}, {}
    for line in (ep / "steps.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        live = se._devices(q.get("mechanisms"))
        if not live:
            continue
        for dev in sc.get("devices", []):
            if dev["id"] not in start and (m := se._match(dev, live)) is not None:
                start[dev["id"]] = m
        og = set()
        for g, rs, f in opens:
            fr = [se.receiver_fraction(by_id[r], start[r], m) if r in start and (m := se._match(by_id[r], live))
                  else 0.0 for r in rs]
            if fr and min(fr) >= f:
                og.add(g)
        out[q["step"]] = frozenset(og)
    return out


@lru_cache(maxsize=None)
def episode_pulley_tracks(level: int, episode: str) -> dict:
    """{pulley_id: [(step, dy0_up_px, dy1_up_px), ...]} from mech_backfill.json or recorder 0.2 steps.jsonl."""
    ep = _episode_dir(level, episode)
    mb = ep / "mech_backfill.json"
    out: dict[str, list[tuple[int, float, float]]] = {}
    if mb.exists():
        tracks = json.loads(mb.read_text()).get("tracks") or {}
        for k, tr in tracks.items():
            if k.startswith("pulley@") and tr.get("series"):
                seq = []
                for ts, vals in sorted(tr["series"].items(), key=lambda kv: int(kv[0])):
                    if isinstance(vals, list) and len(vals) >= 2:
                        seq.append((int(ts), float(vals[0]), float(vals[1])))
                out[k] = seq
        return out
    steps_p = ep / "steps.jsonl"
    if not steps_p.exists():
        return out
    meta_p = ep / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("recorder_version", "0.1") < "0.2":
            return out
    import sidecar_events as se
    sc = load_sidecar(level)
    sc_pulleys = [d for d in sc.get("devices", []) if d.get("type") == "pulley"]
    start: dict[str, tuple[float, float]] = {}
    for idx, line in enumerate(steps_p.read_text().splitlines()):
        if not line.strip():
            continue
        q = json.loads(line)
        live = se._devices(q.get("mechanisms"))
        if not live:
            continue
        step = int(q.get("step", idx))
        matched_ids: set[str] = set()
        for dev in sc_pulleys:
            m = se._match(dev, live)
            if m is None or "p1" not in m or "p2" not in m:
                continue
            pid = dev["id"]
            matched_ids.add(m["id"])
            y0, y1 = float(m["p1"][1]), float(m["p2"][1])
            if pid not in start:
                start[pid] = (y0, y1)
            s0, s1 = start[pid]
            out.setdefault(pid, []).append((step, round(s0 - y0, 1), round(s1 - y1, 1)))
        for lid, m in live.items():
            if lid in matched_ids or m.get("type") != "pulley" or "p1" not in m or "p2" not in m:
                continue
            y0, y1 = float(m["p1"][1]), float(m["p2"][1])
            if lid not in start:
                start[lid] = (y0, y1)
            s0, s1 = start[lid]
            out.setdefault(lid, []).append((step, round(s0 - y0, 1), round(s1 - y1, 1)))
    return out


OPEN_MODE = "hybrid"    # "hybrid": latch/ball_latch stay open, hold pushers use current per-step state


def opened_at(level: int, episode: str, step: int, mode: str | None = None) -> frozenset | None:
    """Open groups at `step` of a demo episode.

    In 'hybrid' mode (default):
      - 'latch' (lever) and 'ball_latch' (ball->pusher) groups stay open from their first opening on;
      - 'hold' (player pusher) groups reflect their CURRENT per-step open state (closing when released).
    """
    m = mode or OPEN_MODE
    if m == "current":
        st = episode_group_states(level, episode)
        if st is not None:
            if step in st:
                return st[step]
            prev = [t for t in st if t <= step]
            return st[max(prev)] if prev else frozenset()
    if m == "hybrid":
        lat = episode_open_steps(level, episode)
        cur_map = episode_group_states(level, episode)
        if lat is None and cur_map is None:
            return None
        cur = frozenset()
        if cur_map:
            if step in cur_map:
                cur = cur_map[step]
            else:
                prev = [t for t in cur_map if t <= step]
                cur = cur_map[max(prev)] if prev else frozenset()
        res = set()
        groups = set(lat.keys() if lat else ()) | set(cur)
        for g in groups:
            tm = trigger_mode(level, g)
            if tm == "hold" and cur_map is not None:
                if g in cur:
                    res.add(g)
            else:
                s = lat.get(g) if lat else None
                if (s is not None and s <= step) or (g in cur):
                    res.add(g)
        return frozenset(res)
    st = episode_open_steps(level, episode)
    if st is None:
        return None
    return frozenset(g for g, s in st.items() if s is not None and s <= step)


def episode_state_at(level: int, episode: str, role: str, step: int,
                     x: float | None = None, y: float | None = None,
                     partner_done_groups: frozenset[int] = frozenset()) -> PlanState:
    """Build observable + lawful-belief PlanState for `role` at `step` of a demo episode."""
    ptracks = episode_pulley_tracks(level, episode)
    pdy = []
    weighted = set()
    for pid, seq in ptracks.items():
        d0, d1 = 0.0, 0.0
        for ts, v0, v1 in seq:
            if ts > step:
                break
            d0, d1 = v0, v1
        pdy.append((pid, d0, d1))
        if d0 > 48.0:
            weighted.add((pid, 0))
        if d1 > 48.0:
            weighted.add((pid, 1))

    # Infer placed boxes from observable pulley motion (L4) or role's own past push (L1)
    placed = set()
    for bt in box_tasks(level):
        if bt["kind"] == "pulley":
            if (bt["pulley_id"], bt["lifts_end"]) in weighted:
                placed.add(bt["box_id"])
        elif bt["kind"] == "step" and x is not None and y is not None:
            # In L1, if this role is already above row 7 (y < 230), box was already placed
            if y < 230.0:
                placed.add(bt["box_id"])

    # Detect if this role is actively holding a momentary button right now (own position only!)
    hold_groups = set()
    partner_hold = set()
    cur_op = opened_at(level, episode, step, mode="current")
    if cur_op is not None and x is not None and y is not None:
        for g in cur_op:
            if trigger_mode(level, g) != "hold":
                continue
            on_self = any(
                abs(x - tx) <= 1.5 * TILE and abs(y - ty) <= 1.5 * TILE
                for gg, _tid, tx, ty in triggers(level) if gg == g
            )
            if on_self:
                hold_groups.add(g)
            else:
                partner_hold.add(g)

    return PlanState(
        pulley_dy=tuple(sorted(pdy)),
        pulley_weighted=frozenset(weighted),
        boxes_placed=frozenset(placed),
        hold_groups=frozenset(hold_groups),
        partner_hold_groups=frozenset(partner_hold),
        partner_done_groups=frozenset(partner_done_groups),
    )


if __name__ == "__main__":
    lv, role, x, y = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    op = frozenset(int(g) for g in sys.argv[5:]) if len(sys.argv) > 5 else None
    print(waypoint(lv, role, x, y, op), "|", hint(lv, role, x, y, opened=op))
