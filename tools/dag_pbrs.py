"""SEMA v3.1 Stage 0.5 Joint Mechanism-Dependency DAG-PBRS (docs/ARCHITECTURE_V3.md §5.1, §6.1).

Loads keystroke-free mechanism dependency DAG skeletons from `configs/skeletons/level_XX.json`
and level geometry/devices from `configs/sidecars/level_XX.json` strictly on the 24 training
levels (zero touch of holdout levels {10, 13, 14, 18, 22, 25, 29, 32}).

Computes policy-invariant joint DAG-PBRS potential:
    Phi(s_t) = sum_{m in M_cleared(s_t)} W_m
             + W_door * (door_prog_1(s_t) + door_prog_2(s_t))
             - alpha * sum_{i in {fb, wg}} d_DAG(p_i(s_t), g_i*(s_t); s_t)

and team reward:
    r_team = r_win + (gamma * Phi(s_{t+1}) - Phi(s_t)) - c_step - c_death * I[died_t]
with Phi(s_{t+1}) = 0 when the step wins or loses the level (terminal_potential "zero", the default).

Properties guaranteed & unit-tested:
  1. Strict 24-train-level guard (holdout levels raise PermissionError).
  2. Policy invariance / zero cycle-farming potential gain (telescoping sum == 0 on any closed
     cycle, and net discounted cycle reward including c_step is strictly negative).
  3. Altruism compatibility: when a helper walks toward a partner's required trigger (from the
     joint DAG frontier or an active TaskQueue NEED/HOLD request), Phi(s_t) strictly increases.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import route_plan as rp  # noqa: E402
import sidecar_events as se  # noqa: E402

SKELETONS_DIR = ROOT / "configs" / "skeletons"
HOLDOUT_LEVELS: frozenset[int] = se.HOLDOUT
TRAIN_LEVELS: tuple[int, ...] = se.TRAIN_LEVELS
TILE_PX: float = 32.0
EXIT_CLEAR_DIST_PX: float = 40.0
PULLEY_USED_PX: float = 48.0


def assert_train_level(level: int) -> None:
    """Strictly enforce the 24-training-level boundary (zero touch of 8 holdout levels)."""
    lv = int(level)
    if lv in HOLDOUT_LEVELS or lv not in TRAIN_LEVELS:
        raise PermissionError(
            f"Level {lv} is not a training level (holdout={sorted(HOLDOUT_LEVELS)}). "
            "Holdout levels must never be touched during skeleton loading or training."
        )


def _clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return float(v)


@dataclass(frozen=True)
class DAGNode:
    """One mechanism or exit node in a level's keystroke-free dependency skeleton."""

    id: str
    kind: str  # "group_on" | "group_open" | "pulley_used" | "exit"
    group: int | None
    milestone: bool
    primary_operator: str | None  # "fb" | "wg" | None
    median_step: float
    median_pos_fb: tuple[float, float] | None
    median_pos_wg: tuple[float, float] | None

    def median_pos(self, role: str) -> tuple[float, float] | None:
        return self.median_pos_fb if role == "fb" else self.median_pos_wg


@dataclass(frozen=True)
class LevelSkeleton:
    """Parsed and validated mechanism dependency DAG for one training level."""

    level: int
    nodes: tuple[DAGNode, ...]
    edges: tuple[tuple[str, str], ...]
    nodes_by_id: dict[str, DAGNode] = field(repr=False)
    predecessors: dict[str, frozenset[str]] = field(repr=False)
    successors: dict[str, frozenset[str]] = field(repr=False)
    topo_order: tuple[str, ...] = field(repr=False)
    source_episodes: int = 0

    @property
    def mechanism_node_ids(self) -> tuple[str, ...]:
        return tuple(n.id for n in self.nodes if n.kind != "exit")

    @property
    def milestone_node_ids(self) -> tuple[str, ...]:
        return tuple(n.id for n in self.nodes if n.milestone)


def _topological_sort(node_ids: Sequence[str], edges: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    indeg = {nid: 0 for nid in node_ids}
    succ: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for u, v in edges:
        if u not in indeg or v not in indeg:
            raise ValueError(f"DAG edge ({u!r} -> {v!r}) references unknown node")
        if u == v:
            raise ValueError(f"Self-loop in DAG at {u!r}")
        succ[u].append(v)
        indeg[v] += 1
    queue = [nid for nid in node_ids if indeg[nid] == 0]
    order: list[str] = []
    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != len(node_ids):
        raise ValueError("Skeleton graph contains a cycle and is not a valid DAG")
    return tuple(order)


@lru_cache(maxsize=64)
def load_skeleton(level: int) -> LevelSkeleton:
    """Load keystroke-free DAG skeleton for a training level (refuses holdout levels)."""
    lv = int(level)
    assert_train_level(lv)
    path = SKELETONS_DIR / f"level_{lv:02d}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing skeleton file for train level {lv}: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("split") != "train":
        raise PermissionError(f"Skeleton {path} is not marked split='train'")
    if int(raw.get("raw_keystrokes_retained", -1)) != 0:
        raise ValueError(f"Skeleton {path} must retain 0 raw keystrokes")

    nodes: list[DAGNode] = []
    for item in raw.get("nodes", ()):
        mpos = item.get("median_pos_at_event") or {}
        p_fb = tuple(float(v) for v in mpos["fb"]) if mpos.get("fb") else None
        p_wg = tuple(float(v) for v in mpos["wg"]) if mpos.get("wg") else None
        grp = item.get("group")
        nodes.append(
            DAGNode(
                id=str(item["id"]),
                kind=str(item["kind"]),
                group=int(grp) if grp is not None else None,
                milestone=bool(item.get("milestone", False)),
                primary_operator=item.get("primary_operator"),
                median_step=float(item["median_step"]) if item.get("median_step") is not None else 0.0,
                median_pos_fb=p_fb,
                median_pos_wg=p_wg,
            )
        )
    edges = tuple((str(e["from"]), str(e["to"])) for e in raw.get("dag_edges", ()))
    nodes_by_id = {n.id: n for n in nodes}
    topo = _topological_sort([n.id for n in nodes], edges)

    preds: dict[str, set[str]] = {n.id: set() for n in nodes}
    succs: dict[str, set[str]] = {n.id: set() for n in nodes}
    for u, v in edges:
        preds[v].add(u)
        succs[u].add(v)

    return LevelSkeleton(
        level=lv,
        nodes=tuple(nodes),
        edges=edges,
        nodes_by_id=nodes_by_id,
        predecessors={k: frozenset(v) for k, v in preds.items()},
        successors={k: frozenset(v) for k, v in succs.items()},
        topo_order=topo,
        source_episodes=int(raw.get("source_episodes", 0)),
    )


@dataclass(frozen=True)
class HelpRequest:
    """Active TaskQueue cooperation request used to align helper's DAG subgoal g_i*."""

    helper_role: str  # "fb" or "wg"
    group: int | None
    target_xy: tuple[float, float]
    is_hold: bool = False


@dataclass(frozen=True)
class DAGState:
    """Pure Markov state input for policy-invariant DAG-PBRS potential Phi(s_t)."""

    fb_pos: tuple[float, float]
    wg_pos: tuple[float, float]
    door1_prog: float = 0.0
    door2_prog: float = 0.0
    groups_on: frozenset[int] = frozenset()
    groups_open: frozenset[int] = frozenset()
    pulleys_used: frozenset[str] = frozenset()
    cleared_nodes: frozenset[str] = frozenset()
    active_requests: tuple[HelpRequest, ...] = ()

    @classmethod
    def from_mechanisms(
        cls,
        level: int,
        mech: dict[str, Any],
        *,
        prev_cleared: frozenset[str] = frozenset(),
        start_devices: dict[str, dict[str, Any]] | None = None,
        active_requests: Sequence[HelpRequest] = (),
        allow_holdout: bool = False,
    ) -> "DAGState":
        """Build DAGState from a live `window.__semaMechanisms()` snapshot."""
        sidecar = se.load_sidecar(level)
        skeleton = None if (allow_holdout and level in HOLDOUT_LEVELS) else load_skeleton(level)

        chars = mech.get("chars") or {}
        spawn = sidecar.get("spawn") or {"fb": [96.0, 864.0], "wg": [96.0, 736.0]}
        fb_c = chars.get("fb") or {}
        wg_c = chars.get("wg") or {}
        fb_pos = (
            float(fb_c["x"]) if fb_c.get("x") is not None else float(spawn["fb"][0]),
            float(fb_c["y"]) if fb_c.get("y") is not None else float(spawn["fb"][1]),
        )
        wg_pos = (
            float(wg_c["x"]) if wg_c.get("x") is not None else float(spawn["wg"][0]),
            float(wg_c["y"]) if wg_c.get("y") is not None else float(spawn["wg"][1]),
        )

        doors = mech.get("doors") or {}
        d1 = doors.get("door1") or {}
        d2 = doors.get("door2") or {}
        door1_prog = _clamp01(float(d1.get("prog", 0.0)))
        door2_prog = _clamp01(float(d2.get("prog", 0.0)))

        raw_groups = mech.get("groups") or {}
        groups_on = frozenset(int(g) for g, v in raw_groups.items() if int(v) != 0)

        live_by_id = {d["id"]: d for d in (mech.get("devices") or ()) if "id" in d}
        sc_by_id = {d["id"]: d for d in sidecar.get("devices", ())}
        groups_open_set: set[int] = set()
        pulleys_used_set: set[str] = set()
        cleared_set: set[str] = set(prev_cleared)

        for ev in sidecar.get("events", ()):
            eid = str(ev["id"])
            kind = ev.get("kind")
            det = ev.get("detect") or {}
            hit = False
            if kind == "group_on":
                req_groups = det.get("groups") or {}
                hit = bool(req_groups) and all(
                    int(raw_groups.get(str(g), raw_groups.get(int(g), 0))) == int(v)
                    for g, v in req_groups.items()
                )
            elif kind == "group_open":
                rids = det.get("receivers_moved") or ()
                frac = float(det.get("fraction", 0.9))
                if rids and start_devices:
                    vals = []
                    for rid in rids:
                        sdev = sc_by_id.get(rid)
                        ldev = live_by_id.get(rid)
                        s0 = start_devices.get(rid)
                        if sdev and ldev and s0:
                            vals.append(se.receiver_fraction(sdev, s0, ldev))
                        else:
                            vals.append(0.0)
                    hit = bool(vals) and min(vals) >= frac
                elif ev.get("group") is not None and int(ev["group"]) in groups_on:
                    # Fallback when start_devices is unavailable: check device state directly
                    r_states = [
                        bool((live_by_id.get(rid) or {}).get("state", 0))
                        for rid in rids
                    ]
                    hit = bool(r_states) and all(r_states)
                if hit and ev.get("group") is not None:
                    groups_open_set.add(int(ev["group"]))
            elif kind == "pulley_used":
                did = det.get("device")
                thresh = float(det.get("platform_moved_px", PULLEY_USED_PX))
                if did and did in live_by_id and start_devices and did in start_devices:
                    cur_d, s0 = live_by_id[did], start_devices[did]
                    if "p1" in cur_d and "p1" in s0:
                        moved = max(
                            abs(cur_d["p1"][1] - s0["p1"][1]),
                            abs(cur_d["p2"][1] - s0["p2"][1]),
                        )
                        hit = moved >= thresh
                if hit and did:
                    pulleys_used_set.add(str(did))
            elif kind == "exit":
                who = ev.get("who")
                ex = sidecar["exits"].get(who)
                pos = fb_pos if who == "fb" else wg_pos
                if ex is not None:
                    hit = math.hypot(pos[0] - float(ex[0]), pos[1] - float(ex[1])) <= EXIT_CLEAR_DIST_PX
                    if who == "fb" and door1_prog >= 0.99:
                        hit = True
                    if who == "wg" and door2_prog >= 0.99:
                        hit = True

            if hit and (skeleton is None or eid in skeleton.nodes_by_id):
                cleared_set.add(eid)

        return cls(
            fb_pos=fb_pos,
            wg_pos=wg_pos,
            door1_prog=door1_prog,
            door2_prog=door2_prog,
            groups_on=groups_on,
            groups_open=frozenset(groups_open_set),
            pulleys_used=frozenset(pulleys_used_set),
            cleared_nodes=frozenset(cleared_set),
            active_requests=tuple(active_requests),
        )

    @classmethod
    def from_rollout_step(
        cls,
        level: int,
        state_row: Sequence[float],
        *,
        groups_on: Iterable[int] = (),
        groups_open: Iterable[int] = (),
        pulleys_used: Iterable[str] = (),
        prev_cleared: frozenset[str] = frozenset(),
        active_requests: Sequence[HelpRequest] = (),
    ) -> "DAGState":
        """Build DAGState directly from a `batch_rollout.js` 10-float `states[t]` vector.

        `state_row` layout:
          [fb_x, fb_y, fb_vx, fb_vy, wg_x, wg_y, wg_vx, wg_vy, door1_prog, door2_prog]
        """
        sidecar = se.load_sidecar(level)
        skeleton = load_skeleton(level)
        fb_pos = (float(state_row[0]), float(state_row[1]))
        wg_pos = (float(state_row[4]), float(state_row[5]))
        d1 = _clamp01(float(state_row[8]))
        d2 = _clamp01(float(state_row[9]))
        g_on = frozenset(int(g) for g in groups_on)
        g_open = frozenset(int(g) for g in groups_open)
        p_used = frozenset(str(p) for p in pulleys_used)

        cleared = set(prev_cleared)
        for node in skeleton.nodes:
            if node.id in cleared:
                continue
            if node.kind == "group_on" and node.group is not None and node.group in g_on:
                cleared.add(node.id)
            elif node.kind == "group_open" and node.group is not None and (node.group in g_open or node.group in g_on):
                cleared.add(node.id)
            elif node.kind == "pulley_used":
                pid = node.id.removesuffix("_used")
                if pid in p_used or node.id in p_used:
                    cleared.add(node.id)
            elif node.kind == "exit":
                role = "fb" if node.id.endswith("fb") else "wg"
                ex = sidecar["exits"][role]
                pos = fb_pos if role == "fb" else wg_pos
                prog = d1 if role == "fb" else d2
                if prog >= 0.99 or math.hypot(pos[0] - float(ex[0]), pos[1] - float(ex[1])) <= EXIT_CLEAR_DIST_PX:
                    cleared.add(node.id)

        return cls(
            fb_pos=fb_pos,
            wg_pos=wg_pos,
            door1_prog=d1,
            door2_prog=d2,
            groups_on=g_on,
            groups_open=g_open,
            pulleys_used=p_used,
            cleared_nodes=frozenset(cleared),
            active_requests=tuple(active_requests),
        )


@dataclass(frozen=True)
class SubgoalInfo:
    """Resolved current DAG subgoal g_i*(s_t) for one role."""

    node_id: str
    kind: str  # "exit" | "trigger" | "hold" | "pulley" | "wait"
    target_xy: tuple[float, float]
    group: int | None = None
    is_altruistic: bool = False
    is_hold: bool = False


TERMINAL_POTENTIALS = ("keep", "zero")


@dataclass(frozen=True)
class DAGPBRSConfig:
    """Hyperparameters for policy-invariant DAG-PBRS shaping & team reward."""

    gamma: float = 0.99
    w_milestone: float = 1.0
    w_subnode: float = 0.5
    w_door: float = 2.0
    alpha: float = 0.015
    r_win: float = 10.0
    c_step: float = 0.01
    c_death: float = 5.0
    use_graph_distance: bool = True
    max_dist_tiles: float = 120.0
    nonnegative_shift: bool = True  # Adds constant 2*alpha*max_dist_tiles so Phi(s) >= 0 everywhere (blocks discounted cycle farming)
    # Phi of the state an episode really ends in (win, death, dead end): "zero" takes it as 0, which policy invariance needs;
    # "keep" pays gamma * Phi(s_T) like any other step. Running out of steps is a truncation: Phi stays in both cases, and
    # the critic stands in for what would have followed.
    terminal_potential: str = "zero"

    def __post_init__(self) -> None:
        if self.terminal_potential not in TERMINAL_POTENTIALS:
            raise ValueError(f"terminal_potential must be one of {TERMINAL_POTENTIALS}, got {self.terminal_potential!r}")


class DAGPBRS:
    """Policy-invariant joint DAG-PBRS potential and reward computer for a training level."""

    def __init__(self, level: int, config: DAGPBRSConfig | None = None):
        self.level = int(level)
        assert_train_level(self.level)
        self.config = config or DAGPBRSConfig()
        self.skeleton = load_skeleton(self.level)
        self.sidecar = se.load_sidecar(self.level)
        self._devices_by_id: dict[str, dict[str, Any]] = {
            d["id"]: d for d in self.sidecar.get("devices", ())
        }
        self._group_triggers: dict[int, list[tuple[float, float]]] = {}
        for g_str, g_info in (self.sidecar.get("groups") or {}).items():
            g_id = int(g_str)
            pts = []
            for tid in g_info.get("triggers", ()):
                dev = self._devices_by_id.get(tid)
                if dev is not None:
                    pts.append((float(dev["x"]), float(dev["y"])))
            self._group_triggers[g_id] = pts
        self._exits: dict[str, tuple[float, float]] = {
            r: (float(xy[0]), float(xy[1])) for r, xy in self.sidecar["exits"].items()
        }
        self._ball_triggers = rp.ball_triggers(self.level)

    def node_weight(self, node_id: str) -> float:
        node = self.skeleton.nodes_by_id.get(node_id)
        if node is None:
            return 0.0
        return self.config.w_milestone if node.milestone else self.config.w_subnode

    def frontier_nodes(self, cleared_nodes: frozenset[str]) -> list[DAGNode]:
        """All uncleared DAG nodes whose predecessors are already cleared."""
        out: list[DAGNode] = []
        for nid in self.skeleton.topo_order:
            if nid in cleared_nodes:
                continue
            preds = self.skeleton.predecessors[nid]
            if preds.issubset(cleared_nodes):
                out.append(self.skeleton.nodes_by_id[nid])
        return out

    def _trigger_xy(self, group: int, ref_pos: tuple[float, float], node: DAGNode | None = None, role: str = "fb") -> tuple[float, float]:
        if group in self._ball_triggers:
            bx, by = self._ball_triggers[group]["pos"]
            return (float(bx), float(by))
        pts = self._group_triggers.get(group) or []
        if pts:
            return min(pts, key=lambda p: math.hypot(p[0] - ref_pos[0], p[1] - ref_pos[1]))
        if node is not None and node.median_pos(role) is not None:
            return node.median_pos(role)  # type: ignore[return-value]
        return self._exits[role]

    def _operator_for_group(self, group: int) -> str | None:
        on_id = f"group{group}_on"
        node = self.skeleton.nodes_by_id.get(on_id)
        return node.primary_operator if node is not None else None

    def role_subgoal(
        self,
        role: str,
        state: DAGState,
        *,
        visible_cleared: frozenset[str] | None = None,
    ) -> SubgoalInfo:
        """Resolve joint DAG subgoal g_i*(s_t) for `role` ('fb' or 'wg').

        Note: NEVER reads the partner's private coordinates `(x_{-i}, y_{-i})`.
        Uses only role's own position, DAG cleared set (or `visible_cleared` for
        decentralized fog-of-war actors), and active TaskQueue help requests.
        """
        own_pos = state.fb_pos if role == "fb" else state.wg_pos
        cleared = state.cleared_nodes if visible_cleared is None else visible_cleared

        # 1. Explicit partner help request from TaskQueue takes priority (altruism!)
        for req in state.active_requests:
            if req.helper_role != role:
                continue
            if req.group is not None:
                # If non-hold trigger already opened, skip
                open_id = f"group{req.group}_open"
                if not req.is_hold and open_id in cleared:
                    continue
                target = req.target_xy
                if req.group in self._group_triggers and self._group_triggers[req.group]:
                    target = self._trigger_xy(req.group, own_pos)
                return SubgoalInfo(
                    node_id=f"req_group{req.group}",
                    kind="hold" if req.is_hold else "trigger",
                    target_xy=target,
                    group=req.group,
                    is_altruistic=True,
                    is_hold=req.is_hold,
                )
            return SubgoalInfo(
                node_id="req_help",
                kind="hold" if req.is_hold else "trigger",
                target_xy=req.target_xy,
                group=None,
                is_altruistic=True,
                is_hold=req.is_hold,
            )

        # 2. Active frontier mechanism nodes from the joint dependency DAG
        frontier = self.frontier_nodes(cleared)
        mech_frontier = [n for n in frontier if n.kind != "exit"]

        # 2a. Directly assigned primary_operator mechanism node
        for node in mech_frontier:
            if node.primary_operator == role:
                if node.kind == "group_on" and node.group is not None:
                    is_hold = rp.trigger_mode(self.level, node.group) == "hold"
                    return SubgoalInfo(
                        node_id=node.id,
                        kind="hold" if is_hold else "trigger",
                        target_xy=self._trigger_xy(node.group, own_pos, node, role),
                        group=node.group,
                        is_altruistic=True,
                        is_hold=is_hold,
                    )
                if node.kind == "pulley_used":
                    pos = node.median_pos(role) or self._exits[role]
                    return SubgoalInfo(
                        node_id=node.id,
                        kind="pulley",
                        target_xy=pos,
                        group=None,
                        is_altruistic=True,
                    )

        # 2b. Unassigned or hold-continuing frontier nodes (e.g., group_open / pulley_used)
        for node in mech_frontier:
            if node.kind == "group_open" and node.group is not None:
                op = self._operator_for_group(node.group)
                is_hold = rp.trigger_mode(self.level, node.group) == "hold"
                if op == role and is_hold:
                    return SubgoalInfo(
                        node_id=node.id,
                        kind="hold",
                        target_xy=self._trigger_xy(node.group, own_pos, node, role),
                        group=node.group,
                        is_altruistic=True,
                        is_hold=True,
                    )
                if op != role and node.median_pos(role) is not None:
                    return SubgoalInfo(
                        node_id=node.id,
                        kind="wait" if node.group not in state.groups_on else "trigger",
                        target_xy=node.median_pos(role),  # type: ignore[arg-type]
                        group=node.group,
                        is_altruistic=False,
                    )
            elif node.kind == "pulley_used" and node.median_pos(role) is not None:
                return SubgoalInfo(
                    node_id=node.id,
                    kind="pulley",
                    target_xy=node.median_pos(role),  # type: ignore[arg-type]
                    group=None,
                    is_altruistic=True,
                )
            elif node.kind == "group_on" and node.primary_operator is None and node.group is not None:
                is_hold = rp.trigger_mode(self.level, node.group) == "hold"
                return SubgoalInfo(
                    node_id=node.id,
                    kind="hold" if is_hold else "trigger",
                    target_xy=self._trigger_xy(node.group, own_pos, node, role),
                    group=node.group,
                    is_altruistic=True,
                    is_hold=is_hold,
                )

        # 3. Default: proceed to own exit door
        return SubgoalInfo(
            node_id=f"exit_{role}",
            kind="exit",
            target_xy=self._exits[role],
            group=None,
            is_altruistic=False,
            is_hold=False,
        )

    def d_dag(
        self,
        role: str,
        pos: tuple[float, float],
        goal_xy: tuple[float, float],
        opened: frozenset[int] | None = None,
    ) -> float:
        """Tile-graph shortest-path distance d_DAG(p_i, g_i*; s_t) with smooth sub-tile interpolation."""
        px, py = float(pos[0]), float(pos[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        euclid_tiles = math.hypot(px - gx, py - gy) / TILE_PX
        if not self.config.use_graph_distance:
            return min(self.config.max_dist_tiles, euclid_tiles)

        try:
            opened_arg = frozenset(opened) if opened is not None else frozenset()
            L, _, _ = rp.graph(self.level, role, opened_arg)
            g_node = L.near(int(gx // TILE_PX), int(gy // TILE_PX), rad=3)
            cur_node = L.node_of(px, py)
            if g_node is not None and cur_node is not None:
                dist_map, nxt_map = rp._dijkstra(self.level, role, opened_arg, (g_node,))
                if cur_node == g_node:
                    return min(self.config.max_dist_tiles, euclid_tiles)
                if cur_node in nxt_map:
                    nn = nxt_map[cur_node][0]
                    nn_x = (nn[0] + 0.5) * TILE_PX
                    nn_y = (nn[1] + 0.5) * TILE_PX
                    step_dist = math.hypot(px - nn_x, py - nn_y) / TILE_PX
                    return min(self.config.max_dist_tiles, float(dist_map[nn]) + step_dist)
                # Blocked under current opened set -> use all-open topological graph + small barrier offset
                L_all, _, _ = rp.graph(self.level, role, None)
                g_all = L_all.near(int(gx // TILE_PX), int(gy // TILE_PX), rad=3)
                c_all = L_all.node_of(px, py)
                if g_all is not None and c_all is not None:
                    d_all, n_all = rp._dijkstra(self.level, role, None, (g_all,))
                    if c_all == g_all:
                        return min(self.config.max_dist_tiles, euclid_tiles + 2.0)
                    if c_all in n_all:
                        nn = n_all[c_all][0]
                        step_dist = math.hypot(px - (nn[0] + 0.5) * TILE_PX, py - (nn[1] + 0.5) * TILE_PX) / TILE_PX
                        return min(self.config.max_dist_tiles, float(d_all[nn]) + step_dist + 2.0)
        except Exception:
            pass
        return min(self.config.max_dist_tiles, euclid_tiles)

    def potential(self, state: DAGState) -> float:
        """Compute exact policy-invariant joint DAG-PBRS potential Phi(s_t).

        When `config.nonnegative_shift` is True (default), adds the constant
        `2 * alpha * max_dist_tiles` so that `Phi(s_t) >= 0` everywhere. Adding a
        state-independent constant leaves `Phi(s') - Phi(s)` unchanged while ensuring
        that for any closed cycle `s_0 -> ... -> s_K = s_0` and any `gamma in (0, 1]`,
        the discounted shaping sum `(gamma^K - 1) * Phi(s_0) <= 0` (zero cycle farming).
        """
        phi_cleared = sum(
            self.node_weight(nid)
            for nid in state.cleared_nodes
            if nid in self.skeleton.nodes_by_id
        )
        phi_doors = self.config.w_door * (_clamp01(state.door1_prog) + _clamp01(state.door2_prog))
        opened = state.groups_on | state.groups_open
        g_fb = self.role_subgoal("fb", state)
        g_wg = self.role_subgoal("wg", state)
        d_fb = self.d_dag("fb", state.fb_pos, g_fb.target_xy, opened)
        d_wg = self.d_dag("wg", state.wg_pos, g_wg.target_xy, opened)
        shift = (2.0 * self.config.alpha * self.config.max_dist_tiles) if self.config.nonnegative_shift else 0.0
        return float(shift + phi_cleared + phi_doors - self.config.alpha * (d_fb + d_wg))

    def shaping_reward(self, state_t: DAGState, state_tp1: DAGState) -> float:
        """Compute policy-invariant PBRS difference: gamma * Phi(s_{t+1}) - Phi(s_t)."""
        return float(self.config.gamma * self.potential(state_tp1) - self.potential(state_t))

    def team_reward(
        self,
        state_t: DAGState,
        state_tp1: DAGState,
        *,
        won: bool = False,
        died: bool = False,
        dead_end: bool = False,
    ) -> dict[str, float]:
        """Compute team reward decomposition:
        r_team = r_win + (gamma * Phi(s_{t+1}) - Phi(s_t)) - c_step - c_death * I[died_t].

        `dead_end`: the episode is over without a win or a death (soft lock). Never set it for a step limit.
        `phi_end` is the raw Phi of a state the episode ends in, else 0: r_team under "zero" is r_team under "keep"
        minus gamma * phi_end, so both settings can be compared on one trajectory.
        Under "keep" a finished episode's return holds gamma^T * Phi(s_T), which pays back part of c_death: with all
        milestones of level 5 cleared Phi is 7.9, more than c_death.
        """
        phi_t = self.potential(state_t)
        phi_tp1 = self.potential(state_tp1)
        phi_end = phi_tp1 if (won or died or dead_end) else 0.0
        # "zero": the potential of a finished episode is 0. Otherwise its return keeps gamma^T * Phi(s_T), which pays back part
        # of c_death: with all milestones of level 5 cleared Phi is 7.9, more than c_death. An episode that was cut off by the
        # step limit has not ended in this sense and keeps its potential.
        if self.config.terminal_potential == "zero":
            phi_tp1 -= phi_end
        r_shape = float(self.config.gamma * phi_tp1 - phi_t)
        r_win = float(self.config.r_win) if won else 0.0
        r_step = -float(self.config.c_step)
        r_death = -float(self.config.c_death) if died else 0.0
        r_team = r_win + r_shape + r_step + r_death
        return {
            "r_team": r_team,
            "r_win": r_win,
            "r_shape": r_shape,
            "r_step": r_step,
            "r_death": r_death,
            "phi_t": phi_t,
            "phi_tp1": phi_tp1,
            "phi_end": phi_end,
        }

    def verify_zero_cycle_gain(self, cycle: Sequence[DAGState]) -> dict[str, float | bool]:
        """Verify zero cycle-farming potential gain on a closed cycle s_0 -> ... -> s_K == s_0."""
        if len(cycle) < 2:
            raise ValueError("Cycle must contain at least 2 states with cycle[0] == cycle[-1]")
        if cycle[0] != cycle[-1]:
            raise ValueError("Cycle must be closed (cycle[0] == cycle[-1])")
        phis = [self.potential(s) for s in cycle]
        undiscounted_sum = sum(phis[t + 1] - phis[t] for t in range(len(cycle) - 1))
        gamma = self.config.gamma
        discounted_net = 0.0
        g_pow = 1.0
        for t in range(len(cycle) - 1):
            r_shape = gamma * phis[t + 1] - phis[t]
            discounted_net += g_pow * (r_shape - self.config.c_step)
            g_pow *= gamma
        return {
            "undiscounted_shaping_sum": float(undiscounted_sum),
            "discounted_net_cycle_reward": float(discounted_net),
            "zero_undiscounted_gain": abs(undiscounted_sum) < 1e-12,
            "nonpositive_discounted_net": discounted_net <= 1e-12,
        }

    def verify_altruism(self, state_before: DAGState, state_after: DAGState) -> bool:
        """True iff potential strictly increases when helper moves toward partner's needed trigger."""
        return self.potential(state_after) > self.potential(state_before)


@lru_cache(maxsize=64)
def get_dag_pbrs(level: int, config: DAGPBRSConfig | None = None) -> DAGPBRS:
    """Cached DAGPBRS instance for a training level."""
    return DAGPBRS(level, config=config)


def load_all_train_skeletons() -> dict[int, LevelSkeleton]:
    """Load all 24 training-level skeletons (strictly zero holdout touch)."""
    return {lv: load_skeleton(lv) for lv in TRAIN_LEVELS}
