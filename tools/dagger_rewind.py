"""SEMA v3.1 Stage 2 Closed-Loop Snapshot-Rewind Teacher-Takeover DAgger (docs/ARCHITECTURE_V3.md §5.4).

Eliminates behavior-cloning covariate shift (OOD pool deaths, softlocks, corridor drift, and silent stalls)
across 2 closed-loop rounds (15k-25k recovery steps/round, 30k-50k total) strictly on the 24 training levels:

  1. Maintains a 20-step `snapshot.js` ring buffer during VLM rollouts (synced with `TaskQueue` and
     `[Global_t, Ego_t]` history window).
  2. Monitors 4 failure triggers every step:
       - `pool_death`: either character enters `dying` / `dead`.
       - `softlock`: `tools/softlock.py` sidecar dead-end rule fires.
       - `dag_corridor_deviation`: distance to the character's route on the Stage 0 reference run > threshold
         for `corridor_persist` consecutive steps. Off where that run is no reference (`corridor_reference`).
       - `stall_no_help`: character displacement < `stall_eps_px` for > `stall_steps` (default 25) steps
         without emitting a help request (`NEED` / `HOLD` / `DO`) and not at exit door.
  3. On trigger at step `t`:
       - Restores `snap_{t - rewind_steps}` (default `rewind_steps = 12`, configurable in `[10, 15]`).
       - Hands control to frozen native `CCG-10` privileged teacher for `recovery_steps` (`25..35`, default 30).
       - Captures uniform `[Global_t, Ego_t]` frames + 100%-aligned CoT (`0% go:?`) + `CCG-10` labels +
         anti-hallucination-checked `L0-L3` messages.
       - Validates all emitted messages via `tools/mech_validator.py`.
       - Judges the segment (`judge_recovery`). It is "recovered" only if nobody died and no dead end was reached, the
         problem that called the teacher is gone, and the game got further than the snapshot. "success" means that the
         teacher finished the level. Every other segment gives no samples and is counted by reason.
  4. Merges validated recovery shards into the SFT training dataset with strict holdout-level protection.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
import sys
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import door_state as ds  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import route_plan as rp  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import softlock as sl  # noqa: E402
import tape  # noqa: E402
import teacher_obs as tobs  # noqa: E402

DEFAULT_RING_CAPACITY: int = 20
DEFAULT_REWIND_STEPS: int = 12            # 10..15 steps before failure trigger
MIN_REWIND_STEPS: int = 10
MAX_REWIND_STEPS: int = 15
DEFAULT_RECOVERY_STEPS: int = 30          # 25..35 recovery steps under privileged teacher
MIN_RECOVERY_STEPS: int = 25
MAX_RECOVERY_STEPS: int = 35
DEFAULT_STALL_STEPS: int = 25
DEFAULT_STALL_EPS_PX: float = 24.0
JUMP_REACH_PX: float = 160.0                # a jump rises 130 px at most: farther from its place, a character in the air has left it (fans)
DEFAULT_CORRIDOR_THRESH_PX: float = 96.0       # from the route of the reference run; chosen by tools/measure_corridor.py
CORRIDOR_OFF_LEVELS: frozenset[int] = frozenset({9})  # their reference is not the only good way, see the same measurement
REF_ROUTES = Path(__file__).resolve().parents[1] / "configs" / "stage0" / "ref_routes.json"
DEFAULT_CORRIDOR_PERSIST: int = 5
MAX_DAGGER_ROUNDS: int = 2
# How much closer to the subgoal counts as progress, in tiles of 32 px. Chosen from measurements, see
# experiments/train_prep/summary_part2.md and tools/measure_recovery_progress.py.
DEFAULT_MIN_PROGRESS_TILES: float = 6.0
USABLE_OUTCOMES = ("recovered", "success")


def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:
        return None


@dataclass
class DaggerConfig:
    round_idx: int = 1
    levels: tuple[int, ...] = cs.TRAIN_LEVELS
    target_recovery_steps: int = 20_000     # 15k-25k per round -> 30k-50k across 2 rounds
    max_vlm_steps: int | None = None        # step cap of an episode; None: the horizon the level's teacher was trained with
    ring_capacity: int = DEFAULT_RING_CAPACITY
    rewind_steps: int = DEFAULT_REWIND_STEPS
    recovery_steps: int = DEFAULT_RECOVERY_STEPS
    corridor_threshold_px: float = DEFAULT_CORRIDOR_THRESH_PX
    corridor_persist: int = DEFAULT_CORRIDOR_PERSIST
    stall_steps: int = DEFAULT_STALL_STEPS
    stall_eps_px: float = DEFAULT_STALL_EPS_PX
    min_progress_tiles: float = DEFAULT_MIN_PROGRESS_TILES
    max_rewinds_per_ep: int = 2
    history_len: int = 1
    seed: int = 0
    output_dir: str = "results/sft/v3_dagger_r1"

    def validate(self) -> None:
        if self.round_idx not in (1, 2):
            raise ValueError(f"round_idx must be 1 or 2, got {self.round_idx}")
        for lv in self.levels:
            gtd.assert_train_level(lv)
        if not (MIN_REWIND_STEPS <= self.rewind_steps <= MAX_REWIND_STEPS):
            raise ValueError(
                f"rewind_steps must be in [{MIN_REWIND_STEPS}, {MAX_REWIND_STEPS}], got {self.rewind_steps}"
            )
        if not (MIN_RECOVERY_STEPS <= self.recovery_steps <= MAX_RECOVERY_STEPS):
            raise ValueError(
                f"recovery_steps must be in [{MIN_RECOVERY_STEPS}, {MAX_RECOVERY_STEPS}], got {self.recovery_steps}"
            )
        if self.ring_capacity < self.rewind_steps + 1:
            raise ValueError("ring_capacity must be >= rewind_steps + 1")
        if not self.min_progress_tiles > 0:
            raise ValueError("min_progress_tiles must be > 0, or standing still would be progress")


# ------------------------------------------------------------------ 20-step snapshot ring buffer

class RingSnapshotEnv(Protocol):
    """Environment protocol exposing `snapshot.js` ring buffer + dual-scale capture."""

    level: int

    def push_ring(self, max_len: int = DEFAULT_RING_CAPACITY) -> int: ...
    def restore_ring(self, steps_ago: int) -> bool: ...
    def clear_ring(self) -> None: ...
    def capture_dual_frames(self, role: str) -> tuple[bytes, bytes]: ...
    def get_step_record(self) -> dict[str, Any]: ...
    def step(self, action_fb: int, action_wg: int) -> dict[str, Any]: ...


@dataclass
class RingMetaEntry:
    t: int
    queue_snap: dict[str, Any]
    hist_by_role: dict[str, list[dict[str, Any]]]
    step_rec: dict[str, Any]
    cleared: frozenset[str] = frozenset()                  # DAG nodes completed up to this step


class SnapshotRingBuffer:
    """20-step ring buffer keeping `window.__semaSnapshot` in lockstep with `TaskQueue` & history."""

    def __init__(self, env: RingSnapshotEnv, capacity: int = DEFAULT_RING_CAPACITY):
        self.env = env
        self.capacity = int(capacity)
        self.entries: deque[RingMetaEntry] = deque(maxlen=self.capacity)
        self.env.clear_ring()

    def __len__(self) -> int:
        return len(self.entries)

    def push(
        self,
        t: int,
        queue: sf.TaskQueue,
        hist_by_role: dict[str, list[dict[str, Any]]],
        step_rec: dict[str, Any],
        cleared: frozenset[str] = frozenset(),
    ) -> int:
        self.env.push_ring(self.capacity)
        entry = RingMetaEntry(
            t=int(t),
            queue_snap=gtd._task_queue_snapshot(queue),
            hist_by_role={r: [dict(h) for h in hs] for r, hs in hist_by_role.items()},
            step_rec=step_rec,
            cleared=cleared,
        )
        self.entries.append(entry)
        return len(self.entries)

    def restore(self, steps_ago: int) -> RingMetaEntry | None:
        """Restore both physics snapshot and Python queue/history metadata from `steps_ago` steps back."""
        if not self.entries:
            return None
        actual = min(max(0, int(steps_ago)), len(self.entries) - 1)
        ok = self.env.restore_ring(actual)
        if not ok:
            return None
        idx = len(self.entries) - 1 - actual
        return self.entries[idx]

    def clear(self) -> None:
        self.entries.clear()
        self.env.clear_ring()


# ------------------------------------------------------------------ 4-trigger failure detector

@dataclass
class FailureTrigger:
    trigger_type: str      # "pool_death" | "softlock" | "dag_corridor_deviation" | "stall_no_help"
    t: int
    role: str | None
    detail: dict[str, Any] = field(default_factory=dict)


@functools.lru_cache(maxsize=None)
def reference_route(level: int) -> dict[str, tuple[tuple[float, float], ...]]:
    """Where each character was on the Stage 0 reference run, from the spawn on (tools/measure_corridor.py routes)."""
    gtd.assert_train_level(level)
    ways = json.loads(REF_ROUTES.read_text(encoding="utf-8"))[str(int(level))]
    return {r: tuple((float(x), float(y)) for x, y in ways[r]) for r in ("fb", "wg")}


def route_distance(route: Any, pos: Sequence[float]) -> float:
    """Pixels from `pos` to the nearest point of the line through `route`."""
    p = np.asarray(route, dtype=np.float64)
    a, d = p[:-1], np.diff(p, axis=0)
    rel = np.asarray(pos, dtype=np.float64) - a
    at = np.clip((rel * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0.0, 1.0)
    return float(np.sqrt(((rel - at[:, None] * d) ** 2).sum(1).min()))


def corridor_reference(level: int, conflict: cs.ConflictConfig | None) -> str | None:
    """Why the reference route says nothing about this episode (None: it does). The corridor trigger is off then."""
    if conflict is not None and (conflict.flip_groups or conflict.phase_theta == "B"):
        return "theta_B"                                   # gates start the other way round: another way may be right
    return "level_without_reference" if int(level) in CORRIDOR_OFF_LEVELS else None


def _corridor_distance(level: int, role: str, step_rec: dict[str, Any],
                       dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None) -> float | None:
    """Pixels between `role` and its way on the reference run, wherever along it. The trigger and its end use the same."""
    if dist_fn is not None:
        return dist_fn(level, role, step_rec)
    pos = mv._char_pos(step_rec, role)
    return None if pos is None else route_distance(reference_route(level)[role], pos)


def _is_dead(step_rec: dict[str, Any], role: str) -> bool:
    c = ((step_rec.get("mechanisms") or {}).get("chars") or {}).get(role) or {}
    g = ((step_rec.get("state") or {}).get("game_state") or {}).get(sl.ROLE_KEY[role]) or {}
    return bool(c.get("dying") or c.get("dead") or g.get("alive") is False)


class FailureDetector:
    """Monitors pool death, softlock, DAG corridor deviation, and stall > 25 steps without help request."""

    def __init__(
        self,
        level: int,
        *,
        sidecar: dict[str, Any] | None = None,
        corridor_threshold_px: float = DEFAULT_CORRIDOR_THRESH_PX,
        corridor_persist: int = DEFAULT_CORRIDOR_PERSIST,
        stall_steps: int = DEFAULT_STALL_STEPS,
        stall_eps_px: float = DEFAULT_STALL_EPS_PX,
        dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
        private_delay: dict[str, int] | None = None,
        corridor_off: bool = False,
    ):
        self.private_delay = dict(private_delay or {})     # Mech I: steps during which a role cannot move at all
        self.level = gtd.assert_train_level(level)
        self.sidecar = sidecar if sidecar is not None else se.load_sidecar(self.level)
        self.softlock = sl.SoftlockWatch(list(self.sidecar.get("softlocks") or []))
        self.corridor_threshold_px = float(corridor_threshold_px)
        self.corridor_persist = int(corridor_persist)
        self.stall_steps = int(stall_steps)
        self.stall_eps_px = float(stall_eps_px)
        self.dag_dist_fn = dag_dist_fn
        self.corridor_off = bool(corridor_off)             # no reference to compare with: never triggers

        self._corridor_run: dict[str, int] = {"fb": 0, "wg": 0}
        self._anchor_pos: dict[str, tuple[float, float] | None] = {"fb": None, "wg": None}
        self._stall_run: dict[str, int] = {"fb": 0, "wg": 0}
        self._help_sent_since_move: dict[str, bool] = {"fb": False, "wg": False}

    def reset(self) -> None:
        self.softlock = sl.SoftlockWatch(list(self.sidecar.get("softlocks") or []))
        self._corridor_run = {"fb": 0, "wg": 0}
        self._anchor_pos = {"fb": None, "wg": None}
        self._stall_run = {"fb": 0, "wg": 0}
        self._help_sent_since_move = {"fb": False, "wg": False}

    def update(
        self,
        t: int,
        step_rec: dict[str, Any],
        emitted_msgs: dict[str, str | None] | None = None,
    ) -> FailureTrigger | None:
        mech = step_rec.get("mechanisms") or {}
        state = step_rec.get("state") or {}
        msgs = emitted_msgs or {}

        # 1. Pool death (highest priority)
        if mech.get("terminal") == "death":
            who = [r for r in ("fb", "wg") if _is_dead(step_rec, r)]
            return FailureTrigger("pool_death", t, who[0] if who else None, {"source": "mech_terminal", "died": who})
        who = [r for r in ("fb", "wg") if _is_dead(step_rec, r)]
        if who:
            return FailureTrigger("pool_death", t, who[0], {"source": "char_dead", "died": who})

        # 2. Softlock via tools/softlock.py
        sfired = self.softlock.update(t, state, mech)
        if sfired is not None:
            return FailureTrigger("softlock", t, sfired.get("role"), dict(sfired))

        # 3. DAG corridor deviation > threshold
        for r in ("fb", "wg"):
            dist = None if self.corridor_off else _corridor_distance(self.level, r, step_rec, self.dag_dist_fn)
            if dist is not None and dist > self.corridor_threshold_px:
                self._corridor_run[r] += 1
                if self._corridor_run[r] >= self.corridor_persist:
                    return FailureTrigger(
                        "dag_corridor_deviation", t, r,
                        {"distance_px": round(dist, 1), "threshold_px": self.corridor_threshold_px,
                         "persist": self._corridor_run[r]},
                    )
            else:
                self._corridor_run[r] = 0

        # 4. Stall > 25 steps without help request (ignoring characters frozen by Mech I or already at exit door)
        for r in ("fb", "wg"):
            msg = msgs.get(r)
            if msg:
                parsed = mv.parse_msg_header(msg)
                if parsed and parsed["type"] in ("NEED", "HOLD", "DO"):
                    self._help_sent_since_move[r] = True
            if t <= self.private_delay.get(r, 0) or gtd._is_at_exit_door(r, step_rec, self.sidecar):
                self._stall_run[r] = 0
                self._anchor_pos[r] = mv._char_pos(step_rec, r)
                continue
            pos = mv._char_pos(step_rec, r)
            if pos is None:
                continue
            anc = self._anchor_pos[r]
            # In the air it may come down where it was: whoever only jumps on the spot is stuck too.
            need = self.stall_eps_px if _grounded(step_rec, r, True) else max(self.stall_eps_px, JUMP_REACH_PX)
            if anc is None or math.hypot(pos[0] - anc[0], pos[1] - anc[1]) >= need:
                self._anchor_pos[r] = pos
                self._stall_run[r] = 0
                self._help_sent_since_move[r] = False
            else:
                self._stall_run[r] += 1
                if self._stall_run[r] > self.stall_steps and not self._help_sent_since_move[r]:
                    return FailureTrigger(
                        "stall_no_help", t, r,
                        {"stalled_steps": self._stall_run[r], "pos": [round(pos[0], 1), round(pos[1], 1)],
                         "anchor": [float(anc[0]), float(anc[1])]},
                    )
        return None


# ------------------------------------------------------------------ did the teacher recover?

def cleared_nodes(level: int, step_rec: dict[str, Any], prev: frozenset[str],
                  start_devices: dict[str, dict[str, Any]] | None) -> frozenset[str]:
    """DAG nodes completed up to this step, as in Stage 0.5: once completed, a node stays completed."""
    return ds.dag_state(level, step_rec, prev_cleared=prev, start_devices=start_devices).cleared_nodes


def device_states(step_rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {d["id"]: d for d in (step_rec.get("mechanisms") or {}).get("devices") or () if "id" in d}


def _grounded(step_rec: dict[str, Any], role: str, unknown: bool = False) -> bool:
    return bool((((step_rec.get("mechanisms") or {}).get("chars") or {}).get(role) or {}).get("grounded", unknown))


def on_safe_ground(level: int, step_rec: dict[str, Any], role: str) -> bool:
    """Alive and standing, and not on a liquid that kills this character."""
    pos = mv._char_pos(step_rec, role)
    if pos is None or _is_dead(step_rec, role) or not _grounded(step_rec, role):
        return False
    grid = rp.graph(level, role, None)[0]
    c, r = int(pos[0] // rp.TILE), int((pos[1] + rp.FEET - 1) // rp.TILE)
    return grid.stand(c, r) or not grid.deadly(c, r + 1)


def _walk_distance(level: int, role: str, opened: frozenset[int] | None, goal: tuple[float, float],
                   pos: tuple[float, float]) -> float | None:
    """Tiles to walk and jump from `pos` to `goal` with the gates of `opened` open (None: all of them); None if there is no way."""
    dag = dp.get_dag_pbrs(level)
    grid = rp.graph(level, role, opened)[0]
    g, n = grid.near(int(goal[0] // rp.TILE), int(goal[1] // rp.TILE), rad=3), grid.node_of(*pos)
    if g is None or n is None or (n != g and n not in rp._dijkstra(level, role, opened, (g,))[1]):
        return None
    return dag.d_dag(role, pos, goal, opened=opened) if opened is not None else _all_open_distance(level, role, g, n, goal, pos)


def _all_open_distance(level: int, role: str, g: Any, n: Any, goal: tuple[float, float], pos: tuple[float, float]) -> float:
    if n == g:
        return math.hypot(pos[0] - goal[0], pos[1] - goal[1]) / rp.TILE
    dist, nxt = rp._dijkstra(level, role, None, (g,))
    nn = nxt[n][0]
    return float(dist[nn]) + math.hypot(pos[0] - (nn[0] + 0.5) * rp.TILE, pos[1] - (nn[1] + 0.5) * rp.TILE) / rp.TILE


def distance_gain(level: int, role: str, start_rec: dict[str, Any], cleared: frozenset[str],
                  steps: Sequence[dict[str, Any]]) -> float | None:
    """How many tiles `role` came closer to the subgoal it had in `start_rec`, over the later records `steps`.

    The subgoal and the open gates are those of `start_rec` at both ends. The subgoal changes as soon as a node is
    completed and a gate that opens shortens the way for somebody who does not move, so distances to "the" subgoal at
    two moments cannot be compared. Positions in the air have no place on the walking graph: the end is the last place
    where the character stood, and a start in the air counts as the nearer of the place below it and the first landing.
    A gain is never more than the straight distance covered: a jump costs more on the graph than its length, so that two
    steps to the side can save ten tiles there. Whoever stays within `min_progress_tiles` of the start has no progress.
    None if the two distances cannot be compared (no way on the graph, never on the ground).
    """
    mech = start_rec.get("mechanisms") or {}
    pos0 = mv._char_pos(start_rec, role)
    stood = [mv._char_pos(r, role) for r in steps if _grounded(r, role)]
    if pos0 is None or not stood:
        return None
    state = ds.dag_state(level, start_rec, prev_cleared=cleared)
    goal = dp.get_dag_pbrs(level).role_subgoal(role, state).target_xy
    starts = [pos0] if _grounded(start_rec, role) else [pos0, stood[0]]
    for opened in (state.groups_on | state.groups_open, None):   # both ends on the same graph
        d = [_walk_distance(level, role, opened, goal, p) for p in (*starts, stood[-1])]
        if None not in d:
            moved = min(math.hypot(stood[-1][0] - x, stood[-1][1] - y) for x, y in starts) / rp.TILE
            return min(min(d[:-1]) - d[-1], moved)
    return None


def judge_recovery(
    level: int,
    trigger: FailureTrigger,
    start: RingMetaEntry,
    steps: Sequence[dict[str, Any]],
    cleared: frozenset[str],
    *,
    cfg: DaggerConfig,
    sidecar: dict[str, Any],
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
    idle: tuple[Sequence[dict[str, Any]], frozenset[str]] = ((), frozenset()),
) -> tuple[list[str], dict[str, Any]]:
    """Why a takeover in which nobody died is not a recovery (empty list: it is one), and the numbers behind that.

    `steps` are the records after each of the teacher's steps, `cleared` the nodes completed by the end. `idle` is the same
    for both standing still from the snapshot on (`idle_run`): a door that was already opening, a fall or a ride on a
    platform is not what the teacher did, and does not count.
    """
    end = steps[-1]
    role = trigger.role
    kind = trigger.trigger_type
    softlocks = sidecar.get("softlocks") or []
    groups = (end.get("mechanisms") or {}).get("groups")
    in_dead_end = any(sl.holds(r, end.get("state"), groups) for r in softlocks)
    detail: dict[str, Any] = {}

    if kind == "pool_death":
        roles = trigger.detail.get("died") or ([role] if role else ["fb", "wg"])
        resolved = start.t + len(steps) > trigger.t and all(on_safe_ground(level, end, r) for r in roles)
    elif kind == "softlock":
        resolved = not in_dead_end
    elif kind == "dag_corridor_deviation":
        d = [_corridor_distance(level, role, r, dag_dist_fn) for r in steps[-cfg.corridor_persist:]]
        detail["corridor_px"] = None if d[-1] is None else round(d[-1], 1)
        resolved = len(d) == cfg.corridor_persist and all(x is not None and x <= cfg.corridor_threshold_px for x in d)
    elif kind == "stall_no_help":
        stood = [mv._char_pos(r, role) for r in steps if _grounded(r, role)]
        ax, ay = trigger.detail["anchor"]
        moved = math.hypot(stood[-1][0] - ax, stood[-1][1] - ay) if stood else 0.0
        detail["moved_px"] = round(moved, 1)
        resolved = moved >= cfg.stall_eps_px
    else:
        raise ValueError(f"unknown trigger {kind!r}")

    # An exit counts while its character is there and everything before it is done: walking past the door is not progress.
    nodes = dp.load_skeleton(level)
    here = cleared_nodes(level, end, frozenset(), None)
    new = [n for n in sorted(cleared - start.cleared - idle[1])
           if nodes.nodes_by_id[n].kind != "exit" or (n in here and nodes.predecessors[n] <= cleared)]
    gain = {r: distance_gain(level, r, start.step_rec, start.cleared, steps) for r in ("fb", "wg")}
    for r, g in gain.items():
        if g is not None and idle[0]:
            gain[r] = g - max(0.0, distance_gain(level, r, start.step_rec, start.cleared, idle[0]) or 0.0)
    known = [g for g in gain.values() if g is not None]
    closer = bool(known) and max(known) >= cfg.min_progress_tiles and sum(known) >= cfg.min_progress_tiles
    detail.update(new_nodes=new, gain_tiles={r: None if g is None else round(g, 2) for r, g in gain.items()})

    reasons = []
    if in_dead_end:
        reasons.append("softlock")
    if not resolved:
        reasons.append(f"unresolved:{kind}")
    if not new and not closer:
        reasons.append("no_progress")
    return reasons, detail


# ------------------------------------------------------------------ snapshot-rewind teacher takeover

@dataclass
class RecoverySegment:
    segment_id: str
    round_idx: int
    level: int
    episode: str
    trigger: FailureTrigger
    rewind_to_t: int
    rewind_steps_actual: int
    teacher_steps: int
    teacher_outcome: str       # "recovered" | "success" (both used) | "death" | "softlock" | "not_recovered"
    samples: list[dict[str, Any]]
    invalid_msgs_suppressed: int   # messages of the teacher that are no label, delivered or not
    # READY / RELEASE / ACK of the teacher that had no task to refer to and were not sent
    untasked_signals: int = 0
    reject_reasons: list[str] = field(default_factory=list)    # the first one is the one it is counted under
    judgement: dict[str, Any] = field(default_factory=dict)
    cleared: frozenset[str] = frozenset()
    # What the episode continues with: the game is in the state the teacher left, not the one the VLM failed in.
    queue: sf.TaskQueue = field(default_factory=sf.TaskQueue, repr=False)
    hist_by_role: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {"fb": [], "wg": []}, repr=False)


def idle_run(env: Any, start: RingMetaEntry, start_devices: dict[str, dict[str, Any]] | None,
             steps: int) -> list[tuple[dict[str, Any], frozenset[str]]]:
    """Records and completed nodes if both stand still from here on. Leaves the game at the end of that."""
    out: list[tuple[dict[str, Any], frozenset[str]]] = []
    cleared = start.cleared
    for _ in range(steps):
        rec = env.step(0, 0)
        if (rec.get("mechanisms") or {}).get("terminal"):
            break
        cleared = cleared_nodes(env.level, rec, cleared, start_devices)
        out.append((rec, cleared))
    return out


def run_teacher_takeover(
    env: RingSnapshotEnv,
    ring: SnapshotRingBuffer,
    teacher_fn: Callable[[str, dict[str, Any], sf.TaskQueue, int], Any],
    trigger: FailureTrigger,
    *,
    cfg: DaggerConfig,
    episode: str,
    sidecar: dict[str, Any],
    frames_dir: Path,
    seed: int,
    comm_header_fn: Callable[[str, int, dict[str, Any], sf.TaskQueue, dict[str, Any]], tuple[str | None, dict[str, Any] | None]] | None = None,
    conflict: dict[str, Any] | None = None,
    start_devices: dict[str, dict[str, Any]] | None = None,
    step_limit: int | None = None,
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
) -> RecoverySegment | None:
    """Restore `snap_{t - rewind_steps}`, run native CCG-10 privileged teacher for `recovery_steps`,
    validate with `mech_validator.py`, and return the segment. It has samples only if it is a recovery or a win.

    `start_devices` is where the devices were when the episode began (`device_states`), `step_limit` the end of the
    teacher's clock. After a pool death the teacher gets up to MAX_RECOVERY_STEPS if a character is still in the air."""
    gtd.assert_train_level(env.level)
    if not ring.entries:
        return None
    latest_t = ring.entries[-1].t
    # Target snapshot is `snap_{trigger.t - cfg.rewind_steps}`.
    ring_steps_ago = max(0, cfg.rewind_steps - max(0, trigger.t - latest_t))
    entry = ring.restore(ring_steps_ago)
    if entry is None:
        return None
    still = idle_run(env, entry, start_devices, MAX_RECOVERY_STEPS)
    if ring.restore(ring_steps_ago) is not entry:
        raise RuntimeError("the snapshot is gone after the idle run")

    message_seed = f"{seed}/{trigger.t}"
    q = gtd._task_queue_restore(entry.queue_snap)
    hist_by_role = {r: [dict(h) for h in hs] for r, hs in entry.hist_by_role.items()}
    rewind_to_t = entry.t
    actual_rewind = max(0, trigger.t - rewind_to_t)
    seg_id = f"r{cfg.round_idx}_L{env.level:02d}_{episode}_t{trigger.t:04d}_{trigger.trigger_type}"

    steps_rec: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    pending_validations: list[tuple[int, str, str, dict[str, Any] | None, int]] = []
    invalid_suppressed = 0
    untasked = 0
    after: list[dict[str, Any]] = []                       # the record after each of the teacher's steps
    cleared = entry.cleared
    dead_end = sl.SoftlockWatch(list(sidecar.get("softlocks") or []))
    teacher_outcome = "not_recovered"
    judgement: dict[str, Any] = {}

    def falling() -> bool:
        roles = trigger.detail.get("died") or [trigger.role]
        return trigger.trigger_type == "pool_death" and any(r and not _grounded(after[-1], r) for r in roles)

    for off in range(MAX_RECOVERY_STEPS):
        t_cur = rewind_to_t + off
        if (off >= cfg.recovery_steps and not falling()) or (step_limit is not None and t_cur >= step_limit):
            break
        q.deliver(t_cur)
        rec = env.get_step_record()
        steps_rec.append(rec)

        act_pair: dict[str, int] = {}
        for role in ("fb", "wg"):
            g_bytes, e_bytes = env.capture_dual_frames(role)
            g_path, e_path = gtd._save_dual_frames(frames_dir, seg_id, role, t_cur, g_bytes, e_bytes)

            out = gtd.normalize_teacher_output(teacher_fn(role, rec, q, t_cur))
            # Teacher takeover uses greedy optimal CCG-10 action for crisp recovery supervision.
            c_star = max(range(10), key=lambda i: out["action_probs"][i])
            act_pair[role] = c_star

            pos = mv._char_pos(rec, role) or (0.0, 0.0)
            cot = gtd.build_aligned_cot(env.level, role, pos, c_star, target_pos=out["waypoint"], still=out["still"])

            comm_id = gtd.draw_message(out, message_seed, t_cur, role)
            comm_prim = gtd.COMM_PRIMITIVES[comm_id]
            raw_header: str | None = None
            task_info: dict[str, Any] | None = None
            if comm_prim != "NONE":
                if comm_header_fn is not None:
                    raw_header, task_info = comm_header_fn(role, comm_id, rec, q, sidecar)
                elif comm_prim in ("ACK", "READY", "RELEASE"):
                    raw_header, task_info = gtd.reference_header(q, role, comm_prim, sidecar)

            # Heard by the partner in training, but a text message has to name its task.
            untasked += int(comm_prim in ("READY", "RELEASE", "ACK") and not raw_header
                            and not any((k["from"] == role) == (comm_prim == "RELEASE") for k in q.open.values()))

            tier: str | None = None
            proposed_msg: str | None = None
            if raw_header:
                wording = gtd.step_rng("text", message_seed, t_cur, role)
                tier = gtd.sample_msg_tier(wording)
                proposed_msg = gtd.format_tiered_message(raw_header, tier, wording)

            verdict = gtd.judge_message(
                role, proposed_msg, rec, q,
                conflict=conflict, sidecar=sidecar,
                steps_so_far=steps_rec, emit_step=off, task_info=task_info, gate_ways=getattr(env, "gate_ways", None),
            )

            final_msg: str | None = None
            final_tier: str | None = None
            final_prim = "NONE"
            if verdict.msg:
                q.send(role, verdict.msg, t_cur, about=task_info, at=pos)
            if verdict.silent or verdict.unlabelled:
                invalid_suppressed += 1
            elif verdict.msg:
                final_msg = verdict.msg
                final_tier = tier
                final_prim = comm_prim

            extra = q.view(role, t_cur)
            sample = gtd.build_sft_sample(
                sample_id=f"L{env.level:02d}/{episode}/dagger_r{cfg.round_idx}/{trigger.t:04d}/{role}/{t_cur:04d}",
                level=env.level,
                episode=episode,
                role=role,
                t=t_cur,
                seed=seed,
                global_image=g_path,
                ego_image=e_path,
                extra=extra,
                history=hist_by_role[role][-cfg.history_len:] if cfg.history_len > 0 else [],
                c_star=c_star,
                c_exec=c_star,
                cot=cot,
                msg=final_msg,
                msg_tier=final_tier,
                comm_primitive=final_prim,
                conflict=conflict,
                key=True,
                response=bool(extra),
                is_silent_negative=bool(verdict.silent),
                negative_type=verdict.silent,
                unlabelled_msg=verdict.msg if verdict.unlabelled else None,
                unlabelled_reason=verdict.unlabelled,
                mech_validated=True,
                source=f"stage2_dagger_r{cfg.round_idx}",
                extra_meta={
                    "aim_from": gtd.aim_of(pos, c_star, out["waypoint"], out["still"])[1],
                    **gtd.message_record(out, comm_id, message_seed),
                    "untold": gtd.untold(q, role, conflict),
                    "dagger_round": cfg.round_idx,
                    "trigger_type": trigger.trigger_type,
                    "rewind_from_t": trigger.t,
                    "rewind_to_t": rewind_to_t,
                    "recovery_offset": off,
                },
            )
            if final_msg:
                pending_validations.append((len(samples), role, final_msg, task_info, off))
            samples.append(sample)
            hist_by_role[role].append({
                "t": t_cur,
                "global_image": g_path,
                "ego_image": e_path,
                "image": g_path,
                "extra": extra,
                "action": sample["action"],
                "ccg10_id": c_star,
                "msg": verdict.msg,
                "cot": cot,
            })

        nxt = env.step(act_pair["fb"], act_pair["wg"])
        term = (nxt.get("mechanisms") or {}).get("terminal")
        if term == "death":
            teacher_outcome = "death"
            steps_rec.append(nxt)
            break
        if term == "success":
            teacher_outcome = "success"
            steps_rec.append(nxt)
            break
        after.append(nxt)
        cleared = cleared_nodes(env.level, nxt, cleared, start_devices)
        if dead_end.update(t_cur + 1, nxt.get("state"), nxt.get("mechanisms")) is not None:
            teacher_outcome = "softlock"
            break

    if teacher_outcome == "not_recovered":
        same = still[:len(after)]
        idle = ([rec for rec, _ in same], same[-1][1] if same else entry.cleared)
        reasons, judgement = judge_recovery(env.level, trigger, entry, after, cleared, cfg=cfg, sidecar=sidecar,
                                            dag_dist_fn=dag_dist_fn, idle=idle) if after else (["no_steps_left"], {})
        if not reasons:
            teacher_outcome = "recovered"
    else:
        reasons = [] if teacher_outcome == "success" else [teacher_outcome]

    # Post-hoc full-trajectory mech_validator check on every emitted message in the recovery segment
    for sample_idx, sender, msg_text, task_info, emit_off in pending_validations:
        vres = mv.validate_message(
            msg_text, sender, emit_off, steps_rec, sidecar,
            task_info=task_info, horizon=len(steps_rec) - emit_off, conflict=conflict,
        )
        if not vres.valid:
            # It was said and the partner heard it, so silence is no label here either.
            samples[sample_idx].update(msg=None, msg_tier=None, comm_primitive="NONE", unlabelled_msg=msg_text,
                                       unlabelled_reason=f"mech_invalid:{vres.reason}")
            invalid_suppressed += 1

    kept_samples = samples if teacher_outcome in USABLE_OUTCOMES else []
    for smp in kept_samples:
        smp["recovery_outcome"] = teacher_outcome
    return RecoverySegment(
        segment_id=seg_id,
        round_idx=cfg.round_idx,
        level=env.level,
        episode=episode,
        trigger=trigger,
        rewind_to_t=rewind_to_t,
        rewind_steps_actual=actual_rewind,
        teacher_steps=len(steps_rec),
        teacher_outcome=teacher_outcome,
        samples=kept_samples,
        invalid_msgs_suppressed=invalid_suppressed,
        untasked_signals=untasked,
        reject_reasons=reasons,
        judgement=judgement,
        cleared=cleared,
        queue=q,
        hist_by_role=hist_by_role,
    )


def run_dagger_episode(
    env: RingSnapshotEnv,
    vlm_fn: Callable[[str, dict[str, Any], sf.TaskQueue, int], tuple[int, str | None]],
    teacher_fn: Callable[[str, dict[str, Any], sf.TaskQueue, int], Any],
    *,
    episode: str,
    sidecar: dict[str, Any],
    frames_dir: Path,
    cfg: DaggerConfig,
    seed: int,
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
    comm_header_fn: Callable[[str, int, dict[str, Any], sf.TaskQueue, dict[str, Any]], tuple[str | None, dict[str, Any] | None]] | None = None,
    conflict: cs.ConflictConfig | None = None,
    step_limit: int | None = None,
) -> dict[str, Any]:
    """Run one VLM episode with a 20-step snapshot ring buffer and trigger-based teacher takeover.

    A teacher that looks at the live game (`teacher_fn.observe`) is shown every step the VLM plays, so that at a takeover
    it knows what it would know had it watched this episode from the start; the snapshots hold that memory too.
    `step_limit` is the end of the teacher's clock (its training horizon), for takeovers close to the end."""
    cfg.validate()
    gtd.assert_train_level(env.level)
    ring = SnapshotRingBuffer(env, capacity=cfg.ring_capacity)
    detector = FailureDetector(
        env.level,
        sidecar=sidecar,
        corridor_threshold_px=cfg.corridor_threshold_px,
        corridor_persist=cfg.corridor_persist,
        stall_steps=cfg.stall_steps,
        stall_eps_px=cfg.stall_eps_px,
        dag_dist_fn=dag_dist_fn, corridor_off=corridor_reference(env.level, conflict) is not None,
        private_delay={r: conflict.effective_private_delay(r) for r in ("fb", "wg")} if conflict is not None else None,
    )
    q = sf.TaskQueue(level=env.level)
    hist_by_role: dict[str, list[dict[str, Any]]] = {"fb": [], "wg": []}
    segments: list[RecoverySegment] = []
    outcome = "timeout"
    observe = getattr(teacher_fn, "observe", None)
    start_devices = device_states(env.get_step_record())
    cleared: frozenset[str] = frozenset()
    max_steps = cfg.max_vlm_steps or step_limit or gtd.DEFAULT_MAX_STEPS
    if step_limit is not None:
        max_steps = min(max_steps, step_limit)

    t = 0
    while t < max_steps:
        q.deliver(t)
        rec = env.get_step_record()
        cleared = cleared_nodes(env.level, rec, cleared, start_devices)
        if observe is not None:
            for role in ("fb", "wg"):
                observe(role, rec, q, t)
        ring.push(t, q, hist_by_role, rec, cleared)

        actions: dict[str, int] = {}
        emitted: dict[str, str | None] = {}
        for role in ("fb", "wg"):
            g_bytes, e_bytes = env.capture_dual_frames(role)
            g_path, e_path = gtd._save_dual_frames(frames_dir / "vlm", episode, role, t, g_bytes, e_bytes)
            aid, msg = vlm_fn(role, rec, q, t)
            actions[role] = int(aid)
            emitted[role] = msg
            if msg:
                q.send(role, msg, t, at=mv._char_pos(rec, role))
            hist_by_role[role].append({
                "t": t,
                "global_image": g_path,
                "ego_image": e_path,
                "image": g_path,
                "extra": q.view(role, t),
                "action": ccg10.ccg10_string(int(aid)),
                "ccg10_id": int(aid),
                "msg": msg,
                "cot": getattr(vlm_fn, "last_cot", {}).get(role),
            })

        nxt = env.step(actions["fb"], actions["wg"])
        term = (nxt.get("mechanisms") or {}).get("terminal")
        if term == "success":
            outcome = "success"
            break

        trig = detector.update(t + 1, nxt, emitted)
        if trig is not None:
            seg = run_teacher_takeover(
                env, ring, teacher_fn, trig,
                cfg=cfg, episode=episode, sidecar=sidecar,
                frames_dir=frames_dir / "recovery", seed=seed + len(segments) * 1009,
                comm_header_fn=comm_header_fn, conflict=gtd.conflict_meta(conflict) if conflict is not None else None,
                start_devices=start_devices, step_limit=step_limit, dag_dist_fn=dag_dist_fn,
            )
            if seg is not None:
                segments.append(seg)
                if seg.teacher_outcome in ("success", "death", "softlock"):    # over, and it was not the VLM that ended it
                    outcome = trig.trigger_type
                    break
                # Go on from the teacher's last state. The ring still holds the abandoned branch: a later trigger must
                # not rewind into it. t never goes back, so that ids and frame names stay unique.
                ring.clear()
                q, hist_by_role, cleared = seg.queue, seg.hist_by_role, seg.cleared
                t = max(t, seg.rewind_to_t + seg.teacher_steps - 1)
            if len(segments) >= cfg.max_rewinds_per_ep or trig.trigger_type in ("pool_death", "softlock"):
                outcome = trig.trigger_type
                break
            detector.reset()
        t += 1

    all_recovery = [s for seg in segments for s in seg.samples]
    return {
        "episode": episode,
        "level": env.level,
        "round_idx": cfg.round_idx,
        "vlm_outcome": outcome,
        "corridor_off": corridor_reference(env.level, conflict),
        "num_triggers": len(segments),
        "triggers": [asdict(seg.trigger) for seg in segments],
        "recovery_samples": all_recovery,
        "segments": segments,
    }


# ------------------------------------------------------------------ shard merging

def merge_recovery_shards(
    base_jsonl: Path,
    recovery_shards: Sequence[Path],
    out_jsonl: Path,
    *,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Merge Stage 2 DAgger recovery shards into the Stage 1 SFT dataset with strict holdout check."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    base_count = 0
    recovery_count = 0
    dup_skipped = 0
    levels_seen: set[int] = set()
    sources: dict[str, int] = {}

    def _emit(row: dict[str, Any], fh, is_recovery: bool) -> bool:
        nonlocal base_count, recovery_count, dup_skipped
        gtd.assert_train_level(int(row["level"]))
        rid = str(row.get("id") or "")
        if deduplicate and rid and rid in seen_ids:
            dup_skipped += 1
            return False
        if rid:
            seen_ids.add(rid)
        if str(row.get("source")).startswith("stage2_dagger") and row.get("recovery_outcome") not in USABLE_OUTCOMES:
            raise ValueError(f"{rid}: not marked as part of a recovery; shards from before the recovery standard cannot be used")
        ok, reason = gtd.verify_cot_ccg10_alignment(row["cot"], int(row["ccg10_id"]), row["action"])
        if not ok:
            raise ValueError(f"cannot merge unaligned sample {rid}: {reason}")
        levels_seen.add(int(row["level"]))
        src = str(row.get("source", "unknown"))
        sources[src] = sources.get(src, 0) + 1
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if is_recovery:
            recovery_count += 1
        else:
            base_count += 1
        return True

    with out_jsonl.open("w", encoding="utf-8") as out_f:
        if base_jsonl.exists():
            for line in base_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    _emit(json.loads(line), out_f, is_recovery=False)
        for shard in recovery_shards:
            if not shard.exists():
                continue
            for line in shard.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    _emit(json.loads(line), out_f, is_recovery=True)

    summary = {
        "out_jsonl": str(out_jsonl),
        "base_samples": base_count,
        "recovery_samples": recovery_count,
        "total_samples": base_count + recovery_count,
        "duplicates_skipped": dup_skipped,
        "levels": sorted(levels_seen),
        "holdout_touched": 0,
        "sources": sources,
    }
    (out_jsonl.parent / f"{out_jsonl.stem}_merge_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def collect_recoveries(
    cfg: DaggerConfig,
    make_teacher: "gtd.TeacherFactory",
    make_vlm: Callable[[Any, int], Callable[..., tuple[int, str | None]]],
    *,
    pages: int = 8,
    max_episodes: int = 2000,
    headless: bool = True,
    record_only: bool = False,
) -> dict[str, Any]:
    """Let the VLM play training levels in the real game and collect the teacher's recoveries from its failures.

    `make_vlm(env, seed)` gives the `vlm_fn` of one episode. Conflict scenarios and start jitter are drawn as in Stage 1.
    Writes `dagger_r<round>.jsonl` (appended after every episode), `episodes.jsonl` and `summary.json`; stops at
    `cfg.target_recovery_steps` recovery steps or after `max_episodes`.
    `record_only`: in place of pictures and rows, `records/<episode>.json.xz` for `render_records.py` (tape.py). The VLM still gets its pictures.
    """
    import batch_rollout as br
    import live_env

    cfg.validate()
    out = ROOT / cfg.output_dir
    shard, log = out / f"dagger_r{cfg.round_idx}.jsonl", out / "episodes.jsonl"
    if shard.exists() or log.exists():
        raise SystemExit(f"{out} already holds a DAgger run; choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({**asdict(cfg), "record_only": tape.VERSION} if record_only else asdict(cfg), indent=1), encoding="utf-8")
    scenario = gtd.DataGenConfig(levels=cfg.levels)
    unusable = bool(getattr(make_teacher, "not_for_training", False))
    horizon = getattr(make_teacher, "horizon", None)
    rows: list[dict[str, Any]] = []

    def jobs():
        for n in range(max_episodes):
            lv = cfg.levels[n % len(cfg.levels)]
            yield {"episode": f"L{lv:02d}_r{cfg.round_idx}_s{cfg.seed}_{n:06d}", "level": lv, "n": n}

    def play(i: int, job: dict[str, Any]) -> dict[str, Any]:
        lv = job["level"]
        rng = random.Random(f"dagger{cfg.round_idx}/{cfg.seed}/{job['n']}")
        conflict = gtd.sample_conflict_config(lv, scenario, rng)
        jitter = tuple(rng.uniform(-scenario.jitter_px, scenario.jitter_px) for _ in range(2))
        look = gtd.look_of(f"dagger{cfg.round_idx}/{cfg.seed}", job["n"])
        env = pool.open(i, lv, br.level_seed(lv), conflict=conflict, jitter_px=jitter, look=look)
        seed = gtd.draw_scenario_seed(rng)
        vlm = make_vlm(env, seed)                          # draws for itself
        if record_only:
            env = tape.TapeEnv(env)
        teacher_fn, header_fn = make_teacher(env, conflict)
        res = run_dagger_episode(
            env, vlm, teacher_fn, episode=job["episode"], sidecar=se.load_sidecar(lv),
            frames_dir=out / "frames" / job["episode"], cfg=cfg, seed=seed, comm_header_fn=header_fn, conflict=conflict,
            step_limit=horizon(lv) if horizon else None)
        if unusable:
            gtd.mark_not_for_training(res["recovery_samples"])
        if record_only and res["recovery_samples"]:
            res["record_bytes"] = tape.write_record(
                out / "records" / f"{job['episode']}{tape.SUFFIX}", env, res["recovery_samples"], out / "frames" / job["episode"],
                kind="dagger", episode=job["episode"], browser=pool.version(i), weights=gtd.weights_of(make_teacher, lv),
                start=tape.start_of(lv, br.level_seed(lv), conflict, jitter, look), main_rows=len(res["recovery_samples"]), twins=[])
        return res

    def on_result(job: dict[str, Any], res: dict[str, Any]) -> bool:
        used = [s for s in res["segments"] if s.samples]
        rows.append({
            "episode": res["episode"], "level": res["level"], "vlm_outcome": res["vlm_outcome"], "corridor_off": res["corridor_off"],
            "triggers": [t["trigger_type"] for t in res["triggers"]],
            "teacher_outcomes": [s.teacher_outcome for s in res["segments"]],
            "segments": [{"trigger": s.trigger.trigger_type, "role": s.trigger.role, "t": s.trigger.t, "rewind_to": s.rewind_to_t,
                          "teacher_steps": s.teacher_steps, "outcome": s.teacher_outcome, "reasons": s.reject_reasons,
                          "untasked_signals": s.untasked_signals,
                          **s.judgement} for s in res["segments"]],
            "recovery_steps": sum(s.teacher_steps for s in used), "samples": len(res["recovery_samples"]),
            **({"record_bytes": res.get("record_bytes", 0)} if record_only else {}),
        })
        if not record_only:
            with shard.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in res["recovery_samples"])
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        steps = sum(r["recovery_steps"] for r in rows)
        print(f"{job['episode']} {res['vlm_outcome']} {rows[-1]['triggers']} | {steps}/{cfg.target_recovery_steps} recovery steps",
              flush=True)
        return steps >= cfg.target_recovery_steps

    with live_env.LivePool(pages, headless=headless) as pool:
        failed = pool.run(jobs(), play, on_result)

    def count(xs) -> dict[str, int]:
        d: dict[str, int] = {}
        for x in xs:
            d[x] = d.get(x, 0) + 1
        return d

    segs = [s for r in rows for s in r["segments"]]
    good = [s for s in segs if s["outcome"] in USABLE_OUTCOMES]
    summary = {
        "round": cfg.round_idx,
        "not_for_training": unusable,
        "episodes_without_corridor_trigger": count(r["corridor_off"] for r in rows if r["corridor_off"]),
        "takeovers": len(segs),
        "accepted": len(good),
        "acceptance_rate": round(len(good) / len(segs), 4) if segs else None,
        "rejected": count(s["reasons"][0] for s in segs if s not in good),
        # The teacher's READY / RELEASE / ACK without a task, which its partner heard in training and cannot hear here. These
        # rejections may be due to that; the others are not.
        "rejected_with_lost_signals": count(s["reasons"][0] for s in segs if s not in good and s["untasked_signals"]),
        "takeovers_with_lost_signals": sum(s["untasked_signals"] > 0 for s in segs),
        "all_reject_reasons": count(x for s in segs for x in s["reasons"]),
        "outcomes_by_trigger": {k: count(s["outcome"] for s in segs if s["trigger"] == k)
                                for k in sorted({s["trigger"] for s in segs})},
        "teachers": getattr(make_teacher, "manifest", None),
        "episodes": len(rows),
        "failed_loads": failed,
        "vlm_outcomes": count(r["vlm_outcome"] for r in rows),
        "triggers": count(t for r in rows for t in r["triggers"]),
        "teacher_outcomes": count(t for r in rows for t in r["teacher_outcomes"]),
        "recovery_steps": sum(r["recovery_steps"] for r in rows),
        "target_recovery_steps": cfg.target_recovery_steps,
        "samples": sum(r["samples"] for r in rows),
        "levels": sorted({r["level"] for r in rows}),
        "holdout_touched": 0,
        "shard": str(shard),
        "config": asdict(cfg),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, choices=(1, 2), default=1)
    ap.add_argument("--levels", type=int, nargs="*", default=list(cs.TRAIN_LEVELS))
    ap.add_argument("--target-steps", type=int, default=20_000)
    ap.add_argument("--rewind-steps", type=int, default=DEFAULT_REWIND_STEPS)
    ap.add_argument("--recovery-steps", type=int, default=DEFAULT_RECOVERY_STEPS)
    ap.add_argument("--max-vlm-steps", type=int, help="step cap of an episode; by default, and at most, what the teacher was trained with")
    ap.add_argument("--min-progress-tiles", type=float, default=DEFAULT_MIN_PROGRESS_TILES,
                    help="tiles a character must get closer to its subgoal if no DAG node was completed")
    ap.add_argument("--stall-steps", type=int, default=DEFAULT_STALL_STEPS)
    ap.add_argument("--corridor-thresh", type=float, default=DEFAULT_CORRIDOR_THRESH_PX)
    ap.add_argument("--base-jsonl", type=Path, help="existing SFT jsonl for shard merge")
    ap.add_argument("--merge-shards", type=Path, nargs="*", help="recovery shard jsonls to merge")
    ap.add_argument("--out", type=Path, default=Path("results/sft/v3_dagger_r1"))
    ap.add_argument("--teacher-ckpt", type=Path, help=gtd.TEACHER_HELP)
    ap.add_argument("--partial-teachers", action="store_true", help=gtd.PARTIAL_HELP)
    ap.add_argument("--trial-teachers", action="store_true", help=gtd.TRIAL_HELP)
    ap.add_argument("--device", default="cpu", help="device of the teacher network")
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1", help="server of the VLM being corrected")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--hist-actions", choices=["full", "none"], default=pc.V31["hist_actions"],
                    help="past actions in the VLM's context; as in its SFT data")
    ap.add_argument("--prompt-style", choices=["full", "compact", "v3"], default=pc.V31["prompt_style"], help="as in its SFT data")
    pc.add_unchecked_flag(ap)
    ap.add_argument("--pages", type=int, default=8)
    ap.add_argument("--max-episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record-only", action="store_true", help="keep records in place of pictures and rows; see gen_teacher_data.py")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg = DaggerConfig(
        round_idx=a.round,
        levels=tuple(a.levels),
        target_recovery_steps=a.target_steps,
        max_vlm_steps=a.max_vlm_steps,
        rewind_steps=a.rewind_steps,
        recovery_steps=a.recovery_steps,
        stall_steps=a.stall_steps,
        corridor_threshold_px=a.corridor_thresh,
        min_progress_tiles=a.min_progress_tiles,
        seed=a.seed,
        output_dir=str(a.out),
    )
    cfg.validate()
    if a.base_jsonl and a.merge_shards:
        summary = merge_recovery_shards(a.base_jsonl, a.merge_shards, a.out / f"merged_r{cfg.round_idx}.jsonl")
        print(json.dumps(summary, indent=2))
        return 0
    if a.dry_run:
        print(json.dumps({"status": "ok", "dry_run": True, "config": asdict(cfg)}, indent=2))
        return 0
    if not a.teacher_ckpt:
        raise SystemExit("--teacher-ckpt is required unless --dry-run or --merge-shards is used")
    import eval_sema as es
    import live_env

    pc.check_server(a.base_url, pc.contract(a.prompt_style, a.hist_actions, 1, "dual"), unchecked=a.unchecked_prompt)
    http = threading.local()                               # one HTTP session per page thread

    def make_vlm(env: Any, seed: int):
        if not hasattr(http, "policy"):
            http.policy = es.HttpPolicy(a.base_url, a.model, a.temperature, a.max_tokens, action_space="ccg10")
        return live_env.VLMPolicy(env, http.policy, seed=seed, hist_actions=a.hist_actions == "full",
                                  prompt_style=a.prompt_style)

    make_teacher = gtd.load_teacher(a.teacher_ckpt, device=a.device, max_steps=cfg.max_vlm_steps or gtd.DEFAULT_MAX_STEPS,
                                    levels=cfg.levels, allow_partial=a.partial_teachers, trial=a.trial_teachers)
    summary = collect_recoveries(cfg, make_teacher, make_vlm, pages=a.pages, max_episodes=a.max_episodes, record_only=a.record_only)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
