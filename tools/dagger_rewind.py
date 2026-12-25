"""SEMA v3.1 Stage 2 Closed-Loop Snapshot-Rewind Teacher-Takeover DAgger (docs/ARCHITECTURE_V3.md §5.4).

Eliminates behavior-cloning covariate shift (OOD pool deaths, softlocks, corridor drift, and silent stalls)
across 2 closed-loop rounds (15k-25k recovery steps/round, 30k-50k total) strictly on the 24 training levels:

  1. Maintains a 20-step `snapshot.js` ring buffer during VLM rollouts (synced with `TaskQueue` and
     `[Global_t, Ego_t]` history window).
  2. Monitors 4 failure triggers every step:
       - `pool_death`: either character enters `dying` / `dead`.
       - `softlock`: `tools/softlock.py` sidecar dead-end rule fires.
       - `dag_corridor_deviation`: distance to active DAG waypoint (`dag_pbrs.py` / skeleton) > threshold
         for `corridor_persist` consecutive steps.
       - `stall_no_help`: character displacement < `stall_eps_px` for > `stall_steps` (default 25) steps
         without emitting a help request (`NEED` / `HOLD` / `DO`) and not at exit door.
  3. On trigger at step `t`:
       - Restores `snap_{t - rewind_steps}` (default `rewind_steps = 12`, configurable in `[10, 15]`).
       - Hands control to frozen native `CCG-10` privileged teacher for `recovery_steps` (`25..35`, default 30).
       - Captures uniform `[Global_t, Ego_t]` frames + 100%-aligned CoT (`0% go:?`) + `CCG-10` labels +
         anti-hallucination-checked `L0-L3` messages.
       - Validates all emitted messages via `tools/mech_validator.py`.
       - Keeps the segment only if the teacher wins the level, or if it "recovered": nobody died and no softlock, the problem
         that triggered the takeover is gone (`trigger_resolved`), and the pair is further than at the snapshot
         (`SnapshotProgress`). Everything else is counted by reason and leaves no samples.
  4. Merges validated recovery shards into the SFT training dataset with strict holdout-level protection.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import softlock as sl  # noqa: E402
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
DEFAULT_CORRIDOR_THRESH_PX: float = 256.0
DEFAULT_CORRIDOR_PERSIST: int = 5
DEFAULT_MIN_PROGRESS_TILES: float = 6.0
DEFAULT_PROGRESS_SETTLE: int = 5
MAX_DAGGER_ROUNDS: int = 2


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
    max_vlm_steps: int = 300
    ring_capacity: int = DEFAULT_RING_CAPACITY
    rewind_steps: int = DEFAULT_REWIND_STEPS
    recovery_steps: int = DEFAULT_RECOVERY_STEPS
    corridor_threshold_px: float = DEFAULT_CORRIDOR_THRESH_PX
    corridor_persist: int = DEFAULT_CORRIDOR_PERSIST
    stall_steps: int = DEFAULT_STALL_STEPS
    stall_eps_px: float = DEFAULT_STALL_EPS_PX
    max_rewinds_per_ep: int = 2
    # A takeover without a new mechanism step has to bring the two characters this much closer to their subgoals (tiles of
    # path, both together), held over the last `progress_settle` states. tools/measure_recovery_progress.py says why 6.
    min_progress_tiles: float = DEFAULT_MIN_PROGRESS_TILES
    progress_settle: int = DEFAULT_PROGRESS_SETTLE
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
        if self.min_progress_tiles <= 0 or not (1 <= self.progress_settle <= self.recovery_steps):
            raise ValueError("min_progress_tiles must be > 0 and progress_settle in [1, recovery_steps]")
        if self.ring_capacity < self.rewind_steps + 1:
            raise ValueError("ring_capacity must be >= rewind_steps + 1")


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
    cleared: frozenset[str] = frozenset()      # DAG nodes done since the start of the episode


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


def _skeleton_waypoints(level: int) -> dict[str, list[tuple[float, float]]]:
    """Load keystroke-free DAG skeleton node positions for corridor checking (24 train levels only)."""
    gtd.assert_train_level(level)
    skel_path = ROOT / "configs" / "skeletons" / f"level_{int(level):02d}.json"
    if not skel_path.exists():
        return {"fb": [], "wg": []}
    data = json.loads(skel_path.read_text(encoding="utf-8"))
    pts: dict[str, list[tuple[float, float]]] = {"fb": [], "wg": []}
    for node in data.get("nodes", ()):
        mpos = node.get("median_pos_at_event") or {}
        for r in ("fb", "wg"):
            xy = mpos.get(r)
            if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                pts[r].append((float(xy[0]), float(xy[1])))
    return pts


def _corridor_distance(
    level: int,
    role: str,
    step_rec: dict[str, Any],
    skel_pts: dict[str, list[tuple[float, float]]],
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
    dag_pbrs_obj: dp.DAGPBRS | None = None,
) -> float | None:
    if dag_dist_fn is not None:
        d = dag_dist_fn(level, role, step_rec)
        if d is not None:
            return float(d)
    pos = mv._char_pos(step_rec, role)
    if pos is None:
        return None
    # Direct integration with Stage 0.5 `tools/dag_pbrs.py`: compute distance to nearest skeleton waypoint
    # and active DAG subgoal (in px).
    mech = step_rec.get("mechanisms") or {}
    if mech:
        try:
            dag = dag_pbrs_obj if dag_pbrs_obj is not None else dp.get_dag_pbrs(level)
            dstate = dp.DAGState.from_mechanisms(level, mech, allow_holdout=False)
            sg = dag.role_subgoal(role, dstate)
            d_goal_px = float(dag.d_dag(role, pos, sg.target_xy, opened=dstate.groups_on)) * float(cs.TILE_PX)
            pts = skel_pts.get(role) or []
            if pts:
                d_skel_px = min(math.hypot(pos[0] - px, pos[1] - py) for px, py in pts)
                return min(d_goal_px, d_skel_px)
            return d_goal_px
        except Exception:
            pass
    pts = skel_pts.get(role) or []
    if not pts:
        return None
    return min(math.hypot(pos[0] - px, pos[1] - py) for px, py in pts)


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
        self.skel_pts = _skeleton_waypoints(self.level)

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
            chars = mech.get("chars") or {}
            who = next((r for r in ("fb", "wg") if (chars.get(r) or {}).get("dying") or (chars.get(r) or {}).get("dead")), None)
            return FailureTrigger("pool_death", t, who, {"source": "mech_terminal"})
        chars = mech.get("chars") or {}
        for r in ("fb", "wg"):
            c = chars.get(r) or {}
            if c.get("dying") or c.get("dead"):
                return FailureTrigger("pool_death", t, r, {"source": "char_dying"})
        gs = state.get("game_state") or {}
        for r, key in (("fb", "player"), ("wg", "watergirl")):
            if (gs.get(key) or {}).get("alive") is False:
                return FailureTrigger("pool_death", t, r, {"source": "state_alive_false"})

        # 2. Softlock via tools/softlock.py
        sfired = self.softlock.update(t, state, mech)
        if sfired is not None:
            return FailureTrigger("softlock", t, sfired.get("role"), dict(sfired))

        # 3. DAG corridor deviation > threshold
        for r in ("fb", "wg"):
            dist = _corridor_distance(self.level, r, step_rec, self.skel_pts, self.dag_dist_fn)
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
            if anc is None or math.hypot(pos[0] - anc[0], pos[1] - anc[1]) >= self.stall_eps_px:
                self._anchor_pos[r] = pos
                self._stall_run[r] = 0
                self._help_sent_since_move[r] = False
            else:
                self._stall_run[r] += 1
                if self._stall_run[r] > self.stall_steps and not self._help_sent_since_move[r]:
                    return FailureTrigger(
                        "stall_no_help", t, r,
                        {"stalled_steps": self._stall_run[r], "pos": [round(pos[0], 1), round(pos[1], 1)]},
                    )
        return None


# ------------------------------------------------------------------ was it a recovery?

def start_devices_of(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The devices of the first state of an episode; doors and platforms count as moved relative to these."""
    return {d["id"]: d for d in (rec.get("mechanisms") or {}).get("devices") or () if "id" in d}


def cleared_nodes(level: int, rec: dict[str, Any], before: frozenset[str], start: dict[str, dict[str, Any]]) -> frozenset[str]:
    """DAG nodes done so far, `before` included."""
    return dp.DAGState.from_mechanisms(level, rec.get("mechanisms") or {}, prev_cleared=before, start_devices=start).cleared_nodes


class SnapshotProgress:
    """How far the pair got since a snapshot: new mechanism nodes, and path to the subgoals it had there.

    Subgoals and open gates are those of the snapshot, so that only walking changes the distance. Both characters count
    together: one that comes closer while the other is led away is no progress. Only states with the feet on something
    count, from the first one on: the path of a character in the air is a guess. Exit nodes are not mechanism steps
    (walking to the door shows in the distance).

    `idle` is the same for the pair standing still from the snapshot on: a door that was already opening, a fall, or a ride
    on a platform is not what the teacher did, and is taken off.
    """

    def __init__(self, level: int, rec: dict[str, Any], cleared: frozenset[str], start: dict[str, dict[str, Any]]):
        self.level, self.start = int(level), start
        self.dag = dp.get_dag_pbrs(self.level)
        state = dp.DAGState.from_mechanisms(self.level, rec.get("mechanisms") or {}, prev_cleared=cleared, start_devices=start)
        self.before = self.cleared = state.cleared_nodes
        self.opened = state.groups_on
        self.goals = {r: self.dag.role_subgoal(r, state) for r in ("fb", "wg")}
        self.idle: SnapshotProgress | None = None
        self.distances: dict[str, list[float]] = {"fb": [], "wg": []}
        self._look(rec)

    def _look(self, rec: dict[str, Any]) -> None:
        for r, ds in self.distances.items():
            pos = mv._char_pos(rec, r)
            if pos and rec["mechanisms"]["chars"][r].get("grounded"):
                ds.append(self.dag.d_dag(r, pos, self.goals[r].target_xy, opened=self.opened))

    def update(self, rec: dict[str, Any]) -> None:
        self.cleared = cleared_nodes(self.level, rec, self.cleared, self.start)
        self._look(rec)

    @property
    def new_nodes(self) -> list[str]:
        kinds = self.dag.skeleton.nodes_by_id
        return sorted(n for n in self.cleared - self.before - (self.idle.cleared if self.idle else frozenset())
                      if n in kinds and kinds[n].kind != "exit")

    def gain(self, settle: int) -> float:
        """Tiles by which the path got shorter. The worst of the last `settle` states counts: it has to last."""
        mine = sum(ds[0] - max(ds[1:][-settle:], default=ds[0]) for ds in self.distances.values() if ds)
        return mine - max(0.0, self.idle.gain(settle) if self.idle else 0.0)


def idle_progress(env: Any, make: Callable[[], SnapshotProgress], steps: int) -> SnapshotProgress:
    """What happens from the current state on if both stand still for a takeover. Leaves the game at the end of that."""
    prog = make()
    for _ in range(steps):
        nxt = env.step(0, 0)
        if nxt["mechanisms"].get("terminal"):
            break
        prog.update(nxt)
    return prog


def _alive(rec: dict[str, Any], role: str) -> bool:
    c = ((rec.get("mechanisms") or {}).get("chars") or {}).get(role) or {}
    return bool(c) and not (c.get("dying") or c.get("dead"))


def trigger_resolved(
    trigger: FailureTrigger,
    states: Sequence[dict[str, Any]],
    first_t: int,
    *,
    cfg: DaggerConfig,
    level: int,
    sidecar: dict[str, Any],
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Is what triggered the takeover gone at its end? `states[i]` is the state at step `first_t + i`."""
    last = states[-1]
    roles = (trigger.role,) if trigger.role in ("fb", "wg") else ("fb", "wg")
    kind = trigger.trigger_type
    if kind == "pool_death":
        # Alive beyond the moment of the death, with the feet on something since then: not just still in the air above the pool.
        late = [s for i, s in enumerate(states) if first_t + i >= trigger.t]
        landed = {r: any(s["mechanisms"]["chars"][r].get("grounded") for s in late if _alive(s, r)) for r in roles}
        alive = all(_alive(last, r) for r in ("fb", "wg"))
        return bool(late) and alive and all(landed.values()), {"steps_past_death": len(late), "landed": landed}
    if kind == "softlock":
        groups = (last.get("mechanisms") or {}).get("groups")
        still = [r["id"] for r in sidecar.get("softlocks") or () if sl.holds(r, last.get("state"), groups)]
        return not still, {"still_in": still}
    if kind == "dag_corridor_deviation":
        pts = _skeleton_waypoints(level)
        d = {r: _corridor_distance(level, r, last, pts, dag_dist_fn) for r in roles}
        return all(x is not None and x <= cfg.corridor_threshold_px for x in d.values()), {"distance_px": d}
    if kind == "stall_no_help":
        moved = {}
        for r in roles:
            pos, at = mv._char_pos(last, r), trigger.detail.get("pos")
            moved[r] = round(math.hypot(pos[0] - at[0], pos[1] - at[1]), 1) if pos and at else 0.0
        return all(m >= cfg.stall_eps_px for m in moved.values()), {"moved_px": moved}
    raise ValueError(f"unknown trigger {kind!r}")


# ------------------------------------------------------------------ snapshot-rewind teacher takeover

KEPT_OUTCOMES = ("recovered", "success")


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
    # "success" (the teacher won the level), "recovered"; without samples: "death", "softlock", "rejected"
    teacher_outcome: str
    samples: list[dict[str, Any]]
    invalid_msgs_suppressed: int
    reject_reasons: list[str] = field(default_factory=list)    # "death", "softlock", "trigger_not_resolved", "no_progress"
    checks: dict[str, Any] = field(default_factory=dict)       # what the decision rests on
    cleared: frozenset[str] = frozenset()                      # DAG nodes done when the teacher stopped
    # What the episode continues with: the game is in the state the teacher left, not the one the VLM failed in.
    queue: sf.TaskQueue = field(default_factory=sf.TaskQueue, repr=False)
    hist_by_role: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {"fb": [], "wg": []}, repr=False)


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
    dag_dist_fn: Callable[[int, str, dict[str, Any]], float | None] | None = None,
) -> RecoverySegment | None:
    """Restore `snap_{t - rewind_steps}`, run native CCG-10 privileged teacher for `recovery_steps`,
    validate with `mech_validator.py`, and return the segment. It has samples only if it counts as a recovery."""
    gtd.assert_train_level(env.level)
    if not ring.entries:
        return None
    latest_t = ring.entries[-1].t
    # Target snapshot is `snap_{trigger.t - cfg.rewind_steps}`.
    ring_steps_ago = max(0, cfg.rewind_steps - max(0, trigger.t - latest_t))
    entry = ring.restore(ring_steps_ago)
    if entry is None:
        return None

    rng = random.Random(seed + trigger.t * 97)
    q = gtd._task_queue_restore(entry.queue_snap)
    hist_by_role = {r: [dict(h) for h in hs] for r, hs in entry.hist_by_role.items()}
    rewind_to_t = entry.t
    actual_rewind = max(0, trigger.t - rewind_to_t)
    seg_id = f"r{cfg.round_idx}_L{env.level:02d}_{episode}_t{trigger.t:04d}_{trigger.trigger_type}"

    steps_rec: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    pending_validations: list[tuple[int, str, str, dict[str, Any] | None, int]] = []
    invalid_suppressed = 0
    ended: str | None = None                               # what stopped the teacher before `recovery_steps`

    def new_progress() -> SnapshotProgress:
        return SnapshotProgress(env.level, entry.step_rec, entry.cleared, start_devices or {})

    progress = new_progress()
    progress.idle = idle_progress(env, new_progress, cfg.recovery_steps)
    if ring.restore(ring_steps_ago) is not entry:
        raise RuntimeError("the snapshot is gone after the idle run")
    lock = sl.SoftlockWatch(list(sidecar.get("softlocks") or []))
    lock.update(rewind_to_t, entry.step_rec.get("state"), entry.step_rec.get("mechanisms"))
    states = [entry.step_rec]                              # one more than steps_rec unless the level ended

    for off in range(cfg.recovery_steps):
        t_cur = rewind_to_t + off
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
            wp, _ = gtd.resolve_dag_waypoint(env.level, role, rec)
            cot = gtd.build_aligned_cot(env.level, role, pos, c_star, target_pos=wp)

            comm_id = out["comm_id"]
            comm_prim = gtd.COMM_PRIMITIVES[comm_id] if 0 <= comm_id < len(gtd.COMM_PRIMITIVES) else "NONE"
            raw_header: str | None = None
            task_info: dict[str, Any] | None = None
            if comm_prim != "NONE":
                if comm_header_fn is not None:
                    raw_header, task_info = comm_header_fn(role, comm_id, rec, q, sidecar)
                elif comm_prim in ("ACK", "READY", "RELEASE") and q.open:
                    ref_id = q.task_to_ack(role) if comm_prim == "ACK" else max(q.open)
                    raw_header = gtd.build_comm_header(comm_prim, task_ref=ref_id)
                    task_info = {"open": True, "group": q.open[ref_id].get("group"), "from": q.open[ref_id]["from"]} if raw_header else None

            tier: str | None = None
            proposed_msg: str | None = None
            if raw_header:
                tier = gtd.sample_msg_tier(rng)
                proposed_msg = gtd.format_tiered_message(raw_header, tier, rng)

            suppress, neg_type = gtd.should_suppress_message(
                role, proposed_msg, rec,
                open_tasks=q.open, sidecar=sidecar,
                steps_so_far=steps_rec, emit_step=off, task_info=task_info,
            )

            final_msg: str | None = None
            final_tier: str | None = None
            final_prim = "NONE"
            is_silent_neg = False
            if suppress:
                is_silent_neg = True
                invalid_suppressed += 1
            elif proposed_msg:
                final_msg = proposed_msg
                final_tier = tier
                final_prim = comm_prim
                q.send(role, final_msg, t_cur)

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
                is_silent_negative=is_silent_neg,
                negative_type=neg_type,
                mech_validated=True,
                source=f"stage2_dagger_r{cfg.round_idx}",
                extra_meta={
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
                "msg": final_msg,
                "cot": cot,
            })

        nxt = env.step(act_pair["fb"], act_pair["wg"])
        states.append(nxt)
        progress.update(nxt)
        term = (nxt.get("mechanisms") or {}).get("terminal")
        if term in ("death", "success"):
            ended = term
        elif not (_alive(nxt, "fb") and _alive(nxt, "wg")):
            ended = "death"
        elif lock.update(t_cur + 1, nxt.get("state"), nxt.get("mechanisms")):
            ended = "softlock"
        if ended:
            steps_rec.append(nxt)
            break

    # Post-hoc full-trajectory mech_validator check on every emitted message in the recovery segment
    for sample_idx, sender, msg_text, task_info, emit_off in pending_validations:
        vres = mv.validate_message(
            msg_text, sender, emit_off, steps_rec, sidecar,
            task_info=task_info, horizon=len(steps_rec) - emit_off,
        )
        if not vres.valid:
            # Strip invalid message -> turn into verified silent negative
            samples[sample_idx]["msg"] = None
            samples[sample_idx]["msg_tier"] = None
            samples[sample_idx]["comm_primitive"] = "NONE"
            samples[sample_idx]["is_silent_negative"] = True
            samples[sample_idx]["negative_type"] = f"mech_invalid:{vres.reason}"
            invalid_suppressed += 1

    resolved, detail = trigger_resolved(trigger, states, rewind_to_t, cfg=cfg, level=env.level, sidecar=sidecar,
                                        dag_dist_fn=dag_dist_fn)
    gain = progress.gain(cfg.progress_settle)
    checks = {"trigger_resolved": resolved, "trigger_detail": detail, "new_nodes": progress.new_nodes,
              "path_gain_tiles": round(gain, 2), "idle_gain_tiles": round(progress.idle.gain(cfg.progress_settle), 2)}
    reasons: list[str] = []
    if ended in ("death", "softlock"):
        reasons = [ended]
    elif ended is None:
        reasons += [] if resolved else ["trigger_not_resolved"]
        reasons += [] if progress.new_nodes or gain >= cfg.min_progress_tiles else ["no_progress"]
    teacher_outcome = ended or ("rejected" if reasons else "recovered")
    kept_samples = samples if teacher_outcome in KEPT_OUTCOMES else []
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
        reject_reasons=reasons,
        checks=checks,
        cleared=progress.cleared,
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
) -> dict[str, Any]:
    """Run one VLM episode with a 20-step snapshot ring buffer and trigger-based teacher takeover."""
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
        dag_dist_fn=dag_dist_fn,
        private_delay={r: conflict.effective_private_delay(r) for r in ("fb", "wg")} if conflict is not None else None,
    )
    q = sf.TaskQueue()
    hist_by_role: dict[str, list[dict[str, Any]]] = {"fb": [], "wg": []}
    segments: list[RecoverySegment] = []
    outcome = "timeout"
    observe = getattr(teacher_fn, "observe", None)         # a teacher that remembers has to see what the VLM plays
    start = start_devices_of(env.get_step_record())
    cleared: frozenset[str] = frozenset()

    t = 0
    while t < cfg.max_vlm_steps:
        q.deliver(t)
        rec = env.get_step_record()
        cleared = cleared_nodes(env.level, rec, cleared, start)
        ring.push(t, q, hist_by_role, rec, cleared)
        if observe is not None:                            # after the push: the snapshot is the state before it looked
            for role in ("fb", "wg"):
                observe(role, rec, q, t)

        actions: dict[str, int] = {}
        emitted: dict[str, str | None] = {}
        for role in ("fb", "wg"):
            g_bytes, e_bytes = env.capture_dual_frames(role)
            g_path, e_path = gtd._save_dual_frames(frames_dir / "vlm", episode, role, t, g_bytes, e_bytes)
            aid, msg = vlm_fn(role, rec, q, t)
            actions[role] = int(aid)
            emitted[role] = msg
            if msg:
                q.send(role, msg, t)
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
                start_devices=start, dag_dist_fn=dag_dist_fn,
            )
            if seg is not None:
                segments.append(seg)
                if seg.teacher_outcome not in ("recovered", "rejected"):    # the level is over, and not by the VLM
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
) -> dict[str, Any]:
    """Let the VLM play training levels in the real game and collect the teacher's recoveries from its failures.

    `make_vlm(env, seed)` gives the `vlm_fn` of one episode. Conflict scenarios and start jitter are drawn as in Stage 1.
    Writes `dagger_r<round>.jsonl` (appended after every episode), `episodes.jsonl` and `summary.json`; stops at
    `cfg.target_recovery_steps` recovery steps or after `max_episodes`.
    """
    import batch_rollout as br
    import live_env

    cfg.validate()
    out = ROOT / cfg.output_dir
    shard, log = out / f"dagger_r{cfg.round_idx}.jsonl", out / "episodes.jsonl"
    if shard.exists() or log.exists():
        raise SystemExit(f"{out} already holds a DAgger run; choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    scenario = gtd.DataGenConfig(levels=cfg.levels)
    unusable = bool(getattr(make_teacher, "not_for_training", False))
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
        env = pool.open(i, lv, br.level_seed(lv), conflict=conflict, jitter_px=jitter)
        teacher_fn, header_fn = make_teacher(env, conflict)
        seed = rng.randrange(2**31)
        return run_dagger_episode(
            env, make_vlm(env, seed), teacher_fn, episode=job["episode"], sidecar=se.load_sidecar(lv),
            frames_dir=out / "frames" / job["episode"], cfg=cfg, seed=seed, comm_header_fn=header_fn, conflict=conflict)

    def on_result(job: dict[str, Any], res: dict[str, Any]) -> bool:
        used = [s for s in res["segments"] if s.samples]
        if unusable:
            gtd.mark_not_for_training(res["recovery_samples"])
        rows.append({
            "episode": res["episode"], "level": res["level"], "vlm_outcome": res["vlm_outcome"],
            "triggers": [t["trigger_type"] for t in res["triggers"]],
            "teacher_outcomes": [s.teacher_outcome for s in res["segments"]],
            "reject_reasons": [s.reject_reasons for s in res["segments"]],
            "checks": [s.checks for s in res["segments"]],
            "rejected_steps": sum(s.teacher_steps for s in res["segments"] if not s.samples),
            "recovery_steps": sum(s.teacher_steps for s in used), "samples": len(res["recovery_samples"]),
        })
        with shard.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in res["recovery_samples"])
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        steps = sum(r["recovery_steps"] for r in rows)
        print(f"{job['episode']} {res['vlm_outcome']} {rows[-1]['triggers']} "
              f"{[s.teacher_outcome + ''.join(' ' + x for x in s.reject_reasons if x != s.teacher_outcome) for s in res['segments']]} | {steps}/{cfg.target_recovery_steps} recovery steps",
              flush=True)
        return steps >= cfg.target_recovery_steps

    with live_env.LivePool(pages, headless=headless) as pool:
        failed = pool.run(jobs(), play, on_result)

    def count(xs) -> dict[str, int]:
        d: dict[str, int] = {}
        for x in xs:
            d[x] = d.get(x, 0) + 1
        return d

    outcomes = [o for r in rows for o in r["teacher_outcomes"]]
    summary = {
        "round": cfg.round_idx,
        "not_for_training": unusable,
        "episodes": len(rows),
        "failed_loads": failed,
        "vlm_outcomes": count(r["vlm_outcome"] for r in rows),
        "triggers": count(t for r in rows for t in r["triggers"]),
        "teacher_outcomes": count(t for r in rows for t in r["teacher_outcomes"]),
        "takeovers": len(outcomes),
        "accepted": sum(o in KEPT_OUTCOMES for o in outcomes),
        # A segment can have more than one reason, so these may add up to more than the takeovers without samples.
        "reject_reasons": count(x for r in rows for xs in r["reject_reasons"] for x in xs),
        "outcomes_by_trigger": {k: count(o for r in rows for t, o in zip(r["triggers"], r["teacher_outcomes"]) if t == k)
                                for k in sorted({t for r in rows for t in r["triggers"]})},
        "rejected_steps": sum(r["rejected_steps"] for r in rows),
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
    ap.add_argument("--max-vlm-steps", type=int, default=300, help="step cap of an episode")
    ap.add_argument("--stall-steps", type=int, default=DEFAULT_STALL_STEPS)
    ap.add_argument("--corridor-thresh", type=float, default=DEFAULT_CORRIDOR_THRESH_PX)
    ap.add_argument("--min-progress", type=float, default=DEFAULT_MIN_PROGRESS_TILES,
                    help="tiles of path a takeover without a new mechanism step must gain to count as a recovery")
    ap.add_argument("--base-jsonl", type=Path, help="existing SFT jsonl for shard merge")
    ap.add_argument("--merge-shards", type=Path, nargs="*", help="recovery shard jsonls to merge")
    ap.add_argument("--out", type=Path, default=Path("results/sft/v3_dagger_r1"))
    ap.add_argument("--teacher-ckpt", type=Path, help="Stage 0.5 oracle_comm or oracle_comm_gru teacher, or a folder with one level_XX.pt per level")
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
        min_progress_tiles=a.min_progress,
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

    make_teacher = gtd.load_teacher(a.teacher_ckpt, device=a.device, max_steps=cfg.max_vlm_steps, levels=cfg.levels)
    summary = collect_recoveries(cfg, make_teacher, make_vlm, pages=a.pages, max_episodes=a.max_episodes)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
