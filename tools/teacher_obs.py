"""SEMA v3.1 Stage 0.5 Information-Shielded Teacher Observations, Centralized Critic State & Safety Mask.

Implements `docs/ARCHITECTURE_V3.md` §5.2 & §6.1:
  1. **Information-Shielded Decentralized Actor Observation `s_t^i`** (`OBS_DIM_V2 = 384`, float32):
     - `0..11`   (12): Own exact physics `(x, y, vx, vy, grounded, prohibitJump, runForce, onLiquid, onIce, isFb, facing, timeLeft)`
     - `12..19`  (8):  Own door `(dx, dy, open, up, prog)` + other door `(open, up, prog)` (fog-masked when Mech II hides other door)
     - `20..217` (198): `11x9` static Tiled terrain/hazard patch centered on self (99 solid + 99 liquid)
     - `218..357`(140): Up to 20 visible devices x 7 (respecting Mech II fog radius `R=6` tiles when enabled)
     - `358..373`(16): `TaskQueue` state `q_t^i` (zeroed when `comm_enabled=False`)
     - `374..383`(10): Current DAG stage waypoint & ego context (strictly partner-pos-free!)
     STRICTLY SHIELDS occluded partner's uncommunicated private coordinates `(x_{-i}, y_{-i}, vx_{-i}, vy_{-i}, ...)`!

  2. **Centralized 64-dim Joint Critic State `s_t^full`** (`CRITIC_STATE_DIM = 64`, float32):
     - Both players' exact physics, doors, mechanism states, joint DAG progress, TaskQueue, and conflict state.

  3. **2-Step `snapshot.js` Safety Mask Helper**:
     - Browser-exact 2-step lookahead via `window.__semaSnapshot` + `window.__semaBatchRollout`
     - Fast offline kinematic 2-step pool-death safety mask for unit testing & offline inference.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

TOOLS_DIR = __file__
from pathlib import Path

TOOLS_PATH = Path(__file__).resolve().parent
if str(TOOLS_PATH) not in sys.path:
    sys.path.insert(0, str(TOOLS_PATH))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import sidecar_events as se  # noqa: E402
import skill_metrics as sm  # noqa: E402

# ------------------------------------------------------------------ Dimensions & Constants

COMM_PRIMITIVES: tuple[str, ...] = ("NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK")
COMM_ID_BY_NAME: dict[str, int] = {name: i for i, name in enumerate(COMM_PRIMITIVES)}
N_ACTIONS: int = 10
N_COMM: int = len(COMM_PRIMITIVES)
OUT_DIM: int = N_ACTIONS + N_COMM  # 16

OBS_DIM_V1: int = 358
TASK_QUEUE_DIM: int = 16
DAG_WAYPOINT_DIM: int = 10
OBS_DIM_V2: int = OBS_DIM_V1 + TASK_QUEUE_DIM + DAG_WAYPOINT_DIM  # 384
ACTOR_OBS_DIM: int = OBS_DIM_V2
CRITIC_STATE_DIM: int = 64
HIDDEN_DIM: int = 240
MAX_DEVICES: int = 20

MAP_W: int = 39
MAP_H: int = 29
TILE_PX: int = 32
MAP_PX_W: float = float(MAP_W * TILE_PX)  # 1248.0
MAP_PX_H: float = float(MAP_H * TILE_PX)  # 928.0

DEVICE_TYPE_CODE: dict[str, int] = {
    "pusher": 1,
    "lever": 2,
    "platform": 3,
    "box": 4,
    "pulley": 5,
    "hanging": 6,
    "ball": 7,
    "wind": 8,
    "roman": 9,
}

# Tiled map gid -> (solid_val, liquid_code) matching batch_rollout.js prepare()
# In Tiled Forest Temple maps:
#   gid 0: empty
#   gid 1: full block (type 0 -> solid=1)
#   gid 2..5: slopes (type 1..4 -> solid=0.5)
#   gid 6: water (type 5 -> liquid=5, solid=1; kills fb, safe for wg)
#   gid 7: lava  (type 6 -> liquid=6, solid=1; kills wg, safe for fb)
#   gid 8: goo   (type 7 -> liquid=7, solid=1; kills both)
#   other > 0: solid=1 (ice/snow)
_GID_TO_SOLID: dict[int, float] = {0: 0.0, 1: 1.0, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5, 6: 1.0, 7: 1.0, 8: 1.0}
_GID_TO_LIQUID: dict[int, int] = {6: 5, 7: 6, 8: 7}


@lru_cache(maxsize=64)
def load_tile_arrays(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(solid[MAP_H, MAP_W] float32, liquid[MAP_H, MAP_W] uint8)` matching `batch_rollout.js`."""
    sc = se.load_sidecar(level)
    m = json.loads((sm.GAME / sc["map"]).read_text(encoding="utf-8"))
    layer = next(L for L in m["layers"] if L["type"] == "tilelayer")
    data = layer["data"]
    solid = np.zeros((MAP_H, MAP_W), dtype=np.float32)
    liquid = np.zeros((MAP_H, MAP_W), dtype=np.uint8)
    for idx, gid in enumerate(data):
        if idx >= MAP_W * MAP_H:
            break
        r, c = divmod(idx, MAP_W)
        g = int(gid)
        if g == 0:
            continue
        solid[r, c] = _GID_TO_SOLID.get(g, 1.0)
        liquid[r, c] = _GID_TO_LIQUID.get(g, 0)
    return solid, liquid


# ------------------------------------------------------------------ Teacher TaskQueue (6 primitives)

@dataclass
class QueueTask:
    """One open cooperative task in the asynchronous TeacherTaskQueue."""

    task_id: int
    sender: str  # "fb" | "wg"
    comm_id: int  # 1 (NEED) or 2 (HOLD)
    group: int | None
    target_xy: tuple[float, float]
    created_step: int
    acked: bool = False
    ready: bool = False


@dataclass
class TeacherTaskQueue:
    """Asynchronous 1-step-delay TaskQueue over the 6 SEMA v3.1 comm primitives.

    Primitives: 0:NONE, 1:NEED, 2:HOLD, 3:READY, 4:RELEASE, 5:ACK.
    Matches the in-page TaskQueue logic in `tools/recorder/batch_rollout.js` and
    bridges cleanly to `sema_format.TaskQueue` / `mech_validator.py`.
    """

    capacity: int = 4
    delay: int = 1
    open_tasks: dict[int, QueueTask] = field(default_factory=dict)
    next_id: int = 1
    pending: list[dict[str, Any]] = field(default_factory=list)
    last_received: dict[str, dict[str, Any] | None] = field(default_factory=lambda: {"fb": None, "wg": None})
    log: list[dict[str, Any]] = field(default_factory=list)

    def send_primitive(
        self,
        sender: str,
        comm_id: int,
        step: int,
        *,
        group: int | None = None,
        target_xy: tuple[float, float] | None = None,
        ref_id: int | None = None,
    ) -> None:
        cid = int(comm_id)
        if cid <= 0 or cid >= N_COMM:
            return
        self.pending.append(
            {
                "deliver_at": int(step) + self.delay,
                "sender": sender,
                "comm_id": cid,
                "group": group,
                "target_xy": target_xy,
                "ref_id": ref_id,
                "sent_step": int(step),
            }
        )

    def deliver(self, step: int) -> list[dict[str, Any]]:
        """Deliver all messages due at `step` (call once per step before building observations)."""
        t = int(step)
        due = [m for m in self.pending if m["deliver_at"] <= t]
        self.pending = [m for m in self.pending if m["deliver_at"] > t]
        delivered: list[dict[str, Any]] = []
        for m in due:
            sender = m["sender"]
            receiver = "wg" if sender == "fb" else "fb"
            cid = m["comm_id"]
            rec = {
                "step": t,
                "sender": sender,
                "receiver": receiver,
                "comm_id": cid,
                "comm_name": COMM_PRIMITIVES[cid],
                "group": m["group"],
                "target_xy": m["target_xy"],
                "ref_id": m["ref_id"],
            }
            if cid in (1, 2):  # NEED / HOLD
                # Deduplicate active task with same sender and group
                dup = next(
                    (
                        tk
                        for tk in self.open_tasks.values()
                        if tk.sender == sender and tk.group == m["group"] and tk.comm_id == cid
                    ),
                    None,
                )
                if dup is None and len(self.open_tasks) < self.capacity:
                    tid = self.next_id
                    self.next_id += 1
                    txy = m["target_xy"] if m["target_xy"] is not None else (0.0, 0.0)
                    self.open_tasks[tid] = QueueTask(
                        task_id=tid,
                        sender=sender,
                        comm_id=cid,
                        group=m["group"],
                        target_xy=(float(txy[0]), float(txy[1])),
                        created_step=t,
                    )
                    rec["task_id"] = tid
                    rec["event"] = "enqueued"
                else:
                    rec["task_id"] = dup.task_id if dup is not None else None
                    rec["event"] = "duplicate" if dup is not None else "rejected_full"
            elif cid == 5:  # ACK
                tk = self._resolve_task(m["ref_id"], for_sender=receiver)
                if tk is not None and tk.sender == sender:  # nobody answers their own request
                    rec["task_id"] = tk.task_id
                    rec["event"] = "ack_self"
                elif tk is not None:
                    tk.acked = True
                    rec["task_id"] = tk.task_id
                    rec["event"] = "ack"
                else:
                    rec["event"] = "ack_no_task"
            elif cid == 3:  # READY
                tk = self._resolve_task(m["ref_id"], for_sender=receiver)
                if tk is not None:
                    tk.ready = True
                    rec["task_id"] = tk.task_id
                    rec["event"] = "ready"
                else:
                    rec["event"] = "ready_no_task"
            elif cid == 4:  # RELEASE
                tk = self._resolve_task(m["ref_id"], for_sender=sender) or self._resolve_task(m["ref_id"], for_sender=None)
                if tk is not None:
                    del self.open_tasks[tk.task_id]
                    rec["task_id"] = tk.task_id
                    rec["event"] = "released"
                else:
                    rec["event"] = "release_no_task"

            self.last_received[receiver] = rec
            self.log.append(rec)
            delivered.append(rec)
        return delivered

    def _resolve_task(self, ref_id: int | None, for_sender: str | None) -> QueueTask | None:
        if ref_id is not None and ref_id in self.open_tasks:
            return self.open_tasks[ref_id]
        candidates = [
            tk for tk in sorted(self.open_tasks.values(), key=lambda z: z.task_id)
            if for_sender is None or tk.sender == for_sender
        ]
        return candidates[0] if candidates else None

    def summary_for(self, role: str, step: int) -> dict[str, Any]:
        """Extract role-local TaskQueue view (never leaks uncommunicated partner coordinates)."""
        last = self.last_received.get(role)
        incoming = [tk for tk in sorted(self.open_tasks.values(), key=lambda z: z.task_id) if tk.sender != role]
        outgoing = [tk for tk in sorted(self.open_tasks.values(), key=lambda z: z.task_id) if tk.sender == role]
        inc = incoming[0] if incoming else None
        out = outgoing[0] if outgoing else None
        return {
            "last_comm_id": int(last["comm_id"]) if last is not None else 0,
            "last_age": max(0, int(step) - int(last["step"])) if last is not None else 999,
            "has_incoming": inc is not None,
            "incoming_is_hold": bool(inc is not None and inc.comm_id == 2),
            "incoming_group": inc.group if inc is not None else None,
            "incoming_target_xy": inc.target_xy if inc is not None else None,
            "has_outgoing": out is not None,
            "outgoing_acked": bool(out is not None and out.acked),
            "outgoing_ready": bool(out is not None and out.ready),
            "open_count": len(self.open_tasks),
        }

    def active_help_requests(self) -> tuple[dp.HelpRequest, ...]:
        """Convert open NEED/HOLD tasks into `dag_pbrs.HelpRequest` tuples."""
        reqs: list[dp.HelpRequest] = []
        for tk in sorted(self.open_tasks.values(), key=lambda z: z.task_id):
            helper = "wg" if tk.sender == "fb" else "fb"
            reqs.append(
                dp.HelpRequest(
                    helper_role=helper,
                    group=tk.group,
                    target_xy=tk.target_xy,
                    is_hold=(tk.comm_id == 2),
                )
            )
        return tuple(reqs)

    def to_sema_msg_text(
        self,
        comm_id: int,
        *,
        group: int | None = None,
        target_xy: tuple[float, float] | None = None,
        ref_id: int = 1,
        sidecar: dict[str, Any] | None = None,
    ) -> str | None:
        """Render a discrete primitive `0..5` to a v3.1 SEMA message string parseable by `mech_validator`."""
        cid = int(comm_id)
        if cid == 0:
            return None
        name = COMM_PRIMITIVES[cid]
        if name in ("NEED", "HOLD"):
            color = se.group_color(group) if group is not None else "any"
            obj = "platform"
            cx, cy = (0, 0)
            if target_xy is not None:
                cx, cy = int(float(target_xy[0]) // 128), int(float(target_xy[1]) // 128)
            if sidecar is not None and group is not None:
                g_info = (sidecar.get("groups") or {}).get(str(group)) or {}
                by_id = {d["id"]: d for d in sidecar.get("devices", ())}
                recs = g_info.get("receivers") or g_info.get("triggers") or []
                if recs and recs[0] in by_id:
                    dev = by_id[recs[0]]
                    obj = str(dev.get("type", "platform"))
                    if target_xy is None:
                        cx, cy = int(float(dev["x"]) // 128), int(float(dev["y"]) // 128)
            cx = max(0, min(9, cx))
            cy = max(0, min(7, cy))
            return f"{name} {color} {obj} @{cx},{cy}"
        return f"{name} #{max(1, int(ref_id))}"


# ------------------------------------------------------------------ Encoders

def encode_task_queue(
    queue_summary: dict[str, Any] | None,
    own_pos: tuple[float, float],
    *,
    comm_enabled: bool = True,
) -> np.ndarray:
    """Encode `TaskQueue` state `q_t^i` into a 16-dim float32 vector."""
    vec = np.zeros(TASK_QUEUE_DIM, dtype=np.float32)
    if not comm_enabled or not queue_summary:
        return vec
    cid = int(queue_summary.get("last_comm_id", 0))
    if 0 <= cid < N_COMM:
        vec[cid] = 1.0
    age = float(queue_summary.get("last_age", 999))
    vec[6] = max(0.0, 1.0 - age / 60.0) if cid > 0 else 0.0
    vec[7] = 1.0 if queue_summary.get("has_incoming") else 0.0
    vec[8] = 1.0 if queue_summary.get("incoming_is_hold") else 0.0
    inc_g = queue_summary.get("incoming_group")
    vec[9] = (float(inc_g) / 8.0) if inc_g is not None else 0.0
    txy = queue_summary.get("incoming_target_xy")
    if txy is not None:
        vec[10] = (float(txy[0]) - float(own_pos[0])) / MAP_PX_W
        vec[11] = (float(txy[1]) - float(own_pos[1])) / MAP_PX_H
    vec[12] = 1.0 if queue_summary.get("has_outgoing") else 0.0
    vec[13] = 1.0 if queue_summary.get("outgoing_acked") else 0.0
    vec[14] = 1.0 if queue_summary.get("outgoing_ready") else 0.0
    vec[15] = min(1.0, float(queue_summary.get("open_count", 0)) / 4.0)
    return vec


def resolve_group_trigger_xy(
    level: int,
    group: int | None,
    ego_xy: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Resolve group `g` to its static map TRIGGER (lever/pusher) coordinates nearest to `ego_xy`.

    Pure static sidecar lookup — NEVER reads partner coordinates.
    """
    if group is None or int(group) < 0:
        return None
    sc = se.load_sidecar(level)
    info = (sc.get("groups") or {}).get(str(int(group)))
    if not info:
        return None
    by_id = {d["id"]: d for d in sc.get("devices", ()) if "id" in d}
    trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
    if not trigs:
        return None
    if len(trigs) == 1 or ego_xy is None:
        return (float(trigs[0]["x"]), float(trigs[0]["y"]))
    ex, ey = float(ego_xy[0]), float(ego_xy[1])
    best = min(trigs, key=lambda t: math.hypot(float(t["x"]) - ex, float(t["y"]) - ey))
    return (float(best["x"]), float(best["y"]))


def comm_mask_to_bool(mask_bits: int | np.ndarray) -> np.ndarray:
    """Convert uint8/int 6-bit `commMask` bitmask(s) into a `(..., 6)` boolean legality array."""
    arr = np.asarray(mask_bits, dtype=np.uint8)
    bits = np.uint8(1) << np.arange(N_COMM, dtype=np.uint8)
    return (arr[..., None] & bits) != 0


def apply_comm_mask_logits(logits: np.ndarray, mask_bits: int | np.ndarray) -> np.ndarray:
    """Mask illegal communication primitive logits to -1e9 (exact match to JS `strict-v3`)."""
    arr = np.asarray(logits, dtype=np.float32).copy()
    legal = comm_mask_to_bool(mask_bits)
    if legal.shape != arr.shape:
        raise ValueError(f"comm mask shape {legal.shape} != logits shape {arr.shape}")
    arr[~legal] = -1e9
    return arr


def compute_strict_v3_comm_mask(
    level: int,
    role: str,
    mech: dict[str, Any],
    *,
    step: int = 0,
    task_queue: TeacherTaskQueue | None = None,
    conflict_cfg: cs.ConflictConfig | None = None,
    comm_enabled: bool = True,
    cooldown_sent: dict[str, int] | None = None,
    dag_nodes: Sequence[dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure-Python mirror of `strictV3Legal` in `tools/recorder/batch_rollout.js`.

    Returns `(bitmask, details)` where bit `c` (`1 << c`) is 1 iff primitive `c in 0..5` is legal:
      - 0 NONE:    always legal (bit 0 = 1).
      - 1 NEED:    no open outgoing task, queue < 4, not frozen, controllable receiver within `fog_radius_px`
                   (regardless of receiver state 0 or 1), cooldown (10 steps) elapsed.
      - 2 HOLD:    no open outgoing task, queue < 4, and either (a) not frozen & pusher-group receiver within
                   `fog_radius_px` off cooldown, or (b) Mech I active & level/DAG has a pusher group (or pulley)
                   off cooldown (allowed even while frozen so a delayed requester can open `#n` early).
      - 3 READY:   open incoming task `#n` with `!ready`.
      - 4 RELEASE: open outgoing task `#n`.
      - 5 ACK:     open incoming task `#n` with `!acked`.

    STRICT SHIELDING: NEVER reads partner coordinates or partner freeze delay.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"role must be 'fb' or 'wg', got {role!r}")
    mask = 1  # NONE always legal
    if not comm_enabled or task_queue is None:
        return mask, {"need": None, "hold": None, "inc": None, "out": None}

    open_sorted = sorted(task_queue.open_tasks.values(), key=lambda z: z.task_id)
    inc = next((tk for tk in open_sorted if tk.sender != role), None)
    out_t = next((tk for tk in open_sorted if tk.sender == role), None)

    sc = se.load_sidecar(level)
    own = (mech.get("chars") or {}).get(role) or {}
    spawn = sc["spawn"][role]
    px = float(own["x"]) if own.get("x") is not None else float(spawn[0])
    py = float(own["y"]) if own.get("y") is not None else float(spawn[1])
    frozen = bool(conflict_cfg is not None and conflict_cfg.is_role_frozen(role, step))
    local_r = float(conflict_cfg.fog_radius_px) if conflict_cfg is not None else float(cs.MECH2_FOG_RADIUS_TILES * TILE_PX)
    sent = cooldown_sent or {}

    by_id = {d["id"]: d for d in sc.get("devices", ()) if "id" in d}
    groups_meta = sc.get("groups") or {}
    controllable: dict[int, dict[str, Any]] = {}
    for gs, info in groups_meta.items():
        trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
        recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
        if trigs and recvs:
            g_int = int(gs)
            controllable[g_int] = {
                "triggers": trigs,
                "receivers": recvs,
                "has_pusher": any(str(t.get("type") or "") == "pusher" for t in trigs),
            }
    pulleys = [d for d in sc.get("devices", ()) if str(d.get("type") or "") == "pulley"]

    live_devs = list(mech.get("devices") or ())
    if not live_devs:
        live_devs = [
            {
                "id": d["id"],
                "type": d.get("type"),
                "x": d.get("x"),
                "y": d.get("y"),
                "g": d.get("group"),
                "trig": d.get("type") in ("lever", "pusher", "button"),
                "state": 0,
            }
            for d in sc.get("devices", ())
        ]

    def _cooldown_ok(key: str) -> bool:
        last = sent.get(key)
        return last is None or (int(step) - int(last)) >= 10

    need_info: dict[str, Any] | None = None
    hold_info: dict[str, Any] | None = None

    if out_t is None and len(task_queue.open_tasks) < task_queue.capacity:
        # 1. NEED: nearest controllable receiver within local_r (state 0 OR 1), not frozen
        if not frozen:
            best_need_g: int | None = None
            best_need_d = float("inf")
            for dv in live_devs:
                g_val = dv.get("g", dv.get("group"))
                if g_val is None:
                    continue
                g_int = int(g_val)
                if g_int not in controllable:
                    continue
                is_trig = bool(dv.get("trig")) or str(dv.get("type") or "") in ("lever", "pusher", "button")
                if is_trig:
                    continue
                dx, dy = dv.get("x"), dv.get("y")
                if dx is None or dy is None:
                    continue
                dist = math.hypot(float(dx) - px, float(dy) - py)
                if dist <= local_r and _cooldown_ok(f"{role}:{g_int}") and dist < best_need_d:
                    best_need_d = dist
                    best_need_g = g_int
            if best_need_g is not None:
                txy = resolve_group_trigger_xy(level, best_need_g)
                assert txy is not None
                need_info = {"group": best_need_g, "target_xy": txy, "cooldown_key": f"{role}:{best_need_g}"}
                mask |= 1 << 1

        # 2. HOLD: (a) local pusher-group receiver within local_r, OR (b) Mech I proactive pusher/pulley
        best_hold_g: int | None = None
        best_hold_d = float("inf")
        if not frozen:
            for dv in live_devs:
                g_val = dv.get("g", dv.get("group"))
                if g_val is None:
                    continue
                g_int = int(g_val)
                if g_int not in controllable or not controllable[g_int]["has_pusher"]:
                    continue
                is_trig = bool(dv.get("trig")) or str(dv.get("type") or "") in ("lever", "pusher", "button")
                if is_trig:
                    continue
                dx, dy = dv.get("x"), dv.get("y")
                if dx is None or dy is None:
                    continue
                dist = math.hypot(float(dx) - px, float(dy) - py)
                if dist <= local_r and _cooldown_ok(f"{role}:{g_int}") and dist < best_hold_d:
                    best_hold_d = dist
                    best_hold_g = g_int

        is_mech1 = bool(
            conflict_cfg is not None
            and (
                conflict_cfg.effective_private_delay(role) > 0
                or conflict_cfg.mechanism in ("mech1", "both")
            )
        )
        if best_hold_g is None and is_mech1:
            ordered_groups: list[int] = []
            if dag_nodes:
                for nd in dag_nodes:
                    ng = nd.get("group")
                    if ng is not None and int(ng) not in ordered_groups:
                        ordered_groups.append(int(ng))
            for g_int in sorted(controllable):
                if g_int not in ordered_groups:
                    ordered_groups.append(g_int)
            for g_int in ordered_groups:
                if g_int in controllable and controllable[g_int]["has_pusher"] and _cooldown_ok(f"{role}:{g_int}"):
                    best_hold_g = g_int
                    break
            if best_hold_g is None and pulleys and _cooldown_ok(f"{role}:pulley"):
                p0 = pulleys[0]
                hold_info = {
                    "group": None,
                    "target_xy": (float(p0["x"]), float(p0["y"])),
                    "cooldown_key": f"{role}:pulley",
                }

        if best_hold_g is not None:
            txy = resolve_group_trigger_xy(level, best_hold_g)
            assert txy is not None
            hold_info = {"group": best_hold_g, "target_xy": txy, "cooldown_key": f"{role}:{best_hold_g}"}
        if hold_info is not None:
            mask |= 1 << 2

    if inc is not None and not inc.ready:
        mask |= 1 << 3
    if out_t is not None:
        mask |= 1 << 4
    if inc is not None and not inc.acked:
        mask |= 1 << 5

    return mask, {"need": need_info, "hold": hold_info, "inc": inc, "out": out_t}


def audit_messages_orphan_rate(messages: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Audit a `strict-v3` message log `[[step, sender, cid, group, taskId], ...]` for orphan/protocol errors."""
    open_tasks: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    orphans = 0
    total = len(messages)
    for idx, msg in enumerate(messages):
        if len(msg) < 5 or msg[4] is None:
            orphans += 1
            errors.append(f"msg[{idx}] missing taskId: {msg}")
            continue
        step = int(msg[0])
        sender = int(msg[1])
        cid = int(msg[2])
        group = -1 if msg[3] is None else int(msg[3])
        tid = int(msg[4])
        if tid < 1:
            orphans += 1
            errors.append(f"msg[{idx}] invalid taskId {tid}")
            continue
        if cid in (1, 2):  # NEED / HOLD
            if tid in open_tasks:
                orphans += 1
                errors.append(f"msg[{idx}] duplicate taskId #{tid}")
            else:
                open_tasks[tid] = {"sender": sender, "cid": cid, "group": group, "step": step, "acked": False, "ready": False}
        elif cid in (3, 5):  # READY / ACK
            tk = open_tasks.get(tid)
            if tk is None:
                orphans += 1
                errors.append(f"msg[{idx}] orphan {COMM_PRIMITIVES[cid]} #{tid} (not open)")
            elif tk["sender"] == sender:
                orphans += 1
                errors.append(f"msg[{idx}] self-{COMM_PRIMITIVES[cid]} #{tid} by sender {sender}")
            else:
                if cid == 3:
                    tk["ready"] = True
                else:
                    tk["acked"] = True
        elif cid == 4:  # RELEASE
            tk = open_tasks.get(tid)
            if tk is None:
                orphans += 1
                errors.append(f"msg[{idx}] orphan RELEASE #{tid} (not open)")
            elif tk["sender"] != sender:
                orphans += 1
                errors.append(f"msg[{idx}] non-owner RELEASE #{tid} by {sender} (owner {tk['sender']})")
            else:
                del open_tasks[tid]
        else:
            orphans += 1
            errors.append(f"msg[{idx}] invalid commId {cid}")
    return {
        "total": total,
        "orphans": orphans,
        "orphan_rate": (float(orphans) / float(total)) if total > 0 else 0.0,
        "open_remaining": len(open_tasks),
        "errors": errors,
    }


def _visible_groups_from_mech(
    mech: dict[str, Any],
    own_pos: tuple[float, float],
    conflict_cfg: cs.ConflictConfig | None,
    memory: dict[str, dict[int, bool]] | None = None,
) -> frozenset[int]:
    """Return active mechanism group IDs that are observable from `own_pos` (respects Mech I & II remote masking).

    `memory` (start with `{}`; one per character and episode) keeps every group as this character last saw it. Without it a
    lever pulled a moment ago counts as not pulled as soon as the fog hides it. `observeV2` in the kernel does the same.
    """
    if conflict_cfg is None or not conflict_cfg.masks_remote_signals:
        raw_g = mech.get("groups") or {}
        return frozenset(int(g) for g, v in raw_g.items() if int(v) != 0)
    memory = {} if memory is None else memory
    trig, last_trig = {}, memory.setdefault("on", {})
    recv = memory.setdefault("recv", {})   # a door in view says whether the group is open; its lever does not (Mech II, theta = B)
    for dev in mech.get("devices") or ():
        if dev.get("g") is None:
            continue
        dx, dy = dev.get("x"), dev.get("y")
        if dx is None or dy is None:
            continue
        if conflict_cfg.is_device_visible(own_pos, (float(dx), float(dy))):
            on = int(dev.get("state", 0)) != 0
            if not dev.get("trig") and "state" in dev:
                recv[int(dev["g"])] = on
            else:
                trig[int(dev["g"])] = trig.get(int(dev["g"]), False) or on
    last_trig.update(trig)
    return frozenset(g for g, on in {**last_trig, **recv}.items() if on)


def build_actor_obs(
    level: int,
    role: str,
    mech: dict[str, Any],
    *,
    step: int = 0,
    max_steps: int = 300,
    task_queue: TeacherTaskQueue | dict[str, Any] | None = None,
    conflict_cfg: cs.ConflictConfig | None = None,
    comm_enabled: bool = True,
    dag_pbrs_obj: dp.DAGPBRS | None = None,
    visible_cleared: frozenset[str] | None = None,
    version: int = 2,
    group_memory: dict[str, dict[int, bool]] | None = None,
) -> np.ndarray:
    """Build Information-Shielded Decentralized Actor Observation `s_t^i`.

    STRICT INFORMATION SHIELDING GUARANTEE:
      Partner's uncommunicated private coordinates `(x_{-i}, y_{-i}, vx_{-i}, vy_{-i}, ...)`
      and partner's private freeze delay are NEVER read or referenced anywhere in this function.
      Perturbing partner state produces a BIT-IDENTICAL `s_t^i`.

    Args:
        level: Level ID (1..32).
        role: `"fb"` or `"wg"`.
        mech: `window.__semaMechanisms()` snapshot dict (or compatible dict with `chars`, `doors`, `devices`, `groups`).
        step: Current decision step index `t`.
        max_steps: Episode step cap `T_max`.
        task_queue: `TeacherTaskQueue` instance or precomputed `summary_for(role, step)` dict.
        conflict_cfg: Optional `ConflictConfig` for Mech I freeze indicator & Mech II fog radius masking.
        comm_enabled: If False (`strong_no_comm`), TaskQueue features are strictly zeroed.
        dag_pbrs_obj: Optional `DAGPBRS` instance (loaded automatically on train levels if omitted).
        visible_cleared: Optional set of cleared DAG nodes observable by `role` (partner-pos-free).
        version: `1` for Stage 0 358-dim layout, `2` (default) for full 384-dim layout.
        group_memory: Pass the same dict (first `{}`) at every step of an episode for this role: what it last saw of each
            mechanism group under fog. The Stage 0.5 teachers are trained with it.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"role must be 'fb' or 'wg', got {role!r}")

    dim = OBS_DIM_V1 if version == 1 else OBS_DIM_V2
    x = np.zeros(dim, dtype=np.float32)

    sc = se.load_sidecar(level)
    chars = mech.get("chars") or {}
    # STRICT SHIELDING: read ONLY `chars[role]`, NEVER `chars[partner]`!
    own = chars.get(role) or {}
    spawn = sc["spawn"][role]
    px = float(own["x"]) if own.get("x") is not None else float(spawn[0])
    py = float(own["y"]) if own.get("y") is not None else float(spawn[1])
    vx = float(own.get("vx") or 0.0)
    vy = float(own.get("vy") or 0.0)

    facing_raw = own.get("facing")
    if facing_raw == "left" or facing_raw == -1:
        facing = -1.0
    elif facing_raw == "right" or facing_raw == 1:
        facing = 1.0
    else:
        facing = 0.0

    time_left = max(0.0, min(1.0, 1.0 - float(step) / float(max(1, max_steps))))

    # 0..11: Own exact physics (matches batch_rollout.js v1 exactly)
    x[0] = px / MAP_PX_W
    x[1] = py / MAP_PX_H
    x[2] = vx / 10.0
    x[3] = vy / 16.0
    x[4] = 1.0 if own.get("grounded") else 0.0
    x[5] = 1.0 if own.get("prohibitJump") else 0.0
    x[6] = float(own.get("currentRunForce") or 0.0) / 50.0
    x[7] = 1.0 if own.get("isOnLiquid") else 0.0
    x[8] = 1.0 if own.get("isOnIce") else 0.0
    x[9] = 1.0 if role == "fb" else 0.0
    x[10] = facing
    x[11] = time_left

    # 12..19: Doors (own + other, with Mech II fog check on remote other door)
    doors = mech.get("doors") or {}
    own_door = doors.get("door1" if role == "fb" else "door2") or {}
    other_door = doors.get("door2" if role == "fb" else "door1") or {}
    own_ex = sc["exits"][role]
    other_ex = sc["exits"]["wg" if role == "fb" else "fb"]
    own_dx = float(own_door["x"]) if own_door.get("x") is not None else float(own_ex[0])
    own_dy = float(own_door["y"]) if own_door.get("y") is not None else float(own_ex[1])
    x[12] = (own_dx - px) / MAP_PX_W
    x[13] = (own_dy - py) / MAP_PX_H
    x[14] = 1.0 if own_door.get("open") else 0.0
    x[15] = 1.0 if own_door.get("up") else 0.0
    x[16] = float(own_door.get("prog") or 0.0)

    other_dx = float(other_door["x"]) if other_door.get("x") is not None else float(other_ex[0])
    other_dy = float(other_door["y"]) if other_door.get("y") is not None else float(other_ex[1])
    mask_remote = bool(conflict_cfg is not None and conflict_cfg.masks_remote_signals)
    other_door_visible = (
        not mask_remote
        or conflict_cfg.is_device_visible((px, py), (other_dx, other_dy))
    )
    if other_door_visible:
        x[17] = 1.0 if other_door.get("open") else 0.0
        x[18] = 1.0 if other_door.get("up") else 0.0
        x[19] = float(other_door.get("prog") or 0.0)

    # 20..217: 11x9 static Tiled terrain/hazard patch centered on self
    solid, liquid = load_tile_arrays(level)
    cx = int(math.floor(px / TILE_PX))
    cy = int(math.floor(py / TILE_PX))
    safe_liq = 6 if role == "fb" else 5
    idx = 20
    for r in range(cy - 4, cy + 5):
        for c in range(cx - 5, cx + 6):
            if r < 0 or c < 0 or r >= MAP_H or c >= MAP_W:
                x[idx] = 1.0
                x[idx + 99] = 0.0
            else:
                x[idx] = solid[r, c]
                lq = int(liquid[r, c])
                x[idx + 99] = 0.0 if lq == 0 else (-1.0 if lq == safe_liq else 1.0)
            idx += 1

    # 218..357: Up to 20 devices x 7 (Mech I remote masking & Mech II fog mask dynamic devices beyond R tiles)
    live_devs = list(mech.get("devices") or ())[:MAX_DEVICES]
    fog_on = bool(conflict_cfg is not None and conflict_cfg.fog_enabled)
    fog_types = set(conflict_cfg.fog_dynamic_types) if conflict_cfg is not None else set()
    idx = 218
    for dev in live_devs:
        dtype = str(dev.get("type") or "")
        dx = float(dev["x"]) if dev.get("x") is not None else 0.0
        dy = float(dev["y"]) if dev.get("y") is not None else 0.0
        if mask_remote and (not fog_types or dtype in fog_types) and not conflict_cfg.is_device_visible((px, py), (dx, dy)):
            # Occluded by Mech I remote masking or Mech II fog-of-war -> zero out all 7 fields
            idx += 7
            continue
        x[idx] = float(DEVICE_TYPE_CODE.get(dtype, 0)) / 8.0
        x[idx + 1] = (dx - px) / MAP_PX_W
        x[idx + 2] = (dy - py) / MAP_PX_H
        x[idx + 3] = float(dev.get("state") or 0.0)
        if "p1" in dev and "p2" in dev and dev["p1"] and dev["p2"]:
            travel = (float(dev["p2"][1]) - float(dev["p1"][1])) / MAP_PX_H
        else:
            travel = float(dev.get("tr") or 0.0)
        x[idx + 4] = travel
        angle_rad = float(dev.get("ja") or (math.radians(float(dev["a"])) if dev.get("a") is not None else 0.0))
        x[idx + 5] = angle_rad / math.pi
        grp = dev.get("g", dev.get("group"))
        x[idx + 6] = (float(grp) / 8.0) if grp is not None else 0.0
        idx += 7

    if version == 1:
        return x

    # 358..373: TaskQueue state q_t^i (resolve incoming target coords to group's static TRIGGER nearest ego)
    if isinstance(task_queue, TeacherTaskQueue):
        q_summary = task_queue.summary_for(role, step)
    else:
        q_summary = dict(task_queue) if task_queue else None
    if comm_enabled and q_summary and q_summary.get("has_incoming"):
        inc_g = q_summary.get("incoming_group")
        trig_xy = resolve_group_trigger_xy(level, inc_g, (px, py))
        if trig_xy is not None:
            q_summary = dict(q_summary)
            q_summary["incoming_target_xy"] = trig_xy
    x[358:374] = encode_task_queue(q_summary, (px, py), comm_enabled=comm_enabled)

    # 374..383: Current DAG stage waypoint & ego context (strictly partner-pos-free; NEVER overwritten by incoming task!)
    vis_groups = _visible_groups_from_mech(mech, (px, py), conflict_cfg, group_memory)
    pbrs = dag_pbrs_obj
    if pbrs is None and level in dp.TRAIN_LEVELS:
        pbrs = dp.get_dag_pbrs(level)

    if pbrs is not None:
        if visible_cleared is not None:
            vis_clr = visible_cleared
        else:
            vis_clr = frozenset(
                n.id
                for n in pbrs.skeleton.nodes
                if (n.kind in ("group_on", "group_open") and n.group in vis_groups)
            )
        # Construct an ego-only DAGState: partner pos is dummy (0, 0), and active_requests=() so incoming
        # messages NEVER hijack the agent's own DAG navigation waypoint obs[374..381].
        ego_state = dp.DAGState(
            fb_pos=(px, py) if role == "fb" else (0.0, 0.0),
            wg_pos=(px, py) if role == "wg" else (0.0, 0.0),
            door1_prog=float(x[16]) if role == "fb" else 0.0,
            door2_prog=float(x[16]) if role == "wg" else 0.0,
            groups_on=vis_groups,
            groups_open=vis_groups,
            cleared_nodes=vis_clr,
            active_requests=(),
        )
        subgoal = pbrs.role_subgoal(role, ego_state, visible_cleared=vis_clr)
        wp_x, wp_y = subgoal.target_xy
        wp_dist = pbrs.d_dag(role, (px, py), (wp_x, wp_y), vis_groups)
        n_milestones = max(1, len(pbrs.skeleton.milestone_node_ids))
        stage_frac = min(1.0, sum(1 for nid in vis_clr if nid in pbrs.skeleton.milestone_node_ids) / float(n_milestones))
        wp_kind = subgoal.kind
    else:
        # Holdout-safe fallback (zero skeleton touch on holdout levels; never hijacked by incoming task!)
        wp_x, wp_y = float(own_ex[0]), float(own_ex[1])
        wp_kind = "exit"
        wp_dist = math.hypot(wp_x - px, wp_y - py) / TILE_PX
        stage_frac = 0.0

    x[374] = (wp_x - px) / MAP_PX_W
    x[375] = (wp_y - py) / MAP_PX_H
    x[376] = min(2.0, wp_dist / 40.0)
    x[377] = float(stage_frac)
    x[378] = 1.0 if wp_kind == "exit" else 0.0
    x[379] = 1.0 if wp_kind == "trigger" else 0.0
    x[380] = 1.0 if wp_kind == "hold" else 0.0
    x[381] = 1.0 if wp_kind in ("wait", "pulley") else 0.0
    x[382] = 1.0 if fog_on else 0.0
    x[383] = 1.0 if (conflict_cfg is not None and conflict_cfg.is_role_frozen(role, step)) else 0.0
    return x


def build_critic_state(
    level: int,
    mech: dict[str, Any],
    *,
    step: int = 0,
    max_steps: int = 300,
    dag_state: dp.DAGState | None = None,
    dag_pbrs_obj: dp.DAGPBRS | None = None,
    task_queue: TeacherTaskQueue | None = None,
    conflict_cfg: cs.ConflictConfig | None = None,
) -> np.ndarray:
    """Build Centralized 64-dim Joint Critic State `s_t^full` (privileged, both players + devices + DAG).

    Layout (`CRITIC_STATE_DIM = 64`):
      - `0..11`  (12): Fireboy exact physics + own freeze rem + alive
      - `12..23` (12): Watergirl exact physics + own freeze rem + alive
      - `24..29` (6):  Both doors `(d1_open, d1_up, d1_prog, d2_open, d2_up, d2_prog)`
      - `30..45` (16): 8 group signals (`groups 0..7`) + 8 normalized device travel/state values
      - `46..53` (8):  Joint DAG progress `(cleared_frac, d_fb/40, d_wg/40, phi/10, fb_at_exit, wg_at_exit, frontier_frac, time_left)`
      - `54..63` (10): Joint TaskQueue & conflict private state `(open/4, fb_hold, wg_hold, fb_ack, wg_ack, fb_ready, wg_ready, tau_fb/60, tau_wg/60, phase_B)`
    """
    s = np.zeros(CRITIC_STATE_DIM, dtype=np.float32)
    sc = se.load_sidecar(level)
    chars = mech.get("chars") or {}
    time_left = max(0.0, min(1.0, 1.0 - float(step) / float(max(1, max_steps))))

    positions: dict[str, tuple[float, float]] = {}
    for offset, role in ((0, "fb"), (12, "wg")):
        c = chars.get(role) or {}
        sp = sc["spawn"][role]
        px = float(c["x"]) if c.get("x") is not None else float(sp[0])
        py = float(c["y"]) if c.get("y") is not None else float(sp[1])
        positions[role] = (px, py)
        vx = float(c.get("vx") or 0.0)
        vy = float(c.get("vy") or 0.0)
        facing_raw = c.get("facing")
        facing = -1.0 if facing_raw in ("left", -1) else (1.0 if facing_raw in ("right", 1) else 0.0)
        rem_freeze = 0.0
        if conflict_cfg is not None:
            rem_freeze = max(0.0, float(conflict_cfg.effective_private_delay(role) - step)) / 60.0
        alive = 0.0 if (c.get("dying") or c.get("dead")) else 1.0

        s[offset + 0] = px / MAP_PX_W
        s[offset + 1] = py / MAP_PX_H
        s[offset + 2] = vx / 10.0
        s[offset + 3] = vy / 16.0
        s[offset + 4] = 1.0 if c.get("grounded") else 0.0
        s[offset + 5] = 1.0 if c.get("prohibitJump") else 0.0
        s[offset + 6] = float(c.get("currentRunForce") or 0.0) / 50.0
        s[offset + 7] = 1.0 if c.get("isOnLiquid") else 0.0
        s[offset + 8] = 1.0 if c.get("isOnIce") else 0.0
        s[offset + 9] = facing
        s[offset + 10] = min(1.0, rem_freeze)
        s[offset + 11] = alive

    # 24..29: Both doors
    doors = mech.get("doors") or {}
    d1 = doors.get("door1") or {}
    d2 = doors.get("door2") or {}
    s[24] = 1.0 if d1.get("open") else 0.0
    s[25] = 1.0 if d1.get("up") else 0.0
    s[26] = float(d1.get("prog") or 0.0)
    s[27] = 1.0 if d2.get("open") else 0.0
    s[28] = 1.0 if d2.get("up") else 0.0
    s[29] = float(d2.get("prog") or 0.0)

    # 30..37: 8 mechanism groups
    raw_groups = mech.get("groups") or {}
    for g in range(8):
        s[30 + g] = 1.0 if int(raw_groups.get(str(g), raw_groups.get(g, 0))) != 0 else 0.0

    # 38..45: Up to 8 device travel/state summaries
    devs = list(mech.get("devices") or ())[:8]
    for i, dev in enumerate(devs):
        if "p1" in dev and "p2" in dev and dev["p1"] and dev["p2"]:
            val = (float(dev["p2"][1]) - float(dev["p1"][1])) / MAP_PX_H
        elif dev.get("tr") is not None:
            val = float(dev["tr"]) / 5.0
        else:
            val = float(dev.get("state") or 0.0)
        s[38 + i] = float(max(-2.0, min(2.0, val)))

    # 46..53: Joint DAG progress
    pbrs = dag_pbrs_obj
    if pbrs is None and level in dp.TRAIN_LEVELS:
        pbrs = dp.get_dag_pbrs(level)
    if pbrs is not None:
        st = dag_state
        if st is None:
            st = dp.DAGState.from_mechanisms(
                level,
                mech,
                active_requests=task_queue.active_help_requests() if task_queue is not None else (),
            )
        n_nodes = max(1, len(pbrs.skeleton.nodes))
        cleared_frac = len(st.cleared_nodes) / float(n_nodes)
        g_fb = pbrs.role_subgoal("fb", st)
        g_wg = pbrs.role_subgoal("wg", st)
        opened = st.groups_on | st.groups_open
        d_fb = pbrs.d_dag("fb", st.fb_pos, g_fb.target_xy, opened)
        d_wg = pbrs.d_dag("wg", st.wg_pos, g_wg.target_xy, opened)
        phi = pbrs.potential(st)
        frontier_frac = min(1.0, len(pbrs.frontier_nodes(st.cleared_nodes)) / 4.0)
    else:
        cleared_frac = 0.0
        ex_fb, ex_wg = sc["exits"]["fb"], sc["exits"]["wg"]
        d_fb = math.hypot(positions["fb"][0] - ex_fb[0], positions["fb"][1] - ex_fb[1]) / TILE_PX
        d_wg = math.hypot(positions["wg"][0] - ex_wg[0], positions["wg"][1] - ex_wg[1]) / TILE_PX
        phi = 0.0
        frontier_frac = 0.0

    ex_fb, ex_wg = sc["exits"]["fb"], sc["exits"]["wg"]
    fb_at_exit = 1.0 if math.hypot(positions["fb"][0] - ex_fb[0], positions["fb"][1] - ex_fb[1]) <= 40.0 else 0.0
    wg_at_exit = 1.0 if math.hypot(positions["wg"][0] - ex_wg[0], positions["wg"][1] - ex_wg[1]) <= 40.0 else 0.0
    s[46] = float(cleared_frac)
    s[47] = min(2.0, float(d_fb) / 40.0)
    s[48] = min(2.0, float(d_wg) / 40.0)
    s[49] = max(-2.0, min(2.0, float(phi) / 10.0))
    s[50] = fb_at_exit
    s[51] = wg_at_exit
    s[52] = float(frontier_frac)
    s[53] = float(time_left)

    # 54..63: Joint TaskQueue & conflict private context
    if task_queue is not None:
        s[54] = min(1.0, len(task_queue.open_tasks) / 4.0)
        s[55] = 1.0 if any(tk.sender == "fb" and tk.comm_id == 2 for tk in task_queue.open_tasks.values()) else 0.0
        s[56] = 1.0 if any(tk.sender == "wg" and tk.comm_id == 2 for tk in task_queue.open_tasks.values()) else 0.0
        s[57] = 1.0 if any(tk.sender == "wg" and tk.acked for tk in task_queue.open_tasks.values()) else 0.0
        s[58] = 1.0 if any(tk.sender == "fb" and tk.acked for tk in task_queue.open_tasks.values()) else 0.0
        s[59] = 1.0 if any(tk.sender == "wg" and tk.ready for tk in task_queue.open_tasks.values()) else 0.0
        s[60] = 1.0 if any(tk.sender == "fb" and tk.ready for tk in task_queue.open_tasks.values()) else 0.0
    if conflict_cfg is not None:
        s[61] = min(1.0, float(conflict_cfg.private_delay_fb) / 60.0)
        s[62] = min(1.0, float(conflict_cfg.private_delay_wg) / 60.0)
        s[63] = 1.0 if conflict_cfg.phase_theta == "B" else 0.0

    return s


# ------------------------------------------------------------------ 2-step safety mask

def apply_safety_mask_logits(logits: np.ndarray, safety_mask: Sequence[float] | np.ndarray | None) -> np.ndarray:
    """Mask unsafe CCG-10 action logits to -1e9; falls back to unmasked if all 10 actions are unsafe."""
    arr = np.asarray(logits, dtype=np.float32).copy()
    if safety_mask is None:
        return arr
    m = np.asarray(safety_mask, dtype=np.float32)
    if m.shape != (N_ACTIONS,) or float(m.sum()) <= 0.0:
        return arr
    arr[m <= 0.0] = -1e9
    return arr


def compute_safety_mask_kinematic(
    level: int,
    role: str,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    grounded: bool = True,
    prohibit_jump: bool = False,
    *,
    horizon: int = 2,
) -> np.ndarray:
    """Fast pure-Python 2-step kinematic pool-death safety mask over CCG-10 actions.

    Simulates 2 decision steps (each 6 slots x 2 frames = 12 frames at 1/60 s) against the
    level's static Tiled terrain and deadly liquid map. Returns a float32 mask of shape (10,)
    with 1.0 for safe actions and 0.0 for actions landing in deadly liquid within `horizon` steps.
    If all 10 actions appear lethal, returns all 1.0s as a non-empty fallback.
    """
    solid, liquid = load_tile_arrays(level)
    safe_liq = 6 if role == "fb" else 5
    mask = np.ones(N_ACTIONS, dtype=np.float32)

    dt = 1.0 / 60.0
    gravity_px = 32.0 * 30.0  # approx Box2D gravity in px/s^2
    jump_vy_px = -15.5 * 32.0  # exact upward impulse vy = 15.5 m/s
    run_vx_px = 54.4 / 0.2  # 272 px/s full-speed horizontal run

    for aid in range(N_ACTIONS):
        slots = ccg10.CCG10_SLOTS[aid]
        px, py = float(x), float(y)
        cvx, cvy = float(vx) * 32.0, float(vy) * 32.0
        on_ground = bool(grounded)
        pj = bool(prohibit_jump)
        died = False

        for step_idx in range(max(1, int(horizon))):
            # Step 0 takes candidate action `aid`; step 1+ coasts neutrally (IDLE) to test landing safety
            cur_slots = slots if step_idx == 0 else ccg10.CCG10_SLOTS[0]
            for slot in cur_slots:
                keys = slot.split()
                up = "W" in keys
                left = "A" in keys
                right = "D" in keys
                for _ in range(2):
                    if not up:
                        pj = False
                    if up and on_ground and not pj:
                        cvy = jump_vy_px
                        on_ground = False
                        pj = True
                    if left:
                        cvx = -run_vx_px
                    elif right:
                        cvx = run_vx_px
                    else:
                        cvx *= max(0.0, 1.0 - 7.0 * dt)

                    if not on_ground:
                        cvy += gravity_px * dt

                    nx = max(TILE_PX, min(MAP_PX_W - TILE_PX, px + cvx * dt))
                    ny = max(TILE_PX, min(MAP_PX_H - TILE_PX, py + cvy * dt))

                    # Check feet tile (feet sit ~35 px below character center)
                    feet_c = max(0, min(MAP_W - 1, int(nx // TILE_PX)))
                    feet_r = max(0, min(MAP_H - 1, int((ny + 35.0) // TILE_PX)))
                    lq = int(liquid[feet_r, feet_c])
                    if lq != 0 and lq != safe_liq:
                        died = True
                        break
                    if solid[feet_r, feet_c] >= 0.5 and cvy >= 0.0:
                        ny = feet_r * TILE_PX - 35.0
                        cvy = 0.0
                        on_ground = True
                    else:
                        on_ground = False
                    px, py = nx, ny
                if died:
                    break
            if died:
                break
        if died:
            mask[aid] = 0.0

    if float(mask.sum()) <= 0.0:
        mask[:] = 1.0
    return mask


async def compute_safety_mask_browser(
    page: Any,
    role: str,
    *,
    partner_action: int = 0,
    horizon: int = 2,
) -> np.ndarray:
    """Exact 2-step `snapshot.js` safety mask inside the live Chromium Box2D engine.

    Captures an exact snapshot, tests each of the 10 CCG-10 actions for `horizon` steps
    (action `c` on step 0, `IDLE` on step 1..horizon-1) using `window.__semaBatchRollout`,
    restores the exact starting snapshot, and returns a float32 mask of shape (10,).
    """
    role_idx = 0 if role == "fb" else 1
    js = """([roleIdx, partnerAct, horizon]) => {
      const N = window.__semaSnapshot, B = window.__semaBatchRollout;
      const snapKey = "__sema_safety_mask_tmp";
      N.save(snapKey);
      const eps = [];
      for (let a = 0; a < 10; a++) {
        const seq = [];
        for (let t = 0; t < horizon; t++) {
          const act = t === 0 ? a : 0;
          seq.push(roleIdx === 0 ? [act, partnerAct] : [partnerAct, act]);
        }
        eps.push({ seed: a, actions: seq });
      }
      const res = B(null, { episodes: eps, maxSteps: horizon, from: snapKey });
      N.load(snapKey);
      N.drop(snapKey);
      return res.episodes.map(e => (e.outcome === "death" ? 0 : 1));
    }"""
    raw = await page.evaluate(js, [role_idx, int(partner_action), max(1, int(horizon))])
    mask = np.asarray(raw, dtype=np.float32)
    if mask.shape != (N_ACTIONS,) or float(mask.sum()) <= 0.0:
        return np.ones(N_ACTIONS, dtype=np.float32)
    return mask
