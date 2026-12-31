"""SEMA v3.1 Stage 0.5 Information-Shielded Teacher Observations, Centralized Critic State & Safety Mask.

Implements `docs/ARCHITECTURE_V3.md` §5.2 & §6.1:
  1. **Information-Shielded Decentralized Actor Observation `s_t^i`** (`OBS_DIM_V3 = 393`, float32):
     - `0..11`   (12): Own exact physics `(x, y, vx, vy, grounded, prohibitJump, runForce, onLiquid, onIce, isFb, facing, timeLeft)`
     - `12..19`  (8):  Own door `(dx, dy, open, up, prog)` + other door `(open, up, prog)` (fog-masked when Mech II hides other door)
     - `20..217` (198): `11x9` static Tiled terrain/hazard patch centered on self (99 solid + 99 liquid)
     - `218..357`(140): Up to 20 visible devices x 7 (respecting Mech II fog radius `R=6` tiles when enabled)
     - `358..373`(16): `TaskQueue` state `q_t^i` (zeroed when `comm_enabled=False`)
     - `374..382`(9):  the REPORT heard last: per group of the level +1 open / -1 closed / 0, then how fresh it is (zeroed likewise)
     - `383..392`(10): Current DAG stage waypoint & ego context (strictly partner-pos-free!)
     Without the 9 numbers of the report it is version 2 (`OBS_DIM_V2 = 384`), which only replays weights of before strict-v3.3.
     STRICTLY SHIELDS occluded partner's uncommunicated private coordinates `(x_{-i}, y_{-i}, vx_{-i}, vy_{-i}, ...)`!

  2. **Centralized 80-dim Joint Critic State `s_t^full`** (`CRITIC_STATE_DIM = 80`, float32):
     - Both players' exact physics, doors, mechanism states, joint DAG progress, TaskQueue, conflict state, and the REPORT each heard last.

  3. **2-Step `snapshot.js` Safety Mask Helper**:
     - Browser-exact 2-step lookahead via `window.__semaSnapshot` + `window.__semaBatchRollout`
     - Fast offline kinematic 2-step pool-death safety mask for unit testing & offline inference.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Sequence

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
import strict_v3 as sv  # noqa: E402

# ------------------------------------------------------------------ Dimensions & Constants

COMM_PRIMITIVES: tuple[str, ...] = sv.NAMES
COMM_ID_BY_NAME: dict[str, int] = {name: i for i, name in enumerate(COMM_PRIMITIVES)}
N_ACTIONS: int = 10
N_COMM: int = len(COMM_PRIMITIVES)
OUT_DIM: int = N_ACTIONS + N_COMM  # 17

OBS_DIM_V1: int = 358
TASK_QUEUE_DIM: int = 16
DAG_WAYPOINT_DIM: int = 10
OBS_DIM_V2: int = OBS_DIM_V1 + TASK_QUEUE_DIM + DAG_WAYPOINT_DIM  # 384
REPORT_SLOTS: int = 8                                      # one per group of the level, in the order of their numbers
REPORT_DIM: int = REPORT_SLOTS + 1                         # and how fresh the report is
REPORT_AT: int = OBS_DIM_V1 + TASK_QUEUE_DIM               # 374, right behind the TaskQueue
OBS_DIM_V3: int = OBS_DIM_V2 + REPORT_DIM                  # 393
WAYPOINT_AT: int = REPORT_AT + REPORT_DIM                  # 383: x and y of the waypoint, from the character
ACTOR_OBS_DIM: int = OBS_DIM_V3
CRITIC_STATE_DIM_V2: int = 64
CRITIC_STATE_DIM: int = CRITIC_STATE_DIM_V2 + 2 * REPORT_SLOTS  # 80


def heard_slice(obs_dim: int) -> slice:
    """The part of an observation that holds everything its character has heard: TaskQueue and, in version 3, the last report."""
    return slice(OBS_DIM_V1, REPORT_AT + (REPORT_DIM if obs_dim == OBS_DIM_V3 else 0))


def n_comm_of(obs_dim: int) -> int:
    """How many message primitives a network with this input has: 7, or the 6 of before strict-v3.3."""
    return N_COMM if obs_dim == OBS_DIM_V3 else N_COMM - 1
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


# ------------------------------------------------------------------ Teacher TaskQueue (7 primitives)

@dataclass
class QueueTask:
    """One open cooperative task in the asynchronous TeacherTaskQueue."""

    task_id: int
    sender: str  # "fb" | "wg"
    comm_id: int  # 1 (NEED) or 2 (HOLD)
    group: int | None
    target_xy: tuple[float, float]
    created_step: int                                      # when it was delivered
    acked: bool = False
    ready: bool = False
    zone: dict[str, Any] | None = None                     # what the sender has to pass before its RELEASE


@dataclass
class TeacherTaskQueue:
    """Asynchronous 1-step-delay TaskQueue over the 7 SEMA comm primitives.

    Primitives: 0:NONE, 1:NEED, 2:HOLD, 3:READY, 4:RELEASE, 5:ACK, 6:REPORT (no task).
    The rules are those of `strict_v3`, as in the kernel (`tools/recorder/batch_rollout.js`) and `sema_format.TaskQueue`.
    """

    capacity: int = 4
    delay: int = 1
    open_tasks: dict[int, QueueTask] = field(default_factory=dict)
    next_id: int = 1
    pending: list[dict[str, Any]] = field(default_factory=list)
    last_received: dict[str, dict[str, Any] | None] = field(default_factory=lambda: {"fb": None, "wg": None})
    log: list[dict[str, Any]] = field(default_factory=list)
    protocol: str = sv.PROTOCOL
    expired: list[dict[str, Any]] = field(default_factory=list)      # tasks that ended without a RELEASE; not messages
    said: dict[str, dict[int, tuple[bool, int]]] = field(default_factory=lambda: {"fb": {}, "wg": {}})  # own last report: group -> (open, step)
    heard: dict[str, dict[str, Any] | None] = field(default_factory=lambda: {"fb": None, "wg": None})   # the last report heard: {group, open, step}

    def send_primitive(
        self,
        sender: str,
        comm_id: int,
        step: int,
        *,
        group: int | None = None,
        target_xy: tuple[float, float] | None = None,
        ref_id: int | None = None,
        zone: dict[str, Any] | None = None,
        is_open: bool | None = None,
    ) -> None:
        """`zone`: that of the request (`strict_v3.Request.zone`). Whether a RELEASE may be said is up to the caller's mask."""
        cid = int(comm_id)
        if cid <= 0 or cid >= N_COMM:
            return
        if cid == sv.REPORT:
            if group is None or is_open is None:
                raise ValueError("a REPORT says which group and whether it is open")
            self.said[sender] = {**self.said[sender], int(group): (bool(is_open), int(step))}
        elif cid > sv.HOLD and ref_id is None:               # what it refers to is settled when it is said, as in strictV3Send()
            ref_id = next((n for n, tk in sorted(self.open_tasks.items()) if (tk.sender == sender) == (cid == sv.RELEASE)), None)
        self.pending.append(
            {
                "deliver_at": int(step) + self.delay,
                "sender": sender,
                "comm_id": cid,
                "group": group,
                "target_xy": target_xy,
                "ref_id": ref_id,
                "sent_step": int(step),
                "zone": zone,
                "open": is_open,
            }
        )

    def deliver(self, step: int) -> list[dict[str, Any]]:
        """Deliver all messages due at `step` (call once per step before building observations)."""
        t = int(step)
        due = [m for m in self.pending if m["deliver_at"] <= t]
        self.pending = [m for m in self.pending if m["deliver_at"] > t]
        delivered: list[dict[str, Any]] = []
        for m in sv.in_order(due, lambda m: m["comm_id"]):
            sender, cid, ref = m["sender"], m["comm_id"], m["ref_id"]
            receiver = "wg" if sender == "fb" else "fb"
            verdict = sv.admit(cid, sender, ref, {n: tk.sender for n, tk in self.open_tasks.items()}, self.capacity)
            rec = {
                "step": t,
                "sender": sender,
                "receiver": receiver,
                "comm_id": cid,
                "comm_name": COMM_PRIMITIVES[cid],
                "group": m["group"],
                "target_xy": m["target_xy"],
                "ref_id": ref,
            }
            if cid == sv.REPORT:                           # no task, and the last of the other messages stays what it was
                rec.update(event="report", open=bool(m["open"]))
                self.heard[receiver] = {"group": int(m["group"]), "open": bool(m["open"]), "step": t}
                self.log.append(rec)
                delivered.append(rec)
                continue
            if cid in (sv.NEED, sv.HOLD):
                rec["event"] = {"ok": "enqueued"}.get(verdict, f"rejected_{verdict}")
                if verdict == "ok":
                    ref = self.next_id
                    self.next_id += 1
                    txy = m["target_xy"] if m["target_xy"] is not None else (0.0, 0.0)
                    self.open_tasks[ref] = QueueTask(
                        task_id=ref,
                        sender=sender,
                        comm_id=cid,
                        group=m["group"],
                        target_xy=(float(txy[0]), float(txy[1])),
                        created_step=t,
                        zone=m["zone"],
                    )
            else:
                name = {sv.READY: "ready", sv.RELEASE: "released", sv.ACK: "ack"}[cid]
                rec["event"] = name + {"ok": "", "unknown": "_no_task", "foreign": "_self"}[verdict]
            if verdict in ("ok", "foreign"):
                rec["task_id"] = ref
            if verdict == "ok":
                if cid == sv.RELEASE:
                    del self.open_tasks[ref]
                elif cid == sv.READY:
                    self.open_tasks[ref].ready = True
                elif cid == sv.ACK:
                    self.open_tasks[ref].acked = True
                self.last_received[receiver] = rec         # a message without effect is not heard
            self.log.append(rec)
            delivered.append(rec)
        for n in sv.expired({n: tk.created_step for n, tk in self.open_tasks.items()}, t, self.protocol):
            tk = self.open_tasks.pop(n)
            self.expired.append({"step": t, "task_id": n, "sender": tk.sender, "comm_id": tk.comm_id, "group": tk.group})
        return delivered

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
            "report": self.heard.get(role),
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
        is_open: bool | None = None,
    ) -> str | None:
        """Render a discrete primitive `0..6` to a v3.1 SEMA message string parseable by `mech_validator`."""
        cid = int(comm_id)
        if cid == 0:
            return None
        name = COMM_PRIMITIVES[cid]
        if name in ("NEED", "HOLD", "REPORT"):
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
            return f"{name} {color} {obj} @{cx},{cy}" + ("" if name != "REPORT" else " open" if is_open else " closed")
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
    if 0 <= cid < sv.REPORT:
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


def report_slots(level: int, heard: dict[str, Any] | None) -> np.ndarray:
    """The 8 slots of the report heard last: 1 open, -1 closed, at the place of its group among those of the level; else 0."""
    vec = np.zeros(REPORT_SLOTS, dtype=np.float32)
    if heard:
        vec[sorted(sv.level_of(level).groups).index(int(heard["group"]))] = 1.0 if heard["open"] else -1.0
    return vec


def encode_report(level: int, heard: dict[str, Any] | None, step: int) -> np.ndarray:
    """Numbers 374..382 of the observation, as `withReport` in batch_rollout.js."""
    fresh = max(0.0, 1.0 - max(0, int(step) - int(heard["step"])) / 60.0) if heard else 0.0
    return np.append(report_slots(level, heard), np.float32(fresh))


def resolve_group_trigger_xy(
    level: int,
    group: int | None,
    ego_xy: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Resolve group `g` to its static map TRIGGER (lever/pusher) coordinates nearest to `ego_xy`.

    Pure static sidecar lookup — NEVER reads partner coordinates.
    """
    return None if group is None else sv.level_of(level).trigger(int(group), ego_xy)


def comm_mask_to_bool(mask_bits: int | np.ndarray) -> np.ndarray:
    """Convert uint8/int 7-bit `commMask` bitmask(s) into a `(..., 7)` boolean legality array."""
    arr = np.asarray(mask_bits, dtype=np.uint8)
    bits = np.uint8(1) << np.arange(N_COMM, dtype=np.uint8)
    return (arr[..., None] & bits) != 0


def apply_comm_mask_logits(logits: np.ndarray, mask_bits: int | np.ndarray) -> np.ndarray:
    """Mask illegal communication primitive logits to -1e9 (exact match to JS `strict-v3`)."""
    arr = np.asarray(logits, dtype=np.float32).copy()
    legal = comm_mask_to_bool(mask_bits)[..., : arr.shape[-1]]                 # 6 outputs: weights of before strict-v3.3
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
    """`strict_v3.legal` on a recorder snapshot: `(bitmask, details)`, where bit `c` is 1 iff primitive `c in 0..6` is legal.

    For tests and offline use. The recorder rounds positions to 0.1 px and gives the sprite's, not the body's; in the game
    `gen_teacher_data.TeacherComm.legal` uses the exact ones. NEVER reads partner coordinates or partner freeze delay.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"role must be 'fb' or 'wg', got {role!r}")
    if not comm_enabled or task_queue is None:
        return 1, {"need": None, "hold": None, "inc": None, "out": None, "report": None}
    lv = sv.level_of(level)
    own = (mech.get("chars") or {}).get(role) or {}
    pos = (own["x"], own["y"]) if own.get("x") is not None else se.load_sidecar(level)["spawn"][role]
    tasks = task_queue.open_tasks
    r = sv.legal(lv, role, (float(pos[0]), float(pos[1])), sv.gates_seen(lv, mech),
                 [(n, tk.sender, tk.acked, tk.ready, tk.zone) for n, tk in sorted(tasks.items())], cooldown_sent or {}, int(step),
                 protocol=task_queue.protocol, said=task_queue.said[role],
                 dag_groups=[nd.get("group") for nd in dag_nodes or ()], **sv.rules_for(conflict_cfg, role, int(step)))
    need, hold = ({"group": q.group, "target_xy": q.xy, "cooldown_key": q.key, "zone": q.zone} if q else None for q in (r.need, r.hold))
    return r.mask, {"need": need, "hold": hold, "inc": tasks.get(r.incoming), "out": tasks.get(r.outgoing),
                    "report": {"group": r.report[0], "is_open": r.report[1]} if r.report else None}


def audit_messages_orphan_rate(messages: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Audit a `strict-v3` message log `[[step, sender, cid, group, taskId], ...]` for orphan/protocol errors.

    An expired task is not in the log, so it stays open here (`open_remaining`); that no message refers to one is checked by
    check_strict_v3.py, which has the kernel's list of them."""
    open_tasks: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    orphans = 0
    total = len(messages)
    for idx, msg in enumerate(messages):
        if len(msg) < 5 or msg[4] is None:
            orphans += 1
            errors.append(f"msg[{idx}] missing taskId: {msg}")
            continue
        if int(msg[2]) == sv.REPORT:                       # [step, sender, 6, group, -1, open]: no task
            if msg[4] != -1 or len(msg) != 6 or msg[5] not in (0, 1):
                orphans += 1
                errors.append(f"msg[{idx}] malformed REPORT: {msg}")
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


def _velocity(char: dict[str, Any]) -> tuple[float, float]:
    """In map directions (right, down), as in the kernel: `__semaMechanisms` gives Box2D's, which point the other way."""
    return -float(char.get("vx") or 0.0), -float(char.get("vy") or 0.0)


def _device_xy(dev: dict[str, Any], level: int | None = None) -> tuple[float, float]:
    """Where a device of a recorder snapshot is. Levers, buttons and other devices without a sprite have no `x`, `y` there:
    then their place on the map, from the id "<type>@<x>,<y>" or by index from the sidecar. The kernel uses the body, a few px off."""
    if dev.get("x") is not None and dev.get("y") is not None:
        return float(dev["x"]), float(dev["y"])
    if "@" in str(dev.get("id") or ""):
        x, _, y = str(dev["id"]).partition("@")[2].partition(",")
        return float(x), float(y)
    if level is not None and dev.get("i") is not None:
        return sv.level_of(level).devices[int(dev["i"])][2]
    raise ValueError(f"no position for device {dev!r}")


IMPOSSIBLE = 10**6


def trigger_starts(level: int) -> dict[int, bool]:
    """Group -> whether one of its triggers is pressed when the level starts (configs/trigger_starts.json, training levels only)."""
    import batch_rollout as br

    out: dict[int, bool] = {}
    for r in br.trigger_starts()[level]:
        if r["group"] is not None:
            out[r["group"]] = out.get(r["group"], False) or bool(r["on"])
    return out


@lru_cache(maxsize=None)
def dag_nodes(level: int) -> tuple[dict, ...]:
    """The nodes that the kernel is given as `cfg.dagNodes`: one table for both."""
    import batch_rollout as br

    return tuple(br.serialize_dag_nodes(level))


def waypoint(role: str, nodes: Iterable[dict], cleared: frozenset[str], exit_xy: tuple[float, float]) -> tuple[tuple[float, float], str]:
    """Where `role` is sent and why ("exit", "trigger", "hold" or "pulley"), by the rule of `observeV2` in batch_rollout.js.

    The first node in the order of the table that is not cleared, whose predecessors all are and that is not the partner's. A group with
    several triggers always means the first one listed. `DAGPBRS.role_subgoal` (rewards, critics) chooses otherwise.
    """
    for n in nodes:
        if n["id"] in cleared or n["kind"] == "exit" or not all(p in cleared for p in n["preds"]):
            continue
        if n["op"] is None or n["op"] == ("fb", "wg").index(role):
            target = n["trig_xy"] or n[f"{role}_xy"]
            if target:
                return (target[0], target[1]), "hold" if n["is_hold"] else "pulley" if n["kind"] == "pulley_used" else "trigger"
    return exit_xy, "exit"


def _saw_triggers(memory: dict[str, dict], now: dict[int, bool], doors: dict[int, bool], initial: dict[int, bool],
                  start: bool = False) -> None:
    """What a character learns about a door out of its sight from the triggers it does see: `sawTriggers` in batch_rollout.js.

    A door is open while any trigger of its group is pressed, or the other way round (Mech II, theta = B); that never changes during a
    game. All sights so far are explained in both ways, w = 0 and w = 1 (turned round): `memory["turns"][g][w]` = the fewest turns of the
    triggers that this takes, `memory["was"][g][w]` = whether they are pressed after the last sight. A door out of view follows the
    triggers in view by the way with fewer turns; if both take as many, the memory stays as it is. All it needs besides the sights is
    `initial`: the groups with a trigger pressed when the level starts, a fact of the map (`trigger_starts`), the same whatever theta.
    `now`: True = a trigger in view is pressed, False = all triggers of the group are in view and none is; other groups are left out.
    `doors`: the doors in view (already in `memory["recv"]`). `start`: the first step of a level.
    """
    turns, was, recv = memory.setdefault("turns", {}), memory.setdefault("was", {}), memory["recv"]
    for g in {**now, **doors}:
        n, last = turns.setdefault(g, [0, 0]), was.setdefault(g, [int(initial.get(g, False))] * 2)
        for w in (0, 1):
            on = int(now[g]) if g in now else int(doors[g]) ^ w
            if g in now and g in doors and int(now[g]) ^ w != int(doors[g]):
                n[w] += IMPOSSIBLE
            if last[w] != on:
                n[w] += IMPOSSIBLE if start else 1
                last[w] = on
        if g not in doors and g in recv and n[0] != n[1]:
            recv[g] = bool(int(now[g]) ^ int(n[0] > n[1]))


def _visible_groups_from_mech(
    mech: dict[str, Any],
    own_pos: tuple[float, float],
    conflict_cfg: cs.ConflictConfig | None,
    memory: dict[str, dict[int, bool]] | None = None,
    level: int | None = None,
    start: bool = False,
    role: str | None = None,
) -> frozenset[int]:
    """Return active mechanism group IDs that are observable from `own_pos` (respects Mech I & II remote masking).

    `memory` (start with `{}`; one per character and episode) keeps every group as this character last saw it. Without it a
    lever pulled a moment ago counts as not pulled as soon as the fog hides it. `observeV2` in the kernel does the same.
    What the triggers in sight tell about a door out of sight: `_saw_triggers`. `start`: the first step of the level.
    Without `level` (made-up devices in tests) no trigger is pressed at the start. `role`: who looks; the scenario may hide more from it.
    """
    if conflict_cfg is None or not conflict_cfg.masks_remote_signals:
        on = {int(g): int(v) != 0 for g, v in (mech.get("groups") or {}).items()}    # whether a trigger is pressed
        on.update({int(d["g"]): int(d["state"]) != 0 for d in mech.get("devices") or () if d.get("g") is not None and not d.get("trig") and "state" in d})
        return frozenset(g for g, v in on.items() if v)    # what is open counts, not the position of its lever (theta = B)
    memory = {} if memory is None else memory
    trig, last_trig = {}, memory.setdefault("on", {})
    doors: dict[int, bool] = {}
    in_view, total = Counter(), Counter(int(d["g"]) for d in mech.get("devices") or () if d.get("g") is not None and d.get("trig"))
    recv = memory.setdefault("recv", {})   # a door in view says whether the group is open; its lever does not (Mech II, theta = B)
    for dev in mech.get("devices") or ():
        if dev.get("g") is None:
            continue
        if conflict_cfg.is_device_visible(own_pos, _device_xy(dev, level)) and not (
                role and conflict_cfg.hides(role, int(dev["g"]), bool(dev.get("trig")))):
            on = int(dev.get("state", 0)) != 0
            if not dev.get("trig") and "state" in dev:
                recv[int(dev["g"])] = on
                doors[int(dev["g"])] = on
            else:
                trig[int(dev["g"])] = trig.get(int(dev["g"]), False) or on
                in_view[int(dev["g"])] += 1
    _saw_triggers(memory, {g: on for g, on in trig.items() if on or in_view[g] >= total[g]}, doors,
                  trigger_starts(level) if level is not None else {}, start)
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
    version: int = 3,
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
        dag_pbrs_obj: Not used any more: the waypoint comes from the kernel's own table (`waypoint`).
        visible_cleared: Optional set of cleared DAG nodes observable by `role` (partner-pos-free).
        version: `3` (default) for the 393 numbers of strict-v3.3, `2` for the 384 of before it, `1` for the 358 of Stage 0.
        group_memory: Pass the same dict (first `{}`) at every step of an episode for this role: what it last saw of each
            mechanism group under fog. The Stage 0.5 teachers are trained with it.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"role must be 'fb' or 'wg', got {role!r}")

    dim = {1: OBS_DIM_V1, 2: OBS_DIM_V2, 3: OBS_DIM_V3}[version]
    x = np.zeros(dim, dtype=np.float32)

    sc = se.load_sidecar(level)
    chars = mech.get("chars") or {}
    # STRICT SHIELDING: read ONLY `chars[role]`, NEVER `chars[partner]`!
    own = chars.get(role) or {}
    spawn = sc["spawn"][role]
    px = float(own["x"]) if own.get("x") is not None else float(spawn[0])
    py = float(own["y"]) if own.get("y") is not None else float(spawn[1])
    vx, vy = _velocity(own)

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
        dx, dy = _device_xy(dev, level)
        grp = dev.get("g", dev.get("group"))
        if mask_remote and (((not fog_types or dtype in fog_types) and not conflict_cfg.is_device_visible((px, py), (dx, dy)))
                            or conflict_cfg.hides(role, grp, bool(dev.get("trig")))):
            # Occluded by Mech I remote masking or Mech II fog-of-war, or hidden by the rule -> zero out all 7 fields
            idx += 7
            continue
        x[idx] = float(DEVICE_TYPE_CODE.get(dtype, 0)) / 8.0
        x[idx + 1] = (dx - px) / MAP_PX_W
        x[idx + 2] = (dy - py) / MAP_PX_H
        x[idx + 3] = float(dev.get("state") or 0.0)
        if "p1" in dev and "p2" in dev and dev["p1"] and dev["p2"]:
            travel = (float(dev["p1"][1]) - float(dev["p2"][1])) / MAP_PX_H        # Box2D's y points the other way
        else:
            travel = float(dev.get("tr") or 0.0)
        x[idx + 4] = travel
        # The kernel has the body's angle. A sprite turns with it; the angle of a lever's joint has the other sign.
        angle_rad = math.radians(float(dev["a"])) if dev.get("a") is not None else -float(dev.get("ja") or 0.0)
        x[idx + 5] = angle_rad / math.pi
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
    at = REPORT_AT
    if version == 3:                                       # 374..382: the report heard last
        x[at:at + REPORT_DIM] = encode_report(level, q_summary.get("report") if comm_enabled and q_summary else None, step)
        at += REPORT_DIM

    # The last 10 (374..383, in version 3 383..392): Current DAG stage waypoint & ego context (strictly partner-pos-free; NEVER overwritten by incoming task!)
    vis_groups = _visible_groups_from_mech(mech, (px, py), conflict_cfg, group_memory, level, start=step == 0, role=role)
    # Held-out levels have no nodes here: the way point is then the own exit.
    nodes = dag_nodes(level) if level in dp.TRAIN_LEVELS else ()
    if visible_cleared is None:
        visible_cleared = frozenset(n["id"] for n in nodes if n["kind"] in ("group_on", "group_open") and n["group"] in vis_groups)
    (wp_x, wp_y), wp_kind = waypoint(role, nodes, visible_cleared, (own_dx, own_dy))
    wp_dist = math.hypot(wp_x - px, wp_y - py) / TILE_PX
    milestones = [n["id"] for n in nodes if n["milestone"]]
    stage_frac = sum(1 for nid in milestones if nid in visible_cleared) / len(milestones) if milestones else 0.0

    x[at] = (wp_x - px) / MAP_PX_W
    x[at + 1] = (wp_y - py) / MAP_PX_H
    x[at + 2] = min(2.0, wp_dist / 40.0)
    x[at + 3] = float(stage_frac)
    x[at + 4] = 1.0 if wp_kind == "exit" else 0.0
    x[at + 5] = 1.0 if wp_kind == "trigger" else 0.0
    x[at + 6] = 1.0 if wp_kind == "hold" else 0.0
    x[at + 7] = 1.0 if wp_kind == "pulley" else 0.0
    x[at + 8] = 1.0 if fog_on else 0.0
    x[at + 9] = 1.0 if (conflict_cfg is not None and conflict_cfg.is_role_frozen(role, step)) else 0.0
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
    """Build Centralized 80-dim Joint Critic State `s_t^full` (privileged, both players + devices + DAG).

    Layout (`CRITIC_STATE_DIM = 80`):
      - `0..11`  (12): Fireboy exact physics + own freeze rem + alive
      - `12..23` (12): Watergirl exact physics + own freeze rem + alive
      - `24..29` (6):  Both doors `(d1_open, d1_up, d1_prog, d2_open, d2_up, d2_prog)`
      - `30..45` (16): 8 group signals (`groups 0..7`) + 8 normalized device travel/state values
      - `46..53` (8):  Joint DAG progress `(cleared_frac, d_fb/40, d_wg/40, phi/10, fb_at_exit, wg_at_exit, frontier_frac, time_left)`
      - `54..63` (10): Joint TaskQueue & conflict private state `(open/4, fb_hold, wg_hold, fb_ack, wg_ack, fb_ready, wg_ready, tau_fb/60, tau_wg/60, phase_B)`
      - `64..79` (16): the slots of the REPORT that Fireboy, then Watergirl, heard last (`report_slots`), without its age
    """
    import door_state as ds
    import mech_validator as mv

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
        vx, vy = _velocity(c)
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
    raw_groups = mv.as_open(mech, conflict_cfg).get("groups") or {}        # 1: open, whatever the lever
    for g in range(8):
        s[30 + g] = 1.0 if int(raw_groups.get(str(g), raw_groups.get(g, 0))) != 0 else 0.0

    # 38..45: Up to 8 device travel/state summaries
    devs = list(mech.get("devices") or ())[:8]
    for i, dev in enumerate(devs):
        if "p1" in dev and "p2" in dev and dev["p1"] and dev["p2"]:
            val = (float(dev["p1"][1]) - float(dev["p2"][1])) / MAP_PX_H
        elif dev.get("tr") is not None:
            val = float(dev["tr"]) / 5.0
        else:
            val = float(dev.get("state") or 0.0)
        s[38 + i] = float(max(-2.0, min(2.0, val)))

    # 46..53: Joint DAG progress
    pbrs = dag_pbrs_obj
    if pbrs is None and level in dp.TRAIN_LEVELS:
        pbrs = ds.pbrs(level, mech, conflict=conflict_cfg)
    if pbrs is not None:
        st = dag_state
        if st is None:
            st = ds.dag_state(
                level,
                {"mechanisms": mech},
                conflict=conflict_cfg,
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
        for k, role in enumerate(("fb", "wg")):
            s[64 + REPORT_SLOTS * k:64 + REPORT_SLOTS * (k + 1)] = report_slots(level, task_queue.heard[role])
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
