"""The rules of the `strict-v3` message protocol, once, for everything in Python that sends, checks or delivers messages.

They are those of `strictV3Legal`, `strictV3Send` and `strictV3Deliver` in tools/recorder/batch_rollout.js, where the Stage 0.5
teachers are trained; that code decides if the two differ (tests/test_strict_v3.py compares the logs in the game on all
training levels). Used by `sema_format.TaskQueue` (text), `teacher_obs.TeacherTaskQueue` (primitives) and
`gen_teacher_data.TeacherComm` (between the two).

  legal     Which of the 6 primitives a character may say now, and what each would be about.
  admit     What a message does when it arrives: a request opens a task, an answer or a release finds its task, or nothing.
  in_order  The messages of one step in the order of arrival: ACK and READY, then RELEASE, then NEED and HOLD.

A request is delivered with the place of the button or lever that has to be used: the group's first one on the map. Whoever hears it
sees the one nearest to itself (`Level.trigger`).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

NONE, NEED, HOLD, READY, RELEASE, ACK = range(6)
CAPACITY = 4                                               # open tasks of both together
COOLDOWN = 10                                              # steps before a character may ask about the same group again
RADIUS_PX = 192.0                                          # how far a character sees gates, unless the scenario says otherwise
MAP_PX = (1248.0, 928.0)
PULLEY = "pulley"
XY = tuple[float, float]
T = TypeVar("T")


# ------------------------------------------------------------------ the level

@dataclass(frozen=True)
class Group:
    triggers: tuple[XY, ...]                               # levers and buttons, in the order of the level
    gates: int                                             # doors, platforms, fans they move
    has_pusher: bool                                       # a button that works only while somebody stands on it


@dataclass(frozen=True)
class Level:
    groups: Mapping[int, Group]
    pulleys: tuple[XY, ...]
    devices: tuple[tuple[int | None, bool, XY], ...]       # (group, is a trigger, place on the map), in the order of the level

    def trigger(self, group: int | None, near: XY | None = None) -> XY | None:
        """resolveTriggerCoords(): the group's first trigger, or the one nearest to `near`."""
        g = self.groups.get(group) if group is not None else None
        if g is None or not g.triggers:
            return None
        return g.triggers[0] if near is None else min(g.triggers, key=lambda p: math.hypot(p[0] - near[0], p[1] - near[1]))


@lru_cache(maxsize=64)
def level_of(level: int) -> Level:
    """From the sidecar, which lists the devices in the order of the game's own list."""
    import sidecar_events as se

    groups: dict[int, dict[str, Any]] = {}
    pulleys, devices = [], []
    for d in se.load_sidecar(level).get("devices", ()):
        xy = (float(d["x"]), float(d["y"]))
        group = None if d.get("group") is None else int(d["group"])
        trig = d.get("role") == "trigger"
        devices.append((group, trig, xy))
        if d["type"] == "pulley":
            pulleys.append(xy)
        if group is None:
            continue
        g = groups.setdefault(group, {"triggers": [], "gates": 0, "has_pusher": False})
        if trig:
            g["triggers"].append(xy)
            g["has_pusher"] |= d["type"] == "pusher"
        else:
            g["gates"] += 1
    return Level({k: Group(tuple(g["triggers"]), g["gates"], g["has_pusher"]) for k, g in groups.items()}, tuple(pulleys), tuple(devices))


def gates_at(level: Level, places: Sequence[Sequence[float] | None] | None = None) -> list[tuple[int, XY]]:
    """`(group, place)` of everything that a trigger moves. `places`: where the devices are now, in the order of the level."""
    return [(g, tuple(places[i]) if places is not None and places[i] is not None else xy)
            for i, (g, trig, xy) in enumerate(level.devices) if g is not None and not trig]


def gates_seen(level: Level, mech: Mapping[str, Any]) -> list[tuple[int, XY]]:
    """`gates_at` from a recorder snapshot (`__semaMechanisms`), for tests and offline use: sprite positions, rounded to 0.1 px."""
    out = []
    for d in mech.get("devices") or ():
        group = d.get("g", d.get("group"))
        at = (d.get("x"), d.get("y"))
        if at[0] is None and "@" in str(d.get("id") or ""):         # no sprite: the place on the map, in the id
            at = str(d["id"]).partition("@")[2].split(",")
        if group is not None and at[0] is not None and not d.get("trig") and d.get("type") not in ("lever", "pusher", "button"):
            out.append((int(group), (float(at[0]), float(at[1]))))
    return out if mech.get("devices") else gates_at(level)


# ------------------------------------------------------------------ what may be said

@dataclass(frozen=True)
class Request:
    """What a NEED or HOLD would be about. A pulley has no group."""
    group: int | None
    xy: XY
    key: str                                               # of the cooldown


@dataclass(frozen=True)
class Legal:
    mask: int                                              # bit c: primitive c may be said
    need: Request | None = None
    hold: Request | None = None
    incoming: int | None = None                            # the task that READY and ACK answer
    outgoing: int | None = None                            # the task that RELEASE ends

    def allows(self, comm_id: int) -> bool:
        return bool(self.mask >> comm_id & 1)

    def request(self, comm_id: int) -> Request | None:
        return {NEED: self.need, HOLD: self.hold}.get(comm_id) if self.allows(comm_id) else None

    def ref(self, comm_id: int) -> int | None:
        return {READY: self.incoming, ACK: self.incoming, RELEASE: self.outgoing}.get(comm_id) if self.allows(comm_id) else None


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def legal(
    level: Level,
    role: str,
    pos: XY,
    gates: Iterable[tuple[int, XY]],
    open_tasks: Iterable[tuple[int, str, bool, bool]],
    sent: Mapping[str, int],
    step: int,
    *,
    frozen: bool = False,
    radius: float = RADIUS_PX,
    mech1: bool = False,
    dag_groups: Iterable[int | None] = (),
) -> Legal:
    """strictV3Legal(). Nothing here depends on the partner except its open task.

    `open_tasks`: `(number, who asked, acked, ready)`, oldest first. `sent`: when each cooldown key was last used.
    `mech1`: private delays are in play for `role`, so it may ask for a HOLD ahead of time, even while frozen itself.
    """
    tasks = list(open_tasks)
    inc = next((t for t in tasks if t[1] != role), None)
    out = next((t for t in tasks if t[1] == role), None)
    rested = lambda what: step - sent.get(f"{role}:{what}", -COOLDOWN) >= COOLDOWN  # noqa: E731
    need = hold = None
    if out is None and len(tasks) < CAPACITY:
        # The kernel takes the position back from the observation, which holds it as a float32 share of the map.
        px, py = (_f32(p / size) * size for p, size in zip(pos, MAP_PX))
        near_need, near_hold = (math.inf, None), (math.inf, None)
        for group, xy in () if frozen else gates:
            g = level.groups.get(group)
            dist = math.hypot(xy[0] - px, xy[1] - py)
            if g is None or not g.triggers or dist > radius or not rested(group):
                continue
            if dist < near_need[0]:
                near_need = (dist, group)
            if g.has_pusher and dist < near_hold[0]:
                near_hold = (dist, group)
        asked = near_hold[1]
        if asked is None and mech1:
            order = dict.fromkeys([*(g for g in dag_groups if g is not None), *sorted(level.groups)])
            asked = next((g for g in order if g in level.groups and level.groups[g].has_pusher and level.groups[g].gates and rested(g)), None)
            if asked is None and level.pulleys and rested(PULLEY):
                hold = Request(None, level.pulleys[0], f"{role}:{PULLEY}")
        if asked is not None:
            hold = Request(asked, level.trigger(asked), f"{role}:{asked}")
        if near_need[1] is not None:
            need = Request(near_need[1], level.trigger(near_need[1]), f"{role}:{near_need[1]}")
    mask = 1 | (need is not None) << NEED | (hold is not None) << HOLD | (out is not None) << RELEASE
    if inc is not None:
        mask |= (not inc[3]) << READY | (not inc[2]) << ACK
    return Legal(mask, need, hold, inc and inc[0], out and out[0])


def rules_for(conflict: Any, role: str, step: int) -> dict[str, Any]:
    """The arguments of `legal` that a `conflict_scenarios.ConflictConfig` (or None) decides."""
    if conflict is None:
        return {}
    return {"frozen": conflict.is_role_frozen(role, step), "radius": float(conflict.fog_radius_px),
            "mech1": conflict.effective_private_delay(role) > 0 or conflict.mechanism in ("mech1", "both")}


# ------------------------------------------------------------------ what a message does

_PHASE = {ACK: 0, READY: 0, RELEASE: 1, NEED: 2, HOLD: 2}


def in_order(messages: Iterable[T], comm_id: Callable[[T], int | None]) -> list[T]:
    """Answers before releases before requests, otherwise as sent: an answer still finds the task that ends in the same step."""
    return sorted(messages, key=lambda m: _PHASE.get(comm_id(m), 2))


def admit(comm_id: int, sender: str, ref: int | None, open_tasks: Mapping[int, str], capacity: int = CAPACITY) -> str:
    """strictV3Deliver() for one message; `open_tasks` maps numbers to who asked. "ok", or why nothing happens and nobody hears it:

    has_open  a request, but the sender still has one open;        full     a request, and no room;
    unknown   the task it names is not open;                       foreign  an answer to one's own task, or a release of the partner's.
    """
    if comm_id in (NEED, HOLD):
        return "has_open" if sender in open_tasks.values() else "full" if len(open_tasks) >= capacity else "ok"
    if ref not in open_tasks:
        return "unknown"
    return "ok" if (open_tasks[ref] == sender) == (comm_id == RELEASE) else "foreign"
