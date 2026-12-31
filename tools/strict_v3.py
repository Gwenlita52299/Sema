"""The rules of the message protocol, once, for everything in Python that sends, checks or delivers messages.

They are those of `strictV3Legal`, `strictV3Send` and `strictV3Deliver` in tools/recorder/batch_rollout.js, where the Stage 0.5
teachers are trained; that code decides if the two differ (tests/test_strict_v3.py compares the logs in the game on all
training levels). Used by `sema_format.TaskQueue` (text), `teacher_obs.TeacherTaskQueue` (primitives) and
`gen_teacher_data.TeacherComm` (between the two).

  legal     Which of the 7 primitives a character may say now, and what each would be about.
  admit     What a message does when it arrives: a request opens a task, an answer or a release finds its task, or nothing.
  in_order  The messages of one step in the order of arrival: ACK and READY, then RELEASE, then NEED, HOLD and REPORT.

Three versions. `strict-v3.3` (PROTOCOL, since 2026-12-31) is that of all new training, data and evaluation. `strict-v3.2` (V32) and
`strict-v3` (OLD_PROTOCOL) only replay weights that were trained with them. In `strict-v3` a RELEASE was legal anywhere and a task stayed
open until its RELEASE. New in v3.2:

  RELEASE   Only for one's own open task, once one has passed what the task asked for (`crossed`): one now is more than
            CROSS_MARGIN_PX beyond it, seen from where one stood when one asked. That is the gate of the group nearest to that
            place, on the map (`zone_of`); the kernel gets the gates from here (`kernel_rules`) and `mech_validator` calls `crossed`.
  expiry    A task that is still open EXPIRY steps after its delivery is dropped, acknowledged or not, after the messages of
            that step. Nobody is told: it only leaves the list of open tasks.

New in v3.3:

  REPORT    "Group g is open / closed now", without being asked: no task, no answer. Only about a gate that the speaker sees now (within
            the radius of the protocol, not hidden from it by the scenario) and not while frozen; what it says is what that gate is. The
            same group in the same state only every COOLDOWN steps, a new state at once. Which group is not the speaker's choice
            (`reportable`). Whoever is told so hears it in the next step and keeps the last one.
  hidden    Whoever is not told about the gates of a group (`conflict_scenarios.hidden_by_rule`) cannot say anything that takes seeing
            them: no REPORT, no NEED, and no HOLD but the one of Mechanism I that needs no gate in sight.

REPORT says outright the one thing that the scenario hides. A team that wins with it has shown that the channel is of use; it has not shown
that it learned to ask and to answer.

A request is delivered with the place of the button or lever that has to be used: the group's first one on the map. Whoever hears it
sees the one nearest to itself (`Level.trigger`).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

NONE, NEED, HOLD, READY, RELEASE, ACK, REPORT = range(7)
NAMES = ("NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK", "REPORT")
CAPACITY = 4                                               # open tasks of both together
PROTOCOL, V32, OLD_PROTOCOL = "strict-v3.3", "strict-v3.2", "strict-v3"
OBS_VERSION = 3                                            # of the kernel's observation, with PROTOCOL and for players without messages
EXPIRY = 120                                               # steps a task stays open without a RELEASE; not to be tuned
CROSS_MARGIN_PX = 32.0
COOLDOWN = 10                                              # steps before a character may ask about the same group again, or report the same of it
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
    passages: Mapping[int | None, tuple[XY, ...]]          # `passages_of`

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
    return Level({k: Group(tuple(g["triggers"]), g["gates"], g["has_pusher"]) for k, g in groups.items()}, tuple(pulleys), tuple(devices),
                 passages_of(se.load_sidecar(level)))


# ------------------------------------------------------------------ passing what one asked for

def passages_of(sidecar: Mapping[str, Any]) -> dict[int | None, tuple[XY, ...]]:
    """What the asker of a task may have to pass: of a group its gates; of a pulley (None: it has no group) the pulley, at its
    place on the map, as `mech_validator` has always taken it."""
    out: dict[int | None, list[XY]] = {}
    for d in sidecar.get("devices", ()):
        if (d.get("group") is not None and d.get("role") != "trigger") or (d.get("group") is None and d.get("type") == "pulley"):
            out.setdefault(None if d.get("group") is None else int(d["group"]), []).append((float(d["x"]), float(d["y"])))
    return {g: tuple(xy) for g, xy in out.items()}


def side_of(gate: XY, at: XY) -> dict[str, Any]:
    """The `zone` of a task: a gate, and the side of it on which `at` is."""
    dx, dy = at[0] - gate[0], at[1] - gate[1]
    side = ("left" if dx < 0 else "right") if abs(dx) >= abs(dy) else ("above" if dy < 0 else "below")
    return {"x": float(gate[0]), "y": float(gate[1]), "side_before": side}


def zone_of(passages: Mapping[int | None, Sequence[XY]], group: int | None, at: XY) -> dict[str, Any] | None:
    """What somebody who asks for `group` at `at` has to pass: the nearest gate (the first of equals)."""
    gates = passages.get(group)
    return side_of(min(gates, key=lambda g: (g[0] - at[0]) * (g[0] - at[0]) + (g[1] - at[1]) * (g[1] - at[1])), at) if gates else None


def crossed(zone: Mapping[str, Any] | None, at: XY | None) -> bool:
    """Is the asker, now at `at`, beyond what it asked for? The only judgement of a RELEASE; the kernel's is `crossedZone`."""
    if zone is None or at is None:
        return False
    x, y, side = float(zone["x"]), float(zone["y"]), zone.get("side_before", "left")
    return (at[0] >= x + CROSS_MARGIN_PX if side == "left" else at[0] <= x - CROSS_MARGIN_PX if side == "right"
            else at[1] <= y - CROSS_MARGIN_PX if side == "below" else at[1] >= y + CROSS_MARGIN_PX)


def kernel_rules(level: int) -> dict[str, Any]:
    """`cfg.rules` of batch_rollout.js, which it needs for PROTOCOL and V32: the numbers and the gates, so that both use the same."""
    passages = level_of(level).passages
    return {"expiry": EXPIRY, "margin": CROSS_MARGIN_PX, "pulley": passages.get(None, ()),
            "gates": {str(g): xy for g, xy in passages.items() if g is not None}}


def kernel_config(level: int, protocol: str | None) -> dict[str, Any]:
    """The entries of a kernel configuration that choose the protocol, and the observation that goes with it; none for players without
    messages (None), whose caller says which observation they have."""
    if protocol is None:
        return {}
    if protocol not in (PROTOCOL, V32, OLD_PROTOCOL):
        raise ValueError(f"unknown message protocol {protocol!r}")
    return {"protocol": protocol, "obsVersion": OBS_VERSION if protocol == PROTOCOL else 2,
            **({} if protocol == OLD_PROTOCOL else {"rules": kernel_rules(level)})}


Gate = tuple[int, XY, bool]                                # (group, place now, open now)


def gates_at(level: Level, places: Sequence[Sequence[float] | None] | None = None, states: Sequence[Any] | None = None) -> list[Gate]:
    """Everything that a trigger moves. `places`, `states`: where the devices are now and whether they are open, in the order of the level."""
    return [(g, tuple(places[i]) if places is not None and places[i] is not None else xy, bool(states[i]) if states is not None else False)
            for i, (g, trig, xy) in enumerate(level.devices) if g is not None and not trig]


def gates_seen(level: Level, mech: Mapping[str, Any]) -> list[Gate]:
    """`gates_at` from a recorder snapshot (`__semaMechanisms`), for tests and offline use: sprite positions, rounded to 0.1 px."""
    out = []
    for d in mech.get("devices") or ():
        group = d.get("g", d.get("group"))
        at = (d.get("x"), d.get("y"))
        if at[0] is None and "@" in str(d.get("id") or ""):         # no sprite: the place on the map, in the id
            at = str(d["id"]).partition("@")[2].split(",")
        if group is not None and at[0] is not None and not d.get("trig") and d.get("type") not in ("lever", "pusher", "button"):
            out.append((int(group), (float(at[0]), float(at[1])), bool(d.get("state"))))
    return out if mech.get("devices") else gates_at(level)


# ------------------------------------------------------------------ what may be said

@dataclass(frozen=True)
class Request:
    """What a NEED or HOLD would be about. A pulley has no group."""
    group: int | None
    xy: XY
    key: str                                               # of the cooldown
    zone: Mapping[str, Any] | None = None                  # what has to be passed before the RELEASE


@dataclass(frozen=True)
class Legal:
    mask: int                                              # bit c: primitive c may be said
    need: Request | None = None
    hold: Request | None = None
    incoming: int | None = None                            # the task that READY and ACK answer
    outgoing: int | None = None                            # the task that RELEASE ends
    report: tuple[int, bool, XY] | None = None             # what REPORT would say: group, open, and the place of that gate

    def allows(self, comm_id: int) -> bool:
        return bool(self.mask >> comm_id & 1)

    def request(self, comm_id: int) -> Request | None:
        return {NEED: self.need, HOLD: self.hold}.get(comm_id) if self.allows(comm_id) else None

    def ref(self, comm_id: int) -> int | None:
        return {READY: self.incoming, ACK: self.incoming, RELEASE: self.outgoing}.get(comm_id) if self.allows(comm_id) else None


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def reportable(gates: Iterable[Gate], pos: XY, said: Mapping[int, tuple[bool, int]], step: int, hidden: Iterable[int] = (),
               radius: float = RADIUS_PX) -> tuple[int, bool, XY] | None:
    """`reportable()` of the kernel: what a REPORT would say now, or None. `gates`: only of groups with a trigger. `said`: group ->
    (open, step) of one's own last report about it.

    Of a group the nearest gate counts. First the groups that one has not reported yet or whose state is no longer the one reported, then
    the nearest, then the smaller number. Nothing here knows which group is turned round or hidden from the partner."""
    near: dict[int, tuple[float, bool, XY]] = {}
    for group, xy, is_open in gates:
        dist = math.hypot(xy[0] - pos[0], xy[1] - pos[1])
        if group not in hidden and dist <= radius and (group not in near or dist < near[group][0]):
            near[group] = (dist, bool(is_open), xy)
    free = []
    for group, (dist, is_open, xy) in near.items():
        known = group in said and bool(said[group][0]) == is_open
        if not (known and step - said[group][1] < COOLDOWN):
            free.append((known, dist, group, is_open, xy))
    return min(free)[2:] if free else None


def legal(
    level: Level,
    role: str,
    pos: XY,
    gates: Iterable[Gate],
    open_tasks: Iterable[tuple[int, str, bool, bool, Mapping[str, Any] | None]],
    sent: Mapping[str, int],
    step: int,
    *,
    frozen: bool = False,
    radius: float = RADIUS_PX,
    mech1: bool = False,
    dag_groups: Iterable[int | None] = (),
    protocol: str = PROTOCOL,
    said: Mapping[int, tuple[bool, int]] | None = None,
    hidden: Iterable[int] = (),
) -> Legal:
    """strictV3Legal(). Nothing here depends on the partner except its open task.

    `open_tasks`: `(number, who asked, acked, ready, zone)`, oldest first; the zone is that of the request (`Request.zone`). `sent`: when each cooldown key was last used.
    `mech1`: private delays are in play for `role`, so it may ask for a HOLD ahead of time, even while frozen itself.
    `said`: `role`'s own last reports, as for `reportable`. `hidden`: the groups whose gates it is not told about.
    """
    tasks, hidden = list(open_tasks), frozenset(hidden)
    gates = [z for z in gates if z[0] not in hidden and z[0] in level.groups and level.groups[z[0]].triggers]
    inc = next((t for t in tasks if t[1] != role), None)
    out = next((t for t in tasks if t[1] == role), None)
    rested = lambda what: step - sent.get(f"{role}:{what}", -COOLDOWN) >= COOLDOWN  # noqa: E731
    # The kernel takes the position back from the observation, which holds it as a float32 share of the map.
    px, py = (_f32(p / size) * size for p, size in zip(pos, MAP_PX))
    ask = lambda group, xy, what: Request(group, xy, f"{role}:{what}", zone_of(level.passages, group, (px, py)))  # noqa: E731
    need = hold = None
    if out is None and len(tasks) < CAPACITY:
        near_need, near_hold = (math.inf, None), (math.inf, None)
        for group, xy, _ in () if frozen else gates:
            g = level.groups[group]
            dist = math.hypot(xy[0] - px, xy[1] - py)
            if dist > radius or not rested(group):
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
                hold = ask(None, level.pulleys[0], PULLEY)
        if asked is not None:
            hold = ask(asked, level.trigger(asked), asked)
        if near_need[1] is not None:
            need = ask(near_need[1], level.trigger(near_need[1]), near_need[1])
    mask = 1 | (need is not None) << NEED | (hold is not None) << HOLD
    if out is not None:
        mask |= (protocol == OLD_PROTOCOL or crossed(out[4], (px, py))) << RELEASE
    if inc is not None:
        mask |= (not inc[3]) << READY | (not inc[2]) << ACK
    report = reportable(gates, (px, py), said or {}, step, (), radius) if protocol == PROTOCOL and not frozen else None
    mask |= (report is not None) << REPORT
    return Legal(mask, need, hold, inc and inc[0], out and out[0], report)


def rules_for(conflict: Any, role: str, step: int) -> dict[str, Any]:
    """The arguments of `legal` that a `conflict_scenarios.ConflictConfig` (or None) decides."""
    if conflict is None:
        return {}
    return {"frozen": conflict.is_role_frozen(role, step), "radius": float(conflict.fog_radius_px),
            "mech1": conflict.effective_private_delay(role) > 0 or conflict.mechanism in ("mech1", "both"), "hidden": conflict.hidden_gates(role)}


# ------------------------------------------------------------------ what a message does

_PHASE = {ACK: 0, READY: 0, RELEASE: 1, NEED: 2, HOLD: 2, REPORT: 2}


def in_order(messages: Iterable[T], comm_id: Callable[[T], int | None]) -> list[T]:
    """Answers before releases before requests, otherwise as sent: an answer still finds the task that ends in the same step."""
    return sorted(messages, key=lambda m: _PHASE.get(comm_id(m), 2))


def admit(comm_id: int, sender: str, ref: int | None, open_tasks: Mapping[int, str], capacity: int = CAPACITY) -> str:
    """strictV3Deliver() for one message; `open_tasks` maps numbers to who asked. "ok", or why nothing happens and nobody hears it:

    has_open  a request, but the sender still has one open;        full     a request, and no room;
    unknown   the task it names is not open;                       foreign  an answer to one's own task, or a release of the partner's.
    """
    if comm_id == REPORT:                                  # opens no task and answers none
        return "ok"
    if comm_id in (NEED, HOLD):
        return "has_open" if sender in open_tasks.values() else "full" if len(open_tasks) >= capacity else "ok"
    if ref not in open_tasks:
        return "unknown"
    return "ok" if (open_tasks[ref] == sender) == (comm_id == RELEASE) else "foreign"


def expired(opened: Mapping[int, int], step: int, protocol: str = PROTOCOL) -> list[int]:
    """Which open tasks (number -> step of delivery) end now without a RELEASE; to be asked after the messages of `step`."""
    return [] if protocol == OLD_PROTOCOL else sorted(n for n, at in opened.items() if step - at >= EXPIRY)
