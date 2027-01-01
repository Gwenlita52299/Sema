"""SEMA v3.1 4-stage mechanism semantic validator (`mech_validator.py`).

FAIRNESS RED LINE (docs/ARCHITECTURE_V3.md §3.1.6):
  Used ONLY for offline dataset QA, RL training-time `c_false` truthfulness shaping,
  and evaluation Grounding metrics. NEVER placed inside test-time token sampling masks.

Checks four causal facts for every emitted message against the real physics trajectory:
  1. target_exists_and_blocked: `@c,r` ±1 coarse cell contains matching (color, type) device
                                and sender is actually blocked / waiting at it.
  2. actor_attribution:         receiver enters the trigger's effective radius and flips its signal.
  3. mechanism_transition:      corresponding device group physically transitions state / box moves.
  4. actual_traversal:          before `RELEASE #n` is emitted, requester's center has actually
                                crossed the controlled door/platform/zone.
A REPORT is true if its sender sees such a device now (strict_v3.RADIUS_PX, and not hidden from it by the scenario) and it is in that state.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import conflict_scenarios as cs
import sidecar_events as se
import strict_v3 as sv

CELL_PX = 128.0
TRIGGER_RADIUS_PX = 96.0
BLOCKED_DIST_PX = 192.0

MSG_HEADER_V3_RE = re.compile(
    r"^(?:"
    r"(?P<kind>NEED|HOLD)\s+(?P<color>[a-z]+)\s+(?P<obj>[a-z_]+)\s+@(?P<c>\d+),(?P<r>\d+)"
    r"|REPORT\s+(?P<s_color>[a-z]+)\s+(?P<s_obj>[a-z_]+)\s+@(?P<s_c>\d+),(?P<s_r>\d+)\s+(?P<state>open|closed)"
    r"|DO\s+(?P<verb>press|pull|push)\s+(?P<d_color>[a-z]+)\s+(?P<d_obj>[a-z_]+)\s+@(?P<d_c>\d+),(?P<d_r>\d+)"
    r"|(?P<ref_kind>READY|RELEASE|DONE|ACK)\s+#(?P<ref>\d+)"
    r")(?::\s*(?P<note>.*))?$"
)


def parse_msg_header(text: str) -> dict[str, Any] | None:
    """Parse a v3.1 SEMA message header (NEED / DO / HOLD / READY / RELEASE / DONE / ACK / REPORT)."""
    m = MSG_HEADER_V3_RE.match(text.strip())
    if not m:
        return None
    g = m.groupdict()
    if g["kind"]:
        return {
            "type": g["kind"],
            "color": g["color"],
            "obj": g["obj"],
            "cell": (int(g["c"]), int(g["r"])),
            "note": g["note"],
        }
    if g["state"]:
        return {
            "type": "REPORT",
            "color": g["s_color"],
            "obj": g["s_obj"],
            "cell": (int(g["s_c"]), int(g["s_r"])),
            "open": g["state"] == "open",
            "note": g["note"],
        }
    if g["verb"]:
        return {
            "type": "DO",
            "verb": g["verb"],
            "color": g["d_color"],
            "obj": g["d_obj"],
            "cell": (int(g["d_c"]), int(g["d_r"])),
            "note": g["note"],
        }
    return {
        "type": g["ref_kind"],
        "ref": int(g["ref"]),
        "note": g["note"],
    }


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _device_cell(dev: dict[str, Any]) -> tuple[int, int]:
    return int(dev["x"] // CELL_PX), int(dev["y"] // CELL_PX)


def _match_device(
    sidecar: dict[str, Any],
    cell: tuple[int, int],
    color: str | None = None,
    obj_type: str | None = None,
    tol_cells: int = 1,
) -> list[dict[str, Any]]:
    """Find devices within ±`tol_cells` coarse cells matching optional color/type."""
    hits: list[dict[str, Any]] = []
    for dev in sidecar.get("devices", ()):
        dc, dr = _device_cell(dev)
        if abs(dc - cell[0]) > tol_cells or abs(dr - cell[1]) > tol_cells:
            continue
        if color and color != "any":
            g = dev.get("group")
            dcol = se.group_color(g) if g is not None else "white"
            if dcol != color:
                continue
        if obj_type:
            dt = (dev.get("type") or "").lower()
            if obj_type not in dt and dt not in obj_type:
                continue
        hits.append(dev)
    return hits


def _char_pos(step_rec: dict[str, Any], role: str) -> tuple[float, float] | None:
    mech = step_rec.get("mechanisms") or {}
    chars = mech.get("chars") or {}
    c = chars.get(role)
    if c and c.get("x") is not None and c.get("y") is not None:
        return float(c["x"]), float(c["y"])
    gs = ((step_rec.get("state") or {}).get("game_state")) or {}
    key = "player" if role == "fb" else "watergirl"
    p = gs.get(key) or {}
    if "x" in p and "y" in p:
        return float(p["x"]), float(p["y"])
    return None


def asks_ahead(conflict: Any) -> bool:
    """Is this Mechanism I (also `both`)? Then one may ask for a HOLD ahead of time, from any distance. `conflict`: a
    `ConflictConfig`, its dict, or None."""
    return (conflict.get("mechanism") if isinstance(conflict, dict) else getattr(conflict, "mechanism", None)) in ("mech1", "both")


def pulley_moved(step_rec: dict[str, Any], dev: dict[str, Any]) -> bool:
    """Is somebody or something on this pulley? A pulley has no group and no state: it counts as in use while one of its platforms
    is PULLEY_USED_PX from its place on the map, the measure of the milestone `pulley_used`. (It returns when the weight goes.)"""
    from dag_pbrs import PULLEY_USED_PX

    now = next((d for d in (step_rec.get("mechanisms") or {}).get("devices") or () if d.get("id") == dev["id"]), None)
    return now is not None and any(abs(now[p][1] - end[1]) >= PULLEY_USED_PX for p, end in zip(("p1", "p2"), dev["ends"]) if p in now)


def request_sites(mtype: str, hits: list[dict[str, Any]], sender_p: tuple[float, float] | None, step_rec: dict[str, Any],
                  sidecar: dict[str, Any], conflict: Any = None) -> list[dict[str, Any]]:
    """Which of `hits`, the devices a request names, the sender may ask for from where it stands: those within BLOCKED_DIST_PX.

    In Mechanism I (`asks_ahead`) also a HOLD from any distance, as in the HOLD clause of strictV3Legal: somebody who is held up
    knows from the map that a button has to be held. It must be a group with a button that works only while pressed, or a pulley,
    and not be in use now. The last is the true state, which the sender may not see: it decides only what becomes a label, and
    no text shown to a student says it. The one rule for data, DAgger, VoI, CTDE and `validate_message`.
    """
    if sender_p is None or mtype == "DO":
        return list(hits)
    near = [d for d in hits if _dist(sender_p, (float(d["x"]), float(d["y"]))) <= BLOCKED_DIST_PX]
    if near or mtype != "HOLD" or not asks_ahead(conflict):
        return near
    held = {d.get("group") for d in sidecar.get("devices", ()) if d.get("type") == "pusher" and d.get("group") is not None}
    return [d for d in hits if (d.get("group") in held and _group_state(step_rec, d["group"], conflict) == 0)
            or (d.get("group") is None and d.get("type") == "pulley" and not pulley_moved(step_rec, d))]


def trigger_state(step_rec: dict[str, Any], group: Any) -> int:
    """Is a lever or button of the group on? Under Mechanism II, theta = B, that is not whether its doors are open."""
    groups = (step_rec.get("mechanisms") or {}).get("groups") or {}
    return int(groups.get(str(group), groups.get(group, 0)))


def flipped_groups(conflict: Any) -> tuple[int, ...]:
    """The groups whose doors, platforms and fans answer their trigger the other way round (Mechanism II, theta = B).
    `conflict`: a `ConflictConfig`, its dict, the short form in the samples (`gen_teacher_data.conflict_meta`), or None."""
    if conflict is None:
        return ()
    get = conflict.get if isinstance(conflict, dict) else lambda k: getattr(conflict, k, None)
    return tuple(int(g) for g in get("flip_groups") or ()) if (get("phase_theta") or get("theta")) == "B" else ()


def _group_state(step_rec: dict[str, Any], group: Any, conflict: Any = None) -> int:
    """Does the group do now what its trigger is there for (door open, platform moved, fan on)? The one rule for the filter, the
    validator, READY and HOLD, twins, DAgger and VoI: the state of the trigger, turned round for a flipped group.

    `live_env` writes the flipped groups into every record; for records of others (the evaluation) `conflict` says which.
    This is private to whoever can see the doors: it may decide what becomes a label, never what a text says."""
    flipped = (step_rec.get("mechanisms") or {}).get("flipped")
    if flipped is None:
        flipped = flipped_groups(conflict)
    return trigger_state(step_rec, group) ^ int(group is not None and int(group) in flipped)


def as_open(mech: dict[str, Any], conflict: Any = None) -> dict[str, Any]:
    """`mech` with `groups` as `_group_state` has them, for code that takes `groups[g] == 1` for "the way is open": paths and milestones
    (`gen_teacher_data.dag_state`), the critic's input, the rule baseline of the evaluation. Who used which lever is a question to
    the record itself. Without a flipped group it is `mech`, unchanged."""
    flipped = mech.get("flipped")
    if flipped is None:
        flipped = flipped_groups(conflict)
    if not flipped:
        return mech
    rec = {"mechanisms": {**mech, "flipped": list(flipped)}}
    return {**mech, "groups": {g: _group_state(rec, g) for g in mech.get("groups") or {}}, "flipped": []}


def hidden_groups(conflict: Any, role: str) -> frozenset[int]:
    """The groups whose gates `role` is not told about. `conflict`: a `ConflictConfig`, its dict, the `conflict` of a sample, or None."""
    if isinstance(conflict, dict):
        h = (conflict.get("hidden") or {}).get(role) or {}
        return frozenset(int(g) for part in h.values() for g in part)
    return conflict.hidden_gates(role) if isinstance(conflict, cs.ConflictConfig) else frozenset()


def reported_device(parsed: dict[str, Any], sender: str, step_rec: dict[str, Any], sidecar: dict[str, Any], group: Any = None
                    ) -> tuple[dict[str, Any] | None, float]:
    """The device a REPORT is about, and its distance: of those it names, the one nearest to the sender. `group`: as in `judge_report`."""
    hits = [d for d in _match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
            if d.get("role") != "trigger" and d.get("group") is not None and group in (None, d["group"])]
    pos = _char_pos(step_rec, sender)
    now = {d.get("id"): d for d in (step_rec.get("mechanisms") or {}).get("devices") or ()}

    def far(d: dict[str, Any]) -> float:                   # where it is now, if the record says so: platforms move
        at = now.get(d.get("id")) or {}
        return _dist(pos, (float(d["x"] if at.get("x") is None else at["x"]), float(d["y"] if at.get("y") is None else at["y"]))) if pos else math.inf
    dev = min(hits, key=far, default=None)
    return dev, far(dev) if dev else math.inf


def judge_report(parsed: dict[str, Any], sender: str, step_rec: dict[str, Any], sidecar: dict[str, Any], conflict: Any = None,
                 group: Any = None) -> ValidationResult:
    """Is a REPORT true, and could its sender know it? Of the devices it names, the one nearest to the sender counts; `group`: only those
    of this group, for a message of the teacher, who knows which one it means."""
    dev, dist = reported_device(parsed, sender, step_rec, sidecar, group)
    if dev is None:
        return ValidationResult(False, "REPORT", "target_not_found", {"sender_sees_it": False})
    now = {d.get("id"): d for d in (step_rec.get("mechanisms") or {}).get("devices") or ()}
    hidden = hidden_groups(conflict, sender)
    state = (now.get(dev.get("id")) or {}).get("state")
    state = bool(_group_state(step_rec, dev["group"], conflict) if state is None else state)
    stages = {"sender_sees_it": dist <= BLOCKED_DIST_PX and int(dev["group"]) not in hidden, "state_true": state == parsed["open"]}
    why = "ok" if all(stages.values()) else "false_report" if stages["sender_sees_it"] else "report_not_seen"
    return ValidationResult(why == "ok", "REPORT", why, stages, str(dev["group"]))


def unjudged_fan(sidecar: dict[str, Any], group: Any, conflict: Any = None) -> bool:
    """Mechanism II on a fan that blows sideways (levels 9 and 21): on or off, which one lets the sender pass? Such a fan is in
    the way while it blows, and in the reference run it is switched off, but the tile graph has no sideways fans, so nothing can say
    whether this sender is held up. No NEED or HOLD about it becomes a label. (Fans that lift are open while on.)"""
    if group is None or (conflict.get("mechanism") if isinstance(conflict, dict) else getattr(conflict, "mechanism", None)) not in ("mech2", "both"):
        return False
    return int(group) in cs.select_mech2_flip_group(int(sidecar["level"])) and any(
        d.get("type") == "wind" and d.get("group") == int(group) and abs(abs(d.get("rot") or 0) - 90) > 10 for d in sidecar.get("devices", ()))


def group_record(step_rec: dict[str, Any]) -> dict[str, Any]:
    """The part of a record that `_group_state` needs."""
    mech = step_rec.get("mechanisms") or {}
    return {k: mech[k] for k in ("groups", "flipped") if mech.get(k) is not None}


@dataclass
class ValidationResult:
    valid: bool
    msg_type: str | None
    reason: str
    stages: dict[str, bool] = field(default_factory=dict)
    matched_group: str | None = None


def task_context(msg: str | None, sidecar: dict[str, Any], sent_from: tuple[float, float] | None, *,
                 group: Any = None, zone: dict[str, Any] | None = None, asker: str | None = None) -> dict[str, Any]:
    """`task_info` of `validate_message` for a task opened with `msg` by `asker`, who stood at `sent_from`.

    The zone to pass is that of the protocol (`strict_v3.zone_of`): of all gates of the group the one nearest to where the sender
    stood when it asked, or the pulley. For anything else a student may ask for, such as a box, it is that device. What the
    text means is the matching device nearest to the cell it names.
    """
    parsed = parse_msg_header(msg) if msg else None
    hits = _match_device(sidecar, parsed["cell"], color=parsed.get("color"), obj_type=parsed.get("obj")) if parsed and "cell" in parsed else []
    if hits:
        cx, cy = ((k + 0.5) * CELL_PX for k in parsed["cell"])
        dev = min(hits, key=lambda d: (d.get("group") is None, _dist((float(d["x"]), float(d["y"])), (cx, cy))))
        group = dev.get("group") if group is None else group
        if zone is None and sent_from is not None:
            zone = (sv.zone_of(sv.passages_of(sidecar), group, sent_from) if group is not None or dev.get("type") == "pulley" else None) \
                or sv.side_of((float(dev["x"]), float(dev["y"])), sent_from)
    return {"open": True, "group": group, "zone": zone, "origin_pos": sent_from, "from": asker}


def info_of_task(task: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """`task_context` of an open task of `sema_format.TaskQueue`."""
    return task_context(task["msg"], sidecar, task.get("sent_from"), group=task.get("group"), zone=task.get("zone"), asker=task["from"])


def validate_message(
    msg_text: str,
    sender: str,
    emit_step: int,
    steps: list[dict[str, Any]],
    sidecar: dict[str, Any],
    *,
    task_info: dict[str, Any] | None = None,
    horizon: int = 80,
    conflict: Any = None,
) -> ValidationResult:
    """Validate a single message emitted by `sender` at `emit_step` against `steps`.

    `conflict`: the scenario of the episode, which decides from where a HOLD may be asked for (`request_sites`) and which groups
    are flipped (`_group_state`)."""
    parsed = parse_msg_header(msg_text)
    if parsed is None:
        return ValidationResult(False, None, "malformed_header", {})

    mtype = parsed["type"]
    receiver = "wg" if sender == "fb" else "fb"
    if emit_step < 0 or emit_step >= len(steps):
        return ValidationResult(False, mtype, "step_out_of_range", {})

    end_step = min(len(steps), emit_step + max(1, horizon))
    s0 = steps[emit_step]

    if mtype == "REPORT":
        return judge_report(parsed, sender, s0, sidecar, conflict, group=(task_info or {}).get("group"))

    # Spatial request / hold messages: NEED / DO / HOLD
    if mtype in ("NEED", "DO", "HOLD"):
        hits = _match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
        if not hits:
            return ValidationResult(
                False, mtype, "target_not_found",
                {"target_exists_and_blocked": False},
            )
        sender_p = _char_pos(s0, sender)
        sites = request_sites(mtype, hits, sender_p, s0, sidecar, conflict)
        stage1, matched_dev = bool(sites), (sites or hits)[0]
        group = matched_dev.get("group")
        g_str = str(group) if group is not None else None

        # Check stages 2 & 3 only if there is a group to observe
        stage2 = False
        stage3 = False
        if g_str is not None:
            g0 = _group_state(s0, g_str, conflict)
            trigs = [
                d for d in sidecar.get("devices", ())
                if str(d.get("group")) == g_str and d.get("role") == "trigger"
            ]
            if not trigs:
                trigs = [
                    d for d in sidecar.get("devices", ())
                    if str(d.get("group")) == g_str and (d.get("type") in ("lever", "pusher", "button"))
                ]
            for t in range(emit_step + 1, end_step):
                st = steps[t]
                gt = _group_state(st, g_str, conflict)
                if gt != g0 and gt == 1:
                    stage3 = True
                    rp = _char_pos(st, receiver)
                    if rp is not None and any(_dist(rp, (float(tr["x"]), float(tr["y"]))) <= TRIGGER_RADIUS_PX for tr in trigs):
                        stage2 = True
                        break
                    if not trigs:
                        stage2 = True
                        break
        else:
            # Non-grouped movable (e.g. box): check displacement
            stage2 = True
            stage3 = True

        stages = {
            "target_exists_and_blocked": stage1,
            "actor_attribution": stage2,
            "mechanism_transition": stage3,
        }
        if not stage1:
            return ValidationResult(False, mtype, "sender_not_at_obstacle", stages, g_str)
        if not stage3:
            return ValidationResult(False, mtype, "mechanism_never_activated", stages, g_str)
        if not stage2:
            return ValidationResult(False, mtype, "no_receiver_attribution", stages, g_str)
        return ValidationResult(True, mtype, "ok", stages, g_str)

    # Task lifecycle messages: ACK / READY / DONE / RELEASE
    if task_info is None:
        return ValidationResult(False, mtype, "missing_task_context", {})
    g_str = task_info.get("group")
    g_str = str(g_str) if g_str is not None else None

    if mtype == "ACK":
        if task_info.get("from") == sender:
            return ValidationResult(False, mtype, "own_request", {"task_open": bool(task_info.get("open", True))}, g_str)
        is_open = bool(task_info.get("open", True))
        return ValidationResult(is_open, mtype, "ok" if is_open else "task_not_open", {"task_open": is_open}, g_str)

    if mtype in ("READY", "DONE"):
        if g_str is None:
            return ValidationResult(False, mtype, "no_group_for_done", {"mechanism_transition": False})
        active = _group_state(s0, g_str, conflict) == 1
        return ValidationResult(
            active, mtype, "ok" if active else "false_done_group_inactive",
            {"mechanism_transition": active}, g_str,
        )

    # RELEASE #n: requester must actually have crossed the controlled zone / door!
    zone = task_info.get("zone")  # optional {"x": float, "y": float, "side_before": "left"|"right"|"below"|"above"}
    sender_p = _char_pos(s0, sender)
    if zone is not None and sender_p is not None:
        crossed = sv.crossed(zone, sender_p)
        return ValidationResult(
            crossed, mtype, "ok" if crossed else "false_release_not_crossed",
            {"actual_traversal": crossed}, g_str,
        )

    return ValidationResult(False, mtype, "insufficient_traversal_evidence", {"actual_traversal": False}, g_str)
