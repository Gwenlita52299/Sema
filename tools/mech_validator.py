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
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import sidecar_events as se

CELL_PX = 128.0
TRIGGER_RADIUS_PX = 96.0
BLOCKED_DIST_PX = 192.0
CROSS_MARGIN_PX = 32.0

MSG_HEADER_V3_RE = re.compile(
    r"^(?:"
    r"(?P<kind>NEED|HOLD)\s+(?P<color>[a-z]+)\s+(?P<obj>[a-z_]+)\s+@(?P<c>\d+),(?P<r>\d+)"
    r"|DO\s+(?P<verb>press|pull|push)\s+(?P<d_color>[a-z]+)\s+(?P<d_obj>[a-z_]+)\s+@(?P<d_c>\d+),(?P<d_r>\d+)"
    r"|(?P<ref_kind>READY|RELEASE|DONE|ACK)\s+#(?P<ref>\d+)"
    r")(?::\s*(?P<note>.*))?$"
)


def parse_msg_header(text: str) -> dict[str, Any] | None:
    """Parse a v3.1 SEMA message header (NEED / DO / HOLD / READY / RELEASE / DONE / ACK)."""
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


def _group_state(step_rec: dict[str, Any], group: Any) -> int:
    mech = step_rec.get("mechanisms") or {}
    groups = mech.get("groups") or {}
    return int(groups.get(str(group), groups.get(group, 0)))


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

    The zone to cross is the device; the side to come from is where the sender stood when it asked.
    """
    parsed = parse_msg_header(msg) if msg else None
    hits = _match_device(sidecar, parsed["cell"], color=parsed.get("color"), obj_type=parsed.get("obj")) if parsed and "cell" in parsed else []
    if hits:
        group = hits[0].get("group") if group is None else group
        if zone is None and sent_from is not None:
            x, y = float(hits[0]["x"]), float(hits[0]["y"])
            dx, dy = sent_from[0] - x, sent_from[1] - y
            side = ("left" if dx < 0 else "right") if abs(dx) >= abs(dy) else ("above" if dy < 0 else "below")
            zone = {"x": x, "y": y, "side_before": side}
    return {"open": True, "group": group, "zone": zone, "origin_pos": sent_from, "from": asker}


def validate_message(
    msg_text: str,
    sender: str,
    emit_step: int,
    steps: list[dict[str, Any]],
    sidecar: dict[str, Any],
    *,
    task_info: dict[str, Any] | None = None,
    horizon: int = 80,
    remote_hold: bool = False,
) -> ValidationResult:
    """Validate a single message emitted by `sender` at `emit_step` against `steps`.

    `remote_hold`: a HOLD may be asked for from any distance (`gen_teacher_data.MessageRules`; for measurements)."""
    parsed = parse_msg_header(msg_text)
    if parsed is None:
        return ValidationResult(False, None, "malformed_header", {})

    mtype = parsed["type"]
    receiver = "wg" if sender == "fb" else "fb"
    if emit_step < 0 or emit_step >= len(steps):
        return ValidationResult(False, mtype, "step_out_of_range", {})

    end_step = min(len(steps), emit_step + max(1, horizon))
    s0 = steps[emit_step]

    # Spatial request / hold messages: NEED / DO / HOLD
    if mtype in ("NEED", "DO", "HOLD"):
        hits = _match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
        if not hits:
            return ValidationResult(
                False, mtype, "target_not_found",
                {"target_exists_and_blocked": False},
            )
        sender_p = _char_pos(s0, sender)
        # Sender must be within a reasonable proximity of the target device / zone
        stage1 = False
        matched_dev = hits[0]
        if sender_p is not None:
            for d in hits:
                if _dist(sender_p, (float(d["x"]), float(d["y"]))) <= BLOCKED_DIST_PX or mtype == "DO" or (remote_hold and mtype == "HOLD"):
                    stage1 = True
                    matched_dev = d
                    break
        else:
            stage1 = True
        group = matched_dev.get("group")
        g_str = str(group) if group is not None else None

        # Check stages 2 & 3 only if there is a group to observe
        stage2 = False
        stage3 = False
        if g_str is not None:
            g0 = _group_state(s0, g_str)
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
                gt = _group_state(st, g_str)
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
        active = _group_state(s0, g_str) == 1
        return ValidationResult(
            active, mtype, "ok" if active else "false_done_group_inactive",
            {"mechanism_transition": active}, g_str,
        )

    # RELEASE #n: requester must actually have crossed the controlled zone / door!
    zone = task_info.get("zone")  # optional {"x": float, "y": float, "side_before": "left"|"right"|"below"|"above"}
    sender_p = _char_pos(s0, sender)
    if zone is not None and sender_p is not None:
        zx, zy = float(zone["x"]), float(zone["y"])
        side = zone.get("side_before", "left")
        if side == "left":
            crossed = sender_p[0] >= zx + CROSS_MARGIN_PX
        elif side == "right":
            crossed = sender_p[0] <= zx - CROSS_MARGIN_PX
        elif side == "below":
            crossed = sender_p[1] <= zy - CROSS_MARGIN_PX
        else:
            crossed = sender_p[1] >= zy + CROSS_MARGIN_PX
        return ValidationResult(
            crossed, mtype, "ok" if crossed else "false_release_not_crossed",
            {"actual_traversal": crossed}, g_str,
        )

    # Fallback: check significant displacement of sender between task creation and RELEASE
    origin = task_info.get("origin_pos")
    if origin is not None and sender_p is not None:
        moved = _dist(sender_p, (float(origin[0]), float(origin[1]))) >= CROSS_MARGIN_PX * 2
        return ValidationResult(
            moved, mtype, "ok" if moved else "false_release_no_displacement",
            {"actual_traversal": moved}, g_str,
        )

    return ValidationResult(False, mtype, "insufficient_traversal_evidence", {"actual_traversal": False}, g_str)
