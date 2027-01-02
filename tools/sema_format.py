"""SEMA v3.1 prompt / message / task-queue / dual-scale vision format.

Shared by Stage 1 data generation, Stage 2 SFT/DAgger, Stage 3 MARL, and Stage 4 evaluation so
training and evaluation cannot drift apart:

  vision (v3.1)     Uniform dual-scale [Global_t, Ego_t] per turn (zero pixel overlay/ghost artifacts):
                      - Global_t: de-letterboxed viewport resized to 448x320 (140 visual tokens)
                      - Ego_t:    256x256 1:1 native pixel crop centered on ego (64 visual tokens)
                      - history=1 -> 4 images per context (408 visual tokens, 100% KV-cache uniform)
                      - Optional 704x320 side-by-side concat mode for Section 4.2 linear probe
  CoT anchor (v3.1) Single-line `role@c,r [haz:...] aim:<subgoal>@c,r` (zero airborne `go:?`, c in [0,9], r in [0,7])
  protocol (v3.1)   7 comm primitives: NONE / NEED / HOLD / READY / RELEASE / ACK + task #n, and since strict-v3.3
                    REPORT <color> <obj> @c,r open|closed, which has no task; with L0-L3 length-tiered `<msg>` formatting & parsing (plus legacy DO/DONE/POS support)
  TaskQueue         Numbered asynchronous queue, delivery delay 1 step, capacity 4, active_task_ids()
  mirror            Left-right augmentation: mirror_x, mirror_action, mirror_image, mirror_dual_frames
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import strict_v3 as sv

CELL = 128                                  # px per coarse cell (4 tiles of 32 px)
GRID_COLS = 10                              # c in [0, 9]
GRID_ROWS = 8                               # r in [0, 7]
MAX_OPEN = 4
DELAY = 1
ROLES = ("wg", "fb")
NAME = {"wg": "Watergirl", "fb": "Fireboy"}
THINK_EMPTY = "<think>\n\n</think>\n\n"
USER_TURN_TEXT = "current game screen"

# Legacy single-frame constants (preserved for backwards compatibility)
IMAGE_HEIGHT = 480                          # SFT_RESIZE_HEIGHT of the zero-shot runs: 1280x720 -> 853x480
COMPACT_HEIGHT = 288                        # Step 1: cropped 976x720 -> 390x288 (exact 18x24 grid = 108 vision tokens)
MAP_W = 39 * 32                             # every Forest Temple map is 39 x 29 tiles of 32 px (1248 px)
MAP_H = 29 * 32                             # 928 px
HUD_BOXES = ((500, 0, 780, 80), (1225, 0, 1280, 50), (0, 0, 55, 50))  # timer, pause, pause's mirror spot
HUD_REF_W = 1280                            # HUD_BOXES are in 1280-px-wide screenshot coordinates
VIEWPORT_BOX = (152, 0, 1128, 720)          # symmetric crop around x=640: removes 25.7% black bars & pause button
VIEWPORT_REF = (1280, 720)                  # reference size for VIEWPORT_BOX

# SEMA v3.1 uniform dual-scale foveated vision constants (ARCHITECTURE_V3.md §4.2)
GLOBAL_SIZE: tuple[int, int] = (448, 320)   # 14 x 10 = 140 visual tokens
EGO_SIZE: tuple[int, int] = (256, 256)      # 8 x 8 = 64 visual tokens (1:1 native pixel crop, no rescaling)
CONCAT_SIZE: tuple[int, int] = (704, 320)   # 448 + 256 x 320 side-by-side single-image probe mode
GLOBAL_VISUAL_TOKENS: int = 140
EGO_VISUAL_TOKENS: int = 64
DUAL_VISUAL_TOKENS_PER_TURN: int = GLOBAL_VISUAL_TOKENS + EGO_VISUAL_TOKENS  # 204
DUAL_HISTORY_DEFAULT: int = 1               # history=1 -> 2 turns x 2 images = 4 images = 408 visual tokens
DUAL_VISUAL_TOKENS_H1: int = DUAL_VISUAL_TOKENS_PER_TURN * (DUAL_HISTORY_DEFAULT + 1)  # 408
VISION_MODES: tuple[str, ...] = ("legacy", "dual", "concat_704x320")

# SEMA communication primitives & L0-L3 length tiers
COMM_PRIMITIVES: tuple[str, ...] = sv.NAMES
COMM_PRIMITIVE_ID: dict[str, int] = {p: i for i, p in enumerate(COMM_PRIMITIVES)}
MSG_TIERS: tuple[str, ...] = ("L0", "L1", "L2", "L3")

# Stage 4 experimental conditions
EXPERIMENTAL_CONDITIONS: tuple[str, ...] = (
    "sema",
    "no_comm",
    "equal_compute_no_comm",
    "sham_comm",
    "frozen_rule",
    "prompt_evolved",
)

# ------------------------------------------------------------------ system prompt

OPENING = (
    "You are a gaming expert, and you are currently playing fireboy and watergirl. You are proficient in keyboard and "
    "mouse operations. You understand game mechanics and combat pacing, can quickly extract key information from the "
    "current screen, and can think and make precise decisions at critical moments. Based on the current screen, plan "
    "the next 200ms of actions, consisting of 6 steps spaced 33ms apart. Each step lasts 33ms, until the next step "
    "begins. If the current situation continues the previous strategy, output the action directly. Think only when the "
    "situation changes significantly, the previous analysis is no longer valid, or a new objective appears."
)
GAME_RULES = """You are playing 'Fireboy and Watergirl in The Forest Temple'.
Some puzzles require both characters to cooperate to solve.

## Game Objective
- Both characters must reach their respective exit doors to complete the level.
- Collect all diamonds for a higher score.

## Game Rules
- Green toxic liquid: Kills BOTH characters
- Red lava pools: Kills Watergirl only
- Blue water pools: Kills Fireboy only
- Buttons and levers control platforms and doors
- Boxes can be pushed to reach higher platforms
"""
ROLE_SECTION = {
    "wg": """You are Agent 0 controlling the Watergirl character (blue girl).

YOUR OBJECTIVES:
- Collect blue diamonds (Watergirl's gems)
- Reach the blue exit door
- NEVER touch red lava (instant death)""",
    "fb": """You are Agent 1 controlling the Fireboy character (red boy).

YOUR OBJECTIVES:
- Collect red diamonds (Fireboy's gems)
- Reach the red exit door
- NEVER touch blue water (instant death)""",
}
CONTROLS = """ACTION SPACE (ONLY LEGAL ACTIONS):
- W: Jump
- A: Move left
- D: Move right
- W + A: Jump left
- W + D: Jump right"""
TASK = """Level {level}.
Both characters must reach their own exit doors; the level fails as soon as either character dies."""
COMMUNICATION = """Your teammate may send you messages asking for help. The level is complete only when both characters reach their exits.
To send a message, write it inside your thinking as <msg>...</msg>: at most one message per turn, up to 32 tokens. It reaches your teammate at their next turn.
Message headers (c,r = map cell, counted in 128-pixel blocks from the top-left):
- NEED <color> <obstacle> @c,r : something blocks your way
- DO <press|pull|push> <color> <device> @c,r : ask your teammate to operate a device
- DONE #n : task n is done
- ACK #n : you are taking task n
- POS c,r : where you are
You may add a short note after the header, separated by ": ".
Open tasks and newly arrived messages are listed after the game screen."""
OUTPUT_AND_TAIL = """**Output Format**
**Action only (usual)**
<think></think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Thinking + action (when necessary)**
<think>reasoning</think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Explanation**
1. **Mouse Movement**: First, specify the relative displacement X, Y (X>0 means move right, Y>0 means move down) and scroll amount Z (Z>0 means scroll up).
2. **Key Sequence**: Then list 6 groups of keys; within each group, keys are separated by spaces, and groups are separated by semicolons.
- Each group can contain up to 4 keys.
- If a group has no keys, leave it empty but keep the `;`.
3. Only output a plain string that conforms to the above format — no line breaks and no quotation marks.
**Key Naming Rules**
- Number keys `0-9`: use lowercase English words, e.g., `zero` for `0`, `one` for `1`, ... `nine` for `9`.
- Function keys `F1-F12`: use capitalized English words, e.g., `One` represents `F1`, `Two` represents `F2`, and so on.
- Mouse buttons: use `LB`, `RB`, `MB` for the left, right, and middle mouse button.
- Letters: use the uppercase letter, e.g., `A`, `D`, `W`, `S`.
- Arrow keys: use `Up`, `Down`, `Left`, `Right`.
- Modifier/special keys: `Shift`, `Ctrl`, `Alt`, `Tab`, `Caps`, `Esc`, `Space`, `Enter`, `Back` (backspace), `Delete`, `Insert`, `Home`, `End`, `Pause`."""


COMPACT_ROLE = {
    "wg": "You are Agent 0 controlling Watergirl (blue girl). Goal: reach the blue exit door. NEVER touch red lava or green toxic liquid (instant death).",
    "fb": "You are Agent 1 controlling Fireboy (red boy). Goal: reach the red exit door. NEVER touch blue water or green toxic liquid (instant death).",
}
COMPACT_RULES = (
    "Cooperate with your teammate using buttons, levers, platforms, and boxes. "
    "Level {level}: both characters must reach their own exits; either death fails immediately.\n"
    "Legal keys (6 x 33ms slots = 200ms): W (jump), A (left), D (right), W A, W D, or empty (no key)."
)
COMPACT_COMMUNICATION = (
    "Teammate messages arrive next turn; open tasks and new messages follow the screen. "
    "Optional message inside <think> as <msg>HEADER: note</msg> (<=32 tokens, 128px grid c,r): "
    "NEED <color> <obstacle> @c,r | DO <press|pull|push> <color> <device> @c,r | DONE #n | ACK #n | POS c,r."
)
COMPACT_OUTPUT = (
    "Output exactly one line:\n"
    "<think>...</think><|action_start|>0 0 0 ; s1 ; s2 ; s3 ; s4 ; s5 ; s6<|action_end|>"
)

V3_VISION_NOTE = (
    "Each turn provides two clean views of your character (partner hidden): "
    "[Global] full map overview (448x320) and [Ego] 1:1 native local crop (256x256)."
)
V3_COT_NOTE = (
    "Inside <think>, write a compact single-line anchor: "
    "role@c,r [haz:...] aim:<subgoal>@c,r (c in 0..9, r in 0..7)."
)
V3_COMMUNICATION = (
    "Teammate messages arrive next turn; open tasks and new messages follow the views. "
    "Send at most one <msg>HEADER[: note]</msg> only when coordination is needed (stay silent when independent). "
    "Primitives (c in 0..9, r in 0..7, #n = open task id): "
    "NEED <color> <obj> @c,r | HOLD <color> <obj> @c,r | READY #n | RELEASE #n | ACK #n | REPORT <color> <obj> @c,r open|closed. "
    "REPORT tells your teammate the state of something near you that a button or lever controls: what it is switched to now "
    "(open = away from its rest position, or blowing), though it may still be moving there. It opens no task and needs no answer. "
    "RELEASE #n closes your own task, only after you have passed what you asked for. "
    "A task without RELEASE is dropped 120 turns after it opened, without a message."
)
V3_EQUAL_COMPUTE_NOTE = (
    "Communication is disabled. Use your <think> block for the same single-line spatial anchor "
    "`role@c,r [haz:...] aim:<subgoal>@c,r` and internal planning, with no <msg> tags."
)
V3_PROMPT_EVOLVED_NOTE = (
    "Coordination discipline: (1) Request NEED/HOLD only when physically blocked by a device on your partner's side; "
    "(2) Immediately ACK #n before walking to help; (3) Keep holding momentary buttons after READY #n until your "
    "partner sends RELEASE #n; (4) Never emit messages on independent sections or at the exit door."
)


def comm_enabled(comm: str | bool) -> bool:
    """Single source of truth for whether communication channel & prompt instructions are active."""
    if isinstance(comm, bool):
        return comm
    if comm in ("msg", "sema", "sham_comm", "frozen_rule", "prompt_evolved"):
        return True
    if comm in ("none", "no_comm", "equal_compute_no_comm"):
        return False
    raise ValueError(f"unknown comm mode: {comm!r}")


def system_prompt(
    role: str,
    level: int,
    comm: bool = True,
    style: str = "v3",
    *,
    equal_compute: bool = False,
    prompt_evolved: bool = False,
) -> str:
    if style == "compact":
        parts = [COMPACT_ROLE[role], COMPACT_RULES.format(level=level)]
        if comm and not equal_compute:
            parts.append(COMPACT_COMMUNICATION)
        elif equal_compute:
            parts.append(V3_EQUAL_COMPUTE_NOTE)
        if prompt_evolved:
            parts.append(V3_PROMPT_EVOLVED_NOTE)
        parts.append(COMPACT_OUTPUT)
        return "\n".join(parts)
    if style == "v3":
        parts = [
            COMPACT_ROLE[role],
            COMPACT_RULES.format(level=level),
            V3_VISION_NOTE,
            V3_COT_NOTE,
        ]
        if comm and not equal_compute:
            parts.append(V3_COMMUNICATION)
        elif equal_compute:
            parts.append(V3_EQUAL_COMPUTE_NOTE)
        if prompt_evolved:
            parts.append(V3_PROMPT_EVOLVED_NOTE)
        parts.append(COMPACT_OUTPUT)
        return "\n".join(parts)
    if style != "full":
        raise ValueError(f"unknown prompt style: {style!r}")
    parts = [OPENING, "", "**Game Rules**", GAME_RULES, "", "**Role and Controls**", ROLE_SECTION[role], "", CONTROLS,
             "", "**Task Instruction**", TASK.format(level=level), ""]
    if comm and not equal_compute:
        parts += ["**Communication**", COMMUNICATION, ""]
    elif equal_compute:
        parts += ["**Reasoning**", V3_EQUAL_COMPUTE_NOTE, ""]
    if prompt_evolved:
        parts += ["**Coordination Policy**", V3_PROMPT_EVOLVED_NOTE, ""]
    parts.append(OUTPUT_AND_TAIL)
    return "\n".join(parts)


# ------------------------------------------------------------------ coordinates & grid bounds

def clamp_cell(c: int, r: int) -> tuple[int, int]:
    """Clamp coarse grid coordinates into generic bounds c in [0, 9], r in [0, 7]."""
    return max(0, min(GRID_COLS - 1, int(c))), max(0, min(GRID_ROWS - 1, int(r)))


def cell(x: float, y: float) -> tuple[int, int]:
    return int(x // CELL), int(y // CELL)


def cell_clamped(x: float, y: float) -> tuple[int, int]:
    return clamp_cell(int(x // CELL), int(y // CELL))


# ------------------------------------------------------------------ left-right mirror & dual-scale vision

ACTION_RE = re.compile(r"(<\|action_start\|>)(.*?)(<\|action_end\|>)", re.S)
_AD = {"A": "D", "D": "A"}


def mirror_x(x: float) -> float:
    """Game-px x of the mirrored map (positions are object centres)."""
    return MAP_W - x


def mirror_cell(c: int, r: int) -> tuple[int, int]:
    """Mirror coarse cell column across the 10-column grid (c in [0, 9])."""
    return clamp_cell((GRID_COLS - 1) - int(c), int(r))


def mirror_action(text: str) -> str:
    """Swap A<->D in the 6 key groups and negate the mouse X; everything else (spacing, W, empty groups) is kept."""
    def fix(m: re.Match) -> str:
        body = m.group(2)
        mouse, sep, keys = body.partition(";")
        if sep:
            mp = mouse.split()
            if mp and re.fullmatch(r"-?\d+(\.\d+)?", mp[0]) and float(mp[0]) != 0:
                x = mp[0][1:] if mp[0].startswith("-") else "-" + mp[0]
                mouse = mouse.replace(mp[0], x, 1)
            keys = re.sub(r"(?<![A-Za-z])[AD](?![A-Za-z])", lambda k: _AD[k.group(0)], keys)
        return m.group(1) + mouse + sep + keys + m.group(3)
    return ACTION_RE.sub(fix, text)


def mirror_image(im):
    """PIL image flipped left-right, with the HUD boxes (timer, pause button) copied back unflipped."""
    from PIL import ImageOps
    out = ImageOps.mirror(im)
    k = im.width / HUD_REF_W
    for x0, y0, x1, y1 in HUD_BOXES:
        box = (round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k))
        out.paste(im.crop(box), box[:2])
    return out


def crop_viewport(im):
    """Crop the symmetric game viewport (removes left/right letterbox black bars and the top-right pause button)."""
    sx, sy = im.width / VIEWPORT_REF[0], im.height / VIEWPORT_REF[1]
    x0, y0, x1, y1 = VIEWPORT_BOX
    return im.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))


def preprocess_image(im, height: int = IMAGE_HEIGHT, crop: bool = False, mirror: bool = False):
    """Shared legacy image preprocessing for both training and evaluation: mirror -> crop -> resize."""
    from PIL import Image
    if mirror:
        im = mirror_image(im)
    if crop:
        im = crop_viewport(im)
    if height and im.height != height:
        im = im.resize((max(1, round(im.width * height / im.height)), height), Image.BILINEAR)
    return im


def make_global_frame(im, mirror: bool = False, size: tuple[int, int] = GLOBAL_SIZE):
    """SEMA v3.1 Global_t: de-letterboxed viewport resized to 448x320 (140 visual tokens, zero overlay)."""
    from PIL import Image
    if mirror:
        im = mirror_image(im)
    vp = crop_viewport(im)
    if vp.size != size:
        vp = vp.resize(size, Image.BILINEAR)
    return vp


def make_ego_crop(
    im,
    center_xy: tuple[float, float] | None = None,
    *,
    game_xy: tuple[float, float] | None = None,
    size: int = EGO_SIZE[0],
    mirror: bool = False,
):
    """SEMA v3.1 Ego_t: 256x256 1:1 native pixel crop centered on ego (64 visual tokens, zero rescaling)."""
    from PIL import Image
    if mirror:
        im = mirror_image(im)
    w, h = im.size
    if center_xy is not None:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        if mirror:
            cx = w - cx
    elif game_xy is not None:
        gx, gy = float(game_xy[0]), float(game_xy[1])
        if mirror:
            gx = mirror_x(gx)
        sx, sy = w / VIEWPORT_REF[0], h / VIEWPORT_REF[1]
        vx0, vy0, vx1, vy1 = VIEWPORT_BOX[0] * sx, VIEWPORT_BOX[1] * sy, VIEWPORT_BOX[2] * sx, VIEWPORT_BOX[3] * sy
        cx = vx0 + (gx / MAP_W) * (vx1 - vx0)
        cy = vy0 + (gy / MAP_H) * (vy1 - vy0)
    else:
        cx, cy = w * 0.5, h * 0.5

    sz = int(size)
    if w >= sz and h >= sz:
        x0 = max(0, min(w - sz, round(cx - sz * 0.5)))
        y0 = max(0, min(h - sz, round(cy - sz * 0.5)))
        return im.crop((x0, y0, x0 + sz, y0 + sz))

    # Edge case: source smaller than crop size -> paste 1:1 into black canvas without rescaling
    canvas = Image.new("RGB", (sz, sz), (0, 0, 0))
    px = max(0, (sz - w) // 2)
    py = max(0, (sz - h) // 2)
    canvas.paste(im, (px, py))
    return canvas


def make_dual_frames(
    im,
    *,
    center_xy: tuple[float, float] | None = None,
    game_xy: tuple[float, float] | None = None,
    mirror: bool = False,
):
    """Return uniform (Global_t 448x320, Ego_t 256x256 1:1 native crop) PIL images."""
    return (
        make_global_frame(im, mirror=mirror),
        make_ego_crop(im, center_xy=center_xy, game_xy=game_xy, size=EGO_SIZE[0], mirror=mirror),
    )


def concat_dual_frame(global_im, ego_im):
    """Concatenate Global_t (448x320) + Ego_t (256x256, 1:1 unscaled, vertically centered) into 704x320."""
    from PIL import Image
    if global_im.size != GLOBAL_SIZE:
        global_im = global_im.resize(GLOBAL_SIZE, Image.BILINEAR)
    gw, gh = GLOBAL_SIZE
    ew, eh = ego_im.size
    out = Image.new("RGB", (gw + ew, max(gh, eh)), (0, 0, 0))
    out.paste(global_im, (0, 0))
    out.paste(ego_im, (gw, max(0, (out.height - eh) // 2)))
    return out


# ------------------------------------------------------------------ messages (v3.1 + legacy)

HEADER_RE = re.compile(
    r"^(?:"
    r"(?P<nh_kind>NEED|HOLD)\s+(?P<nh_color>[a-z]+)\s+(?P<nh_obj>[a-z_]+)\s+@(?P<nh_c>\d+),(?P<nh_r>\d+)"
    r"|REPORT\s+(?P<s_color>[a-z]+)\s+(?P<s_obj>[a-z_]+)\s+@(?P<s_c>\d+),(?P<s_r>\d+)\s+(?P<s_state>open|closed)"
    r"|DO\s+(?P<d_verb>press|pull|push)\s+(?P<d_color>[a-z]+)\s+(?P<d_dev>[a-z_]+)\s+@(?P<d_c>\d+),(?P<d_r>\d+)"
    r"|(?P<ref_kind>READY|RELEASE|DONE|ACK)\s+#(?P<ref>\d+)"
    r"|POS\s+(?P<p_c>\d+),(?P<p_r>\d+)"
    r")(?::\s*(?P<note>.*))?$"
)


def infer_msg_tier(note: str | None) -> str:
    """Classify a message's optional note into L0 (bare), L1 (1-3 words), L2 (4-8 words), or L3 (>8 words)."""
    if not note or not note.strip():
        return "L0"
    n_words = len(note.strip().split())
    if n_words <= 3:
        return "L1"
    if n_words <= 8:
        return "L2"
    return "L3"


def parse_header(text: str) -> dict[str, Any] | None:
    """Parse a v3 (NEED/HOLD/READY/RELEASE/ACK/REPORT) or legacy (DO/DONE/POS) message header."""
    m = HEADER_RE.match(text.strip())
    if not m:
        return None
    g = m.groupdict()
    note = g["note"]
    tier = infer_msg_tier(note)
    if g["nh_kind"]:
        c, r = int(g["nh_c"]), int(g["nh_r"])
        return {
            "type": g["nh_kind"],
            "color": g["nh_color"],
            "obj": g["nh_obj"],
            "cell": (c, r),
            "in_bounds": (0 <= c < GRID_COLS and 0 <= r < GRID_ROWS),
            "header": f"{g['nh_kind']} {g['nh_color']} {g['nh_obj']} @{c},{r}",
            "note": note,
            "tier": tier,
        }
    if g["s_state"]:
        c, r = int(g["s_c"]), int(g["s_r"])
        return {
            "type": "REPORT",
            "color": g["s_color"],
            "obj": g["s_obj"],
            "cell": (c, r),
            "open": g["s_state"] == "open",
            "in_bounds": (0 <= c < GRID_COLS and 0 <= r < GRID_ROWS),
            "header": f"REPORT {g['s_color']} {g['s_obj']} @{c},{r} {g['s_state']}",
            "note": note,
            "tier": tier,
        }
    if g["d_verb"]:
        c, r = int(g["d_c"]), int(g["d_r"])
        return {
            "type": "DO",
            "verb": g["d_verb"],
            "color": g["d_color"],
            "obj": g["d_dev"],
            "cell": (c, r),
            "in_bounds": (0 <= c < GRID_COLS and 0 <= r < GRID_ROWS),
            "header": f"DO {g['d_verb']} {g['d_color']} {g['d_dev']} @{c},{r}",
            "note": note,
            "tier": tier,
        }
    if g["ref_kind"]:
        ref = int(g["ref"])
        return {
            "type": g["ref_kind"],
            "ref": ref,
            "header": f"{g['ref_kind']} #{ref}",
            "note": note,
            "tier": tier,
        }
    c, r = int(g["p_c"]), int(g["p_r"])
    return {
        "type": "POS",
        "cell": (c, r),
        "in_bounds": (0 <= c < GRID_COLS and 0 <= r < GRID_ROWS),
        "header": f"POS {c},{r}",
        "note": note,
        "tier": tier,
    }


MSG_RE = re.compile(r"<msg>(.*?)</msg>", re.S)


def extract_msg(text: str) -> str | None:
    """Last <msg> inside the reasoning (before the last </think>), Q5/Q14."""
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    ms = MSG_RE.findall(head)
    return ms[-1].strip() if ms else None


def extract_cot(text: str) -> str | None:
    """The reasoning without its <msg>, as `assistant_text(action, msg, cot)` puts it back into a history turn.

    v3.1 trains on packed trajectories, where the past turns keep their CoT. A model that is served with the CoT cut out
    of its history sees a context it was never trained on, and copies the empty reasoning.
    """
    if "</think>" not in text:
        return None
    head = text[: text.rfind("</think>")]
    return MSG_RE.sub("", head[head.rfind("<think>") + len("<think>"):] if "<think>" in head else head).strip() or None


# Tiered L1 / L2 / L3 notes for the non-empty communication primitives. Those of REPORT leave the state to the header.
NOTES_V3: dict[str, dict[str, list[str]]] = {
    "L1": {
        "NEED": ["blocked", "stuck here", "open it", "need help", "cant pass"],
        "HOLD": ["hold switch", "keep pressed", "hold button", "dont release", "stay on"],
        "READY": ["open now", "holding", "go now", "all set", "in position"],
        "RELEASE": ["crossed", "all clear", "let go", "past door", "done"],
        "ACK": ["on it", "going", "copy", "coming", "got it"],
        "REPORT": ["seen here", "right now", "just checked", "as it stands", "in my view"],
    },
    "L2": {
        "NEED": ["blocked on my side, please open it", "stuck here until this mechanism moves", "need you to trigger this path"],
        "HOLD": ["please hold this switch while I cross", "keep standing on the button for me", "hold it open until I say release"],
        "READY": ["holding the switch now, cross when ready", "platform is open, you can move through", "on the button now, go ahead"],
        "RELEASE": ["I made it across, you can release", "safely past the gate, stop holding now", "crossed the gap, free to leave switch"],
        "ACK": ["acknowledged, heading to the switch right now", "got it, moving over to help you", "on my way to trigger that device"],
        "REPORT": ["that is what I see from here", "telling you how it stands now", "I am close enough to see it"],
    },
    "L3": {
        "NEED": ["my route is blocked by this mechanism and I cannot reach the trigger from my side, please activate it",
                 "waiting right beside the closed path; once you activate the matching trigger I can proceed toward the exit"],
        "HOLD": ["this is a momentary trigger that closes if released; please keep holding it down until I confirm crossing",
                 "delayed on my side and approaching the gate; hold the button continuously until I send a release signal"],
        "READY": ["I have reached the control and activated the group; holding steady now so take your time crossing safely",
                  "the mechanism is now open and I will remain on the trigger until you confirm you have passed"],
        "RELEASE": ["I have completely cleared the controlled gate and reached safe ground, so you can release the trigger now",
                    "safely on the other side of the obstacle now; you are free to leave the switch and head for your exit"],
        "ACK": ["received your request and detouring from my path to operate the requested control as quickly as possible",
                "task acknowledged; navigating around nearby hazards to reach the trigger on my side now"],
        "REPORT": ["I am right next to it and can see its state, so take this into account before you use a control",
                   "you may not be able to see this from where you are, so here is how it stands at the moment"],
    },
}

# Legacy free-text notes (retained for backwards compatibility with render())
NOTES = {
    "NEED": ["stuck here", "can't get past", "blocked, need it open", "this is in my way", "I can't cross yet",
             "need help here", "waiting for this to move", "can't go on", "path closed for me", "stuck until it opens",
             "it blocks me", "need this moved", "can't reach my door", "I'm blocked", "please help me pass",
             "no way through", "hold on, I'm stuck", "need a way across", "blocked on my side", "can't move on"],
    "HOLD": ["hold it open", "keep holding", "don't let go yet", "stay on the button", "hold until I cross",
             "keep it pressed", "hold for me", "wait for my release", "stay there a bit", "hold it steady"],
    "READY": ["holding now", "it's open, go", "ready for you", "on the switch", "path open now",
              "holding steady", "go ahead", "in place, cross", "ready now", "switched on"],
    "RELEASE": ["crossed, let go", "past it now", "all clear, release", "I'm across", "free to move",
                "cleared the door", "you can step off", "safe now", "done crossing", "release now"],
    "DO": ["so I can pass", "please, I'm stuck", "that opens my way", "I need it now", "then I can cross",
           "it moves my blocker", "go there please", "you can reach it", "it's on your side", "help me through",
           "that's the one", "do it when you can", "I'll wait here", "it clears my path", "need it to cross",
           "it's near you", "quick please", "then we both go", "I can't reach it", "it unblocks me"],
    "DONE": ["it's open", "go now", "path is open", "you can pass", "done, go ahead", "should be clear",
             "open now", "way is free", "all clear", "you're good", "it moved", "cleared it", "go through",
             "ready for you", "it's done", "move now", "free to go", "that's open", "clear now", "go go"],
    "ACK": ["on it", "going", "ok, coming", "heading there", "got it", "will do", "on my way", "sure",
            "doing it", "copy", "understood", "right away", "going now", "I'll handle it", "ok",
            "moving there", "yes", "coming", "taking it", "fine, going"],
    "POS": ["at the lever", "I'm by the switch", "near the device", "I'm here", "standing by it", "at the button",
            "here, about to use it", "next to it", "I'm in place", "by the control", "reached it", "here now",
            "at my spot", "close to it", "ready here", "I'm at it", "on the button", "beside the lever",
            "in position", "right here"],
    "REPORT": ["seen from here", "right now", "just checked", "as it stands", "I can see it", "that's how it is", "from where I am",
               "looking at it", "at the moment", "for your plan"],
}
HELDOUT_NOTES = {
    "NEED": ["kindly unblock this", "I'm trapped behind it", "can't proceed past this"],
    "HOLD": ["maintain pressure until cleared", "keep the mechanism engaged", "stay put until my signal"],
    "READY": ["mechanism engaged, proceed", "position secured, cross now", "control active for traversal"],
    "RELEASE": ["traversal finished, disengage", "safely beyond obstacle", "cleared zone, release control"],
    "DO": ["would you operate it", "I'd need that switched", "can you trigger that one"],
    "DONE": ["passage should be free", "finished, it's clear", "task complete, proceed"],
    "ACK": ["acknowledged, en route", "I'll take care of it", "noted, moving"],
    "REPORT": ["observed directly", "current status", "visible on my side"],
    "POS": ["I've arrived at the control", "positioned at the switch", "located by the mechanism"],
}


def format_msg_v3(
    primitive: str,
    *,
    color: str | None = None,
    obj: str | None = None,
    cell_xy: tuple[int, int] | None = None,
    ref: int | None = None,
    is_open: bool | None = None,
    tier: str = "L1",
    note: str | None = None,
    rng: random.Random | None = None,
    heldout: bool = False,
) -> str | None:
    """Format a v3.1 length-tiered (L0-L3) message for one of the 7 comm primitives.

    Returns None when primitive == 'NONE'. Enforces generic grid bounds c in [0,9], r in [0,7].
    """
    prim = str(primitive).upper()
    if prim not in COMM_PRIMITIVES:
        raise ValueError(f"primitive must be one of {COMM_PRIMITIVES}, got {primitive!r}")
    if prim == "NONE":
        return None
    if tier not in MSG_TIERS:
        raise ValueError(f"tier must be one of {MSG_TIERS}, got {tier!r}")

    if prim in ("NEED", "HOLD", "REPORT"):
        if not color or not obj or cell_xy is None:
            raise ValueError(f"{prim} requires color, obj, and cell_xy=(c, r)")
        c, r = clamp_cell(cell_xy[0], cell_xy[1])
        header = f"{prim} {color.lower()} {obj.lower()} @{c},{r}"
        if prim == "REPORT":
            if is_open is None:
                raise ValueError("REPORT requires is_open")
            header += " open" if is_open else " closed"
    else:
        if ref is None or int(ref) < 1:
            raise ValueError(f"{prim} requires positive task id ref >= 1, got {ref!r}")
        header = f"{prim} #{int(ref)}"

    if tier == "L0":
        return header

    if note is not None:
        clean_note = " ".join(str(note).split())
        return f"{header}: {clean_note}" if clean_note else header

    r_gen = rng if rng is not None else random.Random(0)
    if heldout and prim in HELDOUT_NOTES:
        chosen = r_gen.choice(HELDOUT_NOTES[prim])
    else:
        chosen = r_gen.choice(NOTES_V3[tier][prim])
    return f"{header}: {chosen}"


def render(header: str, rng: random.Random | None, heldout: bool = False) -> str:
    """HEADER + random note (or the bare header when rng is None)."""
    if rng is None:
        return header
    t = header.split()[0]
    pool = (HELDOUT_NOTES if heldout else NOTES)[t]
    return f"{header}: {rng.choice(pool)}"


def assistant_text(action: str, msg: str | None, cot: str | None = None) -> str:
    body = []
    if cot:
        body.append(cot)
    if msg:
        body.append(f"<msg>{msg}</msg>")
    if body:
        return "<think>\n" + "\n".join(body) + "\n</think>\n\n" + action
    return THINK_EMPTY + action


# ------------------------------------------------------------------ Compact single-line CoT anchor (v3.1 + legacy)

COT_HAZ_PX = 160                            # 5 tiles: announce nearest deadly pool on the same height band
COT_V3_RE = re.compile(
    r"(?P<role>wg|fb)@(?P<c>[0-9]),(?P<r>[0-7])"
    r"(?:\s+(?:\[haz:(?P<haz_b>0|[LR][1-5])\]|haz:(?P<haz_p>0|[LR][1-5])))?"
    r"\s+aim:(?P<subgoal>[a-z_][a-z0-9_/-]*)@(?P<ac>[0-9]),(?P<ar>[0-7])"
)
COT_RE = re.compile(
    r"(?P<role>wg|fb)@(?P<c>\d+),(?P<r>\d+)"
    r"(?:\s+haz:(?P<haz>0|[LR]\d+))?"
    r"\s+go:(?P<go>[^\s<]+)"
)


def format_cot_v3(
    role: str,
    pos_cell: tuple[int, int],
    subgoal: str,
    aim_cell: tuple[int, int],
    haz: str | None = None,
) -> str:
    """Format the SEMA v3.1 compact single-line CoT anchor:
        role@c,r [haz:...] aim:<subgoal>@c,r
    Strictly forbids airborne `go:?` and enforces c in [0,9], r in [0,7].
    """
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    sg = str(subgoal).strip().lower()
    if not sg or "?" in sg or any(ch.isspace() for ch in sg):
        raise ValueError(f"subgoal must be a non-empty single token without '?', got {subgoal!r}")
    c, r = clamp_cell(pos_cell[0], pos_cell[1])
    ac, ar = clamp_cell(aim_cell[0], aim_cell[1])
    parts = [f"{role}@{c},{r}"]
    if haz is not None:
        h = str(haz).strip()
        if not re.fullmatch(r"0|[LR][1-5]", h):
            raise ValueError(f"invalid haz tag {haz!r}; expected '0' or '[LR][1-5]'")
        parts.append(f"[haz:{h}]")
    parts.append(f"aim:{sg}@{ac},{ar}")
    return " ".join(parts)


def parse_cot_v3(text: str) -> dict[str, Any] | None:
    """Parse v3.1 single-line CoT anchor `role@c,r [haz:...] aim:<subgoal>@c,r` before </think>."""
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    m = COT_V3_RE.search(head)
    if not m:
        return None
    haz = m.group("haz_b") if m.group("haz_b") is not None else m.group("haz_p")
    return {
        "role": m.group("role"),
        "cell": (int(m.group("c")), int(m.group("r"))),
        "haz": haz,
        "subgoal": m.group("subgoal"),
        "aim_cell": (int(m.group("ac")), int(m.group("ar"))),
    }


def nearest_deadly_pool(level: int, role: str, x: float, y: float, mirror: bool = False,
                        max_px: int = COT_HAZ_PX) -> str | None:
    """Compact self-view hazard tag ('0', 'L1'..'L5', 'R1'..'R5') for the nearest pool deadly to `role` on its band."""
    import skill_metrics as sm
    best = None
    for q in sm.pools(level):
        if role not in q["deadly_to"]:
            continue
        if not (q["y"] - sm.BAND_ABOVE <= y <= q["y"] + sm.BAND_BELOW):
            continue
        if q["x0"] <= x <= q["x1"]:
            dist, side = 0.0, "0"
        elif x < q["x0"]:
            dist, side = q["x0"] - x, "R"
        else:
            dist, side = x - q["x1"], "L"
        if dist <= max_px and (best is None or dist < best[0]):
            best = (dist, side)
    if best is None:
        return None
    dist, side = best
    if side == "0":
        return "0"
    if mirror:
        side = "L" if side == "R" else "R"
    tiles = max(1, min(5, round(dist / sm.TILE)))
    return f"{side}{tiles}"


def spatial_cot_v3(
    level: int,
    role: str,
    x: float,
    y: float,
    *,
    subgoal: str | None = None,
    aim_xy: tuple[float, float] | None = None,
    mirror: bool = False,
    opened=None,
    state=None,
) -> str:
    """Build a guaranteed zero-`go:?` v3.1 single-line anchor `role@c,r [haz:...] aim:<subgoal>@c,r`."""
    cx = mirror_x(x) if mirror else x
    pos_c, pos_r = cell_clamped(cx, y)
    haz = nearest_deadly_pool(level, role, x, y, mirror=mirror)
    if subgoal is not None and aim_xy is not None:
        ax = mirror_x(aim_xy[0]) if mirror else aim_xy[0]
        return format_cot_v3(role, (pos_c, pos_r), subgoal, cell_clamped(ax, aim_xy[1]), haz=haz)

    # Fallback using route_plan + exit coordinates (never emits go:? even while airborne!)
    import route_plan as rp
    from sidecar_events import load_sidecar
    w = rp.waypoint(level, role, x, y, opened=opened, state=state)
    if w is not None:
        sg = str(w.get("goal") or "exit").replace(" ", "_").lower()
        if "x" in w and "y" in w:
            ax = mirror_x(w["x"]) if mirror else w["x"]
            aim_cell = cell_clamped(ax, w["y"])
        else:
            sc = load_sidecar(level)
            ex, ey = sc["exits"][role]
            aim_cell = cell_clamped(mirror_x(ex) if mirror else ex, ey)
        return format_cot_v3(role, (pos_c, pos_r), sg, aim_cell, haz=haz)

    # Airborne / off-corridor fallback: anchor directly to role's exit cell (0% go:?)
    sc = load_sidecar(level)
    ex, ey = sc["exits"][role]
    aim_cell = cell_clamped(mirror_x(ex) if mirror else ex, ey)
    return format_cot_v3(role, (pos_c, pos_r), "exit", aim_cell, haz=haz)


def spatial_cot(level: int, role: str, x: float, y: float, mirror: bool = False, opened=None,
                state=None, *, v3: bool = False) -> str:
    """Compact self-view spatial summary inside <think>. Pass v3=True for v3.1 zero-`go:?` anchor."""
    if v3:
        return spatial_cot_v3(level, role, x, y, mirror=mirror, opened=opened, state=state)
    import route_plan as rp
    cx = mirror_x(x) if mirror else x
    c, r = cell(cx, y)
    parts = [f"{role}@{c},{r}"]
    haz = nearest_deadly_pool(level, role, x, y, mirror=mirror)
    if haz is not None:
        parts.append(f"haz:{haz}")
    w = rp.waypoint(level, role, x, y, opened=opened, state=state)
    if w is None:
        parts.append("go:?")
    elif w["goal"] == "pulley_jump":
        parts.append("go:-/jump:pulley")
    elif w["goal"] == "pulley_ride":
        parts.append("go:-/lift:pulley")
    elif w["at_goal"]:
        at_map = {
            "trigger": "go:here:switch",
            "hold": "go:hold:switch",
            "exit": "go:here:exit",
            "wait": "go:wait",
            "wait_pulley": "go:wait:pulley",
            "diamond": "go:here:gem",
        }
        parts.append(at_map.get(w["goal"], f"go:here:{w['goal']}"))
    elif w["goal"] == "blocked":
        parts.append("go:blocked")
    else:
        d = w["dir"]
        if d in ("L", "R") and mirror:
            d = "L" if d == "R" else "R"
        d_tok = "-" if d == "none" else d
        suf = {
            "trigger": ":switch",
            "hold": ":switch",
            "push_ball": ":ball" if w["kind"] != "push" else "",
            "push_box": ":box" if w["kind"] != "push" else "",
            "wait_pulley": ":pulley",
            "wait": ":wait",
        }.get(w["goal"], "")
        parts.append(f"go:{d_tok}/{w['kind']}{suf}")
    return " ".join(parts)


def parse_spatial_cot(text: str) -> dict[str, Any] | None:
    """Parse either a v3.1 `aim:...` anchor or a legacy `go:...` summary before </think>."""
    v3 = parse_cot_v3(text)
    if v3 is not None:
        return v3
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    m = COT_RE.search(head)
    if not m:
        return None
    go = m.group("go")
    gdir = go[0] if go and go[0] in ("L", "R", "-") else ("blocked" if go == "blocked" else "other")
    return {"role": m.group("role"), "cell": (int(m.group("c")), int(m.group("r"))),
            "haz": m.group("haz"), "go": go, "dir": gdir}


def history_text(action: str, msg: str | None, with_action: bool = True, cot: str | None = None) -> str:
    """A past assistant turn as it appears in the context. with_action=False (SFT v3): keeps think/<msg>, no action."""
    if with_action:
        return assistant_text(action, msg, cot=cot)
    body = []
    if cot:
        body.append(cot)
    if msg:
        body.append(f"<msg>{msg}</msg>")
    return "<think>\n" + "\n".join(body) + "\n</think>" if body else "<think>\n\n</think>"


def has_jump(action: str) -> bool:
    """Any slot of the action holds W (jump)."""
    m = ACTION_RE.search(action or "")
    return bool(m) and "W" in m.group(2).partition(";")[2]


def is_idle_action(action: str) -> bool:
    m = ACTION_RE.search(action or "")
    return bool(m) and not re.search(r"[A-Za-z]", m.group(2).partition(";")[2])


# ------------------------------------------------------------------ task queue

_COMM_ID = {"NEED": sv.NEED, "DO": sv.NEED, "HOLD": sv.HOLD, "READY": sv.READY, "RELEASE": sv.RELEASE, "ACK": sv.ACK,
            "REPORT": sv.REPORT}


@dataclass
class TaskQueue:
    """Numbered asynchronous task queue (Q41 + v3.1 NEED/HOLD/READY/RELEASE/ACK), with the strict-v3 rules of `strict_v3`.

    send() at step t is processed at delivery (t + DELAY); what a role sees at step t is view(role, t).
    A message that the rules refuse (a second request while the sender's first is open, an answer to a task that is not open)
    changes nothing and the partner does not hear it, as in the kernel; the log keeps it with its reason. DO and DONE are the
    old protocol's: DO is a request like any other, DONE closes the task it names, whoever asked.

    With a `level` the queue also refuses a RELEASE by somebody who has not passed what it asked for, whoever writes it: teacher
    or student, in data and in evaluation. Then `send` needs to know where the sender stands (`at`). A queue without a level
    only keeps the books. A REPORT opens no task; what each heard last stays in its text (`view`), as it stays in the teacher's
    observation. Whether it was true is not for the queue to say but for `mech_validator`: like a NEED from afar it is delivered. After the messages of a step, tasks older than `strict_v3.EXPIRY` leave `open` for `expired`; nobody is told.
    """
    capacity: int = MAX_OPEN
    delay: int = DELAY
    # n -> {from, kind, header, msg, step, acked, ready, cell, color, obj} and what the sender said about it (`send`'s `about`)
    open: dict[int, dict] = field(default_factory=dict)
    next_id: int = 1
    pending: list[tuple[int, str, str, dict | None]] = field(default_factory=list)   # (deliver_at, sender, msg, about)
    inbox: dict[tuple[str, int], list[str]] = field(default_factory=dict)  # (role, step) -> lines
    log: list[dict] = field(default_factory=list)
    sent: dict[str, int] = field(default_factory=dict)     # cooldown key -> the last step it was used
    now: int = 0                                           # the last step of deliver()
    level: int | None = None
    protocol: str = sv.PROTOCOL
    said: dict[str, dict[int, tuple[bool, int]]] = field(default_factory=lambda: {"fb": {}, "wg": {}})  # own last REPORT: group -> (open, step)
    heard: dict[str, dict | None] = field(default_factory=lambda: {"fb": None, "wg": None})  # the last REPORT heard: {group, open, step, header}
    expired: list[dict] = field(default_factory=list)      # {t, n, from, kind, group}: tasks that ended without a RELEASE

    def active_task_ids(self) -> tuple[int, ...]:
        """Currently open task IDs `#n` (safe to pass to test-time SemaGrammar)."""
        return tuple(sorted(self.open.keys()))

    def send(self, sender: str, msg: str, t: int, about: dict[str, Any] | None = None, *, at: tuple[float, float] | None = None) -> None:
        """`about`: what the text cannot say exactly and the partner is not shown. `group` and `xy` of a request, `key` of its
        cooldown, `sent_from`, the sender's position, and `zone`, what it has to pass; the last two are worked out here from
        `at`, where the sender stands now, if they are missing. The cooldown starts here, also if the message is then lost."""
        h = parse_header(msg) if self.level is not None else None
        if h and h["type"] in ("NEED", "HOLD", "DO", "RELEASE"):
            if at is None:
                raise ValueError(f"{msg!r}: the queue of level {self.level} has to know where {sender} stands")
            if h["type"] == "RELEASE":
                about = {**(about or {}), "crossed": self.may_release(sender, h.get("ref"), at)}
            elif not (about and about.get("zone")):
                import mech_validator as mv
                import sidecar_events as se

                info = mv.task_context(h["header"], se.load_sidecar(self.level), at, group=(about or {}).get("group"))
                about = {"group": info["group"], **(about or {}), "sent_from": at, "zone": info["zone"]}
                if info["group"] is not None or h.get("obj") == sv.PULLEY:
                    about.setdefault("key", f"{sender}:{sv.PULLEY if info['group'] is None else info['group']}")
        elif h and h["type"] == "REPORT":
            if not (about and about.get("group") is not None):
                import mech_validator as mv
                import sidecar_events as se

                about = {**(about or {}), "group": mv.task_context(h["header"], se.load_sidecar(self.level), at)["group"]}
            if about["group"] is not None:
                self.said[sender] = {**self.said[sender], int(about["group"]): (h["open"], t)}
        if about and about.get("key"):
            self.sent[about["key"]] = t
        self.pending.append((t + self.delay, sender, msg, about))

    def may_release(self, sender: str, ref: int | None, at: tuple[float, float] | None) -> bool:
        """Has `sender`, at `at`, passed what its open task #ref asked for? True also where that is not the question."""
        task = self.open.get(ref)
        return (self.protocol == sv.OLD_PROTOCOL or self.level is None or task is None or task["from"] != sender
                or sv.crossed(task.get("zone"), at))

    def refuses(self, sender: str, h: dict[str, Any], at: tuple[float, float] | None = None) -> bool:
        """Would the rules refuse the message with this header now (`parse_header`)? `at`: where the sender stands."""
        cid = _COMM_ID.get(h["type"])
        if cid == sv.RELEASE and not self.may_release(sender, h.get("ref"), at):
            return True
        return cid is not None and sv.admit(cid, sender, h.get("ref"), {n: k["from"] for n, k in self.open.items()}, self.capacity) != "ok"

    def deliver(self, t: int) -> None:
        """Process every message due at step t (call once per step, before view())."""
        self.now = t
        due = [(p, parse_header(p[2])) for p in self.pending if p[0] <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        for (_, sender, msg, about), h in sv.in_order(due, lambda m: _COMM_ID.get(m[1]["type"]) if m[1] else None):
            other = "fb" if sender == "wg" else "wg"
            entry = {"t": t, "from": sender, "msg": msg}
            if about and "group" in about:
                entry["group"] = about["group"]
            self.log.append(entry)
            if h is None:
                entry["event"] = "bad_header"
                continue
            htype, cid, ref = h["type"], _COMM_ID.get(h["type"]), h.get("ref")
            if htype == "DONE":
                verdict = "ok" if ref in self.open else "unknown"
            elif cid is None:                              # POS
                verdict = "ok"
            else:
                verdict = sv.admit(cid, sender, ref, {n: task["from"] for n, task in self.open.items()}, self.capacity)
            if verdict == "ok" and cid == sv.RELEASE and about and about.get("crossed") is False:
                verdict = "not_passed"
            if verdict in ("has_open", "full", "not_passed"):
                why = {"full": "Queue full, not added", "has_open": "Your request is still open, not added",
                       "not_passed": "You have not passed it yet, not released"}[verdict]
                self.inbox.setdefault((sender, t), []).append(f"{why}: {h['header']}")
                entry.update(event="rejected", why=verdict)
                continue
            if cid == sv.REPORT:
                entry.update(event="report", open=h["open"])
                self.heard[other] = {"group": (about or {}).get("group"), "open": h["open"], "step": t, "header": h["header"]}
                self.inbox.setdefault((other, t), []).append(f"{NAME[sender]}: {msg}")
                continue
            if cid in (sv.NEED, sv.HOLD):
                ref = self.next_id
                self.next_id += 1
                self.open[ref] = {
                    **{k: v for k, v in (about or {}).items() if k in ("group", "xy", "sent_from", "zone")},
                    "from": sender,
                    "kind": htype,
                    "header": h["header"],
                    "msg": msg,
                    "step": t,
                    "acked": False,
                    "ready": False,
                    "cell": h.get("cell"),
                    "color": h.get("color"),
                    "obj": h.get("obj"),
                }
                entry.update(event="enqueued", n=ref, kind=htype)
                entry.update({k: about[k] for k in ("sent_from", "zone") if about and about.get(k)})
            else:
                entry.update(event=htype.lower() + {"ok": "", "unknown": "_unknown", "foreign": "_self"}[verdict], n=ref)
            if verdict != "ok":
                continue
            if htype in ("RELEASE", "DONE"):
                del self.open[ref]
            elif cid in (sv.READY, sv.ACK):
                self.open[ref]["ready" if cid == sv.READY else "acked"] = True
            self.inbox.setdefault((other, t), []).append(f"{NAME[sender]}: {msg}")
        for n in sv.expired({n: task["step"] for n, task in self.open.items()}, t, self.protocol):
            task = self.open.pop(n)
            self.expired.append({"t": t, "n": n, "from": task["from"], "kind": task["kind"], "group": task.get("group")})

    def task_for(self, role: str, prim: str) -> int | None:
        """The task that `role` means by READY or ACK (the partner's oldest) or RELEASE (its own oldest)."""
        return next((n for n, task in sorted(self.open.items()) if (task["from"] == role) == (prim == "RELEASE")), None)

    def task_to_ack(self, role: str) -> int | None:
        """The partner's newest open request; None if there is nothing for `role` to answer."""
        return max((n for n, task in self.open.items() if task["from"] != role), default=None)

    def view(self, role: str, t: int) -> str:
        """Text block after the screen for `role` at step t; '' when there is nothing to show."""
        lines = []
        if self.open:
            lines.append("Open tasks:")
            for n, task in sorted(self.open.items()):
                status_tags = []
                if task.get("acked"):
                    status_tags.append("acked")
                if task.get("ready"):
                    status_tags.append("ready")
                st_suf = f" [{','.join(status_tags)}]" if status_tags else ""
                lines.append(
                    f"#{n} {task['header']} (from {'you' if task['from'] == role else NAME[task['from']]}){st_suf}"
                )
        rep = self.heard.get(role)
        if rep and rep["step"] < t:                        # in the step in which it arrives it is among the new messages
            ago = t - rep["step"]
            lines.append(f"Last report from {NAME['wg' if role == 'fb' else 'fb']}, "
                         f"{'over 60' if ago > 60 else ago} turn{'s' * (ago > 1)} ago: {rep['header'].partition(' ')[2]}")
        new = self.inbox.get((role, t)) or []
        if new:
            lines.append("New messages:")
            lines += new
        return "\n".join(lines)

    def state_summary(self) -> dict[str, Any]:
        """Compact serializable summary of queue state for privileged critic / obs encoders."""
        return {
            "n_open": len(self.open),
            "active_ids": list(self.active_task_ids()),
            "tasks": [
                {
                    "id": n,
                    "from": t["from"],
                    "kind": t.get("kind", "NEED"),
                    "cell": t.get("cell"),
                    "acked": bool(t.get("acked", False)),
                    "ready": bool(t.get("ready", False)),
                    "step": t["step"],
                }
                for n, t in sorted(self.open.items())
            ],
        }


# ------------------------------------------------------------------ chat turn builders

def user_content(image, extra: str) -> list[dict]:
    """HF processor content parts for one user turn.

    Supports:
      - single image (path or PIL Image) -> legacy 1-<image> turn
      - 2-element sequence [global_img, ego_img] or dict {"global": ..., "ego": ...}
        -> uniform v3.1 dual-image turn ([Global_t, Ego_t], 204 visual tokens)
    """
    parts: list[dict] = [{"type": "text", "text": USER_TURN_TEXT}]
    if isinstance(image, dict) and "global" in image and "ego" in image:
        parts.append({"type": "image", "image": image["global"]})
        parts.append({"type": "image", "image": image["ego"]})
    elif isinstance(image, (list, tuple)) and len(image) == 2:
        parts.append({"type": "image", "image": image[0]})
        parts.append({"type": "image", "image": image[1]})
    else:
        parts.append({"type": "image", "image": image})
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return parts


def user_content_dual(
    global_image,
    ego_image,
    extra: str = "",
    *,
    vision_mode: str = "dual",
) -> list[dict]:
    """Explicit HF processor content parts for v3.1 dual-scale turn (`dual` vs `concat_704x320`)."""
    if vision_mode == "dual":
        return user_content([global_image, ego_image], extra)
    if vision_mode == "concat_704x320":
        return user_content(concat_dual_frame(global_image, ego_image), extra)
    raise ValueError(f"vision_mode must be 'dual' or 'concat_704x320', got {vision_mode!r}")


def strip_msgs(s: dict) -> dict:
    """Paired no-msg sample: identical trajectory and weights, no messages, no task list, no comm prompt (Q62)."""
    return dict(s, msg=None, w_msg=s["w_action"], comm_prompt=False,
                current=dict(s["current"], extra=""),
                history=[dict(h, extra="", msg=None) for h in s["history"]])


def _turn_images(turn: dict) -> Any:
    if "global_image" in turn and "ego_image" in turn:
        return [turn["global_image"], turn["ego_image"]]
    if "images" in turn:
        return turn["images"]
    return turn["image"]


def to_chat(s: dict, comm: bool | None = None) -> tuple[list[dict], str]:
    """Render one sample to (messages without final assistant turn, target assistant text)."""
    style = s.get("prompt_style", "v3")
    equal_compute = bool(s.get("equal_compute", False))
    prompt_evolved = bool(s.get("prompt_evolved", False))
    use_comm = comm_enabled(s.get("comm_prompt", True)) if comm is None else comm_enabled(comm)
    msgs = [{
        "role": "system",
        "content": system_prompt(
            s["role"], s["level"], use_comm, style=style,
            equal_compute=equal_compute, prompt_evolved=prompt_evolved,
        ),
    }]
    with_action = s.get("hist_actions", "full") != "none"
    for h in s["history"]:
        msgs.append({"role": "user", "content": user_content(_turn_images(h), h["extra"])})
        msgs.append({"role": "assistant", "content": history_text(h["action"], h["msg"], with_action, cot=h.get("cot"))})
    msgs.append({"role": "user", "content": user_content(_turn_images(s["current"]), s["current"]["extra"])})
    return msgs, assistant_text(s["action"], s["msg"], s.get("cot"))
