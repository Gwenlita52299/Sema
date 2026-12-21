"""SEMA prompt / message / task-queue format, shared by the SFT builder, the trainer and the evaluator (Q41, Q42, Q74).

Everything a GameScaling-0.8B-S3 policy sees in SEMA is rendered here, so training and evaluation cannot drift apart:

  system prompt     GameWorld's layout as used in the zero-shot wasdmask runs (opening, **Game Rules**, **Role and
                    Controls** with W/A/D for both roles, **Task Instruction**, **Output Format**, tail), with the task
                    instruction set to "both reach their exits" and one neutral **Communication** section (Q26).
  user turn         "current game screen" + frame, then -- only when there is something to show -- one text block with
                    the open task list and the messages delivered this turn. A turn with neither is exactly the
                    GameScaling training turn (Q41).
  assistant turn    "<think>\\n<msg>HEADER: note</msg>\\n</think>\\n\\n<|action_start|>...<|action_end|>" when a message is
                    sent, "<think>\\n\\n</think>\\n\\n<|action_start|>...<|action_end|>" otherwise; past turns keep only the
                    <msg> (Q42).
  message headers   NEED <color> <obstacle> @c,r | DO <press|pull|push> <color> <device> @c,r | DONE #n | ACK #n | POS c,r
                    c,r = coarse map cell = game px // 128 (tile // 4, Q19/Q24). Free text after ": " (Q60).
  TaskQueue         numbered asynchronous queue, delivery delay 1 step, capacity 4, both ends may DONE (Q41).
  mirror            left-right augmentation: mirror_x (game px), mirror_action (A<->D, mouse X sign),
                    mirror_image (flip the screenshot, keep the HUD timer/pause readable). The camera keeps the
                    1248 px map centred, so flipping the screenshot is flipping the map about x = 624.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

CELL = 128                                  # px per coarse cell (4 tiles of 32 px)
MAX_OPEN = 4
DELAY = 1
ROLES = ("wg", "fb")
NAME = {"wg": "Watergirl", "fb": "Fireboy"}
THINK_EMPTY = "<think>\n\n</think>\n\n"
USER_TURN_TEXT = "current game screen"
IMAGE_HEIGHT = 480                          # SFT_RESIZE_HEIGHT of the zero-shot runs: 1280x720 -> 853x480
COMPACT_HEIGHT = 288                        # Step 1: cropped 976x720 -> 390x288 (exact 18x24 grid = 108 vision tokens)
MAP_W = 39 * 32                             # every Forest Temple map is 39 x 29 tiles of 32 px
HUD_BOXES = ((500, 0, 780, 80), (1225, 0, 1280, 50), (0, 0, 55, 50))  # timer, pause, pause's mirror spot
HUD_REF_W = 1280                            # HUD_BOXES are in 1280-px-wide screenshot coordinates
VIEWPORT_BOX = (152, 0, 1128, 720)          # symmetric crop around x=640: removes 25.7% black bars & pause button
VIEWPORT_REF = (1280, 720)                  # reference size for VIEWPORT_BOX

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


def comm_enabled(comm: str | bool) -> bool:
    """Single source of truth for whether communication channel & prompt instructions are active."""
    if isinstance(comm, bool):
        return comm
    if comm == "msg":
        return True
    if comm == "none":
        return False
    raise ValueError(f"unknown comm mode: {comm!r}")


def system_prompt(role: str, level: int, comm: bool = True, style: str = "full") -> str:
    if style == "compact":
        parts = [COMPACT_ROLE[role], COMPACT_RULES.format(level=level)]
        if comm:
            parts.append(COMPACT_COMMUNICATION)
        parts.append(COMPACT_OUTPUT)
        return "\n".join(parts)
    if style != "full":
        raise ValueError(f"unknown prompt style: {style!r}")
    parts = [OPENING, "", "**Game Rules**", GAME_RULES, "", "**Role and Controls**", ROLE_SECTION[role], "", CONTROLS,
             "", "**Task Instruction**", TASK.format(level=level), ""]
    if comm:
        parts += ["**Communication**", COMMUNICATION, ""]
    parts.append(OUTPUT_AND_TAIL)
    return "\n".join(parts)


# ------------------------------------------------------------------ messages

def cell(x: float, y: float) -> tuple[int, int]:
    return int(x // CELL), int(y // CELL)


# ------------------------------------------------------------------ left-right mirror augmentation

ACTION_RE = re.compile(r"(<\|action_start\|>)(.*?)(<\|action_end\|>)", re.S)
_AD = {"A": "D", "D": "A"}


def mirror_x(x: float) -> float:
    """Game-px x of the mirrored map (positions are object centres)."""
    return MAP_W - x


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
    """Shared image preprocessing for both training and evaluation: mirror -> crop -> resize."""
    from PIL import Image
    if mirror:
        im = mirror_image(im)
    if crop:
        im = crop_viewport(im)
    if height and im.height != height:
        im = im.resize((max(1, round(im.width * height / im.height)), height), Image.BILINEAR)
    return im


HEADER_RE = re.compile(
    r"^(?:NEED (?P<n_color>[a-z]+) (?P<n_obj>[a-z]+) @(?P<n_c>\d+),(?P<n_r>\d+)"
    r"|DO (?P<d_verb>press|pull|push) (?P<d_color>[a-z]+) (?P<d_dev>[a-z]+) @(?P<d_c>\d+),(?P<d_r>\d+)"
    r"|DONE #(?P<done>\d+)|ACK #(?P<ack>\d+)|POS (?P<p_c>\d+),(?P<p_r>\d+))(?::\s*(?P<note>.*))?$")


def parse_header(text: str) -> dict | None:
    m = HEADER_RE.match(text.strip())
    if not m:
        return None
    g = m.groupdict()
    if g["n_color"]:
        return {"type": "NEED", "header": f"NEED {g['n_color']} {g['n_obj']} @{g['n_c']},{g['n_r']}", "note": g["note"]}
    if g["d_verb"]:
        return {"type": "DO", "header": f"DO {g['d_verb']} {g['d_color']} {g['d_dev']} @{g['d_c']},{g['d_r']}",
                "note": g["note"]}
    if g["done"]:
        return {"type": "DONE", "ref": int(g["done"]), "header": f"DONE #{g['done']}", "note": g["note"]}
    if g["ack"]:
        return {"type": "ACK", "ref": int(g["ack"]), "header": f"ACK #{g['ack']}", "note": g["note"]}
    return {"type": "POS", "header": f"POS {g['p_c']},{g['p_r']}", "note": g["note"]}


MSG_RE = re.compile(r"<msg>(.*?)</msg>", re.S)


def extract_msg(text: str) -> str | None:
    """Last <msg> inside the reasoning (before the last </think>), Q5/Q14."""
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    ms = MSG_RE.findall(head)
    return ms[-1].strip() if ms else None


# Free-text notes: ~20 trained variants per type plus held-out variants never used in SFT (Q51).
NOTES = {
    "NEED": ["stuck here", "can't get past", "blocked, need it open", "this is in my way", "I can't cross yet",
             "need help here", "waiting for this to move", "can't go on", "path closed for me", "stuck until it opens",
             "it blocks me", "need this moved", "can't reach my door", "I'm blocked", "please help me pass",
             "no way through", "hold on, I'm stuck", "need a way across", "blocked on my side", "can't move on"],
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
}
HELDOUT_NOTES = {
    "NEED": ["kindly unblock this", "I'm trapped behind it", "can't proceed past this"],
    "DO": ["would you operate it", "I'd need that switched", "can you trigger that one"],
    "DONE": ["passage should be free", "finished, it's clear", "task complete, proceed"],
    "ACK": ["acknowledged, en route", "I'll take care of it", "noted, moving"],
    "POS": ["I've arrived at the control", "positioned at the switch", "located by the mechanism"],
}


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


# ------------------------------------------------------------------ Step 2: self-view spatial CoT

COT_HAZ_PX = 160                            # 5 tiles: announce nearest deadly pool on the same height band
COT_RE = re.compile(
    r"(?P<role>wg|fb)@(?P<c>\d+),(?P<r>\d+)"
    r"(?:\s+haz:(?P<haz>0|[LR]\d+))?"
    r"\s+go:(?P<go>[^\s<]+)"
)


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
    tiles = max(1, round(dist / sm.TILE))
    return f"{side}{tiles}"


def spatial_cot(level: int, role: str, x: float, y: float, mirror: bool = False, opened=None,
                state=None) -> str:
    """Compact ~8-11 token self-view spatial summary inside <think> (no partner pos, no future info):
        fb@3,6 haz:R2 go:R/jump   |   wg@6,5 go:L/walk:switch   |   wg@4,6 go:blocked
        wg@8,3 go:hold:switch     |   fb@0,6 go:wait:pulley     |   wg@7,2 go:R/push
    """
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


def parse_spatial_cot(text: str) -> dict | None:
    """Parse a spatial_cot summary from a model output (before </think>) for held-out perception metrics."""
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    m = COT_RE.search(head)
    if not m:
        return None
    go = m.group("go")
    gdir = go[0] if go and go[0] in ("L", "R", "-") else ("blocked" if go == "blocked" else "other")
    return {"role": m.group("role"), "cell": (int(m.group("c")), int(m.group("r"))),
            "haz": m.group("haz"), "go": go, "dir": gdir}


def history_text(action: str, msg: str | None, with_action: bool = True) -> str:
    """A past assistant turn as it appears in the context. with_action=False (SFT v3, against the copy-the-last-
    action shortcut): only the think block with its <msg>, no action -- the policy must read motion off the frames."""
    if with_action:
        return assistant_text(action, msg)
    return f"<think>\n<msg>{msg}</msg>\n</think>" if msg else "<think>\n\n</think>"


def has_jump(action: str) -> bool:
    """Any slot of the action holds W (jump)."""
    m = ACTION_RE.search(action or "")
    return bool(m) and "W" in m.group(2).partition(";")[2]


def is_idle_action(action: str) -> bool:
    m = ACTION_RE.search(action or "")
    return bool(m) and not re.search(r"[A-Za-z]", m.group(2).partition(";")[2])


# ------------------------------------------------------------------ task queue

@dataclass
class TaskQueue:
    """Numbered asynchronous task queue (Q41). send() at step t is processed at delivery (t + DELAY); what a role
    sees at step t is view(role, t)."""
    capacity: int = MAX_OPEN
    delay: int = DELAY
    open: dict[int, dict] = field(default_factory=dict)          # n -> {from, header, msg, step}
    next_id: int = 1
    pending: list[tuple[int, str, str]] = field(default_factory=list)   # (deliver_at, sender, msg)
    inbox: dict[tuple[str, int], list[str]] = field(default_factory=dict)  # (role, step) -> lines
    log: list[dict] = field(default_factory=list)

    def send(self, sender: str, msg: str, t: int) -> None:
        self.pending.append((t + self.delay, sender, msg))

    def deliver(self, t: int) -> None:
        """Process every message due at step t (call once per step, before view())."""
        due = [p for p in self.pending if p[0] <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        for _, sender, msg in due:
            other = "fb" if sender == "wg" else "wg"
            h = parse_header(msg)
            if h is None:
                self.log.append({"t": t, "from": sender, "msg": msg, "event": "bad_header"})
                continue
            if h["type"] in ("NEED", "DO"):
                if len(self.open) >= self.capacity:
                    self.inbox.setdefault((sender, t), []).append(f"Queue full, not added: {h['header']}")
                    self.log.append({"t": t, "from": sender, "msg": msg, "event": "rejected"})
                    continue
                n = self.next_id
                self.next_id += 1
                self.open[n] = {"from": sender, "header": h["header"], "msg": msg, "step": t}
                self.inbox.setdefault((other, t), []).append(f"{NAME[sender]}: {msg}")
                self.log.append({"t": t, "from": sender, "msg": msg, "event": "enqueued", "n": n})
            elif h["type"] == "DONE":
                ok = h["ref"] in self.open
                if ok:
                    del self.open[h["ref"]]
                self.inbox.setdefault((other, t), []).append(f"{NAME[sender]}: {msg}")
                self.log.append({"t": t, "from": sender, "msg": msg, "event": "done" if ok else "done_unknown",
                                 "n": h["ref"]})
            else:
                self.inbox.setdefault((other, t), []).append(f"{NAME[sender]}: {msg}")
                self.log.append({"t": t, "from": sender, "msg": msg, "event": h["type"].lower(),
                                 "n": h.get("ref")})

    def view(self, role: str, t: int) -> str:
        """Text block after the screen for `role` at step t; '' when there is nothing to show."""
        lines = []
        if self.open:
            lines.append("Open tasks:")
            for n, task in sorted(self.open.items()):
                lines.append(f"#{n} {task['header']} (from {'you' if task['from'] == role else NAME[task['from']]})")
        new = self.inbox.get((role, t)) or []
        if new:
            lines.append("New messages:")
            lines += new
        return "\n".join(lines)


def user_content(image, extra: str) -> list[dict]:
    """HF processor content parts for one user turn (image is a path or PIL image)."""
    parts = [{"type": "text", "text": USER_TURN_TEXT}, {"type": "image", "image": image}]
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return parts


def strip_msgs(s: dict) -> dict:
    """Paired no-msg sample: identical trajectory and weights, no messages, no task list, no comm prompt (Q62)."""
    return dict(s, msg=None, w_msg=s["w_action"], comm_prompt=False,
                current=dict(s["current"], extra=""),
                history=[dict(h, extra="", msg=None) for h in s["history"]])


def to_chat(s: dict, comm: bool | None = None) -> tuple[list[dict], str]:
    """Render one sample to (messages without final assistant turn, target assistant text)."""
    style = s.get("prompt_style", "full")
    use_comm = comm_enabled(s.get("comm_prompt", True)) if comm is None else comm_enabled(comm)
    msgs = [{"role": "system", "content": system_prompt(s["role"], s["level"], use_comm, style=style)}]
    with_action = s.get("hist_actions", "full") != "none"
    for h in s["history"]:
        msgs.append({"role": "user", "content": user_content(h["image"], h["extra"])})
        msgs.append({"role": "assistant", "content": history_text(h["action"], h["msg"], with_action)})
    msgs.append({"role": "user", "content": user_content(s["current"]["image"], s["current"]["extra"])})
    return msgs, assistant_text(s["action"], s["msg"], s.get("cot"))
