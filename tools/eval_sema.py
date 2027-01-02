"""SEMA v3.1 evaluation harness: two GameScaling agents play Fireboy & Watergirl with uniform dual-scale
foveated vision ([Global_t, Ego_t]), CCG-10 jump-ahead decoding, Mechanism I/II decision-conflict hooks,
experimental ablation conditions, and Stage 0 immediate terminal truncation (0 zombie inferences after win/death).

Supported experimental conditions (--condition):
  sema                   full SEMA protocol + active TaskQueue + dual-scale vision
  no_comm                communication disabled (no <msg>, no TaskQueue)
  equal_compute_no_comm  communication disabled, same <think> CoT reasoning compute budget
  sham_comm              communication channel active, partner messages replaced with causal-breaking sham text
  frozen_rule            communication emission frozen to deterministic rule generator, policy controls actions
  prompt_evolved         full SEMA + evolved coordination prompt instructions

Vision modes (--vision-mode):
  legacy                 single frame (480px or --image-height / --crop-viewport)
  dual                   uniform [Global_t (448x320, 140 tok), Ego_t (256x256 1:1, 64 tok)] per turn;
                         history=1 -> 4 images = 408 visual tokens, 100% KV-cache uniform
  concat_704x320         side-by-side concatenated 704x320 single image (Section 4.2 linear probe comparison)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures as cf
import datetime as dt
import io
import json
import math
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld"
for p in (ROOT / "tools", GW, ROOT / "third_party/GameScaling"):
    sys.path.insert(0, str(p))
import ccg10  # noqa: E402
import prompt_contract as pc  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import sema_format as sf  # noqa: E402
import softlock as sl  # noqa: E402
import mech_validator as mv  # noqa: E402
import sidecar_events as se  # noqa: E402
from sidecar_events import load_sidecar  # noqa: E402

KEYCODE = {"wg": {"W": "KeyW", "A": "KeyA", "D": "KeyD"}, "fb": {"W": "ArrowUp", "A": "ArrowLeft", "D": "ArrowRight"}}
FRAME_OF = {"occluded": {"wg": "hide_fb", "fb": "hide_wg"}, "full": {"wg": "full", "fb": "full"}}
GATE_LEVELS = range(1, 9)
GATE = 0.30
SLOT_S = 0.033
HISTORY = 5                                  # past turns of runs from before v3.1 that do not record it (now: prompt_contract.V31)
CLOCK_ALIGN_FRAMES = 60                      # --clock fixed fallback alignment
MSG_MAX_CHARS = 160                          # ~32 tokens; longer messages are cut (logged)

RULE_NEED_DIST_PX = 192.0                    # mech_validator.BLOCKED_DIST_PX: from here a NEED counts as justified

SHAM_COLORS = ("white", "yellow", "red", "blue", "green", "purple")
SHAM_OBJECTS = ("platform", "lever", "button")
SHAM_GATES = ("platform", "wind")          # a REPORT is about a gate: one about a lever would give itself away as false
SHAM_WORDS = ("still", "here", "and", "now", "then", "some", "more", "time", "with", "that", "part", "again", "okay", "about")


# ------------------------------------------------------------------ pure helpers (unit-tested)

def b64_to_data_url(jpeg_b64: str) -> str:
    return "data:image/jpeg;base64," + jpeg_b64


def data_url(jpeg_b64: str, height: int = sf.IMAGE_HEIGHT, crop: bool = False) -> str:
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(jpeg_b64))).convert("RGB")
    im = sf.preprocess_image(im, height=height, crop=crop, mirror=False)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _pil_to_data_url(im, quality: int = 90) -> str:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def dual_data_urls_from_b64(global_b64: str, ego_b64: str) -> tuple[str, str]:
    """Wrap pre-cropped [Global_t (448x320), Ego_t (256x256)] JPEGs from page_recorder.captureDual()."""
    return b64_to_data_url(global_b64), b64_to_data_url(ego_b64)


def dual_data_urls_from_frame(
    jpeg_b64: str,
    *,
    center_xy: tuple[float, float] | None = None,
    game_xy: tuple[float, float] | None = None,
    vision_mode: str = "dual",
) -> tuple[str, str] | str:
    """PIL fallback producing [Global_t (448x320), Ego_t (256x256 1:1)] or concat 704x320 from a raw frame."""
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(jpeg_b64))).convert("RGB")
    glob_im, ego_im = sf.make_dual_frames(im, center_xy=center_xy, game_xy=game_xy)
    if vision_mode == "concat_704x320":
        return _pil_to_data_url(sf.concat_dual_frame(glob_im, ego_im))
    return _pil_to_data_url(glob_im), _pil_to_data_url(ego_im)


def user_turn(url: str | tuple[str, str] | list[str] | dict[str, str], extra: str) -> dict:
    """OpenAI user turn supporting single image URL or uniform dual-scale [Global_t, Ego_t] URL pair."""
    parts: list[dict[str, Any]] = [{"type": "text", "text": sf.USER_TURN_TEXT}]
    if isinstance(url, dict) and "global" in url and "ego" in url:
        parts.append({"type": "image_url", "image_url": {"url": url["global"]}})
        parts.append({"type": "image_url", "image_url": {"url": url["ego"]}})
    elif isinstance(url, (list, tuple)) and len(url) == 2:
        parts.append({"type": "image_url", "image_url": {"url": url[0]}})
        parts.append({"type": "image_url", "image_url": {"url": url[1]}})
    else:
        parts.append({"type": "image_url", "image_url": {"url": url}})
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return {"role": "user", "content": parts}


def build_messages(
    role: str,
    level: int,
    history,
    url: str | tuple[str, str] | list[str] | dict[str, str],
    extra: str,
    comm_prompt: bool = True,
    hist_actions: bool = True,
    prompt_style: str = "v3",
    *,
    equal_compute: bool = False,
    prompt_evolved: bool = False,
) -> list[dict]:
    """OpenAI-format messages; matches sema_format.to_chat for both legacy single-image and v3.1 dual-image."""
    msgs = [{
        "role": "system",
        "content": sf.system_prompt(
            role, level, comm_prompt, style=prompt_style,
            equal_compute=equal_compute, prompt_evolved=prompt_evolved,
        ),
    }]
    for h in history:
        h_url = h["urls"] if "urls" in h else h["url"]
        msgs.append(user_turn(h_url, h["extra"]))
        msgs.append({"role": "assistant", "content": sf.history_text(h["action"], h["msg"], hist_actions, cot=h.get("cot"))})
    msgs.append(user_turn(url, extra))
    return msgs


def build_dual_messages(
    role: str,
    level: int,
    history,
    global_url: str,
    ego_url: str,
    extra: str = "",
    *,
    comm_prompt: bool = True,
    hist_actions: bool = True,
    prompt_style: str = "v3",
    equal_compute: bool = False,
    prompt_evolved: bool = False,
) -> list[dict]:
    """Convenience builder for uniform [Global_t, Ego_t] dual-frame turns (history=1 -> 4 images, 408 tokens)."""
    return build_messages(
        role, level, history, (global_url, ego_url), extra,
        comm_prompt=comm_prompt,
        hist_actions=hist_actions,
        prompt_style=prompt_style,
        equal_compute=equal_compute,
        prompt_evolved=prompt_evolved,
    )


def count_context_images(messages: Sequence[dict]) -> int:
    """Count total image_url / image slots in an OpenAI/HF chat message list (history=1 dual -> 4)."""
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") in ("image_url", "image"):
                    n += 1
    return n


def resolve_condition(condition: str | None, comm: str = "msg") -> dict[str, Any]:
    """Map Stage 4 experimental condition name to concrete runtime behavior flags."""
    eff = condition or ("sema" if comm == "msg" else "no_comm")
    if eff not in sf.EXPERIMENTAL_CONDITIONS:
        raise ValueError(f"condition must be one of {sf.EXPERIMENTAL_CONDITIONS}, got {eff!r}")
    if eff == "sema":
        return {
            "condition": "sema",
            "comm_channel": True,
            "comm_prompt": True,
            "sham_comm": False,
            "equal_compute": False,
            "frozen_rule": False,
            "prompt_evolved": False,
            "allow_msg": True,
        }
    if eff == "no_comm":
        return {
            "condition": "no_comm",
            "comm_channel": False,
            "comm_prompt": False,
            "sham_comm": False,
            "equal_compute": False,
            "frozen_rule": False,
            "prompt_evolved": False,
            "allow_msg": False,
        }
    if eff == "equal_compute_no_comm":
        return {
            "condition": "equal_compute_no_comm",
            "comm_channel": False,
            "comm_prompt": False,
            "sham_comm": False,
            "equal_compute": True,
            "frozen_rule": False,
            "prompt_evolved": False,
            "allow_msg": False,
        }
    if eff == "sham_comm":
        return {
            "condition": "sham_comm",
            "comm_channel": True,
            "comm_prompt": True,
            "sham_comm": True,
            "equal_compute": False,
            "frozen_rule": False,
            "prompt_evolved": False,
            "allow_msg": True,
        }
    if eff == "frozen_rule":
        return {
            "condition": "frozen_rule",
            "comm_channel": True,
            "comm_prompt": True,
            "sham_comm": False,
            "equal_compute": False,
            "frozen_rule": True,
            "prompt_evolved": False,
            "allow_msg": True,
        }
    # prompt_evolved
    return {
        "condition": "prompt_evolved",
        "comm_channel": True,
        "comm_prompt": True,
        "sham_comm": False,
        "equal_compute": False,
        "frozen_rule": False,
        "prompt_evolved": True,
        "allow_msg": True,
    }


def sham_message(orig_msg: str, rng: random.Random, devices: Sequence[dict] = ()) -> str:
    """A message of the same form and length that says nothing: another color, object and cell than the original, where no
    device of the level is; a task number that does not exist; and a note of the same length made of filler words.

    Only that a message was sent, its kind and its length still depend on what the sender wanted to say.
    """
    head = sf.parse_header(orig_msg)
    kind = head["type"] if head else "NEED"
    state = f" {rng.choice(('open', 'closed'))}" if kind == "REPORT" else ""
    if head and "ref" in head:
        header = f"{kind} #{head['ref'] + rng.randrange(50, 90)}"
    else:
        taken = {(int(d["x"] // 128), int(d["y"] // 128)) for d in devices}
        if head and head.get("cell"):
            taken.add(tuple(head["cell"]))
        # A target matches a device in the next cell too (mech_validator._match_device).
        free = [(c, r) for c in range(10) for r in range(8) if all(max(abs(c - x), abs(r - y)) > 1 for x, y in taken)]
        cell = rng.choice(free or [(c, r) for c in range(10) for r in range(8) if (c, r) not in taken])
        color = rng.choice([c for c in SHAM_COLORS if not head or c != head.get("color")])
        obj = rng.choice(SHAM_GATES if kind == "REPORT" else [o for o in SHAM_OBJECTS if not head or o != head.get("obj")])
        header = f"{'DO press' if kind == 'DO' else kind if kind in ('NEED', 'HOLD', 'REPORT') else 'NEED'} {color} {obj} @{cell[0]},{cell[1]}{state}"
    note = orig_msg.partition(":")[2].strip() if ":" in orig_msg else ""
    words: list[str] = []
    while len(" ".join(words)) < len(note):
        words.append(rng.choice(SHAM_WORDS))
    return f"{header}: {' '.join(words)[:len(note)].strip()}" if note else header


def frozen_rule_message(
    role: str,
    t: int,
    state: dict | None,
    mech: dict | None,
    q: sf.TaskQueue | None,
    *,
    level: int | None = None,
    hidden: frozenset[int] = frozenset(),
) -> str | None:
    """Deterministic rule-based communication baseline (`frozen_rule` condition).

    Uses ONLY the agent's own open TaskQueue state and own position (zero partner leakage):
      - Sends NEED when it stands near a closed door or platform of a mechanism group and has not asked for it yet.
        Not of a group in `hidden`: it does not see those gates. It never says REPORT: the baseline is that of the first six messages.
        Without that nobody ever asks, there is nothing to answer, and the baseline is no_comm by another name.
      - ACKs any unacknowledged task from partner.
      - Emits RELEASE #n if own open request has been marked READY for >= 8 steps and it has passed what it asked for.
      - Emits READY #n if an acked partner task has been open for >= 12 steps.
    """
    if q is None:
        return None
    pos = (mech or {}).get("chars", {}).get(role) or {}
    here = (float(pos["x"]), float(pos["y"])) if pos.get("x") is not None else None
    for n, task in sorted(q.open.items()):
        if task["from"] != role and not task.get("acked"):
            return f"ACK #{n}"
        if task["from"] != role and task.get("acked") and not task.get("ready") and (t - task["step"]) >= 12:
            return f"READY #{n}"
        if task["from"] == role and task.get("ready") and (t - task["step"]) >= 8 and q.may_release(role, n, here):
            return f"RELEASE #{n}"
    if level is None or pos.get("x") is None or len(q.open) >= q.capacity:
        return None
    if any(task["from"] == role for task in q.open.values()) or any(p[1] == role and sf.parse_header(p[2]).get("cell") for p in q.pending):
        return None                                        # one request at a time (strict_v3)
    near = []
    for d in se.load_sidecar(level).get("devices", ()):
        if d.get("role") != "receiver" or d.get("group") in (None, *hidden) or int((mech.get("groups") or {}).get(str(d["group"]), 0)):
            continue
        dist = ((d["x"] - pos["x"]) ** 2 + (d["y"] - pos["y"]) ** 2) ** 0.5
        if dist <= RULE_NEED_DIST_PX:
            near.append((dist, f"NEED {se.group_color(d['group'])} {d['type']} @{int(d['x'] // 128)},{int(d['y'] // 128)}"))
    header = min(near)[1] if near else None
    return header


def request_body(
    messages: list[dict],
    model: str,
    temperature: float,
    max_tokens: int,
    seed: int | None = None,
    action_space: str = "keys",
    *,
    active_task_ids: Sequence[int] | None = None,
    allow_msg: bool | None = None,
) -> dict:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages + [{"role": "assistant", "content": "<think>"}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "skip_special_tokens": False,
        "stop": ["<|action_end|>"],
        "include_stop_str_in_output": True,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    if seed is not None:
        body["seed"] = seed
    if action_space != "keys":                 # "keys" = the server's own default mask, request unchanged
        body["action_space"] = action_space
    if active_task_ids is not None:
        body["active_task_ids"] = [int(n) for n in active_task_ids]
    if allow_msg is not None:
        body["allow_msg"] = bool(allow_msg)
    return body


def episode_seed(base: int | None, level: int, k: int) -> int | None:
    """The seed of episode k of a level; the same for every checkpoint evaluated with the same --seed."""
    if base is None or base < 0:
        return None
    return cs.sr.guard(base * 100000 + level * 1000 + k)


REQUEST_SEEDS = 1_299_000_000              # gen_teacher_data.SCENARIO_SEEDS: no number of the level selection or of the final test, not even here


def request_seed(ep_seed: int | None, t: int, role: str) -> int | None:
    if ep_seed is None:
        return None
    return (ep_seed * 1009 + 2 * t + (role == "fb")) % REQUEST_SEEDS


def finish_text(content: str) -> str:
    text = content or ""
    if not text.lstrip().startswith("<think>"):
        text = "<think>" + text
    if "<|action_start|>" in text and "<|action_end|>" not in text[text.rfind("<|action_start|>"):]:
        text += "<|action_end|>"
    return text


def slot_codes(actions: dict, frozen_roles: Sequence[str] = ()) -> list[set[str]]:
    """{role: Action} -> 6 sets of KeyboardEvent codes; keys outside W/A/D or for Mech I frozen roles are dropped."""
    frozen = set(frozen_roles)
    out = [set() for _ in range(6)]
    for role, act in actions.items():
        if role in frozen:
            continue
        for i, group in enumerate(act.steps[:6]):
            for k in group:
                if k in KEYCODE[role]:
                    out[i].add(KEYCODE[role][k])
    return out


def trace_pos(state: dict | None) -> dict:
    """{fb|wg: {x, y, vx, vy, alive, cell}} from gameAPI.getState(); missing characters are left out."""
    gs = (state or {}).get("game_state") or {}
    out = {}
    for role, key in (("fb", "player"), ("wg", "watergirl")):
        c = gs.get(key) or {}
        if "x" not in c or "y" not in c:
            continue
        out[role] = {"x": round(c["x"], 1), "y": round(c["y"], 1), "vx": round(c.get("vx") or 0, 2),
                     "vy": round(c.get("vy") or 0, 2), "alive": c.get("alive"), "cell": list(sf.cell(c["x"], c["y"]))}
    return out


def trace_goal_dist(state: dict | None) -> dict:
    """{fireboy_distance_to_goal, watergirl_distance_to_goal} from gameAPI.getState(); missing values omitted."""
    gs = (state or {}).get("game_state") or {}
    out = {}
    for key in ("fireboy_distance_to_goal", "watergirl_distance_to_goal"):
        v = gs.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            fv = float(v)
            out[key] = fv if fv < 1.0 else round(fv, 2)
    return out


def save_jpeg(url_or_b64: str, path: Path, height: int = sf.IMAGE_HEIGHT, crop: bool = False) -> None:
    """Write a frame to disk: a data URL from data_url() as is, a raw capture3 base64 frame resized to `height`."""
    if url_or_b64.startswith("data:"):
        path.write_bytes(base64.b64decode(url_or_b64.split(",", 1)[1]))
    else:
        path.write_bytes(base64.b64decode(data_url(url_or_b64, height, crop=crop).split(",", 1)[1]))


def illegal_keys(act) -> int:
    return sum(1 for g in act.steps for k in g if k not in ("W", "A", "D")) + len(act.dropped) + \
        int(act.mouse != (0.0, 0.0, 0.0))


def outcome_of(state: dict | None, killed: str | None, mech: dict | None = None) -> str | None:
    if killed:
        return "death"
    # Stage 0 v3.1: immediate truncation on true engine win/death before 8-step zombie finish animation.
    if mech:
        mterm = mech.get("terminal")
        if mterm == "success":
            return "success"
        if mterm == "death":
            return "death"
        doors = mech.get("doors") or {}
        d1, d2 = doors.get("door1") or {}, doors.get("door2") or {}
        if mech.get("ended") and d1.get("up") and d2.get("up"):
            return "success"
    if not state:
        return None
    gs = state.get("game_state") or {}
    term = state.get("terminal") or {}
    if term.get("outcome") == "success" or (
            (gs.get("fireboy_distance_to_goal") or 9e9) < 1 and (gs.get("watergirl_distance_to_goal") or 9e9) < 1):
        return "success"
    for who, key in (("fireboy", "player"), ("watergirl", "watergirl")):
        if (gs.get(key) or {}).get("alive") is False:
            return "death"
    if term.get("isTerminal"):
        return "fail"
    return None


# ------------------------------------------------------------------ policy clients

class HttpPolicy:
    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int, timeout: float = 120,
                 action_space: str = "keys"):
        import requests
        self.s = requests.Session()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens, self.timeout = model, temperature, max_tokens, timeout
        self.action_space = action_space

    def __call__(
        self,
        messages: list[dict],
        seed: int | None = None,
        *,
        active_task_ids: Sequence[int] | None = None,
        allow_msg: bool | None = None,
    ) -> tuple[str, float, str | None]:
        t0 = time.perf_counter()
        try:
            body = request_body(
                messages, self.model, self.temperature, self.max_tokens, seed, self.action_space,
                active_task_ids=active_task_ids, allow_msg=allow_msg,
            )
            r = self.s.post(self.url, json=body, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            return finish_text(content), time.perf_counter() - t0, None, {"compute": {**(data.get("usage") or {}), **(data.get("ccg10") or {})}}
        except Exception as exc:  # noqa: BLE001
            return "", time.perf_counter() - t0, str(exc)[:300]


class NoopPolicy:
    """Harness check without a model: stands still, Watergirl sends one POS at step 3."""
    def __call__(self, messages, seed=None, **_kw):
        n_turns = sum(m["role"] == "user" for m in messages)
        msg = "<msg>POS 1,1: harness check</msg>\n" if n_turns == 4 and "Agent 0" in messages[0]["content"] else ""
        return f"<think>\n{msg}</think>\n\n{ccg10.ccg10_string(0)}", 0.0, None


# ------------------------------------------------------------------ episode loop

SERVER_DOWN_STEPS = 5
MECH_CALL = "() => window.__semaMechanisms ? window.__semaMechanisms() : null"


class PolicyDown(RuntimeError):
    """The policy server stopped answering: the episode is invalid, not a timeout."""


def _invoke_policy(pol, messages, req_seed, active_task_ids, allow_msg):
    try:
        return pol(messages, req_seed, active_task_ids=active_task_ids, allow_msg=allow_msg)
    except TypeError:
        return pol(messages, req_seed)


async def run_episode(
    mgr,
    url: str,
    level: int,
    args,
    policy,
    first: bool,
    pool,
    frames_dir: Path | None = None,
    seed: int | None = None,
    conflict_cfg: cs.ConflictConfig | None = None,
) -> dict:
    from gamescaling.action import parse_action
    from record_demo import new_episode

    cond_cfg = resolve_condition(getattr(args, "condition", None), getattr(args, "comm", "msg"))
    vision_mode = getattr(args, "vision_mode", "legacy")
    mechanism = getattr(args, "mechanism", "none")

    cs.assert_not_holdout(level, allow_holdout=bool(getattr(args, "allow_holdout", False)))
    if conflict_cfg is None and mechanism != "none":
        conflict_cfg = cs.build_conflict_scenario(
            level,
            mechanism,
            tau_priv=getattr(args, "tau_priv", None),
            delayed_role=getattr(args, "delayed_role", None),
            theta=getattr(args, "theta", None),
            fog_radius_tiles=int(getattr(args, "fog_radius_tiles", cs.MECH2_FOG_RADIUS_TILES)),
            occlude_partner=(getattr(args, "view", "occluded") == "occluded"),
            seed=seed,
            allow_holdout=bool(getattr(args, "allow_holdout", False)),
            hiding=getattr(args, "hiding", cs.HIDING_RULE),
        )

    await new_episode(mgr, url, first)
    page = mgr.page
    fixed = getattr(args, "clock", "wall") == "fixed"
    clock_info = {"mode": "fixed" if fixed else "wall"}
    if fixed:
        clock_info["at_fix"] = await page.evaluate(
            "a => window.__semaClock ? (window.__semaClock.fixAtPlayable ? window.__semaClock.fixAtPlayable(600) : window.__semaClock.fix(a)) : null",
            CLOCK_ALIGN_FRAMES,
        )
        if clock_info["at_fix"] is None:
            raise RuntimeError("--clock fixed: window.__semaClock missing (fixed_clock.js not injected?)")
        if not clock_info["at_fix"].get("aligned"):
            print(f"[eval] warning: start not aligned ({clock_info['at_fix']}); this episode may not reproduce",
                  flush=True)

    # Apply Mechanism I / II runtime configuration inside the page
    phase_flip_info = None
    js_conflict = cs.to_js_config(conflict_cfg)
    await page.evaluate("cfg => window.__semaRec && window.__semaRec.setConflictConfig && window.__semaRec.setConflictConfig(cfg)", js_conflict)
    if conflict_cfg is not None and conflict_cfg.fog_enabled and conflict_cfg.phase_theta == "B":
        phase_flip_info = await page.evaluate(
            "cfg => window.__semaRec && window.__semaRec.applyInitialPhaseFlip ? window.__semaRec.applyInitialPhaseFlip(cfg) : null",
            js_conflict,
        )

    async def pause():
        if not fixed:
            await mgr.pause_game()

    async def resume():
        if not fixed:
            await mgr.resume_game()

    async def advance(sec: float):
        if fixed:
            await page.evaluate("n => window.__semaClock.step(n)", max(1, round(sec * 60)))
        else:
            await asyncio.sleep(sec)

    async def observe():
        state = await page.evaluate("() => (window.gameAPI && window.gameAPI.getState) ? window.gameAPI.getState() "
                                    ": null")
        kills = [e for e in (await page.evaluate("() => window.__semaRec.drain()"))["events"] if e.get("type") == "kill"]
        dying = await page.evaluate("() => window.__semaRec.arm ? window.__semaRec.arm() : null") or {}
        return state, kills, dying, await page.evaluate(MECH_CALL)

    def who_died(kills, dying):
        if not kills:
            kills = [{"who": w} for w in ("fb", "wg") if dying.get(w)]
        return {"fb": "fireboy", "wg": "watergirl"}.get(kills[0].get("who"), kills[0].get("who")) if kills else None

    cap = int(load_sidecar(level)["step_cap"])
    if getattr(args, "cap", None):
        cap = min(cap, int(args.cap))
    q = sf.TaskQueue(level=level) if cond_cfg["comm_channel"] else None
    hist_len = int(getattr(args, "history", sf.DUAL_HISTORY_DEFAULT if vision_mode != "legacy" else HISTORY))
    img_h = int(getattr(args, "image_height", sf.IMAGE_HEIGHT))
    crop = bool(getattr(args, "crop_viewport", False))
    prompt_style = getattr(args, "prompt_style", pc.V31["prompt_style"])
    hist_actions = getattr(args, "hist_actions", "full") != "none"
    hist = {r: deque(maxlen=hist_len) for r in sf.ROLES}
    held: set[str] = set()
    log, lat, errors = [], [], Counter()
    sham_rng = random.Random((seed or 0) * 7919 + level * 17)
    sham_devices = load_sidecar(level).get("devices", ())
    inferences_after_terminal = 0

    await page.evaluate("() => window.__semaRec.drain()")
    await page.evaluate("() => window.__semaRec.arm && window.__semaRec.arm()")
    outcome, t, killed, state = None, 0, None, None
    track: list[dict] = []
    down = 0
    trace = getattr(args, "trace", "basic")
    sl_mode = getattr(args, "softlock", "stop")
    watch = sl.SoftlockWatch.for_level(level) if sl_mode != "off" else None
    soft = None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
    pre_n, pre_log, prefix_info = getattr(args, "prefix_steps", 0) or 0, {}, None
    keep = set(getattr(args, "prefix_keep", None) or [])
    if pre_n and getattr(args, "prefix", None):
        src = json.loads(Path(args.prefix).read_text())
        if src.get("level") != level:
            raise ValueError(f"--prefix is a level {src.get('level')} episode, this is level {level}")
        pre_log = {s["t"]: s for s in src["steps_log"]}
        missing = [i for i in range(pre_n) if not all((pre_log.get(i) or {}).get(r, {}).get("text") is not None
                                                     for r in sf.ROLES)]
        if missing:
            raise ValueError(f"--prefix has no recorded model text for steps {missing[:5]} (needs --trace basic)")
        prefix_info = {"src": str(args.prefix), "steps": pre_n, "pos_src": pre_log.get(pre_n, {}).get("pos"),
                       "keep": sorted(keep)}

    for t in range(cap):
        await pause()
        state, kills, dying, mech = await observe()
        track.append({"state": state, "mechanisms": mech, "dying": dying})
        killed = killed or who_died(kills, dying)
        outcome = outcome_of(state, killed, mech)
        if watch and not outcome and not soft:
            soft = watch.update(t, state, mech)
            if soft:
                print(f"[eval] softlock {soft['id']} at t={t} (entered t={soft['t_enter']})", flush=True)
                if sl_mode == "stop":
                    outcome = "softlock"
        # Stage 0 strict terminal truncation: 0 captures/inferences once terminal!
        if outcome:
            break

        if vision_mode in ("dual", "concat_704x320"):
            cap_res = await page.evaluate(
                "opts => window.__semaRec.captureDual ? window.__semaRec.captureDual(opts) : null",
                {
                    "quality": 0.9,
                    "mode": "bitmap",
                    "occlude": args.view == "occluded",
                    "concat": vision_mode == "concat_704x320",
                    "split": vision_mode == "dual",
                    "includeFull": frames_dir is not None,
                },
            )
        else:
            cap_res = await page.evaluate("a => window.__semaRec.capture3(a[0], a[1], a[2])", [0.9, "bitmap", [1280, 720]])

        if not cap_res or not cap_res.get("frames"):
            errors["no_frames"] += 1
            await resume()
            await advance(0.2)
            continue

        if q:
            q.deliver(t)
        active_ids = q.active_task_ids() if q else ()
        reqs = {}
        for role in sf.ROLES:
            if vision_mode == "dual":
                url_r: Any = dual_data_urls_from_b64(cap_res["frames"][f"global_{role}"], cap_res["frames"][f"ego_{role}"])
            elif vision_mode == "concat_704x320":
                url_r = b64_to_data_url(cap_res["frames"][f"concat_{role}"])
            else:
                url_r = data_url(cap_res["frames"][FRAME_OF[args.view][role]], height=img_h, crop=crop)
            extra = q.view(role, t) if q else ""
            reqs[role] = (
                url_r,
                extra,
                build_messages(
                    role, level, list(hist[role]), url_r, extra,
                    comm_prompt=cond_cfg["comm_prompt"],
                    hist_actions=hist_actions,
                    prompt_style=prompt_style,
                    equal_compute=cond_cfg["equal_compute"],
                    prompt_evolved=cond_cfg["prompt_evolved"],
                ),
            )
        rep_roles = [r for r in sf.ROLES if pre_log and (t < pre_n or (r in keep and t in pre_log))]
        if t >= pre_n and prefix_info is not None and "pos" not in prefix_info:
            prefix_info.update(pos=trace_pos(state), t=t)

        futs = {}
        for role in sf.ROLES:
            if role in rep_roles:
                futs[role] = pool.submit(lambda r=role, tt=t: (pre_log[tt][r]["text"], 0.0, None))
            else:
                pol = policy[role] if isinstance(policy, dict) else policy
                futs[role] = pool.submit(
                    _invoke_policy,
                    pol,
                    reqs[role][2],
                    request_seed(seed, t, role),
                    active_ids if cond_cfg["comm_channel"] else None,
                    cond_cfg["allow_msg"] if not cond_cfg["allow_msg"] else None,
                )

        acts, step_log = {}, {"t": t}
        if rep_roles:
            step_log["replay"] = True if len(rep_roles) == 2 else rep_roles
        if trace != "off":
            step_log.update({"pos": trace_pos(state), "dying": dying, "mech": mech, **trace_goal_dist(state)})
        if frames_dir is not None:
            if "full" in cap_res["frames"]:
                if vision_mode == "legacy":
                    save_jpeg(cap_res["frames"]["full"], frames_dir / f"{t:04d}_full.jpg", height=img_h, crop=crop)
                else:
                    save_jpeg(b64_to_data_url(cap_res["frames"]["full"]), frames_dir / f"{t:04d}_full.jpg")
            for role in sf.ROLES:
                if vision_mode == "dual":
                    save_jpeg(reqs[role][0][0], frames_dir / f"{t:04d}_{role}_global.jpg")
                    save_jpeg(reqs[role][0][1], frames_dir / f"{t:04d}_{role}_ego.jpg")
                else:
                    save_jpeg(reqs[role][0], frames_dir / f"{t:04d}_{role}.jpg")

        for role in sf.ROLES:
            res_p = await asyncio.wrap_future(futs[role])
            text, sec, err = res_p[0], res_p[1], res_p[2]
            gen_meta = res_p[3] if len(res_p) > 3 else None
            lat.append(sec)
            if err:
                errors["request"] += 1
            act = parse_action(text)
            if not act.parsed:
                errors["unparsed"] += 1
            errors["illegal_keys"] += illegal_keys(act)
            if getattr(args, "action_space", "keys") == "ccg10" and not err and \
                    ccg10.parse_ccg10_id(text[text.rfind("</think>") + len("</think>"):]) is None:
                errors["not_ccg10"] += 1
            sampled_msg = None                             # what the model said, where something else is sent
            if cond_cfg["frozen_rule"]:
                msg = frozen_rule_message(role, t, state, mv.as_open(mech or {}, conflict_cfg), q, level=level,
                                          hidden=conflict_cfg.hidden_gates(role) if conflict_cfg else frozenset())
            elif cond_cfg["comm_channel"]:
                msg = sf.extract_msg(text)
                if msg and cond_cfg["sham_comm"]:
                    sampled_msg, msg = msg, sham_message(msg, sham_rng, sham_devices)
            else:
                msg = None
            if msg and len(msg) > MSG_MAX_CHARS:
                msg = msg[:MSG_MAX_CHARS]
                errors["msg_cut"] += 1
            if msg and q:
                q.send(role, msg, t, at=mv._char_pos({"mechanisms": mech, "state": {"game_state": state}}, role))
            acts[role] = act
            hist[role].append({"url": reqs[role][0], "extra": reqs[role][1], "action": act.history_text, "msg": msg,
                               "cot": sf.extract_cot(text) if vision_mode != "legacy" else None})
            step_log[role] = {"action": act.history_text, "msg": msg, "think_chars": len(text), "err": err}
            if sampled_msg is not None:
                step_log[role]["msg_sampled"] = sampled_msg
            if trace != "off":
                step_log[role].update({"text": text, "extra": reqs[role][1]})
                if isinstance(gen_meta, dict):
                    if gen_meta.get("token_ids") is not None:
                        step_log[role]["token_ids"] = list(gen_meta["token_ids"])
                    if gen_meta.get("compute") is not None:
                        step_log[role]["compute"] = gen_meta["compute"]
        log.append(step_log)
        down = down + 1 if any(step_log[r]["err"] for r in sf.ROLES) else 0
        if down >= SERVER_DOWN_STEPS:
            for k in held:
                await page.keyboard.up(k)
            await resume()
            raise PolicyDown(f"policy request failed {down} steps in a row at t={t}: {step_log}")

        # Mechanism I private start freeze enforcement
        frozen_roles = tuple(r for r in sf.ROLES if conflict_cfg is not None and conflict_cfg.is_role_frozen(r, t))
        if frozen_roles:
            await page.evaluate("step => window.__semaRec && window.__semaRec.applyPrivateFreeze && window.__semaRec.applyPrivateFreeze(step)", t)

        await resume()
        for slot in slot_codes(acts, frozen_roles=frozen_roles):
            for k in held - slot:
                await page.keyboard.up(k)
            for k in slot - held:
                await page.keyboard.down(k)
            held = slot
            await advance(SLOT_S)
        # Stage 0 v3.1 (3.1 item 3): immediate truncation on true win/death -> 0 zombie inferences
        if fixed and (ended := outcome_of(None, None, await page.evaluate(MECH_CALL))) is not None:
            state, kills, dying, mech = await observe()
            track.append({"state": state, "mechanisms": mech, "dying": dying})
            killed = who_died(kills, dying) if ended == "death" else None
            outcome = ended
            break
    for k in held:
        await page.keyboard.up(k)
    await resume()
    outcome = outcome or "timeout"
    msgs = [(s["t"], r, s[r]["msg"]) for s in log for r in sf.ROLES if s.get(r, {}).get("msg")]
    headers = Counter((sf.parse_header(m) or {"type": "BAD"})["type"] for _, _, m in msgs)
    return {
        "level": level,
        "comm": args.comm,
        "condition": cond_cfg["condition"],
        "vision_mode": vision_mode,
        "conflict": conflict_cfg.to_dict() if conflict_cfg is not None else None,
        "phase_flip": phase_flip_info,
        "outcome": outcome,
        "steps": t + 1 if outcome != "timeout" else cap,
        "cap": cap,
        "death": killed,
        "softlock": soft,
        "messages": dict(headers),
        "n_messages": len(msgs),
        "header_error_rate": round(headers.get("BAD", 0) / len(msgs), 3) if msgs else None,
        "open_tasks_end": len(q.open) if q else None,
        "errors": dict(errors),
        "inferences_after_terminal": inferences_after_terminal,
        "latency_mean_s": round(sum(lat) / len(lat), 3) if lat else None,
        "skills": skills_of(level, track),
        "final": {"t": t, "pos": trace_pos(state), "dying": track[-1]["dying"] if track else None,
                  "mech": track[-1]["mechanisms"] if track else None,
                  **trace_goal_dist(state)} if trace != "off" else None,
        "prefix": prefix_info,
        "seed": seed,
        "clock": clock_info,
        "queue_log": q.log if q else [],
        "queue_expired": q.expired if q else [],
        "steps_log": log,
    }


def skills_of(level: int, track: list[dict]) -> dict | None:
    """(a) deadly-pool crossings / deaths per role and (b) switch events reached and by whom (tools/skill_metrics)."""
    try:
        import skill_metrics
        m = skill_metrics.episode_metrics(level, track)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return {"hazards": m["hazards"],
            "switches": {k: m["switches"][k] for k in ("n_events", "reached", "milestones", "milestones_reached",
                                                       "by_role")},
            "switch_events": [{k: e[k] for k in ("id", "step", "by")} for e in m["switches"]["events"]]}


def summarize(eps: list[dict]) -> dict:
    by = {}
    for e in eps:
        b = by.setdefault(e["level"], {"episodes": 0, "success": 0, "death": 0, "timeout": 0, "softlock": 0,
                                       "softlock_tagged": 0, "steps_success": [],
                                       "messages": Counter(), "header_errors": 0, "n_messages": 0})
        b["episodes"] += 1
        b[e["outcome"] if e["outcome"] in ("success", "death", "timeout", "softlock") else "death"] += 1
        if e.get("softlock") and e["outcome"] != "softlock":
            b["softlock_tagged"] += 1
        if e["outcome"] == "success":
            b["steps_success"].append(e["steps"])
        b["messages"].update(e["messages"])
        b["n_messages"] += e["n_messages"]
        b["header_errors"] += e["messages"].get("BAD", 0)
        sk = e.get("skills") or {}
        if "hazards" in sk:
            c = b.setdefault("skills", Counter())
            for r in ("fb", "wg"):
                h = sk["hazards"][r]
                c[f"{r}_approaches"] += h["approaches"]; c[f"{r}_crossings"] += h["crossings"]
                c[f"{r}_pool_deaths"] += h["deaths"]
            w = sk["switches"]
            c["milestones"] += w["milestones"]; c["milestones_reached"] += w["milestones_reached"]
            c["switch_by_fb"] += w["by_role"]["fb"]; c["switch_by_wg"] += w["by_role"]["wg"]
    per = {}
    for lv, b in sorted(by.items()):
        per[lv] = {"episodes": b["episodes"], "success_rate": round(b["success"] / b["episodes"], 3),
                   "deaths": b["death"], "timeouts": b["timeout"], "softlocks": b["softlock"],
                   "softlock_tagged": b["softlock_tagged"],
                   "mean_steps_success": round(sum(b["steps_success"]) / len(b["steps_success"]), 1)
                   if b["steps_success"] else None,
                   "messages": dict(b["messages"]), "msgs_per_episode": round(b["n_messages"] / b["episodes"], 2),
                   "skills": dict(b["skills"]) if "skills" in b else None}
    gate_lv = [lv for lv in per if lv in GATE_LEVELS]
    gate_rate = (sum(by[lv]["success"] for lv in gate_lv) / sum(by[lv]["episodes"] for lv in gate_lv)) if gate_lv \
        else None
    return {"per_level": per, "gate_levels_1_8_success": round(gate_rate, 3) if gate_rate is not None else None,
            "gate_pass": (gate_rate is not None and gate_rate >= GATE and len(gate_lv) == 8)}


def summary_md(s: dict, args) -> str:
    cond = getattr(args, "condition", None) or args.comm
    vmode = getattr(args, "vision_mode", "legacy")
    mech = getattr(args, "mechanism", "none")
    lines = [
        f"# SEMA eval {args.out}", "",
        f"condition={cond} comm={args.comm} view={args.view} vision={vmode} mechanism={mech} temperature={args.temperature}", "",
        f"Training levels 1-8 success: {s['gate_levels_1_8_success']} (gate >= {GATE:.0%}: "
        f"{'PASS' if s['gate_pass'] else 'not met'})", "",
        "| level | eps | success | deaths | timeouts | softlocks | steps (success) | msgs/ep | messages |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lv, p in s["per_level"].items():
        sl_cell = f"{p.get('softlocks', 0)}" + (f" (+{p['softlock_tagged']} tagged)" if p.get("softlock_tagged") else "")
        lines.append(f"| {lv} | {p['episodes']} | {p['success_rate']:.0%} | {p['deaths']} | {p['timeouts']} | {sl_cell} | "
                     f"{p['mean_steps_success']} | {p['msgs_per_episode']} | {p['messages']} |")
    sk = {lv: p.get("skills") for lv, p in s["per_level"].items() if p.get("skills")}
    if sk:
        lines += ["", "Skills (tools/skill_metrics.py): (a) deadly pools -- approaches / safe crossings / deaths in the pool, "
                  "per role; (b) switch milestones reached / possible, and how many each role triggered.", "",
                  "| level | FB pools appr/cross/death | WG pools appr/cross/death | switch milestones | by FB / WG |",
                  "|---|---|---|---|---|"]
        for lv, c in sk.items():
            lines.append(f"| {lv} | {c.get('fb_approaches', 0)}/{c.get('fb_crossings', 0)}/{c.get('fb_pool_deaths', 0)} | "
                         f"{c.get('wg_approaches', 0)}/{c.get('wg_crossings', 0)}/{c.get('wg_pool_deaths', 0)} | "
                         f"{c.get('milestones_reached', 0)}/{c.get('milestones', 0)} | "
                         f"{c.get('switch_by_fb', 0)} / {c.get('switch_by_wg', 0)} |")
    return "\n".join(lines) + "\n"


async def main_async(args) -> int:
    from env.game_launcher import GameLauncher, append_url_suffix
    from record_demo import free_port, make_manager
    for lv in args.levels:                                 # before anything is written or opened
        cs.assert_not_holdout(lv, allow_holdout=args.allow_holdout)
    if args.policy != "noop":
        asked = pc.contract(args.prompt_style, args.hist_actions, args.history, args.vision_mode)
        for url in {args.base_url, args.base_url_fb or args.base_url}:
            pc.check_server(url, asked, unchecked=args.unchecked_prompt)
    out = ROOT / args.out
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    if args.policy == "noop":
        policy = NoopPolicy()
    elif args.base_url_fb:
        policy = {"wg": HttpPolicy(args.base_url, args.model, args.temperature, args.max_tokens,
                            action_space=args.action_space),
                  "fb": HttpPolicy(args.base_url_fb, args.model, args.temperature, args.max_tokens,
                            action_space=args.action_space)}
    else:
        policy = HttpPolicy(args.base_url, args.model, args.temperature, args.max_tokens,
                            action_space=args.action_space)
    launcher = GameLauncher("12_fireboy-and-watergirl", port=args.port or free_port())
    base = launcher.start()
    eps = []
    pool = cf.ThreadPoolExecutor(max_workers=2)
    mgr, first = None, True
    try:
        for lv in args.levels:
            for k in range(args.episodes):
                ep_seed = episode_seed(getattr(args, "seed", None), lv, getattr(args, "episode_offset", 0) + k)
                url = append_url_suffix(base, f"?level={lv}" + (f"&sema_seed={ep_seed}" if ep_seed is not None else "")
                                        + ("&sema_clock=fixed" if getattr(args, "clock", "wall") == "fixed" else ""))
                if mgr is None:
                    mgr = make_manager(url, None, 1280, 720)
                    mgr.config.headless = args.headless
                    first = True
                t0 = time.time()
                fdir = out / "episodes" / f"L{lv:02d}_{k:02d}_frames" if args.trace == "frames" else None
                res = await run_episode(mgr, url, lv, args, policy, first, pool, fdir, seed=ep_seed)
                first = False
                res.update({"episode": k, "wall_s": round(time.time() - t0, 1),
                            "finished_at": dt.datetime.now().isoformat(timespec="seconds")})
                (out / "episodes" / f"L{lv:02d}_{k:02d}.json").write_text(json.dumps(res, ensure_ascii=False))
                eps.append({k2: v for k2, v in res.items() if k2 not in ("steps_log", "queue_log")})
                print(f"L{lv:02d} #{k}: {res['outcome']:<7} {res['steps']:4d}/{res['cap']} steps, msgs "
                      f"{res['messages']}, errors {res['errors']}, {res['wall_s']} s", flush=True)
                s = summarize(eps)
                (out / "summary.json").write_text(json.dumps({**s, "episodes": eps}, ensure_ascii=False, indent=1))
                (out / "summary.md").write_text(summary_md(s, args))
    finally:
        pool.shutdown(wait=False)
        if mgr is not None:
            await mgr.close()
        launcher.stop()
    print(summary_md(summarize(eps), args))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=list(GATE_LEVELS))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--comm", choices=["msg", "none"], default="msg")
    p.add_argument("--condition", choices=list(sf.EXPERIMENTAL_CONDITIONS), default=None,
                   help="v3.1 experimental condition (overrides --comm when set)")
    p.add_argument("--view", choices=["occluded", "full"], default="occluded")
    p.add_argument("--vision-mode", choices=list(sf.VISION_MODES), default=pc.V31["vision_mode"],
                   help="legacy: single frame; dual: uniform [Global_t 448x320, Ego_t 256x256]; concat_704x320: §4.2 probe")
    p.add_argument("--mechanism", choices=list(cs.MECHANISMS), default="none",
                   help="conflict scenario mechanism: none | mech1 | mech2 | both")
    p.add_argument("--tau-priv", type=int, default=None, help="Mech I private start freeze delay in steps (training: 0 or 80)")
    p.add_argument("--delayed-role", choices=["fb", "wg"], default=None, help="Mech I privately delayed role")
    p.add_argument("--theta", choices=list(cs.MECH2_THETA_CHOICES), default=None, help="Mech II fog-region initial phase (A|B)")
    p.add_argument("--fog-radius-tiles", type=int, default=cs.MECH2_FOG_RADIUS_TILES, help="Mech II fog radius in tiles (default 6)")
    p.add_argument("--hiding", default=cs.HIDING_RULE, choices=(cs.HIDING_RULE, cs.PLAIN_FOG),
                   help="what a masked character is not told besides what is far away; holdout levels only take plain-fog, and the result says so")
    p.add_argument("--allow-holdout", action="store_true", help="Explicit opt-in ONLY for Stage 4 final holdout evaluation")
    p.add_argument("--policy", choices=["http", "noop"], default="http")
    p.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    p.add_argument("--model", default="/model")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--base-url-fb", default=None, help="separate server for Fireboy (default: --base-url for both)")
    p.add_argument("--action-space", choices=["keys", "ccg10"], default="ccg10",
                   help="ccg10: ask the server for one of the 10 CCG-10 actions (jump-ahead decoding); keys: its own mask")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--cap", type=int, default=None, help="cap the steps per episode (smoke tests)")
    p.add_argument("--hist-actions", choices=["full", "none"], default=pc.V31["hist_actions"],
                   help="none for checkpoints trained without past actions in the context (SFT v3)")
    p.add_argument("--history", type=int, default=pc.V31["history"], help="past turns kept in context")
    p.add_argument("--image-height", type=int, default=sf.IMAGE_HEIGHT, help="resized frame height (legacy)")
    p.add_argument("--crop-viewport", action="store_true", help="Step 1: symmetric crop removing black bars")
    p.add_argument("--prompt-style", choices=["full", "compact", "v3"], default=pc.V31["prompt_style"],
                   help="system prompt layout (must match how the checkpoint was trained; checked)")
    pc.add_unchecked_flag(p)
    p.add_argument("--trace", choices=["off", "basic", "frames"], default="basic",
                   help="basic: positions, mechanisms, full model outputs per step; frames: also save the frames")
    p.add_argument("--softlock", choices=["stop", "tag", "off"], default="stop",
                   help="dead-end rules of the sidecar (tools/softlock.py): stop the episode, only record, or ignore")
    p.add_argument("--prefix", default=None, help="traced episode JSON whose recorded outputs replay the first steps")
    p.add_argument("--prefix-steps", type=int, default=0, help="replay steps 0..N-1 from --prefix, then the policy")
    p.add_argument("--prefix-keep", nargs="*", choices=["fb", "wg"], default=None,
                   help="these roles keep replaying --prefix after the handover (only the other role is tested)")
    p.add_argument("--seed", type=int, default=0,
                   help="base seed: episode k of level L uses BASE*100000 + L*1000 + k for Math.random and sampling; -1 = off")
    p.add_argument("--clock", choices=["wall", "fixed"], default="wall",
                   help="fixed: virtual 60 fps clock, 2 frames per slot -> bit-exact steps (tools/recorder/fixed_clock.js)")
    p.add_argument("--episode-offset", type=int, default=0, help="index of the first episode (eval_parallel items)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--out", default=f"results/eval/{dt.datetime.now():%Y%m%d-%H%M%S}")
    return p.parse_args(argv)


def main(argv=None) -> int:
    try:
        return asyncio.run(main_async(parse_args(argv)))
    except PolicyDown as exc:
        print(f"[eval] ABORT: {exc}", flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
