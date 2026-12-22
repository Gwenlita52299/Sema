"""SEMA evaluation harness: two GameScaling agents play Fireboy & Watergirl with occlusion and the message queue
(step 4; SFT gate Q52, step cap Q70, observation Q22, queue Q41, format tools/sema_format.py).

    # server (Mac): python tools/serve_gamescaling_mps.py --model CKPT --port 8088 --action-keys W,A,D
    python tools/eval_sema.py --levels 1 2 3 4 5 6 7 8 --episodes 10 --comm msg --view occluded \\
        --base-url http://127.0.0.1:8088/v1 --out results/eval/sft_v1_msg_occ
    python tools/eval_sema.py ... --comm none --out results/eval/sft_v1_nomsg_occ      # paired no-msg checkpoint
    python tools/eval_sema.py --levels 1 --episodes 1 --policy noop                    # harness check, no model

Why not GameWorld's coordinator: its tasks score diamonds within 100 steps, it shows both characters and has no
message channel. This harness reuses its browser manager (pause / resume hooks, game server) and the recorder's
page script (window.__semaRec.capture3: full / hide_wg / hide_fb in one JS task), and runs a paused-clock loop:

  per step t (until success, a death or the level's step cap = sidecar step_cap = max(300, 10 x par), Q70):
    pause -> capture the three frames + getState -> deliver due messages (TaskQueue, delay 1)
    -> both agents' requests in parallel: system prompt + 5 past turns (<msg>-only) + current frame
       (the partner hidden when --view occluded; 853x480) + task list / new messages
    -> parse the action after the last </think> (strict), the last <msg> inside the reasoning (Q5/Q14)
    -> resume for 6 x 33 ms slots: Watergirl's W/A/D as KeyW/KeyA/KeyD, Fireboy's as arrow keys (Q40);
       keys still held at the end of the window stay down, as in GameWorld
  success = both characters reached their exits (terminal success, or both distances < 1; Q10); any death ends the
  episode as a failure. softlock = a dead-end rule of the level's sidecar held (tools/softlock.py: the level can no
  longer be won, e.g. level 5 Fireboy back on the floor after the blue lever); --softlock stop (default) ends the
  episode there, tag only records when it happened and plays on to the cap.

Trace (--trace, default basic): every steps_log entry also carries both characters' positions (game px, velocity,
alive, coarse cell), the dying flags, the mechanism states (window.__semaMechanisms: levers, platforms, ...), and per
role the full model output (<think> + <msg> + action) and the task list / new messages that role was shown.
--trace frames also saves the frames: <out>/episodes/L<NN>_<k>_frames/<t>_{full,wg,fb}.jpg (480 px high; wg / fb
are exactly the images that agent received). tools/trace_msgs.py prints each message with its scene.

Prefix replay (--prefix EP.json --prefix-steps N): for t < N both roles play the model outputs recorded at step t
of an earlier traced episode (its steps_log "text") instead of asking the policy; frames, history and the message
queue run as usual, so at t = N the policy takes over with a normal 5-turn context. The paused clock makes this a
cheap stand-in for a saved game state ("checkpoint" past a hazard). The episode records where both characters were
at the handover next to where the source episode had them (prefix.pos / prefix.pos_src), to check for drift.
--prefix-keep ROLE keeps that role on the recording after the handover too (open loop, while the source has steps),
so a test of one role's skill is not ended by its partner (tools/pool_eval.py).

Seeds (--seed BASE, default 0; -1 = off; RL-trajectory-audit P0 #2, 2026-12-08): episode k of level L gets
seed episode_seed(BASE, L, k) = BASE * 100000 + L * 1000 + k (eval_parallel passes k with --episode-offset), so the
same seed list is used for every checkpoint. The seed goes (a) into the page URL as ?sema_seed=N, where
tools/recorder/seed_random.js replaces Math.random (particles, colours, animation offsets), and (b) into every policy
request as "seed" (request_seed(N, t, role); tools/serve_gamescaling_mps.py calls torch.manual_seed with it), so
temperature-1 sampling is reproducible given the same inputs. Not bit-exact: game time runs on the wall clock while
unpaused (6 x 33 ms per step), so physics can drift by a frame between runs; compare checkpoints on the same seeds
with enough episodes, not on single episodes. For bit-exact game steps add --clock fixed.

Clock (--clock wall | fixed, default wall): wall is the original paused-clock loop (the game runs in real time for
6 x 33 ms per step). fixed (tools/recorder/fixed_clock.js) puts the page on a virtual clock that moves only in 1/60 s
frames: each slot holds its keys for exactly 2 frames (12 frames = 200 ms of game time per step), independent of
machine speed, and every episode starts CLOCK_ALIGN_FRAMES after the level became playable, so the same seed and the
same actions give the same episode. Not comparable 1:1 with wall-clock runs
(slightly different frame timing), so compare checkpoints within one clock mode.

Output: <out>/episodes/L<NN>_<k>.json (per-step actions, messages, queue log) and <out>/summary.json/.md with
success rate, steps, deaths, messages per type, header error rate, open tasks at the end, invalid actions; with
`gate` = training levels 1-8 success >= 30 % (Q52).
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
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld"
for p in (ROOT / "tools", GW, ROOT / "third_party/GameScaling"):
    sys.path.insert(0, str(p))
import sema_format as sf  # noqa: E402
import softlock as sl  # noqa: E402
from sidecar_events import load_sidecar  # noqa: E402

KEYCODE = {"wg": {"W": "KeyW", "A": "KeyA", "D": "KeyD"}, "fb": {"W": "ArrowUp", "A": "ArrowLeft", "D": "ArrowRight"}}
FRAME_OF = {"occluded": {"wg": "hide_fb", "fb": "hide_wg"}, "full": {"wg": "full", "fb": "full"}}
GATE_LEVELS = range(1, 9)
GATE = 0.30
SLOT_S = 0.033
HISTORY = 5                                  # past turns in context (GameScaling training format)
CLOCK_ALIGN_FRAMES = 60                      # --clock fixed: start every episode 60 frames (1 s) after the level is playable
MSG_MAX_CHARS = 160                          # ~32 tokens; longer messages are cut (logged)


# ------------------------------------------------------------------ pure helpers (tests/test_eval_sema.py)

def data_url(jpeg_b64: str, height: int = sf.IMAGE_HEIGHT, crop: bool = False) -> str:
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(jpeg_b64))).convert("RGB")
    im = sf.preprocess_image(im, height=height, crop=crop, mirror=False)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def user_turn(url: str, extra: str) -> dict:
    parts = [{"type": "text", "text": sf.USER_TURN_TEXT}, {"type": "image_url", "image_url": {"url": url}}]
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return {"role": "user", "content": parts}


def build_messages(role: str, level: int, history, url: str, extra: str, comm_prompt: bool = True,
                   hist_actions: bool = True, prompt_style: str = "full") -> list[dict]:
    """OpenAI-format messages; the same structure build_sft.to_chat renders for training.
    hist_actions=False: past turns without their action (checkpoints built with build_sft --hist-actions none)."""
    msgs = [{"role": "system", "content": sf.system_prompt(role, level, comm_prompt, style=prompt_style)}]
    for h in history:
        msgs.append(user_turn(h["url"], h["extra"]))
        msgs.append({"role": "assistant", "content": sf.history_text(h["action"], h["msg"], hist_actions)})
    msgs.append(user_turn(url, extra))
    return msgs


def request_body(messages: list[dict], model: str, temperature: float, max_tokens: int,
                 seed: int | None = None) -> dict:
    body = {"model": model, "messages": messages + [{"role": "assistant", "content": "<think>"}],
            "temperature": temperature, "max_tokens": max_tokens, "skip_special_tokens": False,
            "stop": ["<|action_end|>"], "include_stop_str_in_output": True,
            "continue_final_message": True, "add_generation_prompt": False}
    if seed is not None:
        body["seed"] = seed
    return body


def episode_seed(base: int | None, level: int, k: int) -> int | None:
    """The seed of episode k of a level; the same for every checkpoint evaluated with the same --seed."""
    if base is None or base < 0:
        return None
    return base * 100000 + level * 1000 + k


def request_seed(ep_seed: int | None, t: int, role: str) -> int | None:
    if ep_seed is None:
        return None
    return (ep_seed * 1009 + 2 * t + (role == "fb")) % 2 ** 31


def finish_text(content: str) -> str:
    text = content or ""
    if not text.lstrip().startswith("<think>"):
        text = "<think>" + text
    if "<|action_start|>" in text and "<|action_end|>" not in text[text.rfind("<|action_start|>"):]:
        text += "<|action_end|>"
    return text


def slot_codes(actions: dict) -> list[set[str]]:
    """{role: Action} -> 6 sets of KeyboardEvent codes; keys outside W/A/D are dropped."""
    out = [set() for _ in range(6)]
    for role, act in actions.items():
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
    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int, timeout: float = 120):
        import requests
        self.s = requests.Session()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens, self.timeout = model, temperature, max_tokens, timeout

    def __call__(self, messages: list[dict], seed: int | None = None) -> tuple[str, float, str | None]:
        t0 = time.perf_counter()
        try:
            r = self.s.post(self.url, json=request_body(messages, self.model, self.temperature, self.max_tokens, seed),
                            timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return finish_text(content), time.perf_counter() - t0, None
        except Exception as exc:  # noqa: BLE001
            return "", time.perf_counter() - t0, str(exc)[:300]


class NoopPolicy:
    """Harness check without a model: stands still, Watergirl sends one POS at step 3."""
    def __call__(self, messages, seed=None):
        n_turns = sum(m["role"] == "user" for m in messages)
        msg = "<msg>POS 1,1: harness check</msg>\n" if n_turns == 4 and "Agent 0" in messages[0]["content"] else ""
        return f"<think>\n{msg}</think>\n\n<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>", 0.0, None


# ------------------------------------------------------------------ episode loop

SERVER_DOWN_STEPS = 5


class PolicyDown(RuntimeError):
    """The policy server stopped answering: the episode is invalid, not a timeout."""


async def run_episode(mgr, url: str, level: int, args, policy, first: bool, pool, frames_dir: Path | None = None,
                      seed: int | None = None) -> dict:
    from gamescaling.action import parse_action
    from record_demo import new_episode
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
    cap = int(load_sidecar(level)["step_cap"])
    if getattr(args, "cap", None):
        cap = min(cap, int(args.cap))           # smoke tests only; real runs use the sidecar cap (Q70)
    q = sf.TaskQueue() if args.comm == "msg" else None
    hist_len = int(getattr(args, "history", HISTORY))
    img_h = int(getattr(args, "image_height", sf.IMAGE_HEIGHT))
    crop = bool(getattr(args, "crop_viewport", False))
    prompt_style = getattr(args, "prompt_style", "full")
    hist = {r: deque(maxlen=hist_len) for r in sf.ROLES}
    held: set[str] = set()
    log, lat, errors = [], [], Counter()
    await page.evaluate("() => window.__semaRec.drain()")
    await page.evaluate("() => window.__semaRec.arm && window.__semaRec.arm()")   # Character.kill() -> kill events
    outcome, t, killed, state = None, 0, None, None
    track: list[dict] = []
    down = 0                                      # consecutive steps with a failed policy request
    trace = getattr(args, "trace", "basic")
    sl_mode = getattr(args, "softlock", "stop")
    watch = sl.SoftlockWatch.for_level(level) if sl_mode != "off" else None
    soft = None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
    pre_n, pre_log, prefix_info = getattr(args, "prefix_steps", 0) or 0, {}, None
    keep = set(getattr(args, "prefix_keep", None) or [])       # roles that keep replaying after the handover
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
        cap3 = await page.evaluate("a => window.__semaRec.capture3(a[0], a[1], a[2])", [0.9, "bitmap", [1280, 720]])
        state = await page.evaluate("() => (window.gameAPI && window.gameAPI.getState) ? window.gameAPI.getState() "
                                    ": null")
        kills = [e for e in (await page.evaluate("() => window.__semaRec.drain()"))["events"] if e.get("type") == "kill"]
        dying = await page.evaluate("() => window.__semaRec.arm ? window.__semaRec.arm() : null") or {}
        mech = await page.evaluate("() => window.__semaMechanisms ? window.__semaMechanisms() : null")
        track.append({"state": state, "mechanisms": mech, "dying": dying})       # -> skill_metrics
        if not kills:                             # kill() hook not armed yet on this level: fall back to the flags
            kills = [{"who": w} for w in ("fb", "wg") if dying.get(w)]
        if kills and not killed:
            killed = {"fb": "fireboy", "wg": "watergirl"}.get(kills[0].get("who"), kills[0].get("who"))
        outcome = outcome_of(state, killed, mech)
        if watch and not outcome and not soft:
            soft = watch.update(t, state, mech)
            if soft:
                print(f"[eval] softlock {soft['id']} at t={t} (entered t={soft['t_enter']})", flush=True)
                if sl_mode == "stop":
                    outcome = "softlock"
        if outcome or not cap3 or not cap3.get("frames"):
            if not outcome:
                errors["no_frames"] += 1
                await resume()
                await advance(0.2)
                continue
            break
        if q:
            q.deliver(t)
        comm_prompt = sf.comm_enabled(args.comm)
        reqs = {}
        for role in sf.ROLES:
            url_r = data_url(cap3["frames"][FRAME_OF[args.view][role]], height=img_h, crop=crop)
            extra = q.view(role, t) if q else ""
            reqs[role] = (url_r, extra, build_messages(role, level, list(hist[role]), url_r, extra,
                                                       comm_prompt=comm_prompt,
                                                       hist_actions=getattr(args, "hist_actions", "full") != "none",
                                                       prompt_style=prompt_style))
        rep_roles = [r for r in sf.ROLES if pre_log and (t < pre_n or (r in keep and t in pre_log))]
        if t >= pre_n and prefix_info is not None and "pos" not in prefix_info:
            prefix_info.update(pos=trace_pos(state), t=t)
        futs = {role: pool.submit(lambda r=role, tt=t: (pre_log[tt][r]["text"], 0.0, None)) if role in rep_roles
                else pool.submit(policy[role] if isinstance(policy, dict) else policy, reqs[role][2],
                                 request_seed(seed, t, role))
                for role in sf.ROLES}
        acts, step_log = {}, {"t": t}
        if rep_roles:
            step_log["replay"] = True if len(rep_roles) == 2 else rep_roles
        if trace != "off":
            step_log.update({"pos": trace_pos(state), "dying": dying, "mech": mech, **trace_goal_dist(state)})
        if frames_dir is not None:
            save_jpeg(cap3["frames"]["full"], frames_dir / f"{t:04d}_full.jpg", height=img_h, crop=crop)
            for role in sf.ROLES:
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
            msg = sf.extract_msg(text) if args.comm == "msg" else None
            if msg and len(msg) > MSG_MAX_CHARS:
                msg = msg[:MSG_MAX_CHARS]
                errors["msg_cut"] += 1
            if msg and q:
                q.send(role, msg, t)
            acts[role] = act
            hist[role].append({"url": reqs[role][0], "extra": reqs[role][1], "action": act.history_text, "msg": msg})
            step_log[role] = {"action": act.history_text, "msg": msg, "think_chars": len(text), "err": err}
            if trace != "off":
                step_log[role].update({"text": text, "extra": reqs[role][1]})
                if isinstance(gen_meta, dict) and gen_meta.get("token_ids") is not None:
                    step_log[role]["token_ids"] = list(gen_meta["token_ids"])
        log.append(step_log)
        down = down + 1 if any(step_log[r]["err"] for r in sf.ROLES) else 0
        if down >= SERVER_DOWN_STEPS:             # a dead server would otherwise "play" no-ops until the cap
            for k in held:
                await page.keyboard.up(k)
            await resume()
            raise PolicyDown(f"policy request failed {down} steps in a row at t={t}: {step_log}")
        await resume()
        for slot in slot_codes(acts):
            for k in held - slot:
                await page.keyboard.up(k)
            for k in slot - held:
                await page.keyboard.down(k)
            held = slot
            await advance(SLOT_S)
    for k in held:
        await page.keyboard.up(k)
    await resume()
    outcome = outcome or "timeout"
    msgs = [(s["t"], r, s[r]["msg"]) for s in log for r in sf.ROLES if s.get(r, {}).get("msg")]
    headers = Counter((sf.parse_header(m) or {"type": "BAD"})["type"] for _, _, m in msgs)
    return {"level": level, "comm": args.comm, "outcome": outcome, "steps": t + 1 if outcome != "timeout" else cap, "cap": cap,
            "death": killed, "softlock": soft, "messages": dict(headers), "n_messages": len(msgs),
            "header_error_rate": round(headers.get("BAD", 0) / len(msgs), 3) if msgs else None,
            "open_tasks_end": len(q.open) if q else None, "errors": dict(errors),
            "latency_mean_s": round(sum(lat) / len(lat), 3) if lat else None,
            "skills": skills_of(level, track),
            "final": {"t": t, "pos": trace_pos(state), "dying": track[-1]["dying"] if track else None,
                      "mech": track[-1]["mechanisms"] if track else None,
                      **trace_goal_dist(state)} if trace != "off" else None,
            "prefix": prefix_info, "seed": seed, "clock": clock_info, "queue_log": q.log if q else [], "steps_log": log}


def skills_of(level: int, track: list[dict]) -> dict | None:
    """(a) deadly-pool crossings / deaths per role and (b) switch events reached and by whom (tools/skill_metrics)."""
    try:
        import skill_metrics
        m = skill_metrics.episode_metrics(level, track)
    except Exception as exc:  # noqa: BLE001  -- metrics must never break an eval run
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
            b["softlock_tagged"] += 1                    # --softlock tag: dead end reached, played on to the end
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
    lines = [f"# SEMA eval {args.out}", "", f"comm={args.comm} view={args.view} temperature={args.temperature}", "",
             f"Training levels 1-8 success: {s['gate_levels_1_8_success']} (gate >= {GATE:.0%}: "
             f"{'PASS' if s['gate_pass'] else 'not met'})", "",
             "| level | eps | success | deaths | timeouts | softlocks | steps (success) | msgs/ep | messages |",
             "|---|---|---|---|---|---|---|---|---|"]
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
    out = ROOT / args.out
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    if args.policy == "noop":
        policy = NoopPolicy()
    elif args.base_url_fb:                      # one server per role: the two requests of a step run in parallel
        policy = {"wg": HttpPolicy(args.base_url, args.model, args.temperature, args.max_tokens),
                  "fb": HttpPolicy(args.base_url_fb, args.model, args.temperature, args.max_tokens)}
    else:
        policy = HttpPolicy(args.base_url, args.model, args.temperature, args.max_tokens)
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
    p.add_argument("--view", choices=["occluded", "full"], default="occluded")
    p.add_argument("--policy", choices=["http", "noop"], default="http")
    p.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    p.add_argument("--model", default="/model")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--base-url-fb", default=None, help="separate server for Fireboy (default: --base-url for both)")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--cap", type=int, default=None, help="cap the steps per episode (smoke tests)")
    p.add_argument("--hist-actions", choices=["full", "none"], default="full",
                   help="none for checkpoints trained without past actions in the context (SFT v3)")
    p.add_argument("--history", type=int, default=HISTORY, help="past turns kept in context (Step 1: 1)")
    p.add_argument("--image-height", type=int, default=sf.IMAGE_HEIGHT, help="resized frame height (Step 1: 288)")
    p.add_argument("--crop-viewport", action="store_true", help="Step 1: symmetric crop removing black bars")
    p.add_argument("--prompt-style", choices=["full", "compact"], default="full",
                   help="system prompt layout (must match how the checkpoint was trained)")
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
    except PolicyDown as exc:                     # no summary is written for the broken episode
        print(f"[eval] ABORT: {exc}", flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
