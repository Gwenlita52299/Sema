"""SEMA human demo recorder: one person plays BOTH characters on one keyboard; we log everything needed to split the
episode into two role trajectories afterwards (design consensus Q44/Q46/Q47, handoff "示范轨迹录制器").

    .venv/bin/python tools/record_demo.py --level 1                 # record episodes until you close the window
    .venv/bin/python tools/record_demo.py --level 1 --episodes 5
    .venv/bin/python tools/record_demo.py --level 1 --check         # capture spike: flicker/occlusion/timing only

Keys: Watergirl W/A/D, Fireboy arrows (the game's own bindings). Esc aborts the current episode (saved, outcome
"abort") and the next one starts; close the browser window (or Ctrl+C here) to stop the session.
After a death or a completed level the episode is saved automatically and the level restarts.

Output, one directory per episode:
  results/demos/level_NN/<episode_id>/
    meta.json      level, times, outcome (success/death/fail/abort), who died, recorder version, canvas size, ...
    steps.jsonl    per 200 ms step: t, the 6 slots of raw key codes held during [t, t_next), getState(),
                   mechanisms (gameAPI.getMechanisms() if present, else null), dying flags, frame paths
    events.jsonl   raw keydown/keyup (+ kill, rec_start/stop) with page timestamps -- the ground truth
    frames/{full,hide_wg,hide_fb}/000123.jpg
Then: python tools/split_roles.py <episode_dir>  (or --split here) writes roles/{watergirl,fireboy}.jsonl.

The game runs in real time while recording (no pause between steps), unlike inference (paused clock); meta notes it.
All times are the page's unscaled performance.now() in ms, one clock for keys and frames.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime as dt
import json
import logging
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(GW))

SLOTS = 6


def hold_intervals(events: list[dict], t_end: float) -> dict[str, list[tuple[float, float]]]:
    open_at: dict[str, float] = {}
    out: dict[str, list[tuple[float, float]]] = {}
    for e in sorted(events, key=lambda x: x["t"]):
        code = e.get("code")
        if e.get("type") == "down" and not e.get("repeat"):
            open_at.setdefault(code, e["t"])
        elif e.get("type") == "up" and code in open_at:
            out.setdefault(code, []).append((open_at.pop(code), e["t"]))
    for code, t in open_at.items():
        out.setdefault(code, []).append((t, max(t, t_end)))
    return out


def _overlaps(a: float, b: float, s: float, e: float) -> bool:
    return (s <= a < e) if a == b else (a < e and b > s)


def slots_from_intervals(intervals: dict[str, list[tuple[float, float]]], t0: float, t1: float,
                         n: int = SLOTS) -> list[list[str]]:
    width = (t1 - t0) / n
    return [sorted(c for c, ivs in intervals.items()
                   if any(_overlaps(a, b, t0 + j * width, t0 + (j + 1) * width) for a, b in ivs))
            for j in range(n)]

RECORDER_VERSION = "0.4"  # 0.2: mechanisms recorded (mechanisms.js); 0.3: hide_* show the gems the partner took; 0.4: and no hints
GAME_NAME = "12_fireboy-and-watergirl"
PAGE_JS = Path(__file__).with_name("recorder") / "page_recorder.js"
MECH_JS = Path(__file__).with_name("recorder") / "mechanisms.js"  # step 5: window.__semaMechanisms()
SEED_JS = Path(__file__).with_name("recorder") / "seed_random.js"  # ?sema_seed=N -> seeded Math.random (eval)
FIXED_JS = Path(__file__).with_name("recorder") / "fixed_clock.js"  # ?sema_clock=fixed -> virtual clock (eval)
SNAPSHOT_JS = Path(__file__).with_name("recorder") / "snapshot.js"  # Stage 0 deterministic snapshot/restore
ROLLOUT_JS = Path(__file__).with_name("recorder") / "batch_rollout.js"  # Stage 0 whole episodes inside the page
FRAME_KINDS = ("full", "hide_wg", "hide_fb")
NO_FRAME_ABORT = 10  # steps in a row without frames -> capture is broken, abort the episode
PARK_TIMEOUT_S = 90  # fixed clock: loading until the first playable frame, wall time
DEATH_GRACE_S = 4.0  # stop this long after a kill even if the level never reports terminal

LOG = logging.getLogger("record_demo")


# ------------------------------------------------------------------ pure helpers (tested in tests/test_record_demo.py)

def assemble_steps(steps: list[dict], events: list[dict], t_stop: float, interval_ms: float) -> list[dict]:
    """Attach the 6 key slots to each step. Step k acts over [t_k, t_{k+1}); the last step over
    [t_last, min(t_stop, t_last + interval)]."""
    if not steps:
        return []
    ts = [s["t"] for s in steps]
    t_last_end = max(ts[-1], min(t_stop, ts[-1] + interval_ms))
    intervals = hold_intervals(events, t_last_end)
    out = []
    for k, s in enumerate(steps):
        t1 = ts[k + 1] if k + 1 < len(steps) else t_last_end
        out.append(dict(s, t_next=t1, slots=slots_from_intervals(intervals, s["t"], t1)))
    return out


def episode_outcome(steps: list[dict], events: list[dict], aborted: bool) -> dict:
    """success / death / fail / abort, plus who died (first kill) and the death time."""
    kills = [e for e in events if e.get("type") == "kill"]
    died = None
    if kills:
        first = min(kills, key=lambda e: e["t"])
        died = {"who": {"fb": "fireboy", "wg": "watergirl"}[first["who"]], "t": first["t"],
                "both": len({e["who"] for e in kills}) > 1}
    term = None
    for s in steps:
        t = (s.get("state") or {}).get("terminal") or {}
        if t.get("isTerminal"):
            term = t
            break
    if term and term.get("outcome") == "success":
        outcome = "success"
    elif died:
        outcome = "death"
    elif term:
        outcome = "fail"
    elif aborted:
        outcome = "abort"
    else:
        outcome = "abort"  # session ended without a terminal state
    return {"outcome": outcome, "terminal": term, "death": died}


def first_key_step(steps: list[dict]) -> int | None:
    for s in steps:
        if any(s["slots"]):
            return s["step"]
    return None


def interval_stats(steps: list[dict]) -> dict:
    ts = [s["t"] for s in steps]
    d = [b - a for a, b in zip(ts, ts[1:])]
    if not d:
        return {}
    sync = [s["sync_ms"] for s in steps if s.get("sync_ms") is not None]
    return {"n": len(d), "mean_ms": statistics.fmean(d), "max_ms": max(d), "min_ms": min(d),
            "p95_ms": sorted(d)[int(0.95 * (len(d) - 1))],
            "capture_sync_ms_mean": statistics.fmean(sync) if sync else None,
            "capture_sync_ms_max": max(sync) if sync else None}


# ------------------------------------------------------------------ browser side

def make_manager(url: str, seed: int | None, width: int, height: int):
    from env.browser_manager import BrowserConfig, BrowserGameManager

    class RecorderBrowser(BrowserGameManager):
        async def _launch_browser(self) -> None:
            """SEMA_CHROMIUM=<path>: use this Chromium instead of the build bundled with the pinned playwright."""
            exe = os.environ.get("SEMA_CHROMIUM")
            if not exe:
                return await super()._launch_browser()
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self.browser = await self._playwright.chromium.launch(
                headless=self.config.headless, executable_path=exe, args=self._browser_launch_args())
            self.context = await self.browser.new_context(
                viewport={"width": self.config.width, "height": self.config.height}, service_workers="block")
            self.page = await self.context.new_page()

        async def _install_page_scripts(self) -> None:
            await super()._install_page_scripts()
            await self.page.add_init_script(MECH_JS.read_text(encoding="utf-8"))
            await self.page.add_init_script(PAGE_JS.read_text(encoding="utf-8"))
            await self.page.add_init_script(SEED_JS.read_text(encoding="utf-8"))
            await self.page.add_init_script(FIXED_JS.read_text(encoding="utf-8"))
            await self.page.add_init_script(SNAPSHOT_JS.read_text(encoding="utf-8"))
            await self.page.add_init_script(ROLLOUT_JS.read_text(encoding="utf-8"))

        async def _maybe_init_game_api(self) -> None:
            """With ?sema_clock=fixed, only once the clock has parked itself at the first playable frame. gameAPI.init
            waits up to 30 s of game time for the level and then navigates to the level by itself; fixed_clock.js skips
            60 s of game time in one go, so an init that is already waiting always gave up, and that navigation
            raced with the next page.goto ("interrupted by another navigation")."""
            deadline = time.monotonic() + PARK_TIMEOUT_S
            while await self.page.evaluate("() => !!window.__semaClock && window.__semaClock.state().playable_at === null"):
                if time.monotonic() > deadline:
                    raise RuntimeError(f"the level did not become playable within {PARK_TIMEOUT_S} s: {self.page.url}")
                await asyncio.sleep(0.05)
            await super()._maybe_init_game_api()

    cfg = BrowserConfig(game_url=url, width=width, height=height, headless=False, speed_multiplier=1.0,
                        random_seed=seed)
    return RecorderBrowser(cfg)


async def new_episode(mgr, url: str, first: bool) -> None:
    if first:
        await mgr.start()
    else:
        await mgr.page.goto(url, wait_until="domcontentloaded")
        await mgr._maybe_init_game_api()
    if not await mgr.wait_until_actionable("record", timeout_s=90):
        raise RuntimeError("game did not become actionable")
    try:
        await mgr.page.bring_to_front()
        await mgr.page.focus("canvas")
    except Exception:  # noqa: BLE001
        pass


class EpisodeWriter:
    def __init__(self, ep_dir: Path):
        self.dir = ep_dir
        for k in FRAME_KINDS:
            (ep_dir / "frames" / k).mkdir(parents=True, exist_ok=True)
        self.steps: list[dict] = []
        self.events: list[dict] = []

    def add(self, drained: dict) -> None:
        self.events.extend(drained.get("events") or [])
        for s in drained.get("steps") or []:
            fr = s.pop("frames") or {}
            paths = {}
            for k in FRAME_KINDS:
                if fr.get(k):
                    rel = f"frames/{k}/{s['step']:06d}.jpg"
                    (self.dir / rel).write_bytes(base64.b64decode(fr[k]))
                    paths[k] = rel
            s["frames"] = paths if len(paths) == len(FRAME_KINDS) else None
            self.steps.append(s)

    def terminal_seen(self) -> bool:
        return any(((s.get("state") or {}).get("terminal") or {}).get("isTerminal") for s in self.steps[-3:])

    def first_kill_t(self) -> float | None:
        ks = [e["t"] for e in self.events if e.get("type") == "kill"]
        return min(ks) if ks else None

    def finalize(self, meta: dict, t_stop: float, interval_ms: float, aborted: bool) -> dict:
        steps = assemble_steps(self.steps, self.events, t_stop, interval_ms)
        res = episode_outcome(steps, self.events, aborted)
        meta = dict(meta, **res, n_steps=len(steps), first_key_step=first_key_step(steps),
                    step_interval=interval_stats(steps),
                    canvas=next((s["canvas"] for s in steps if s.get("canvas")), None))
        with open(self.dir / "steps.jsonl", "w") as f:
            for s in steps:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        with open(self.dir / "events.jsonl", "w") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        (self.dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        return meta


async def record_episode(mgr, args, ep_dir: Path, url: str) -> tuple[dict, bool]:
    """Returns (meta, session_alive)."""
    page = mgr.page
    w = EpisodeWriter(ep_dir)
    meta = {
        "episode_id": ep_dir.name, "level": args.level, "game": GAME_NAME, "url": url,
        "recorder_version": RECORDER_VERSION, "realtime": True,
        "clock_note": "game runs in real time while recording (no pause between steps); inference uses a paused clock",
        "step_interval_ms": args.interval_ms, "slots_per_step": 6, "jpeg_quality": args.quality,
        "action_window": "step k acts over [t_k, t_{k+1}) split into 6 equal slots; frame k is captured at t_k",
        "frames": {"full": "everything", "hide_wg": "Watergirl hidden (Fireboy agent's view)",
                   "hide_fb": "Fireboy hidden (Watergirl agent's view)"},
        "random_seed": args.seed, "abort_key": args.abort_key, "encode": args.encode,
        "frame_size": [args.width, args.height],
        "started_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    await page.evaluate("c => window.__semaRec.setAbortCode(c)", args.abort_key)
    start = await page.evaluate("c => window.__semaRec.start(c)",
                                {"intervalMs": args.interval_ms, "jpegQuality": args.quality, "encode": args.encode,
                                 "size": [args.width, args.height]})
    meta["t0"] = start["t0"]
    aborted, alive, t_wall0, warned = False, True, time.monotonic(), False
    try:
        while True:
            await asyncio.sleep(0.25)
            d = await page.evaluate("() => window.__semaRec.drain()")
            w.add(d)
            if d["pending"] > 25 and not warned:
                warned = True
                print(f"!! JPEG encoding is falling behind ({d['pending']} steps queued); "
                      f"try --encode {'pixels' if args.encode == 'bitmap' else 'bitmap'}", flush=True)
            if len(w.steps) >= NO_FRAME_ABORT and not any(st["frames"] for st in w.steps[-NO_FRAME_ABORT:]):
                print(f"!! 最近 {NO_FRAME_ABORT} 步没有截到任何帧（录制器找不到游戏对象），这局作废并自动重开", flush=True)
                aborted = True
                break
            if w.terminal_seen():
                break
            kill_t = w.first_kill_t()
            if kill_t is not None and w.steps and w.steps[-1]["t"] - kill_t > DEATH_GRACE_S * 1000:
                break
            if await page.evaluate("() => window.__semaRec.abortRequested()"):
                aborted = True
                break
            if args.max_seconds and time.monotonic() - t_wall0 > args.max_seconds:
                aborted = True
                break
        stop = await page.evaluate("() => window.__semaRec.stop()")
        t_stop = stop["t"]
        for _ in range(200):  # let in-flight JPEG encodes finish (<= 10 s)
            d = await page.evaluate("() => window.__semaRec.drain()")
            w.add(d)
            if not d["pending"]:
                break
            await asyncio.sleep(0.05)
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001  (window closed / page crashed / Ctrl+C)
        LOG.info("page gone (%s); saving what we have", type(exc).__name__)
        aborted, alive = True, False
        t_stop = w.steps[-1]["t"] + args.interval_ms if w.steps else 0.0
    meta["ended_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    meta = w.finalize(meta, t_stop, args.interval_ms, aborted)
    return meta, alive


def episode_dir(args) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(args.out) / f"level_{args.level:02d}" / f"{stamp}_{uuid.uuid4().hex[:6]}"


# ------------------------------------------------------------------ capture check (spike)

async def run_check(mgr, args) -> dict:
    """Capture spike: occlusion pixel test, step timing and game fps for each encode mode."""
    modes = ["bitmap", "pixels"] if args.encode == "both" else [args.encode]
    out_dir = Path(args.out) / "_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Move both characters around for ~{args.check_seconds * len(modes):.0f}s and watch for flicker ...",
          flush=True)
    reports = {m: await _check_mode(mgr, args, m, out_dir) for m in modes}
    (out_dir / "report.json").write_text(json.dumps(reports, indent=1))
    return reports


async def _check_mode(mgr, args, mode: str, out_dir: Path) -> dict:
    import io

    import numpy as np
    from PIL import Image

    page = mgr.page
    fps_js = "() => { const g = window.__fbwg_game; return g && g.time ? g.time.fps : null; }"
    await asyncio.sleep(1.0)
    fps_before = [await page.evaluate(fps_js) for _ in range(3)]
    await page.evaluate("c => window.__semaRec.start(c)",
                        {"intervalMs": args.interval_ms, "jpegQuality": args.quality, "encode": mode,
                         "size": [args.width, args.height]})
    fps_during, steps = [], []
    t_end = time.monotonic() + args.check_seconds
    while time.monotonic() < t_end:
        await asyncio.sleep(0.5)
        fps_during.append(await page.evaluate(fps_js))
        steps.extend((await page.evaluate("() => window.__semaRec.drain()"))["steps"])
    await page.evaluate("() => window.__semaRec.stop()")
    for _ in range(100):
        d = await page.evaluate("() => window.__semaRec.drain()")
        steps.extend(d["steps"])
        if not d["pending"]:
            break
        await asyncio.sleep(0.1)

    def img(b64):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))

    checks = [occlusion_check(img(s["frames"]["full"]), img(s["frames"]["hide_wg"]), img(s["frames"]["hide_fb"]),
                              s["sprite_bounds"]) for s in steps if s.get("frames") and s["frames"].get("full")]
    if steps and steps[-1].get("frames"):
        for k in FRAME_KINDS:
            (out_dir / f"{mode}_{k}.jpg").write_bytes(base64.b64decode(steps[-1]["frames"][k]))
    fd = [f for f in fps_during if f]
    lag = [s["t_fire"] - s["t_scheduled"] for s in steps if s.get("t_scheduled") is not None]
    return {
        "encode": mode, "n_captures": len(steps),
        "occlusion_pass": sum(c["pass"] for c in checks), "occlusion_total": len(checks),
        "occlusion_failures": [c for c in checks if not c["pass"]][:3],
        "interval": interval_stats(steps),
        "timer_lag_ms_max": max(lag) if lag else None,
        "fps_before": fps_before, "fps_during_mean": statistics.fmean(fd) if fd else None,
        "fps_during_min": min(fd, default=None),
        "renderType": "webgl" if (await page.evaluate("() => window.__fbwg_game.renderType")) == 2 else "canvas",
        "sample_frames": str(out_dir),
    }


def occlusion_check(full, hide_wg, hide_fb, bounds, pad=48, thr=40, min_changed=150, max_outside=30) -> dict:
    """Pixel test on RGB arrays: hiding X must change >= min_changed pixels near X (X really disappears) and at most
    max_outside pixels anywhere else (nothing else moves). bounds: {"fb": [x, y, w, h], "wg": ...} canvas pixels of
    the sprite's anchor box; the character drawing extends above it, hence the taller window."""
    import numpy as np

    res = {"pass": True}
    for who, hid in (("wg", hide_wg), ("fb", hide_fb)):
        b = bounds.get(who) if bounds else None
        if not b:
            res[who] = "no bounds"
            res["pass"] = False
            continue
        changed = np.abs(full.astype(np.int16) - hid.astype(np.int16)).sum(-1) > thr
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        x0, x1 = int(max(0, cx - pad)), int(min(full.shape[1], cx + pad))
        y0, y1 = int(max(0, cy - 1.6 * pad)), int(min(full.shape[0], cy + pad))
        inside = int(changed[y0:y1, x0:x1].sum())
        outside = int(changed.sum()) - inside
        ok = inside >= min_changed and outside <= max_outside
        res[who] = {"inside_px": inside, "outside_px": outside, "pass": ok}
        res["pass"] = res["pass"] and ok
    return res


# ------------------------------------------------------------------ main

def free_port(start: int = 8101, end: int = 8200) -> int:
    """A port in [start, end) nobody listens on.

    Tried in random order: the server binds it only later, and two programs started together would both be given the first one.
    """
    import random
    import socket

    for port in random.SystemRandom().sample(range(start, end), end - start):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in {start}-{end - 1}")


async def main_async(args) -> int:
    from env.game_launcher import GameLauncher, append_url_suffix

    port = args.port or free_port()
    launcher = GameLauncher(GAME_NAME, port=port)
    url = append_url_suffix(launcher.start(), f"?level={args.level}")
    mgr = make_manager(url, args.seed, args.width, args.height)
    summary = []
    try:
        await new_episode(mgr, url, first=True)
        if args.check:
            print(json.dumps(await run_check(mgr, args), indent=1))
            return 0
        print(f"Recording level {args.level}. Watergirl = W/A/D, Fireboy = arrows. "
              f"{args.abort_key} = abort episode; close the window or Ctrl+C to stop.", flush=True)
        n = 0
        while args.episodes is None or n < args.episodes:
            ep = episode_dir(args)
            meta, alive = await record_episode(mgr, args, ep, url)
            n += 1
            iv = meta.get("step_interval") or {}
            line = (f"[{n}] {meta['outcome']:<7} {meta['n_steps']:4d} steps  "
                    f"dt mean {iv.get('mean_ms', 0):.1f} / max {iv.get('max_ms', 0):.1f} ms  -> {ep}")
            if meta.get("death"):
                line += f"  (died: {meta['death']['who']})"
            print(line, flush=True)
            summary.append(meta["outcome"])
            if args.split and meta["n_steps"]:
                from split_roles import split_episode
                split_episode(ep)
            if not alive:
                break
            if args.episodes is None or n < args.episodes:
                await new_episode(mgr, url, first=False)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        try:
            await mgr.close()
        finally:
            launcher.stop()
    if summary:
        print("session:", {k: summary.count(k) for k in sorted(set(summary))})
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--episodes", type=int, default=None, help="stop after N episodes (default: until window closed)")
    p.add_argument("--out", default=str(ROOT / "results/demos"))
    p.add_argument("--port", type=int, default=None, help="game server port (default: first free from 8101)")
    p.add_argument("--quality", type=float, default=0.90, help="JPEG quality 0-1 (native client uses 90)")
    p.add_argument("--interval-ms", type=float, default=200.0)
    p.add_argument("--abort-key", default="Escape", help="KeyboardEvent.code that aborts an episode")
    p.add_argument("--seed", type=int, default=None, help="seed Math.random (default: unseeded, like evaluation)")
    p.add_argument("--max-seconds", type=float, default=600, help="safety cap per episode (saved as abort)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--encode", choices=["bitmap", "pixels", "both"], default=None,
                   help="frame snapshot path (see page_recorder.js); default bitmap, --check default both")
    p.add_argument("--split", action="store_true", help="also write roles/*.jsonl after each episode")
    p.add_argument("--check", action="store_true", help="capture spike: occlusion/timing/fps report, no recording")
    p.add_argument("--check-seconds", type=float, default=20.0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.encode is None:
        args.encode = "both" if args.check else "bitmap"
    if args.encode == "both" and not args.check:
        raise SystemExit("--encode both is only for --check")
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
