"""The real game behind the synchronous environment interface of Stage 1 data generation and Stage 2 DAgger.

`LiveGameEnv` implements both `gen_teacher_data.RolloutEnvAdapter` (named snapshots) and `dagger_rewind.RingSnapshotEnv`
(ring buffer) on a headless Chromium page with the Stage 0 kernel (fixed_clock.js, snapshot.js, page_recorder.js).
`LivePool` owns the game server and the browsers, one per worker thread, and runs episodes on them in parallel:

    with LivePool(pages=8) as pool:
        env = pool.open(0, level=5, seed=1005, conflict=cfg, jitter_px=(4.0, -7.5))
        g, e = env.capture_dual_frames("fb")        # JPEG bytes, partner hidden, fog applied
        rec = env.step(2, 7)                        # CCG-10 ids; {"state": ..., "mechanisms": ...}

One decision step is 6 slots x 2 frames; only frame 12 is rendered. The environment counts decision steps itself and
saves the count with every snapshot, so a rewind also takes back how long a role is still privately frozen (Mech I).
The memory of a recurrent teacher (`carried`) and what a role saw before the fog hid it go back in the same way.
Training levels only.

Python side: Playwright runs on one event loop in a background thread; the methods here block the calling thread.
"""
from __future__ import annotations

import asyncio
import base64
import json
import socket
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"
for _p in (str(ROOT / "tools"), str(GW)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import batch_rollout as br  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import record_demo as rd  # noqa: E402
import sema_format as sf  # noqa: E402
import strict_v3 as sv  # noqa: E402

REF_ACTIONS = ROOT / "configs" / "stage0" / "ref_actions.json"
ROLES = ("fb", "wg")
LOAD_TIMEOUT_S = 90.0
CALL_TIMEOUT_S = 180.0                                     # any single call: a browser that hangs must not stop a long run
JPEG_QUALITY = 0.90

_KEY_BIT = {"W": 1, "A": 2, "D": 4}
ACTION_BITS: tuple[tuple[int, ...], ...] = tuple(
    tuple(sum(_KEY_BIT[k] for k in slot.split()) for slot in ccg10.ccg10_slots(a)) for a in range(len(ccg10.CCG10_NAMES))
)

# Everything the environment does in the page. Keys are set on the characters directly, as in batch_rollout.js.
_PAGE_JS = r"""() => {
  if (window.__semaLive) return;
  const game = () => window.__fbwg_game || window.Phaser.GAMES[0];
  const level = () => game().state.getCurrentState();
  const record = () => ({ state: window.gameAPI.getState(), mechanisms: window.__semaMechanisms() });
  const keys = (p, bits) => {
    p.cursors.up.isDown = (bits & 1) !== 0; p.cursors.left.isDown = (bits & 2) !== 0; p.cursors.right.isDown = (bits & 4) !== 0;
  };
  window.__semaLive = {
    record,
    step(fb, wg, draw) {
      const s = level(), clock = window.__semaClock;
      for (let i = 0; i < 6; i++) {
        keys(s.pers1, fb[i]); keys(s.pers2, wg[i]);
        if (i < 5) clock.stepNoRender(2);
        else if (draw) { clock.stepNoRender(1); clock.step(1); }
        else clock.stepNoRender(2);
      }
      return record();
    },
    // Start position offset in px, the same way as applyConflictStart() in batch_rollout.js; the sprite follows at once
    // because the first picture and record are taken before any frame runs.
    jitter(dx) {
      const s = level(), m = game().physics.box2d.mpx(1);
      [s.pers1, s.pers2].forEach((p, i) => {
        if (!dx[i]) return;
        const b = p.body.data;
        b.m_xf.p.x -= dx[i] / m;
        b.m_sweep.c.x = b.m_sweep.c0.x = b.m_xf.p.x;
        b.SynchronizeFixtures();
        p.sprite.x += dx[i];
      });
    },
  };
}"""


# What only decorates (gems that bob, gleams) moves from the moment the level is built, and that depends on how fast the page loaded: the same start
# looked different at every load. With ?sema_look=N the virtual clock is set to frame LOOK_FRAME + N when the level is built, so the same N gives the
# same pictures. Nothing that the physics depends on is touched: fixed_clock.js starts the level at its frame 3600 as always.
LOOK_FRAME, LOOKS = 3300, 120
_LOOK_JS = r"""(() => {
  const asked = /[?&]sema_look=(\d+)(?:&|$)/.exec(window.location.search || "");
  if (!asked || !window.__semaClock) return;
  const FRAME = 1000 / 60, at = LOOK_FRAME + Number(asked[1]);
  window.__semaLook = { built: null };
  function setClock(g) {
    const c = window.__semaClock, s = c.getState(), ahead = (at - s.frames) * FRAME;
    window.__semaLook = { built: at, loaded: s.frames };
    if (s.frames > at) { window.__semaLook.built = -1; return; }
    // 1000: the clock's own start; counted up frame by frame as the clock does, for the same rounding.
    let vt = 1000;
    for (let i = 0; i < at; i++) vt += FRAME;
    c.setState(Object.assign(s, { vt: vt, frames: at, timers: s.timers.map(t => Object.assign({}, t, { at: t.at + ahead })) }));
    const t = g.time;
    t._started = Date.now() - 60000;                       // the gems bob with the time since the game was booted
    t.time = Date.now(); t.now = Math.floor(vt); t.prevTime = Math.floor(vt - FRAME); t.elapsed = t.now - t.prevTime; t.elapsedMS = 17;
    g._deltaTime = FRAME / 2; g._spiraling = 0; g._lastCount = 1;
    if (window.__semaRng) window.__semaRng.setState(window.__semaSeed);
  }
  const timer = window.setInterval(() => {                 // on the virtual clock: before every frame
    const P = window.Phaser, g = window.__fbwg_game || (P && P.GAMES && P.GAMES[0]), states = g && g.state && g.state.states;
    for (const k of Object.keys(states || {})) {
      const st = states[k], build = st && st.loadComplete;  // called once the files are there; `create` only asks for them
      if (!st || typeof st.startLevel !== "function" || typeof build !== "function" || build.__semaLook) continue;
      st.loadComplete = function () { window.clearInterval(timer); setClock(g); return build.apply(this, arguments); };
      st.loadComplete.__semaLook = true;
    }
  }, FRAME);
})();""".replace("LOOK_FRAME", str(LOOK_FRAME))


class PageError(RuntimeError):
    """The browser or its page failed (crash, hang, load); another try on a new page may work."""


class LiveGameEnv:
    """One episode on one page. Made by `LivePool.open()`; opening the next episode on the page ends this one."""

    def __init__(self, wait: Callable[[Any], Any], page: Any, level: int, conflict: cs.ConflictConfig | None):
        self._wait = wait                                  # runs a coroutine on the event loop, blocking
        self._page = page
        self.level = int(level)
        self.conflict = conflict
        self.flipped = mv.flipped_groups(conflict)         # for the whole episode: `open` turns these groups round
        self.draw = True                                   # False: the canvas is not kept up to date, for whoever takes no pictures
        self.steps_done = 0
        self.restores = 0                                  # bumped by every restore: what a policy remembers is then void
        self._rec: dict[str, Any] | None = None
        self._frames: dict[str, tuple[bytes, bytes]] | None = None
        self._bodies: dict[str, Any] | None = None
        self._seen: dict[str, Any] = {}                    # role -> mechanism groups as it last saw them (fog)
        self.carried: dict[str, Any] = {}                  # what the policy remembers; replace it, never change it in place
        self._named: dict[str, tuple] = {}
        self._ring: deque[tuple] = deque()

    def _call(self, js: str, arg: Any = None) -> Any:
        return self._wait(self._page.evaluate(js, arg))

    # ---------------------------------------------------------------- playing

    def step(self, action_fb: int, action_wg: int) -> dict[str, Any]:
        """Play one decision step; a privately frozen role (Mech I) gets no keys.

        After "success" or "death" the episode is over: the state stays as it is (the game itself would leave the level).
        """
        rec = self.get_step_record()
        if rec["mechanisms"]["terminal"]:
            return rec
        bits = []
        for role, a in zip(ROLES, (action_fb, action_wg)):
            frozen = self.conflict is not None and self.conflict.is_role_frozen(role, self.steps_done)
            bits.append(list(ACTION_BITS[0 if frozen else int(a)]))
        rec = self._noted(self._call("([a, b, draw]) => window.__semaLive.step(a, b, draw)", [*bits, self.draw]))
        self.steps_done += 1
        self._rec, self._frames, self._bodies = rec, None, None
        return rec

    def get_step_record(self) -> dict[str, Any]:
        """`{"state": gameAPI.getState(), "mechanisms": __semaMechanisms()}` of the current state. Do not modify it.

        `mechanisms.flipped`: the groups of Mechanism II, theta = B, without which `mechanisms.groups`, the state of the levers and
        buttons, does not say whether a door is open (`mech_validator._group_state`). Private: for checks only, never for a text."""
        if self._rec is None:
            self._rec = self._noted(self._call("() => window.__semaLive.record()"))
        return self._rec

    def _noted(self, rec: dict[str, Any]) -> dict[str, Any]:
        if rec.get("mechanisms"):
            rec["mechanisms"]["flipped"] = list(self.flipped)
        return rec

    def capture_dual_frames(self, role: str) -> tuple[bytes, bytes]:
        """`(Global 448x320, Ego 256x256)` JPEGs of what `role` sees now. Both roles are drawn in one call."""
        if self._frames is None:
            cap = self._call(
                "q => window.__semaRec.captureDual({quality: q, mode: 'bitmap', occlude: true, split: true})", JPEG_QUALITY)
            if not cap or not cap.get("frames"):
                raise PageError(f"level {self.level}: capture failed at step {self.steps_done}")
            f = cap["frames"]
            self._frames = {r: (base64.b64decode(f[f"global_{r}"]), base64.b64decode(f[f"ego_{r}"])) for r in ROLES}
        return self._frames[role]

    # ---------------------------------------------------------------- what the privileged teacher needs

    def teacher_obs(self, role: str, step: int, queue: dict[str, Any], dag_nodes: list[dict], max_steps: int = 300) -> list[float]:
        """The 393 numbers the Stage 0.5 teacher was trained on, from the same code (observeV2 in batch_rollout.js).

        teacher_obs.build_actor_obs() does not give the same numbers for the same state, so a teacher trained in the
        page must not be fed from it. Under fog the numbers also hold what `role` saw earlier, so ask at every step.
        Under a mask an episode cannot be joined on the way without that memory, as in the kernel.
        """
        if step > 0 and role not in self._seen and self.conflict is not None and self.conflict.masks_remote_signals:
            raise ValueError(f"{role} is asked for the first time at step {step} of an episode under a mask: what it saw before is missing")
        opts = {"version": sv.OBS_VERSION, "step": int(step), "maxSteps": int(max_steps), "queue": queue, "comm": True, "dagNodes": dag_nodes,
                "conflict": self.conflict.to_js_config() if self.conflict is not None else None,
                "memory": self._seen.get(role) or {"on": {}, "recv": {}, "turns": {}, "was": {}}}
        obs, memory = self._call("([r, o]) => [window.__semaBatchRollout.observeV2(r, o), o.memory]", [ROLES.index(role), opts])
        self._seen = {**self._seen, role: memory}          # a new dict: snapshots keep the old one
        return obs

    def safety_mask(self, role: str) -> list[bool]:
        """CCG-10 actions after which `role` is still alive two steps later, tried out in the engine."""
        import teacher_obs as tobs

        return [bool(x) for x in self._wait(tobs.compute_safety_mask_browser(self._page, role))]

    def device_places(self) -> list[list[float] | None]:
        """Where the body of every device is now, in pixels and in the order of `mechanisms.devices`: as batch_rollout.js looks
        it up. The recorder has no position for buttons and levers, and the one on the map is some pixels off."""
        return self.bodies()["devices"]

    def gate_ways(self) -> dict[str, float | None]:
        """Device id -> how far it is on its way from rest (0) to open (1) now, by the limits of its joint in the engine."""
        ways = self._call(_WAYS_JS)
        return {d["id"]: ways[d["i"]] for d in self.get_step_record()["mechanisms"]["devices"]}

    def bodies(self) -> dict[str, Any]:
        """`device_places()` and `chars`, the exact positions of both characters' bodies by role: the recorder rounds to 0.1 px."""
        if self._bodies is None:
            self._bodies = self._call(_PLACES_JS)
        return self._bodies

    # ---------------------------------------------------------------- snapshots

    def _memo(self) -> tuple:
        return self.steps_done, self._rec, self._frames, self._seen, self.carried

    def _recall(self, memo: tuple) -> None:
        self.steps_done, self._rec, self._frames, self._seen, self.carried = memo
        self._bodies = None
        self.restores += 1

    def save_snapshot(self, key: str) -> Any:
        info = self._call("k => window.__semaSnapshot.save(k)", key)
        self._named[key] = self._memo()
        return info

    def load_snapshot(self, key: str) -> bool:
        if key not in self._named:
            raise KeyError(f"no snapshot {key!r}")
        self._call("k => window.__semaSnapshot.load(k)", key)
        self._recall(self._named[key])
        return True

    def drop_snapshot(self, key: str) -> None:
        self._call("k => window.__semaSnapshot.drop(k)", key)
        self._named.pop(key, None)

    def push_ring(self, max_len: int = 20) -> int:
        n = int(self._call("n => window.__semaSnapshot.pushRing(n)", int(max_len)))
        self._ring.append(self._memo())
        while len(self._ring) > n:
            self._ring.popleft()
        return n

    def restore_ring(self, steps_ago: int) -> bool:
        """Back to the state `steps_ago` pushes before the latest one. The ring keeps its entries, as in snapshot.js."""
        if not 0 <= int(steps_ago) < len(self._ring):
            return False
        if not self._call("n => window.__semaSnapshot.restoreRing(n)", int(steps_ago)):
            return False
        self._recall(self._ring[len(self._ring) - 1 - int(steps_ago)])
        return True

    def clear_ring(self) -> None:
        self._call("() => window.__semaSnapshot.clearRing()")
        self._ring.clear()


class LivePool:
    """The game server and `pages` browsers. Page i must only be used by one thread at a time."""

    def __init__(self, pages: int = 1, headless: bool = True, call_timeout_s: float = CALL_TIMEOUT_S):
        self.n, self.headless, self.call_timeout_s = int(pages), headless, float(call_timeout_s)
        self._mgrs: list[Any] = [None] * self.n
        self._crash: list[Any] = [None] * self.n           # one future per browser, done when its page has crashed

    # ---------------------------------------------------------------- lifetime

    def __enter__(self) -> "LivePool":
        from env.game_launcher import GameLauncher

        # A port chosen by the system: two runs started together would both take the first free one of rd.free_port().
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self._launcher = GameLauncher(rd.GAME_NAME, port=port)
        self._base = self._launcher.start()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="live-env", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        try:
            for i in range(self.n):
                self.discard(i)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)
            self._loop.close()
            self._launcher.stop()

    async def _or_crash(self, i: int, coro) -> Any:
        """The result of `coro`, or an error as soon as page i crashes: playwright leaves a call to a crashed page waiting."""
        task, crash = asyncio.ensure_future(coro), self._crash[i]
        try:
            await asyncio.wait({task} if crash is None else {task, crash}, return_when=asyncio.FIRST_COMPLETED)
            if not task.done():
                raise PageError("the page crashed")
            return task.result()
        finally:
            if not task.done():
                task.cancel()

    def _wait(self, coro, timeout_s: float | None = None) -> Any:
        from playwright.async_api import Error

        limit = self.call_timeout_s if timeout_s is None else timeout_s
        future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(coro, limit), self._loop)
        try:
            return future.result(limit + 30)  # the loop itself may hang
        except (Error, TimeoutError, ConnectionError) as exc:
            raise PageError(f"{type(exc).__name__}: {str(exc) or f'no answer after {limit:g} s'}") from exc

    def discard(self, i: int) -> None:
        """Close browser i; the next `open` starts a new one."""
        m, self._mgrs[i] = self._mgrs[i], None
        if m is not None:
            try:
                self._wait(asyncio.wait_for(m.close(), 20))
            except Exception as exc:  # noqa: BLE001 - it is being thrown away
                print(f"[live_env] closing browser {i}: {type(exc).__name__}: {exc}", file=sys.stderr)

    def version(self, i: int) -> str:
        """Of browser i: another one may draw the same state with other pixels."""
        return self._mgrs[i].page.context.browser.version

    # ---------------------------------------------------------------- episodes

    def open(
        self,
        i: int,
        level: int,
        seed: int,
        *,
        conflict: cs.ConflictConfig | None = None,
        jitter_px: Sequence[float] = (0.0, 0.0),
        look: int | None = None,
    ) -> LiveGameEnv:
        """A fresh load of a training level on page i, at the first playable frame, with the conflict scenario applied.

        `look` (0 to LOOKS - 1) fixes what the decorations look like at the start, so that the pictures can be made again. None: by chance."""
        lv = int(level)
        cs.assert_not_holdout(lv, allow_holdout=False)
        if lv not in cs.TRAIN_LEVELS:
            raise ValueError(f"level {lv} is not a training level")
        if conflict is not None and conflict.level != lv:
            raise ValueError(f"conflict scenario of level {conflict.level} on level {lv}")
        cs.sr.guard(seed)
        if look is not None and not 0 <= int(look) < LOOKS:
            raise ValueError(f"look {look}: 0 to {LOOKS - 1}")
        if look is not None and self._mgrs[i] is None:      # the first page of a new browser draws a few pixels otherwise than all later ones
            self._wait(self._load(i, lv, int(seed), look))
        self._wait(self._load(i, lv, int(seed), look))
        env = LiveGameEnv(lambda coro: self._wait(self._or_crash(i, coro)), self._mgrs[i].page, lv, conflict)
        call = env._call
        call(_PAGE_JS)
        call("cfg => window.__semaRec.setConflictConfig(cfg)", conflict.to_js_config() if conflict else None)
        if call("() => window.__semaRec.images") != pc.IMAGES:
            raise RuntimeError(f"page_recorder.js does not draw the pictures of prompt_contract.IMAGES ({pc.IMAGES})")
        if any(jitter_px):
            call("dx => window.__semaLive.jitter(dx)", [float(x) for x in jitter_px])
        if conflict is not None:
            call("() => window.__semaRec.applyInitialPhaseFlip()")
        return env

    async def _load(self, i: int, level: int, seed: int, look: int | None = None) -> None:
        """Not through BrowserGameManager.start(): that calls gameAPI.init() while the level loads, and init() counts its
        30 s timeout on the virtual clock, which jumps 60 s ahead there; it then navigates again, at a random moment.
        Called once the level is playable, init() finds it running and returns at once."""
        from env.game_state_tracker import INIT_GAME_API_SCRIPT

        if self._mgrs[i] is None:
            m = rd.make_manager(self._base, None, 1280, 720)
            m.config.headless = self.headless
            self._mgrs[i] = m
            await m._launch_browser()
            await m._install_page_scripts()
            await m.page.add_init_script(_LOOK_JS)
            crash = self._crash[i] = self._loop.create_future()
            m.page.on("crash", lambda *_: crash.done() or crash.set_result(True))
        page = self._mgrs[i].page
        await page.goto(f"{self._base}?level={level}&sema_seed={seed}&sema_clock=fixed{'' if look is None else f'&sema_look={int(look)}'}", wait_until="domcontentloaded")
        t0 = time.monotonic()
        while True:
            # From the held-back start on, run the last frames before the level is playable without drawing them.
            clock = await page.evaluate("""() => {
              const c = window.__semaClock; let s = c.state();
              for (let k = 0; k < 600 && s.playable_at === null && s.frames >= 3600; k++) { c.stepNoRender(1); s = c.state(); }
              return s; }""")
            if clock["playable_at"] is not None:
                break
            if time.monotonic() - t0 > LOAD_TIMEOUT_S:
                raise PageError(f"level {level} not playable after {LOAD_TIMEOUT_S:.0f} s: {clock}")
            await asyncio.sleep(0.05)
        await page.evaluate(INIT_GAME_API_SCRIPT)
        fix = await page.evaluate("() => window.__semaClock.fixAtPlayable(600)")
        if not fix.get("aligned"):
            raise PageError(f"level {level}: clock not aligned: {fix}")
        if look is not None and (built := await page.evaluate("() => window.__semaLook")).get("built") != LOOK_FRAME + int(look):
            raise PageError(f"level {level}: not built at frame {LOOK_FRAME} + {look}: {built}")
        await br.install_trigger_starts(page, level)

    def run(
        self,
        jobs: Iterable[Any],
        play: Callable[[int, Any], Any],
        on_result: Callable[[Any, Any], bool],
        *,
        max_failures_in_a_row: int = 3,
    ) -> int:
        """Play jobs on all pages until they run out or `on_result(job, result)` returns True (enough collected).

        `play(page_index, job)` runs in a worker thread; `on_result` never runs twice at the same time, and also gets the
        jobs that were still playing when it had enough. A job that raises
        is reported, its browser replaced, and the job skipped; too many in a row stop the run with the last error.
        Returns the number of failed jobs.
        """
        todo, lock = iter(jobs), threading.Lock()
        stop, failed, in_a_row = False, 0, 0

        def work(i: int) -> None:
            nonlocal stop, failed, in_a_row
            while True:
                with lock:
                    job = None if stop else next(todo, None)
                if job is None:
                    return
                try:
                    res = play(i, job)
                except Exception as exc:  # noqa: BLE001 - one bad episode must not lose a long run
                    print(f"[live_env] {job}: {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr, flush=True)
                    self.discard(i)
                    with lock:
                        failed, in_a_row = failed + 1, in_a_row + 1
                        if in_a_row >= max_failures_in_a_row:
                            stop = True
                            raise
                    continue
                with lock:
                    in_a_row = 0
                    try:
                        stop = bool(on_result(job, res)) or stop
                    except BaseException:
                        stop = True
                        raise

        with ThreadPoolExecutor(self.n) as threads:
            futures = [threads.submit(work, i) for i in range(self.n)]
        for f in futures:
            f.result()
        return failed


# ------------------------------------------------------------------ stand-in teacher and VLM client

# How far every gate has gone: 0 at rest, 1 at the other limit of its own joint; a fan: whether its wind is drawn. null: nothing to tell it by.
_WAYS_JS = """() => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState();
  return s.objects.map(o => { if (!o || !o.options || o.signal != null) return null;
    if (o.options.type === 'wind') return o.windEffect ? +!!o.windEffect.visible : null;
    const j = o.joint; if (!j || o.options.type !== 'platform') return null;
    const turns = !j.GetJointTranslation, now = turns ? j.GetJointAngleRadians() : j.GetJointTranslation(), lo = j.GetLowerLimit(), hi = j.GetUpperLimit();
    const end = turns && o.options.properties.dtheta > 0 ? hi : lo;
    return end ? Math.min(1, Math.max(0, now / end)) : null; }); }"""


_PLACES_JS = """() => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState();
  const bodyOf = o => { const b = o.body || (o.sprite && o.sprite.body) || (o.platform && o.platform.body) || null, j = o.joint;
    if (b && b.data) return b.data;
    if (!j || o.platform1) return null;
    return j.m_bodyB && j.m_bodyB.m_type !== 0 ? j.m_bodyB : j.m_bodyA && j.m_bodyA.m_type !== 0 ? j.m_bodyA : null; };
  const at = b => [-b.m_xf.p.x * 32, -b.m_xf.p.y * 32];
  return { chars: { fb: at(s.pers1.body.data), wg: at(s.pers2.body.data) },
           devices: s.objects.map(o => { if (!o || !o.options) return null; const b = bodyOf(o); return b ? at(b) : [o.options.x, o.options.y]; }),
           states: s.objects.map(o => o && +o.state ? 1 : 0) }; }"""


def ref_action_teacher(level: int) -> Callable[[str, dict[str, Any], sf.TaskQueue, int], dict[str, Any]]:
    """The Stage 0 reference episode of a level as a `teacher_fn`, to exercise the pipeline before a teacher exists.

    It plays by step number only (page seed any, no jitter, no private delay), never sends messages and knows nothing
    about other states: NOT a source of training data.
    """
    actions = json.loads(REF_ACTIONS.read_text(encoding="utf-8"))[str(int(level))]["actions"]

    def fn(role: str, _rec: dict[str, Any], _q: sf.TaskQueue, t: int) -> dict[str, Any]:
        a = actions[t][ROLES.index(role)] if 0 <= t < len(actions) else 0
        return {"action_probs": [float(k == a) for k in range(10)], "comm_id": 0}

    return fn


_REQUESTS: dict[int, list[dict[str, Any]]] = {}


def _reference_requests(env: LiveGameEnv) -> list[dict[str, Any]]:
    """Where the reference episode could have used a NEED: one role sets off a mechanism that the other one stands near.

    Plays the reference episode once from the current state and comes back. Per level; the result does not depend on
    the episode, because the reference actions only work from the reference start anyway.
    """
    import gen_teacher_data as gtd
    import sidecar_events as se

    if env.level in _REQUESTS:
        return _REQUESTS[env.level]
    if env.steps_done:
        raise ValueError("the reference episode has to be planned at its first step")
    actions = json.loads(REF_ACTIONS.read_text(encoding="utf-8"))[str(env.level)]["actions"]
    env.save_snapshot("reference_start")
    recs = [env.get_step_record()]
    for a in actions:
        recs.append(env.step(*a))
    env.load_snapshot("reference_start")
    env.drop_snapshot("reference_start")

    sidecar = se.load_sidecar(env.level)
    devices = {d["id"]: d for d in sidecar.get("devices", ())}

    def near(role: str, t: int, ids: Iterable[str], dist: float) -> dict[str, Any] | None:
        x, y = mv._char_pos(recs[t], role) or (float("inf"),) * 2
        hits = [d for d in (devices[k] for k in ids if k in devices) if (d["x"] - x) ** 2 + (d["y"] - y) ** 2 <= dist ** 2]
        return hits[0] if hits else None

    out: list[dict[str, Any]] = []
    for group, info in (sidecar.get("groups") or {}).items():
        for t in range(1, len(recs)):
            if not (mv.trigger_state(recs[t - 1], group) == 0 and mv.trigger_state(recs[t], group) == 1):
                continue
            for i, operator in enumerate(ROLES):
                if near(operator, t, info.get("triggers") or (), mv.TRIGGER_RADIUS_PX) is None:
                    continue
                asker = ROLES[1 - i]
                # Late enough that the forks of a twin (32 steps) reach it, early enough that waiting makes a difference.
                for ask in range(t - 4, max(-1, t - 30), -1):
                    dev = near(asker, ask, info.get("receivers") or (), mv.BLOCKED_DIST_PX)
                    if dev is not None and any(a[i] for a in actions[ask + 1:t]):
                        header = gtd.build_comm_header("NEED", color=se.group_color(int(group)), obj=str(dev["type"]),
                                                       cell=(int(dev["x"] // 128), int(dev["y"] // 128)))
                        out.append({"ask": ask, "on": t, "asker": asker, "operator": operator, "group": int(group),
                                    "header": header})
                        break
                break
    _REQUESTS[env.level] = sorted(out, key=lambda r: r["ask"])
    return _REQUESTS[env.level]


def ref_comm_teacher(env: LiveGameEnv) -> tuple[Callable[..., dict[str, Any]], Callable[..., tuple]]:
    """`(teacher_fn, comm_header_fn)`: the reference episode, played by two roles that ask each other for help.

    Where the reference run needs it (`_reference_requests`), one role sends NEED and the other plays its part only once
    it sees that task; without the message it stands still. So the episode succeeds as recorded, while a fork without the
    message really goes differently in the engine. A stand-in to exercise twins and VoI before a teacher exists: NOT a
    source of training data.
    """
    import gen_teacher_data as gtd

    plan, ref = _reference_requests(env), ref_action_teacher(env.level)
    need, ack = gtd.COMM_PRIMITIVES.index("NEED"), gtd.COMM_PRIMITIVES.index("ACK")

    def task(r: dict[str, Any], q: sf.TaskQueue) -> int | None:
        return next((n for n, t in q.open.items() if t["from"] == r["asker"] and t["header"] == r["header"]), None)

    def fn(role: str, rec: dict[str, Any], q: sf.TaskQueue, t: int) -> dict[str, Any]:
        out = ref(role, rec, q, t)
        for r in plan:
            if role == r["asker"] and t == r["ask"]:
                out["comm_id"] = need
            if role == r["operator"] and r["ask"] < t < r["on"]:
                n = task(r, q)
                if n is None:
                    out["action_probs"] = [1.0] + [0.0] * 9
                elif t == r["ask"] + 1:
                    out["comm_id"] = ack
        return out

    def header(role: str, comm_id: int, _rec: dict[str, Any], q: sf.TaskQueue, _sidecar: Any = None) -> tuple:
        if comm_id == need:
            now = env.steps_done
            r = next(r for r in plan if r["asker"] == role and r["ask"] == now)
            return r["header"], {"group": r["group"]}
        mine = [n for n, t in q.open.items() if t["from"] != role]
        return (gtd.build_comm_header("ACK", task_ref=max(mine)), {"open": True}) if mine else (None, None)

    return fn, header


class VLMDown(RuntimeError):
    """The policy server does not answer."""


class VLMPolicy:
    """`vlm_fn` of `run_dagger_episode`: the served model, asked with the same dual-view prompt as the evaluation.

    The defaults are the v3.1 prompt (prompt_contract.V31). Whoever starts the policy checks it against the model.

    `policy` is an `eval_sema.HttpPolicy` or anything with its call signature. One instance per episode.
    """

    def __init__(self, env: LiveGameEnv, policy: Callable[..., tuple], *, seed: int, hist_actions: bool = True,
                 prompt_style: str = "v3", max_errors_in_a_row: int = 5):
        self.env, self.policy, self.seed, self.hist_actions = env, policy, int(seed), hist_actions
        self.prompt_style = prompt_style
        self.max_errors = int(max_errors_in_a_row)
        self.errors_in_a_row = 0
        self.not_ccg10 = 0
        self._last: dict[str, dict[str, Any]] = {}
        self.last_cot: dict[str, str | None] = {}          # per role, for the history of recovery samples

    def __call__(self, role: str, _rec: dict[str, Any], q: sf.TaskQueue, t: int) -> tuple[int, str | None]:
        import eval_sema as es

        g, e = (es.b64_to_data_url(base64.b64encode(b).decode()) for b in self.env.capture_dual_frames(role))
        extra = q.view(role, t)
        last = self._last.get(role)
        if last is not None and (last["restores"], last["t"]) != (self.env.restores, t - 1):
            last = None                                    # rewound since: that turn did not lead here
        msgs = es.build_dual_messages(role, self.env.level, [last] if last else [], g, e, extra,
                                      hist_actions=self.hist_actions, prompt_style=self.prompt_style)
        text, _sec, err = self.policy(msgs, es.request_seed(self.seed, t, role), active_task_ids=q.active_task_ids())[:3]
        if err:
            self.errors_in_a_row += 1
            if self.errors_in_a_row >= self.max_errors:
                raise VLMDown(f"{self.errors_in_a_row} failed requests in a row, last: {err}")
        else:
            self.errors_in_a_row = 0
        aid = ccg10.parse_ccg10_id(text[text.rfind("</think>") + len("</think>"):]) if "</think>" in text else None
        if aid is None:
            aid = 0
            self.not_ccg10 += not err
        msg = sf.extract_msg(text)
        if msg:
            msg = msg[:es.MSG_MAX_CHARS]
        cot = self.last_cot[role] = sf.extract_cot(text)
        self._last[role] = {"t": t, "restores": self.env.restores, "url": (g, e), "extra": extra,
                            "action": ccg10.ccg10_string(aid), "msg": msg, "cot": cot}
        return aid, msg
