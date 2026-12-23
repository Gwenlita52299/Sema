// SEMA fixed-step game clock (P0 #2 of the RL-trajectory-audit review, 2026-12-08).
// Injected with page.add_init_script after GameWorld's speed-control script; it only acts when the URL carries
// ?sema_clock=fixed (tools/eval_sema.py --clock fixed).
//
// Why: with the default clock the game runs on the wall clock while unpaused (6 x 33 ms per step), so the number of
// game frames per step and their lengths vary from run to run, and the same actions can end differently (an L6
// success replayed open-loop died at step 16 / 21 on two runs). Here game time is virtual: performance.now(),
// Date.now(), requestAnimationFrame and setTimeout / setInterval all run on a clock that only moves in 1/60 s frames
// (the game gates the first ~2 s of input with a timer, so timers must be virtual too).
//   - the page free-runs, one frame per ~16.7 ms of wall time, so the game can load and GameWorld's gameAPI (which
//     polls with setTimeout) can initialise;
//   - canonical start: loading ends at a wall-clock moment, but the level's startLevel() is held back and called at
//     the end of frame START_FRAME, always the same virtual time. The frames until then are run at once, without
//     rendering. Phaser floors the animation-frame time, so Box2D steps last 16 or 17 ms in a pattern that depends on
//     the frame number, and fans push with sin(game time): both now repeat exactly from load to load. The game loop's
//     leftover time and Math.random (seed_random.js) are reset at the same moment. A level that took longer than
//     START_FRAME to load is started late and reported as canonical: false;
//   - playableAt = the first frame with levelStarted and box2d unpaused (startLevel's 1600 + 400 ms timer). There the
//     clock parks itself: no frame runs until Python takes over. Timers that page scripts called from Python set while
//     it is parked (gameAPI.init) run on the wall clock, so awaiting them still works;
//   - fixAtPlayable() takes over exactly at playableAt;
//   - fix(align) stops free-running and, if fewer than `align` frames have passed since playableAt, runs frames until
//     exactly `align` have, so every episode starts the same number of game frames after the level became playable
//     whatever the loading time (lag_before_align > align means the page was too slow; the result says so);
//   - after that nothing moves unless Python calls step(n): n frames, each advancing the clock by 1000/60 ms, firing
//     due timers and then the queued animation-frame callbacks (Phaser's update + render).
// Do not await page promises that need timers (gameAPI.init / reset) after fix(): they would wait forever.
(function () {
  "use strict";
  if (!/[?&]sema_clock=fixed(?:&|$)/.test((window.location && window.location.search) || "")) return;
  var FRAME = 1000 / 60;
  var wallTimeout = window.setTimeout.bind(window);       // GameWorld's wall-clock timer, used only to free-run
  var vt = 1000;                                          // virtual performance.now()
  var DATE0 = 1767225600000;                              // virtual Date.now() at vt = 0 (fixed, 2026-01-01)
  var rafQ = [], rafId = 1, timers = [], timerId = 1, frames = 0, manual = false, playableAt = null;
  var autoFreezeOnPlayable = true;
  var START_FRAME = 3600;                                 // 60 s of virtual time: far longer than any level loads
  var WALL_ID = 1e9;                                      // ids of timers set while parked
  var parked = false, inFrame = false, heldStart = null, startedAt = null;
  var wallClear = window.clearTimeout.bind(window);

  performance.now = function () { return vt; };
  window.Date.now = function () { return DATE0 + vt; };

  window.requestAnimationFrame = function (cb) { var id = rafId++; rafQ.push({ id: id, cb: cb }); return id; };
  window.cancelAnimationFrame = function (id) { rafQ = rafQ.filter(function (q) { return q.id !== id; }); };

  function addTimer(h, ms, args, every) {
    if (parked && !inFrame && !every) return WALL_ID + wallTimeout(function () { run(h, args); }, ms);
    var id = timerId++;
    var d = Math.max(0, Number(ms) || 0);
    timers.push({ id: id, at: vt + d, h: h, args: args, every: every ? Math.max(d, 1) : 0 });
    return id;
  }
  function clearTimer(id) {
    if (id >= WALL_ID) { wallClear(id - WALL_ID); return; }
    timers = timers.filter(function (t) { return t.id !== id; });
  }
  window.setTimeout = function (h, ms) { return addTimer(h, ms, Array.prototype.slice.call(arguments, 2), false); };
  window.setInterval = function (h, ms) { return addTimer(h, ms, Array.prototype.slice.call(arguments, 2), true); };
  window.clearTimeout = clearTimer;
  window.clearInterval = clearTimer;

  function run(h, args) {
    try {
      if (typeof h === "function") h.apply(window, args); else (0, eval)(String(h));
    } catch (e) { console.error("[SemaClock]", e); }
  }

  function gameRef() {
    if (window.__fbwg_game) return window.__fbwg_game;
    var P = window.Phaser;
    return (P && P.GAMES && P.GAMES[0]) || null;
  }

  function playable() {
    // Stage 0 v3.1: anchor t=0 strictly on the FIRST movable physics frame after startLevel()'s
    // 1600ms+400ms timer unpauses Box2D (levelStarted === true && !box2d.paused).
    try {
      var g = gameRef();
      var st = g && g.state && g.state.getCurrentState ? g.state.getCurrentState() : null;
      var b2 = g && g.physics && g.physics.box2d;
      return !!(st && st.levelStarted && b2 && !b2.paused);
    } catch (e) { return false; }
  }

  function hookStart() {                                  // hold the level's startLevel() back until START_FRAME
    var g = gameRef(), sts = g && g.state && g.state.states;
    if (!sts) return;
    Object.keys(sts).forEach(function (k) {
      var st = sts[k];
      if (!st || typeof st.startLevel !== "function" || st.startLevel.__semaHeld) return;
      var orig = st.startLevel;
      st.startLevel = function () { heldStart = function () { orig.call(st); }; };
      st.startLevel.__semaHeld = true;
    });
  }

  function releaseStart() {
    var g = gameRef(), start = heldStart;
    heldStart = null;
    startedAt = frames;
    g._deltaTime = FRAME / 2;                             // half a frame left over: exactly one update per frame
    g._spiraling = 0;
    g._lastCount = 1;
    if (window.__semaRng) window.__semaRng.setState(window.__semaSeed);
    start();
  }

  function frame() {
    inFrame = true;
    try { frameBody(); } finally { inFrame = false; }
  }

  function advance() {                                    // one frame of virtual time: the clock and the due timers
    vt += FRAME;
    frames += 1;
    for (var guard = 0; guard < 1000; guard++) {          // timers due by now, earliest first (zero-delay chains too)
      var due = null;
      for (var i = 0; i < timers.length; i++) if (timers[i].at <= vt && (!due || timers[i].at < due.at)) due = timers[i];
      if (!due) break;
      if (due.every) due.at += due.every; else clearTimer(due.id);
      run(due.h, due.args);
    }
  }

  function frameBody() {
    advance();
    if (startedAt === null) hookStart();
    var q = rafQ;
    rafQ = [];
    for (var j = 0; j < q.length; j++) run(q[j].cb, [vt]);
    if (startedAt === null) hookStart();
    if (heldStart && frames >= START_FRAME) releaseStart();
    if (playableAt === null && playable()) {
      playableAt = frames;
      if (autoFreezeOnPlayable && !manual) manual = parked = true;
    }
  }

  function tick() {
    if (manual) return;
    frame();
    skipToStart();
    if (!manual) wallTimeout(tick, FRAME);
  }
  wallTimeout(tick, FRAME);

  // One frame with `logic(vt)` in place of the queued animation-frame callback `loop` (the game's own loop):
  // tools/recorder/batch_rollout.js runs the physics part of the game there. False = something else is queued too.
  function frameWith(loop, logic) {
    if (rafQ.length !== 1 || rafQ[0].cb !== loop) return false;
    inFrame = true;
    try {
      advance();
      rafQ[0].id = rafId++;                               // what running the callback and asking for the next one does
      logic(vt);
    } finally { inFrame = false; }
    return true;
  }

  function skipToStart() {
    if (heldStart && frames < START_FRAME) stepNoRender(START_FRAME - frames);
  }

  function noop() {}

  function stepNoRender(n) {
    var g = gameRef();
    var count = n || 1;
    if (!g) {
      for (var k = 0; k < count; k++) frame();
      return { frames: frames, vt: vt };
    }
    var origRender = g.renderer && g.renderer.render;
    var origUpdateRender = g.updateRender;
    if (g.renderer) g.renderer.render = noop;
    if (typeof g.updateRender === "function") g.updateRender = noop;
    try {
      for (var k2 = 0; k2 < count; k2++) frame();
    } finally {
      if (g.renderer && origRender) g.renderer.render = origRender;
      if (typeof origUpdateRender === "function") g.updateRender = origUpdateRender;
    }
    return { frames: frames, vt: vt };
  }

  window.__semaClock = {
    enableAutoFreeze: function (v) { autoFreezeOnPlayable = !!v; return autoFreezeOnPlayable; },
    playable: playable,
    fix: function (align) {
      manual = true;
      parked = false;
      var lag = playableAt === null ? null : frames - playableAt;
      if (align && lag !== null) while (frames - playableAt < align) frame();
      return { frames: frames, vt: vt, playable_at: playableAt, lag_before_align: lag, align: align || null,
               aligned: !!(lag !== null && (!align || lag <= align)) };
    },
    fixAtPlayable: function (maxFrames) {
      manual = true;
      parked = false;
      skipToStart();
      var limit = maxFrames || 600;
      var stepped = 0;
      while (playableAt === null && stepped < limit) {
        frame();
        stepped += 1;
      }
      var lag = playableAt === null ? null : frames - playableAt;
      return { frames: frames, vt: vt, playable_at: playableAt, lag_before_align: lag,
               stepped: stepped, started_at: startedAt, canonical: startedAt === START_FRAME,
               aligned: playableAt !== null && lag === 0 && startedAt === START_FRAME };
    },
    step: function (n) { for (var k = 0; k < (n || 1); k++) frame(); return { frames: frames, vt: vt }; },
    stepNoRender: stepNoRender,
    frameWith: frameWith,
    getState: function () {
      return {
        vt: vt,
        frames: frames,
        manual: manual,
        playableAt: playableAt,
        rafId: rafId,
        timerId: timerId,
        rafQ: rafQ.slice(),
        timers: timers.map(function (t) {
          return { id: t.id, at: t.at, h: t.h, args: t.args, every: t.every };
        }),
      };
    },
    setState: function (st) {
      vt = st.vt;
      frames = st.frames;
      manual = st.manual;
      playableAt = st.playableAt;
      rafId = st.rafId;
      timerId = st.timerId;
      rafQ = st.rafQ.slice();
      timers = st.timers.map(function (t) {
        return { id: t.id, at: t.at, h: t.h, args: t.args, every: t.every };
      });
    },
    state: function () {
      return { manual: manual, frames: frames, vt: vt, raf: rafQ.length, timers: timers.length,
               playable_at: playableAt, playable: playable(), auto_freeze: autoFreezeOnPlayable };
    }
  };
})();
