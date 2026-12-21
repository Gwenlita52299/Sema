// SEMA demo recorder — page side. Injected with page.add_init_script (no third_party edits).
//
// Exposes window.__semaRec:
//   start({intervalMs, jpegQuality, encode, size})  begin the 200 ms capture clock
//   stop()                            stop it (raw key events keep being logged)
//   drain()                           -> {events: [...], steps: [...]} since the last drain
//   capture3(q, mode, size)           one synchronous full / hide_wg / hide_fb capture (spike + tests)
//
// All timestamps are window.__realPerfNow() (unscaled performance.now from GameWorld's speed-control
// script), falling back to performance.now. Keys and frames share this one clock.
(function () {
  "use strict";
  if (window.__semaRec) return;

  const now = () => (window.__realPerfNow ? window.__realPerfNow() : performance.now());

  // ---------------------------------------------------------------- keys
  // Raw keydown/keyup in capture phase, before Phaser sees them. Auto-repeat keydowns are kept but
  // flagged; held-set logic downstream ignores them.
  const events = [];
  const held = new Set();
  let abortRequested = false;
  let abortCode = "Escape";

  function onKey(type) {
    return function (e) {
      const t = now();
      if (e.code === abortCode && type === "down" && !e.repeat) abortRequested = true;
      events.push({ t: t, type: type, code: e.code, key: e.key, keyCode: e.keyCode, repeat: !!e.repeat });
      if (type === "down") held.add(e.code);
      else held.delete(e.code);
    };
  }
  window.addEventListener("keydown", onKey("down"), true);
  window.addEventListener("keyup", onKey("up"), true);
  // Losing focus means the OS will not deliver keyups: log a synthetic release of everything held.
  window.addEventListener("blur", function () {
    const t = now();
    held.forEach(function (code) {
      events.push({ t: t, type: "up", code: code, key: null, keyCode: null, repeat: false, synthetic: "blur" });
    });
    held.clear();
  }, true);

  // ---------------------------------------------------------------- frames
  // game_api.js sets __fbwg_game by wrapping Phaser.Game, but after page.goto() it can be injected after the game
  // was already constructed (race) and the key stays unset. Fall back to Phaser's own registry, as game_api does.
  function game() {
    if (window.__fbwg_game) return window.__fbwg_game;
    const P = window.Phaser;
    return (P && Array.isArray(P.GAMES) && P.GAMES.length && P.GAMES[0]) || null;
  }
  function level() { const g = game(); return g && g.state ? g.state.getCurrentState() : null; }

  // Hide one character for one render. In dark levels the character also lights the darkness mask
  // (drawDarkMask), which would leak its position, so that mask is redrawn without it too.
  function withHidden(s, who, fn) {
    const pers = who === "fb" ? s.pers1 : s.pers2;
    const sprite = pers && pers.sprite;
    if (!sprite) return fn();  // nothing to hide (character already gone)
    const vis = sprite.visible;
    const dark = s.darknessBmd && typeof s.updateDarkness === "function";
    const origMask = pers.drawDarkMask;
    sprite.visible = false;
    if (dark) { pers.drawDarkMask = function () {}; s.updateDarkness(s.darknessBmd); }
    try {
      return fn();
    } finally {
      sprite.visible = vis;
      if (dark) { pers.drawDarkMask = origMask; s.updateDarkness(s.darknessBmd); }
    }
  }

  function bounds(sprite) {
    try {
      const b = sprite.getBounds();
      return [b.x, b.y, b.width, b.height];
    } catch (_e) { return null; }
  }

  // JPEG encoding runs in a worker so the game thread only snapshots. Two snapshot modes:
  //   "bitmap": createImageBitmap(canvas) -- ~0.1 ms on the main thread, the GPU readback happens in the worker
  //   "pixels": gl.readPixels into a buffer -- synchronous GPU readback on the main thread, CPU-only JPEG encode
  // (canvas.toBlob is not an option: on a WebGL canvas it encodes on the main thread, hundreds of ms per call.)
  const WORKER_SRC = `
    // Frames are written at d.tw x d.th (the configured viewport, what GameWorld's screenshotter gives agents);
    // a canvas of another size is scaled with nearest-neighbour, like its PIL NEAREST resize.
    let oc = null, ctx = null, tmp = null, tctx = null;
    function surface(w, h) {
      if (!oc || oc.width !== w || oc.height !== h) {
        oc = new OffscreenCanvas(w, h);
        ctx = oc.getContext("2d", { willReadFrequently: true });
        ctx.imageSmoothingEnabled = false;
      }
      return ctx;
    }
    function scratch(w, h) {
      if (!tmp || tmp.width !== w || tmp.height !== h) {
        tmp = new OffscreenCanvas(w, h);
        tctx = tmp.getContext("2d", { willReadFrequently: true });
      }
      return tctx;
    }
    onmessage = async function (e) {
      const d = e.data, out = {};
      try {
        for (const k of Object.keys(d.items)) {
          const it = d.items[k];
          if (it.bitmap) {
            const bm = it.bitmap, tw = d.tw || bm.width, th = d.th || bm.height;
            surface(tw, th).drawImage(bm, 0, 0, tw, th);
            bm.close();
          } else {  // RGBA rows bottom-up (GL order) -> flip into ImageData
            const w = it.w, h = it.h, tw = d.tw || w, th = d.th || h;
            const row = w * 4, src = new Uint8ClampedArray(it.px), img = new ImageData(w, h);
            for (let y = 0; y < h; y++) img.data.set(src.subarray((h - 1 - y) * row, (h - y) * row), y * row);
            if (w === tw && h === th) {
              surface(tw, th).putImageData(img, 0, 0);
            } else {
              scratch(w, h).putImageData(img, 0, 0);
              surface(tw, th).drawImage(tmp, 0, 0, tw, th);
            }
          }
          const blob = await oc.convertToBlob({ type: "image/jpeg", quality: d.q });
          out[k] = new FileReaderSync().readAsDataURL(blob).split(",", 2)[1];
        }
        postMessage({ id: d.id, frames: out });
      } catch (err) { postMessage({ id: d.id, error: String(err) }); }
    };`;
  let worker = null, jobId = 0, lastWorkerError = null;
  const jobs = new Map();
  function encoder() {
    if (worker) return worker;
    worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" })));
    worker.onmessage = function (e) {
      const j = jobs.get(e.data.id);
      jobs.delete(e.data.id);
      if (j) (e.data.error ? j.reject(new Error(e.data.error)) : j.resolve(e.data.frames));
    };
    worker.onerror = function (e) {
      lastWorkerError = "worker: " + (e.message || e.type);
      jobs.forEach(function (j) { j.reject(new Error(lastWorkerError)); });
      jobs.clear();
    };
    return worker;
  }
  function encode(items, q, size) {
    const id = ++jobId;
    const transfer = Object.values(items).map(function (it) { return it.bitmap || it.px; });
    return new Promise(function (resolve, reject) {
      jobs.set(id, { resolve: resolve, reject: reject });
      encoder().postMessage({ id: id, items: items, q: q, tw: size && size[0], th: size && size[1] }, transfer);
    });
  }

  function readPixels(g) {
    const gl = g.renderer.gl, w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const prev = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    if (prev) gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    if (prev) gl.bindFramebuffer(gl.FRAMEBUFFER, prev);
    return { px: px.buffer, w: w, h: h };
  }

  // One JS task: snapshot full, hide WG + render + snapshot, hide FB + render + snapshot, then render the normal
  // frame again so the canvas the player sees ends unchanged (the compositor only presents at task end -> no
  // flicker). Both snapshot kinds copy the canvas at call time; encoding finishes later in the worker.
  function capture3(quality, mode, size) {
    const g = game(), s = level();
    if (!g || !s || !s.pers1 || !s.pers2) return null;
    const r = g.renderer, c = g.canvas, q = quality == null ? 0.90 : quality;
    const pixels = mode === "pixels" && !!r.gl;
    const t0 = now();
    const snaps = {};
    const snap = function (k) { snaps[k] = pixels ? readPixels(g) : createImageBitmap(c); };
    // The canvas already holds the game's last frame (update+render run in one rAF callback and
    // preserveDrawingBuffer is on), so "full" needs no extra render.
    snap("full");
    withHidden(s, "wg", function () { r.render(g.stage); snap("hide_wg"); });
    withHidden(s, "fb", function () { r.render(g.stage); snap("hide_fb"); });
    r.render(g.stage);
    const t1 = now();
    const kinds = ["full", "hide_wg", "hide_fb"];
    const frames = Promise.all(kinds.map(function (k) { return snaps[k]; })).then(function (v) {
      const items = {};
      kinds.forEach(function (k, i) { items[k] = pixels ? v[i] : { bitmap: v[i] }; });
      return encode(items, q, size);
    });
    return {
      t: t0,
      sync_ms: t1 - t0,
      canvas: [c.width, c.height],
      renderType: g.renderType,
      mode: pixels ? "pixels" : "bitmap",
      sprite_bounds: { fb: bounds(s.pers1.sprite), wg: bounds(s.pers2.sprite) },
      frames: frames,
    };
  }

  // ---------------------------------------------------------------- clock
  const steps = [];
  const ENCODE_TIMEOUT_MS = 10000;
  let timer = null, running = false, stepIdx = 0, t0 = 0, cfg = null, lastFire = 0;

  function getState() {
    try { return window.gameAPI && window.gameAPI.getState ? window.gameAPI.getState() : null; }
    catch (_e) { return null; }
  }
  function getMechanisms() {
    try {
      if (typeof window.__semaMechanisms === "function") return window.__semaMechanisms();  // mechanisms.js
      return window.gameAPI && window.gameAPI.getMechanisms ? window.gameAPI.getMechanisms() : null;
    } catch (_e) { return null; }
  }

  // Exact death time: Character.kill() sets `dying` and schedules the death animation; the level only reports
  // terminal ~2 s later (gameOver). Wrap the instance method (liquidTouched calls this.kill()).
  function hookKills(s) {
    [["fb", s && s.pers1], ["wg", s && s.pers2]].forEach(function (pair) {
      const who = pair[0], p = pair[1];
      if (!p || typeof p.kill !== "function" || p.kill.__semaHooked) return;
      const orig = p.kill;
      const wrapped = function () {
        if (!p.dying) events.push({ t: now(), type: "kill", who: who });
        return orig.apply(this, arguments);
      };
      wrapped.__semaHooked = true;
      p.kill = wrapped;
    });
  }

  function dyingFlags(s) {
    return s ? { fb: !!(s.pers1 && s.pers1.dying), wg: !!(s.pers2 && s.pers2.dying) } : null;
  }

  function tick() {
    if (!running) return;
    const tFire = now();
    const lv = level();
    hookKills(lv);
    const state = getState();
    const mech = getMechanisms();
    let cap = null, err = null;
    try { cap = capture3(cfg.jpegQuality, cfg.encode, cfg.size); } catch (e) { err = String(e); }
    const rec = {
      step: stepIdx,
      t: cap ? cap.t : tFire,
      t_fire: tFire,
      t_scheduled: t0 + stepIdx * cfg.intervalMs,  // grid time (shifted if the clock fell behind)
      sync_ms: cap ? cap.sync_ms : null,
      held_at_t: Array.from(held),
      dying: dyingFlags(lv),
      phaser_state: (game() && game().state) ? game().state.current : null,
      state: state,
      mechanisms: mech,
      sprite_bounds: cap ? cap.sprite_bounds : null,
      canvas: cap ? cap.canvas : null,
      error: err,
      frames: null,
    };
    steps.push(rec);
    if (cap) {
      cap.frames.then(function (f) { if (rec.frames === null) rec.frames = f; },
                      function (e) { if (rec.frames === null) { rec.error = "encode: " + e; rec.frames = {}; } });
      // never let one stuck encode block every later step in drain()
      setTimeout(function () {
        if (rec.frames === null) { rec.error = "encode timeout"; rec.frames = {}; }
      }, ENCODE_TIMEOUT_MS);
    } else {
      rec.frames = {};
    }
    lastFire = tFire;
    stepIdx += 1;
    // Self-correcting schedule on an absolute grid. If we fell behind (slow capture, tab stall), shift the grid
    // instead of firing a burst of catch-up steps.
    let delay = t0 + stepIdx * cfg.intervalMs - now();
    if (delay < 0) { t0 -= delay; delay = 0; }
    timer = setTimeout(tick, delay);
  }

  window.__semaRec = {
    version: "0.1",
    setAbortCode: function (code) { abortCode = code; },
    abortRequested: function () { return abortRequested; },
    start: function (opts) {
      cfg = Object.assign({ intervalMs: 200, jpegQuality: 0.90, encode: "bitmap" }, opts || {});
      hookKills(level());
      running = true; stepIdx = 0; abortRequested = false; t0 = now();
      steps.length = 0;  // drop anything left from a previous run on this page
      events.push({ t: t0, type: "rec_start", held: Array.from(held) });
      tick();
      return { t0: t0 };
    },
    stop: function () {
      running = false;
      if (timer !== null) clearTimeout(timer);
      const t = now();
      events.push({ t: t, type: "rec_stop", held: Array.from(held) });
      return { t: t, steps: stepIdx };
    },
    // Return finished records (frames encoded) in order; leave pending ones for the next drain.
    drain: function () {
      const out = [];
      while (steps.length && steps[0].frames !== null) out.push(steps.shift());
      return { events: events.splice(0), steps: out, pending: steps.length, now: now() };
    },
    capture3: async function (q, mode, size) {
      const cap = capture3(q, mode, size);
      if (!cap) return null;
      const f = await cap.frames;
      return { t: cap.t, sync_ms: cap.sync_ms, canvas: cap.canvas, renderType: cap.renderType, mode: cap.mode,
               sprite_bounds: cap.sprite_bounds, frames: f };
    },
    heldNow: function () { return Array.from(held); },
    // For loops that drive the game without start()/tick() (tools/eval_sema.py): wrap Character.kill() on the
    // current level (idempotent; must be re-armed after every level load) and report the exact `dying` flags.
    arm: function () { const lv = level(); hookKills(lv); return dyingFlags(lv); },
    debug: function () { return { pendingEncodes: jobs.size, worker: !!worker, workerError: lastWorkerError }; },
  };
})();
