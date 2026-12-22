// SEMA per-episode seed for Math.random (P0 #2 of the RL-trajectory-audit review, 2026-12-08).
// Injected with page.add_init_script on every page; it only acts when the URL carries ?sema_seed=N, which
// tools/eval_sema.py --seed adds per episode, so demos and unseeded runs are unchanged. The game uses Math.random
// for particles, colours and animation offsets (what the agents see), not for the level layout. Game time still runs
// on the wall clock between pauses, so physics is not bit-exact across runs (see eval_sema.py, "Seeds").
(function () {
  "use strict";
  var m = /[?&]sema_seed=(-?\d+)/.exec((window.location && window.location.search) || "");
  if (!m) return;
  var seed = parseInt(m[1], 10) | 0;
  var s = seed;
  Math.random = function () {
    s |= 0;
    s = (s + 0x6D2B79F5) | 0;
    var t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  window.__semaSeed = seed;
  window.__semaRng = {
    getState: function () { return s | 0; },
    setState: function (v) { s = v | 0; },
  };
})();
