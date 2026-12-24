// Test instruments for Stage 0 (tools/verify_stage0.py, tests/test_stage0_engine.py): play actions with the normal,
// complete game frames, record everything SemaSnapshot.physics() lists after every single frame, note which devices were
// used, and watch jumps. Changes nothing in the game except the keys it holds.
(function () {
  "use strict";
  var ACTIONS = window.__semaBatchRollout.spec.actions, U = 1, L = 2, R = 4;
  function game() { return window.__fbwg_game || window.Phaser.GAMES[0]; }
  function level() { return game().state.getCurrentState(); }

  function keys(s, a, b) {
    [[s.pers1, a], [s.pers2, b]].forEach(function (p) {
      var c = p[0].cursors;
      c.up.isDown = (p[1] & U) !== 0; c.left.isDown = (p[1] & L) !== 0; c.right.isDown = (p[1] & R) !== 0;
    });
  }

  function b64(ta) {
    var u = new Uint8Array(ta.buffer, ta.byteOffset, ta.byteLength), out = "";
    for (var i = 0; i < u.length; i += 32768) out += String.fromCharCode.apply(null, u.subarray(i, i + 32768));
    return btoa(out);
  }

  // rows of physics(); the list of names is stored again whenever it changes (a body was destroyed, ...)
  function Recorder() { this.rows = []; this.names = []; this.key = null; this.n = 0; }
  Recorder.prototype.add = function () {
    var p = window.__semaSnapshot.physics(), k = p.names.join();
    if (k !== this.key) { this.key = k; this.names.push([this.n, p.names]); }
    this.rows.push(p.values); this.n++;
  };
  Recorder.prototype.done = function () {
    var total = 0, at = 0;
    this.rows.forEach(function (r) { total += r.length; });
    var all = new Float64Array(total);
    this.rows.forEach(function (r) { all.set(r, at); at += r.length; });
    return { frames: this.n, names: this.names, data: b64(all) };
  };

  // Which devices have been used since start(): switched, moved by more than 8 px / 0.1 rad, or a fan with someone in it.
  function Usage() {
    var s = level();
    this.s = s;
    this.at = s.objects.map(function (o) { return where(o); });
    this.used = s.objects.map(function () { return false; });
  }
  function where(o) {
    var bs = [window.__semaBatchRollout.bodyOf(o), o.platform1 && o.platform1.body.data, o.platform2 && o.platform2.body.data];
    return { state: o.state, p: bs.map(function (b) { return b ? [b.m_xf.p.x * 32, b.m_xf.p.y * 32, b.m_sweep.a] : null; }) };
  }
  Usage.prototype.look = function () {
    for (var i = 0; i < this.used.length; i++) {
      if (this.used[i]) continue;
      var o = this.s.objects[i], w = where(o), z = this.at[i];
      var on = typeof w.state !== "object" && w.state !== z.state;
      for (var k = 0; k < 3 && !on; k++) {
        if (w.p[k] && z.p[k]) on = Math.hypot(w.p[k][0] - z.p[k][0], w.p[k][1] - z.p[k][1]) > 8 || Math.abs(w.p[k][2] - z.p[k][2]) > 0.1;
      }
      if (!on && o.options.type === "wind") {
        on = (o.options.properties.invertInput ? +!o.state : o.state) === 1 && Object.keys(o.activeBodies || {}).length > 0;
      }
      this.used[i] = on;
    }
  };
  Usage.prototype.list = function () {
    var s = this.s;
    return this.used.map(function (u, i) { return u ? [i, s.objects[i].options.type] : null; }).filter(Boolean);
  };

  function terminal(s) {
    if (s.pers1.dying || s.pers2.dying) return "death";
    return s.ended ? "success" : null;                     // ended is set in the frame in which both doors are up; a door may sink again within that same frame
  }

  // Normal frames, one by one. steps: [[fb, wg], ...] CCG-10 ids, or lists of 6 key bits. Stops after the terminal step.
  function play(steps, rec, usage, watch) {
    var s = level(), clock = window.__semaClock, out = null, endFrame = null, t = 0;
    for (; t < steps.length && !out; t++) {
      var a = steps[t][0], b = steps[t][1];
      a = typeof a === "number" ? ACTIONS[a] : a; b = typeof b === "number" ? ACTIONS[b] : b;
      for (var f = 0; f < 12; f++) {
        if (f % 2 === 0) keys(s, a[f / 2], b[f / 2]);
        if (watch) watch.before([a[f >> 1], b[f >> 1]]);
        clock.stepNoRender(1);
        if (watch) watch.after();
        if (rec) rec.add();
        if (usage) usage.look();
        if (!out && (out = terminal(s))) endFrame = f;
      }
    }
    return { outcome: out, steps: t, endFrame: endFrame };
  }

  // The same steps with the shortened frames of the batch rollout.
  function playFast(steps, rec) {
    var e = window.__semaBatchRollout(null, { episodes: [{ seed: 0, actions: steps }], maxSteps: Math.max(1, steps.length), keepEnd: true,
                                              onFrame: rec ? function () { rec.add(); } : null }).episodes[0];
    return { outcome: e.outcome === "timeout" ? null : e.outcome, steps: e.steps, endFrame: e.endFrame };
  }

  // ---------------------------------------------------------------- jumps

  function tile(s, x, y) {
    var t = s.ground.getTileAt(Math.floor(x / 32), Math.floor(y / 32)), k = t && t.properties ? t.properties.type : undefined;
    return k === undefined ? -1 : k;
  }
  // deadly pool under (x, y), looking down at most 6 tiles
  function overDeadly(s, x, y, safe) {
    for (var d = 0; d < 6; d++) {
      var k = tile(s, x, y + d * 32);
      if (k >= 5 && k <= 7) return k !== safe;
      if (k !== -1) return false;
    }
    return false;
  }
  // The engine's own rule for being able to jump: a foot contact whose normal points up, or two foot contacts. One
  // contact with a wall while falling along it is not standing.
  var up = null;
  function footing(p) {
    var c = p.feetSensor.contacts;
    up = up || new window.box2d.b2Vec2();
    return c.length >= 2 || (c.length === 1 && c[0].m_fixtureA.m_body.GetWorldVector(c[0].m_manifold.localNormal, up).y > 0.2);
  }
  // Something solid presses down on the character (its head is at a ceiling).
  var wm = null;
  function headContact(p) {
    var b = p.body.data;
    wm = wm || new window.box2d.b2WorldManifold();
    for (var e = b.m_contactList; e; e = e.next) {
      var c = e.contact;
      if (!c.IsTouching() || c.m_fixtureA.m_isSensor || c.m_fixtureB.m_isSensor) continue;
      c.GetWorldManifold(wm);                               // its normal points from fixture A to B
      if ((c.m_fixtureB.m_body === b ? wm.normal.y : -wm.normal.y) < -0.3) return true;
    }
    return false;
  }
  function Jumps() {
    var s = level();
    this.s = s;
    this.who = [s.pers1, s.pers2].map(function (p, i) {
      return { p: p, safe: i === 0 ? 6 : 5, up: p.cursors.up.isDown, tries: [], live: null, landed: 0, over: false, crossed: 0 };
    });
  }
  Jumps.prototype.before = function (bits) {
    this.who.forEach(function (w, i) {
      var p = w.p, down = (bits[i] & U) !== 0, c = p.feetSensor.contacts;
      w.ground = c.length > 0;
      if (down && !w.up && !p.dying && footing(p)) {        // jump key pressed while standing
        w.live = { locked: p.prohibitJump === true, y: p.body.data.m_xf.p.y, rise: 0, frames: 0, again: w.landed > 0, fired: false, head: false, died: false };
        w.tries.push(w.live);
      }
      w.up = down;
    });
  };
  Jumps.prototype.after = function () {
    var s = this.s;
    this.who.forEach(function (w) {
      var p = w.p, q = p.body.data.m_xf.p;
      if (w.live && w.live.frames < 12) {
        if (w.live.frames++ === 0) w.live.fired = !w.live.locked && p.prohibitJump === true;     // set by the jump itself
        if (headContact(p)) w.live.head = true;
        if (p.dying) w.live.died = true;                    // the engine holds a dead character still
        w.live.rise = Math.max(w.live.rise, (q.y - w.live.y) * 32);         // m_xf.p.y points up
      }
      var ground = p.feetSensor.contacts.length > 0;
      if (!ground && overDeadly(s, -q.x * 32, -q.y * 32, w.safe)) w.over = true;
      if (ground && !w.ground && !p.dying) {
        w.landed++;
        if (w.over && !overDeadly(s, -q.x * 32, -q.y * 32, w.safe)) w.crossed++;
        w.over = false;
      }
    });
  };
  Jumps.prototype.list = function () {
    return this.who.map(function (w) { return { tries: w.tries.filter(function (t) { return t.frames >= 12; }), crossed: w.crossed }; });
  };
  // Pools one after another: rows with two or more pools at most 6 tiles apart, as [row, [x0, x1, type], ...].
  function poolRows() {
    var s = level(), rows = [];
    for (var y = 0; y < 29; y++) {
      var run = [], cur = null;
      for (var x = 0; x < 39; x++) {
        var k = tile(s, x * 32 + 1, y * 32 + 1);
        if (k >= 5 && k <= 7) { if (cur && cur[2] === k && cur[1] === x - 1) cur[1] = x; else run.push(cur = [x, x, k]); } else cur = null;
      }
      for (var i = 1; i < run.length; i++) if (run[i][0] - run[i - 1][1] <= 7) { rows.push([y].concat(run)); break; }
    }
    return rows;
  }

  window.__semaProbe = { play: play, playFast: playFast, Recorder: Recorder, Usage: Usage, Jumps: Jumps, poolRows: poolRows,
                         keys: function (a, b) { keys(level(), a, b); }, level: level };
})();
