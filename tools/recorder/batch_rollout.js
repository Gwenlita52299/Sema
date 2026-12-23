// SEMA v3.1 Stage 0 in-page batch rollout (docs/ARCHITECTURE_V3.md 3.1 item 5). Needs fixed_clock.js (?sema_clock=fixed)
// frozen at the first playable frame, and snapshot.js.
//
//   window.__semaBatchRollout(weights, cfg) -> result          whole episodes without leaving the page
//
// weights: the policy as one block of float32 (Float32Array, ArrayBuffer or base64 string), a 3-layer MLP
//   OBS_DIM -> 240 relu -> 240 relu -> 16 = 10 CCG-10 action logits + 6 message-primitive logits (147,856 numbers), in the
//   order W1 [in][out], b1, W2 [in][out], b2, W3 [in][out], b3. One network serves both characters: each decides from
//   its own observation. null = no network (then cfg.actions or cfg.random says what to do).
// cfg: {episodes: [{seed, actions?: [[fb, wg], ...]}, ...], maxSteps = 300, greedy = false, random = false,
//       from = snapshot name (default: the state at the first call), obs = false, minSteps = 0 (repeat the episode list
//       until this many decision steps are done), keepEnd = false (leave the last state instead of restoring),
//       onFrame(step, frame): called after every frame (tests)}
// result: {v, obsVersion, steps, frames, episodes: [{seed, outcome, steps, endFrame, actions, logp, states, events, obs?}]}
//   outcome "success" | "death" | "timeout"; the episode ends with the step in which the engine reports it (both doors up
//   and level ended, or a character dying), so no decision is taken after that. endFrame = frame within that step.
//   actions: Uint8 [T][fb, wg]; logp: Float32 [T][2]; states: Float32 [T][STATE_FIELDS], after each step; obs: Float32
//   [T][2][OBS_DIM] -- all base64. events: [step, frame, device index, new state].
//
// One decision step = 6 slots x 2 frames = 12 frames, exactly as elsewhere. A frame here runs what decides the course of
// the game and nothing else: virtual clock and due timers, Phaser's clock, the update() of characters, doors and
// devices in the engine's own order and with the engine's own code, and world.Step(). Left out: drawing, camera, tweens
// and animations that are only seen, sounds, ropes, interface. tools/verify_stage0.py and tests/test_stage0_engine.py
// check that bodies, joints, characters, doors and devices come out bit for bit as with normal frames. What is only seen
// is out of date afterwards; the call therefore returns to its start state.
//
// Observation, version 1 (OBS_DIM = 358), per character. The partner's position, speed and flags are never read; what can
// be seen on the level (buttons pressed, doors, platforms, boxes, balls) is included, whoever moved it.
//   0..11   self: x/1248, y/928, vx/10, vy/16 (m/s, screen axes), on ground, jump key locked, run force/50, on liquid, on
//           ice, is Fireboy, facing (-1 left, 0, 1 right), time left (1 - t/maxSteps)
//   12..16  own door: dx/1248, dy/928 (door minus self), open, up, progress
//   17..19  other door: open, up, progress
//   20..217 11 x 9 tiles around self (rows top to bottom, 32 px): 99 x solid (1 block, 0.5 slope, 0 free; 1 outside the
//           map), then 99 x liquid (1 deadly for self, -1 harmless, 0 none)
//   218..357 20 devices in level order x 7: type code/8 (0 = no device), dx/1248, dy/928, state, travel (joint translation
//           in m, or difference of the two pulley platforms/928), angle/pi, group/8
(function () {
  "use strict";
  var OBS_VERSION = 1, OBS_DIM = 358, OBS_DIM_V2 = 384, HIDDEN = 240, OUT = 16, N_ACT = 10, N_COMM = 6, MAX_DEV = 20;
  var N_WEIGHTS = OBS_DIM * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT + OUT;
  var N_WEIGHTS_V2 = OBS_DIM_V2 * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT + OUT;
  var COMM_PRIMITIVES = ["NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK"];
  var MAP_W = 39, MAP_H = 29, TILE = 32, SLOTS = 6, FRAMES_PER_SLOT = 2;
  var STATE_FIELDS = ["fb_x", "fb_y", "fb_vx", "fb_vy", "wg_x", "wg_y", "wg_vx", "wg_vy", "door1_prog", "door2_prog"];
  var TYPE = { pusher: 1, lever: 2, platform: 3, box: 4, pulley: 5, hanging: 6, ball: 7, wind: 8, roman: 9 };
  var ONLY_SEEN = { pulley: 1, hanging: 1, cover: 1, window: 1 };       // their update() only draws ropes

  // CCG-10 (tools/ccg10.py CCG10_SLOTS) as key bits per slot: 1 up, 2 left, 4 right
  var U = 1, L = 2, R = 4;
  var ACTIONS = [[0, 0, 0, 0, 0, 0], [L, L, L, L, L, L], [R, R, R, R, R, R], [L, L, L, 0, 0, 0], [R, R, R, 0, 0, 0], [U, U, 0, 0, 0, 0],
                 [U | L, U | L, L, L, L, L], [U | R, U | R, R, R, R, R], [L, L, L, U | L, U | L, L], [R, R, R, U | R, U | R, R]];

  // ---------------------------------------------------------------- network (WebAssembly SIMD, assembled here)

  function wasmBytes() {
    var leb = function (n) { var o = []; do { var b = n & 127; n >>>= 7; o.push(n ? b | 128 : b); } while (n); return o; };
    var sec = function (id, body) { return [id].concat(leb(body.length), body); };
    var str = function (s) { return leb(s.length).concat(s.split("").map(function (c) { return c.charCodeAt(0); })); };
    var I32 = 0x7f, V128 = 0x7b, get = function (i) { return [0x20, i]; }, set = function (i) { return [0x21, i]; };
    var c32 = function (n) { return [0x41].concat(n < 64 ? [n] : [n & 127 | 128, n >> 7]); };        // 0 <= n < 8192
    var add = [0x6a], mul = [0x6c], ltu = [0x49], vload = function (o) { return [0xfd, 0, 4].concat(leb(o)); };
    var vstore = function (o) { return [0xfd, 11, 4].concat(leb(o)); };
    var fadd = [0xfd, 0xe4, 1], fmul = [0xfd, 0xe6, 1], fmax = [0xfd, 0xe9, 1], splat = [0xfd, 0x13];
    var cat = function () { return Array.prototype.concat.apply([], arguments); };
    // layer(x, w, nIn, y, nOut): y[j] += sum_i x[i] * w[i][j]; inputs that are 0 are skipped; nOut a multiple of 16
    var X = 0, W = 1, NI = 2, Y = 3, NO = 4, XE = 5, YE = 6, P = 7, ROW = 8, V = 9;
    var body = [];
    [0, 16, 32, 48].forEach(function (o) {
      body = cat(body, get(P), get(P), vload(o), get(W), vload(o), get(V), fmul, fadd, vstore(o));
    });
    var layer = cat([2, 4, I32, 1, V128],
      get(X), get(NI), c32(4), mul, add, set(XE), get(NO), c32(4), mul, set(ROW), get(Y), get(ROW), add, set(YE),
      [0x03, 0x40],                                        // loop over inputs
        get(X), [0x2a, 2, 0], [0x43, 0, 0, 0, 0], [0x5b],  //   x == 0 ?
        [0x04, 0x40], get(W), get(ROW), add, set(W),
        [0x05], get(X), [0x2a, 2, 0], splat, set(V), get(Y), set(P),
          [0x03, 0x40], body, get(P), c32(64), add, set(P), get(W), c32(64), add, set(W), get(P), get(YE), ltu, [0x0d, 0], [0x0b],
        [0x0b],
        get(X), c32(4), add, set(X), get(X), get(XE), ltu, [0x0d, 0],
      [0x0b], [0x0b]);
    // relu(y, n): n a multiple of 4
    var relu = cat([1, 1, I32], get(0), get(1), c32(4), mul, add, set(2),
      [0x03, 0x40], get(0), get(0), vload(0), [0x43, 0, 0, 0, 0], splat, fmax, vstore(0),
      get(0), c32(16), add, set(0), get(0), get(2), ltu, [0x0d, 0], [0x0b], [0x0b]);
    return new Uint8Array(cat([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0],
      sec(1, cat([2, 0x60, 5, I32, I32, I32, I32, I32, 0], [0x60, 2, I32, I32, 0])),
      sec(3, [2, 0, 1]), sec(5, [1, 0, 16]),               // 16 pages = 1 MiB
      sec(7, cat([3], str("mem"), [2, 0], str("layer"), [0, 0], str("relu"), [0, 1])),
      sec(10, cat([2], leb(layer.length), layer, leb(relu.length), relu))));
  }

  function toFloats(w) {
    if (typeof w === "string") {
      var s = atob(w), u = new Uint8Array(s.length);
      for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      w = u.buffer;
    }
    return w instanceof Float32Array ? w : new Float32Array(w);
  }

  var nets = {};
  var wasmMod = null;
  function loadNet(weights) {
    var w = toFloats(weights), inDim = 0;
    if (w.length === N_WEIGHTS) inDim = OBS_DIM;
    else if (w.length === N_WEIGHTS_V2) inDim = OBS_DIM_V2;
    else throw new Error("[SemaRollout] expected " + N_WEIGHTS + " (v1) or " + N_WEIGHTS_V2 + " (v2) weights, got " + w.length);
    var n = nets[inDim];
    if (!n) {
      if (!wasmMod) wasmMod = new WebAssembly.Module(wasmBytes());
      var ex = new WebAssembly.Instance(wasmMod).exports, buf = ex.mem.buffer, at = 64;
      var alloc = function (cnt) { var p = at; at += Math.ceil(cnt * 4 / 64) * 64; return p; };
      var view = function (p, cnt) { return new Float32Array(buf, p, cnt); };
      n = nets[inDim] = { ex: ex, inDim: inDim };
      [["w1", inDim * HIDDEN], ["b1", HIDDEN], ["w2", HIDDEN * HIDDEN], ["b2", HIDDEN], ["w3", HIDDEN * OUT], ["b3", OUT],
       ["x", inDim], ["h1", HIDDEN], ["h2", HIDDEN], ["y", OUT]].forEach(function (d) {
        var p = alloc(d[1]);
        n[d[0]] = view(p, d[1]); n["p_" + d[0]] = p;
      });
    }
    var o = 0;
    ["w1", "b1", "w2", "b2", "w3", "b3"].forEach(function (k) { n[k].set(w.subarray(o, o + n[k].length)); o += n[k].length; });
    return n;
  }

  function forward(n) {                                    // n.x -> n.y
    n.h1.set(n.b1); n.ex.layer(n.p_x, n.p_w1, n.inDim, n.p_h1, HIDDEN); n.ex.relu(n.p_h1, HIDDEN);
    n.h2.set(n.b2); n.ex.layer(n.p_h1, n.p_w2, HIDDEN, n.p_h2, HIDDEN); n.ex.relu(n.p_h2, HIDDEN);
    n.y.set(n.b3); n.ex.layer(n.p_h2, n.p_w3, HIDDEN, n.p_y, OUT);
    return n.y;
  }

  // ---------------------------------------------------------------- level

  function gameRef() {
    if (window.__fbwg_game) return window.__fbwg_game;
    var P = window.Phaser;
    return (P && P.GAMES && P.GAMES[0]) || null;
  }

  // The update() calls one frame makes on characters, doors and devices, in the engine's order (group traversal).
  function updateOrder(s) {
    var logic = [s.pers1, s.pers2, s.door1, s.door2].concat(s.objects), log = [];
    var snap = window.__semaSnapshot.capture();
    try {
      logic.forEach(function (o) { o.update = function () { log.push(o); }; });
      window.__semaClock.stepNoRender(1);
    } finally { window.__semaSnapshot.restore(snap); }
    return log.filter(function (o) { return !(o.options && ONLY_SEEN[o.options.type]); });
  }

  // The body that moves: the device's own, its plate (hanging), or the one its joint holds (roman).
  function bodyOf(o) {
    var b = o.body || (o.sprite && o.sprite.body) || (o.platform && o.platform.body) || null, j = o.joint;
    if (b && b.data) return b.data;
    if (!j || o.platform1) return null;
    return j.m_bodyB && j.m_bodyB.m_type !== 0 ? j.m_bodyB : j.m_bodyA && j.m_bodyA.m_type !== 0 ? j.m_bodyA : null;
  }

  var level = null;                                        // tables of the current level start
  function prepare(g, s) {
    if (level && level.s === s) return level;
    var solid = new Float32Array(MAP_W * MAP_H), liquid = new Uint8Array(MAP_W * MAP_H);
    for (var y = 0; y < MAP_H; y++) for (var x = 0; x < MAP_W; x++) {
      var t = s.ground.getTileAt(x, y), k = t && t.properties ? t.properties.type : undefined;
      if (k === 0) solid[y * MAP_W + x] = 1;
      else if (k >= 1 && k <= 4) solid[y * MAP_W + x] = 0.5;
      else if (k >= 5 && k <= 7) { liquid[y * MAP_W + x] = k; solid[y * MAP_W + x] = 1; }
      else if (k !== undefined && k !== -1) solid[y * MAP_W + x] = 1;       // ice, snow
    }
    if (s.objects.length > MAX_DEV) throw new Error("[SemaRollout] more than " + MAX_DEV + " devices");
    var devices = s.objects.map(function (o) {
      var pr = o.options.properties || {};
      var gRaw = pr.group !== undefined && pr.group !== null ? parseInt(pr.group, 10) : null;
      return { o: o, typeName: o.options.type || "", type: (TYPE[o.options.type] || 0) / 8, body: bodyOf(o), joint: o.joint,
               p1: o.platform1 && o.platform1.body && o.platform1.body.data, p2: o.platform2 && o.platform2.body && o.platform2.body.data,
               x: o.options.x, y: o.options.y, groupInt: isNaN(gRaw) ? null : gRaw, group: (parseInt(pr.group, 10) || 0) / 8 };
    });
    var synced = [];                                       // sprites that follow a body
    for (var b = g.physics.box2d.world.m_bodyList; b; b = b.m_next) if (b.parent && b.parent.sprite) synced.push(b.parent.sprite);
    var doors = [s.door1, s.door2].map(function (d) {
      var f = d.sprite.animations._outputFrames;
      return { d: d, base: f[0], span: f.length - 1 };
    });
    level = { s: s, solid: solid, liquid: liquid, devices: devices, synced: synced, doors: doors, order: updateOrder(s) };
    return level;
  }

  function doorProg(d) { return Math.max(0, Math.min(1, ((d.d.currentFrac || 0) - d.base) / d.span)); }

  function observe(x, lv, role, left) {                    // role 0 = Fireboy (door1), 1 = Watergirl (door2)
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE, i, k;
    var v = b.m_linearVelocity;
    x[0] = px / 1248; x[1] = py / 928; x[2] = -v.x / 10; x[3] = -v.y / 16;
    x[4] = p.feetSensor.contacts.length > 0 ? 1 : 0; x[5] = p.prohibitJump ? 1 : 0; x[6] = (p.currentRunForce || 0) / 50;
    x[7] = p.isOnLiquid ? 1 : 0; x[8] = p.isOnIce ? 1 : 0; x[9] = role === 0 ? 1 : 0;
    x[10] = p.facing === "left" ? -1 : p.facing === "right" ? 1 : 0; x[11] = left;
    var own = lv.doors[role], other = lv.doors[1 - role];
    x[12] = (own.d.sprite.x - px) / 1248; x[13] = (own.d.sprite.y - py) / 928;
    x[14] = own.d.isOpen ? 1 : 0; x[15] = own.d.isUp ? 1 : 0; x[16] = doorProg(own);
    x[17] = other.d.isOpen ? 1 : 0; x[18] = other.d.isUp ? 1 : 0; x[19] = doorProg(other);
    var cx = Math.floor(px / TILE), cy = Math.floor(py / TILE), safe = role === 0 ? 6 : 5;
    i = 20;
    for (var r = cy - 4; r <= cy + 4; r++) for (var c = cx - 5; c <= cx + 5; c++, i++) {
      if (r < 0 || c < 0 || r >= MAP_H || c >= MAP_W) { x[i] = 1; x[i + 99] = 0; continue; }
      k = r * MAP_W + c;
      x[i] = lv.solid[k];
      x[i + 99] = lv.liquid[k] === 0 ? 0 : lv.liquid[k] === safe ? -1 : 1;
    }
    i = 218;
    for (var n = 0; n < lv.devices.length; n++, i += 7) {
      var d = lv.devices[n], db = d.body, dx = d.x, dy = d.y;
      if (db) { dx = -db.m_xf.p.x * TILE; dy = -db.m_xf.p.y * TILE; }
      x[i] = d.type; x[i + 1] = (dx - px) / 1248; x[i + 2] = (dy - py) / 928;
      x[i + 3] = +d.o.state || 0;
      x[i + 4] = d.p1 && d.p2 ? (d.p2.m_xf.p.y - d.p1.m_xf.p.y) * TILE / 928
        : d.joint && d.joint.GetJointTranslation ? d.joint.GetJointTranslation() : 0;
      x[i + 5] = db ? db.m_sweep.a / Math.PI : 0; x[i + 6] = d.group;
    }
    for (; i < OBS_DIM; i++) x[i] = 0;
  }

  // ---------------------------------------------------------------- v2 TaskQueue, Mech I/II & Information-Shielded obs (384-dim)

  function makeTaskQueue() {
    return { nextId: 1, open: [], pending: [], lastRecv: [null, null], messages: [] };
  }

  function queueSend(q, sender, commId, step, group, tx, ty) {
    if (!commId || commId <= 0 || commId >= N_COMM) return;
    q.pending.push({ deliverAt: step + 1, sender: sender, commId: commId, group: group, tx: tx, ty: ty, sentStep: step });
  }

  function queueDeliver(q, step) {
    var keep = [], i, m;
    for (i = 0; i < q.pending.length; i++) {
      m = q.pending[i];
      if (m.deliverAt > step) { keep.push(m); continue; }
      var recv = 1 - m.sender, cid = m.commId;
      if (cid === 1 || cid === 2) {                          // NEED or HOLD
        var dup = false;
        for (var j = 0; j < q.open.length; j++) {
          if (q.open[j].sender === m.sender && q.open[j].group === m.group && q.open[j].commId === cid) { dup = true; break; }
        }
        if (!dup && q.open.length < 4) {
          q.open.push({ id: q.nextId++, sender: m.sender, commId: cid, group: m.group, tx: m.tx, ty: m.ty, acked: false, ready: false });
        }
      } else if (cid === 5) {                                // ACK
        for (var a = 0; a < q.open.length; a++) if (q.open[a].sender === recv) { q.open[a].acked = true; break; }
      } else if (cid === 3) {                                // READY
        for (var r = 0; r < q.open.length; r++) if (q.open[r].sender === recv) { q.open[r].ready = true; break; }
      } else if (cid === 4) {                                // RELEASE
        var idx = -1;
        for (var u = 0; u < q.open.length; u++) if (q.open[u].sender === m.sender) { idx = u; break; }
        if (idx < 0 && q.open.length > 0) idx = 0;
        if (idx >= 0) q.open.splice(idx, 1);
      }
      q.lastRecv[recv] = { commId: cid, step: step, group: m.group, tx: m.tx, ty: m.ty };
      q.messages.push([step, m.sender, cid, m.group === null || m.group === undefined ? -1 : m.group]);
    }
    q.pending = keep;
  }

  function nearestGroupTarget(lv, role, fogR) {              // ego-only nearest group target when sending NEED/HOLD
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE;
    var bestG = null, bestD = Infinity, bestX = px, bestY = py;
    for (var i = 0; i < lv.devices.length; i++) {
      var d = lv.devices[i];
      if (d.groupInt === null) continue;
      var db = d.body, dx = db ? -db.m_xf.p.x * TILE : d.x, dy = db ? -db.m_xf.p.y * TILE : d.y;
      var dist = Math.hypot(dx - px, dy - py);
      if (fogR > 0 && dist > fogR) continue;
      if (dist < bestD) { bestD = dist; bestG = d.groupInt; bestX = dx; bestY = dy; }
    }
    return { group: bestG, tx: bestX, ty: bestY };
  }

  function applyConflictStart(lv, conflict, jitter) {
    if (jitter && jitter.length >= 2) {
      var ch = [lv.s.pers1.body.data, lv.s.pers2.body.data];
      for (var c = 0; c < 2; c++) {
        if (jitter[c]) {
          ch[c].m_xf.p.x -= jitter[c] / TILE;
          ch[c].m_sweep.c.x = ch[c].m_xf.p.x;
          ch[c].m_sweep.c0.x = ch[c].m_xf.p.x;
          ch[c].SynchronizeFixtures();
        }
      }
    }
    if (!conflict) return;
    var ov = conflict.group_phase_overrides || {}, flips = conflict.flip_groups || [], flipSet = {};
    for (var k = 0; k < flips.length; k++) flipSet[flips[k]] = 1;
    for (var g in ov) if (ov[g]) flipSet[parseInt(g, 10)] = 1;
    for (var i = 0; i < lv.devices.length; i++) {
      var d = lv.devices[i], o = d.o;
      if (d.groupInt !== null && flipSet[d.groupInt]) {
        var nextState = o.state ? 0 : 1;
        try {
          if (typeof o.setState === "function") o.setState(nextState);
          else if (typeof o.state === "number" || typeof o.state === "boolean") o.state = typeof o.state === "boolean" ? !!nextState : nextState;
          if (typeof o.running === "boolean") o.running = !!nextState;
          if (o.signal && typeof o.signal.dispatch === "function") o.signal.dispatch(nextState, o);
        } catch (_e) {}
      }
    }
  }

  function observeV2(x, lv, role, step, maxSteps, q, conflict, commEnabled, dagNodes) {
    observe(x, lv, role, 1 - step / maxSteps);
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE;
    var fogOn = !!(conflict && conflict.fog_enabled);
    var fogR = fogOn ? (conflict.fog_radius_px || (conflict.fog_radius_tiles || 6) * TILE) : 0;
    var fogTypes = null;
    if (fogOn && conflict.fog_dynamic_types) {
      fogTypes = {};
      for (var ft = 0; ft < conflict.fog_dynamic_types.length; ft++) fogTypes[conflict.fog_dynamic_types[ft]] = 1;
    }
    // Mech II fog masking: zero out remote dynamic devices and remote other door beyond fogR
    if (fogOn) {
      var other = lv.doors[1 - role];
      if (Math.hypot(other.d.sprite.x - px, other.d.sprite.y - py) > fogR) { x[17] = 0; x[18] = 0; x[19] = 0; }
      for (var n = 0, oi = 218; n < lv.devices.length; n++, oi += 7) {
        var d = lv.devices[n], db = d.body, dx = db ? -db.m_xf.p.x * TILE : d.x, dy = db ? -db.m_xf.p.y * TILE : d.y;
        if ((!fogTypes || fogTypes[d.typeName]) && Math.hypot(dx - px, dy - py) > fogR) {
          for (var z = 0; z < 7; z++) x[oi + z] = 0;
        }
      }
    }
    // 358..373: TaskQueue state q_t^i (strictly zeroed if commEnabled === false)
    for (var qi = 358; qi < OBS_DIM_V2; qi++) x[qi] = 0;
    var inc = null, outT = null;
    if (commEnabled && q) {
      var last = q.lastRecv[role];
      if (last && last.commId >= 0 && last.commId < N_COMM) {
        x[358 + last.commId] = 1;
        x[364] = last.commId > 0 ? Math.max(0, 1 - Math.max(0, step - last.step) / 60) : 0;
      }
      for (var ti = 0; ti < q.open.length; ti++) {
        if (q.open[ti].sender !== role && !inc) inc = q.open[ti];
        if (q.open[ti].sender === role && !outT) outT = q.open[ti];
      }
      if (inc) {
        x[365] = 1; x[366] = inc.commId === 2 ? 1 : 0;
        x[367] = inc.group !== null && inc.group !== undefined ? inc.group / 8 : 0;
        x[368] = (inc.tx - px) / 1248; x[369] = (inc.ty - py) / 928;
      }
      if (outT) {
        x[370] = 1; x[371] = outT.acked ? 1 : 0; x[372] = outT.ready ? 1 : 0;
      }
      x[373] = Math.min(1, q.open.length / 4);
    }
    // 374..383: Current DAG stage waypoint & ego context (strictly partner-pos-free!)
    var ownDoor = lv.doors[role].d.sprite, wpX = ownDoor.x, wpY = ownDoor.y, wpKind = 0; // 0=exit,1=trig,2=hold,3=wait
    var stageFrac = 0;
    if (inc) {
      wpX = inc.tx; wpY = inc.ty; wpKind = inc.commId === 2 ? 2 : 1;
    } else if (dagNodes && dagNodes.length) {
      var visOn = {}, cleared = {}, totalMs = 0, clearedMs = 0;
      for (var di = 0; di < lv.devices.length; di++) {
        var dv = lv.devices[di];
        if (dv.groupInt === null) continue;
        var dvb = dv.body, dvx = dvb ? -dvb.m_xf.p.x * TILE : dv.x, dvy = dvb ? -dvb.m_xf.p.y * TILE : dv.y;
        if (fogOn && Math.hypot(dvx - px, dvy - py) > fogR) continue;
        if (+dv.o.state) visOn[dv.groupInt] = 1;
      }
      for (var ni = 0; ni < dagNodes.length; ni++) {
        var nd = dagNodes[ni];
        if (nd.milestone) totalMs++;
        if ((nd.kind === "group_on" || nd.kind === "group_open") && nd.group !== null && visOn[nd.group]) {
          cleared[nd.id] = 1;
          if (nd.milestone) clearedMs++;
        }
      }
      stageFrac = totalMs > 0 ? clearedMs / totalMs : 0;
      for (var fi = 0; fi < dagNodes.length; fi++) {
        var fn = dagNodes[fi];
        if (cleared[fn.id] || fn.kind === "exit") continue;
        var readyP = true;
        for (var pi = 0; pi < (fn.preds || []).length; pi++) if (!cleared[fn.preds[pi]]) { readyP = false; break; }
        if (!readyP) continue;
        if (fn.op === role || fn.op === null) {
          var tgt = fn.trig_xy || (role === 0 ? fn.fb_xy : fn.wg_xy);
          if (tgt) { wpX = tgt[0]; wpY = tgt[1]; wpKind = fn.is_hold ? 2 : (fn.kind === "pulley_used" ? 3 : 1); break; }
        }
      }
    }
    var wpDist = Math.hypot(wpX - px, wpY - py) / TILE;
    x[374] = (wpX - px) / 1248; x[375] = (wpY - py) / 928;
    x[376] = Math.min(2, wpDist / 40); x[377] = stageFrac;
    x[378] = wpKind === 0 ? 1 : 0; x[379] = wpKind === 1 ? 1 : 0;
    x[380] = wpKind === 2 ? 1 : 0; x[381] = wpKind === 3 ? 1 : 0;
    x[382] = fogOn ? 1 : 0;
    var delaySelf = conflict ? (role === 0 ? (conflict.private_delay_fb || 0) : (conflict.private_delay_wg || 0)) : 0;
    x[383] = step < delaySelf ? 1 : 0;
  }

  // ---------------------------------------------------------------- frames

  // Shortcuts in Box2D that leave every result the same; in force during a rollout only (tests check them).
  // 1. Its timers read the wall clock several times per step to fill m_profile, which nothing uses.
  // 2. b2World.SolveTOI looks at the time of impact only if the answer is "touching", i.e. if the two shapes come within
  //    target + tolerance of each other during the frame. If the boxes around their paths stay further apart than that,
  //    they cannot; nor if a face of one polygon keeps the other shape further away than that at both ends of the frame
  //    (the gap along a fixed direction changes linearly in between and is never more than the distance). Only for
  //    bodies that do not turn during the frame. If every contact is ruled out this way, SolveTOI has nothing to do;
  //    otherwise the engine's own runs.
  // 3. Step, Solve, Collide and UpdatePairs are the engine's, line by line and in the same order, without passes over the static
  //    bodies (their flags and forces are never set outside an island), timers, and objects made anew on every call.
  var MARGIN = 1e-6;
  function pathBox(p, w, out) {                            // box around the vertices of proxy p along sweep w
    var c = 1, s = 0, lx = w.localCenter.x, ly = w.localCenter.y, x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    if (w.a !== 0) { c = Math.cos(w.a); s = Math.sin(w.a); }
    for (var i = 0, vs = p.m_vertices, n = p.m_count; i < n; i++) {
      var vx = vs[i].x - lx, vy = vs[i].y - ly, x = c * vx - s * vy, y = s * vx + c * vy;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    var ax = w.c0.x, bx = w.c.x, ay = w.c0.y, by = w.c.y;
    out[0] = x0 + (ax < bx ? ax : bx); out[1] = y0 + (ay < by ? ay : by);
    out[2] = x1 + (ax > bx ? ax : bx); out[3] = y1 + (ay > by ? ay : by);
  }
  var boxA = new Float64Array(4), boxB = new Float64Array(4);
  function neverTouch(input) {
    var A = input.sweepA, B = input.sweepB, pa = input.proxyA, pb = input.proxyB;
    if (A.a0 !== A.a || B.a0 !== B.a) return false;
    var reach = Math.max(SLOP, pa.m_radius + pb.m_radius - 3 * SLOP) + 0.25 * SLOP + MARGIN;
    pathBox(pa, A, boxA); pathBox(pb, B, boxB);
    return boxB[0] - boxA[2] > reach || boxA[0] - boxB[2] > reach || boxB[1] - boxA[3] > reach || boxA[1] - boxB[3] > reach;
  }

  var SLOP = 0.008, vertsA = [null, null], vertsB = [null, null];         // b2_linearSlop; checked in shortcuts()
  function vertices(shape, edge) {                         // of the shape without its radius; null = not handled
    if (shape.m_type === 2) return shape.m_vertices;       // polygon
    if (shape.m_type === 0) { edge[0] = shape.m_p; return edge; }         // circle
    if (shape.m_type === 1) { edge[0] = shape.m_vertex1; edge[1] = shape.m_vertex2; return edge; }
    return null;
  }
  // Does a face of polygon P (along sweep w) keep the n vertices vs (along sweep u) more than reach away?
  function faceApart(P, w, vs, n, u, reach) {
    var pc = 1, ps = 0, c = 1, s = 0, i, k;
    if (w.a !== 0) { pc = Math.cos(w.a); ps = Math.sin(w.a); }
    if (u.a !== 0) { c = Math.cos(u.a); s = Math.sin(u.a); }
    var wx = w.localCenter.x, wy = w.localCenter.y, ux = u.localCenter.x, uy = u.localCenter.y;
    for (i = 0; i < P.m_count; i++) {
      var m = P.m_normals[i], v = P.m_vertices[i], nx = pc * m.x - ps * m.y, ny = ps * m.x + pc * m.y;
      var fx = pc * (v.x - wx) - ps * (v.y - wy), fy = ps * (v.x - wx) + pc * (v.y - wy), least = Infinity;
      for (k = 0; k < n; k++) {
        var x = vs[k].x - ux, y = vs[k].y - uy, d = nx * (c * x - s * y - fx) + ny * (s * x + c * y - fy);
        if (d < least) least = d;
      }
      if (least + nx * (u.c0.x - w.c0.x) + ny * (u.c0.y - w.c0.y) > reach &&
          least + nx * (u.c.x - w.c.x) + ny * (u.c.y - w.c.y) > reach) return true;
    }
    return false;
  }
  function cannotTouch(contact) {
    var A = contact.m_fixtureA, B = contact.m_fixtureB, sa = A.m_shape, sb = B.m_shape, u = A.m_body.m_sweep, w = B.m_body.m_sweep;
    if (u.a0 !== u.a || w.a0 !== w.a) return false;
    var va = vertices(sa, vertsA), vb = vertices(sb, vertsB);
    if (va === null || vb === null) return false;
    var na = sa.m_type === 2 ? sa.m_count : sa.m_type + 1, nb = sb.m_type === 2 ? sb.m_count : sb.m_type + 1;
    var reach = Math.max(SLOP, sa.m_radius + sb.m_radius - 3 * SLOP) + 0.25 * SLOP + MARGIN;
    return (sa.m_type === 2 && faceApart(sa, u, vb, nb, w, reach)) || (sb.m_type === 2 && faceApart(sb, w, va, na, u, reach));
  }

  var engineTOI = null;
  function solveTOI(st) {                                  // b2World.SolveTOI when no contact can touch, else the engine's
    var B = window.box2d, BF = B.b2BodyFlag, CF = B.b2ContactFlag, first = this.m_contactManager.m_contactList, c, b;
    if (!this.m_stepComplete) return engineTOI.call(this, st);
    for (c = first; c; c = c.m_next) {
      var a = c.m_fixtureA, d = c.m_fixtureB;
      if (!(c.m_flags & CF.e_enabledFlag) || a.m_isSensor || d.m_isSensor) continue;
      var p = a.m_body, q = d.m_body;
      if (!(p.m_type !== 0 && p.m_flags & BF.e_awakeFlag) && !(q.m_type !== 0 && q.m_flags & BF.e_awakeFlag)) continue;
      if (p.m_type === 2 && !(p.m_flags & BF.e_bulletFlag) && q.m_type === 2 && !(q.m_flags & BF.e_bulletFlag)) continue;
      if (!cannotTouch(c)) return engineTOI.call(this, st);
    }
    for (b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) { b.m_flags &= ~BF.e_islandFlag; b.m_sweep.alpha0 = 0; }
    for (c = first; c; c = c.m_next) { c.m_flags &= ~(CF.e_toiFlag | CF.e_islandFlag); c.m_toiCount = 0; c.m_toi = 1; }
  }

  function collide() {                                     // b2ContactManager.Collide
    var B = window.box2d, BF = B.b2BodyFlag, CF = B.b2ContactFlag, c = this.m_contactList;
    while (c) {
      var A = c.m_fixtureA, D = c.m_fixtureB, p = A.m_body, q = D.m_body, next;
      if (c.m_flags & CF.e_filterFlag) {
        if (q.ShouldCollide(p) === false || (this.m_contactFilter && this.m_contactFilter.ShouldCollide(A, D) === false)) {
          next = c.m_next; this.Destroy(c); c = next;
          continue;
        }
        c.m_flags &= ~CF.e_filterFlag;
      }
      if ((p.m_flags & BF.e_awakeFlag && p.m_type !== 0) || (q.m_flags & BF.e_awakeFlag && q.m_type !== 0)) {
        var x = A.m_proxies[c.m_indexA].proxy.aabb, y = D.m_proxies[c.m_indexB].proxy.aabb;
        if (y.lowerBound.x - x.upperBound.x > 0 || y.lowerBound.y - x.upperBound.y > 0 ||
            x.lowerBound.x - y.upperBound.x > 0 || x.lowerBound.y - y.upperBound.y > 0) {
          next = c.m_next; this.Destroy(c); c = next;
          continue;
        }
        c.Update(this.m_contactListener);
      }
      c = c.m_next;
    }
  }

  var moving = [], pairs = [], nPairs = 0, stack = [], profile = null;

  function step(dt, velocityIterations, positionIterations) {             // b2World.Step
    var B = window.box2d, W = B.b2WorldFlag, cm = this.m_contactManager;
    if (this.m_flags & W.e_newFixture) { cm.FindNewContacts(); this.m_flags &= ~W.e_newFixture; }
    this.m_flags |= W.e_locked;
    var st = B.b2World.prototype.Step.s_step;
    st.dt = dt; st.velocityIterations = velocityIterations; st.positionIterations = positionIterations;
    st.inv_dt = dt > 0 ? 1 / dt : 0; st.dtRatio = this.m_inv_dt0 * dt; st.warmStarting = this.m_warmStarting;
    cm.Collide();
    if (this.m_stepComplete && st.dt > 0) this.Solve(st);
    if (this.m_continuousPhysics && st.dt > 0) this.SolveTOI(st);
    if (st.dt > 0) this.m_inv_dt0 = st.inv_dt;
    if (this.m_flags & W.e_clearForces) {
      for (var b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) {
        var f = b.m_force;
        f.x = 0; f.y = 0; b.m_torque = 0;
      }
    }
    this.m_flags &= ~W.e_locked;
  }

  function solve(st) {                                     // b2World.Solve
    var B = window.box2d, BF = B.b2BodyFlag, CF = B.b2ContactFlag, cm = this.m_contactManager;
    var island = BF.e_islandFlag, cIsland = CF.e_islandFlag, i, n = 0, b, c, j, k, o;
    for (var ctl = this.m_controllerList; ctl; ctl = ctl.m_next) ctl.Step(st);
    var I = this.m_island;
    I.Initialize(this.m_bodyCount, cm.m_contactCount, this.m_jointCount, null, cm.m_contactListener);
    for (b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) { b.m_flags &= ~island; moving[n++] = b; }
    for (c = cm.m_contactList; c; c = c.m_next) c.m_flags &= ~cIsland;
    for (j = this.m_jointList; j; j = j.m_next) j.m_islandFlag = false;
    if (!profile) profile = new B.b2Profile();
    for (i = 0; i < n; i++) {
      var seed = moving[i], top = 0;
      if (seed.m_flags & island || !(seed.m_flags & BF.e_awakeFlag) || !(seed.m_flags & BF.e_activeFlag)) continue;
      I.Clear();
      stack[top++] = seed;
      seed.m_flags |= island;
      while (top > 0) {
        b = stack[--top];
        I.AddBody(b);
        b.SetAwake(true);
        if (b.m_type === 0) continue;
        for (k = b.m_contactList; k; k = k.next) {
          c = k.contact;
          var fl = c.m_flags;
          if (fl & cIsland || !(fl & CF.e_enabledFlag) || !(fl & CF.e_touchingFlag)) continue;
          if (c.m_fixtureA.m_isSensor || c.m_fixtureB.m_isSensor) continue;
          I.AddContact(c);
          c.m_flags |= cIsland;
          o = k.other;
          if (!(o.m_flags & island)) { stack[top++] = o; o.m_flags |= island; }
        }
        for (k = b.m_jointList; k; k = k.next) {
          if (k.joint.m_islandFlag === true) continue;
          o = k.other;
          if (!(o.m_flags & BF.e_activeFlag)) continue;
          I.AddJoint(k.joint);
          k.joint.m_islandFlag = true;
          if (!(o.m_flags & island)) { stack[top++] = o; o.m_flags |= island; }
        }
      }
      I.Solve(profile, st, this.m_gravity, this.m_allowSleep);
      for (var r = 0; r < I.m_bodyCount; ++r) {
        b = I.m_bodies[r];
        if (b.m_type === 0) b.m_flags &= ~island;
      }
    }
    for (i = 0; i < n; i++) if (moving[i].m_flags & island) moving[i].SynchronizeFixtures();
    cm.FindNewContacts();
  }

  function updatePairs(cm) {                               // b2BroadPhase.UpdatePairs with b2DynamicTree.Query
    var root = this.m_tree.m_root, i, k, top, p, nd;
    nPairs = 0;
    for (i = 0; i < this.m_moveCount; ++i) {
      p = this.m_moveBuffer[i];
      if (p === null || root === null) continue;
      var lo = p.aabb.lowerBound, hi = p.aabb.upperBound, x0 = lo.x, y0 = lo.y, x1 = hi.x, y1 = hi.y;
      stack[0] = root; top = 1;
      while (top > 0) {
        nd = stack[--top];
        if (nd === null) continue;
        lo = nd.aabb.lowerBound; hi = nd.aabb.upperBound;
        if (x0 - hi.x > 0 || y0 - hi.y > 0 || lo.x - x1 > 0 || lo.y - y1 > 0) continue;
        if (nd.child1 !== null) { stack[top++] = nd.child1; stack[top++] = nd.child2; continue; }
        if (nd.m_id === p.m_id) continue;
        var a = nd, b = p;
        if (nd.m_id >= p.m_id) { a = p; b = nd; }
        for (k = nPairs - 1; k >= 0; k--) {                // sorted by both ids, equal ones once
          var q = pairs[k];
          if (q.a.m_id < a.m_id || (q.a.m_id === a.m_id && q.b.m_id <= b.m_id)) break;
        }
        if (k >= 0 && pairs[k].a === a && pairs[k].b === b) continue;
        var slot = pairs[nPairs] || { a: null, b: null };
        for (var m = nPairs; m > k + 1; m--) pairs[m] = pairs[m - 1];
        slot.a = a; slot.b = b; pairs[k + 1] = slot;
        nPairs++;
      }
    }
    this.m_moveCount = 0;
    for (i = 0; i < nPairs; i++) cm.AddPair(pairs[i].a.userData, pairs[i].b.userData);
  }

  var fastTOI = null;
  function shortcuts() {                                   // puts them in force; returns the undo
    var B = window.box2d, toi = B.b2TimeOfImpact, Timer = B.b2Timer, proto = Timer.prototype;
    var reset = proto.Reset, ms = proto.GetMilliseconds;
    if (B.b2_linearSlop !== SLOP) throw new Error("[SemaRollout] unexpected b2_linearSlop");
    if (!fastTOI) {
      var SEPARATED = B.b2TOIOutputState.e_separated;
      fastTOI = function (out, input) {
        if (neverTouch(input)) { out.state = SEPARATED; out.t = input.tMax; } else toi(out, input);
      };
      for (var k in toi) fastTOI[k] = toi[k];              // its scratch objects
    }
    var Quiet = function () {};
    Quiet.prototype = proto;
    B.b2Timer = Quiet; B.b2TimeOfImpact = fastTOI;
    var W = B.b2World.prototype, P = B.b2BroadPhase.prototype, M = B.b2ContactManager.prototype;
    var was = [W.Step, W.Solve, P.UpdatePairs, W.SolveTOI, M.Collide];
    if (was[0].s_step) step.s_step = was[0].s_step;
    engineTOI = was[3];
    for (var s in engineTOI) solveTOI[s] = engineTOI[s];   // the engine finds its scratch objects through the prototype
    W.Step = step; W.Solve = solve; P.UpdatePairs = updatePairs; W.SolveTOI = solveTOI; M.Collide = collide;
    proto.Reset = function () { return this; };
    proto.GetMilliseconds = function () { return 0; };
    return function () {
      W.Step = was[0]; W.Solve = was[1]; P.UpdatePairs = was[2]; W.SolveTOI = was[3]; M.Collide = was[4];
      B.b2Timer = Timer; B.b2TimeOfImpact = toi; proto.Reset = reset; proto.GetMilliseconds = ms;
    };
  }

  // V8 keeps an object with this many properties as a hash table; as the prototype of something it is laid out like any
  // other object, and the engine reads box2d.<name> hundreds of times per frame. No property changes.
  function layOut(o) {
    function F() {}
    F.prototype = o;
    var x = new F();
    for (var i = 0; i < 50; i++) x.__none;
  }

  function silent() {}
  function silence(g, s) {                                 // nothing seen or heard during a rollout; returns the undo
    var real = s.sounds, quiet = {}, inst = { isPlaying: true, stopInstance: silent, stop: silent, volume: 0 };
    for (var k in real) quiet[k] = { play: silent, stop: silent, playInstance: function () { return inst; }, volume: 0, loop: false };
    s.sounds = quiet;
    var part = function () {
      return { visible: true, rotation: 0, renderOrderID: 0, frameName: "", scale: { set: silent }, animations: { play: silent, stop: silent } };
    };
    var parts = [s.pers1, s.pers2].map(function (p) {
      var was = p.bodyParts;
      p.bodyParts = { head: part(), legs: part(), ice: part() };
      return was;
    });
    var log = console.log;
    console.log = silent;
    return function () {
      s.sounds = real; s.pers1.bodyParts = parts[0]; s.pers2.bodyParts = parts[1]; console.log = log;
    };
  }

  function makeFrame(g, lv) {
    var t = g.time, box = g.physics.box2d, order = lv.order, n = order.length, loop = g.raf._onLoop, clock = window.__semaClock;
    function logic(vt) {                                   // Phaser.Game.update + updateLogic, the parts that matter
      t.update(Math.floor(vt));
      var unit = 1e3 * t.slowMotion / t.desiredFps;
      g._deltaTime += Math.max(Math.min(3 * unit, t.elapsed), 0);
      if (g._deltaTime >= unit) {
        g._deltaTime -= unit;
        g._lastCount = 1;
        box.preUpdate();
        for (var i = 0; i < n; i++) order[i].update();
        box.update();
      } else g._lastCount = 0;
    }
    return function () {
      if (g._paused || g._kickstart || !g.forceSingleUpdate || g.state._pendingState || !clock.frameWith(loop, logic)) {
        throw new Error("[SemaRollout] the game is not in its normal loop");
      }
    };
  }

  function sync(lv) {                                      // sprites follow their bodies, as after every normal frame
    for (var i = 0; i < lv.synced.length; i++) {
      var sp = lv.synced[i];
      if (sp.exists && sp.body && sp.body.sprite) sp.body.postUpdate();
    }
  }

  function setKeys(cur, bits) {
    cur.up.isDown = (bits & U) !== 0; cur.left.isDown = (bits & L) !== 0; cur.right.isDown = (bits & R) !== 0;
  }

  function terminal(s) {
    if (s.pers1.dying || s.pers2.dying) return "death";
    return s.ended && s.door1.isUp && s.door2.isUp ? "success" : null;
  }

  function base64(ta) {
    var u = new Uint8Array(ta.buffer, ta.byteOffset, ta.byteLength), out = "";
    for (var i = 0; i < u.length; i += 32768) out += String.fromCharCode.apply(null, u.subarray(i, i + 32768));
    return btoa(out);
  }

  function rng(seed) {                                     // mulberry32, separate from the game's Math.random
    var a = seed | 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  var probs = new Float64Array(OUT);
  function chooseRange(y, offset, count, greedy, rand, out) { // out[0] = idx in [0, count), out[1] = log prob
    var best = 0, i, sum = 0;
    for (i = 1; i < count; i++) if (y[offset + i] > y[offset + best]) best = i;
    for (i = 0; i < count; i++) sum += probs[i] = Math.exp(y[offset + i] - y[offset + best]);
    if (!greedy) {
      var u = rand() * sum;
      for (i = 0; i < count - 1 && (u -= probs[i]) >= 0; i++);
      best = i;
    }
    out[0] = best; out[1] = Math.log(probs[best] / sum);
  }
  function choose(y, greedy, rand, out) { chooseRange(y, 0, N_ACT, greedy, rand, out); }

  function rollout(weights, cfg) {
    var g = gameRef(), snaps = window.__semaSnapshot, s = g && g.state.getCurrentState();
    if (!s || !s.pers1 || !window.__semaClock) throw new Error("[SemaRollout] no level with a fixed clock");
    cfg = cfg || {};
    var maxSteps = cfg.maxSteps || 300, eps = cfg.episodes || [{ seed: 0 }], minSteps = cfg.minSteps || 0;
    layOut(window.box2d);
    var n = weights ? loadNet(weights) : null, lv = prepare(g, s);
    var obsVer = cfg.obsVersion || (n && n.inDim === OBS_DIM_V2 ? 2 : OBS_VERSION);
    var curObsDim = obsVer === 2 ? OBS_DIM_V2 : OBS_DIM;
    if (n && n.inDim !== curObsDim) throw new Error("[SemaRollout] weights inDim " + n.inDim + " != obsDim " + curObsDim);
    var commMode = cfg.comm !== undefined ? !!cfg.comm : (obsVer === 2);
    var trackComm = obsVer === 2 || cfg.comm !== undefined;
    var dagNodes = cfg.dagNodes || null;
    var start = cfg.from ? snaps.get(cfg.from) : snaps.capture();
    if (!start) throw new Error("[SemaRollout] unknown snapshot " + cfg.from);
    var done = [], total = 0, frames = 0, pick = [0, 0], cPick = [0, 0], NS = STATE_FIELDS.length;
    var actions = new Uint8Array(maxSteps * 2), logp = new Float32Array(maxSteps * 2), states = new Float32Array(maxSteps * NS);
    var commActions = trackComm ? new Uint8Array(maxSteps * 2) : null;
    var commLogp = trackComm ? new Float32Array(maxSteps * 2) : null;
    var obs = cfg.obs ? new Float32Array(maxSteps * 2 * curObsDim) : null, scratch = new Float32Array(curObsDim);
    for (var e = 0; e < eps.length || total < minSteps; e++) {
      var ep = eps[e % eps.length], seed = (ep.seed | 0) + Math.imul(Math.floor(e / eps.length), 7919), rand = rng(seed);
      var conflict = ep.conflict || cfg.conflict || null;
      if (e > 0 || cfg.from) snaps.restore(start);
      if (conflict || ep.jitter) applyConflictStart(lv, conflict, ep.jitter);
      var q = trackComm ? makeTaskQueue() : null;
      var delayFb = conflict ? (conflict.private_delay_fb || 0) : 0;
      var delayWg = conflict ? (conflict.private_delay_wg || 0) : 0;
      var fogR = (conflict && conflict.fog_enabled) ? (conflict.fog_radius_px || (conflict.fog_radius_tiles || 6) * TILE) : 0;
      var undo = silence(g, s), normal = shortcuts(), frame = makeFrame(g, lv), outcome = null, endFrame = null, events = [];
      var was = lv.devices.map(function (d) { return d.o.state; }), T = 0;
      var forced = ep.actions || null, forcedComm = ep.commActions || null;
      var limit = forced ? Math.min(maxSteps, forced.length) : maxSteps;
      try {
        for (; T < limit && !outcome; T++) {
          if (q && commMode) queueDeliver(q, T);
          for (var role = 0; role < 2; role++) {
            if (n || obs) {
              var x = n ? n.x : scratch;
              if (obsVer === 2) observeV2(x, lv, role, T, maxSteps, q, conflict, commMode, dagNodes);
              else observe(x, lv, role, 1 - T / maxSteps);
              if (obs) obs.set(x, (T * 2 + role) * curObsDim);
            }
            var yOut = n ? forward(n) : null;
            if (yOut) choose(yOut, cfg.greedy, rand, pick);
            else { pick[0] = Math.floor(rand() * N_ACT); pick[1] = -Math.log(N_ACT); }
            if (forced) { pick[0] = forced[T][role]; pick[1] = 0; }
            actions[T * 2 + role] = pick[0]; logp[T * 2 + role] = pick[1];
            if (trackComm) {
              if (!commMode) { cPick[0] = 0; cPick[1] = 0; }
              else if (forcedComm) { cPick[0] = forcedComm[T][role]; cPick[1] = 0; }
              else if (yOut) chooseRange(yOut, N_ACT, N_COMM, cfg.greedy, rand, cPick);
              else { cPick[0] = 0; cPick[1] = 0; }
              commActions[T * 2 + role] = cPick[0]; commLogp[T * 2 + role] = cPick[1];
              if (commMode && cPick[0] > 0) {
                var tgt = (cPick[0] === 1 || cPick[0] === 2) ? nearestGroupTarget(lv, role, fogR) : { group: null, tx: 0, ty: 0 };
                queueSend(q, role, cPick[0], T, tgt.group, tgt.tx, tgt.ty);
              }
            }
          }
          // Mech I private start freeze delay: frozen character executes IDLE while T < delay
          var effA = T < delayFb ? 0 : actions[T * 2];
          var effB = T < delayWg ? 0 : actions[T * 2 + 1];
          var ka = ACTIONS[effA], kb = ACTIONS[effB];
          for (var f = 0; f < SLOTS * FRAMES_PER_SLOT; f++) {
            if (f % FRAMES_PER_SLOT === 0) {
              setKeys(s.pers1.cursors, ka[f / FRAMES_PER_SLOT]); setKeys(s.pers2.cursors, kb[f / FRAMES_PER_SLOT]);
            }
            frame();
            if (cfg.onFrame) cfg.onFrame(T, f);
            for (var d = 0; d < was.length; d++) if (lv.devices[d].o.state !== was[d]) events.push([T, f, d, +(was[d] = lv.devices[d].o.state)]);
            if (!outcome && (outcome = terminal(s))) endFrame = f;
          }
          sync(lv);
          var k = T * NS, ch = [s.pers1.body.data, s.pers2.body.data];
          for (var c = 0; c < 2; c++) {
            states[k++] = -ch[c].m_xf.p.x * TILE; states[k++] = -ch[c].m_xf.p.y * TILE;
            states[k++] = -ch[c].m_linearVelocity.x; states[k++] = -ch[c].m_linearVelocity.y;
          }
          states[k++] = doorProg(lv.doors[0]); states[k++] = doorProg(lv.doors[1]);
        }
      } finally { normal(); undo(); }
      total += T; frames += T * SLOTS * FRAMES_PER_SLOT;
      if (e < eps.length || cfg.keepAll) {
        var rec = { seed: seed, outcome: outcome || "timeout", steps: T, endFrame: endFrame, actions: base64(actions.subarray(0, T * 2)),
                    logp: base64(logp.subarray(0, T * 2)), states: base64(states.subarray(0, T * NS)), events: events };
        if (obs) rec.obs = base64(obs.subarray(0, T * 2 * curObsDim));
        if (trackComm) {
          rec.commActions = base64(commActions.subarray(0, T * 2));
          rec.commLogp = base64(commLogp.subarray(0, T * 2));
          rec.messages = q.messages;
        }
        done.push(rec);
      }
    }
    if (!cfg.keepEnd) snaps.restore(start);
    return { v: 1, obsVersion: obsVer, steps: total, frames: frames, played: e, episodes: done };
  }

  window.__semaBatchRollout = rollout;
  window.__semaBatchRollout.spec = { obsVersion: OBS_VERSION, obsDim: OBS_DIM, obsDimV2: OBS_DIM_V2, hidden: HIDDEN, out: OUT,
                                     nActions: N_ACT, nComm: N_COMM, commPrimitives: COMM_PRIMITIVES,
                                     weights: N_WEIGHTS, weightsV2: N_WEIGHTS_V2,
                                     stateFields: STATE_FIELDS, framesPerStep: SLOTS * FRAMES_PER_SLOT, actions: ACTIONS };
  window.__semaBatchRollout.bodyOf = bodyOf;
  window.__semaBatchRollout.observe = function (role, left) {           // the observation of the current state (v1, Stage 0 tests)
    var g = gameRef(), x = new Float32Array(OBS_DIM);
    observe(x, prepare(g, g.state.getCurrentState()), role, left === undefined ? 1 : left);
    return Array.from(x);
  };
  window.__semaBatchRollout.observeV2 = function (role, opts) {         // v2 information-shielded observation (Stage 0.5 tests)
    opts = opts || {};
    var g = gameRef(), x = new Float32Array(OBS_DIM_V2);
    observeV2(x, prepare(g, g.state.getCurrentState()), role, opts.step || 0, opts.maxSteps || 300,
              opts.queue || null, opts.conflict || null, opts.comm !== false, opts.dagNodes || null);
    return Array.from(x);
  };
  window.__semaBatchRollout.cannotTouch = cannotTouch;
  window.__semaBatchRollout.neverTouch = neverTouch;                    // for the test that compares it with the engine
  window.__semaBatchRollout.forward = function (weights, x) {           // one observation -> 16 outputs (supports v1 & v2)
    var n = loadNet(weights);
    n.x.set(toFloats(x));
    return Array.from(forward(n));
  };
})();
