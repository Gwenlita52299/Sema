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
//       Per episode also: conflict (conflict_scenarios.py), jitter [fb, wg] px, from = snapshot name with t0 = decision steps
//       played before it (counts for the time left, delays and messages), maxLen = stop after so many steps, explore [n, eps] =
//       in the first n steps a uniformly random action with probability eps (logp is that of the mixture),
//       pause [role, first, n, action = 0] = that character does nothing but this action for n steps (logp is the policy's own),
//       stall = stop when for so many steps neither character has come to a 64 px cell that is new to it.
//       travel = true: also dev0 (device states at the start), t0 and travel Float32 [T][devices] (pulley difference/928, joint travel/5, else state); privileged.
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
  // TRIAL (branch claude/stage05-diagnose-nocomm; off unless cfg.report): a 7th message, 6 = REPORT, "group g is open / closed now", see
  // reportable(). The observation has REPORT_DIM more numbers after the TaskQueue, at 374, and the rest of it, 374..383, moves to 383..392:
  // per group of the level, in the order of their numbers, 1 / -1 if the report heard last was about it and said open / closed, else 0;
  // then how fresh that report is, as for the other messages (1 - steps / 60). A network has 17 outputs instead of 16.
  var REPORT = 6, REPORT_AT = 374, REPORT_SLOTS = 8, REPORT_DIM = REPORT_SLOTS + 1, OBS_DIM_R = OBS_DIM_V2 + REPORT_DIM, OUT_R = OUT + 1;
  var MAP_W = 39, MAP_H = 29, TILE = 32, SLOTS = 6, FRAMES_PER_SLOT = 2;
  var STATE_FIELDS = ["fb_x", "fb_y", "fb_vx", "fb_vy", "wg_x", "wg_y", "wg_vx", "wg_vy", "door1_prog", "door2_prog"];
  var TYPE = { pusher: 1, lever: 2, platform: 3, box: 4, pulley: 5, hanging: 6, ball: 7, wind: 8, roman: 9 };
  var PROTOCOLS = ["legacy", "strict-v3", "strict-v3.2"];
  var ONLY_SEEN = { pulley: 1, hanging: 1, cover: 1, window: 1 };       // their update() only draws ropes

  // CCG-10 (tools/ccg10.py CCG10_SLOTS) as key bits per slot: 1 up, 2 left, 4 right
  var U = 1, L = 2, R = 4;
  var ACTIONS = [[0, 0, 0, 0, 0, 0], [L, L, L, L, L, L], [R, R, R, R, R, R], [L, L, L, 0, 0, 0], [R, R, R, 0, 0, 0], [U, U, 0, 0, 0, 0],
                 [U | L, U | L, L, L, L, L], [U | R, U | R, R, R, R, R], [L, L, L, U | L, U | L, L], [R, R, R, U | R, U | R, R]];

  // ---------------------------------------------------------------- network (WebAssembly SIMD, assembled here)

  function wasmBytes(OUT) {                              // OUT: outputs of the last layer, a multiple of 16
    var leb = function (n) { var o = []; do { var b = n & 127; n >>>= 7; o.push(n ? b | 128 : b); } while (n); return o; };
    var sec = function (id, body) { return [id].concat(leb(body.length), body); };
    var str = function (s) { return leb(s.length).concat(s.split("").map(function (c) { return c.charCodeAt(0); })); };
    var I32 = 0x7f, F32 = 0x7d, V128 = 0x7b, get = function (i) { return [0x20, i]; }, set = function (i) { return [0x21, i]; };
    var c32 = function (n) { return [0x41].concat(n < 64 ? [n] : [n & 127 | 128, n >> 7]); };        // 0 <= n < 8192
    var add = [0x6a], mul = [0x6c], ltu = [0x49], eqz = [0x45], shl = [0x74];
    var vload = function (o) { return [0xfd, 0, 4].concat(leb(o)); };
    var vstore = function (o) { return [0xfd, 11, 4].concat(leb(o)); };
    var fadd = [0xfd, 0xe4, 1], fmul = [0xfd, 0xe6, 1], fmax = [0xfd, 0xe9, 1], splat = [0xfd, 0x13];
    var call = function (i) { return [0x10, i]; };
    var cat = function () { return Array.prototype.concat.apply([], arguments); };
    // 0: layer(x, w, nIn, y, nOut): y[j] += sum_i x[i] * w[i][j]; inputs that are 0 are skipped; nOut a multiple of 16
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
    // 1: relu(y, n): n a multiple of 4
    var relu = cat([1, 1, I32], get(0), get(1), c32(4), mul, add, set(2),
      [0x03, 0x40], get(0), get(0), vload(0), [0x43, 0, 0, 0, 0], splat, fmax, vstore(0),
      get(0), c32(16), add, set(0), get(0), get(2), ltu, [0x0d, 0], [0x0b], [0x0b]);
    // 2: layer2(x0, x1, wp, nIn, y0, y1, nOut, pOff, pA, pB): register-tiled, compact-nonzero, bit-exact batch=2
    //    wp is tile-packed [nOut/16][nIn][16]; 8 v128 accumulators stay in registers across all active inputs i.
    var X0 = 0, X1 = 1, WP = 2, NI2 = 3, Y0 = 4, Y1 = 5, NO2 = 6, POFF = 7, PA = 8, PB = 9;
    var IDX = 10, CNT = 11, OFF4 = 12, TSTR = 13, Y0E = 14, K = 15, WROW = 16;
    var FA = 17, FB = 18;
    var Y00 = 19, Y01 = 20, Y02 = 21, Y03 = 22, Y10 = 23, Y11 = 24, Y12 = 25, Y13 = 26, VA = 27, VB = 28, WV = 29;
    var rOnly0 = [], rOnly1 = [], rBoth = [];
    [0, 16, 32, 48].forEach(function (o, idx) {
      var r0 = Y00 + idx, r1 = Y10 + idx;
      rOnly0 = cat(rOnly0, get(r0), get(WROW), vload(o), get(VA), fmul, fadd, set(r0));
      rOnly1 = cat(rOnly1, get(r1), get(WROW), vload(o), get(VB), fmul, fadd, set(r1));
      rBoth = cat(rBoth,
        get(WROW), vload(o), set(WV),
        get(r0), get(WV), get(VA), fmul, fadd, set(r0),
        get(r1), get(WV), get(VB), fmul, fadd, set(r1));
    });
    var loadAcc = [], storeAcc = [];
    [0, 16, 32, 48].forEach(function (o, idx) {
      loadAcc = cat(loadAcc, get(Y0), vload(o), set(Y00 + idx), get(Y1), vload(o), set(Y10 + idx));
      storeAcc = cat(storeAcc, get(Y0), get(Y00 + idx), vstore(o), get(Y1), get(Y10 + idx), vstore(o));
    });
    var layer2 = cat([3, 7, I32, 2, F32, 11, V128],
      // Phase 1: compact active inputs (x0[i] != 0 || x1[i] != 0) in exact order i = 0..nIn-1
      c32(0), set(IDX), c32(0), set(CNT),
      [0x03, 0x40],
        get(IDX), c32(2), shl, set(OFF4),
        get(X0), get(OFF4), add, [0x2a, 2, 0], set(FA),
        get(X1), get(OFF4), add, [0x2a, 2, 0], set(FB),
        get(FA), [0x43, 0, 0, 0, 0], [0x5b],
        [0x04, 0x40],
          get(FB), [0x43, 0, 0, 0, 0], [0x5b],
          [0x04, 0x40],                                    // both 0: skip
          [0x05],
            get(POFF), get(CNT), add, get(IDX), c32(6), shl, [0x36, 2, 0],
            get(PA), get(CNT), add, get(FA), [0x38, 2, 0],
            get(PB), get(CNT), add, get(FB), [0x38, 2, 0],
            get(CNT), c32(4), add, set(CNT),
          [0x0b],
        [0x05],
          get(POFF), get(CNT), add, get(IDX), c32(6), shl, [0x36, 2, 0],
          get(PA), get(CNT), add, get(FA), [0x38, 2, 0],
          get(PB), get(CNT), add, get(FB), [0x38, 2, 0],
          get(CNT), c32(4), add, set(CNT),
        [0x0b],
        get(IDX), c32(1), add, set(IDX), get(IDX), get(NI2), ltu, [0x0d, 0],
      [0x0b],
      // Phase 2: if cnt > 0, tile over outputs (16 floats per tile) keeping 8 v128 accumulators in registers
      get(CNT), eqz,
      [0x04, 0x40],
      [0x05],
        get(NI2), c32(6), shl, set(TSTR),                  // tileStride = nIn * 64 bytes
        get(Y0), get(NO2), c32(2), shl, add, set(Y0E),
        [0x03, 0x40],                                      // loop over output tiles
          loadAcc,
          c32(0), set(K),
          [0x03, 0x40],                                    // loop over active inputs k = 0..cnt-4 step 4
            get(WP), get(POFF), get(K), add, [0x28, 2, 0], add, set(WROW),
            get(PA), get(K), add, [0x2a, 2, 0], set(FA),
            get(PB), get(K), add, [0x2a, 2, 0], set(FB),
            get(FA), [0x43, 0, 0, 0, 0], [0x5b],
            [0x04, 0x40], get(FB), splat, set(VB), rOnly1,
            [0x05],
              get(FB), [0x43, 0, 0, 0, 0], [0x5b],
              [0x04, 0x40], get(FA), splat, set(VA), rOnly0,
              [0x05], get(FA), splat, set(VA), get(FB), splat, set(VB), rBoth,
              [0x0b],
            [0x0b],
            get(K), c32(4), add, set(K), get(K), get(CNT), ltu, [0x0d, 0],
          [0x0b],
          storeAcc,
          get(WP), get(TSTR), add, set(WP),
          get(Y0), c32(64), add, set(Y0),
          get(Y1), c32(64), add, set(Y1),
          get(Y0), get(Y0E), ltu, [0x0d, 0],
        [0x0b],
      [0x0b], [0x0b]);
    // 3: copy(dst, src, n): n a multiple of 4 floats
    var copy = cat([1, 1, I32], get(0), get(2), c32(4), mul, add, set(3),
      [0x03, 0x40], get(0), get(1), vload(0), vstore(0),
      get(0), c32(16), add, set(0), get(1), c32(16), add, set(1), get(0), get(3), ltu, [0x0d, 0], [0x0b], [0x0b]);
    // 4: mlp2(x0, x1, wp1, b1, h10, h11, wp2, b2, h20, h21, wp3, b3, y0, y1, nIn, pOff, pA, pB)
    var mlp2 = cat([0],
      get(4), get(3), c32(HIDDEN), call(3), get(5), get(3), c32(HIDDEN), call(3),
      get(0), get(1), get(2), get(14), get(4), get(5), c32(HIDDEN), get(15), get(16), get(17), call(2),
      get(4), c32(HIDDEN), call(1), get(5), c32(HIDDEN), call(1),
      get(8), get(7), c32(HIDDEN), call(3), get(9), get(7), c32(HIDDEN), call(3),
      get(4), get(5), get(6), c32(HIDDEN), get(8), get(9), c32(HIDDEN), get(15), get(16), get(17), call(2),
      get(8), c32(HIDDEN), call(1), get(9), c32(HIDDEN), call(1),
      get(12), get(11), c32(OUT), call(3), get(13), get(11), c32(OUT), call(3),
      get(8), get(9), get(10), c32(HIDDEN), get(12), get(13), c32(OUT), get(15), get(16), get(17), call(2),
      [0x0b]);
    var t2 = [0x60, 10], t4 = [0x60, 18];
    for (var ti = 0; ti < 10; ti++) t2.push(I32);
    t2.push(0);
    for (var tj = 0; tj < 18; tj++) t4.push(I32);
    t4.push(0);
    return new Uint8Array(cat([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0],
      sec(1, cat([5,
        0x60, 5, I32, I32, I32, I32, I32, 0,
        0x60, 2, I32, I32, 0], t2, [0x60, 3, I32, I32, I32, 0], t4)),
      sec(3, [5, 0, 1, 2, 3, 4]), sec(5, [1, 0, 32]),     // 32 pages = 2 MiB (holds unpacked + tile-packed weights)
      sec(7, cat([6], str("mem"), [2, 0], str("layer"), [0, 0], str("relu"), [0, 1],
                      str("layer2"), [0, 2], str("copy"), [0, 3], str("mlp2"), [0, 4])),
      sec(10, cat([5], leb(layer.length), layer, leb(relu.length), relu, leb(layer2.length), layer2,
                       leb(copy.length), copy, leb(mlp2.length), mlp2))));
  }

  function packTiles(src, dst, nIn, nOut) {                // [nIn][nOut] -> [nOut/16][nIn][16] for register-tiled WASM SIMD
    var nTiles = nOut >> 4;
    for (var t = 0; t < nTiles; t++) {
      var oBase = t << 4, dBase = t * nIn * 16;
      for (var i = 0; i < nIn; i++) {
        var s = i * nOut + oBase, d = dBase + (i << 4);
        for (var j = 0; j < 16; j++) dst[d + j] = src[s + j];
      }
    }
  }

  function toFloats(w) {
    if (typeof w === "string") {
      var s = atob(w), u = new Uint8Array(s.length);
      for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      w = u.buffer;
    }
    return w instanceof Float32Array ? w : new Float32Array(w);
  }

  // The no-communication teacher (tools/train_teacher.py StrongNoCommGRUActor): [obs 384, elapsed] -> 240 relu -> 128 relu
  // -> GRU(128) -> 10 action logits, or 16 with the message primitives (OracleCommGRUActor). Order: W [in][out] and b of enc1, enc2, input gates (r|z|n), hidden gates (r|z|n), head.
  var GH = 128, GIN = OBS_DIM_V2 + 1;
  var N_WEIGHTS_GRU = GIN * HIDDEN + HIDDEN + HIDDEN * GH + GH + 2 * (GH * 3 * GH + 3 * GH) + GH * N_ACT + N_ACT;
  var N_WEIGHTS_GRU_COMM = N_WEIGHTS_GRU + (GH + 1) * (OUT - N_ACT);
  var gruNet = null, gruNetR = null;
  function loadGru(w, report) {
    var IN = report ? OBS_DIM_R : OBS_DIM_V2, GIN = IN + 1, OUT = report ? 32 : 16;
    var n = report ? gruNetR : gruNet;
    if (!n) {
      var ex = new WebAssembly.Instance(wasmModule(OUT)).exports, buf = ex.mem.buffer, at = 64;
      n = { gru: true, ex: ex, inDim: IN, gin: GIN, out: OUT };
      if (report) gruNetR = n; else gruNet = n;
      [["w1", GIN * HIDDEN], ["b1", HIDDEN], ["w2", HIDDEN * GH], ["b2", GH], ["wi", GH * 3 * GH], ["bi", 3 * GH],
       ["wh", GH * 3 * GH], ["bh", 3 * GH], ["wo", GH * OUT], ["bo", OUT], ["in0", GIN], ["in1", GIN], ["e1", HIDDEN], ["e2", GH],
       ["gi", 3 * GH], ["gh", 3 * GH], ["s0", GH], ["s1", GH], ["y", OUT], ["yb", OUT]].forEach(function (d) {
        n["p_" + d[0]] = at; n[d[0]] = new Float32Array(buf, at, d[1]); at += Math.ceil(d[1] * 4 / 64) * 64;
      });
      n.x = n.in0.subarray(0, IN); n.x1 = n.in1.subarray(0, IN);
    }
    var o = 0;
    ["w1", "b1", "w2", "b2", "wi", "bi", "wh", "bh"].forEach(function (k) { n[k].set(w.subarray(o, o + n[k].length)); o += n[k].length; });
    var nOut = (w.length - o) / (GH + 1);
    n.wo.fill(0); n.bo.fill(0);
    for (var i = 0; i < GH; i++, o += nOut) n.wo.set(w.subarray(o, o + nOut), i * OUT);          // padded to 16 (32) outputs
    n.bo.set(w.subarray(o, o + nOut));
    n.s0.fill(0); n.s1.fill(0);
    return n;
  }
  function gruStep(n, inp, pin, s, ps, y, py) {
    var ex = n.ex, gi = n.gi, gh = n.gh;
    inp[n.inDim] = Math.max(0, Math.min(1, 1 - inp[11]));
    n.e1.set(n.b1); ex.layer(pin, n.p_w1, n.gin, n.p_e1, HIDDEN); ex.relu(n.p_e1, HIDDEN);
    n.e2.set(n.b2); ex.layer(n.p_e1, n.p_w2, HIDDEN, n.p_e2, GH); ex.relu(n.p_e2, GH);
    gi.set(n.bi); ex.layer(n.p_e2, n.p_wi, GH, n.p_gi, 3 * GH);
    gh.set(n.bh); ex.layer(ps, n.p_wh, GH, n.p_gh, 3 * GH);
    for (var i = 0; i < GH; i++) {
      var r = 1 / (1 + Math.exp(-gi[i] - gh[i])), z = 1 / (1 + Math.exp(-gi[GH + i] - gh[GH + i]));
      s[i] = (1 - z) * Math.tanh(gi[2 * GH + i] + r * gh[2 * GH + i]) + z * s[i];
    }
    y.set(n.bo); ex.layer(ps, n.p_wo, GH, py, n.out);
  }

  var nets = {};
  var wasmMods = {};
  function wasmModule(nOut) { return wasmMods[nOut] || (wasmMods[nOut] = new WebAssembly.Module(wasmBytes(nOut))); }
  var N_WEIGHTS_R = OBS_DIM_R * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT_R + OUT_R;
  var N_WEIGHTS_GRU_R = N_WEIGHTS_GRU + REPORT_DIM * HIDDEN, N_WEIGHTS_GRU_COMM_R = N_WEIGHTS_GRU_R + (GH + 1) * (OUT_R - N_ACT);
  function loadNet(weights) {
    var w = toFloats(weights), inDim = 0, nOut = OUT, OUT_PAD = 16;
    if (w.length === N_WEIGHTS_GRU_R || w.length === N_WEIGHTS_GRU_COMM_R) return loadGru(w, true);
    if (w.length === N_WEIGHTS_GRU || w.length === N_WEIGHTS_GRU_COMM) return loadGru(w);
    if (w.length === N_WEIGHTS_R) { inDim = OBS_DIM_R; nOut = OUT_R; OUT_PAD = 32; }
    else if (w.length === N_WEIGHTS) inDim = OBS_DIM;
    else if (w.length === N_WEIGHTS_V2) inDim = OBS_DIM_V2;
    else throw new Error("[SemaRollout] expected " + N_WEIGHTS + " (v1) or " + N_WEIGHTS_V2 + " (v2) or " + N_WEIGHTS_GRU + " (GRU) weights, got " + w.length);
    var n = nets[inDim];
    if (!n) {
      var ex = new WebAssembly.Instance(wasmModule(OUT_PAD)).exports, buf = ex.mem.buffer, at = 64;
      var alloc = function (cnt) { var p = at; at += Math.ceil(cnt * 4 / 64) * 64; return p; };
      var view = function (p, cnt) { return new Float32Array(buf, p, cnt); };
      n = nets[inDim] = { ex: ex, inDim: inDim, out: OUT_PAD };
      [["w1", inDim * HIDDEN], ["b1", HIDDEN], ["w2", HIDDEN * HIDDEN], ["b2", HIDDEN], ["w3", HIDDEN * OUT_PAD], ["b3", OUT_PAD],
       ["wp1", inDim * HIDDEN], ["wp2", HIDDEN * HIDDEN], ["wp3", HIDDEN * OUT_PAD],
       ["nzOff", inDim], ["nzA", inDim], ["nzB", inDim],
       ["x", inDim], ["x1", inDim], ["h1", HIDDEN], ["h1b", HIDDEN], ["h2", HIDDEN], ["h2b", HIDDEN], ["y", OUT_PAD], ["yb", OUT_PAD]].forEach(function (d) {
        var p = alloc(d[1]);
        n[d[0]] = view(p, d[1]); n["p_" + d[0]] = p;
      });
    }
    var o = 0;
    ["w1", "b1", "w2", "b2"].forEach(function (k) { n[k].set(w.subarray(o, o + n[k].length)); o += n[k].length; });
    for (var i = 0; i < HIDDEN; i++, o += nOut) n.w3.set(w.subarray(o, o + nOut), i * OUT_PAD);
    n.b3.set(w.subarray(o, o + nOut));
    packTiles(n.w1, n.wp1, inDim, HIDDEN);
    packTiles(n.w2, n.wp2, HIDDEN, HIDDEN);
    packTiles(n.w3, n.wp3, HIDDEN, OUT_PAD);
    return n;
  }

  function forward(n) {                                    // n.x -> n.y (batch=1)
    n.h1.set(n.b1); n.ex.layer(n.p_x, n.p_w1, n.inDim, n.p_h1, HIDDEN); n.ex.relu(n.p_h1, HIDDEN);
    n.h2.set(n.b2); n.ex.layer(n.p_h1, n.p_w2, HIDDEN, n.p_h2, HIDDEN); n.ex.relu(n.p_h2, HIDDEN);
    n.y.set(n.b3); n.ex.layer(n.p_h2, n.p_w3, HIDDEN, n.p_y, n.out);
    return n.y;
  }

  function forward2(n) {                                   // (n.x, n.x1) -> (n.y, n.yb) bit-exact register-tiled batch=2
    if (n.gru) {
      gruStep(n, n.in0, n.p_in0, n.s0, n.p_s0, n.y, n.p_y); gruStep(n, n.in1, n.p_in1, n.s1, n.p_s1, n.yb, n.p_yb);
      return;
    }
    n.ex.mlp2(n.p_x, n.p_x1, n.p_wp1, n.p_b1, n.p_h1, n.p_h1b,
              n.p_wp2, n.p_b2, n.p_h2, n.p_h2b,
              n.p_wp3, n.p_b3, n.p_y, n.p_yb, n.inDim, n.p_nzOff, n.p_nzA, n.p_nzB);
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
  function makeQuietPart() {
    return { visible: true, rotation: 0, renderOrderID: 0, frameName: "", scale: { set: silent }, animations: { play: silent, stop: silent } };
  }
  function makeQuietParts() {
    return { head: makeQuietPart(), legs: makeQuietPart(), ice: makeQuietPart() };
  }
  function prepare(g, s) {
    if (level && level.s === s) return level;
    var solid = new Float32Array(MAP_W * MAP_H), liquid = new Uint8Array(MAP_W * MAP_H);
    var liqFb = new Int8Array(MAP_W * MAP_H), liqWg = new Int8Array(MAP_W * MAP_H);
    for (var y = 0; y < MAP_H; y++) for (var x = 0; x < MAP_W; x++) {
      var t = s.ground.getTileAt(x, y), k = t && t.properties ? t.properties.type : undefined, idx = y * MAP_W + x;
      if (k === 0) solid[idx] = 1;
      else if (k >= 1 && k <= 4) solid[idx] = 0.5;
      else if (k >= 5 && k <= 7) {
        liquid[idx] = k; solid[idx] = 1;
        liqFb[idx] = k === 6 ? -1 : 1;
        liqWg[idx] = k === 5 ? -1 : 1;
      }
      else if (k !== undefined && k !== -1) solid[idx] = 1;       // ice, snow
    }
    if (s.objects.length > MAX_DEV) throw new Error("[SemaRollout] more than " + MAX_DEV + " devices");
    var devices = s.objects.map(function (o) {
      var pr = o.options.properties || {};
      var gRaw = pr.group !== undefined && pr.group !== null ? parseInt(pr.group, 10) : null;
      var p1 = o.platform1 && o.platform1.body && o.platform1.body.data;
      var p2 = o.platform2 && o.platform2.body && o.platform2.body.data;
      var tKind = (p1 && p2) ? 1 : (o.joint && o.joint.GetJointTranslation ? 2 : 0);
      return { o: o, typeName: o.options.type || "", type: (TYPE[o.options.type] || 0) / 8, body: bodyOf(o), joint: o.joint,
               p1: p1, p2: p2, travelKind: tKind,
               x: o.options.x, y: o.options.y, groupInt: isNaN(gRaw) ? null : gRaw, group: (parseInt(pr.group, 10) || 0) / 8 };
    });
    var devObjs = devices.map(function (d) { return d.o; });
    var groups = {}, pulleys = [];
    for (var gi = 0; gi < devices.length; gi++) {
      var gdv = devices[gi];
      if (gdv.typeName === "pulley") pulleys.push(gdv);
      if (gdv.groupInt === null) continue;
      var grp = groups[gdv.groupInt];
      if (!grp) grp = groups[gdv.groupInt] = { triggers: [], receivers: [], hasPusher: false };
      if (gdv.o.signal != null) {
        grp.triggers.push(gdv);
        if (gdv.typeName === "pusher") grp.hasPusher = true;
      } else {
        grp.receivers.push(gdv);
      }
    }
    var groupIds = Object.keys(groups).map(function (k) { return parseInt(k, 10); }).sort(function (a, b) { return a - b; });
    var synced = [], hasPreSolve = false, hasPostSolve = false;
    for (var b = g.physics.box2d.world.m_bodyList; b; b = b.m_next) {
      if (b.m_type !== 0 && b.parent && b.parent.sprite) synced.push(b.parent.sprite);
      var bp = b.parent;
      if (bp) {
        for (var pk in bp._bodyPresolveCallbacks) { hasPreSolve = true; break; }
        if (!hasPreSolve) for (var pk2 in bp._fixturePresolveCallbacks) { hasPreSolve = true; break; }
        if (!hasPreSolve) for (var pk3 in bp._categoryPresolveCallbacks) { hasPreSolve = true; break; }
        for (var qk in bp._bodyPostsolveCallbacks) { hasPostSolve = true; break; }
        if (!hasPostSolve) for (var qk2 in bp._fixturePostsolveCallbacks) { hasPostSolve = true; break; }
        if (!hasPostSolve) for (var qk3 in bp._categoryPostsolveCallbacks) { hasPostSolve = true; break; }
      }
    }
    var doors = [s.door1, s.door2].map(function (d) {
      var f = d.sprite.animations._outputFrames;
      return { d: d, sp: d.sprite, base: f[0], span: f.length - 1 };
    });
    var quietSounds = {}, qInst = { isPlaying: true, stopInstance: silent, stop: silent, volume: 0 };
    var qPlayInst = function () { return qInst; };
    for (var sk in s.sounds) quietSounds[sk] = { play: silent, stop: silent, playInstance: qPlayInst, volume: 0, loop: false };
    level = { s: s, solid: solid, liquid: liquid, liqFb: liqFb, liqWg: liqWg,
              devices: devices, devObjs: devObjs, groups: groups, groupIds: groupIds, pulleys: pulleys,
              was: new Int32Array(devices.length),
              synced: synced, doors: doors, order: updateOrder(s),
              hasPreSolve: hasPreSolve, hasPostSolve: hasPostSolve,
              quietSounds: quietSounds, quietParts0: makeQuietParts(), quietParts1: makeQuietParts() };
    level.frame = makeFrame(g, level);
    return level;
  }

  function doorProg(d) { return Math.max(0, Math.min(1, ((d.d.currentFrac || 0) - d.base) / d.span)); }

  function observe(x, lv, role, left, skipZeroTail) {      // role 0 = Fireboy (door1), 1 = Watergirl (door2)
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE, i, k;
    var v = b.m_linearVelocity;
    x[0] = px / 1248; x[1] = py / 928; x[2] = -v.x / 10; x[3] = -v.y / 16;
    x[4] = p.feetSensor.contacts.length > 0 ? 1 : 0; x[5] = p.prohibitJump ? 1 : 0; x[6] = (p.currentRunForce || 0) / 50;
    x[7] = p.isOnLiquid ? 1 : 0; x[8] = p.isOnIce ? 1 : 0; x[9] = role === 0 ? 1 : 0;
    x[10] = p.facing === "left" ? -1 : p.facing === "right" ? 1 : 0; x[11] = left;
    var own = lv.doors[role], other = lv.doors[1 - role];
    x[12] = (own.sp.x - px) / 1248; x[13] = (own.sp.y - py) / 928;
    x[14] = own.d.isOpen ? 1 : 0; x[15] = own.d.isUp ? 1 : 0; x[16] = doorProg(own);
    x[17] = other.d.isOpen ? 1 : 0; x[18] = other.d.isUp ? 1 : 0; x[19] = doorProg(other);
    var cx = Math.floor(px / TILE), cy = Math.floor(py / TILE);
    var solid = lv.solid, liq = role === 0 ? lv.liqFb : lv.liqWg;
    i = 20;
    if (cx >= 5 && cx < MAP_W - 5 && cy >= 4 && cy < MAP_H - 4) {
      var rStart = (cy - 4) * MAP_W + (cx - 5);
      for (var dr = 0; dr < 9; dr++, rStart += MAP_W) {
        for (var dc = 0; dc < 11; dc++, i++) {
          k = rStart + dc;
          x[i] = solid[k];
          x[i + 99] = liq[k];
        }
      }
    } else {
      for (var r = cy - 4; r <= cy + 4; r++) for (var c = cx - 5; c <= cx + 5; c++, i++) {
        if (r < 0 || c < 0 || r >= MAP_H || c >= MAP_W) { x[i] = 1; x[i + 99] = 0; continue; }
        k = r * MAP_W + c;
        x[i] = solid[k];
        x[i + 99] = liq[k];
      }
    }
    var devs = lv.devices, nDev = devs.length;
    i = 218;
    for (var n = 0; n < nDev; n++, i += 7) {
      var d = devs[n], db = d.body, dx = d.x, dy = d.y;
      if (db) { dx = -db.m_xf.p.x * TILE; dy = -db.m_xf.p.y * TILE; }
      x[i] = d.type; x[i + 1] = (dx - px) / 1248; x[i + 2] = (dy - py) / 928;
      x[i + 3] = +d.o.state || 0;
      x[i + 4] = d.travelKind === 1 ? (d.p2.m_xf.p.y - d.p1.m_xf.p.y) * TILE / 928
        : d.travelKind === 2 ? d.joint.GetJointTranslation() : 0;
      x[i + 5] = db ? db.m_sweep.a / Math.PI : 0; x[i + 6] = d.group;
    }
    if (!skipZeroTail) { for (; i < OBS_DIM; i++) x[i] = 0; }
  }

  // ---------------------------------------------------------------- v2 TaskQueue, Mech I/II & Information-Shielded obs (384-dim)

  function makeTaskQueue() {
    return { nextId: 1, open: [], pending: [], lastRecv: [null, null], messages: [], sent: {} };
  }

  function queueSend(q, sender, commId, step, group, tx, ty) {
    if (!commId || commId <= 0 || commId >= N_COMM) return;
    var what = sender + ":" + commId + ":" + group;          // saying the same again within 10 steps is not a message (5.6)
    if (q.sent[what] !== undefined && step - q.sent[what] < 10) return;
    q.sent[what] = step;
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

  function resolveTriggerCoords(lv, group, refX, refY) {     // static trigger coords of group g (zero partner coord leakage)
    if (group === null || group === undefined || group < 0) return null;
    var grp = lv.groups && lv.groups[group];
    if (!grp || !grp.triggers.length) return null;
    var trigs = grp.triggers;
    if (trigs.length === 1 || refX === undefined || refX === null) return [trigs[0].x, trigs[0].y];
    var best = trigs[0], bestD = Math.hypot(best.x - refX, best.y - refY);
    for (var i = 1; i < trigs.length; i++) {
      var d = Math.hypot(trigs[i].x - refX, trigs[i].y - refY);
      if (d < bestD) { bestD = d; best = trigs[i]; }
    }
    return [best.x, best.y];
  }

  function nearestGroupTarget(lv, role, fogR) {              // ego-only nearest group target; resolves tx,ty to group TRIGGER
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE;
    var bestG = null, bestD = Infinity, bestX = px, bestY = py, gate = false;
    for (var i = 0; i < lv.devices.length; i++) {
      var d = lv.devices[i];
      if (d.groupInt === null) continue;
      var db = d.body, dx = db ? -db.m_xf.p.x * TILE : d.x, dy = db ? -db.m_xf.p.y * TILE : d.y;
      var dist = Math.hypot(dx - px, dy - py);
      if (fogR > 0 && dist > fogR) continue;
      var isGate = d.o.signal == null;                       // what is in the way is a gate, not the button that moves it
      if (gate && !isGate) continue;
      if (dist < bestD || (isGate && !gate)) { bestD = dist; bestG = d.groupInt; bestX = dx; bestY = dy; gate = isGate; }
    }
    var txy = resolveTriggerCoords(lv, bestG);
    if (txy) { bestX = txy[0]; bestY = txy[1]; }
    return { group: bestG, tx: bestX, ty: bestY };
  }

  // Two versions of the grounded #n protocol. "strict-v3.2" (new training) has cfg.rules from tools/strict_v3.py (kernel_rules):
  // {expiry, margin, gates: {group: [[x, y], ...]}, pulley: [[x, y], ...]}. There RELEASE needs a real passage, and an open task
  // is dropped `expiry` steps after its delivery. "strict-v3" has no rules (q.rules null) and only replays the weights of before.
  // zoneOf and crossedZone are strict_v3.zone_of and crossed: the speaker's own position now and at the request, and the map.
  function zoneOf(rules, group, px, py) {
    var gates = (group === null ? rules.pulley : rules.gates[group]) || [], best = null, bestD = Infinity;
    for (var i = 0; i < gates.length; i++) {
      var ex = gates[i][0] - px, ey = gates[i][1] - py, d = ex * ex + ey * ey;
      if (d < bestD) { bestD = d; best = gates[i]; }
    }
    if (!best) return null;
    var dx = px - best[0], dy = py - best[1];
    return { x: best[0], y: best[1], side: Math.abs(dx) >= Math.abs(dy) ? (dx < 0 ? "left" : "right") : (dy < 0 ? "above" : "below") };
  }

  function crossedZone(rules, z, px, py) {
    if (!z) return false;
    return z.side === "left" ? px >= z.x + rules.margin : z.side === "right" ? px <= z.x - rules.margin
      : z.side === "below" ? py <= z.y - rules.margin : py >= z.y + rules.margin;
  }

  // TRIAL: what a REPORT of `role` would say now, or null. Only a gate that this character sees: within the radius of the protocol (as for
  // NEED) and not hidden from it by conflict.diag; and what it says is what the gate is. The same group in the same state only every
  // 10 steps; a new state at once. Which group: first those it has not reported yet or whose state is no longer the one it reported, then the
  // nearest, then the smaller number. Nothing here knows which group is turned round or hidden from the other character.
  function hiddenFrom(conflict, role, n) {
    var show = conflict && conflict.diag && conflict.diag.show && conflict.diag.show[role];
    return !!show && show[n] === "hide";
  }
  function reportable(lv, role, px, py, radius, q, conflict, step) {
    var seen = {}, best = null;
    for (var i = 0; i < lv.devices.length; i++) {
      var d = lv.devices[i], grp = d.groupInt === null ? null : lv.groups[d.groupInt];
      if (!grp || d.o.signal != null || !grp.triggers.length || hiddenFrom(conflict, role, i)) continue;
      var db = d.body, dist = Math.hypot((db ? -db.m_xf.p.x * TILE : d.x) - px, (db ? -db.m_xf.p.y * TILE : d.y) - py);
      if (dist > radius || (seen[d.groupInt] && seen[d.groupInt].dist <= dist)) continue;
      seen[d.groupInt] = { group: d.groupInt, open: +d.o.state ? 1 : 0, dist: dist };
    }
    for (var g in seen) {
      var c = seen[g], last = q.said[role][g];
      if (last && last.open === c.open && step - last.step < 10) continue;
      c.fresh = !last || last.open !== c.open;
      if (!best || (c.fresh !== best.fresh ? c.fresh : c.dist !== best.dist ? c.dist < best.dist : c.group < best.group)) best = c;
    }
    return best;
  }
  function withReport(x, lv, q, role, step, commEnabled) {   // x as observeV2 left it, 384 numbers -> 393
    x.copyWithin(REPORT_AT + REPORT_DIM, REPORT_AT, OBS_DIM_V2);
    x.fill(0, REPORT_AT, REPORT_AT + REPORT_DIM);
    var h = commEnabled && q ? q.heard[role] : null;
    if (!h) return;
    x[REPORT_AT + lv.groupIds.indexOf(h.group)] = h.open ? 1 : -1;
    x[REPORT_AT + REPORT_SLOTS] = Math.max(0, 1 - Math.max(0, step - h.step) / 60);
  }

  // strict-v3 grounded #n protocol: 0% orphan messages, masked categorical over legal primitives only
  function strictV3Legal(lv, role, x, q, conflict, dagNodes, step, commEnabled) {
    var mask = 1;                                            // bit 0 (NONE) always legal
    if (!commEnabled || !q) return { mask: mask, need: null, hold: null, inc: null, outT: null };
    var inc = null, outT = null;
    for (var ti = 0; ti < q.open.length; ti++) {
      if (q.open[ti].sender !== role && !inc) inc = q.open[ti];
      if (q.open[ti].sender === role && !outT) outT = q.open[ti];
    }
    var px = x[0] * 1248, py = x[1] * 928, frozen = x[q.report ? 383 + REPORT_DIM : 383] > 0.5;
    var localR = (conflict && (conflict.fog_radius_px || (conflict.fog_radius_tiles || 6) * TILE)) || (6 * TILE);
    var ownDelay = conflict ? (role === 0 ? (conflict.private_delay_fb || 0) : (conflict.private_delay_wg || 0)) : 0;
    var isMech1 = !!(conflict && (ownDelay > 0 || conflict.mechanism === "mech1" || conflict.mechanism === "both"));
    var need = null, hold = null;
    if (!outT && q.open.length < 4) {
      var bestNeedG = null, bestNeedD = Infinity;
      var bestHoldG = null, bestHoldD = Infinity;
      if (!frozen) {
        for (var i = 0; i < lv.devices.length; i++) {
          var d = lv.devices[i];
          if (d.groupInt === null || d.o.signal != null) continue;
          if (q.report && hiddenFrom(conflict, role, i)) continue;   // TRIAL: no word about a gate that one is not told about
          var grp = lv.groups[d.groupInt];
          if (!grp || !grp.triggers.length) continue;
          var db = d.body, dx = db ? -db.m_xf.p.x * TILE : d.x, dy = db ? -db.m_xf.p.y * TILE : d.y;
          var dist = Math.hypot(dx - px, dy - py);
          if (dist > localR) continue;
          var cKey = role + ":" + d.groupInt;
          var lastSent = q.sent[cKey];
          if (lastSent !== undefined && step - lastSent < 10) continue;
          // NEED legal for ANY visible controllable receiver (state 0 OR 1!)
          if (dist < bestNeedD) { bestNeedD = dist; bestNeedG = d.groupInt; }
          // HOLD clause (a): local receiver whose group has a pusher trigger
          if (grp.hasPusher && dist < bestHoldD) { bestHoldD = dist; bestHoldG = d.groupInt; }
        }
      }
      if (bestNeedG !== null) {
        var nxy = resolveTriggerCoords(lv, bestNeedG);
        need = { group: bestNeedG, tx: nxy[0], ty: nxy[1], coolKey: role + ":" + bestNeedG };
        mask |= (1 << 1);
      }
      // HOLD clause (b): in Mech I, proactive HOLD on pusher group (or pulley) even while frozen
      if (bestHoldG === null && isMech1) {
        var candG = [];
        if (dagNodes && dagNodes.length) {
          for (var di = 0; di < dagNodes.length; di++) {
            var ng = dagNodes[di].group;
            if (ng !== null && ng !== undefined && candG.indexOf(ng) < 0) candG.push(ng);
          }
        }
        for (var gi = 0; gi < lv.groupIds.length; gi++) {
          if (candG.indexOf(lv.groupIds[gi]) < 0) candG.push(lv.groupIds[gi]);
        }
        for (var ci = 0; ci < candG.length; ci++) {
          var g = candG[ci], cg = lv.groups[g];
          if (!cg || !cg.hasPusher || !cg.receivers.length) continue;
          var hKey = role + ":" + g, hLast = q.sent[hKey];
          if (hLast !== undefined && step - hLast < 10) continue;
          bestHoldG = g;
          break;
        }
        if (bestHoldG === null && lv.pulleys && lv.pulleys.length) {
          var pKey = role + ":pulley", pLast = q.sent[pKey];
          if (pLast === undefined || step - pLast >= 10) {
            hold = { group: null, tx: lv.pulleys[0].x, ty: lv.pulleys[0].y, coolKey: pKey };
          }
        }
      }
      if (bestHoldG !== null) {
        var hxy = resolveTriggerCoords(lv, bestHoldG);
        hold = { group: bestHoldG, tx: hxy[0], ty: hxy[1], coolKey: role + ":" + bestHoldG };
      }
      if (hold) mask |= (1 << 2);
      if (q.rules && need) need.zone = zoneOf(q.rules, need.group, px, py);
      if (q.rules && hold) hold.zone = zoneOf(q.rules, hold.group, px, py);
    }
    if (inc && !inc.ready) mask |= (1 << 3);
    if (outT && (!q.rules || crossedZone(q.rules, outT.zone, px, py))) mask |= (1 << 4);
    if (inc && !inc.acked) mask |= (1 << 5);
    var report = q.report && !frozen ? reportable(lv, role, px, py, localR, q, conflict, step) : null;
    if (report) mask |= (1 << REPORT);
    return { mask: mask, need: need, hold: hold, inc: inc, outT: outT, report: report };
  }

  function strictV3Send(q, role, cid, legal, step, cut) {
    if (!cid || cid <= 0) return;
    if (cid === 1 && legal.need) {
      q.sent[legal.need.coolKey] = step;
      if (!cut) q.pending.push({ deliverAt: step + 1, sender: role, commId: 1, group: legal.need.group, tx: legal.need.tx, ty: legal.need.ty, taskId: null, zone: legal.need.zone });
    } else if (cid === 2 && legal.hold) {
      q.sent[legal.hold.coolKey] = step;
      if (!cut) q.pending.push({ deliverAt: step + 1, sender: role, commId: 2, group: legal.hold.group, tx: legal.hold.tx, ty: legal.hold.ty, taskId: null, zone: legal.hold.zone });
    } else if ((cid === 3 || cid === 5) && legal.inc) {
      if (!cut) q.pending.push({ deliverAt: step + 1, sender: role, commId: cid, group: legal.inc.group, tx: legal.inc.tx, ty: legal.inc.ty, taskId: legal.inc.id });
    } else if (cid === 4 && legal.outT) {
      if (!cut) q.pending.push({ deliverAt: step + 1, sender: role, commId: 4, group: legal.outT.group, tx: legal.outT.tx, ty: legal.outT.ty, taskId: legal.outT.id });
    } else if (cid === REPORT && legal.report) {
      q.said[role][legal.report.group] = { open: legal.report.open, step: step };
      if (!cut) q.pending.push({ deliverAt: step + 1, sender: role, commId: REPORT, group: legal.report.group, open: legal.report.open });
    }
  }

  function strictV3Deliver(q, step) {                        // the messages due now, then the tasks whose time is over
    strictV3Receive(q, step);
    if (!q.rules) return;
    for (var i = 0; i < q.open.length;) {
      var o = q.open[i];
      if (step - o.opened < q.rules.expiry) { i++; continue; }
      q.open.splice(i, 1);                                 // no message, and lastRecv stays: nobody is told
      q.expired.push([step, o.sender, o.commId, o.group === null || o.group === undefined ? -1 : o.group, o.id]);
    }
  }

  function strictV3Receive(q, step) {
    var keep = [], due = [], i, m;
    for (i = 0; i < q.pending.length; i++) {
      m = q.pending[i];
      if (m.deliverAt > step) keep.push(m); else due.push(m);
    }
    q.pending = keep;
    if (!due.length) return;
    // Deliver same-tick ACK/READY before RELEASE before NEED/HOLD so concurrent helper replies never orphan on same-step RELEASE
    var phase = function (cid) { return (cid === 3 || cid === 5) ? 0 : (cid === 4 ? 1 : 2); };
    due.sort(function (a, b) { return phase(a.commId) - phase(b.commId); });
    for (i = 0; i < due.length; i++) {
      m = due[i];
      var recv = 1 - m.sender, cid = m.commId;
      var gVal = m.group === null || m.group === undefined ? -1 : m.group;
      if (cid === 1 || cid === 2) {
        var hasOut = false;
        for (var j = 0; j < q.open.length; j++) if (q.open[j].sender === m.sender) { hasOut = true; break; }
        if (hasOut || q.open.length >= 4) continue;
        var tid = q.nextId++;
        q.open.push({ id: tid, sender: m.sender, commId: cid, group: m.group, tx: m.tx, ty: m.ty, acked: false, ready: false, opened: step, zone: m.zone });
        q.lastRecv[recv] = { commId: cid, step: step, group: m.group, tx: m.tx, ty: m.ty };
        q.messages.push([step, m.sender, cid, gVal, tid]);
      } else if (cid === 3 || cid === 5) {
        var tk = null;
        for (var a = 0; a < q.open.length; a++) {
          if (q.open[a].id === m.taskId && q.open[a].sender !== m.sender) { tk = q.open[a]; break; }
        }
        if (!tk) continue;
        if (cid === 3) tk.ready = true; else tk.acked = true;
        q.lastRecv[recv] = { commId: cid, step: step, group: tk.group, tx: tk.tx, ty: tk.ty };
        q.messages.push([step, m.sender, cid, tk.group === null || tk.group === undefined ? -1 : tk.group, tk.id]);
      } else if (cid === 4) {
        var rIdx = -1;
        for (var u = 0; u < q.open.length; u++) {
          if (q.open[u].id === m.taskId && q.open[u].sender === m.sender) { rIdx = u; break; }
        }
        if (rIdx < 0) continue;
        var closed = q.open.splice(rIdx, 1)[0];
        q.lastRecv[recv] = { commId: 4, step: step, group: closed.group, tx: closed.tx, ty: closed.ty };
        q.messages.push([step, m.sender, 4, closed.group === null || closed.group === undefined ? -1 : closed.group, closed.id]);
      } else if (cid === REPORT) {                           // opens no task and leaves lastRecv, the last of the other messages, alone
        q.heard[recv] = { group: m.group, open: m.open, step: step };
        q.messages.push([step, m.sender, REPORT, m.group, -1, m.open]);
      }
    }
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
    var turned = Object.keys(flipSet);
    if (turned.length) window.__semaInvertGroups(lv.s, turned);
  }

  // What a character learns about a door out of its sight from the triggers it does see. In the engine a door is open while any trigger of
  // its group is pressed, or the other way round (Mech II, theta = B); which of the two never changes during a game, and nobody tells it.
  // So all sights so far are explained in both ways, w = 0 and w = 1 (turned round): memory.turns[g][w] = the fewest turns of the triggers
  // that this takes, memory.was[g][w] = whether they are pressed after the last sight. A door in view is remembered as seen. Else the way
  // with fewer turns holds and the triggers in view tell; if both take as many, the memory stays as it is.
  // All it needs besides its sights is initial = {group: whether a trigger is pressed when the level starts}, a fact of the map (see
  // triggerStarts()), the same in every game whatever theta.
  // now = {group: 1 any trigger in view is pressed, 0 all triggers are in view and none is}, others are left out: a second button may be
  // pressed elsewhere. doors = {group: open} in view. start: the first step of a level. `_saw_triggers` in tools/teacher_obs.py does the same.
  var IMPOSSIBLE = 1e6;
  function sawTriggers(memory, now, doors, initial, start) {
    var turns = memory.turns || (memory.turns = {}), was = memory.was || (memory.was = {}), g, w, on;
    for (g in Object.assign({}, now, doors)) {
      if (!turns[g]) { turns[g] = [0, 0]; was[g] = [initial[g] ? 1 : 0, initial[g] ? 1 : 0]; }
      for (w = 0; w < 2; w++) {
        on = g in now ? now[g] : doors[g] ^ w;
        if (g in now && g in doors && (now[g] ^ w) !== doors[g]) turns[g][w] += IMPOSSIBLE;
        if (was[g][w] !== on) { turns[g][w] += start ? IMPOSSIBLE : 1; was[g][w] = on; }
      }
      if (!(g in doors) && g in memory.recv && turns[g][0] !== turns[g][1]) memory.recv[g] = now[g] ^ (turns[g][0] < turns[g][1] ? 0 : 1);
    }
  }

  // {group: 1 if one of its triggers is pressed when the level starts}, from configs/trigger_starts.json, never from the running game:
  // tools/batch_rollout.py puts the rows of the level on the page when it loads it and compares them with the level as loaded.
  function triggerStarts(lv, check) {
    var rows = window.__semaTriggerStarts;
    if (!rows) throw new Error("[SemaRollout] no trigger starts of this level (configs/trigger_starts.json)");
    if (!lv.triggerStarts) {
      lv.triggerStarts = {};
      rows.forEach(function (r) { if (r.group !== null) lv.triggerStarts[r.group] = lv.triggerStarts[r.group] || r.on; });
    }
    if (check) rows.forEach(function (r) {
      if ((+lv.devices[r.device].o.state ? 1 : 0) !== r.on) throw new Error("[SemaRollout] trigger " + r.device + " does not start as in configs/trigger_starts.json");
    });
    return lv.triggerStarts;
  }

  // DIAGNOSIS ONLY (branch claude/stage05-diagnose-nocomm; off unless an episode has conflict.diag, and never used for training).
  // diag.show = [{device index: mode}, {...}] per character: what it is told of a device instead of the truth. mode 0 / 1 = as if at
  // rest in state 0 / 1; "flip" = the other state, on the mirrored place of its way; "hide" = as if out of sight.
  // diag.poses = {device index: [[x, y, travel, angle] in state 0, the same in state 1]}. The game itself is not changed.
  // diag.no_door = [bool, bool]: this character is told nothing of the other one's door.
  // diag.flip_at, diag.flip_groups: these groups answer the other way round from that step on.
  function shownDevice(diag, role, n, d) {                 // null = nothing to change
    var m = diag && diag.show && diag.show[role] ? diag.show[role][n] : undefined;
    if (m === undefined) return null;
    if (m === "hide") return { x: Infinity, y: Infinity, state: 0, travel: 0, angle: 0 };
    var P = diag.poses[n], st = +d.o.state ? 1 : 0;
    if (!P || (m === "flip" && !(P[0] && P[1])) || (m !== "flip" && !P[m])) throw new Error("[SemaRollout] diag: no pose of device " + n);
    if (m !== "flip") return { x: P[m][0], y: P[m][1], state: d.o.state === undefined ? 0 : m, travel: P[m][2], angle: P[m][3] };
    var b = d.body, now = [b ? -b.m_xf.p.x * TILE : d.x, b ? -b.m_xf.p.y * TILE : d.y,
      d.travelKind === 1 ? (d.p2.m_xf.p.y - d.p1.m_xf.p.y) * TILE / 928 : d.travelKind === 2 ? d.joint.GetJointTranslation() : 0,
      b ? b.m_sweep.a / Math.PI : 0];
    var o = now.map(function (v, k) { return P[0][k] + P[1][k] - v; });
    return { x: o[0], y: o[1], state: 1 - st, travel: o[2], angle: o[3] };
  }

  function observeV2(x, lv, role, step, maxSteps, q, conflict, commEnabled, dagNodes, memory) {
    // memory = {on, recv, turns, was}: groups as this character last saw them, kept by the caller for one episode and one character.
    // Without it a lever pulled a moment ago counts as not pulled as soon as the fog hides it. on = whether its triggers are
    // pressed, recv = whether what they move is open; turns and was: see sawTriggers().
    observe(x, lv, role, 1 - step / maxSteps);
    var s = lv.s, p = role === 0 ? s.pers1 : s.pers2, b = p.body.data, px = -b.m_xf.p.x * TILE, py = -b.m_xf.p.y * TILE;
    var fogOn = !!(conflict && conflict.fog_enabled);
    var maskRemote = !!(conflict && (conflict.fog_enabled || conflict.mask_remote_partner_signals));
    var fogR = maskRemote ? (conflict.fog_radius_px || (conflict.fog_radius_tiles || 6) * TILE) : 0;
    var fogTypes = null;
    if (maskRemote && conflict.fog_dynamic_types) {
      fogTypes = {};
      for (var ft = 0; ft < conflict.fog_dynamic_types.length; ft++) fogTypes[conflict.fog_dynamic_types[ft]] = 1;
    }
    var diag = (conflict && conflict.diag) || null, shown = {};
    if (diag && diag.no_door && diag.no_door[role]) { x[17] = 0; x[18] = 0; x[19] = 0; }
    if (diag && diag.show) for (var sn = 0; sn < lv.devices.length; sn++) {
      var sv = shownDevice(diag, role, sn, lv.devices[sn]);
      if (!sv) continue;
      shown[sn] = sv;
      var so = 218 + 7 * sn;
      if (sv.x === Infinity) { for (var sz = 0; sz < 7; sz++) x[so + sz] = 0; continue; }
      x[so + 1] = (sv.x - px) / 1248; x[so + 2] = (sv.y - py) / 928; x[so + 3] = sv.state; x[so + 4] = sv.travel; x[so + 5] = sv.angle;
    }
    // Mech I remote masking & Mech II fog masking: zero out remote dynamic devices and remote other door beyond fogR
    if (maskRemote) {
      var other = lv.doors[1 - role];
      if (Math.hypot(other.d.sprite.x - px, other.d.sprite.y - py) > fogR) { x[17] = 0; x[18] = 0; x[19] = 0; }
      for (var n = 0, oi = 218; n < lv.devices.length; n++, oi += 7) {
        var d = lv.devices[n], db = d.body, dx = db ? -db.m_xf.p.x * TILE : d.x, dy = db ? -db.m_xf.p.y * TILE : d.y;
        if (shown[n]) { dx = shown[n].x; dy = shown[n].y; }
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
        var incTx = inc.tx, incTy = inc.ty;
        var trigXY = resolveTriggerCoords(lv, inc.group, px, py);
        if (trigXY) { incTx = trigXY[0]; incTy = trigXY[1]; }
        x[365] = 1; x[366] = inc.commId === 2 ? 1 : 0;
        x[367] = inc.group !== null && inc.group !== undefined && inc.group >= 0 ? inc.group / 8 : 0;
        x[368] = (incTx - px) / 1248; x[369] = (incTy - py) / 928;
      }
      if (outT) {
        x[370] = 1; x[371] = outT.acked ? 1 : 0; x[372] = outT.ready ? 1 : 0;
      }
      x[373] = Math.min(1, q.open.length / 4);
    }
    // 374..383: Current DAG stage waypoint & ego context (strictly partner-pos-free; NEVER overwritten by inc!)
    var ownDoor = lv.doors[role].d.sprite, wpX = ownDoor.x, wpY = ownDoor.y, wpKind = 0; // 0=exit,1=trig,2=hold,3=wait
    var stageFrac = 0;
    if (dagNodes && dagNodes.length) {
      var visOn = memory ? memory.on : {}, visRecv = memory ? memory.recv : {}, cleared = {}, totalMs = 0, clearedMs = 0;
      var trigOn = {}, nSeen = {}, trigNow = {}, recvNow = {};
      for (var di = 0; di < lv.devices.length; di++) {
        var dv = lv.devices[di];
        if (dv.groupInt === null) continue;
        var dvb = dv.body, dvx = dvb ? -dvb.m_xf.p.x * TILE : dv.x, dvy = dvb ? -dvb.m_xf.p.y * TILE : dv.y;
        var dvs = +dv.o.state ? 1 : 0;
        if (shown[di]) { dvx = shown[di].x; dvy = shown[di].y; dvs = shown[di].state; if (dvx === Infinity) continue; }
        if (maskRemote && Math.hypot(dvx - px, dvy - py) > fogR) continue;
        if (dv.o.signal == null) { visRecv[dv.groupInt] = dvs; recvNow[dv.groupInt] = visRecv[dv.groupInt]; }
        else {
          trigOn[dv.groupInt] = trigOn[dv.groupInt] || dvs;
          nSeen[dv.groupInt] = (nSeen[dv.groupInt] || 0) + 1;
        }
      }
      for (var sg in trigOn) if (trigOn[sg] || nSeen[sg] === lv.groups[sg].triggers.length) trigNow[sg] = trigOn[sg];
      if (memory && maskRemote) sawTriggers(memory, trigNow, recvNow, triggerStarts(lv), step === 0);
      for (var tg in trigOn) visOn[tg] = trigOn[tg];       // one group can have several buttons
      for (var vg in visRecv) visOn[vg] = visRecv[vg];     // what is open counts, not the position of its lever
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

  // Cached Box2D integer flag constants & scratch objects (populated once in shortcuts())
  var BF_AWAKE = 0, BF_ISLAND = 0, BF_BULLET = 0, BF_ACTIVE = 0, BF_AUTOSLEEP = 0;
  var CF_ENABLED = 0, CF_ISLAND = 0, CF_TOI = 0, CF_FILTER = 0, CF_TOUCHING = 0;
  var WF_NEW_FIXTURE = 0, WF_LOCKED = 0, WF_CLEAR_FORCES = 0;
  var TOI_TOUCHING = 0, TOI_LIMIT = 1, STEP_OBJ = null, TEST_OVERLAP_SHAPE = null;
  var MAX_TRANS = 0, MAX_TRANS_SQ = 0, MAX_ROT = 0, MAX_ROT_SQ = 0;
  var LIN_SLEEP_SQ = 0, ANG_SLEEP_SQ = 0, TIME_TO_SLEEP = 0, MAX_FLOAT = 0;
  var ISLAND_SOLVER_DATA = null, ISLAND_CS_DEF = null, ISLAND_CS = null;
  var HAS_PRESOLVE = true, HAS_POSTSOLVE = true;
  var DISP_SCRATCH = { x: 0, y: 0 };

  function syncFixtures() {                                // b2Body.SynchronizeFixtures, bit-exact with inlined AABB & fat-box check
    var sw = this.m_sweep, xf = this.m_xf, bp = this.m_world.m_contactManager.m_broadPhase;
    var a0 = sw.a0, a1 = sw.a, c0x = sw.c0.x, c0y = sw.c0.y, c1x = sw.c.x, c1y = sw.c.y;
    var same = a0 === a1 && c0x === c1x && c0y === c1y;
    var q1c = xf.q.c, q1s = xf.q.s, p1x = xf.p.x, p1y = xf.p.y;
    var q0c = q1c, q0s = q1s, p0x = p1x, p0y = p1y;
    if (!same) {
      if (a0 !== a1) {
        if (a0 === 0) { q0c = 1; q0s = 0; } else { q0c = Math.cos(a0); q0s = Math.sin(a0); }
      }
      var lc = sw.localCenter;
      p0x = c0x - (q0c * lc.x - q0s * lc.y);
      p0y = c0y - (q0s * lc.x + q0c * lc.y);
    }
    var xf1 = null;
    for (var f = this.m_fixtureList; f; f = f.m_next) {
      if (f.m_proxyCount !== 1) {
        if (f.m_proxyCount === 0) continue;
        if (!xf1) { xf1 = origSyncFix.s_xf1; xf1.q.c = q0c; xf1.q.s = q0s; xf1.p.x = p0x; xf1.p.y = p0y; }
        f.Synchronize(bp, xf1, xf);
        continue;
      }
      var e = f.m_proxies[0], sh = f.m_shape, st = sh.m_type, r = sh.m_radius;
      var lx, ly, ux, uy, vx, vy, tx, ty;
      if (st === 2) {                                      // b2PolygonShape
        var vs = sh.m_vertices, cnt = sh.m_count, v0 = vs[0];
        lx = ux = q1c * v0.x - q1s * v0.y + p1x;
        ly = uy = q1s * v0.x + q1c * v0.y + p1y;
        for (var i = 1; i < cnt; ++i) {
          vx = vs[i].x; vy = vs[i].y;
          tx = q1c * vx - q1s * vy + p1x; ty = q1s * vx + q1c * vy + p1y;
          if (tx < lx) lx = tx; else if (tx > ux) ux = tx;
          if (ty < ly) ly = ty; else if (ty > uy) uy = ty;
        }
        if (!same) {
          var l0x, l0y, u0x, u0y;
          l0x = u0x = q0c * v0.x - q0s * v0.y + p0x;
          l0y = u0y = q0s * v0.x + q0c * v0.y + p0y;
          for (var j = 1; j < cnt; ++j) {
            vx = vs[j].x; vy = vs[j].y;
            tx = q0c * vx - q0s * vy + p0x; ty = q0s * vx + q0c * vy + p0y;
            if (tx < l0x) l0x = tx; else if (tx > u0x) u0x = tx;
            if (ty < l0y) l0y = ty; else if (ty > u0y) u0y = ty;
          }
          if (l0x < lx) lx = l0x;
          if (l0y < ly) ly = l0y;
          if (u0x > ux) ux = u0x;
          if (u0y > uy) uy = u0y;
        }
        lx -= r; ly -= r; ux += r; uy += r;
      } else if (st === 0) {                               // b2CircleShape
        var mp = sh.m_p;
        tx = q1c * mp.x - q1s * mp.y + p1x; ty = q1s * mp.x + q1c * mp.y + p1y;
        lx = tx - r; ly = ty - r; ux = tx + r; uy = ty + r;
        if (!same) {
          var t0x = q0c * mp.x - q0s * mp.y + p0x, t0y = q0s * mp.x + q0c * mp.y + p0y;
          var a0l = t0x - r, a0b = t0y - r, a0u = t0x + r, a0t = t0y + r;
          if (a0l < lx) lx = a0l;
          if (a0b < ly) ly = a0b;
          if (a0u > ux) ux = a0u;
          if (a0t > uy) uy = a0t;
        }
      } else {
        if (!xf1) { xf1 = origSyncFix.s_xf1; xf1.q.c = q0c; xf1.q.s = q0s; xf1.p.x = p0x; xf1.p.y = p0y; }
        f.Synchronize(bp, xf1, xf);
        continue;
      }
      var ea = e.aabb, elo = ea.lowerBound, ehi = ea.upperBound;
      elo.x = lx; elo.y = ly; ehi.x = ux; ehi.y = uy;
      var fat = e.proxy.aabb, flo = fat.lowerBound, fhi = fat.upperBound;
      if (flo.x <= lx && flo.y <= ly && ux <= fhi.x && uy <= fhi.y) continue;
      DISP_SCRATCH.x = p1x - p0x; DISP_SCRATCH.y = p1y - p0y;
      bp.MoveProxy(e.proxy, ea, DISP_SCRATCH);
    }
  }

  function circleSetupProxy(proxy) {                       // zero-alloc b2CircleShape.SetupDistanceProxy
    var v = this._v1;
    if (!v) v = this._v1 = [this.m_p]; else v[0] = this.m_p;
    proxy.m_vertices = v; proxy.m_count = 1; proxy.m_radius = this.m_radius;
  }

  function contactUpdate(listener) {                       // b2Contact.Update without getter overhead
    var oldM = this.m_manifold;
    var curM = this.m_oldManifold;
    this.m_oldManifold = oldM;
    this.m_manifold = curM;
    this.m_flags |= CF_ENABLED;
    var touching = false;
    var wasTouching = (this.m_flags & CF_TOUCHING) === CF_TOUCHING;
    var fA = this.m_fixtureA, fB = this.m_fixtureB;
    var sensor = fA.m_isSensor || fB.m_isSensor;
    var bA = fA.m_body, bB = fB.m_body;
    var xfA = bA.m_xf, xfB = bB.m_xf;
    if (sensor) {
      curM.pointCount = 0;
      var eaA = fA.m_proxies[this.m_indexA].aabb, eaB = fB.m_proxies[this.m_indexB].aabb;
      if (eaB.lowerBound.x - eaA.upperBound.x > 1e-5 || eaB.lowerBound.y - eaA.upperBound.y > 1e-5 ||
          eaA.lowerBound.x - eaB.upperBound.x > 1e-5 || eaA.lowerBound.y - eaB.upperBound.y > 1e-5) {
        touching = false;
      } else {
        touching = TEST_OVERLAP_SHAPE(fA.m_shape, this.m_indexA, fB.m_shape, this.m_indexB, xfA, xfB);
      }
    } else {
      this.Evaluate(curM, xfA, xfB);
      var pc = curM.pointCount;
      touching = pc > 0;
      var oldPc = oldM.pointCount, pts = curM.points, oldPts = oldM.points;
      for (var i = 0; i < pc; ++i) {
        var mp2 = pts[i];
        mp2.normalImpulse = 0; mp2.tangentImpulse = 0;
        var key = mp2.id.key;
        for (var j = 0; j < oldPc; ++j) {
          var mp1 = oldPts[j];
          if (mp1.id.key === key) {
            mp2.normalImpulse = mp1.normalImpulse;
            mp2.tangentImpulse = mp1.tangentImpulse;
            break;
          }
        }
      }
      if (touching !== wasTouching) { bA.SetAwake(true); bB.SetAwake(true); }
    }
    if (touching) this.m_flags |= CF_TOUCHING; else this.m_flags &= ~CF_TOUCHING;
    if (listener) {
      if (!wasTouching && touching) listener.BeginContact(this);
      if (wasTouching && !touching) listener.EndContact(this);
      if (HAS_PRESOLVE && !sensor && touching) listener.PreSolve(this, oldM);
    }
  }

  function islandSolve(prof, st, gravity, allowSleep) {    // b2Island.Solve: skips contactSolver when 0 contacts & Report when no PostSolve
    var f = st.dt, gx = gravity.x, gy = gravity.y, nB = this.m_bodyCount, nC = this.m_contactCount, nJ = this.m_jointCount;
    var bodies = this.m_bodies, positions = this.m_positions, velocities = this.m_velocities, joints = this.m_joints, g, p;
    for (g = 0; g < nB; ++g) {
      var h = bodies[g], sw = h.m_sweep, lv = h.m_linearVelocity;
      var pos = positions[g], vel = velocities[g], pc = pos.c, vv = vel.v;
      var cx = sw.c.x, cy = sw.c.y, a = sw.a, vx = lv.x, vy = lv.y, w = h.m_angularVelocity;
      sw.c0.x = cx; sw.c0.y = cy; sw.a0 = a;
      if (h.m_type === 2) {
        var gs = h.m_gravityScale, im = h.m_invMass, hf = h.m_force;
        vx += f * (gs * gx + im * hf.x);
        vy += f * (gs * gy + im * hf.y);
        w += f * h.m_invI * h.m_torque;
        var ld = 1 / (1 + f * h.m_linearDamping), ad = 1 / (1 + f * h.m_angularDamping);
        vx *= ld; vy *= ld; w *= ad;
      }
      pc.x = cx; pc.y = cy; pos.a = a; vv.x = vx; vv.y = vy; vel.w = w;
    }
    var m = ISLAND_SOLVER_DATA;
    m.step.Copy(st); m.positions = positions; m.velocities = velocities;
    var cs = null;
    if (nC > 0) {
      var def = ISLAND_CS_DEF;
      def.step.Copy(st); def.contacts = this.m_contacts; def.count = nC;
      def.positions = positions; def.velocities = velocities; def.allocator = this.m_allocator;
      cs = ISLAND_CS.Initialize(def);
      cs.InitializeVelocityConstraints();
      if (st.warmStarting) cs.WarmStart();
    }
    for (g = 0; g < nJ; ++g) joints[g].InitVelocityConstraints(m);
    for (g = 0; g < st.velocityIterations; ++g) {
      for (p = 0; p < nJ; ++p) joints[p].SolveVelocityConstraints(m);
      if (cs !== null) cs.SolveVelocityConstraints();
    }
    if (cs !== null) cs.StoreImpulses();
    for (g = 0; g < nB; ++g) {
      var pos2 = positions[g], vel2 = velocities[g], pc2 = pos2.c, vv2 = vel2.v;
      var vx2 = vv2.x, vy2 = vv2.y, w2 = vel2.w;
      var qx = f * vx2, qy = f * vy2, q2 = qx * qx + qy * qy;
      if (q2 > MAX_TRANS_SQ) {
        var r = MAX_TRANS / Math.sqrt(q2);
        vx2 *= r; vy2 *= r; vv2.x = vx2; vv2.y = vy2;
      }
      var rot = f * w2;
      if (rot * rot > MAX_ROT_SQ) {
        var rr = MAX_ROT / (rot < 0 ? -rot : rot);
        w2 *= rr; vel2.w = w2;
      }
      pc2.x += f * vx2; pc2.y += f * vy2; pos2.a += f * w2;
    }
    var posSolved = false;
    for (g = 0; g < st.positionIterations; ++g) {
      var cOk = cs !== null ? cs.SolvePositionConstraints() : true, jOk = true;
      for (p = 0; p < nJ; ++p) { var ok = joints[p].SolvePositionConstraints(m); jOk = jOk && ok; }
      if (cOk && jOk) { posSolved = true; break; }
    }
    for (g = 0; g < nB; ++g) {
      var x = bodies[g], pos3 = positions[g], vel3 = velocities[g], sw3 = x.m_sweep, xf3 = x.m_xf;
      var nx = pos3.c.x, ny = pos3.c.y, na = pos3.a;
      sw3.c.x = nx; sw3.c.y = ny; sw3.a = na;
      x.m_linearVelocity.x = vel3.v.x; x.m_linearVelocity.y = vel3.v.y; x.m_angularVelocity = vel3.w;
      var q3 = xf3.q;
      if (q3.angle !== na) { q3.angle = na; q3.s = Math.sin(na); q3.c = Math.cos(na); }
      var lc3 = sw3.localCenter;
      xf3.p.x = nx - (q3.c * lc3.x - q3.s * lc3.y);
      xf3.p.y = ny - (q3.s * lc3.x + q3.c * lc3.y);
    }
    if (HAS_POSTSOLVE && cs !== null) this.Report(cs.m_velocityConstraints);
    if (allowSleep) {
      var minSleep = MAX_FLOAT;
      for (g = 0; g < nB; ++g) {
        var b = bodies[g];
        if (b.m_type === 0) continue;
        var bvx = b.m_linearVelocity.x, bvy = b.m_linearVelocity.y, bw = b.m_angularVelocity;
        if (!(b.m_flags & BF_AUTOSLEEP) || bw * bw > ANG_SLEEP_SQ || bvx * bvx + bvy * bvy > LIN_SLEEP_SQ) {
          b.m_sleepTime = 0; minSleep = 0;
        } else {
          b.m_sleepTime += f;
          if (b.m_sleepTime < minSleep) minSleep = b.m_sleepTime;
        }
      }
      if (minSleep >= TIME_TO_SLEEP && posSolved) {
        for (g = 0; g < nB; ++g) bodies[g].SetAwake(false);
      }
    }
  }

  var engineTOI = null, origSyncFix = null;
  function solveTOI(st) {                                  // b2World.SolveTOI: per-contact fast filter; falls back only on real TOI impact
    var first = this.m_contactManager.m_contactList, c, b;
    if (!this.m_stepComplete) return engineTOI.call(this, st);
    var toiIn = engineTOI.s_toi_input, toiOut = engineTOI.s_toi_output;
    for (c = first; c; c = c.m_next) {
      var a = c.m_fixtureA, d = c.m_fixtureB;
      if (!(c.m_flags & CF_ENABLED) || a.m_isSensor || d.m_isSensor) continue;
      var p = a.m_body, q = d.m_body;
      if (!(p.m_type !== 0 && (p.m_flags & BF_AWAKE)) && !(q.m_type !== 0 && (q.m_flags & BF_AWAKE))) continue;
      if (p.m_type === 2 && !(p.m_flags & BF_BULLET) && q.m_type === 2 && !(q.m_flags & BF_BULLET)) continue;
      if (cannotTouch(c)) continue;
      if (p.m_sweep.alpha0 !== 0 || q.m_sweep.alpha0 !== 0) return engineTOI.call(this, st);
      toiIn.proxyA.SetShape(a.m_shape, c.m_indexA);
      toiIn.proxyB.SetShape(d.m_shape, c.m_indexB);
      toiIn.sweepA.Copy(p.m_sweep);
      toiIn.sweepB.Copy(q.m_sweep);
      toiIn.tMax = 1;
      fastTOI(toiOut, toiIn);
      if (toiOut.state === TOI_TOUCHING && toiOut.t < TOI_LIMIT) return engineTOI.call(this, st);
    }
    var nIsland = ~BF_ISLAND, nToiIsland = ~(CF_TOI | CF_ISLAND);
    for (b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) { b.m_flags &= nIsland; b.m_sweep.alpha0 = 0; }
    for (c = first; c; c = c.m_next) { c.m_flags &= nToiIsland; c.m_toiCount = 0; c.m_toi = 1; }
  }

  function collide() {                                     // b2ContactManager.Collide
    var c = this.m_contactList, listener = this.m_contactListener, filter = this.m_contactFilter;
    var nFilter = ~CF_FILTER;
    while (c) {
      var A = c.m_fixtureA, D = c.m_fixtureB, p = A.m_body, q = D.m_body, next;
      if (c.m_flags & CF_FILTER) {
        if (q.ShouldCollide(p) === false || (filter && filter.ShouldCollide(A, D) === false)) {
          next = c.m_next; this.Destroy(c); c = next;
          continue;
        }
        c.m_flags &= nFilter;
      }
      if (((p.m_flags & BF_AWAKE) && p.m_type !== 0) || ((q.m_flags & BF_AWAKE) && q.m_type !== 0)) {
        var x = A.m_proxies[c.m_indexA].proxy.aabb, y = D.m_proxies[c.m_indexB].proxy.aabb;
        if (y.lowerBound.x - x.upperBound.x > 0 || y.lowerBound.y - x.upperBound.y > 0 ||
            x.lowerBound.x - y.upperBound.x > 0 || x.lowerBound.y - y.upperBound.y > 0) {
          next = c.m_next; this.Destroy(c); c = next;
          continue;
        }
        c.Update(listener);
      }
      c = c.m_next;
    }
  }

  var moving = [], pairs = [], nPairs = 0, stack = [], profile = null;

  function step(dt, velocityIterations, positionIterations) {             // b2World.Step
    var cm = this.m_contactManager;
    if (this.m_flags & WF_NEW_FIXTURE) { cm.FindNewContacts(); this.m_flags &= ~WF_NEW_FIXTURE; }
    this.m_flags |= WF_LOCKED;
    var st = STEP_OBJ;
    st.dt = dt; st.velocityIterations = velocityIterations; st.positionIterations = positionIterations;
    st.inv_dt = dt > 0 ? 1 / dt : 0; st.dtRatio = this.m_inv_dt0 * dt; st.warmStarting = this.m_warmStarting;
    cm.Collide();
    if (this.m_stepComplete && st.dt > 0) this.Solve(st);
    if (this.m_continuousPhysics && st.dt > 0) this.SolveTOI(st);
    if (st.dt > 0) this.m_inv_dt0 = st.inv_dt;
    if (this.m_flags & WF_CLEAR_FORCES) {
      for (var b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) {
        var f = b.m_force;
        f.x = 0; f.y = 0; b.m_torque = 0;
      }
    }
    this.m_flags &= ~WF_LOCKED;
  }

  function solve(st) {                                     // b2World.Solve
    var cm = this.m_contactManager;
    var island = BF_ISLAND, cIsland = CF_ISLAND, nIsland = ~island, nCIsland = ~cIsland;
    var i, n = 0, b, c, j, k, o;
    for (var ctl = this.m_controllerList; ctl; ctl = ctl.m_next) ctl.Step(st);
    var I = this.m_island;
    I.Initialize(this.m_bodyCount, cm.m_contactCount, this.m_jointCount, null, cm.m_contactListener);
    for (b = this.m_bodyList; b; b = b.m_next) if (b.m_type !== 0) { b.m_flags &= nIsland; moving[n++] = b; }
    for (c = cm.m_contactList; c; c = c.m_next) c.m_flags &= nCIsland;
    for (j = this.m_jointList; j; j = j.m_next) j.m_islandFlag = false;
    for (i = 0; i < n; i++) {
      var seed = moving[i], top = 0;
      if ((seed.m_flags & island) || !(seed.m_flags & BF_AWAKE) || !(seed.m_flags & BF_ACTIVE)) continue;
      I.Clear();
      stack[top++] = seed;
      seed.m_flags |= island;
      while (top > 0) {
        b = stack[--top];
        I.AddBody(b);
        if (!(b.m_flags & BF_AWAKE)) { b.m_flags |= BF_AWAKE; b.m_sleepTime = 0; }
        if (b.m_type === 0) continue;
        for (k = b.m_contactList; k; k = k.next) {
          c = k.contact;
          var fl = c.m_flags;
          if ((fl & cIsland) || !(fl & CF_ENABLED) || !(fl & CF_TOUCHING)) continue;
          if (c.m_fixtureA.m_isSensor || c.m_fixtureB.m_isSensor) continue;
          I.AddContact(c);
          c.m_flags |= cIsland;
          o = k.other;
          if (!(o.m_flags & island)) { stack[top++] = o; o.m_flags |= island; }
        }
        for (k = b.m_jointList; k; k = k.next) {
          if (k.joint.m_islandFlag === true) continue;
          o = k.other;
          if (!(o.m_flags & BF_ACTIVE)) continue;
          I.AddJoint(k.joint);
          k.joint.m_islandFlag = true;
          if (!(o.m_flags & island)) { stack[top++] = o; o.m_flags |= island; }
        }
      }
      I.Solve(profile, st, this.m_gravity, this.m_allowSleep);
      for (var r = 0; r < I.m_bodyCount; ++r) {
        b = I.m_bodies[r];
        if (b.m_type === 0) b.m_flags &= nIsland;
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
    for (i = 0; i < nPairs; i++) {
      var pa = pairs[i].a.userData, pb = pairs[i].b.userData;
      var fa = pa.fixture, fb = pb.fixture, ba = fa.m_body, bb = fb.m_body;
      if (ba === bb) continue;
      var ia = pa.childIndex, ib = pb.childIndex, dup = false;
      for (var k2 = bb.m_contactList; k2; k2 = k2.next) {
        if (k2.other === ba) {
          var kc = k2.contact, ca = kc.m_fixtureA, cb = kc.m_fixtureB, cia = kc.m_indexA, cib = kc.m_indexB;
          if ((ca === fa && cb === fb && cia === ia && cib === ib) ||
              (ca === fb && cb === fa && cia === ib && cib === ia)) { dup = true; break; }
        }
      }
      if (!dup) cm.AddPair(pa, pb);
    }
  }

  var fastTOI = null, quietTimerCtor = null, quietReset = function () { return this; }, quietMs = function () { return 0; };
  function shortcuts(lv) {                                 // puts them in force ONCE per rollout; returns the undo
    var B = window.box2d, toi = B.b2TimeOfImpact, Timer = B.b2Timer, proto = Timer.prototype;
    var reset = proto.Reset, ms = proto.GetMilliseconds;
    if (B.b2_linearSlop !== SLOP) throw new Error("[SemaRollout] unexpected b2_linearSlop");
    var BF = B.b2BodyFlag, CF = B.b2ContactFlag, WF = B.b2WorldFlag;
    BF_AWAKE = BF.e_awakeFlag; BF_ISLAND = BF.e_islandFlag; BF_BULLET = BF.e_bulletFlag; BF_ACTIVE = BF.e_activeFlag; BF_AUTOSLEEP = BF.e_autoSleepFlag;
    CF_ENABLED = CF.e_enabledFlag; CF_ISLAND = CF.e_islandFlag; CF_TOI = CF.e_toiFlag; CF_FILTER = CF.e_filterFlag; CF_TOUCHING = CF.e_touchingFlag;
    WF_NEW_FIXTURE = WF.e_newFixture; WF_LOCKED = WF.e_locked; WF_CLEAR_FORCES = WF.e_clearForces;
    TOI_TOUCHING = B.b2TOIOutputState.e_touching;
    TOI_LIMIT = 1 - 10 * B.b2_epsilon;
    TEST_OVERLAP_SHAPE = B.b2TestOverlapShape;
    MAX_TRANS = B.b2_maxTranslation; MAX_TRANS_SQ = B.b2_maxTranslationSquared;
    MAX_ROT = B.b2_maxRotation; MAX_ROT_SQ = B.b2_maxRotationSquared;
    LIN_SLEEP_SQ = B.b2_linearSleepTolerance * B.b2_linearSleepTolerance;
    ANG_SLEEP_SQ = B.b2_angularSleepTolerance * B.b2_angularSleepTolerance;
    TIME_TO_SLEEP = B.b2_timeToSleep; MAX_FLOAT = B.b2_maxFloat;
    ISLAND_SOLVER_DATA = B.b2Island.s_solverData; ISLAND_CS_DEF = B.b2Island.s_contactSolverDef; ISLAND_CS = B.b2Island.s_contactSolver;
    HAS_PRESOLVE = lv ? lv.hasPreSolve : true;
    HAS_POSTSOLVE = lv ? lv.hasPostSolve : true;
    if (!profile) profile = new B.b2Profile();
    if (!fastTOI) {
      var SEPARATED = B.b2TOIOutputState.e_separated;
      fastTOI = function (out, input) {
        if (neverTouch(input)) { out.state = SEPARATED; out.t = input.tMax; } else toi(out, input);
      };
      for (var k in toi) fastTOI[k] = toi[k];              // its scratch objects
    }
    if (!quietTimerCtor) {
      quietTimerCtor = function () {};
      quietTimerCtor.prototype = proto;
    }
    B.b2Timer = quietTimerCtor; B.b2TimeOfImpact = fastTOI;
    var W = B.b2World.prototype, P = B.b2BroadPhase.prototype, M = B.b2ContactManager.prototype;
    var BD = B.b2Body.prototype, CT = B.b2Contact.prototype, CS = B.b2CircleShape.prototype, IS = B.b2Island.prototype;
    var was = [W.Step, W.Solve, P.UpdatePairs, W.SolveTOI, M.Collide, BD.SynchronizeFixtures, CT.Update, CS.SetupDistanceProxy, IS.Solve];
    if (was[0].s_step) { step.s_step = was[0].s_step; STEP_OBJ = was[0].s_step; }
    else STEP_OBJ = step.s_step;
    engineTOI = was[3];
    for (var s in engineTOI) solveTOI[s] = engineTOI[s];   // the engine finds its scratch objects through the prototype
    origSyncFix = was[5];
    if (origSyncFix.s_xf1) syncFixtures.s_xf1 = origSyncFix.s_xf1;
    W.Step = step; W.Solve = solve; P.UpdatePairs = updatePairs; W.SolveTOI = solveTOI; M.Collide = collide;
    BD.SynchronizeFixtures = syncFixtures; CT.Update = contactUpdate; CS.SetupDistanceProxy = circleSetupProxy; IS.Solve = islandSolve;
    proto.Reset = quietReset;
    proto.GetMilliseconds = quietMs;
    return function () {
      W.Step = was[0]; W.Solve = was[1]; P.UpdatePairs = was[2]; W.SolveTOI = was[3]; M.Collide = was[4];
      BD.SynchronizeFixtures = was[5]; CT.Update = was[6]; CS.SetupDistanceProxy = was[7]; IS.Solve = was[8];
      B.b2Timer = Timer; B.b2TimeOfImpact = toi; proto.Reset = reset; proto.GetMilliseconds = ms;
    };
  }

  // V8 keeps an object with this many properties as a hash table; as the prototype of something it is laid out like any
  // other object, and the engine reads box2d.<name> hundreds of times per frame. No property changes.
  var laidOut = false;
  function layOut(o) {
    if (laidOut) return;
    laidOut = true;
    function F() {}
    F.prototype = o;
    var x = new F();
    for (var i = 0; i < 50; i++) x.__none;
  }

  function silent() {}

  function makeFrame(g, lv) {
    var t = g.time, box = g.physics.box2d, world = box.world, order = lv.order, n = order.length, loop = g.raf._onLoop, clock = window.__semaClock;
    function logic(vt) {                                   // Phaser.Game.update + updateLogic, the parts that matter
      t.update(Math.floor(vt));
      var unit = 1e3 * t.slowMotion / t.desiredFps;
      g._deltaTime += Math.max(Math.min(3 * unit, t.elapsed), 0);
      if (g._deltaTime >= unit) {
        g._deltaTime -= unit;
        g._lastCount = 1;
        box.preUpdate();
        for (var i = 0; i < n; i++) order[i].update();
        if (!box.paused) {
          var dt = t.elapsed / 1e3;
          world.Step(dt < 0.04 ? dt : 0.04, box.velocityIterations, box.positionIterations);
        }
      } else g._lastCount = 0;
    }
    return function () {
      if (g._paused || g._kickstart || !g.forceSingleUpdate || g.state._pendingState || !clock.frameWith(loop, logic)) {
        var st = lv.s;
        throw new Error("[SemaRollout] the game is not in its normal loop: " + JSON.stringify({ paused: g._paused, kickstart: g._kickstart,
          single: g.forceSingleUpdate, pending: g.state._pendingState, raf: clock.getState().rafQ.length, ended: st.ended,
          up: [st.door1.isUp, st.door2.isUp], dying: [st.pers1.dying, st.pers2.dying] }));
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
    return s.ended ? "success" : null;                     // ended is set in the frame in which both doors are up; a door may sink again within that same frame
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
  function chooseMaskedRange(y, offset, count, maskBits, greedy, rand, out) {
    // Masked categorical over legal primitives only (zero probability on illegal bits; exact masked log_softmax).
    var best = 0, bestVal = -Infinity, i, sum = 0;
    for (i = 0; i < count; i++) {
      if ((maskBits & (1 << i)) && y[offset + i] > bestVal) { bestVal = y[offset + i]; best = i; }
    }
    for (i = 0; i < count; i++) {
      if (maskBits & (1 << i)) sum += probs[i] = Math.exp(y[offset + i] - bestVal);
      else probs[i] = 0;
    }
    var chosen = best;
    if (!greedy) {
      var u = rand() * sum, acc = 0;
      for (i = 0; i < count; i++) {
        if (!(maskBits & (1 << i))) continue;
        chosen = i;
        acc += probs[i];
        if (u < acc) break;
      }
    }
    out[0] = chosen;
    out[1] = (y[offset + chosen] - bestVal) - Math.log(sum);
  }
  function choose(y, greedy, rand, out) { chooseRange(y, 0, N_ACT, greedy, rand, out); }
  function chooseMixed(y, eps, rand, out) {                // (1 - eps) * policy + eps * uniform; out[1] is the log prob of the mixture
    choose(y, false, rand, out);
    if (rand() < eps) out[0] = Math.floor(rand() * N_ACT);
    for (var i = 0, sum = 0; i < N_ACT; i++) sum += probs[i];
    out[1] = Math.log((1 - eps) * probs[out[0]] / sum + eps / N_ACT);
  }

  function chooseActionOnly(y, greedy, rand) {             // bit-exact action selection without logp when !record
    var best = 0, i, sum = 0, bVal = y[0];
    for (i = 1; i < N_ACT; i++) if (y[i] > bVal) { bVal = y[i]; best = i; }
    if (greedy) return best;
    for (i = 0; i < N_ACT; i++) sum += probs[i] = Math.exp(y[i] - bVal);
    var u = rand() * sum;
    for (i = 0; i < N_ACT - 1 && (u -= probs[i]) >= 0; i++);
    return i;
  }

  // Dedicated zero-branch v1 fast path: hoisted shortcuts/silence/frame, WASM batch=2 forward2, zero per-step allocs.
  function runV1(s, lv, snaps, start, n, cfg, eps, maxSteps, minSteps) {
    var done = [], total = 0, frames = 0, pick = [0, 0], NS = STATE_FIELDS.length;
    var actions = new Uint8Array(maxSteps * 2), logp = new Float32Array(maxSteps * 2), states = new Float32Array(maxSteps * NS);
    var wantObs = !!cfg.obs, obs = wantObs ? new Float32Array(maxSteps * 2 * OBS_DIM) : null;
    var scratch0 = n ? n.x : new Float32Array(OBS_DIM), scratch1 = n ? n.x1 : new Float32Array(OBS_DIM);
    scratch0.fill(0); scratch1.fill(0);
    var frame = lv.frame, pers1 = s.pers1, pers2 = s.pers2, b1 = pers1.body.data, b2 = pers2.body.data;
    var cur1 = pers1.cursors, cur2 = pers2.cursors, d0 = lv.doors[0], d1 = lv.doors[1];
    var devObjs = lv.devObjs, nDev = devObjs.length, was = lv.was;
    var qSounds = lv.quietSounds, qP0 = lv.quietParts0, qP1 = lv.quietParts1;
    var onFrame = cfg.onFrame || null, greedy = !!cfg.greedy, keepAll = !!cfg.keepAll, fromCfg = !!cfg.from;
    var invMax = 1 / maxSteps;
    for (var e = 0; e < eps.length || total < minSteps; e++) {
      var ep = eps[e % eps.length], seed = (ep.seed | 0) + Math.imul(Math.floor(e / eps.length), 7919), rand = rng(seed);
      if (e > 0 || fromCfg) {
        snaps.restore(start);
        s.sounds = qSounds; pers1.bodyParts = qP0; pers2.bodyParts = qP1;
      }
      var record = e < eps.length || keepAll, outcome = null, endFrame = null, events = record ? [] : null, T = 0;
      if (record) for (var di = 0; di < nDev; di++) was[di] = +devObjs[di].state || 0;
      var forced = ep.actions || null, limit = forced ? Math.min(maxSteps, forced.length) : maxSteps;
      for (; T < limit && !outcome; T++) {
        var a0, a1;
        if (forced) {
          if (wantObs) {
            var leftF = 1 - T * invMax;
            observe(scratch0, lv, 0, leftF, true); observe(scratch1, lv, 1, leftF, true);
            obs.set(scratch0, (T * 2) * OBS_DIM); obs.set(scratch1, (T * 2 + 1) * OBS_DIM);
          }
          a0 = forced[T][0]; a1 = forced[T][1];
          if (record) { actions[T * 2] = a0; actions[T * 2 + 1] = a1; logp[T * 2] = 0; logp[T * 2 + 1] = 0; }
        } else if (n) {
          var leftN = 1 - T * invMax;
          observe(scratch0, lv, 0, leftN, true);
          observe(scratch1, lv, 1, leftN, true);
          if (wantObs) { obs.set(scratch0, (T * 2) * OBS_DIM); obs.set(scratch1, (T * 2 + 1) * OBS_DIM); }
          forward2(n);
          if (record) {
            choose(n.y, greedy, rand, pick); a0 = pick[0]; actions[T * 2] = a0; logp[T * 2] = pick[1];
            choose(n.yb, greedy, rand, pick); a1 = pick[0]; actions[T * 2 + 1] = a1; logp[T * 2 + 1] = pick[1];
          } else {
            a0 = chooseActionOnly(n.y, greedy, rand);
            a1 = chooseActionOnly(n.yb, greedy, rand);
          }
        } else {
          if (wantObs) {
            var leftR = 1 - T * invMax;
            observe(scratch0, lv, 0, leftR, true); observe(scratch1, lv, 1, leftR, true);
            obs.set(scratch0, (T * 2) * OBS_DIM); obs.set(scratch1, (T * 2 + 1) * OBS_DIM);
          }
          a0 = Math.floor(rand() * N_ACT); a1 = Math.floor(rand() * N_ACT);
          if (record) {
            actions[T * 2] = a0; actions[T * 2 + 1] = a1;
            logp[T * 2] = -Math.log(N_ACT); logp[T * 2 + 1] = -Math.log(N_ACT);
          }
        }
        var ka = ACTIONS[a0], kb = ACTIONS[a1];
        for (var f = 0; f < 12; f++) {
          if ((f & 1) === 0) {
            var sl = f >> 1, ba = ka[sl], bb = kb[sl];
            cur1.up.isDown = (ba & U) !== 0; cur1.left.isDown = (ba & L) !== 0; cur1.right.isDown = (ba & R) !== 0;
            cur2.up.isDown = (bb & U) !== 0; cur2.left.isDown = (bb & L) !== 0; cur2.right.isDown = (bb & R) !== 0;
          }
          frame();
          if (onFrame) onFrame(T, f);
          if (record) {
            for (var d = 0; d < nDev; d++) {
              var stNow = +devObjs[d].state || 0;
              if (stNow !== was[d]) events.push([T, f, d, was[d] = stNow]);
            }
          }
          if (!outcome) {
            if (pers1.dying || pers2.dying) { outcome = "death"; endFrame = f; }
            else if (s.ended) { outcome = "success"; endFrame = f; }
          }
        }
        sync(lv);
        if (record) {
          var k = T * NS;
          states[k] = -b1.m_xf.p.x * TILE; states[k + 1] = -b1.m_xf.p.y * TILE;
          states[k + 2] = -b1.m_linearVelocity.x; states[k + 3] = -b1.m_linearVelocity.y;
          states[k + 4] = -b2.m_xf.p.x * TILE; states[k + 5] = -b2.m_xf.p.y * TILE;
          states[k + 6] = -b2.m_linearVelocity.x; states[k + 7] = -b2.m_linearVelocity.y;
          states[k + 8] = doorProg(d0); states[k + 9] = doorProg(d1);
        }
      }
      total += T; frames += T * 12;
      if (record) {
        var rec = { seed: seed, outcome: outcome || "timeout", steps: T, endFrame: endFrame, actions: base64(actions.subarray(0, T * 2)),
                    logp: base64(logp.subarray(0, T * 2)), states: base64(states.subarray(0, T * NS)), events: events };
        if (wantObs) rec.obs = base64(obs.subarray(0, T * 2 * OBS_DIM));
        done.push(rec);
      }
    }
    return { v: 1, obsVersion: OBS_VERSION, steps: total, frames: frames, played: e, episodes: done };
  }

  // v2 / comm / Mech I & II rollout path: hoisted shortcuts/silence/frame, WASM batch=2 forward2, zero per-step allocs.
  function runV2(s, lv, snaps, start, n, cfg, eps, maxSteps, minSteps, obsVer, curObsDim, commMode, trackComm, dagNodes) {
    var strictV3 = cfg.protocol === "strict-v3" || cfg.protocol === "strict-v3.2";
    var cutComm = !!cfg.cut, report = !!cfg.report, nComm = report ? N_COMM + 1 : N_COMM;
    var done = [], total = 0, frames = 0, pick = [0, 0], cPick = [0, 0], NS = STATE_FIELDS.length;
    var actions = new Uint8Array(maxSteps * 2), logp = new Float32Array(maxSteps * 2), states = new Float32Array(maxSteps * NS);
    var commActions = trackComm ? new Uint8Array(maxSteps * 2) : null;
    var commLogp = trackComm ? new Float32Array(maxSteps * 2) : null;
    var commMask = strictV3 ? new Uint8Array(maxSteps * 2) : null;
    var wantObs = !!cfg.obs, obs = wantObs ? new Float32Array(maxSteps * 2 * curObsDim) : null;
    var scratch0 = n ? n.x : new Float32Array(curObsDim), scratch1 = n ? n.x1 : new Float32Array(curObsDim);
    var travel = cfg.travel ? new Float32Array(maxSteps * lv.devObjs.length) : null;     // for the centralized critic only
    scratch0.fill(0); scratch1.fill(0);
    var frame = lv.frame, pers1 = s.pers1, pers2 = s.pers2, b1 = pers1.body.data, b2 = pers2.body.data;
    var cur1 = pers1.cursors, cur2 = pers2.cursors, d0 = lv.doors[0], d1 = lv.doors[1];
    var devObjs = lv.devObjs, nDev = devObjs.length, was = lv.was;
    var qSounds = lv.quietSounds, qP0 = lv.quietParts0, qP1 = lv.quietParts1;
    var onFrame = cfg.onFrame || null, greedy = !!cfg.greedy, keepAll = !!cfg.keepAll, fromCfg = !!cfg.from;
    for (var e = 0; e < eps.length || total < minSteps; e++) {
      var ep = eps[e % eps.length], seed = (ep.seed | 0) + Math.imul(Math.floor(e / eps.length), 7919), rand = rng(seed);
      var commRand = strictV3 ? rng(seed ^ 0x51a7c309) : rand;
      var conflict = ep.conflict || cfg.conflict || null;
      var t0 = ep.t0 | 0;                                  // decision steps already played before the start state
      if (e > 0 || fromCfg || ep.from) {
        var epStart = ep.from ? snaps.get(ep.from) : start;
        if (!epStart) throw new Error("[SemaRollout] unknown snapshot " + ep.from);
        snaps.restore(epStart);
        s.sounds = qSounds; pers1.bodyParts = qP0; pers2.bodyParts = qP1;
      }
      if (conflict || ep.jitter) applyConflictStart(lv, conflict, ep.jitter);
      if (n && n.gru) { n.s0.fill(0); n.s1.fill(0); }
      var q = trackComm ? makeTaskQueue() : null;
      if (q && strictV3) { q.rules = cfg.rules || null; q.expired = []; }
      if (q && report) { q.report = true; q.said = [{}, {}]; q.heard = [null, null]; }
      var delayFb = conflict ? (conflict.private_delay_fb || 0) : 0;
      var delayWg = conflict ? (conflict.private_delay_wg || 0) : 0;
      var fogR = (conflict && (conflict.fog_enabled || conflict.mask_remote_partner_signals))
        ? (conflict.fog_radius_px || (conflict.fog_radius_tiles || 6) * TILE) : 0;
      var record = e < eps.length || keepAll, outcome = null, endFrame = null, events = record ? [] : null, T = 0;
      if (record) for (var di = 0; di < nDev; di++) was[di] = +devObjs[di].state || 0;
      var dev0 = record && travel ? Array.from(was) : null;
      var forced = ep.actions || null, forcedComm = ep.commActions || null;
      var limit = Math.min(maxSteps - t0, forced ? forced.length : maxSteps, ep.maxLen || maxSteps);
      // An episode that starts on the way (from) can say what each character has seen and heard by then: known =
      // {memory: [{on, recv, turns, was}, {on, recv, turns, was}], heard: [[comm id, steps ago] or null, ...]}. rec.memory is such a memory.
      var known = ep.known || {}, mem0 = { on: {}, recv: {}, turns: {}, was: {} }, mem1 = { on: {}, recv: {}, turns: {}, was: {} };
      if (known.memory) [mem0, mem1].forEach(function (m, i) {
        Object.assign(m.on, known.memory[i].on); Object.assign(m.recv, known.memory[i].recv);
        m.turns = JSON.parse(JSON.stringify(known.memory[i].turns)); m.was = JSON.parse(JSON.stringify(known.memory[i].was));
      });
      if (obsVer === 2 && dagNodes && conflict && (conflict.fog_enabled || conflict.mask_remote_partner_signals)) {
        if (t0 > 0 && !known.memory) throw new Error("[SemaRollout] an episode under a mask that starts on the way needs known.memory");
        if (t0 === 0) triggerStarts(lv, true);             // only compares, what the characters are told comes from the table
      }
      if (known.heard && q && commMode) known.heard.forEach(function (h, i) {
        if (h) q.lastRecv[i] = { commId: h[0], step: t0 - h[1], group: null, tx: 0, ty: 0 };
      });
      var seen = ep.stall ? {} : null, lastNew = 0;
      for (; T < limit && !outcome; T++) {
        if (seen) {
          for (var sr = 0; sr < 2; sr++) {
            var sp = (sr === 0 ? b1 : b2).m_xf.p, cell = sr + ":" + Math.floor(sp.x * TILE / 64) + ":" + Math.floor(sp.y * TILE / 64);
            if (!seen[cell]) { seen[cell] = true; lastNew = T; }
          }
          if (T - lastNew > ep.stall) break;
        }
        if (conflict && conflict.diag && conflict.diag.flip_at === T + t0) window.__semaInvertGroups(lv.s, conflict.diag.flip_groups);   // diagnosis only
        if (q && commMode) (strictV3 ? strictV3Deliver : queueDeliver)(q, T + t0);
        if (n || wantObs || strictV3) {
          if (obsVer === 2) {
            observeV2(scratch0, lv, 0, T + t0, maxSteps, q, conflict, commMode, dagNodes, mem0);
            observeV2(scratch1, lv, 1, T + t0, maxSteps, q, conflict, commMode, dagNodes, mem1);
            if (report) { withReport(scratch0, lv, q, 0, T + t0, commMode); withReport(scratch1, lv, q, 1, T + t0, commMode); }
          } else {
            observe(scratch0, lv, 0, 1 - (T + t0) / maxSteps, true);
            observe(scratch1, lv, 1, 1 - (T + t0) / maxSteps, true);
          }
          if (wantObs) { obs.set(scratch0, (T * 2) * curObsDim); obs.set(scratch1, (T * 2 + 1) * curObsDim); }
        }
        if (n) forward2(n);
        var a0, a1;
        for (var role = 0; role < 2; role++) {
          var yOut = n ? (role === 0 ? n.y : n.yb) : null;
          if (yOut && ep.explore && T < ep.explore[0]) chooseMixed(yOut, ep.explore[1], rand, pick);
          else if (yOut) choose(yOut, greedy, rand, pick);
          else { pick[0] = Math.floor(rand() * N_ACT); pick[1] = -Math.log(N_ACT); }
          if (forced) { pick[0] = forced[T][role]; pick[1] = 0; }
          if (ep.pause && role === ep.pause[0] && T >= ep.pause[1] && T < ep.pause[1] + ep.pause[2]) {
            // Exploration in one piece: stand still, or go one way, for a while. The log-probability is the policy's own for it.
            pick[0] = ep.pause[3] || 0;
            if (yOut) {
              var top = -Infinity, sum = 0;
              for (var pa = 0; pa < N_ACT; pa++) top = Math.max(top, yOut[pa]);
              for (pa = 0; pa < N_ACT; pa++) sum += Math.exp(yOut[pa] - top);
              pick[1] = yOut[pick[0]] - top - Math.log(sum);
            }
          }
          if (role === 0) a0 = pick[0]; else a1 = pick[0];
          if (record) { actions[T * 2 + role] = pick[0]; logp[T * 2 + role] = pick[1]; }
          if (trackComm) {
            if (strictV3) {
              var legal = strictV3Legal(lv, role, role === 0 ? scratch0 : scratch1, q, conflict, dagNodes, T + t0, commMode);
              if (record) commMask[T * 2 + role] = legal.mask;
              if (!commMode) { cPick[0] = 0; cPick[1] = 0; }
              else if (forcedComm) {
                var fc = forcedComm[T][role];
                cPick[0] = (legal.mask & (1 << fc)) ? fc : 0;
                cPick[1] = 0;
              } else if (yOut) {
                chooseMaskedRange(yOut, N_ACT, nComm, legal.mask, greedy, commRand, cPick);
              } else {
                cPick[0] = 0; cPick[1] = 0;
              }
              if (record) { commActions[T * 2 + role] = cPick[0]; commLogp[T * 2 + role] = cPick[1]; }
              if (commMode && cPick[0] > 0) strictV3Send(q, role, cPick[0], legal, T + t0, cutComm);
            } else {
              if (!commMode) { cPick[0] = 0; cPick[1] = 0; }
              else if (forcedComm) { cPick[0] = forcedComm[T][role]; cPick[1] = 0; }
              else if (yOut) chooseRange(yOut, N_ACT, N_COMM, greedy, rand, cPick);
              else { cPick[0] = 0; cPick[1] = 0; }
              if (record) { commActions[T * 2 + role] = cPick[0]; commLogp[T * 2 + role] = cPick[1]; }
              if (commMode && cPick[0] > 0 && !cutComm) {
                var tgt = (cPick[0] === 1 || cPick[0] === 2) ? nearestGroupTarget(lv, role, fogR) : { group: null, tx: 0, ty: 0 };
                queueSend(q, role, cPick[0], T + t0, tgt.group, tgt.tx, tgt.ty);
              }
            }
          }
        }
        var ka = ACTIONS[T + t0 < delayFb ? 0 : a0], kb = ACTIONS[T + t0 < delayWg ? 0 : a1];
        for (var f = 0; f < 12; f++) {
          if ((f & 1) === 0) {
            var sl = f >> 1, ba = ka[sl], bb = kb[sl];
            cur1.up.isDown = (ba & U) !== 0; cur1.left.isDown = (ba & L) !== 0; cur1.right.isDown = (ba & R) !== 0;
            cur2.up.isDown = (bb & U) !== 0; cur2.left.isDown = (bb & L) !== 0; cur2.right.isDown = (bb & R) !== 0;
          }
          frame();
          if (onFrame) onFrame(T, f);
          if (record) {
            for (var d = 0; d < nDev; d++) {
              var stNow = +devObjs[d].state || 0;
              if (stNow !== was[d]) events.push([T, f, d, was[d] = stNow]);
            }
          }
          if (!outcome) {
            if (pers1.dying || pers2.dying) { outcome = "death"; endFrame = f; }
            else if (s.ended) { outcome = "success"; endFrame = f; }
          }
        }
        sync(lv);
        if (record) {
          var k = T * NS;
          states[k] = -b1.m_xf.p.x * TILE; states[k + 1] = -b1.m_xf.p.y * TILE;
          states[k + 2] = -b1.m_linearVelocity.x; states[k + 3] = -b1.m_linearVelocity.y;
          states[k + 4] = -b2.m_xf.p.x * TILE; states[k + 5] = -b2.m_xf.p.y * TILE;
          states[k + 6] = -b2.m_linearVelocity.x; states[k + 7] = -b2.m_linearVelocity.y;
          states[k + 8] = doorProg(d0); states[k + 9] = doorProg(d1);
          if (travel) for (var dt = 0; dt < nDev; dt++) {
            var dd = lv.devices[dt];
            travel[T * nDev + dt] = dd.travelKind === 1 ? (dd.p2.m_xf.p.y - dd.p1.m_xf.p.y) * TILE / 928
              : dd.travelKind === 2 ? dd.joint.GetJointTranslation() / 5 : +dd.o.state || 0;
          }
        }
      }
      total += T; frames += T * 12;
      if (record) {
        var rec = { seed: seed, outcome: outcome || "timeout", steps: T, endFrame: endFrame, actions: base64(actions.subarray(0, T * 2)),
                    logp: base64(logp.subarray(0, T * 2)), states: base64(states.subarray(0, T * NS)), events: events };
        if (travel) { rec.t0 = t0; rec.dev0 = dev0; rec.travel = base64(travel.subarray(0, T * nDev)); }
        if (wantObs) rec.obs = base64(obs.subarray(0, T * 2 * curObsDim));
        if (trackComm) {
          rec.commActions = base64(commActions.subarray(0, T * 2));
          rec.commLogp = base64(commLogp.subarray(0, T * 2));
          if (strictV3) rec.commMask = base64(commMask.subarray(0, T * 2));
          rec.messages = q.messages;
          if (q.rules) rec.expired = q.expired;            // [step, who asked, comm id, group, task], not a message
        }
        if (obsVer === 2) rec.memory = [mem0, mem1];
        done.push(rec);
      }
    }
    return { v: 1, obsVersion: obsVer, steps: total, frames: frames, played: e, episodes: done };
  }

  function rollout(weights, cfg) {
    var g = gameRef(), snaps = window.__semaSnapshot, s = g && g.state.getCurrentState();
    if (!s || !s.pers1 || !window.__semaClock) throw new Error("[SemaRollout] no level with a fixed clock");
    cfg = cfg || {};
    if (cfg.protocol && PROTOCOLS.indexOf(cfg.protocol) < 0) throw new Error("[SemaRollout] unknown protocol " + cfg.protocol);
    if ((cfg.protocol === "strict-v3.2") !== !!cfg.rules) throw new Error("[SemaRollout] strict-v3.2, and only it, needs cfg.rules (strict_v3.kernel_config)");
    var maxSteps = cfg.maxSteps || 300, eps = cfg.episodes || [{ seed: 0 }], minSteps = cfg.minSteps || 0;
    layOut(window.box2d);
    var n = weights ? loadNet(weights) : null, lv = prepare(g, s);
    var obsVer = cfg.obsVersion || (n && n.inDim === OBS_DIM_V2 ? 2 : OBS_VERSION);
    var curObsDim = cfg.report ? OBS_DIM_R : obsVer === 2 ? OBS_DIM_V2 : OBS_DIM;
    if (cfg.report && (obsVer !== 2 || (cfg.comm !== false && cfg.protocol !== "strict-v3.2"))) throw new Error("[SemaRollout] report needs obsVersion 2 and strict-v3.2");
    if (cfg.report && lv.groupIds.length > REPORT_SLOTS) throw new Error("[SemaRollout] more than " + REPORT_SLOTS + " groups");
    if (n && n.inDim !== curObsDim) throw new Error("[SemaRollout] weights inDim " + n.inDim + " != obsDim " + curObsDim);
    var commMode = cfg.comm !== undefined ? !!cfg.comm : (obsVer === 2);
    var trackComm = obsVer === 2 || cfg.comm !== undefined || cfg.protocol === "strict-v3";
    var dagNodes = cfg.dagNodes || null;
    // Capture start snapshot BEFORE binding quiet stubs so originals are preserved inside start
    var start = cfg.from ? snaps.get(cfg.from) : snaps.capture();
    if (!start) throw new Error("[SemaRollout] unknown snapshot " + cfg.from);
    var hasEpSpecial = false;
    for (var ei = 0; ei < eps.length; ei++) {
      if (eps[ei].conflict || eps[ei].jitter || eps[ei].commActions || eps[ei].from || eps[ei].t0 || eps[ei].maxLen || eps[ei].explore) { hasEpSpecial = true; break; }
    }
    var realSounds = s.sounds, realParts0 = s.pers1.bodyParts, realParts1 = s.pers2.bodyParts, realLog = console.log;
    var normal = shortcuts(lv);
    console.log = silent;
    s.sounds = lv.quietSounds; s.pers1.bodyParts = lv.quietParts0; s.pers2.bodyParts = lv.quietParts1;
    try {
      if (obsVer === 1 && !trackComm && !cfg.conflict && !hasEpSpecial) {
        return runV1(s, lv, snaps, start, n, cfg, eps, maxSteps, minSteps);
      }
      return runV2(s, lv, snaps, start, n, cfg, eps, maxSteps, minSteps, obsVer, curObsDim, commMode, trackComm, dagNodes);
    } finally {
      normal();
      console.log = realLog;
      s.sounds = realSounds; s.pers1.bodyParts = realParts0; s.pers2.bodyParts = realParts1;
      if (!cfg.keepEnd) snaps.restore(start);
    }
  }

  window.__semaBatchRollout = rollout;
  window.__semaBatchRollout.spec = { obsVersion: OBS_VERSION, obsDim: OBS_DIM, obsDimV2: OBS_DIM_V2, hidden: HIDDEN, out: OUT,
                                     nActions: N_ACT, nComm: N_COMM, commPrimitives: COMM_PRIMITIVES,
                                     protocols: PROTOCOLS,
                                     weights: N_WEIGHTS, weightsV2: N_WEIGHTS_V2, weightsGru: N_WEIGHTS_GRU,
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
              opts.queue || null, opts.conflict || null, opts.comm !== false, opts.dagNodes || null, opts.memory || null);   // memory is updated
    return Array.from(x);
  };
  window.__semaBatchRollout.sawTriggers = sawTriggers;                    // for the test that compares it with teacher_obs.py
  window.__semaBatchRollout.cannotTouch = cannotTouch;
  window.__semaBatchRollout.neverTouch = neverTouch;                    // for the test that compares it with the engine
  window.__semaBatchRollout.forward = function (weights, x) {           // one observation -> 16 outputs (supports v1 & v2)
    var n = loadNet(weights);
    n.x.set(toFloats(x));
    return Array.from(forward(n));
  };
  window.__semaBatchRollout.forward2 = function (weights, x0, x1) {     // batch=2 bit-exact forward (supports v1 & v2)
    var n = loadNet(weights);
    n.x.set(toFloats(x0));
    n.x1.set(toFloats(x1));
    forward2(n);
    return [Array.from(n.y), Array.from(n.yb)];
  };
})();
