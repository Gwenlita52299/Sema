// SEMA v3.1 Stage 0 snapshot & restore kernel (docs/ARCHITECTURE_V3.md 3.1 item 2).
//
// A snapshot is a memento of the live level: every mutable JS object reachable from the level (Box2D world with
// bodies, fixtures, joints and their accumulated impulses / motors / limits, contact list, broad-phase tree and move
// buffer; characters; devices; doors; diamonds; sprites, animations, tweens; Phaser clock and timers; pressed keys)
// is recorded with all its own properties and written back into the SAME objects. So nothing has to be listed by
// hand, contact and joint order, sleeping bodies, and bodies created or destroyed since the snapshot come back as
// they were, and pending timer callbacks keep pointing at the right objects. The virtual clock with its timer queue
// and Math.random are saved with it.
//
// Not included: images, sounds and WebGL objects (kept by reference), Box2D's pools and per-step scratch memory (their
// contents are rewritten before use), and page scripts' own closures: page_recorder.js's event list, and gameAPI's
// "level finished" latch, which restore() masks while the restored game is not finished.
// A snapshot only fits the page and the level start it was taken in. To move a state to another page, reload with the
// same seed and replay the actions: with fixed_clock.js that is exact.
//
// window.__semaSnapshot:
//   capture() -> snap; restore(snap)            in-page objects
//   compare(snap, limit) -> [difference, ...]   what differs now from snap, as "path: now | snap" ([] = identical)
//   physics() -> {names, values}                all bodies, joints, characters, doors, devices as plain numbers
//   save(key) / load(key) / drop(key)           named snapshots
//   pushRing(maxLen) / restoreRing(stepsAgo) / clearRing() / ringSize()    ring buffer (DAgger rewind)
//   held(snap) -> {fb, wg}                      keys down in the snapshot, "W A" style; the caller's own key state
//                                               (Playwright's keyboard) has to be brought in line with it
//   diffChars(snap) -> largest character offset in px
(function () {
  "use strict";
  var hasOwn = Object.prototype.hasOwnProperty;

  function gameRef() {
    if (window.__fbwg_game) return window.__fbwg_game;
    var P = window.Phaser;
    return (P && Array.isArray(P.GAMES) && P.GAMES.length && P.GAMES[0]) || null;
  }

  function live() {
    var g = gameRef();
    var s = g && g.state && g.state.getCurrentState ? g.state.getCurrentState() : null;
    if (!g || !s || !s.pers1 || !g.physics || !g.physics.box2d || !g.physics.box2d.world) {
      throw new Error("[SemaSnapshot] no active level/world");
    }
    return { g: g, s: s, box: g.physics.box2d, world: g.physics.box2d.world };
  }

  // ---------------------------------------------------------------- what is not followed

  var OPAQUE = null;                                      // classes kept by reference
  function opaqueClasses() {
    var P = window.Phaser, X = window.PIXI, B = window.box2d;
    return [P.Game, P.Cache, P.SoundManager, P.Sound, P.AudioSprite, P.Loader, P.StateManager, P.ScaleManager, P.FrameData, P.Frame,
            P.AnimationParser, P.BitmapData, P.Input, P.Pointer, P.Particles, P.Physics, P.GameObjectFactory,
            P.GameObjectCreator, P.Tile, P.Tilemap, P.TilemapLayer, P.Tileset, P.Net, P.Device, P.Plugin, P.PluginManager,
            P.RequestAnimationFrame, P.Filter, X.Texture, X.BaseTexture, X.RenderTexture, X.WebGLRenderer,
            X.CanvasRenderer, X.AbstractFilter, X.CanvasBuffer, X.GraphicsData, B.b2Shape, B.b2BodyDef, B.b2Draw, B.b2Island,
            B.b2ContactFilter, window.Node, window.Event, window.AudioNode, window.AudioContext, window.Promise]
      .filter(function (c) { return typeof c === "function"; });
  }

  // Values under these keys are kept by reference too: static map data, scratch memory, DOM / library handles.
  var SKIP = { mapData: 1, levelData: 1, sounds: 1, ground: 1, s_stack: 1, m_island: 1, m_debugDraw: 1, m_oldManifold: 1,
               cache: 1, options: 1, _outputFrames: 1, _frames: 1, _frameData: 1, currentFrame: 1, _cachedSprite: 1, filters: 1,
               _filters: 1, hitArea: 1, saveSettings: 1, loadSettings: 1, pauseMenu: 1, _data: 1, font: 1,
               // derived from positions; restore() lets the stage compute them again
               _bounds: 1, _currentBounds: 1, worldTransform: 1, worldPosition: 1, worldScale: 1, worldAlpha: 1, previousPosition: 1 };
  // callback tables of a body are filled when the level is built and only ever replaced as a whole
  ["body", "fixture", "category"].forEach(function (a) {
    ["Contact", "Presolve", "Postsolve"].forEach(function (b) {
      SKIP["_" + a + b + "Callbacks"] = SKIP["_" + a + b + "CallbackContext"] = 1;
    });
  });

  function isOpaque(v) {
    for (var i = 0; i < OPAQUE.length; i++) if (v instanceof OPAQUE[i]) return true;
    return v === window || ArrayBuffer.isView(v) || String(v.constructor && v.constructor.name).indexOf("WebGL") === 0;
  }

  var kinds = new WeakMap();                              // class prototype -> opaque? (instanceof chains are slow)
  function opaque(v) {
    var p = Object.getPrototypeOf(v);
    if (p === null || p === Object.prototype || p === Array.prototype) return v === window;
    var k = kinds.get(p);
    if (k === undefined) { k = isOpaque(v); kinds.set(p, k); }
    return k;
  }

  // ---------------------------------------------------------------- memento

  function roots(L) {
    var g = L.g, kb = g.input && g.input.keyboard;
    var out = [L.s, L.box, L.world, L.world.m_contactManager, L.s.pers1, L.s.pers2, L.s.door1, L.s.door2, L.s.objects,
               g.MechManager, g.time, g.tweens, g.world, g.camera, g.stage, g.layers, g.rnd];
    if (kb) out.push(kb._keys);
    return out.filter(function (o) { return o && typeof o === "object"; });
  }

  var GAME_FIELDS = ["_deltaTime", "_lastCount", "_spiraling", "_kickstart", "_nextFpsNotification", "_paused", "_codePaused",
                     "currentUpdateID", "updatesThisFrame", "forceSingleUpdate", "stepping", "pendingStep", "stepCount"];

  // The list of objects found by earlier captures of this level start. Walking it again and following only references
  // that changed is much faster than searching from the roots; objects that are no longer reachable stay on it (they
  // are restored too, which does no harm) until the list is rebuilt.
  var graph = null;
  var REBUILD_AFTER = 40, REBUILD_GROWTH = 1.2;

  function record(L) {
    if (!OPAQUE) OPAQUE = opaqueClasses();
    var G = graph, B = window.box2d;
    if (!G || G.level !== L.s || G.uses >= REBUILD_AFTER || G.objs.length > REBUILD_GROWTH * G.size) {
      var top = roots(L);
      G = graph = { level: L.s, seen: new Set(top), objs: Array.from(new Set(top)), flat: new Set(), last: [], uses: 0, size: 0 };
    }
    G.uses++;
    var seen = G.seen, objs = G.objs, last = G.last, keys = [], vals = [];
    for (var n = 0; n < objs.length; n++) {               // objs grows while it is walked
      var o = objs[n], old = last[n] || null, i, v, vs;
      if (Array.isArray(o)) {
        vs = o.slice();
        if (!G.flat.has(o)) {
          for (i = 0; i < vs.length; i++) {
            v = vs[i];
            if (v === null || typeof v !== "object" || (old && old[i] === v) || seen.has(v) || opaque(v)) continue;
            seen.add(v); objs.push(v);
          }
        }
        keys.push(null); vals.push(vs);
        continue;
      }
      var ks = Object.keys(o);
      vs = new Array(ks.length);
      for (i = 0; i < ks.length; i++) {
        v = o[ks[i]];
        vs[i] = v;
        if (v === null || typeof v !== "object" || (old && old[i] === v) || seen.has(v) || SKIP[ks[i]] === 1 || opaque(v)) continue;
        seen.add(v); objs.push(v);
        // of a contact pool only which contacts wait in it, not what is in them
        if (ks[i] === "pool" && o instanceof B.b2ContactRegister) G.flat.add(v);
      }
      keys.push(ks); vals.push(vs);
    }
    G.last = vals;
    if (!G.size) G.size = objs.length;
    return { objs: objs, n: objs.length, keys: keys, vals: vals };
  }

  function capture() {
    var L = live(), m = record(L);
    var c = window.__semaClock, r = window.__semaRng, px = L.box.mpx(1);
    var at = function (p) { var q = p.body.data.m_xf.p; return [-q.x * px, -q.y * px]; };
    return {
      v: 2,
      level: L.s,
      world: L.world,
      objs: m.objs,                                       // shared and append-only: the first n belong to this snapshot
      n: m.n,
      keys: m.keys,
      vals: m.vals,
      game: GAME_FIELDS.map(function (k) { return L.g[k]; }),
      clock: c && c.getState ? c.getState() : null,
      rng: r && r.getState ? r.getState() : null,
      chars: { fb: at(L.s.pers1), wg: at(L.s.pers2) },
    };
  }

  function put(o, k, v) {
    if (hasOwn.call(o, k)) o[k] = v;
    else Object.defineProperty(o, k, { value: v, writable: true, enumerable: true, configurable: true });
  }

  // Take back a property the object did not have. `delete` turns an object into a hash table for good, which slows
  // down everything that uses it, so an instance of a class gets the value it would inherit instead (undefined if
  // the class has none): reading it gives the same either way. Plain objects are used as tables and need the delete.
  function unset(o, k) {
    var p = Object.getPrototypeOf(o), v = p === null || p === Object.prototype ? o : p[k];
    if (v === o || (v !== null && typeof v === "object") || typeof v === "function") delete o[k];
    else if (!Object.is(o[k], v)) put(o, k, v);
  }

  function restoreObject(snap, i) {
    var o = snap.objs[i], ks = snap.keys[i], vs = snap.vals[i], m = vs.length, j;
    if (ks === null) {
      if (o.length !== m) o.length = m;
      for (j = 0; j < m; j++) if (!Object.is(o[j], vs[j])) o[j] = vs[j];
      return;
    }
    for (j = 0; j < m; j++) if (!Object.is(o[ks[j]], vs[j]) && ks[j] !== "_cachedSprite") put(o, ks[j], vs[j]);
    var now = Object.keys(o);
    if (now.length !== m) for (j = 0; j < now.length; j++) if (ks.indexOf(now[j]) < 0) unset(o, now[j]);
    // A bitmap cache holds pixels of the state being left: drop it, the object is drawn directly until the game
    // caches it again.
    if (o._cacheAsBitmap === true) o._cacheAsBitmap = false;
  }

  // For a snapshot restored again and again (the start of every episode in batch_rollout.js): code generated for each
  // layout of properties finds the objects that differ, several times faster than looking every property up by name.
  // It only decides which objects restoreObject() has to do.
  var COMPILE_AT = 6;
  function compile(snap) {
    var groups = new Map(), out = [];
    for (var i = 0; i < snap.n; i++) {
      var o = snap.objs[i], ks = snap.keys[i], sig = ks === null ? "[]" : JSON.stringify(ks), proto = Object.getPrototypeOf(o);
      var by = groups.get(proto);
      if (!by) groups.set(proto, by = new Map());
      var gr = by.get(sig);
      if (!gr) {
        var test = ks === null
          ? "var n=v.length,d=o.length!==n;for(var j=0;j<n&&!d;j++)d=o[j]!==v[j]||(v[j]===0&&!Object.is(o[j],v[j]));"
          : "var d=Object.keys(o).length!==" + ks.length + ks.map(function (k, j) {
            var p = "o[" + JSON.stringify(k) + "]", w = "v[" + j + "]";
            return "||" + p + "!==" + w + "||(" + w + "===0&&!Object.is(" + p + "," + w + "))";
          }).join("") + (ks.indexOf("_cacheAsBitmap") < 0 ? "" : "||o._cacheAsBitmap===true") + ";";
        by.set(sig, gr = { objs: [], vals: [], at: [],
                           check: new Function("O", "V", "A", "S", "fix", "for(var i=0;i<O.length;i++){var o=O[i],v=V[i];" + test + "if(d)fix(S,A[i]);}") });
        out.push(gr);
      }
      gr.objs.push(o); gr.vals.push(snap.vals[i]); gr.at.push(i);
    }
    return out;
  }

  function restore(snap) {
    var L = live();
    if (snap.level !== L.s) throw new Error("[SemaSnapshot] the snapshot belongs to another level start");
    var i;
    snap.used = (snap.used || 0) + 1;
    if (snap.used === COMPILE_AT) snap.plan = compile(snap);
    if (snap.plan) for (i = 0; i < snap.plan.length; i++) snap.plan[i].check(snap.plan[i].objs, snap.plan[i].vals, snap.plan[i].at, snap, restoreObject);
    else for (i = 0; i < snap.n; i++) restoreObject(snap, i);
    for (i = 0; i < GAME_FIELDS.length; i++) L.g[GAME_FIELDS[i]] = snap.game[i];
    if (snap.rng !== null && window.__semaRng) window.__semaRng.setState(snap.rng);
    if (snap.clock && window.__semaClock) window.__semaClock.setState(snap.clock);
    L.g.stage.updateTransform();
    maskApiLatch();
    return true;
  }

  function finished(s) {
    return !!((s.ended && s.door1 && s.door1.isUp && s.door2 && s.door2.isUp) || s.pers1.dying || s.pers2.dying);
  }

  var masked = false;
  function maskApiLatch() {                               // gameAPI remembers a finished level in a closure
    var api = window.gameAPI;
    if (masked || !api || typeof api.getState !== "function") return;
    masked = true;
    var orig = api.getState;
    api.getState = function () {
      var st = orig.apply(this, arguments);
      try {
        if (st && st.terminal && st.terminal.isTerminal && !finished(live().s)) {
          st.terminal = { isTerminal: false, outcome: null, reason: null };
        }
      } catch (e) { /* no level: nothing to mask */ }
      return st;
    };
  }

  // ---------------------------------------------------------------- comparison

  function compare(snap, limit) {
    var out = [], max = limit || 20, was = new Map(), i, j;
    graph = null;                                         // search from the roots: only what is reachable now
    var now = capture();
    var IGNORE = { _cachedSprite: 1, _cacheAsBitmap: 1, worldRotation: 1, worldAlpha: 1 };
    for (i = 0; i < snap.n; i++) was.set(snap.objs[i], i);
    var from = new Map();                                 // readable paths for the report
    for (i = 0; i < now.n; i++) for (j = 0; j < now.vals[i].length; j++) {
      var v = now.vals[i][j];
      if (v !== null && typeof v === "object" && !from.has(v)) from.set(v, [now.objs[i], now.keys[i] ? now.keys[i][j] : j]);
    }
    var pathOf = function (o) {
      var p = [];
      while (p.length < 12 && from.has(o)) { var f = from.get(o); p.push(f[1]); o = f[0]; }
      return p.reverse().join(".");
    };
    var show = function (v) { return v !== null && typeof v === "object" ? "[object]" : String(v); };
    for (i = 0; i < now.n && out.length < max; i++) {
      var o = now.objs[i], w = was.get(o), ks = now.keys[i];
      var name = pathOf(o) || "#" + i;
      if (w === undefined) { out.push(name + ": not in the snapshot"); continue; }
      if (ks === null) {
        if (now.vals[i].length !== snap.vals[w].length) out.push(name + ".length");
        for (j = 0; j < now.vals[i].length; j++) {
          if (!Object.is(now.vals[i][j], snap.vals[w][j])) out.push(name + "[" + j + "]");
        }
        continue;
      }
      var had = snap.keys[w], proto = Object.getPrototypeOf(o);
      if (ks.length !== had.length) for (j = 0; j < ks.length; j++) {         // see unset()
        if (had.indexOf(ks[j]) < 0 && !(proto && proto !== Object.prototype && Object.is(o[ks[j]], proto[ks[j]]))) {
          out.push(name + "." + ks[j] + ": not in the snapshot");
        }
      }
      for (j = 0; j < snap.keys[w].length; j++) {
        var k = snap.keys[w][j];
        if (!IGNORE[k] && !Object.is(o[k], snap.vals[w][j])) {
          out.push(name + "." + k + ": " + show(o[k]) + " | " + show(snap.vals[w][j]));
        }
      }
    }
    var a = window.__semaClock && window.__semaClock.getState(), b = snap.clock;
    if (a && b) {
      if (a.vt !== b.vt || a.frames !== b.frames || a.timers.length !== b.timers.length || a.rafQ.length !== b.rafQ.length) {
        out.push("clock");
      }
      for (i = 0; i < Math.min(a.timers.length, b.timers.length); i++) {
        if (a.timers[i].at !== b.timers[i].at || a.timers[i].h !== b.timers[i].h) out.push("timer " + i);
      }
    }
    if (now.rng !== snap.rng) out.push("Math.random state");
    return out.slice(0, max);
  }

  // Everything the acceptance test compares, in a fixed order. Positions in px, angles in rad, velocities in m/s.
  function physics() {
    var L = live(), px = L.box.mpx(1), names = [], values = [];
    var add = function (k, v) { names.push(k); values.push(typeof v === "number" ? v : v == null ? -1 : +v); };
    for (var b = L.world.m_bodyList; b; b = b.m_next) {
      var id = "body" + (b.parent ? b.parent.id : "?");
      add(id + ".px", b.m_xf.p.x * px); add(id + ".py", b.m_xf.p.y * px); add(id + ".angle", b.m_sweep.a);
      add(id + ".vx", b.m_linearVelocity.x); add(id + ".vy", b.m_linearVelocity.y); add(id + ".w", b.m_angularVelocity);
      add(id + ".flags", b.m_flags); add(id + ".sleep", b.m_sleepTime);
    }
    var ji = 0;
    for (var j = L.world.m_jointList; j; j = j.m_next, ji++) {
      var jd = "joint" + ji;
      ["m_type", "m_enableMotor", "m_motorSpeed", "m_enableLimit", "m_limitState", "m_motorImpulse", "m_impulse"].forEach(function (k) {
        var v = j[k];
        if (v !== null && typeof v === "object") {
          add(jd + "." + k + ".x", v.x); add(jd + "." + k + ".y", v.y); if ("z" in v) add(jd + "." + k + ".z", v.z);
        } else if (v !== undefined) add(jd + "." + k, v);
      });
      if (j.GetJointTranslation) add(jd + ".translation", j.GetJointTranslation());
      if (j.GetJointAngleRadians) add(jd + ".angle", j.GetJointAngleRadians());
      if (j.GetCurrentLengthA) { add(jd + ".lengthA", j.GetCurrentLengthA()); add(jd + ".lengthB", j.GetCurrentLengthB()); }
    }
    var n = 0;
    for (var c = L.world.m_contactManager.m_contactList; c; c = c.m_next) n++;
    add("contacts", n);
    [["fb", L.s.pers1], ["wg", L.s.pers2]].forEach(function (p) {
      ["prohibitJump", "currentRunForce", "isOnIce", "isOnLiquid", "dying", "dead", "isDead"].forEach(function (k) {
        add(p[0] + "." + k, p[1][k]);
      });
      add(p[0] + ".feet", p[1].feetSensor.contacts.length);
      add(p[0] + ".diamonds", p[1].data.diamonds);
      add(p[0] + ".silver", p[1].data.silverDiamond);
    });
    ["door1", "door2"].forEach(function (k) {
      ["isOpen", "isUp", "currentFrac"].forEach(function (f) { add(k + "." + f, L.s[k][f]); });
    });
    L.s.objects.forEach(function (o, i) {
      if (o && typeof o.state !== "object") add("device" + i + ".state", o.state);
      if (o && o.running !== undefined) add("device" + i + ".running", o.running);
    });
    add("ended", L.s.ended);
    add("paused", L.box.paused);
    add("now", L.g.time.now);
    return { names: names, values: values };
  }

  function held(snap) {
    var L = live(), out = {}, at = new Map();
    for (var i = 0; i < snap.n; i++) at.set(snap.objs[i], i);
    [["fb", L.s.pers1], ["wg", L.s.pers2]].forEach(function (p) {
      out[p[0]] = [["up", "W"], ["left", "A"], ["right", "D"]].filter(function (d) {
        var i = at.get(p[1].cursors[d[0]]);
        return i !== undefined && snap.vals[i][snap.keys[i].indexOf("isDown")];
      }).map(function (d) { return d[1]; }).join(" ");
    });
    return out;
  }

  function diffChars(snap) {
    var L = live(), px = L.box.mpx(1), worst = 0;
    [["fb", L.s.pers1], ["wg", L.s.pers2]].forEach(function (p) {
      var q = p[1].body.data.m_xf.p, w = snap.chars[p[0]];
      worst = Math.max(worst, Math.abs(-q.x * px - w[0]), Math.abs(-q.y * px - w[1]));
    });
    return worst;
  }

  var ring = [];
  var named = new Map();

  window.__semaSnapshot = {
    capture: capture,
    restore: restore,
    compare: compare,
    physics: physics,
    held: held,
    save: function (key) {
      var snap = capture();
      named.set(key, snap);
      return { key: key, objects: snap.n, frames: snap.clock ? snap.clock.frames : null };
    },
    load: function (key) {
      var snap = named.get(key);
      if (!snap) throw new Error("[SemaSnapshot] unknown key: " + key);
      return restore(snap);
    },
    get: function (key) { return named.get(key) || null; },
    drop: function (key) { return named.delete(key); },
    pushRing: function (maxLen) {
      var cap = maxLen || 20;
      ring.push(capture());
      while (ring.length > cap) ring.shift();
      return ring.length;
    },
    restoreRing: function (stepsAgo) {
      var idx = ring.length - 1 - (stepsAgo || 0);
      if (idx < 0 || idx >= ring.length) return false;
      return restore(ring[idx]);
    },
    clearRing: function () { ring.length = 0; },
    ringSize: function () { return ring.length; },
    diffChars: diffChars,
  };
})();
