// SEMA v3.1 Stage 0 deterministic snapshot & restore kernel.
// Exposes window.__semaSnapshot:
//   capture()            -> lightweight JS snapshot object (in-page, sub-millisecond)
//   restore(snap)        -> bit-exact restore of Box2D bodies, chars, devices, doors, clock, timers, PRNG
//   pushRing(maxLen)     -> save current snapshot into in-page ring buffer (for DAgger rewind)
//   getRing(stepsAgo)    -> retrieve snapshot from ring buffer (0 = most recent pushed)
//   restoreRing(stepsAgo)-> restore snapshot from ring buffer
//   clearRing()          -> clear ring buffer
//   diffChars(snap)      -> max pixel diff between current character positions & snap
(function () {
  "use strict";

  function gameRef() {
    if (window.__fbwg_game) return window.__fbwg_game;
    var P = window.Phaser;
    return (P && Array.isArray(P.GAMES) && P.GAMES.length && P.GAMES[0]) || null;
  }

  function levelState(g) {
    return g && g.state && g.state.getCurrentState ? g.state.getCurrentState() : null;
  }

  function readBody(b) {
    return {
      x: b.m_xf.p.x,
      y: b.m_xf.p.y,
      q_s: b.m_xf.q.s,
      q_c: b.m_xf.q.c,
      sx: b.m_sweep.c.x,
      sy: b.m_sweep.c.y,
      sa: b.m_sweep.a,
      sx0: b.m_sweep.c0.x,
      sy0: b.m_sweep.c0.y,
      sa0: b.m_sweep.a0,
      la: b.m_sweep.localCenter.x,
      lb: b.m_sweep.localCenter.y,
      vx: b.m_linearVelocity.x,
      vy: b.m_linearVelocity.y,
      av: b.m_angularVelocity,
      fx: b.m_force.x,
      fy: b.m_force.y,
      tq: b.m_torque,
      st: b.m_sleepTime,
      fl: b.m_flags,
      ii: b.m_islandIndex,
    };
  }

  function writeBody(b, d) {
    b.m_xf.p.x = d.x;
    b.m_xf.p.y = d.y;
    b.m_xf.q.s = d.q_s;
    b.m_xf.q.c = d.q_c;
    b.m_sweep.c.x = d.sx;
    b.m_sweep.c.y = d.sy;
    b.m_sweep.a = d.sa;
    b.m_sweep.c0.x = d.sx0;
    b.m_sweep.c0.y = d.sy0;
    b.m_sweep.a0 = d.sa0;
    b.m_sweep.localCenter.x = d.la;
    b.m_sweep.localCenter.y = d.lb;
    b.m_linearVelocity.x = d.vx;
    b.m_linearVelocity.y = d.vy;
    b.m_angularVelocity = d.av;
    b.m_force.x = d.fx;
    b.m_force.y = d.fy;
    b.m_torque = d.tq;
    b.m_sleepTime = d.st;
    b.m_flags = d.fl;
    if (d.ii !== undefined) b.m_islandIndex = d.ii;
  }

  function snapSprite(sp) {
    if (!sp) return null;
    var anim = sp.animations;
    return {
      x: sp.x,
      y: sp.y,
      angle: sp.angle,
      rotation: sp.rotation,
      visible: sp.visible,
      scaleX: sp.scale ? sp.scale.x : 1,
      scaleY: sp.scale ? sp.scale.y : 1,
      frame: anim && anim.currentFrame ? anim.currentFrame.index : null,
      animName: anim && anim.currentAnim ? anim.currentAnim.name : null,
      animPaused: anim && anim.currentAnim ? anim.currentAnim.isPaused : null,
      animFrameIndex: anim && anim.currentAnim ? anim.currentAnim._frameIndex : null,
    };
  }

  function restoreSprite(sp, d) {
    if (!sp || !d) return;
    sp.x = d.x;
    sp.y = d.y;
    sp.angle = d.angle;
    sp.rotation = d.rotation;
    sp.visible = d.visible;
    if (sp.scale) {
      sp.scale.x = d.scaleX;
      sp.scale.y = d.scaleY;
    }
    var anim = sp.animations;
    if (anim) {
      if (d.animName && anim._anims && anim._anims[d.animName]) {
        anim.currentAnim = anim._anims[d.animName];
        if (d.animPaused != null) anim.currentAnim.isPaused = d.animPaused;
        if (d.animFrameIndex != null) anim.currentAnim._frameIndex = d.animFrameIndex;
      }
      if (typeof d.frame === "number") {
        try { anim.frame = d.frame; } catch (_e) {}
      }
    }
  }

  function snapCursors(c) {
    if (!c) return null;
    var out = {};
    ["left", "right", "up", "down"].forEach(function (k) {
      if (c[k]) out[k] = !!c[k].isDown;
    });
    return out;
  }

  function restoreCursors(c, d) {
    if (!c || !d) return;
    ["left", "right", "up", "down"].forEach(function (k) {
      if (c[k] && d[k] !== undefined) c[k].isDown = !!d[k];
    });
  }

  function snapChar(p) {
    if (!p) return null;
    return {
      prohibitJump: !!p.prohibitJump,
      currentRunForce: p.currentRunForce,
      isOnIce: !!p.isOnIce,
      isOnLiquid: !!p.isOnLiquid,
      dying: !!p.dying,
      isDead: !!p.isDead,
      facing: p.facing,
      state: p.state,
      jumpTime: p.jumpTime,
      feetContacts: p.feetSensor && Array.isArray(p.feetSensor.contacts) ? p.feetSensor.contacts.slice() : null,
      cursors: snapCursors(p.cursors),
      sprite: snapSprite(p.sprite),
    };
  }

  function restoreChar(p, d) {
    if (!p || !d) return;
    p.prohibitJump = d.prohibitJump;
    if (d.currentRunForce !== undefined) p.currentRunForce = d.currentRunForce;
    p.isOnIce = d.isOnIce;
    p.isOnLiquid = d.isOnLiquid;
    p.dying = d.dying;
    p.isDead = d.isDead;
    if (d.facing !== undefined) p.facing = d.facing;
    if (d.state !== undefined) p.state = d.state;
    if (d.jumpTime !== undefined) p.jumpTime = d.jumpTime;
    if (d.feetContacts && p.feetSensor) {
      p.feetSensor.contacts = d.feetContacts.slice();
    }
    restoreCursors(p.cursors, d.cursors);
    restoreSprite(p.sprite, d.sprite);
  }

  function snapObject(o) {
    if (!o) return null;
    var rec = {
      state: o.state,
      ready: o.ready,
      running: o.running,
      exists: o.exists,
      active: o.active,
      direction: o.direction,
      sprite: snapSprite(o.sprite),
    };
    if (o.platform1) rec.p1 = snapSprite(o.platform1);
    if (o.platform2) rec.p2 = snapSprite(o.platform2);
    return rec;
  }

  function restoreObject(o, d) {
    if (!o || !d) return;
    if (d.state !== undefined) o.state = d.state;
    if (d.ready !== undefined) o.ready = d.ready;
    if (d.running !== undefined) o.running = d.running;
    if (d.exists !== undefined) o.exists = d.exists;
    if (d.active !== undefined) o.active = d.active;
    if (d.direction !== undefined) o.direction = d.direction;
    restoreSprite(o.sprite, d.sprite);
    if (d.p1 && o.platform1) restoreSprite(o.platform1, d.p1);
    if (d.p2 && o.platform2) restoreSprite(o.platform2, d.p2);
  }

  function snapDoor(o) {
    if (!o) return null;
    return {
      isOpen: !!o.isOpen,
      isUp: !!o.isUp,
      currentFrac: o.currentFrac,
      sprite: snapSprite(o.sprite),
    };
  }

  function restoreDoor(o, d) {
    if (!o || !d) return;
    o.isOpen = d.isOpen;
    o.isUp = d.isUp;
    if (d.currentFrac !== undefined) o.currentFrac = d.currentFrac;
    restoreSprite(o.sprite, d.sprite);
  }

  function snapContacts(world) {
    var out = [];
    for (var c = (world.m_contactManager ? world.m_contactManager.m_contactList : world.m_contactList); c; c = c.m_next) {
      var m = c.m_manifold;
      var pc = m ? (m.pointCount || 0) : 0;
      if (pc <= 0) continue;
      var pts = [];
      for (var p = 0; p < pc; p++) {
        var pt = m.points[p];
        pts.push({
          k: pt.id ? pt.id.key : p,
          ni: pt.normalImpulse,
          ti: pt.tangentImpulse,
        });
      }
      out.push({
        a: c.m_fixtureA,
        b: c.m_fixtureB,
        fl: c.m_flags,
        pts: pts,
      });
    }
    return out;
  }

  function restoreContacts(world, saved) {
    if (!Array.isArray(saved) || !saved.length) return;
    var byPair = new Map();
    for (var i = 0; i < saved.length; i++) {
      var sc = saved[i];
      var arr = byPair.get(sc.a);
      if (!arr) { arr = []; byPair.set(sc.a, arr); }
      arr.push(sc);
    }
    for (var c = (world.m_contactManager ? world.m_contactManager.m_contactList : world.m_contactList); c; c = c.m_next) {
      var list = byPair.get(c.m_fixtureA);
      if (!list) continue;
      var match = null;
      for (var j = 0; j < list.length; j++) {
        if (list[j].b === c.m_fixtureB) { match = list[j]; break; }
      }
      if (!match) continue;
      c.m_flags = match.fl;
      var m = c.m_manifold;
      if (!m || !m.pointCount) continue;
      for (var p = 0; p < m.pointCount; p++) {
        var pt = m.points[p];
        var key = pt.id ? pt.id.key : p;
        for (var q = 0; q < match.pts.length; q++) {
          if (match.pts[q].k === key) {
            pt.normalImpulse = match.pts[q].ni;
            pt.tangentImpulse = match.pts[q].ti;
            break;
          }
        }
      }
    }
  }

  function capture() {
    var g = gameRef();
    var s = levelState(g);
    if (!g || !s || !g.physics || !g.physics.box2d || !g.physics.box2d.world) {
      throw new Error("[SemaSnapshot] no active level/world");
    }
    var world = g.physics.box2d.world;
    var bodies = [];
    for (var b = world.m_bodyList; b; b = b.m_next) {
      bodies.push(readBody(b));
    }
    return {
      v: 1,
      clock: window.__semaClock && window.__semaClock.getState ? window.__semaClock.getState() : null,
      rng: window.__semaRng && window.__semaRng.getState ? window.__semaRng.getState() : null,
      time: {
        time: g.time.time,
        now: g.time.now,
        elapsed: g.time.elapsed,
        elapsedMS: g.time.elapsedMS,
        physicsElapsed: g.time.physicsElapsed,
        physicsElapsedMS: g.time.physicsElapsedMS,
        prevTime: g.time.prevTime,
        _elapsedAccumulator: g.time._elapsedAccumulator,
        _frameCount: g.time._frameCount,
        _timeLastSecond: g.time._timeLastSecond,
        frames: g.time.frames,
        _g_deltaTime: g._deltaTime,
        _g_spiraling: g._spiraling,
        _g_lastCount: g._lastCount,
        _g_kickstart: g._kickstart,
      },
      box2dPaused: !!g.physics.box2d.paused,
      worldInvDt0: world.m_inv_dt0,
      worldFlags: world.m_flags,
      level: {
        ended: !!s.ended,
        levelStarted: !!s.levelStarted,
      },
      bodies: bodies,
      contacts: snapContacts(world),
      chars: {
        fb: snapChar(s.pers1),
        wg: snapChar(s.pers2),
      },
      objects: Array.isArray(s.objects) ? s.objects.map(snapObject) : [],
      doors: {
        door1: snapDoor(s.door1),
        door2: snapDoor(s.door2),
      },
    };
  }

  function restore(snap) {
    var g = gameRef();
    var s = levelState(g);
    if (!g || !s || !g.physics || !g.physics.box2d || !g.physics.box2d.world) {
      throw new Error("[SemaSnapshot] no active level/world");
    }
    var world = g.physics.box2d.world;
    var i = 0;
    for (var b = world.m_bodyList; b; b = b.m_next) {
      if (i < snap.bodies.length) {
        var d = snap.bodies[i];
        var moved = (b.m_xf.p.x !== d.x || b.m_xf.p.y !== d.y || b.m_sweep.a !== d.sa);
        writeBody(b, d);
        if (moved && b.SynchronizeFixtures) {
          b.SynchronizeFixtures();
        }
      }
      i += 1;
    }
    if (world.m_contactManager && world.m_contactManager.FindNewContacts) {
      world.m_contactManager.FindNewContacts();
    }
    if (world.m_contactManager && world.m_contactManager.Collide) {
      world.m_contactManager.Collide();
    }
    restoreContacts(world, snap.contacts);
    if (snap.time) {
      g.time.time = snap.time.time;
      g.time.now = snap.time.now;
      g.time.elapsed = snap.time.elapsed;
      g.time.elapsedMS = snap.time.elapsedMS;
      g.time.physicsElapsed = snap.time.physicsElapsed;
      g.time.physicsElapsedMS = snap.time.physicsElapsedMS;
      g.time.prevTime = snap.time.prevTime;
      if (snap.time._elapsedAccumulator !== undefined) g.time._elapsedAccumulator = snap.time._elapsedAccumulator;
      if (snap.time._frameCount !== undefined) g.time._frameCount = snap.time._frameCount;
      if (snap.time._timeLastSecond !== undefined) g.time._timeLastSecond = snap.time._timeLastSecond;
      if (snap.time.frames !== undefined) g.time.frames = snap.time.frames;
      if (snap.time._g_deltaTime !== undefined) g._deltaTime = snap.time._g_deltaTime;
      if (snap.time._g_spiraling !== undefined) g._spiraling = snap.time._g_spiraling;
      if (snap.time._g_lastCount !== undefined) g._lastCount = snap.time._g_lastCount;
      if (snap.time._g_kickstart !== undefined) g._kickstart = snap.time._g_kickstart;
    }
    g.physics.box2d.paused = snap.box2dPaused;
    if (snap.worldInvDt0 !== undefined) world.m_inv_dt0 = snap.worldInvDt0;
    if (snap.worldFlags !== undefined) world.m_flags = snap.worldFlags;
    if (snap.level) {
      s.ended = snap.level.ended;
      s.levelStarted = snap.level.levelStarted;
    }
    if (snap.chars) {
      restoreChar(s.pers1, snap.chars.fb);
      restoreChar(s.pers2, snap.chars.wg);
    }
    if (Array.isArray(s.objects) && Array.isArray(snap.objects)) {
      for (var k = 0; k < s.objects.length && k < snap.objects.length; k++) {
        restoreObject(s.objects[k], snap.objects[k]);
      }
    }
    if (snap.doors) {
      restoreDoor(s.door1, snap.doors.door1);
      restoreDoor(s.door2, snap.doors.door2);
    }
    if (snap.rng !== null && snap.rng !== undefined && window.__semaRng) {
      window.__semaRng.setState(snap.rng);
    }
    if (snap.clock && window.__semaClock && window.__semaClock.setState) {
      window.__semaClock.setState(snap.clock);
    }
    return true;
  }

  function diffChars(snap) {
    var g = gameRef();
    var s = levelState(g);
    var maxDiff = 0;
    [["fb", s.pers1], ["wg", s.pers2]].forEach(function (pair) {
      var role = pair[0], p = pair[1];
      if (!p || !p.sprite || !snap.chars || !snap.chars[role] || !snap.chars[role].sprite) return;
      var dx = Math.abs(p.sprite.x - snap.chars[role].sprite.x);
      var dy = Math.abs(p.sprite.y - snap.chars[role].sprite.y);
      if (dx > maxDiff) maxDiff = dx;
      if (dy > maxDiff) maxDiff = dy;
    });
    return maxDiff;
  }

  var ring = [];
  var named = new Map();

  window.__semaSnapshot = {
    capture: capture,
    restore: restore,
    save: function (key) {
      var snap = capture();
      named.set(key, snap);
      return { key: key, bodies: snap.bodies.length, frames: snap.clock ? snap.clock.frames : null };
    },
    load: function (key) {
      var snap = named.get(key);
      if (!snap) throw new Error("[SemaSnapshot] unknown key: " + key);
      return restore(snap);
    },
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
    diffChars: diffChars,
    ringSize: function () { return ring.length; },
  };
})();
