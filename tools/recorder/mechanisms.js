// SEMA mechanism state — page side (step 5, Q47/Q71). Injected with page.add_init_script before page_recorder.js;
// no third_party edits. Reusable by the RL environment.
//
// window.__semaMechanisms() -> null while no level is running, else
//   {v: 1,
//    groups:  {"<tiled group>": 0|1}        OR over the group's triggers (levers, buttons); what the game itself
//                                           uses to drive the group's platforms, bars, fans
//    devices: [{i, id, type, g?, trig?, state?, x?, y?, a?, tr?, ja?, running?, p1?, p2?, exists?}]
//    doors:   {door1: {open, up, frac, x, y}, door2: {...}}}
//
// Device fields (probe_devices.py, levels 5/19/21/27):
//   i        index in the level's `objects` array (stable within a level)
//   id       "<tiled type>@<x>,<y>" from the device's Tiled options: joins with the sidecar
//   g        Tiled group; trig = 1 for triggers (lever, pusher) — they carry a signal
//   state    0/1 (lever, pusher, platform, wind)
//   x y a    sprite position (px) and angle (deg): platforms, bars, boxes, balls, fans
//   tr       prismatic joint translation (m): button press depth, sliding platform travel
//   ja       revolute joint angle (rad): lever tilt, rotating bars, hanging boards
//   running  fan on
//   p1 p2    pulley platform positions (px)
//   exists   only written when false
(function () {
  "use strict";

  const r1 = function (v) { return Math.round(v * 10) / 10; };
  const r3 = function (v) { return Math.round(v * 1000) / 1000; };

  function game() {
    if (window.__fbwg_game) return window.__fbwg_game;
    const P = window.Phaser;
    return (P && Array.isArray(P.GAMES) && P.GAMES.length && P.GAMES[0]) || null;
  }

  function device(o, i, groups) {
    const op = o.options, pr = op.properties || {}, gid = pr.group;
    const d = {i: i, id: (op.type || "?") + "@" + Math.round(op.x) + "," + Math.round(op.y), type: op.type || null};
    if (gid != null) d.g = gid;
    if (typeof o.state === "number" || typeof o.state === "boolean") d.state = +o.state;
    const sp = o.sprite;
    if (sp && typeof sp.x === "number") {
      d.x = r1(sp.x); d.y = r1(sp.y);
      if (sp.angle) d.a = r1(sp.angle);
    }
    try { if (o.joint && o.joint.GetJointTranslation) d.tr = r3(o.joint.GetJointTranslation()); } catch (e) {}
    try { if (o.joint && o.joint.GetJointAngleRadians) d.ja = r3(o.joint.GetJointAngleRadians()); } catch (e) {}
    if (typeof o.running === "boolean") d.running = o.running;
    ["platform1", "platform2"].forEach(function (k, j) {
      const p = o[k];
      if (p && typeof p.x === "number") d["p" + (j + 1)] = [r1(p.x), r1(p.y)];
    });
    if (o.exists === false) d.exists = false;
    if (o.signal != null) {
      d.trig = 1;
      if (gid != null) groups[gid] = (groups[gid] || 0) | (d.state ? 1 : 0);
    }
    return d;
  }

  function snapshot() {
    const g = game();
    if (!g || !g.state) return null;
    let s;
    try { s = g.state.getCurrentState(); } catch (e) { return null; }
    if (!s || !Array.isArray(s.objects)) return null;
    const groups = {}, devices = [];
    s.objects.forEach(function (o, i) {
      if (!o || !o.options) return;
      try { devices.push(device(o, i, groups)); } catch (e) { devices.push({i: i, error: String(e)}); }
    });
    const doors = {};
    ["door1", "door2"].forEach(function (k) {
      const o = s[k];
      if (!o) return;
      const frac = o.currentFrac || 0;
      const frames = o.sprite && o.sprite.animations && o.sprite.animations._outputFrames;
      const base = (frames && frames.length) ? frames[0] : 0;
      const span = (frames && frames.length > 1) ? (frames.length - 1) : 21;
      const prog = Math.max(0, Math.min(1, (frac - base) / span));
      doors[k] = {
        open: !!o.isOpen,
        up: !!o.isUp,
        frac: r1(frac),
        prog: r3(prog),
        x: o.sprite ? r1(o.sprite.x) : null,
        y: o.sprite ? r1(o.sprite.y) : null,
      };
    });
    const chars = {};
    [["fb", s.pers1], ["wg", s.pers2]].forEach(function (pair) {
      const role = pair[0], p = pair[1];
      if (!p) return;
      const lv = p.body && p.body.data && p.body.data.GetLinearVelocity ? p.body.data.GetLinearVelocity() : null;
      const feet = p.feetSensor && Array.isArray(p.feetSensor.contacts) ? p.feetSensor.contacts.length : 0;
      chars[role] = {
        x: p.sprite ? r1(p.sprite.x) : null,
        y: p.sprite ? r1(p.sprite.y) : null,
        vx: lv ? r3(lv.x) : null,
        vy: lv ? r3(lv.y) : null,
        prohibitJump: !!p.prohibitJump,
        currentRunForce: typeof p.currentRunForce === "number" ? r3(p.currentRunForce) : null,
        grounded: feet > 0,
        isOnIce: !!p.isOnIce,
        isOnLiquid: !!p.isOnLiquid,
        dying: !!p.dying,
        dead: !!p.isDead,
        facing: p.facing != null ? p.facing : null,
      };
    });
    const terminalDeath = !!((s.pers1 && (s.pers1.dying || s.pers1.isDead)) ||
                             (s.pers2 && (s.pers2.dying || s.pers2.isDead)));
    const terminalWin = !!s.ended && !terminalDeath;       // ended is set in the frame in which both doors are up; a door may sink again within that same frame
    return {
      v: 2,
      ended: !!s.ended,
      terminal: terminalWin ? "success" : (terminalDeath ? "death" : null),
      groups: groups,
      devices: devices,
      doors: doors,
      chars: chars,
    };
  }

  window.__semaMechanisms = snapshot;
  // Mechanism II, theta = "B" (docs/ARCHITECTURE_V3.md 4.1): the doors, platforms and fans ("receivers") of the groups
  // answer their trigger the other way round, from now on: open while the lever or button is off, closed while it is on.
  // Writing `state` of a lever or button instead does nothing: the engine derives it again from the joint in every frame.
  // Whoever stands at the trigger sees nothing unusual; only somebody near the receiver can tell (theta is private).
  // Undone by restoring a snapshot taken before. Returns the number of receivers.
  window.__semaInvertGroups = function (s, groups) {
    const want = new Set((groups || []).map(String));
    let n = 0;
    s.objects.forEach(function (o) {
      const gid = o && o.options && o.options.properties ? o.options.properties.group : null;
      if (gid == null || !want.has(String(gid)) || o.signal != null || typeof o._updateState !== "function") return;
      const update = o._updateState;
      o._updateState = function () { o.state = o.state ? 0 : 1; return update(); };       // MechManager has just set o.state
      o._updateState();
      n += 1;
    });
    return n;
  };
})();
