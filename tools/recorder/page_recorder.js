// SEMA demo recorder & v3.1 dual-scale vision / conflict runtime — page side.
// Injected with page.add_init_script (no third_party edits).
//
// Exposes window.__semaRec:
//   start({intervalMs, jpegQuality, encode, size})  begin the 200 ms capture clock
//   stop()                                          stop it (raw key events keep being logged)
//   drain()                                         -> {events: [...], steps: [...]} since the last drain
//   capture3(q, mode, size)                         legacy synchronous full / hide_wg / hide_fb capture
//   captureDual(opts) / captureDualScale(opts)      v3.1 uniform [Global_t (448x320), Ego_t (256x256 1:1)]
//                                                   (+ optional 704x320 concat mode for §4.2 probe),
//                                                   zero ghost/overlay artifacts, partner hidden, optional Mech II fog
//   setConflictConfig(cfg) / getConflictConfig()    configure Mech I (private delay) & Mech II (fog + phase flip)
//   isRoleFrozen(role, stepIdx)                     true while role is privately frozen (Mech I)
//   applyPrivateFreeze(stepIdx)                     enforce Mech I freeze on Phaser cursors for frozen roles
//   applyInitialPhaseFlip(cfg, force)               enforce Mech II theta in {"A","B"} initial group phase flip
//
// All timestamps are window.__realPerfNow() (unscaled performance.now from GameWorld's speed-control
// script), falling back to performance.now. Keys and frames share this one clock.
(function () {
  "use strict";
  if (window.__semaRec) return;

  const now = () => (window.__realPerfNow ? window.__realPerfNow() : performance.now());

  // Uniform v3.1 vision constants (ARCHITECTURE_V3.md §4.2)
  const GLOBAL_W = 448;
  const GLOBAL_H = 320;
  const EGO_SIZE = 256;
  const CONCAT_W = GLOBAL_W + EGO_SIZE; // 704
  const CONCAT_H = GLOBAL_H;            // 320
  const VIEWPORT_REF_W = 1280;
  const VIEWPORT_REF_H = 720;
  const VIEWPORT_BOX_REF = [152, 0, 976, 720]; // [x, y, w, h] symmetric de-letterbox crop
  const CAMERA_SCALE = 0.75;
  const DEFAULT_FOG_RADIUS_PX = 6 * 32;        // R = 6 tiles = 192 px
  const DEFAULT_FOG_TYPES = new Set([
    "platform", "bar", "door", "lever", "pusher", "button", "box", "ball", "pulley", "wind",
    "hanging", "roman"
  ]);

  // Active conflict scenario runtime config (set via setConflictConfig)
  let conflictCfg = {
    level: null,
    mechanism: "none",
    occlude_partner: true,
    private_delay_fb: 0,
    private_delay_wg: 0,
    delayed_role: null,
    detour_variant: null,
    mask_remote_partner_signals: false,
    fog_enabled: false,
    fog_radius_tiles: 6,
    fog_radius_px: DEFAULT_FOG_RADIUS_PX,
    phase_theta: "A",
    flip_groups: [],
    group_phase_overrides: {},
    fog_dynamic_types: Array.from(DEFAULT_FOG_TYPES),
    hiding_rule: "plain-fog",
    hidden: null,
  };

  // ---------------------------------------------------------------- keys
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
  window.addEventListener("blur", function () {
    const t = now();
    held.forEach(function (code) {
      events.push({ t: t, type: "up", code: code, key: null, keyCode: null, repeat: false, synthetic: "blur" });
    });
    held.clear();
  }, true);

  // ---------------------------------------------------------------- game refs
  function game() {
    if (window.__fbwg_game) return window.__fbwg_game;
    const P = window.Phaser;
    return (P && Array.isArray(P.GAMES) && P.GAMES.length && P.GAMES[0]) || null;
  }
  function level() { const g = game(); return g && g.state ? g.state.getCurrentState() : null; }

  // Hide one character for one render. In dark levels the character also lights the darkness mask
  // (drawDarkMask), which would leak its position, so that mask is redrawn without it too.
  function withHidden(s, who, fn) {
    if (!who) return fn();
    const pers = who === "fb" ? s.pers1 : s.pers2;
    const sprite = pers && pers.sprite;
    if (!sprite) return fn();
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

  // A gem that is gone tells where the partner was, which neither the teacher observation nor any text says. So a student goes on
  // seeing the gems its partner took; those it took itself are gone. When a gem is taken, its picture moves from the gem to a stand-in
  // outside the scene and keeps bobbing there as if nothing had happened; the gem itself is destroyed as always, with its body.
  // Everything hangs on the level (s.__semaGems), so snapshots save and restore it.
  function watchGems(s) {
    const layer = s && s.pers1 && s.pers2 && s.game && s.game.layers && s.game.layers.underGround;
    if (!layer || s.__semaGems) return;
    const taken = function (p) { return p.data.diamonds + p.data.silverDiamond; };
    const all = s.__semaGems = { order: layer.children.slice(), taken: [], missed: taken(s.pers1) + taken(s.pers2) };
    if (all.missed) console.warn("[semaRec] " + all.missed + " gems were taken before the recorder looked: they stay invisible");
    all.order.forEach(function (gem) {
      const picture = gem.sprite;
      if (!picture || String(picture._frame && picture._frame.name).indexOf("diamond_") !== 0 || typeof gem.grabbed !== "function") return;
      const grabbed = gem.__semaGrabbed = gem.grabbed;
      gem.grabbed = function (pers) {
        const game = gem.game, twin = game.make.sprite(gem.x, gem.y, gem.key, gem.frameName);
        twin.anchor.set(gem.anchor.x, gem.anchor.y);
        twin.scale.set(gem.scale.x, gem.scale.y);
        twin.rotation = gem.rotation;
        twin.addChild(picture);                            // away from the gem, so destroy() leaves the picture and its tween alone
        all.taken.push({ gem: gem, twin: twin, by: pers === s.pers1 ? "fb" : "wg" });
        const out = grabbed.apply(this, arguments);
        gem.game = game;                                   // the bobbing may only start now: up to 2 s after the level did
        return out;
      };
    });
  }

  function withPartnerGems(s, egoRole, fn) {
    watchGems(s);
    const all = s.__semaGems, gems = all ? all.taken.filter(function (t) { return t.by !== egoRole; }) : [];
    if (!gems.length) return fn();
    const layer = s.game.layers.underGround;
    gems.sort(function (a, b) { return all.order.indexOf(a.gem) - all.order.indexOf(b.gem); });
    const twinOf = new Map(gems.map(function (t) { return [t.gem, t.twin]; }));
    try {
      gems.forEach(function (t) {                          // behind and in front of the same things as the gem was
        let at = 0;
        for (let i = all.order.indexOf(t.gem) - 1; i >= 0 && !at; i--) {
          at = layer.children.indexOf(twinOf.get(all.order[i]) || all.order[i]) + 1;
        }
        layer.addChildAt(t.twin, at);
        syncTextures(t.twin);
        t.twin.updateTransform();                          // rendering uses the places of the last update, and it was not there
      });
      return fn();
    } finally {
      gems.forEach(function (t) { if (t.twin.parent === layer) layer.removeChild(t.twin); });
    }
  }

  // The game explains itself in a layer of texts (only level 1 of the training levels has any). A text fades in when either character walks
  // into its area, which tells where the partner is. So no student ever sees that layer, whoever is there.
  function withoutHints(s, fn) {
    const was = ((s.root && s.root.children) || []).filter(function (l) { return l.name === "tutorial"; })
      .map(function (l) { return [l, l.visible]; });
    was.forEach(function (w) { w[0].visible = false; });
    try { return fn(); } finally { was.forEach(function (w) { w[0].visible = w[1]; }); }
  }

  // Some gates (platforms) slide into the rock when they open and are then drawn behind it. The teacher knows how they stand and says so, so
  // the student has to see it: every gate is drawn once more, half transparent, right above the rock and below all that is in front of it.
  // Where nothing covers a gate this changes nothing but its soft edges. A gate that withMechanismFog hides is not drawn here either.
  const BURIED_ALPHA = 0.5;
  function withBuriedGates(s, fn) {
    const layers = (s.game && s.game.layers) || {}, rock = layers.ground, root = rock && rock.parent;
    const gates = !root ? [] : s.objects.filter(function (o) {
      return o && o.options && o.options.type === "platform" && o.sprite && o.sprite.parent === layers.underGround && o.sprite.visible;
    }).map(function (o) { return o.sprite; });
    if (!gates.length) return fn();
    const fade = function (v, by) { v.worldAlpha *= by; (v.children || []).forEach(function (c) { fade(c, by); }); };
    const over = new window.PIXI.DisplayObjectContainer();
    over.updateTransform = function () {};                 // it has no place of its own: the gates are drawn where they are
    ["_renderCanvas", "_renderWebGL"].forEach(function (draw) {
      over[draw] = function (session, matrix) {
        gates.forEach(function (v) {
          fade(v, BURIED_ALPHA);
          try { v[draw](session, matrix); } finally { fade(v, 1 / BURIED_ALPHA); }
        });
      };
    });
    const at = root.children.indexOf(rock) + 1;
    root.children.splice(at, 0, over);                     // not addChildAt: no event, no change to the game's own bookkeeping
    try { return fn(); } finally { root.children.splice(root.children.indexOf(over), 1); }
  }

  // What the student who plays `egoRole` is shown, apart from the partner itself.
  function asSeenBy(s, egoRole, fogCfg, fn) {
    withMechanismFog(s, egoRole, fogCfg, function () {
      withPartnerGems(s, egoRole, function () { withoutHints(s, function () { withBuriedGates(s, fn); }); });
    });
  }

  // The body whose place counts for a device, as bodyOf() in batch_rollout.js.
  function bodyOf(o) {
    const b = o.body || (o.sprite && o.sprite.body) || (o.platform && o.platform.body) || null, j = o.joint;
    if (b && b.data) return b.data;
    if (!j || o.platform1) return null;
    return j.m_bodyB && j.m_bodyB.m_type !== 0 ? j.m_bodyB : j.m_bodyA && j.m_bodyA.m_type !== 0 ? j.m_bodyA : null;
  }

  // Everything drawn for a device: its own display objects, its lights, and the sprites its joint moves (a roman has no other).
  function drawnParts(o) {
    const parts = new Set();
    const add = function (v) {
      if (v && typeof v === "object" && typeof v.visible === "boolean" && v.worldTransform && v.parent) parts.add(v);
    };
    Object.keys(o).forEach(function (k) { if (k !== "parent") add(o[k]); });       // o.parent is the world
    (o.lights || []).forEach(add);
    if (o.joint) [o.joint.m_bodyA, o.joint.m_bodyB].forEach(function (b) { if (b && b.m_type !== 0 && b.parent) add(b.parent.sprite); });
    return parts;
  }

  // Mech I (mask_remote_partner_signals) and Mech II (fog_enabled): a character does not see mechanisms more than R from itself,
  // nor how far its partner's door is open. The same devices disappear as in observeV2() in batch_rollout.js, by the same
  // distances and the same list of types, so that picture, teacher observation and messages hide the same things. So does what the
  // scenario hides from this character however near it is (cfg.hidden, hiddenFrom() there), of whatever type it is.
  // Zero pixel painting or ghost artifacts: strictly toggles visible (and the lamp in dark levels) and restores in finally.
  function withMechanismFog(s, egoRole, cfg, fn) {
    if (!cfg || !(cfg.fog_enabled || cfg.mask_remote_partner_signals) || !s || !Array.isArray(s.objects)) return fn();
    const ego = egoRole === "fb" ? s.pers1 : s.pers2;
    const eb = ego && ego.body && ego.body.data;
    if (!eb) return fn();
    const ex = -eb.m_xf.p.x * 32, ey = -eb.m_xf.p.y * 32;
    const radiusPx = typeof cfg.fog_radius_px === "number"
      ? cfg.fog_radius_px
      : (cfg.fog_radius_tiles || 6) * 32;
    const types = new Set(cfg.fog_dynamic_types || DEFAULT_FOG_TYPES);
    const far = function (x, y) { return Math.hypot(x - ex, y - ey) > radiusPx; };

    const h = cfg.hidden ? cfg.hidden[egoRole] : null;
    const untold = function (o) {
      const p = o.options.properties || {}, grp = p.group == null ? NaN : parseInt(p.group, 10);
      return !!h && !Number.isNaN(grp) && (h.all.indexOf(grp) >= 0 || (o.signal == null && h.gates.indexOf(grp) >= 0));
    };

    const hidden = [], lamps = [];
    s.objects.forEach(function (o) {
      if (!o || !o.options) return;
      const b = bodyOf(o);
      if (!untold(o) && !(types.has(o.options.type) && (b ? far(-b.m_xf.p.x * 32, -b.m_xf.p.y * 32) : far(o.options.x, o.options.y)))) return;
      drawnParts(o).forEach(function (v) { hidden.push([v, v.visible]); });
      if (typeof o.drawDarkMask === "function") lamps.push([o, o.drawDarkMask, Object.prototype.hasOwnProperty.call(o, "drawDarkMask")]);
    });
    const other = egoRole === "fb" ? s.door2 : s.door1;
    if (other && other.sprite && far(other.sprite.x, other.sprite.y)) hidden.push([other.sprite, other.sprite.visible]);

    const dark = lamps.length && s.darknessBmd && typeof s.updateDarkness === "function";
    hidden.forEach(function (h) { h[0].visible = false; });
    if (dark) { lamps.forEach(function (l) { l[0].drawDarkMask = function () {}; }); s.updateDarkness(s.darknessBmd); }
    try {
      return fn();
    } finally {
      for (let i = hidden.length - 1; i >= 0; i--) hidden[i][0].visible = hidden[i][1];
      if (dark) {
        lamps.forEach(function (l) { if (l[2]) l[0].drawDarkMask = l[1]; else delete l[0].drawDarkMask; });
        s.updateDarkness(s.darknessBmd);
      }
    }
  }

  function bounds(sprite) {
    try {
      const b = sprite.getBounds();
      return [b.x, b.y, b.width, b.height];
    } catch (_e) { return null; }
  }

  // Compute clamped 1:1 native pixel crop [x0, y0, size, size] centered on ego in canvas pixel coordinates.
  function egoCropRect(s, role, cw, ch, cropSize) {
    const sz = cropSize || EGO_SIZE;
    const pers = role === "fb" ? s.pers1 : s.pers2;
    const sp = pers && pers.sprite;
    let cx = cw / 2, cy = ch / 2;
    if (sp) {
      const b = bounds(sp);
      if (b && isFinite(b[0]) && isFinite(b[1]) && b[2] >= 0 && b[3] >= 0) {
        cx = b[0] + b[2] * 0.5;
        cy = b[1] + b[3] * 0.5;
      } else if (typeof sp.x === "number" && typeof sp.y === "number") {
        // Fallback: map Forest Temple 1248x928 world coordinates into de-letterboxed viewport
        const vx0 = Math.round(VIEWPORT_BOX_REF[0] * cw / VIEWPORT_REF_W);
        const vw = Math.round(VIEWPORT_BOX_REF[2] * cw / VIEWPORT_REF_W);
        cx = vx0 + (sp.x / 1248) * vw;
        cy = (sp.y / 928) * ch;
      }
    }
    const maxX = Math.max(0, cw - sz);
    const maxY = Math.max(0, ch - sz);
    const x0 = Math.max(0, Math.min(maxX, Math.round(cx - sz * 0.5)));
    const y0 = Math.max(0, Math.min(maxY, Math.round(cy - sz * 0.5)));
    return [x0, y0, Math.min(sz, cw), Math.min(sz, ch)];
  }

  function viewportRect(cw, ch) {
    const x0 = Math.round(VIEWPORT_BOX_REF[0] * cw / VIEWPORT_REF_W);
    const y0 = Math.round(VIEWPORT_BOX_REF[1] * ch / VIEWPORT_REF_H);
    const w = Math.min(cw - x0, Math.round(VIEWPORT_BOX_REF[2] * cw / VIEWPORT_REF_W));
    const h = Math.min(ch - y0, Math.round(VIEWPORT_BOX_REF[3] * ch / VIEWPORT_REF_H));
    return [x0, y0, w, h];
  }

  // ---------------------------------------------------------------- Mech I & Mech II runtime hooks

  function setConflictConfig(cfg) {
    watchGems(level());                                    // every environment calls this before the first step
    const prev = Object.assign({}, conflictCfg);
    if (!cfg || typeof cfg !== "object") {
      conflictCfg = Object.assign({}, prev, {
        mechanism: "none",
        private_delay_fb: 0,
        private_delay_wg: 0,
        mask_remote_partner_signals: false,
        fog_enabled: false,
        phase_theta: "A",
        flip_groups: [],
        group_phase_overrides: {},
        hiding_rule: "plain-fog",
        hidden: null,
      });
    } else {
      const rTiles = cfg.fog_radius_tiles != null ? Number(cfg.fog_radius_tiles) : 6;
      conflictCfg = {
        level: cfg.level != null ? Number(cfg.level) : null,
        mechanism: cfg.mechanism || "none",
        occlude_partner: cfg.occlude_partner !== false,
        private_delay_fb: Math.max(0, Number(cfg.private_delay_fb || 0)),
        private_delay_wg: Math.max(0, Number(cfg.private_delay_wg || 0)),
        delayed_role: cfg.delayed_role || null,
        detour_variant: cfg.detour_variant || null,
        mask_remote_partner_signals: !!cfg.mask_remote_partner_signals,
        fog_enabled: !!cfg.fog_enabled,
        fog_radius_tiles: rTiles,
        fog_radius_px: cfg.fog_radius_px != null ? Number(cfg.fog_radius_px) : rTiles * 32,
        phase_theta: cfg.phase_theta || "A",
        flip_groups: Array.isArray(cfg.flip_groups) ? cfg.flip_groups.map(Number) : [],
        group_phase_overrides: cfg.group_phase_overrides && typeof cfg.group_phase_overrides === "object"
          ? Object.assign({}, cfg.group_phase_overrides)
          : {},
        fog_dynamic_types: Array.isArray(cfg.fog_dynamic_types) && cfg.fog_dynamic_types.length
          ? cfg.fog_dynamic_types.slice()
          : Array.from(DEFAULT_FOG_TYPES),
        hiding_rule: cfg.hiding_rule || "plain-fog",
        hidden: cfg.hidden || null,
      };
    }
    return Object.assign({}, conflictCfg);
  }

  function isRoleFrozen(role, stepIdx) {
    const t = Number(stepIdx || 0);
    if (role === "fb") return t < (conflictCfg.private_delay_fb || 0);
    if (role === "wg") return t < (conflictCfg.private_delay_wg || 0);
    return false;
  }

  function applyPrivateFreeze(stepIdx) {
    const s = level();
    if (!s) return { fb: false, wg: false };
    const frozen = { fb: isRoleFrozen("fb", stepIdx), wg: isRoleFrozen("wg", stepIdx) };
    [["fb", s.pers1], ["wg", s.pers2]].forEach(function (pair) {
      const role = pair[0], p = pair[1];
      if (!frozen[role] || !p) return;
      if (p.cursors) {
        ["up", "left", "right", "down"].forEach(function (k) {
          if (p.cursors[k]) p.cursors[k].isDown = false;
        });
      }
      if (typeof p.currentRunForce === "number") p.currentRunForce = 0;
    });
    return frozen;
  }

  function applyInitialPhaseFlip(cfgOverride, force) {
    const cfg = cfgOverride ? setConflictConfig(cfgOverride) : conflictCfg;
    const s = level();
    if (!s || !Array.isArray(s.objects)) {
      return { applied: false, reason: "no_level", theta: cfg.phase_theta, flipped_groups: [], touched_devices: 0 };
    }
    if (s.__semaPhaseFlipped && !force) {
      return { applied: false, reason: "already_applied", theta: cfg.phase_theta,
               flipped_groups: cfg.flip_groups.slice(), touched_devices: 0 };
    }
    const flipSet = new Set();
    (cfg.flip_groups || []).forEach(function (g) { flipSet.add(String(g)); });
    Object.keys(cfg.group_phase_overrides || {}).forEach(function (g) {
      if (Number(cfg.group_phase_overrides[g]) === 1) flipSet.add(String(g));
    });
    if (cfg.phase_theta !== "B" || flipSet.size === 0) {
      s.__semaPhaseFlipped = true;
      return { applied: false, reason: "nominal_phase_A", theta: cfg.phase_theta,
               flipped_groups: [], touched_devices: 0 };
    }
    const touched = window.__semaInvertGroups(s, Array.from(flipSet));
    s.__semaPhaseFlipped = true;
    return {
      applied: touched > 0,
      theta: cfg.phase_theta,
      flipped_groups: Array.from(flipSet),
      touched_devices: touched,
    };
  }

  // ---------------------------------------------------------------- JPEG worker
  // Handles both legacy `capture3` (`d.items` with global `d.tw, d.th`) and v3.1 `captureDual`
  // (`d.sources` + `d.outputs` supporting crop/resize and side-by-side 704x320 concat).
  const WORKER_SRC = `
    const surfaces = new Map();
    function getCtx(w, h, smooth) {
      const key = w + "x" + h;
      let entry = surfaces.get(key);
      if (!entry) {
        const oc = new OffscreenCanvas(w, h);
        const ctx = oc.getContext("2d", { willReadFrequently: true });
        entry = { oc, ctx };
        surfaces.set(key, entry);
      }
      entry.ctx.imageSmoothingEnabled = !!smooth;
      if (smooth && "imageSmoothingQuality" in entry.ctx) entry.ctx.imageSmoothingQuality = "high";
      return entry;
    }
    function toSourceCanvas(it) {
      if (it.bitmap) return { src: it.bitmap, w: it.bitmap.width, h: it.bitmap.height, close: () => it.bitmap.close() };
      const w = it.w, h = it.h, row = w * 4;
      const src = new Uint8ClampedArray(it.px), img = new ImageData(w, h);
      for (let y = 0; y < h; y++) img.data.set(src.subarray((h - 1 - y) * row, (h - y) * row), y * row);
      const entry = getCtx(w, h, false);
      entry.ctx.putImageData(img, 0, 0);
      return { src: entry.oc, w: w, h: h, close: () => {} };
    }
    async function encodeCanvas(oc, q) {
      const blob = await oc.convertToBlob({ type: "image/jpeg", quality: q });
      return new FileReaderSync().readAsDataURL(blob).split(",", 2)[1];
    }
    onmessage = async function (e) {
      const d = e.data, out = {};
      try {
        if (d.outputs) {
          const srcs = {};
          for (const k of Object.keys(d.sources)) srcs[k] = toSourceCanvas(d.sources[k]);
          try {
            for (const spec of d.outputs) {
              if (spec.kind === "crop_resize") {
                const s = srcs[spec.src];
                const [sx, sy, sw, sh] = spec.crop;
                const entry = getCtx(spec.dw, spec.dh, spec.smooth);
                entry.ctx.fillStyle = "#000000";
                entry.ctx.fillRect(0, 0, spec.dw, spec.dh);
                entry.ctx.drawImage(s.src, sx, sy, sw, sh, 0, 0, spec.dw, spec.dh);
                out[spec.name] = await encodeCanvas(entry.oc, d.q);
              } else if (spec.kind === "concat_704x320") {
                const s = srcs[spec.src];
                const [gx, gy, gw, gh] = spec.globalCrop;
                const [ex, ey, ew, eh] = spec.egoCrop;
                const entry = getCtx(spec.dw, spec.dh, true);
                entry.ctx.fillStyle = "#000000";
                entry.ctx.fillRect(0, 0, spec.dw, spec.dh);
                entry.ctx.imageSmoothingEnabled = true;
                entry.ctx.drawImage(s.src, gx, gy, gw, gh, 0, 0, spec.globalW, spec.globalH);
                // 1:1 native pixel ego crop placed on the right without rescaling
                entry.ctx.imageSmoothingEnabled = false;
                const yOff = Math.floor((spec.dh - eh) / 2);
                entry.ctx.drawImage(s.src, ex, ey, ew, eh, spec.globalW, yOff, ew, eh);
                out[spec.name] = await encodeCanvas(entry.oc, d.q);
              }
            }
          } finally {
            for (const k of Object.keys(srcs)) srcs[k].close();
          }
        } else {
          // Legacy capture3 path
          for (const k of Object.keys(d.items)) {
            const it = d.items[k];
            const s = toSourceCanvas(it);
            const tw = d.tw || s.w, th = d.th || s.h;
            const entry = getCtx(tw, th, false);
            entry.ctx.drawImage(s.src, 0, 0, tw, th);
            s.close();
            out[k] = await encodeCanvas(entry.oc, d.q);
          }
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
  function encodeDual(sources, outputs, q) {
    const id = ++jobId;
    const transfer = Object.values(sources).map(function (it) { return it.bitmap || it.px; });
    return new Promise(function (resolve, reject) {
      jobs.set(id, { resolve: resolve, reject: reject });
      encoder().postMessage({ id: id, sources: sources, outputs: outputs, q: q }, transfer);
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

  // Legacy capture3: snapshot full, hide_wg, hide_fb (respects the masking of Mech I and II set in conflictCfg).
  function capture3(quality, mode, size) {
    const g = game(), s = level();
    if (!g || !s || !s.pers1 || !s.pers2) return null;
    const r = g.renderer, c = g.canvas, q = quality == null ? 0.90 : quality;
    const pixels = mode === "pixels" && !!r.gl;
    const t0 = now();
    const snaps = {};
    const snap = function (k) { snaps[k] = pixels ? readPixels(g) : createImageBitmap(c); };
    snap("full");
    withHidden(s, "wg", function () {
      asSeenBy(s, "fb", conflictCfg, function () { r.render(g.stage); snap("hide_wg"); });
    });
    withHidden(s, "fb", function () {
      asSeenBy(s, "wg", conflictCfg, function () { r.render(g.stage); snap("hide_fb"); });
    });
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

  // The engine shows another animation frame by changing the sprite's Texture object in place, and snapshot.js keeps
  // textures by reference: after a restore the physics is back but levers, platforms, doors and characters are still
  // drawn as in the state that was left. sprite._frame is restored, so apply it again. No effect without a restore.
  // A restore also turns cached bitmaps off, which changes the edges of the texts in level 1: never draw from them here.
  function syncTextures(o) {
    if (o._cacheAsBitmap === true) {
      o._cacheAsBitmap = false;
      o.updateTransform();                                 // what is inside a cached bitmap was not kept up to date
    }
    if (o._frame && o.texture && typeof o.setFrame === "function") o.setFrame(o._frame);
    const kids = o.children;
    if (kids) for (let i = 0; i < kids.length; i++) syncTextures(kids[i]);
  }

  // Translucent parts of the interface blend with what the canvas held before, so without clearing the same state
  // gives slightly different pixels every time (twin branches are compared by image hash).
  function cleanRender(g) {
    const gl = g.renderer.gl;
    if (gl) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    g.renderer.render(g.stage);
  }

  // The game's camera zooms out by up to 6% when the two characters are far apart, so the framing alone tells where a hidden
  // partner is. Draw with the framing the game has while they are close: the whole map, centred.
  function withFixedCamera(g, s, on, fn) {
    const r = s.root, size = s.size || { width: 1248, height: 928 };
    if (!on || !r) return fn();
    const was = [r.x, r.y, r.scale.x, r.scale.y];
    r.scale.x = r.scale.y = CAMERA_SCALE;
    r.x = -size.width / 2 * CAMERA_SCALE; r.y = -size.height / 2 * CAMERA_SCALE;
    try {
      g.stage.updateTransform();                           // bounds() reads the transforms
      return fn();
    } finally {
      r.x = was[0]; r.y = was[1]; r.scale.x = was[2]; r.scale.y = was[3];
      g.stage.updateTransform();
    }
  }

  // SEMA v3.1 uniform dual-scale capture:
  //   Global_t: de-letterboxed viewport resized to 448x320 (140 visual tokens)
  //   Ego_t:    256x256 1:1 native pixel crop centered on ego (64 visual tokens, zero rescaling)
  //   Optional: 704x320 side-by-side concat single-image mode (Section 4.2 linear probe)
  function captureDual(opts) {
    const g = game(), s = level();
    if (!g || !s || !s.pers1 || !s.pers2) return null;
    const o = opts || {};
    const q = o.quality == null ? 0.90 : Number(o.quality);
    const r = g.renderer, c = g.canvas;
    const cw = c.width, ch = c.height;
    const pixels = o.mode === "pixels" && !!r.gl;
    const occlude = o.occlude !== undefined ? !!o.occlude : !!conflictCfg.occlude_partner;
    const fogCfg = o.fog_config ? Object.assign({}, conflictCfg, o.fog_config) : conflictCfg;
    const includeFull = !!o.includeFull;
    const includeConcat = !!o.concat;
    const includeSplit = o.split !== false;
    const globalW = o.globalW || GLOBAL_W;
    const globalH = o.globalH || GLOBAL_H;
    const egoSize = o.egoSize || EGO_SIZE;

    const vp = viewportRect(cw, ch);
    let cropWg, cropFb, spriteBounds;

    const t0 = now();
    const snaps = {};
    const snap = function (k) { snaps[k] = pixels ? readPixels(g) : createImageBitmap(c); };
    syncTextures(g.stage);
    withFixedCamera(g, s, occlude, function () {
      cropWg = egoCropRect(s, "wg", cw, ch, egoSize);
      cropFb = egoCropRect(s, "fb", cw, ch, egoSize);
      spriteBounds = { fb: bounds(s.pers1.sprite), wg: bounds(s.pers2.sprite) };
      if (includeFull) { cleanRender(g); snap("full"); }

      // Watergirl view (hide Fireboy when occluded; mask what is far from Watergirl)
      withHidden(s, occlude ? "fb" : null, function () {
        asSeenBy(s, "wg", fogCfg, function () { cleanRender(g); snap("wg"); });
      });
      // Fireboy view (hide Watergirl when occluded; mask what is far from Fireboy)
      withHidden(s, occlude ? "wg" : null, function () {
        asSeenBy(s, "fb", fogCfg, function () { cleanRender(g); snap("fb"); });
      });
    });
    cleanRender(g);
    const t1 = now();

    const outputs = [];
    if (includeFull) {
      outputs.push({ name: "full", kind: "crop_resize", src: "full", crop: vp, dw: globalW, dh: globalH, smooth: true });
    }
    if (includeSplit) {
      outputs.push({ name: "global_wg", kind: "crop_resize", src: "wg", crop: vp, dw: globalW, dh: globalH, smooth: true });
      outputs.push({ name: "ego_wg", kind: "crop_resize", src: "wg", crop: cropWg, dw: egoSize, dh: egoSize, smooth: false });
      outputs.push({ name: "global_fb", kind: "crop_resize", src: "fb", crop: vp, dw: globalW, dh: globalH, smooth: true });
      outputs.push({ name: "ego_fb", kind: "crop_resize", src: "fb", crop: cropFb, dw: egoSize, dh: egoSize, smooth: false });
    }
    if (includeConcat) {
      outputs.push({
        name: "concat_wg", kind: "concat_704x320", src: "wg",
        globalCrop: vp, egoCrop: cropWg, globalW: globalW, globalH: globalH,
        dw: globalW + egoSize, dh: Math.max(globalH, egoSize),
      });
      outputs.push({
        name: "concat_fb", kind: "concat_704x320", src: "fb",
        globalCrop: vp, egoCrop: cropFb, globalW: globalW, globalH: globalH,
        dw: globalW + egoSize, dh: Math.max(globalH, egoSize),
      });
    }

    const srcKeys = Object.keys(snaps);
    const frames = Promise.all(srcKeys.map(function (k) { return snaps[k]; })).then(function (vals) {
      const sources = {};
      srcKeys.forEach(function (k, i) { sources[k] = pixels ? vals[i] : { bitmap: vals[i] }; });
      return encodeDual(sources, outputs, q);
    });

    return {
      t: t0,
      sync_ms: t1 - t0,
      canvas: [cw, ch],
      viewport: vp,
      ego_crops: { wg: cropWg, fb: cropFb },
      renderType: g.renderType,
      mode: pixels ? "pixels" : "bitmap",
      fog_enabled: !!fogCfg.fog_enabled,
      mask_remote_partner_signals: !!fogCfg.mask_remote_partner_signals,
      sprite_bounds: spriteBounds,
      frames: frames,
    };
  }

  // ---------------------------------------------------------------- clock
  const steps = [];
  const ENCODE_TIMEOUT_MS = 10000;
  let timer = null, running = false, stepIdx = 0, t0 = 0, cfg = null;

  function getState() {
    try { return window.gameAPI && window.gameAPI.getState ? window.gameAPI.getState() : null; }
    catch (_e) { return null; }
  }
  function getMechanisms() {
    try {
      if (typeof window.__semaMechanisms === "function") return window.__semaMechanisms();
      return window.gameAPI && window.gameAPI.getMechanisms ? window.gameAPI.getMechanisms() : null;
    } catch (_e) { return null; }
  }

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
      t_scheduled: t0 + stepIdx * cfg.intervalMs,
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
      setTimeout(function () {
        if (rec.frames === null) { rec.error = "encode timeout"; rec.frames = {}; }
      }, ENCODE_TIMEOUT_MS);
    } else {
      rec.frames = {};
    }
    stepIdx += 1;
    let delay = t0 + stepIdx * cfg.intervalMs - now();
    if (delay < 0) { t0 -= delay; delay = 0; }
    timer = setTimeout(tick, delay);
  }

  async function captureDualAsync(opts) {
    const cap = captureDual(opts);
    if (!cap) return null;
    const f = await cap.frames;
    return {
      t: cap.t,
      sync_ms: cap.sync_ms,
      canvas: cap.canvas,
      viewport: cap.viewport,
      ego_crops: cap.ego_crops,
      renderType: cap.renderType,
      mode: cap.mode,
      fog_enabled: cap.fog_enabled,
      sprite_bounds: cap.sprite_bounds,
      frames: f,
    };
  }

  window.__semaRec = {
    version: "0.5-v3.2",
    images: "partner-gems-no-hints/decider-is-blind-v1/buried-gates-v1",                                // prompt_contract.IMAGES
    constants: {
      GLOBAL_W: GLOBAL_W,
      GLOBAL_H: GLOBAL_H,
      EGO_SIZE: EGO_SIZE,
      CONCAT_W: CONCAT_W,
      CONCAT_H: CONCAT_H,
      FOG_RADIUS_PX: DEFAULT_FOG_RADIUS_PX,
    },
    setAbortCode: function (code) { abortCode = code; },
    abortRequested: function () { return abortRequested; },
    setConflictConfig: setConflictConfig,
    getConflictConfig: function () { return Object.assign({}, conflictCfg); },
    isRoleFrozen: isRoleFrozen,
    applyPrivateFreeze: applyPrivateFreeze,
    applyInitialPhaseFlip: applyInitialPhaseFlip,
    start: function (opts) {
      cfg = Object.assign({ intervalMs: 200, jpegQuality: 0.90, encode: "bitmap" }, opts || {});
      hookKills(level());
      watchGems(level());
      running = true; stepIdx = 0; abortRequested = false; t0 = now();
      steps.length = 0;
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
    captureDual: captureDualAsync,
    captureDualScale: captureDualAsync,
    heldNow: function () { return Array.from(held); },
    arm: function () { const lv = level(); hookKills(lv); return dyingFlags(lv); },
    debug: function () { return { pendingEncodes: jobs.size, worker: !!worker, workerError: lastWorkerError, conflictCfg: conflictCfg }; },
  };
})();
