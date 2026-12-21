"""Probe the game's mechanism objects for one level (step 5, before extending getMechanisms).

    .venv/bin/python tools/probe_devices.py --level 5                 # 45 s; trigger every mechanism by hand
    .venv/bin/python tools/probe_devices.py --level 19 --seconds 60

Opens the level in the same browser setup as record_demo.py and looks for:
  - window.Devices (the device classes the game registers: Lever, Pusher, MovingPlatform, Pulley, ...)
  - the MechManager instance (the object holding `deviceGroups`: Tiled group id -> devices)
  - every device instance reachable from the level state, classified with instanceof window.Devices.*

Then it snapshots every device each 0.5 s while you play: triggers (lever / button) and everything they move.
Play both characters and touch every lever, button, pulley, seesaw, box and ball at least once.

Output: results/demos/_probe/level_NN.json
  classes        device class names found on window.Devices
  manager_path   where the MechManager sits in the level state
  level_keys     top-level keys of the level state with their value types
  devices[]      path, class, group, options (type, x, y, properties), field names, first snapshot
  changes[]      [t_s, device index, field, value] for every field that changed between snapshots
and prints, per class, which fields changed — that is what getMechanisms() should report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_demo import GAME_NAME, ROOT, free_port, make_manager, new_episode  # noqa: E402

PROBE_JS = r"""
() => {
  const g = window.__fbwg_game || (window.Phaser && Phaser.GAMES && Phaser.GAMES[0]);
  if (!g) return {error: "no game object"};
  const s = g.state.getCurrentState();
  if (!s) return {error: "no current state"};
  const D = window.Devices || {};
  // specific classes first, base classes last, so instanceof picks the most specific one
  const BASE = ["BoxPrototype", "BoxedDevice", "Device"];
  const order = Object.keys(D).filter(n => typeof D[n] === "function" && !BASE.includes(n)).concat(
    BASE.filter(n => typeof D[n] === "function"));
  const cls = o => { for (const n of order) { try { if (o instanceof D[n]) return n; } catch (e) {} } return null; };
  const SKIP = new Set(["game", "world", "stage", "parent", "cache", "load", "physics", "camera", "input",
                        "sound", "tweens", "time", "add", "make", "scale", "particles", "rnd", "math", "net",
                        "debug", "plugins", "state", "children", "texture", "_frame", "filters", "lights"]);
  const seen = new Set(), found = [];
  let manager = null, managerPath = null;
  const walk = (o, path, depth) => {
    if (!o || typeof o !== "object" || seen.has(o) || depth > 4) return;
    seen.add(o);
    if (o.deviceGroups && typeof o.deviceGroups === "object" && !manager) { manager = o; managerPath = path; }
    const c = cls(o);
    if (c) { found.push({path: path, cls: c, obj: o}); return; }
    if (Array.isArray(o)) { o.slice(0, 400).forEach((v, i) => walk(v, path + "[" + i + "]", depth + 1)); return; }
    for (const k of Object.keys(o)) {
      if (SKIP.has(k)) continue;
      let v; try { v = o[k]; } catch (e) { continue; }
      walk(v, path + "." + k, depth + 1);
    }
  };
  walk(s, "state", 0);
  if (manager) {
    for (const gid of Object.keys(manager.deviceGroups)) {
      manager.deviceGroups[gid].forEach((o, i) => {
        if (!found.some(f => f.obj === o)) found.push({path: managerPath + ".deviceGroups[" + gid + "][" + i + "]", cls: cls(o) || "?", obj: o});
      });
    }
  }
  window.__semaProbe = found;
  const levelKeys = {};
  for (const k of Object.keys(s)) { let v; try { v = s[k]; } catch (e) { continue; }
    levelKeys[k] = Array.isArray(v) ? "array[" + v.length + "]" : (v === null ? "null" : typeof v); }
  const safe = v => { try { return JSON.parse(JSON.stringify(v)); } catch (e) { return String(v); } };
  return {
    classes: Object.keys(D),
    manager_path: managerPath,
    groups: manager ? Object.fromEntries(Object.entries(manager.deviceGroups).map(([k, v]) => [k, v.length])) : null,
    level_keys: levelKeys,
    devices: found.map(f => ({
      path: f.path, cls: f.cls,
      group: f.obj.options && f.obj.options.properties ? f.obj.options.properties.group : null,
      has_signal: f.obj.signal != null,
      options: f.obj.options ? {type: f.obj.options.type, x: f.obj.options.x, y: f.obj.options.y,
                                width: f.obj.options.width, height: f.obj.options.height,
                                properties: safe(f.obj.options.properties)} : null,
      fields: Object.keys(f.obj).map(k => { let v; try { v = f.obj[k]; } catch (e) { return k + ":?"; }
        return k + ":" + (Array.isArray(v) ? "array" : v === null ? "null" : typeof v); }),
    })),
  };
}
"""

SNAP_JS = r"""
() => {
  const r = v => (typeof v === "number" ? Math.round(v * 1000) / 1000 : v);
  return (window.__semaProbe || []).map(f => {
    const o = f.obj, out = {};
    for (const k of Object.keys(o)) {
      let v; try { v = o[k]; } catch (e) { continue; }
      if (typeof v === "number" || typeof v === "boolean" || typeof v === "string") out[k] = r(v);
    }
    for (const sk of ["sprite", "platform1", "platform2", "plat1", "plat2", "base1", "base2"]) {
      const sp = o[sk];
      if (sp && typeof sp === "object" && "x" in sp) out[sk] = [r(sp.x), r(sp.y), r(sp.angle || 0)];
    }
    for (const bk of ["body", "body1", "body2", "platformBody", "boxBody"]) {
      const b = o[bk];
      try { if (b && b.GetPosition) { const p = b.GetPosition(); out[bk] = [r(p.x), r(p.y), r(b.GetAngle ? b.GetAngle() : 0)]; } } catch (e) {}
    }
    try { if (o.joint && o.joint.GetJointAngleRadians) out.jointAngle = r(o.joint.GetJointAngleRadians()); } catch (e) {}
    try { if (o.joint && o.joint.GetJointTranslation) out.jointTranslation = r(o.joint.GetJointTranslation()); } catch (e) {}
    return out;
  });
}
"""


def diff(prev: list[dict], cur: list[dict], t: float) -> list[list]:
    out = []
    for i, (a, b) in enumerate(zip(prev, cur)):
        for k, v in b.items():
            if a.get(k) != v:
                out.append([round(t, 2), i, k, v])
    return out


async def main_async(args) -> int:
    from env.game_launcher import GameLauncher, append_url_suffix

    launcher = GameLauncher(GAME_NAME, port=args.port or free_port())
    url = append_url_suffix(launcher.start(), f"?level={args.level}")
    mgr = make_manager(url, None, 1280, 720)
    out_dir = ROOT / "results" / "demos" / "_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"level_{args.level:02d}.json"
    try:
        await new_episode(mgr, url, first=True)
        await asyncio.sleep(1.5)  # let the level finish building its devices
        info = await mgr.page.evaluate(PROBE_JS)
        if info.get("error"):
            print("probe failed:", info["error"])
            return 1
        print(f"{len(info['devices'])} devices, manager at {info['manager_path']}, groups {info['groups']}")
        print(f"Now play for {args.seconds:.0f} s: touch every lever, button, pulley, seesaw, box and ball.", flush=True)
        prev = await mgr.page.evaluate(SNAP_JS)
        info["first_snapshot"] = prev
        changes, t0 = [], time.monotonic()
        while time.monotonic() - t0 < args.seconds:
            await asyncio.sleep(0.5)
            cur = await mgr.page.evaluate(SNAP_JS)
            changes += diff(prev, cur, time.monotonic() - t0)
            prev = cur
        info["changes"] = changes
        out.write_text(json.dumps(info, ensure_ascii=False, indent=1))
        by_cls: dict[str, set] = {}
        for _, i, k, _v in changes:
            by_cls.setdefault(info["devices"][i]["cls"], set()).add(k)
        print(f"wrote {out}")
        for d in sorted({d["cls"] for d in info["devices"]}):
            n = sum(x["cls"] == d for x in info["devices"])
            print(f"  {d:<16} x{n:<3} changed: {', '.join(sorted(by_cls.get(d, []))) or '-'}")
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        try:
            await mgr.close()
        finally:
            launcher.stop()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--seconds", type=float, default=45.0)
    p.add_argument("--port", type=int, default=None)
    return asyncio.run(main_async(p.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
