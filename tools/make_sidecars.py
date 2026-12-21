"""Draft per-level sidecars from the Tiled maps (step 5, Q23/Q47/Q55/Q59).

    python3 tools/make_sidecars.py                    # all 32 levels -> configs/sidecars/level_NN.json
    python3 tools/make_sidecars.py --check-probe      # also match device ids against results/demos/_probe/*.json

Stdlib only. A sidecar is the static description of one level that runtime code (getMechanisms() snapshots from
tools/recorder/mechanisms.js), message anchoring and R_task all join against:

  level, split (train / holdout), par_s, step_cap        temple.json; step cap = max(300, 10 x par) (Q70)
  spawn {fb, wg}, exits {fb, wg}, diamonds {fb, wg, silver}
  devices[]   id, type, role (trigger | receiver | free), group, x, y (game px, the device's centre — the same
              numbers mechanisms.js puts in its ids), props, and for receivers the open target:
              open_dx, open_dy (px) for sliding platforms, open_dtheta (deg) for rotating bars
  groups{}    group -> {triggers: [ids], receivers: [ids]}
  events[]    milestone candidates: group_on (any trigger of the group on), group_open (every receiver of the group
              has moved >= 90 % of its travel: "path open", the DONE anchor of rule 3), pulley_used, exit_fb, exit_wg.
              Each has `detect`, evaluated on mechanisms snapshots by sidecar_events.py-style code.
  stuck_points[]   empty in the draft; mined from demos by tools/stuck_points.py (who waits near which receiver until
                   its group opens) and kept when this script regenerates the file
  status      "draft-v0"

Coordinates. The game builds every device from its Tiled object and keeps the object's centre in options.x/y:
rectangles (platforms) x + w/2, y + h/2; tile objects (levers, buttons, fans, boxes; Tiled anchors them bottom-left)
the bottom-left corner plus (w/2, -h/2) rotated by the object's rotation; polylines (pulleys, hanging boards) x, y.
Balls are the exception (physics offset): match them by type and nearest position.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld/games/gameworld-games/benchmark/12_fireboy-and-watergirl"
OUT = ROOT / "configs" / "sidecars"
PROBE = ROOT / "results" / "demos" / "_probe"
HOLDOUT = {10, 13, 14, 18, 22, 25, 29, 32}           # Q65
TILE = 32
TRIGGERS = {"lever", "pusher", "timedpusher", "lightpusher"}
RECEIVERS = {"platform", "wind"}                   # grouped devices driven by their group's triggers
# Defaults the game fills in when the Tiled object omits them (probe: a platform with only {group: 2} moves with
# dx=4, dy=0; an un-grouped lever or platform registers in group 0)
DEFAULTS = {"platform": {"group": 0, "dx": 4, "dy": 0}, "wind": {"group": 0}}
TRIGGER_DEFAULTS = {"group": 0}
OPEN_FRACTION = 0.9


# ------------------------------------------------------------------ pure helpers (tests/test_sidecars.py)

def object_centre(o: dict) -> tuple[float, float]:
    """Game-space centre of a Tiled object, as the game stores it in options.x / options.y."""
    x, y = float(o["x"]), float(o["y"])
    if o.get("polyline") or o.get("polygon"):
        return x, y
    w, h = float(o.get("width") or 0), float(o.get("height") or 0)
    if o.get("gid"):                                   # tile object: anchored bottom-left, rotated about it
        a = math.radians(float(o.get("rotation") or 0))
        dx, dy = w / 2, -h / 2
        return x + dx * math.cos(a) - dy * math.sin(a), y + dx * math.sin(a) + dy * math.cos(a)
    return x + w / 2, y + h / 2                        # rectangle


def geometry(o: dict, kind: str, x: float, y: float) -> dict:
    """Size fields the frame backfill needs to find a device on screen (tools/backfill_mechanisms.py).

    w/h: Tiled size in game px (along the object's own axes); rot: Tiled rotation in degrees, only when non-zero.
    Pulleys: ends = the two hanging platforms' start positions (polyline end points), top = the rope's highest y."""
    g: dict = {}
    w, h = float(o.get("width") or 0), float(o.get("height") or 0)
    if w and h:
        g["w"], g["h"] = w, h
    if o.get("rotation"):
        g["rot"] = float(o["rotation"])
    pl = o.get("polyline")
    if kind == "pulley" and pl:
        g["ends"] = [[x + pl[0]["x"], y + pl[0]["y"]], [x + pl[-1]["x"], y + pl[-1]["y"]]]
        g["top"] = min(y + p["y"] for p in pl)
    return g


def device_id(kind: str, x: float, y: float) -> str:
    return f"{kind}@{round(x)},{round(y)}"


def open_target(props: dict) -> dict:
    """Where a receiver ends up when its group is on (probe: platform dx=+4 moves -128 px in x)."""
    out = {}
    if props.get("dtheta"):                            # rotating bar: dx/dy place the pivot, only the angle opens
        return {"open_dtheta": -float(props["dtheta"])}
    if props.get("dx") or props.get("dy"):
        out["open_dx"] = -float(props.get("dx") or 0) * TILE
        out["open_dy"] = -float(props.get("dy") or 0) * TILE
    if props.get("dtheta"):
        out["open_dtheta"] = -float(props["dtheta"])
    return out


def tile_types(tileset_path: Path) -> dict[int, str]:
    d = json.loads(tileset_path.read_text())
    tiles = d.get("tiles")
    if isinstance(tiles, list):
        m = {int(t["id"]): t.get("type") for t in tiles}
    else:
        m = {int(k): v.get("type") for k, v in (tiles or {}).items()}
    for k, v in (d.get("tileproperties") or {}).items():
        if "char" in v and int(k) in m:
            m[int(k)] = f"{m[int(k)]}:{v['char']}"
    return {k: v for k, v in m.items() if v}


def resolver(level_json: dict, level_path: Path):
    sets = []
    for t in level_json["tilesets"]:
        src = (level_path.parent / t["source"]).resolve()
        sets.append((t["firstgid"], src.stem, tile_types(src) if src.exists() else {}))
    sets.sort()

    def resolve(gid: int) -> tuple[str, str | None]:
        best = None
        for first, name, types in sets:
            if gid >= first:
                best = (name, types.get(gid - first))
        return best or ("?", None)
    return resolve


# ------------------------------------------------------------------ one level

def level_paths() -> dict[int, Path]:
    temple = json.loads((GAME / "data/forest/temple.json").read_text())
    return {l["id"]: GAME / "data" / l["filename"] for l in temple["levels"]}


def build(level: int, path: Path, par_s: int) -> dict:
    d = json.loads(path.read_text())
    resolve = resolver(d, path)
    devices, spawn, exits, diamonds = [], {}, {}, {"fb": 0, "wg": 0, "silver": 0}
    for layer in d["layers"]:
        for o in layer.get("objects") or []:
            props = o.get("properties") or {}
            if isinstance(props, list):                # newer Tiled format
                props = {p["name"]: p["value"] for p in props}
            if o.get("gid"):
                tileset, kind = resolve(o["gid"])
            else:
                tileset, kind = None, o.get("type") or None
            if not kind:
                continue
            x, y = object_centre(o)
            if kind.startswith("char:"):
                spawn[kind[5:]] = [round(x), round(y)]
                continue
            if kind.startswith("door:"):
                exits[kind[5:]] = [round(x), round(y)]
                continue
            if kind.startswith("diamond:"):
                who = kind[8:]
                diamonds["silver" if who in ("silver", "fbwg") else who] += 1
                continue
            if layer.get("name") != "Objects":
                continue
            role = "trigger" if kind in TRIGGERS else ("receiver" if kind in RECEIVERS else "free")
            if role == "trigger":
                props = {**TRIGGER_DEFAULTS, **props}
            elif role == "receiver":
                base = dict(DEFAULTS.get(kind, {}))
                if "dx" in props or "dy" in props:           # one axis given: the other defaults to 0
                    base.update({"dx": 0, "dy": 0})
                props = {**base, **props}
            else:
                props = {k: v for k, v in props.items() if k != "group"}
            dev = {"id": device_id(kind, x, y), "type": kind, "role": role, "x": round(x, 1), "y": round(y, 1)}
            if "group" in props:
                dev["group"] = props["group"]
            extra = {k: v for k, v in props.items() if k != "group"}
            if extra:
                dev["props"] = extra
            if role == "receiver":
                dev.update(open_target(props))
            if kind == "ball":
                dev["match"] = "nearest"
            dev.update(geometry(o, kind, x, y))
            devices.append(dev)

    groups: dict[str, dict] = {}
    for dev in devices:
        if "group" in dev:
            g = groups.setdefault(str(dev["group"]), {"triggers": [], "receivers": []})
            g["triggers" if dev["role"] == "trigger" else "receivers"].append(dev["id"])

    events = []
    for g, members in sorted(groups.items(), key=lambda kv: int(kv[0])):
        if not members["triggers"]:
            continue
        events.append({"id": f"group{g}_on", "kind": "group_on", "group": int(g), "milestone": True,
                       "detect": {"groups": {g: 1}}})
        if any(dev["id"] in members["receivers"] and ("open_dx" in dev or "open_dtheta" in dev) for dev in devices):
            events.append({"id": f"group{g}_open", "kind": "group_open", "group": int(g), "milestone": False,
                           "detect": {"receivers_moved": members["receivers"], "fraction": OPEN_FRACTION}})
    for dev in devices:
        if dev["type"] == "pulley":
            events.append({"id": f"{dev['id']}_used", "kind": "pulley_used", "milestone": True,
                           "detect": {"device": dev["id"], "platform_moved_px": 2 * TILE}})
    events += [{"id": "exit_fb", "kind": "exit", "who": "fb", "milestone": True},
               {"id": "exit_wg", "kind": "exit", "who": "wg", "milestone": True}]

    return {
        "level": level, "split": "holdout" if level in HOLDOUT else "train", "par_s": par_s,
        "step_cap": max(300, 10 * par_s), "map": str(path.relative_to(GAME)),
        "spawn": spawn, "exits": exits, "diamonds": diamonds,
        "devices": devices, "groups": groups, "events": events,
        "stuck_points": [], "status": "draft-v0",
    }


# ------------------------------------------------------------------ probe check

def match(sidecar: dict, probe: dict, tol: float = 48.0) -> list[str]:
    """Problems joining sidecar devices with the probed live devices (by id; balls by nearest same-type)."""
    live = [d for d in probe["devices"] if d.get("options") and d["options"].get("type")]
    ids = {device_id(d["options"]["type"], d["options"]["x"], d["options"]["y"]): d for d in live}
    problems = []
    for dev in sidecar["devices"]:
        if dev["id"] in ids:
            lp = ids[dev["id"]]["options"].get("properties") or {}
            if dev["role"] != "free" and lp.get("group") != dev.get("group"):
                problems.append(f"{dev['id']}: group {dev.get('group')} vs live {lp.get('group')}")
            for k in ("dx", "dy", "dtheta"):
                if k in lp and float(lp[k]) != float((dev.get("props") or {}).get(k, 0)):
                    problems.append(f"{dev['id']}: {k} {(dev.get('props') or {}).get(k)} vs live {lp[k]}")
            continue
        near = [d for d in live if d["options"]["type"] == dev["type"]
                and math.dist((d["options"]["x"], d["options"]["y"]), (dev["x"], dev["y"])) <= tol]
        if dev.get("match") == "nearest" and near:
            continue
        problems.append(f"no live device for {dev['id']}" + (f" (nearest {[device_id(n['options']['type'], n['options']['x'], n['options']['y']) for n in near]})" if near else ""))
    known = {dev["id"] for dev in sidecar["devices"]}
    for i, d in ids.items():
        if i not in known and not any(dev.get("match") == "nearest" and dev["type"] == d["options"]["type"] for dev in sidecar["devices"]):
            problems.append(f"live device {i} missing from sidecar")
    return problems


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-probe", action="store_true")
    ap.add_argument("--levels", type=int, nargs="*")
    a = ap.parse_args(argv)
    temple = {l["id"]: l for l in json.loads((GAME / "data/forest/temple.json").read_text())["levels"]}
    paths = level_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for lv in a.levels or sorted(paths):
        sc = build(lv, paths[lv], int(temple[lv]["time"]))
        prev = OUT / f"level_{lv:02d}.json"
        if prev.exists():                              # mined + reviewed stuck points survive a regeneration (Q72)
            old = json.loads(prev.read_text())
            if old.get("stuck_points"):
                sc["stuck_points"], sc["status"] = old["stuck_points"], old.get("status", sc["status"])
            if old.get("softlocks"):                 # hand-written dead-end rules (tools/softlock.py)
                sc["softlocks"] = old["softlocks"]
        (OUT / f"level_{lv:02d}.json").write_text(json.dumps(sc, ensure_ascii=False, indent=1))
        roles = {r: sum(dv["role"] == r for dv in sc["devices"]) for r in ("trigger", "receiver", "free")}
        line = (f"level {lv:02d} {sc['split']:<7} cap {sc['step_cap']:4d}  triggers {roles['trigger']}  "
                f"receivers {roles['receiver']}  free {roles['free']}  groups {len(sc['groups'])}  "
                f"milestones {sum(e['milestone'] for e in sc['events'])}")
        if a.check_probe and (PROBE / f"level_{lv:02d}.json").exists():
            probs = match(sc, json.loads((PROBE / f"level_{lv:02d}.json").read_text()))
            line += "  probe: " + ("OK" if not probs else "; ".join(probs))
            bad += bool(probs)
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
