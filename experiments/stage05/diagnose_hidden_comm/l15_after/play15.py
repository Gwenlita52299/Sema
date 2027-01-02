"""Why the frozen teachers of level 15 (teachers_v33) win almost every game without interference and none with it. Replays only, nothing trained.
Run from a checkout of the frozen commit:  python play15.py TEACHERS FAMILY[,FAMILY..] OUT.json [N]
Seeds of the diagnosis, 1_299_540_000 on, the same starts under every condition. All but the last three are theta = A, which is the very same
game as `none`: only what is shown differs. Two switches in the kernel of these pages only:
  clearDev   the rows of the devices (and the partner's door) show everything, the waypoint is as under the mask
  clearWay   the waypoint and progress see everything, the rows are as under the mask
  maskFrom   the mask begins at this step
  farGroup   the rows of this one group are shown although far"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "tools"))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

LV, SEED0 = int(__import__("os").environ.get("LV", 15)), 1_299_540_000
M = "    var maskRemote = !!(conflict && (conflict.fog_enabled || conflict.mask_remote_partner_signals));\n"
EDITS = ((M, M + "    if (conflict && conflict.maskFrom && step < conflict.maskFrom) maskRemote = false;\n"),
         ("    if (maskRemote) {\n      var other = lv.doors[1 - role];", "    if (maskRemote && !conflict.clearDev) {\n      var other = lv.doors[1 - role];"),
         ("        if (((!fogTypes ||", "        if (conflict.farGroup != null && d.groupInt === conflict.farGroup) continue;\n        if (((!fogTypes ||"),
         ("        if (maskRemote && (Math.hypot(dvx - px", "        if (maskRemote && !conflict.clearWay && (Math.hypot(dvx - px"))
WIDE = {"fog_radius_px": 1e9, "fog_radius_tiles": 9999}


def install() -> None:
    js = (Path.cwd() / "tools/recorder/batch_rollout.js").read_text()
    for old, new in EDITS:
        assert js.count(old) == 1, (js.count(old), old)
        js = js.replace(old, new)
    load = br.RolloutPool.load

    async def patched(self, i, *a, **kw):
        await load(self, i, *a, **kw)
        await self.pages[i].evaluate(js)
    br.RolloutPool.load = patched


def conditions() -> dict:
    m2 = lambda th, **kw: lambda s: dict(cs.build_conflict_scenario(LV, "mech2", theta=th, seed=s).to_js_config(), **kw)  # noqa: E731
    m1 = lambda tau, **kw: lambda s: dict(cs.build_conflict_scenario(LV, "mech1", tau_priv=tau, delayed_role=("fb", "wg")[s % 2], seed=s).to_js_config(), **kw)  # noqa: E731
    clear = {"fog_enabled": False, "mask_remote_partner_signals": False, "hidden": None, "hiding_rule": cs.PLAIN_FOG}
    return {"none": m2("A", **clear), "delay only": m1(80, **clear), "mech2 hiding only": m2("A", **WIDE), "mech1 hiding only": m1(0, **WIDE),
            "fog only": m2("A", hidden=None), "mech2 A": m2("A"), "mech1 tau 0": m1(0), "mech1 tau 80": m1(80),
            "fog, rows clear": m2("A", hidden=None, clearDev=True), "fog, waypoint clear": m2("A", hidden=None, clearWay=True),
            **{f"fog from step {k}": m2("A", hidden=None, maskFrom=k) for k in (50, 100, 200, 300)},
            **{f"fog, group {g} shown": m2("A", hidden=None, farGroup=g) for g in (0, 1, 2, 3, 4, 5, 51)},
            "B clear": m2("B", **clear), "B hiding only": m2("B", **WIDE), "mech2 B": m2("B")}


def along(R, xy, r):
    R, at, t = R[:, 2 * r:2 * r + 2], 0, 0
    for k, (x, y) in enumerate(xy):
        hit = np.flatnonzero(np.hypot(R[at + 1:at + 41, 0] - x, R[at + 1:at + 41, 1] - y) <= 48)
        if len(hit):
            at, t = at + int(hit[-1]) + 1, k
    return at, t


async def family(fam: str, T: Path, n: int) -> dict:
    pol, out = tt.TeacherPolicy.from_checkpoint(T / fam / f"level_{LV:02d}.pt", device="cpu"), {}
    temp = float(pol.metadata["temperature"])
    w, comm = s5.at_temperature(pol.actor, temp), fam in s5.COMM
    async with s5.LevelEnv(LV, points=1) as env:
        base = None
        for name, conf in conditions().items():
            E = []
            eps = [{"seed": SEED0 + i, "conflict": conf(SEED0 + i), "jitter": s5._jitter_for(LV, SEED0 + i)} for i in range(n)]
            for i in range(0, n, 16):
                E += await env.play(w, eps[i:i + 16], comm=comm, greedy=not temp, protocol=s5.PROTOCOL_STRICT if comm else None)
            rows = []
            for i, e in enumerate(E):
                X = e["states"]
                xy = [X[:, [4 * r, 4 * r + 1]] for r in (0, 1)]
                tr = env.shape.trace(e, None, cs.build_conflict_scenario(LV, "mech2", theta="B" if name.startswith(("B", "mech2 B")) else "A", seed=SEED0 + i))
                first = {}
                for k, on in enumerate(tr["open"]):
                    for g in on:
                        first.setdefault(int(g), k)
                o = e["obs"][-1]
                row = {"win": e["outcome"] == "success", "outcome": e["outcome"], "steps": int(e["steps"]), "first_open": first, "end_open": sorted(map(int, tr["open"][-1])),
                       "at": [along(env.shape.route, xy[r], r) for r in (0, 1)], "end": [np.median(xy[r][-60:], 0).round().tolist() for r in (0, 1)],
                       "span": [(xy[r][-60:].max(0) - xy[r][-60:].min(0)).round().tolist() for r in (0, 1)],
                       "way": [[round(float((o[r][374] + o[r][0]) * 1248)), round(float((o[r][375] + o[r][1]) * 928))] for r in (0, 1)]}
                if base is not None:
                    a, b = base[i], e
                    m = min(len(a["actions"]), len(b["actions"]))
                    da = np.flatnonzero((np.asarray(a["actions"][:m]) != np.asarray(b["actions"][:m])).any(1))
                    dx = np.flatnonzero(np.abs(a["states"][:m, :8] - X[:m, :8])[:, [0, 1, 4, 5]].max(1) > 64)
                    row["split"] = [int(da[0]) if len(da) else None, int(dx[0]) if len(dx) else None]
                rows.append(row)
            base = base or E
            out[name] = rows
        ref = {"sync": [[int(t), None if g is None else int(g), bool(st), None if wh is None else int(wh)] for t, g, _, st, wh in env.shape.sync],
               "route_len": len(env.shape.route), "route": env.shape.route[::10].round().tolist(),
               "devices": [[x["type"], x["g"], bool(x["trig"])] for x in env.devices]}
    return {"temperature": temp, "games": out, "ref": ref}


async def main() -> None:
    install()
    T, F, n = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[4]) if len(sys.argv) > 4 else 64
    got = await asyncio.gather(*[family(f, T, n) for f in F])
    Path(sys.argv[3]).write_text(json.dumps({"level": LV, "seed0": SEED0, "n": n, "families": dict(zip(F, got))}, separators=(",", ":")))
    names = list(got[0]["games"])
    print("| 条件 |", " | ".join(F), "|")
    for c in names:
        print("|", c, "|", " | ".join(f"{100 * np.mean([r['win'] for r in g['games'][c]]):.0f}" for g in got), "|")


if __name__ == "__main__":
    asyncio.run(main())
