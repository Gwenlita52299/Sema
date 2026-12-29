"""L15: why does the MLP that wins without interference lose as soon as remote signals are masked (no delay)? Diagnostic seeds only.

  python experiments/stage05/l15_replay/replay.py [--n 32] [--family no_comm_mlp ...] > replay.json

Same weights, same seeds, delay 0, masked and not. Per game: outcome, where each one stands at the end and for how long, what the
waypoint said, which gates were really on, what each one believed.
"""
import argparse
import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)
import stage05_train as s5  # noqa: E402

LEVEL, SEED0, NEAR = 15, 1_031_000, 45


def runs(xs: list) -> list:
    out = []
    for t, x in enumerate(xs):
        if not out or out[-1][1] != x:
            out.append([t, x])
    return out


def describe(env, trig: dict, e: dict) -> dict:
    st, by, dev, on = np.asarray(e["states"]), {}, list(e["dev0"]), []
    for t, _f, i, v in e["events"]:
        by.setdefault(t, []).append((i, v))

    def name(x, y):
        k = min(trig, key=lambda q: np.hypot(q[0] - x, q[1] - y))
        return trig[k] if np.hypot(k[0] - x, k[1] - y) < NEAR else "exit"
    way = [[], []]
    for t in range(e["steps"]):
        on.append(sorted(str(g) for g in env.shape.groups_of(dev)))
        for r in (0, 1):
            p = st[t - 1][[4 * r, 4 * r + 1]] if t else env.shape.spawn[[4 * r, 4 * r + 1]]
            o = e["obs"][t, r]
            way[r].append(name(p[0] + o[374] * 1248, p[1] + o[375] * 928))
        for i, v in by.get(t, []):
            dev[i] = v
    end = {}
    for r, who in enumerate(("fb", "wg")):
        p = st[:e["steps"], [4 * r, 4 * r + 1]]
        far = np.flatnonzero(np.hypot(*(p - p[-1]).T) > 64)
        end[who] = {"xy": p[-1].round().tolist(), "within_64px_for": int(e["steps"] - 1 - (far[-1] if len(far) else -1)), "waypoint": way[r][-1],
                    "waypoint_changes": len(runs(way[r])) - 1, "waypoints": runs(way[r])[:40]}
    # the handover: Fireboy up at the button of gate 5, Watergirl on the button of gate 1 that let him through
    p = st[:e["steps"]]
    up = np.flatnonzero((np.abs(p[:, 0] - 928) < 90) & (p[:, 1] < 140))
    on1 = np.flatnonzero((np.abs(p[:, 4] - 960) < 48) & (np.abs(p[:, 5] - 476) < 24))
    hand = {"fb_up_at_5": int(up[0]) if len(up) else None, "wg_last_on_1": int(on1[-1]) if len(on1) else None, "wg_steps_on_1_after": int((on1 >= up[0]).sum()) if len(up) else None}
    return {"handover": hand, "outcome": e["outcome"], "steps": e["steps"], "end": end, "gates_on": runs(on)[:40], "gates_end": on[-1], "memory": json.loads(json.dumps(e["memory"], default=float))}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--family", nargs="*", default=["no_comm_mlp"])
    ap.add_argument("--radius", type=int, nargs="*", default=[], help="also masked, but with this visible radius in tiles")
    ap.add_argument("--weights", type=Path, default=ROOT / "experiments/stage05/teachers_v31")
    a = ap.parse_args()
    out = {}
    async with s5.LevelEnv(LEVEL) as env:
        trig = {(int(d["x"]), int(d["y"])): f"g{d['g']}{d['type']}@{int(d['x'])},{int(d['y'])}" for d in env.devices if d["trig"]}
        out["devices"] = [{k: d.get(k) for k in ("g", "type", "x", "y", "trig")} for d in env.devices]
        out["dag"] = env.dag
        confs = [c for _, c in s5.eval_set(LEVEL, "mech1", 2 * a.n, SEED0)][::2]
        assert all(c.private_delay_fb == c.private_delay_wg == 0 for c in confs)
        for fam in a.family:
            pol = s5.tt.TeacherPolicy.from_checkpoint(a.weights / fam / f"level_{LEVEL:02d}.pt", device="cpu")
            temp, comm = float(pol.metadata.get("temperature", 0)), fam.startswith("oracle")
            w, res = s5.at_temperature(pol.actor, temp), {}
            for lab, f in (("masked", lambda c: c), ("clear", s5.lift),
                           *((f"radius_{r}", lambda c, r=r: dataclasses.replace(c, fog_radius_tiles=r)) for r in a.radius)):
                res[lab] = []
                for i in range(0, len(confs), 16):
                    res[lab] += await env.play(w, [dict(seed=c.seed, conflict=f(c).to_js_config(), jitter=s5._jitter_for(LEVEL, c.seed)) for c in confs[i:i + 16]],
                                               comm=comm, greedy=not temp, obs=True, protocol=s5.PROTOCOL_STRICT if comm else None)
            split = []
            for m, c in zip(res["masked"], res["clear"]):
                n = min(m["steps"], c["steps"])
                d = np.abs(m["obs"][:n] - c["obs"][:n]) > 1e-6
                t = np.flatnonzero(d.any((1, 2)))
                split.append(None if not len(t) else {"t": int(t[0]), "dims": [np.flatnonzero(x).tolist()[:60] for x in d[t[0]]]})
            out[fam] = {"temperature": temp, "first_difference": split, **{k: [describe(env, trig, e) for e in v] for k, v in res.items()}}
    print(json.dumps(out, ensure_ascii=False))


asyncio.run(main())
