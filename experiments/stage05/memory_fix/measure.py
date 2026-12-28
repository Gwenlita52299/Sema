"""How often the waypoint of a masked character points back to a mechanism that it has itself seen being worked. Replays only.

  python measure.py play  --kernel <repo> --weights <dir with family/level_NN.pt> --levels 1 2 ... --out <dir>
  python measure.py score --kernel <repo with the fix> --out <dir>           -> scope.json

`play` runs in the repo with the kernel as trained. It plays every masked scenario of a level with the actions of the reference run and
with trained weights, on diagnostic seeds, and stores the actions. `score` repeats the same actions in the repo given, which gives the
same games, and compares the waypoints (obs 374..381): as trained, with the fix, and without any mask (what is really so).
"""
import argparse
import asyncio
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

SEED0, N_REF, N_GAMES = 1_033_000, 8, 16                   # games per mechanism, half in each branch
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("play", "score"))
ap.add_argument("--kernel", type=Path, required=True)
ap.add_argument("--weights", type=Path)
ap.add_argument("--levels", type=int, nargs="*")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seed0", type=int, default=SEED0, help="7_000_000 and 8_000_000: final checks, see README.md")
ap.add_argument("--games", type=int, default=N_GAMES, help="of each policy per mechanism")
ap.add_argument("--view", action="store_true", help="the clear-view policy under the mask as well")
a = ap.parse_args()
a.out = a.out.resolve()
a.weights = a.weights and a.weights.resolve()
sys.path.insert(0, str(a.kernel.resolve() / "tools"))
os.chdir(a.kernel)
import stage05_train as s5  # noqa: E402

FAMILIES = ("no_comm_mlp", "no_comm_gru", "oracle_comm", "oracle_comm_gru")
WP = slice(374, 382)


async def play(level: int) -> None:
    file, out = a.out / f"play_{level:02d}.pkl", []
    async with s5.LevelEnv(level) as env:
        who = [f for f in FAMILIES if (a.weights / f / f"level_{level:02d}.done").exists()] or ["view"]
        who += ["view"] if a.view and "view" not in who else []
        for mech in (m for m in s5.selection_scenarios(level) if m != "none"):
            for name in ["reference", *who]:
                sets = s5.eval_set(level, mech, N_REF if name == "reference" else a.games, a.seed0)
                cfgs = [dict(e) for e, _ in sets]
                if name == "reference":
                    for c in cfgs:
                        c["actions"] = env.ref["actions"]
                    eps = await env.play(None, cfgs, comm=False, protocol=None)
                else:
                    pol = s5.tt.TeacherPolicy.from_checkpoint(a.weights / name / f"level_{level:02d}.pt", device="cpu")
                    t, comm = float(pol.metadata.get("temperature", 0.0)), name.startswith("oracle")
                    eps = await env.play(s5.at_temperature(pol.actor, t), cfgs, comm=comm, greedy=not t,
                                         protocol=s5.PROTOCOL_STRICT if comm else None)
                for (e, c), ep in zip(sets, eps):
                    out.append({"who": name, "mech": mech, "tau": max(c.private_delay_fb, c.private_delay_wg), "theta": c.phase_theta,
                                "cfg": dict(e, conflict=c.to_js_config()), "clear": s5.lift(c).to_js_config(), "outcome": ep["outcome"],
                                "steps": ep["steps"], "actions": ep["actions"].tolist(), "wp": ep["obs"][:, :, WP].copy(),
                                "states": ep["states"].copy()})
    file.write_bytes(pickle.dumps(out))
    print("played", level, who, len(out), flush=True)


async def score(level: int) -> list[dict]:
    games, rows = pickle.loads((a.out / f"play_{level:02d}.pkl").read_bytes()), {}
    if not games:
        return []
    async with s5.LevelEnv(level) as env:
        for k in range(0, len(games), 8):
            part = games[k:k + 8]
            kw = {"comm": False, "protocol": None}
            fixed = await env.play(None, [dict(g["cfg"], actions=g["actions"]) for g in part], **kw)
            clear = await env.play(None, [dict(g["cfg"], conflict=g["clear"], actions=g["actions"]) for g in part], **kw)
            for g, f, c in zip(part, fixed, clear):
                n = g["steps"]
                assert f["steps"] == n and c["steps"] == n and np.array_equal(f["states"], g["states"]) and np.array_equal(c["states"], g["states"]), \
                    f"level {level}: the same actions gave another game"
                same = lambda x, y: np.isclose(x, y, atol=1e-6).all(-1)  # noqa: E731
                old, new, true = g["wp"], f["obs"][:, :, WP], c["obs"][:, :, WP]
                differ = ~same(old, new)                   # (T, 2)
                r = rows.setdefault((g["who"], g["mech"], g["tau"], g["theta"]), {"games": 0, "won": 0, "steps": 0, "games_hit": [0, 0], "steps_hit": [0, 0],
                                    "fix_right": 0, "old_right": 0, "neither": 0, "old_true": [0, 0], "new_true": [0, 0]})
                r["games"] += 1
                r["won"] += g["outcome"] == "success"
                r["steps"] += n
                for i in (0, 1):
                    r["games_hit"][i] += bool(differ[:, i].any())
                    r["steps_hit"][i] += int(differ[:, i].sum())
                    r["old_true"][i] += int(same(old, true)[:, i].sum())
                    r["new_true"][i] += int(same(new, true)[:, i].sum())
                ft, ot = same(new, true)[differ], same(old, true)[differ]
                r["fix_right"] += int(ft.sum())
                r["old_right"] += int(ot.sum())
                r["neither"] += int((~ft & ~ot).sum())
    return [{"level": level, "who": w, "mech": m, "tau": t, "theta": th, **{k: (int(v) if not isinstance(v, list) else v) for k, v in r.items()}}
            for (w, m, t, th), r in rows.items()]


async def main() -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "play":
        for level in a.levels:
            await play(level)
        return
    rows = []
    for f in sorted(a.out.glob("play_*.pkl")):
        part = a.out / f"scope2_{f.stem[5:]}.json"         # kept, so that an interruption loses one level
        if not part.exists():
            part.write_text(json.dumps(await score(int(f.stem[5:]))))
            print("scored", f.stem, flush=True)
        rows += json.loads(part.read_text())
    (a.out / "scope.json").write_text(json.dumps(rows, indent=1))


asyncio.run(main())
