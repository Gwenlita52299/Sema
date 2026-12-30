"""Two checks for hideable/RESULT.md. .venv/bin/python tools/diag_hideable_checks.py --out FILE

l5     every game of mech1 L5 that a retrained family without a channel wins on the evaluation seeds: where the blind waiter is when its own
       body first differs from the other game of the pair, and how far from the edges of each hidden platform (in either game) that is
miss   mech2 L4 and L27, called hideable, but won by the present families under the rule: what tells the blind one, by the policy's own games
"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_hideable as dh
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import sidecar_events as se
import stage05_train as s5


async def replay(env, S, G):
    eps = [{"seed": c.seed, "conflict": s5.lift(c).to_js_config(), "jitter": s5._jitter_for(env.level, c.seed), "actions": e["actions"].tolist()} for c, e in zip(S, G)]
    out = []
    for i in range(0, len(eps), 16):
        out += await env.play(None, eps[i:i + 16], comm=False, obs=True, protocol=None)
    return out


async def l5(rules) -> list[dict]:
    lv, rows, box = 5, [], se.load_sidecar(5)["devices"]
    async with s5.LevelEnv(lv, points=1) as env:
        S = [c for _, c in s5.eval_set(lv, "mech1", 256, de.SEED0)]
        budget, _ = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        for fam in dt.FAMILIES:
            for s in (1, 2):
                G = await de.games(env, de.weights(de.D / f"weights/s{s}/{fam}/level_05.pt"), S, rules["5"])
                F = await replay(env, S, G)
                for k, (c, e) in enumerate(zip(S, G)):
                    if not s5.active_budget_win(e["outcome"], e["steps"], max(c.private_delay_fb, c.private_delay_wg), budget):
                        continue
                    r = 1 if c.delayed_role == "fb" else 0
                    t, kind, _ = dh.clue(e, G[k ^ 1], r)
                    row = {"who": f"{fam} s{s}", "waiter": ("fb", "wg")[r], "kind": kind or "never", "t": t}
                    if kind == "body":
                        gaps = []
                        for q in (F[k], F[k ^ 1]):
                            for u in (max(t - 1, 0), t):
                                A, p = dn.absolute(q["obs"][u:u + 1, r])[0], q["obs"][u, r, :2] * (1248, 928)
                                for i in map(int, dt.show_of(env.devices, rules["5"]["mech1"])[r]):
                                    if env.devices[i]["trig"]:
                                        continue
                                    dx, dy = abs(A[i, 1] * 1248 - p[0]) - box[i]["w"] / 2, abs(A[i, 2] * 928 - p[1]) - box[i]["h"] / 2
                                    gaps.append((float(np.hypot(max(dx, 0), max(dy, 0))), env.devices[i]["g"]))
                        row["gap"], row["group"] = min(gaps)
                    rows.append(row)
    return rows


async def miss(rules, lv) -> list[dict]:
    rows = []
    async with s5.LevelEnv(lv, points=1) as env:
        S = [c for _, c in s5.eval_set(lv, "mech2", 128, dh.SEED0)]
        rule = rules[str(lv)]
        r = 0 if rule["mech2"]["fb"]["gates"] else 1
        g, = rule["mech2"][("fb", "wg")[r]]["gates"]
        for fam in dt.FAMILIES:
            G = await de.games(env, de.weights(dn.TEACHERS / fam / f"level_{lv:02d}.pt"), S, rule)
            for k, (c, e) in enumerate(zip(S, G)):
                t, kind, dev = dh.clue(e, G[k ^ 1], r)
                P = np.vstack([e["states"][:1], e["states"]])
                ops = [[int(a[0]) for a in e["events"] if env.devices[a[2]]["trig"] and env.devices[a[2]]["g"] == g
                        and int(np.hypot(P[a[0], 4] - env.devices[a[2]]["x"], P[a[0], 5] - env.devices[a[2]]["y"]) < np.hypot(P[a[0], 0] - env.devices[a[2]]["x"], P[a[0], 1] - env.devices[a[2]]["y"])) == q] for q in (0, 1)]
                rows.append({"level": lv, "who": fam, "branch": c.phase_theta, "won": e["outcome"] == "success", "steps": e["steps"], "blind": ("fb", "wg")[r], "kind": kind or "never", "t": t,
                             "devices": [("door" if i < 0 else [env.devices[i]["type"] if "type" in env.devices[i] else i, env.devices[i]["g"]]) for i in dev], "ops_fb": ops[0], "ops_wg": ops[1]})
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rules = json.loads((de.D / "rule.json").read_text())["levels"]
    x, y, z = await asyncio.gather(l5(rules), miss(rules, 4), miss(rules, 27))
    a.out.write_text(json.dumps({"l5": x, "miss": y + z}))


asyncio.run(main())
