"""Why level 15 is not learned (experiments/stage05/diagnose_nocomm/l15_why/PLAN.md). Plays stored weights, trains nothing.

  diag_l15.py games LEVEL comm|silent [PLAYER] OUT.json    diag_l15.py inputs LEVEL OUT.json
The families with a channel need a process of their own: REPORT changes the sizes.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_trial as rt  # noqa: E402

E15 = ROOT / "experiments/stage05"
SEED0 = 1_299_520_000
COMM, SILENT = ("oracle_comm", "oracle_comm_gru"), ("no_comm_mlp", "no_comm_gru")
CONDS = {"none": ("A", 0, 0), "fog": ("A", 1, 0), "hide": ("A", 0, 1), "both": ("A", 1, 1), "B_open": ("B", 0, 0), "B_fog": ("B", 1, 0), "B": ("B", 1, 1)}


def mods():
    import diag_train as dt
    rt.use_groups()
    return dt, dt.s5


def confs(s5, lv: int, n: int) -> dict[str, list]:
    P = s5.eval_set(lv, "mech2", 2 * n, SEED0)
    return {"A": [c for _, c in P[::2]], "B": [c for _, c in P[1::2]]}


def episodes(env, dt, s5, C: dict, cond: str) -> list[dict]:
    th, fog, hide = CONDS[cond]
    show, out = dt.show_of(env.devices, rt.rule_of(env.level)["mech2"]), []
    for c in C[th]:
        js = (c if fog else s5.lift(c)).to_js_config()
        if hide:
            js["diag"] = {"show": show, "poses": {}}
        out.append({"seed": c.seed, "conflict": js, "jitter": s5._jitter_for(env.level, c.seed)})
    return out


async def play(env, w, eps, H=None, **kw) -> list[dict]:
    H0, out = env.H, []
    env.H = H or H0
    try:
        for i in range(0, len(eps), 16):
            out += await env.play(w, eps[i:i + 16], **kw)
    finally:
        env.H = H0
    return out


def last_new(xy: np.ndarray) -> int:
    seen, t = set(), 0
    for k, (x, y) in enumerate(xy):
        c = (int(x // 64), int(y // 64))
        if c not in seen:
            seen.add(c)
            t = k
    return t


def along(env, tr_rows: np.ndarray, r: int) -> tuple[int, int]:
    """Furthest point of the reference route that character r came to, in order (jumps of at most 40 steps), and when. Waits for nobody."""
    R, at, t = env.shape.route[:, 2 * r:2 * r + 2], 0, 0
    for k, (x, y) in enumerate(tr_rows):
        hit = np.flatnonzero(np.hypot(R[at + 1:at + 41, 0] - x, R[at + 1:at + 41, 1] - y) <= 48)
        if len(hit):
            at, t = at + int(hit[-1]) + 1, k
    return at, t


def record(env, e, c) -> dict:
    tr = env.shape.trace(e, None, c)
    first = {}
    for k, on in enumerate(tr["open"]):
        for g in on:
            first.setdefault(int(g), k)
    out = {"seed": c.seed, "outcome": e["outcome"], "steps": int(e["steps"]), "open": first, "end_open": sorted(map(int, tr["open"][-1])),
           "route": int(tr["route"]), "reward": round(float(tr["r"].sum()), 2), "reward_late": round(float(np.abs(tr["r"][-200:]).sum()), 2), "who": []}
    for r in (0, 1):
        xy = e["states"][:, [4 * r, 4 * r + 1]]
        t, tail = last_new(xy), xy[-100:]
        at, when = along(env, xy, r)
        out["who"].append({"new": t, "at": at, "at_step": when, "end": [round(float(v)) for v in xy[-1]], "tail_mid": [round(float(v)) for v in np.median(tail, 0)],
                           "tail_span": [round(float(v)) for v in tail.max(0) - tail.min(0)]})
    return out


def players(s5, lv: int, side: str) -> dict:
    T, out = s5.tt.TeacherPolicy, {}

    def add(name, p):
        pol = T.from_checkpoint(p, device="cpu")
        t = float(pol.metadata.get("temperature", 0.0))
        out[name] = (s5.at_temperature(pol.actor, t), not t)
    if side == "comm":
        for f in COMM:
            for s in (1, 2):
                add(f"{f}_s{s}", E15 / f"diagnose_hidden_comm/pilot/weights/s{s}/{f}/level_{lv}.pt")
        return out
    for f in SILENT:
        for s in (1, 2):
            add(f"{f}_s{s}", E15 / f"diagnose_nocomm/{'report_trial' if lv in (17, 27) else 'retrain'}/weights/s{s}/{f}/level_{lv}.pt")
    for f in ("view", *SILENT):
        add(f"formal_{f}", E15 / f"teachers_v31/{f}/level_{lv}.pt")
    return out


async def games(lv: int, side: str, only: str | None = None) -> dict:
    if side == "comm":
        rt.install()
    dt, s5 = mods()
    n, res = 64 if lv == 15 else 32, {}
    async with s5.LevelEnv(lv, points=1) as env:
        C = confs(s5, lv, n)
        kw = dict(comm=side == "comm", protocol=s5.PROTOCOL_STRICT if side == "comm" else None)
        for name, (w, greedy) in players(s5, lv, side).items():
            if only not in (None, name):
                continue
            for cond in CONDS:
                E = await play(env, w, episodes(env, dt, s5, C, cond), greedy=greedy, **kw)
                res[f"{name}|{cond}"] = [record(env, e, c) for e, c in zip(E, C[CONDS[cond][0]])]
            for cond in ("none", "both", "B") if lv == 15 else ():
                E = await play(env, w, episodes(env, dt, s5, C, cond)[:32], H=2 * env.H, greedy=greedy, **kw)
                res[f"{name}|{cond}|2H"] = [record(env, e, c) for e, c in zip(E, C[CONDS[cond][0]])]
            print(lv, name, "played", flush=True)
        ref = [[int(t), None if g is None else int(g), bool(st), None if w is None else int(w)] for t, g, _, st, w in env.shape.sync]
        return {"level": lv, "side": side, "H": env.H, "sync": ref, "route_len": len(env.shape.route), "games": res}


def tv(p, q):
    return .5 * np.abs(p - q).sum(-1)


async def inputs(lv: int) -> dict:
    """Waypoints and labels along the games that `view` wins, and the weights of distillation, which are only computed."""
    import torch
    dt, s5 = mods()
    out: dict = {"level": lv}
    async with s5.LevelEnv(lv, points=1) as env:
        C = confs(s5, lv, 32)
        P = players(s5, lv, "silent")
        vw, vg = P["formal_view"]
        V = {th: await play(env, vw, episodes(env, dt, s5, C, "none" if th == "A" else "B_open"), greedy=vg, comm=False, protocol=None) for th in "AB"}
        view = s5.Learner(s5.VIEW)
        view.load(dt.VIEWS / f"level_{lv}.raw.pt")

        def act(obs):
            with torch.no_grad():
                return torch.softmax(view.actor((torch.from_numpy(np.array(obs)) - view.c) * view.k)[0], -1).numpy()
        g, dag = rt.TRIAL[lv], env.dag
        trig = {tuple(map(round, xy)): h for h, G in s5.sv.level_of(lv).groups.items() for xy in G.triggers}

        def target(o):
            x, y = (o[374] + o[0]) * 1248, (o[375] + o[1]) * 928
            return [round(float(x)), round(float(y)), "exit" if o[378] > .5 else "group"]
        way, played = {}, {}
        for cond, (th, fog, hide) in CONDS.items():
            won = [i for i, e in enumerate(V[th]) if e["outcome"] == "success"]
            eps = [dict(episodes(env, dt, s5, C, cond)[i], actions=V[th][i]["actions"].tolist()) for i in won]
            R = await play(env, None, eps, comm=False, protocol=None)
            played[cond] = R
            rows = []
            for i, r in zip(won, R):
                v = V[th][i]
                assert r["steps"] == v["steps"]
                same = (np.abs(r["obs"][..., 374:382] - v["obs"][..., 374:382]) < 1e-4).all(-1)
                lab = tv(act(r["obs"]), act(v["obs"]))
                runs = []
                for c in (0, 1):
                    seq = []
                    for t in range(r["steps"]):
                        a = target(r["obs"][t, c])
                        if not seq or seq[-1][1] != a:
                            seq.append([t, a])
                    runs.append(seq)
                b = np.array_split(np.arange(r["steps"]), 10)
                rows.append({"steps": r["steps"], "same": same.mean(0).tolist(), "same_by_tenth": [same[k].mean(0).tolist() for k in b],
                             "tv": lab.mean(0).tolist(), "tv_by_tenth": [lab[k].mean(0).tolist() for k in b], "way": runs if i < 3 else None})
            way[cond] = rows
        out["hidden_inputs"] = {}                          # which numbers the hiding alone changes, per character, and of which devices they are
        for a, b in (("none", "hide"), ("fog", "both"), ("B_fog", "B")):
            ds = [np.abs(x["obs"] - y["obs"]).max(0) > 1e-6 for x, y in zip(played[a], played[b])]
            d = np.any(ds, 0) if ds else np.zeros((2, 384), bool)
            out["hidden_inputs"][b] = [{"devices": sorted({(int(k) - 218) // 7 for k in np.flatnonzero(d[c]) if 218 <= k < 358}),
                                        "others": [int(k) for k in np.flatnonzero(d[c]) if not 218 <= k < 358]} for c in (0, 1)]
        out["devices"] = [[None if x["g"] is None else int(x["g"]), bool(x["trig"]), x["type"]] for x in env.devices]
        out["way"], out["triggers"] = way, {str(k): v for k, v in trig.items()}
        out["true_way"] = [[[t, target(V["A"][0]["obs"][t, c])] for t in range(0, V["A"][0]["steps"], 10)] for c in (0, 1)]

        # distillation, as in stage05_train.distill: round 0 (view walks) and later rounds (a student walks)
        dist = {}
        for who in ("view", *[k for k in P if not k.startswith("formal")]):
            for mech in ("mech1", "mech2"):
                acc = []
                for k in range(16):
                    ps = s5.paired_scenario(lv, mech, SEED0 + 1000 + k, delayed_role=("fb", "wg")[k % 2])
                    cf = [dict(e, seed=SEED0 + 1000 + k, stall=s5.stall_steps(cc)) for e, cc in ps]
                    clear = [dict(c, conflict=s5._clear_js_conflict(c["conflict"])) for c in cf]
                    ruled = [dt.with_rule(c, env.devices, rt.rule_of(lv)) for c in cf]
                    if who == "view":
                        seen = await env.play(view.weights(), clear, comm=False, protocol=None)
                        mine = await env.play(None, [dict(c, actions=e["actions"].tolist()) for c, e in zip(ruled, seen)], comm=False, protocol=None)
                    else:
                        mine = await env.play(P[who][0], ruled, comm=False, protocol=None)
                        seen = await env.play(None, [dict(c, actions=e["actions"].tolist()) for c, e in zip(clear, mine)], comm=False, protocol=None)
                    it = []
                    for m, s, (_, cc) in zip(mine, seen, ps):
                        n = min(len(m["obs"]), len(s["obs"]))
                        live = torch.ones(n, 2)
                        live[:min(n, cc.private_delay_fb), 0] = 0
                        live[:min(n, cc.private_delay_wg), 1] = 0
                        it.append((m["obs"][:n], torch.from_numpy(act(s["obs"][:n])), live, m))
                    ws = s5.causal_distill_weights(it[0][0], it[1][0], it[0][1], it[1][1], it[0][2], it[1][2], from_omniscient=who == "view")
                    for (o, _, _, m), w, (_, cc) in zip(it, ws, ps):
                        w = w.numpy()
                        far = [along(env, m["states"][:, [4 * r, 4 * r + 1]], r)[0] for r in (0, 1)]
                        acc.append({"b": bool(cc.flip_groups) if mech == "mech2" else int(max(cc.private_delay_fb, cc.private_delay_wg)), "steps": len(o),
                                    "weight": w.mean(0).tolist(), "last": [int(np.flatnonzero(w[:, r] > .05)[-1]) if (w[:, r] > .05).any() else 0 for r in (0, 1)],
                                    "far": far, "outcome": m["outcome"]})
                dist[f"{who}|{mech}"] = acc
        out["distill"] = dist
        out["route_len"] = len(env.shape.route)
    return out


if __name__ == "__main__":
    what, lv = sys.argv[1], int(sys.argv[2])
    res = asyncio.run(games(lv, sys.argv[3], sys.argv[4] if len(sys.argv) > 5 else None) if what == "games" else inputs(lv))
    Path(sys.argv[-1]).write_text(json.dumps(res))
