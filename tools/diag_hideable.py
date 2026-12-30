"""Can the state of the hidden devices be kept from the blind character at all? No training, no family; only `view` and the masks.

  .venv/bin/python tools/diag_hideable.py --out DIR [--units mech1:5 mech2:9 mech2:15:0 ...]     mech2:15:0 = level 15 with group 0 flipped
  .venv/bin/python tools/diag_hideable.py --report DIR

For every pair of games (same start; theta A / B, or tau 0 / 80) and each of the two branches as the one the blind character takes for
granted (`default`):
  1. `view` plays the default branch. The same key presses are played in the other branch (mech1: those of the delayed one 80 steps
     later or earlier).
  2. t_clue = first step at which what the blind character itself observes, under the mask and the rule, differs between the two. Until
     then it cannot know. kind: `body` = where or how it is itself differs first, `device` = something it may see.
  3. The other branch is played again: the same presses up to t_clue, from there on by `view`, which knows everything.
     Won within the limit of the mechanism = the clue came before it was too late.
Only pairs of which `view` wins both games count. A pair without a clue counts by whether the same presses win (`never`).
Bounds. `view` was not trained to turn back after a wrong start, so 3 is a lower bound. Upper bound `time`: after the clue there would
be time to play the whole other game from the start (its steps in the game of `view`), as if nothing done so far stood in the way.
Control `same`: handed over at the same step in the default branch itself, does `view` still win?
found = share of the pairs won in 3. For a level the default with the larger share counts.
Seeds SEED0 ..., used for nothing else.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path

import numpy as np

import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import stage05_train as s5

SEED0, PAIRS, LIMIT = 1_299_505_000, 64, 0.20
MECH1, MECH2 = (1, 2, 4, 5, 7, 8, 11, 15, 19, 20, 21, 23, 24, 27, 30, 31), (1, 2, 4, 7, 8, 9, 11, 15, 16, 17, 19, 20, 21, 23, 24, 27, 28, 30, 31)
UNITS = [f"mech1:{x}" for x in MECH1] + [f"mech2:{x}" for x in MECH2]
OPS = json.loads((de.D / "operators.json").read_text())["levels"]


def flipped(c, g):
    """The mech2 scenario c with g as the group that is turned round in branch B"""
    b = c.phase_theta == "B"
    return dataclasses.replace(c, flip_groups=(g,) if b else (), group_phase_overrides={str(g): int(b)})


def rule_for(lv: int, mech: str, g: int | None, rules: dict) -> dict:
    if g is None:
        return rules[str(lv)]
    none = {"all": [], "gates": []}
    hid = OPS[str(lv)]["hidden_from"]                       # from the one who does NOT operate it: the other one is blind here
    who = {r: dict(none, gates=[g] if g in hid[o] else []) for r, o in (("fb", "wg"), ("wg", "fb"))}
    return {"mech1": rules[str(lv)]["mech1"], "mech2": who}


def shifted(a: np.ndarray, c, H: int) -> np.ndarray:
    """The presses of a game with delay tau, for the game of its pair with the other delay"""
    r = 0 if c.delayed_role == "fb" else 1
    late = max(c.private_delay_fb, c.private_delay_wg) > 0
    mine = a[80:, r] if late else np.concatenate([np.zeros(80, int), a[:, r]])
    out = np.zeros((max(len(mine), len(a)) + dn.PAD, 2), int)
    out[:len(mine), r], out[:len(a), 1 - r] = mine, a[:, 1 - r]
    return out[:H]


def clue(e: dict, x: dict, r: int) -> tuple[int | None, str | None, list[int]]:
    n = min(e["steps"], x["steps"])
    a, b = e["obs"][:n, r], x["obs"][:n, r]
    own = (np.abs(a[:, :2] - b[:, :2]) * (1248, 928) > 1).any(1) | (np.abs(a[:, 2:4] - b[:, 2:4]) > .02).any(1) | (np.abs(a[:, 4:11] - b[:, 4:11]) > .5).any(1)
    dev = (np.abs(dn.absolute(a) - dn.absolute(b))[..., :5] > (.01, 2 / 1248, 2 / 928, .01, .01)).any(2)
    door = (np.abs(a[:, 14:20] - b[:, 14:20]) > .01).any(1)
    tb, td = dn.first(own), dn.first(dev.any(1) | door)
    if tb is None and td is None:
        return None, None, []
    if td is not None and (tb is None or td <= tb):
        return td, "device", np.flatnonzero(dev[td]).tolist() or [-1]
    return tb, "body", []


async def unit(name: str, rules: dict, out: Path) -> None:
    f = out / f"{name.replace(':', '_')}.json"
    if f.exists():
        return
    mech, lv, *g = name.split(":")
    lv, g = int(lv), int(g[0]) if g else None
    rule = rule_for(lv, mech, g, rules)
    async with s5.LevelEnv(lv, points=1) as env:
        page = env.pool.pages[0]
        S = [c for _, c in s5.eval_set(lv, mech, 2 * PAIRS, SEED0)]
        if g is not None:
            S = [flipped(c, g) for c in S]
        tau = lambda c: max(c.private_delay_fb, c.private_delay_wg)  # noqa: E731
        budget, _ = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        won = lambda o, n, c: bool(o == "success" if mech == "mech2" else s5.active_budget_win(o, n, tau(c), budget))  # noqa: E731
        w = de.weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt")

        def eps(confs, acts=None, ru=None):
            E = [{"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, c.seed)} for c in confs]
            if acts is not None:
                E = [dict(e, actions=np.asarray(a).tolist()) for e, a in zip(E, acts)]
            return [dt.with_rule(e, env.devices, ru) for e in E] if ru else E

        async def go(weights, E, obs):
            r = []
            for i in range(0, len(E), 16):
                r += await env.play(weights[0], E[i:i + 16], comm=False, greedy=weights[1], obs=obs, protocol=None)
            return r
        V = await go(w, eps([s5.lift(c) for c in S]), False)
        O = [S[k ^ 1] for k in range(len(S))]
        acts = [e["actions"].astype(int) for e in V]
        cross = [a if mech == "mech2" else shifted(a, c, env.H) for a, c in zip(acts, S)]
        if mech == "mech2":
            cross = [np.vstack([a, np.zeros((dn.PAD, 2), int)])[:env.H] for a in cross]
        mine, there = await go((None, False), eps(S, acts, rule), True), await go((None, False), eps(O, cross, rule), True)
        rows = []
        for k, (c, o, e, m, x) in enumerate(zip(S, O, V, mine, there)):
            assert (m["outcome"], m["steps"]) == (e["outcome"], e["steps"])
            blind = [r for r in (0, 1) if any(rule[mech][("fb", "wg")[r]].values())] if mech == "mech2" else [1 if c.delayed_role == "fb" else 0]
            cl = [(*clue(m, x, r), r) for r in (blind or (0, 1))]
            cl = [z for z in cl if z[0] is not None]
            t, kind, dev, r = min(cl, key=lambda z: z[0]) if cl else (None, None, [], (blind or [0])[0])
            row = {"default": c.phase_theta if mech == "mech2" else tau(c), "both": won(e["outcome"], e["steps"], c) and won(V[k ^ 1]["outcome"], V[k ^ 1]["steps"], o),
                   "view_won": won(e["outcome"], e["steps"], c), "t": t, "kind": kind if t is not None else "never", "devices": dev,
                   "who": ("fb", "wg")[r], "same_presses": [x["outcome"], x["steps"]], "view_steps": V[k ^ 1]["steps"], "seed": c.seed}
            if t is None:
                row["found"] = won(x["outcome"], x["steps"], o)
            elif row["both"]:
                key, j = "clue", s5.lift(o)
                ep = {"seed": 0, "conflict": j.to_js_config(), "jitter": s5._jitter_for(lv, o.seed), "actions": cross[k][:t].tolist()}
                if t:
                    n = await page.evaluate(s5.SAVE_CONFLICT_JS, [ep, env.H, key])
                    assert n == t, (n, t)
                    z = (await go(w, [{"seed": o.seed, "from": key, "t0": t, "conflict": s5._no_double_flip_js_conflict(j)}], False))[0]
                    row["end"] = [z["outcome"], z["steps"] + t]
                else:
                    row["end"] = [V[k ^ 1]["outcome"], V[k ^ 1]["steps"]]
                row["found"] = won(row["end"][0], row["end"][1], o)
                limit = env.H if mech == "mech2" else min(env.H, budget + tau(o))
                row["time"] = bool(t + V[k ^ 1]["steps"] <= limit)
                if t:
                    j = s5.lift(c)
                    await page.evaluate(s5.SAVE_CONFLICT_JS, [dict(ep, conflict=j.to_js_config(), actions=acts[k][:t].tolist()), env.H, key])
                    z = (await go(w, [{"seed": c.seed, "from": key, "t0": t, "conflict": s5._no_double_flip_js_conflict(j)}], False))[0]
                    row["same"] = won(z["outcome"], z["steps"] + t, c)
                P = x["obs"][t, r, :2] * (1248, 928)
                hid = [int(i) for i in dt.show_of(env.devices, rule[mech])[r]]
                # where the hidden devices are from the one who feels them, nearest first (centres, px)
                row["near"] = sorted(([i, env.devices[i]["g"], round(env.devices[i]["x"] - P[0]), round(env.devices[i]["y"] - P[1])] for i in hid),
                                     key=lambda q: q[2] ** 2 + q[3] ** 2)[:3]
            rows.append(row)
        f.write_text(json.dumps({"level": lv, "mech": mech, "group": g if g is not None else (list(s5.select_mech2_flip_group(lv)) or [None])[0] if mech == "mech2" else None,
                                 "hides": any(v for r in rule[mech].values() for v in r.values()), "budget": budget, "horizon": env.H, "seed0": SEED0,
                                 "pairs": PAIRS, "rows": rows}))
        print(name, "done", flush=True)


def summary(d: dict) -> dict:
    """The figures of one unit. share: by default branch; `found` the larger one."""
    out = {"view": [], "by": {}}
    for b in sorted({r["default"] for r in d["rows"]}, key=str):
        R = [r for r in d["rows"] if r["default"] == b]
        B = [r for r in R if r["both"]]
        out["view"].append(float(np.mean([r["view_won"] for r in R])))
        ok = [r for r in B if r["found"]]
        t = [r["t"] for r in B if r["t"] is not None]
        same = [r["same"] for r in B if "same" in r]
        out["by"][b] = {"n": len(B), "time": sum(bool(r["found"] or r.get("time")) for r in B) / max(1, len(B)), "same": float(np.mean(same)) if same else None, "found": len(ok) / len(B) if B else None, "body": sum(r["kind"] == "body" for r in ok) / max(1, len(B)),
                        "device": sum(r["kind"] == "device" for r in ok) / max(1, len(B)), "never": sum(r["kind"] == "never" for r in ok) / max(1, len(B)),
                        "t": [float(v) for v in np.percentile(t, [10, 50, 90])] if t else None}
    v = {b: x for b, x in out["by"].items() if x["found"] is not None}
    out["default"] = max(v, key=lambda b: v[b]["found"]) if v else None
    out["found"] = v[out["default"]]["found"] if v else None
    return out


def report(p: Path) -> None:
    for mech, title in (("mech1", "机制 I"), ("mech2", "机制 II")):
        print(f"\n### {title}\n\n| 关 | 组 | 规则有隐藏 | view 两分支 | 可比的对 | 默认分支 | 来得及得知 | 其中身体 / 别的机关 / 不需要知道 | 线索在第几步 P10/中位/P90 | 另一默认分支 | 上限：时间够从头再来 | 对照：原分支接手仍赢 | 结论 |")
        print("|--:|--:|---|---|--:|---|--:|---|---|--:|--:|--:|---|")
        for f in sorted(p.glob(f"{mech}_*.json"), key=lambda q: [int(v) for v in q.stem.split("_")[1:]]):
            d = json.loads(f.read_text())
            s = summary(d)
            if s["found"] is None:
                print(f"| {d['level']} | {d['group'] if d['group'] is not None else ''} | {'是' if d['hides'] else '否'} | {s['view'][0]:.2f} / {s['view'][1]:.2f} | 0 | — | — | — | — | — | — | — | view 不会，无法判断 |")
                continue
            x = s["by"][s["default"]]
            o = [v["found"] for b, v in s["by"].items() if b != s["default"]]
            verdict = "规则不隐藏" if not d["hides"] else "剔除" if s["found"] >= LIMIT else "对数不足" if x["n"] < 20 else "藏得住"
            print(f"| {d['level']} | {d['group'] if d['group'] is not None else ''} | {'是' if d['hides'] else '否'} | {s['view'][0]:.2f} / {s['view'][1]:.2f} | {x['n']} | {s['default']} | {s['found']:.0%} | "
                  f"{x['body']:.0%} / {x['device']:.0%} / {x['never']:.0%} | {' / '.join(f'{v:.0f}' for v in x['t']) if x['t'] else '—'} | {f'{o[0]:.0%}' if o and o[0] is not None else '—'} | {max(v['time'] for v in s['by'].values()):.0%} | {f"{x['same']:.0%}" if x['same'] is not None else '—'} | {verdict} |")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--pairs", type=int, default=PAIRS)
    ap.add_argument("--seed0", type=int, default=SEED0)
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    globals().update(PAIRS=a.pairs, SEED0=a.seed0)
    a.out.mkdir(parents=True, exist_ok=True)
    rules, sem = json.loads((de.D / "rule.json").read_text())["levels"], asyncio.Semaphore(4)

    async def one(u):
        async with sem:
            await unit(u, rules, a.out)
    await asyncio.gather(*map(one, a.units))


if __name__ == "__main__":
    asyncio.run(main())
