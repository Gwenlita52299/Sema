"""Mechanism II: can the one who sees the gates pull the lever itself, without a word? Method, limits and verdicts: operator_rule/SWAP_PLAN.md.

  .venv/bin/python tools/diag_swap.py --out DIR [--units 9: 27:0 ...]       LEVEL:GROUP, no group = the level's own flip group
  .venv/bin/python tools/diag_swap.py --report DIR
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_hideable as dh
import diag_message as dm
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import route_plan as rp
import stage05_train as s5

SEED0, TRY, PAIRS, LIMIT, CELLS, ROLLS, LEN, PRESSES, MOST, SAMPLES = 1_299_508_000, 32, 6, 250_000, 8, 16, 24, 6, 16, 8
UNITS = ("9:", "15:", "23:", "31:", "28:", "28:3", "21:", "27:0", "17:1", "28:4")
SELF, LEFT, RIGHT = False, [1, 3, 5, 6, 8], [2, 4, 5, 7, 9]
CONTROL = {(21, 3), (27, 0), (17, 1), (28, 4)}


class Pair:
    def __init__(self, env, w, rule, g, op, quiet, busy, X, seed):
        self.env, self.w, self.rule, self.g, self.op, self.see, self.quiet, self.busy = env, w, rule, g, op, 1 - op, quiet, busy
        self.X = np.vstack([X, np.zeros((env.H, 2), int)])[:env.H]
        self.rng = np.random.default_rng([seed, env.level, g])
        self.dist, self.cost = {}, 0
        goals = rp.trigger_nodes(env.level, ("fb", "wg")[self.see], None, groups=(g,))
        self.plan = rp._dijkstra(env.level, ("fb", "wg")[self.see], None, goals)[0], rp.graph(env.level, ("fb", "wg")[self.see], None)[0]
        self.levers = [(d["x"], d["y"]) for d in env.devices if d["trig"] and d["g"] == g]

    async def play(self, eps, w=None, obs=False):
        out = []
        for i in range(0, len(eps), 16):
            out += await self.env.play(w[0] if w else None, eps[i:i + 16], comm=False, greedy=bool(w and w[1]), obs=obs, protocol=None)
        return out

    def start(self, c, acts, masked=True):
        c = c if masked else s5.lift(c)
        e = {"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(self.env.level, c.seed), "actions": np.asarray(acts).tolist()}
        return dt.with_rule(e, self.env.devices, self.rule) if masked else e

    async def at(self, prefix, key):
        n = await self.env.pool.pages[0].evaluate(s5.SAVE_CONFLICT_JS, [self.start(self.busy, prefix, False), self.env.H, key])
        assert n == len(prefix), (n, len(prefix))
        return {"from": key, "t0": len(prefix), "conflict": s5._no_double_flip_js_conflict(s5.lift(self.busy))}

    def pulls(self, e, first=None):
        """(step, who) of every change of a lever of the group"""
        P, out = np.vstack([e["states"][:1], e["states"]]), []
        for t, _f, k, _v in e["events"]:
            d = self.env.devices[k]
            if d["trig"] and d["g"] == self.g:
                near = [float(np.hypot(P[t + 1, 4 * r] - d["x"], P[t + 1, 4 * r + 1] - d["y"])) for r in (0, 1)]
                out.append((int(t), None if min(near) > dm.REACH else int(near[1] < near[0])))
        return out

    def far(self, cell):
        if cell not in self.dist:
            n = self.plan[1].near(*cell)
            d = self.plan[0].get(n) if n else None
            self.dist[cell] = d if d is not None else 60 + min(np.hypot(cell[0] * 32 - x, cell[1] * 32 - y) for x, y in self.levers) / 16
        return self.dist[cell]

    async def takeover(self, prefix):
        """Wins from the moment of the pull, each replayed from the start under the rule"""
        base, full = await self.at(prefix, "pulled"), []
        for z in await self.play([dict(base, seed=1000 + i) for i in range(SAMPLES)], self.w):
            a = np.vstack([prefix, z["actions"].astype(int)])
            b = np.vstack([a, np.zeros((self.env.H, 2), int)])[:self.env.H]
            b[:, self.op] = self.X[:, self.op]
            b[:len(prefix)] = prefix
            full += [a, b]
        res = []
        E = await self.play([self.start(self.busy, a) for a in full], obs=True)
        for i, (a, e) in enumerate(zip(full, E)):
            if i % 2 and e["outcome"] != "success":
                t = dh.clue(e, self.q, self.op)[0]
                if t is None or t <= len(prefix) or t >= e["steps"]:
                    continue
                z, = await self.play([dict(await self.at(a[:t], "later"), seed=2000 + i)], self.w)
                a = np.vstack([a[:t], z["actions"].astype(int)])
                e, = await self.play([self.start(self.busy, a)], obs=True)
            if e["outcome"] != "success":
                continue
            a = a[:e["steps"]]
            left = {r: dn.first(a[:, r] != self.X[:len(a), r]) for r in (self.op, self.see)}
            saw = {r: dh.clue(e, self.q, r)[0] for r in (self.op, self.see)}
            ok = all(left[r] is None or (saw[r] is not None and left[r] >= saw[r]) for r in left)
            own = any(who == self.op for _, who in self.pulls(e))
            res.append({"steps": e["steps"], "strict": bool(ok and not own), "operator_pulled": own, "left_X": [left[self.op], left[self.see]],
                        "saw": [saw[self.op], saw[self.see]], "pull": len(prefix), "actions": a.tolist()})
        return res

    async def run(self):
        m, self.q = await self.play([self.start(self.busy, self.X)], obs=True), None
        self.q, = await self.play([self.start(self.quiet, self.X)], obs=True)
        assert self.q["outcome"] == "success"
        know, kind, _ = dh.clue(m[0], self.q, self.see)
        touch, how, _ = dh.clue(m[0], self.q, self.op)
        plans = [self.X]                                   # the operator goes on as usual, or stands still from t_touch on
        if touch is not None and not SELF:
            plans.append(self.X.copy())
            plans[1][touch:, self.op] = 0
        if SELF and m[0]["outcome"] == "death":            # the one who is not moved by the search must live for the check to mean anything
            plans.append(self.X.copy())
            plans[1][max(0, m[0]["steps"] - 15):, self.op] = 0
        s0 = know if know is not None else 0
        s0 = min(s0, m[0]["steps"] - 1)
        out = {"t_know": know, "know_by": kind, "t_touch": touch, "touch_by": how, "X_in_busy": [m[0]["outcome"], m[0]["steps"]], "X_in_quiet": self.q["steps"], "wins": []}
        cells, spent, tried, first = {}, 0, 0, None
        for i, plan in enumerate(plans):
            z, = await self.play([self.start(self.busy, plan, False)])     # he may leave the usual way at any step from s0 on
            end = min([z["steps"] - (4 if z["outcome"] == "death" else 0)] + [t for t, _ in self.pulls(z)])
            if s0 > end:
                continue
            on = {}
            for t in range(end + 1):
                if t >= s0:
                    x, y = (z["states"][t - 1] if t else m[0]["states"][0])[4 * self.see:4 * self.see + 2]
                    cells.setdefault((int(x // 32), int(y // 32), tuple(sorted(on.items())), i), [plan[:t], 0])
                on.update((k, v) for u, _f, k, v in z["events"] if u == t and self.env.devices[k]["trig"])
        while cells and spent < LIMIT and tried < MOST and not (tried >= PRESSES and any(x["strict"] for x in out["wins"])):
            ks = list(cells)
            near = sorted(ks, key=lambda c: self.far(c[:2]) + 4 * cells[c][1])[:CELLS // 2]
            rest = sorted(ks, key=lambda c: (cells[c][1], self.rng.random()))[:CELLS - CELLS // 2]
            pulled = []
            for c in dict.fromkeys(near + rest):
                pre, _ = cells[c]
                cells[c][1] += 1
                n = min(LEN, self.env.H - len(pre))
                if n < 2:
                    continue
                base, E = (await self.at(pre, "cell")) if len(pre) else {k: v for k, v in self.start(self.busy, [], False).items() if k != "actions"}, []
                for i in range(ROLLS):
                    few = (LEFT, RIGHT, 10, 10)[i % 4]           # half of them mostly keep to one side
                    a = np.zeros((n, 2), int)
                    a[:, self.op] = plans[c[3]][len(pre):len(pre) + n, self.op]
                    a[:, self.see] = np.concatenate([np.full(self.rng.integers(1, 9), self.rng.choice(few if self.rng.random() < .8 else 10)) for _ in range(n)])[:n]
                    E.append(a)
                for a, e in zip(E, await self.play([dict(base, actions=a.tolist()) for a in E])):
                    spent += e["steps"]
                    alive = e["steps"] - (4 if e["outcome"] == "death" else 0)
                    pu = self.pulls(e)
                    if pu:
                        if pu[0][1] == self.see and pu[0][0] + 1 <= alive:
                            pulled.append(np.vstack([pre, a[:pu[0][0] + 1]]).astype(int))
                        alive = min(alive, pu[0][0])
                    on, ev = dict(c[2]), {}
                    for t, _f, k, v in e["events"]:
                        ev.setdefault(t, []).append((k, v))
                    for t in range(alive):
                        on.update((k, v) for k, v in ev.get(t, []) if self.env.devices[k]["trig"])
                        x, y = e["states"][t, 4 * self.see:4 * self.see + 2]
                        key = (int(x // 32), int(y // 32), tuple(sorted(on.items())), c[3])
                        if key not in cells or len(pre) + t + 1 < len(cells[key][0]):
                            cells[key] = [np.vstack([pre, a[:t + 1]]).astype(int), cells[key][1] if key in cells else 0]
            for a in sorted(pulled, key=len)[:2]:
                first = first or len(a)
                tried += 1
                out["wins"] += await self.takeover(a)
        best = sorted(out["wins"], key=lambda x: (not x["strict"], x["steps"]))[:1]
        out.update(spent=spent, cells=len(cells), pulls=tried, first_pull=first, n_wins=len(out["wins"]), n_strict=sum(x["strict"] for x in out["wins"]),
                   closest=round(float(min((self.far(c[:2]) for c in cells), default=999)), 1), wins=best)
        return out


async def unit(name: str, rules: dict, out: Path) -> None:
    lv, g = name.split(":")
    lv, g = int(lv), int(g) if g else s5.select_mech2_flip_group(int(lv))[0]
    f = out / f"level_{lv:02d}_group_{g}.json"
    if f.exists():
        return
    rule = dh.rule_for(lv, "mech2", g, rules)
    op = 0 if rule["mech2"]["fb"]["gates"] else 1
    async with s5.LevelEnv(lv, points=1) as env:
        S = [dh.flipped(c, g) for _, c in s5.eval_set(lv, "mech2", 2 * TRY, SEED0)]
        w = de.weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt")
        V = await de.games(env, w, [s5.lift(c) for c in S], None)
        budget, _ = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        rows, seen = [], 0
        for k in range(0, len(S), 2):
            if len(rows) == PAIRS:
                break
            seen += 1
            if any(V[k + i]["outcome"] != "success" for i in (0, 1)):
                continue
            ops = [dm.ops_of(env, V[k + i], g, op) for i in (0, 1)]
            lone = [[t for t in ops[i] if not any(abs(t - u) <= 10 for u in ops[1 - i])] for i in (0, 1)]
            if len(ops[0]) == len(ops[1]) or not lone[int(len(ops[1]) > len(ops[0]))]:
                continue
            b = int(len(ops[1]) > len(ops[0]))
            p = Pair(env, w, rule, g, 1 - op if SELF else op, S[k + 1 - b], S[k + b], V[k + 1 - b]["actions"].astype(int), S[k].seed)
            r = await p.run()
            rows.append(dict(r, seed=S[k].seed, busy=S[k + b].phase_theta, operator_op=lone[b][0], view_busy=V[k + b]["steps"]))
            print(name, S[k].seed, {x: r[x] for x in ("t_know", "t_touch", "first_pull", "n_wins", "n_strict", "spent")}, [x["steps"] for x in r["wins"]], flush=True)
        f.write_text(json.dumps({"level": lv, "group": g, "operator": ("fb", "wg")[op], "budget": budget, "horizon": env.H, "seed0": SEED0, "looked_at": seen, "rows": rows}))
        print(name, "done", flush=True)


def report(d: Path) -> None:
    print("| 关 | 组 | 操作者 | 对数 | 一：拨到 | 二：H 内赢 | 其中 B_L 内 | 三：事先知道 | 三条同时且重放通过（H） | 同左（B_L） | 只有宽松 | t_知 中位 | 操作者本该拨 中位 | 他拨到 中位 | 赢局步数 中位（H / B_L） | 结论 |")
    print("|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|---|")
    med = lambda v: f"{np.median(v):.0f}" if v else "—"  # noqa: E731
    for f in sorted(d.glob("level_*.json")):
        j = json.loads(f.read_text())
        R, n = j["rows"], len(j["rows"])
        best = [r["wins"][0] for r in R if r["wins"]]
        hole = [r["wins"][0] for r in R if r["wins"] and r["wins"][0]["strict"] and r["t_know"] is not None]
        in_b = lambda v: sum(x["steps"] <= j["budget"] for x in v)  # noqa: E731
        res = "没有合格的对" if not n else "漏洞成立" if hole else "宽松成立" if best else "拨到了，没找到赢法" if any(r["pulls"] for r in R) else "这个上限内没找到"
        tag = "（对照）" if (j["level"], j["group"]) in CONTROL else ""
        print(f"| {j['level']}{tag} | {j['group']} | {'火娃' if j['operator'] == 'fb' else '水娃'} | {n} | {sum(r['pulls'] > 0 for r in R)} | {len(best)} | {in_b(best)} | "
              f"{sum(r['t_know'] is not None for r in R)} | {len(hole)} | {in_b(hole)} | {len(best) - len(hole)} | {med([r['t_know'] for r in R if r['t_know'] is not None])} | "
              f"{med([r['operator_op'] for r in R])} | {med([r['first_pull'] for r in R if r['first_pull']])} | {med([x['steps'] for x in best])}（{j['horizon']} / {j['budget']}） | {res} |")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--pairs", type=int, default=PAIRS)
    ap.add_argument("--self", dest="self_", action="store_true", help="check of the search: the usual operator is the one it moves")
    ap.add_argument("--limit", type=int, default=LIMIT)
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    globals().update(SELF=a.self_, SEED0=a.seed0, PAIRS=a.pairs, LIMIT=a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    rules, sem = json.loads((de.D / "rule.json").read_text())["levels"], asyncio.Semaphore(4)

    async def one(u):
        async with sem:
            await unit(u, rules, a.out)
    await asyncio.gather(*map(one, a.units))


if __name__ == "__main__":
    asyncio.run(main())
