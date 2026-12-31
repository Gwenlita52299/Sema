"""Branch B of level 15 (experiments/stage05/diagnose_nocomm/l15_b/PLAN.md). Replays only.   diag_l15_b.py play LEVEL SEED [more] | tables"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E15 = ROOT / "experiments/stage05"
O = E15 / "diagnose_nocomm/l15_b"
SEED0, N, REPORT = 1_299_540_000, 64, 6
sys.path[:0] = [str(ROOT / "tools"), str(E15 / "diagnose_hidden_comm/pilot")]
# branch, fog, hiding, what the blind one is told every 10 steps (None: nothing more than the partner says), radius
CONDS = {"A": ("A", 1, 1, None, 0), "B": ("B", 1, 1, None, 0), "A_truth": ("A", 1, 1, 1, 0), "B_truth": ("B", 1, 1, 1, 0),
         "A_lie": ("A", 1, 1, 0, 0), "B_lie": ("B", 1, 1, 0, 0), "B_fog": ("B", 1, 0, None, 0),
         "none": ("A", 0, 0, None, 0), "none_fog": ("A", 1, 0, None, 0), "none_hide": ("A", 0, 1, None, 0), "none_far": ("A", 1, 0, None, 1e5)}
# the supplement of the plan: speech of the game of the next seed, of branch say (None: their own); way: the blind one starts out knowing the group is open
MORE = {"none_fog": {}, "B_fog": {}, "A_sayA": {"say": "A"}, "A_sayB": {"say": "B"}, "B_sayA": {"say": "A"}, "B_sayB": {"say": "B"}, "B_way": {"way": 1}}
CONDS.update({k: (k[0], 1, 1, None, 0) for k in MORE if k not in CONDS})
OLD = "    return out;\n  }\n\n  function strictV3Receive(q, step) {\n"
TELL = """    if (t.tell && step >= 2 && step % 10 === 2) {
      for (i = 0; i < q.lvB.devices.length; i++) {
        var d = q.lvB.devices[i];
        if (d.groupInt !== t.tell[0] || d.o.signal != null) continue;
        var open = +d.o.state ? 1 : 0;
        out.push({ sender: t.tell[1], commId: REPORT, group: t.tell[0], open: t.tell[2] ? open : 1 - open });
        break;
      }
    }
"""


def patch(js: str) -> str:
    a = "q.trial = Object.assign({ hear: ep.hear || null, rand: rng(seed ^ 0x51ab7c3d) }, cfg.trial || {}); }"
    for old, new in ((OLD, TELL + OLD), (a, a[:-1] + "q.trial.tell = ep.tell || null; q.lvB = lv; }")):
        assert js.count(old) == 1, old
        js = js.replace(old, new)
    return js


async def level(lv: int, pol: dict, conds, extra: bool = False) -> dict:
    import diag_l15 as d1
    import play as pp
    s5, dt, rt = pp.s5, pp.dt, pp.rt
    d1.SEED0 = SEED0
    g, out, said, trial = rt.TRIAL[lv], {}, {}, True
    async with s5.LevelEnv(lv, points=1) as env:
        C = d1.confs(s5, lv, N)
        show = dt.show_of(env.devices, rt.rule_of(lv)["mech2"])
        blind = [r for r in (0, 1) if show[r]][0]
        real = env.pool.run_page

        async def page(i, w, cfg):                         # {} turns the pilot's way of receiving on and changes nothing by itself
            return await real(i, w, {**cfg, "trial": {}} if trial else cfg)
        env.pool.run_page = page
        gate = next(i for i, d in enumerate(env.devices) if d["g"] == g and not d["trig"])
        levers = [(d["x"], d["y"]) for d in env.devices if d["g"] == g and d["trig"]]
        for name, (w, greedy) in pol.items():
            for cond in conds:
                th, fog, hide, tell, far = CONDS[cond]
                more = MORE[cond] if extra else None
                eps = []
                for c in C[th]:
                    js = (c if fog else s5.lift(c)).to_js_config()
                    if hide or more is not None:           # an empty one keeps the rule of play.install() away as well
                        js["diag"] = {"show": show if hide else [{}, {}], "poses": {}}
                    if far:
                        js["fog_radius_px"] = far
                    eps.append({"seed": c.seed, "conflict": js, "jitter": s5._jitter_for(lv, c.seed), **({} if tell is None else {"tell": [g, 1 - blind, tell]})})
                    if more and more.get("way"):
                        eps[-1]["known"] = {"memory": [{"on": {}, "recv": {str(g): 1} if r == blind else {}, "turns": {}, "was": {}} for r in (0, 1)]}
                if more and more.get("say"):
                    pp.SEED0, key = SEED0, lambda x: (x["seed"], pp.tr.branch(x["conflict"]))
                    if (name, "said") not in said:
                        said[name, "said"] = {}
                        for t2 in "AB":
                            own = [{"seed": c.seed, "conflict": dict(c.to_js_config(), diag={"show": show, "poses": {}}), "jitter": s5._jitter_for(lv, c.seed)} for c in C[t2]]
                            trial = True
                            for x, e in zip(own, await d1.play(env, w, own, comm=True, protocol=s5.PROTOCOL_STRICT, greedy=greedy)):
                                said[name, "said"][key(x)] = (e["commActions"], e["messages"])
                    eps = pp.with_speech(eps, said[name, "said"], more["say"] != th, env.H, N)
                trial = True
                E = await d1.play(env, w, eps, comm=True, protocol=s5.PROTOCOL_STRICT, greedy=greedy)
                if cond == "B":                            # the patched kernel without any change of what is heard is the kernel
                    trial = False
                    F = await d1.play(env, w, eps[:16], comm=True, protocol=s5.PROTOCOL_STRICT, greedy=greedy)
                    assert all((e["states"].tobytes(), e["messages"]) == (f["states"].tobytes(), f["messages"]) for e, f in zip(E, F))
                rows = []
                for e, c in zip(E, C[th]):
                    r = d1.record(env, e, c)
                    on, turns = bool(e["dev0"][gate]), []
                    r["open0"] = on
                    for t, _f, i, v in e["events"]:
                        if i == gate and bool(v) != on:
                            on = bool(v)
                            d = [min(float(np.hypot(e["states"][min(t, len(e["states"]) - 1), 4 * k] - x, e["states"][min(t, len(e["states"]) - 1), 4 * k + 1] - y)) for x, y in levers) for k in (0, 1)]
                            turns.append([int(t), int(on), round(d[0]), round(d[1])])
                    gx, gy = env.devices[gate]["x"], env.devices[gate]["y"]
                    p = 1 - blind
                    near = np.flatnonzero(np.hypot(e["states"][:, 4 * p] - gx, e["states"][:, 4 * p + 1] - gy) <= 192)
                    r.update(turns=turns, sees=int(near[0]) if len(near) else None,
                             said=[[int(m[0]), int(m[5])] for m in e["messages"] if m[2] == REPORT and m[1] == p and m[3] == g],
                             n_msgs=len(e["messages"]), lever_dist=[round(float(min(np.hypot(e["states"][t, 4 * blind] - x, e["states"][t, 4 * blind + 1] - y) for x, y in levers))) for t in range(0, e["steps"], 10)],
                             end_xy=[[round(float(v)) for v in e["states"][-1, 4 * k:4 * k + 2]] for k in (0, 1)])
                    rows.append(r)
                out[f"{name}|{cond}"] = rows
                print(lv, name, cond, round(100 * np.mean([r["outcome"] == "success" for r in rows])) if lv == 17 else "", flush=True)
        env.pool.run_page = real
        return {"level": lv, "blind": blind, "sync": [[int(t), None if h is None else int(h), bool(st), None if k is None else int(k)] for t, h, _, st, k in env.shape.sync], "games": out}


async def main() -> None:
    import play as pp
    pp.EDITS, kernel = pp.EDITS, pp.kernel
    pp.kernel = lambda: patch(kernel())
    pp.install()
    T, s5 = pp.tt.TeacherPolicy, pp.s5

    def pol(p):
        q = T.from_checkpoint(p, device="cpu")
        t = float(q.metadata["temperature"])
        return s5.at_temperature(q.actor, t), not t
    f = "oracle_comm_gru"
    lv, s, extra = int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4
    base = E15 / ("diagnose_nocomm/l15_long/weights" if lv == 15 else "diagnose_hidden_comm/pilot/weights")
    r = await level(lv, {f"{f}_s{s}": pol(base / f"s{s}/{f}/level_{lv}.pt")}, MORE if extra else [c for c in CONDS if c not in MORE] if lv == 15 else ("A", "B", "A_truth", "B_truth", "A_lie", "B_lie"), extra)
    (O / f"games_{lv}_s{s}{'_more' if extra else ''}.json").write_text(json.dumps(r, separators=(",", ":")))


def tables() -> None:
    pct = lambda x: f"{100 * np.mean(x):.0f}" if len(x) else "—"  # noqa: E731
    med = lambda x: f"{np.median(x):.0f}" if len(x) else "—"  # noqa: E731
    for lv in (15, 17):
        D = [json.loads(p.read_text()) for p in sorted(O.glob(f"games_{lv}_s*.json"))]
        d = dict(D[0], games={k: v for x in D for k, v in x["games"].items()})
        b, who = d["blind"], ("Fireboy", "Watergirl")
        print(f"\n## L{lv}（被瞒的是 {who[b]}，每格 {N} 局）\n\n| 权重 | 条件 | 胜率 | 反转组变过 | 第一次变：步 | 是 {who[b]} | 变了几次 | 结束时开着 | 同伴看得见门：局 | 第几步 | 报过：局 | 第几步 | 第一次变之前听到真话 | 从没变过：局 | 其中胜 | 停在路线 F / W |\n|" + "---|" * 16)
        for k, R in d["games"].items():
            name, c = k.split("|")
            t = [r for r in R if r["turns"]]
            first = [r["turns"][0] for r in t]
            told = [any(s < r["turns"][0][0] and o == int(r["open0"]) for s, o in r["said"]) for r in t]
            S, P, Q = [r["sees"] for r in R if r["sees"] is not None], [r["said"][0][0] for r in R if r["said"]], [r for r in R if not r["turns"]]
            print(f"| {name} | {c} | {pct([r['outcome'] == 'success' for r in R])} | {pct([bool(r['turns']) for r in R])} | {med([x[0] for x in first])} | {pct([x[2 + b] < x[3 - b] for x in first])} | "
                  f"{np.mean([len(r['turns']) for r in R]):.1f} | {pct([r['turns'][-1][1] if r['turns'] else r['open0'] for r in R])} | {pct([r['sees'] is not None for r in R])} | {med(S)} | {pct([bool(r['said']) for r in R])} | {med(P)} | "
                  f"{pct(told)} | {len(Q)} | {pct([r['outcome'] == 'success' for r in Q])} | {med([r['who'][0]['at'] for r in R])} / {med([r['who'][1]['at'] for r in R])} |")


if __name__ == "__main__":
    tables() if sys.argv[1] == "tables" else asyncio.run(main())
