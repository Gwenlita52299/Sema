"""plan3.md: why the families with a channel lose undisturbed games on level 31, and whether an earlier checkpoint does not. Replay only.

  python calm.py deaths      section 1 -> calm_deaths.json.gz
  python calm.py steps       section 2 -> calm_steps.json
  python calm.py report      tables of both
"""
import asyncio
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scratch as sc  # noqa: E402

s5, tr, dm, dt = sc.s5, sc.tr, sc.dm, sc.dt
DEATH0, N, STEP0, CONFIRM0 = 9_500_000, 256, 9_510_000, 9_520_000
ALL = sc.COMM + tuple(sc.NOCOMM)
VIEWS = ("normal", "muted", "silent", "hide", "fog", "fog+hide")
LV = 31


def kernel_that_says_who_died() -> None:
    old, make = "        if (wantObs) rec.obs = base64(obs.subarray(0, T * 2 * curObsDim));\n        if (trackComm)", tr.patched_kernel

    def patched():
        js = make()
        assert js.count(old) == 1
        return js.replace(old, "        rec.dead = [!!pers1.dying, !!pers2.dying];\n" + old)
    tr.patched_kernel = patched


def episodes(env, view: str) -> list[dict]:
    out = []
    for k in range(N):
        s = DEATH0 + k
        e = (s5.eval_set(LV, "mech2", 2, s) if view.startswith("fog") else s5.eval_set(LV, "none", 1, s))[0][0]
        js = e["conflict"]
        assert js["phase_theta"] == "A"
        if view == "fog":
            js = dict(js, diag={"show": [{}, {}], "poses": {}})
        elif view == "hide":
            js = dict(js, diag={"show": dt.show_of(env.devices, sc.RULES[str(LV)]["mech2"]), "poses": {}})
        out.append(dict(e, conflict=js))                    # fog+hide: the rule adds it, as in training
    return out


async def deaths() -> None:
    who, g = sc.hidden_group(LV)
    res, sem = {}, asyncio.Semaphore(4)

    async def one(fam, seed):
        comm = fam in sc.COMM
        actor, temp = sc.chosen(sc.stem(LV, fam, seed))
        w = s5.at_temperature(actor, temp)
        async with sem, s5.LevelEnv(LV, points=1) as env:
            for view in VIEWS:
                if not comm and view in ("muted", "silent"):
                    continue
                eps, rows = episodes(env, view), []
                if view == "silent":
                    eps = [dict(e, commActions=np.zeros((env.H, 2), int).tolist()) for e in eps]
                for i in range(0, N, 16):
                    for e in await env.play(w, eps[i:i + 16], comm=comm, greedy=not temp, obs=True, protocol=s5.PROTOCOL_STRICT if comm else None, cut=view == "muted"):
                        ops = dm.ops_of(env, e, g, who)
                        r = {"outcome": e["outcome"], "steps": e["steps"], "ops": ops,
                             "need": next((int(m[0]) for m in e.get("messages") or [] if m[1] == 1 - who and m[2] == 1 and m[3] == g), None)}
                        if e["outcome"] == "death":
                            d = 0 if e["dead"][0] else 1
                            x, y, vx, vy = map(float, e["states"][-1][4 * d:4 * d + 4])
                            near = sorted((float(np.hypot(x - v["x"], y - v["y"])), k) for k, v in enumerate(env.devices))
                            r.update(dead=[bool(v) for v in e["dead"]], x=round(x), y=round(y), vx=round(vx, 1), vy=round(vy, 1), near=[near[0][1], round(near[0][0])],
                                     deadly=bool((e["obs"][-1, d, 119:218] == 1).any()))
                        rows.append(r)
                res[f"{fam} {seed} {view}"] = rows
                print("done", fam, seed, view, flush=True)
            res["devices"] = [{k: d.get(k) for k in ("g", "trig", "x", "y")} for d in env.devices]
    await asyncio.gather(*[one(f, s) for f in ALL for s in sc.SEEDS])
    (HERE / "calm_deaths.json.gz").write_bytes(gzip.compress(json.dumps(res).encode(), mtime=0))


async def score(env, lv, actor, comm, temp, seed0, n) -> dict:
    res = await s5.evaluate(env, actor, comm, {"none": n, "mech2": 2 * n}, seed0, temp, protocol=s5.PROTOCOL_STRICT if comm else None)
    m = res["mech2"]
    rate = lambda v: 100 * float(np.mean([r["win"] for r in v]))  # noqa: E731
    return {"none": rate(res["none"]), "deaths": 100 * float(np.mean([r["outcome"] == "death" for r in res["none"]])), "mech2": rate(m),
            "A": rate([r for r in m if r["theta"] == "A"]), "B": rate([r for r in m if r["theta"] == "B"])}


def versions(lv, fam, seed) -> list:
    """(name, steps, actor that reads raw observations) of everything that was kept"""
    st, ln = sc.stem(lv, fam, seed), s5.Learner(fam)
    out = []
    if fam in sc.COMM:
        hist = json.loads(st.with_suffix(".json").read_text())["history"]
        for i, sd in enumerate(torch.load(st.with_suffix(".steps.pt"), map_location="cpu", weights_only=False)):
            a = s5.Learner(fam).actor
            a.load_state_dict(sd)
            out.append(("蒸馏后" if i == 0 else f"{hist[i - 1]['steps'] / 1e4:.0f} 万步", 0 if i == 0 else hist[i - 1]["steps"], s5.merged(a, ln.k, ln.c) if i == 0 else a))
    else:
        out = [("选中", -1, sc.chosen(st)[0]), ("末尾", 800_000, tr.end_weights(fam, st, lv)[0])]
    return out


async def steps() -> None:
    async def first(env, lv, fam, seed):
        out = []
        for i, (name, n, actor) in enumerate(versions(lv, fam, seed)):
            for t in s5.TEMPERATURES:
                out.append({"level": lv, "family": fam, "seed": seed, "i": i, "at": name, "steps": n, "temp": t, **await score(env, lv, actor, fam in sc.COMM, t, STEP0, 128)})
        if fam in sc.NOCOMM:
            actor, t = sc.chosen(sc.stem(lv, fam, seed))
            out.append({"level": lv, "family": fam, "seed": seed, "i": 0, "at": "选中", "chosen": True, "steps": -1, "temp": t, **await score(env, lv, actor, False, t, CONFIRM0, 256)})
        return out
    rows = [r for p in await sc.everywhere(first, ALL) for r in p]
    second = [r for r in rows if r.get("chosen")]
    rows = [r for r in rows if not r.get("chosen")]
    temp = {(lv, f, s): sc.chosen(sc.stem(lv, f, s))[1] for lv in sc.LEVELS for f in sc.NOCOMM for s in sc.SEEDS}
    for r in rows:
        r["ref"] = max(x["mech2"] for x in rows if (x["level"], x["seed"], x["at"]) == (r["level"], r["seed"], "选中") and x["temp"] == temp[x["level"], x["family"], x["seed"]])
        r["both"] = r["none"] >= 90 and r["mech2"] - r["ref"] >= 10

    async def again(env, lv, fam, seed):
        v = versions(lv, fam, seed)
        out = []
        for r in rows:
            if r["both"] and (r["level"], r["family"], r["seed"]) == (lv, fam, seed):
                ref = max(x["mech2"] for x in second if x.get("chosen") and (x["level"], x["seed"]) == (lv, seed))
                x = {k: r[k] for k in ("level", "family", "seed", "i", "at", "steps", "temp")} | await score(env, lv, v[r["i"]][2], fam in sc.COMM, r["temp"], CONFIRM0, 256)
                out.append(x | {"ref": ref, "both": x["none"] >= 90 and x["mech2"] - ref >= 10})
        return out
    more = [r for p in await sc.everywhere(again, ALL) for r in p]
    (HERE / "calm_steps.json").write_text(json.dumps({"first": rows, "confirm": second + more}, ensure_ascii=False) + "\n")


def report() -> None:
    D = json.loads(gzip.open(HERE / "calm_deaths.json.gz").read())
    dev, who = D.pop("devices"), ("F", "W")
    print("# 补查：无干扰的死亡与中途权重\n\n由 `calm.py report` 生成。\n\n## 1. L31，256 局同样的开局\n")
    print("| 权重 | 局 | 赢 % | 死 % | 超时 % | 死者 F / W | 死的步 中位（范围） | 身边有致命液体 | 操作者拨过 3 号组：赢的局 / 死的局 | 动手前听到 NEED 3 |\n|" + "---|" * 10)
    pc = lambda v: "—" if not len(v) else f"{100 * np.mean(v):.0f}%"  # noqa: E731
    for k, R in D.items():
        dead, won = [r for r in R if r["outcome"] == "death"], [r for r in R if r["outcome"] == "success"]
        t = [r["steps"] for r in dead]
        o = Counter(r["outcome"] for r in R)
        heard = [r["need"] is not None and (not r["ops"] or r["need"] <= r["ops"][0]) for r in R]
        f, s, v = k.split()
        print(f"| {f} {s} | {v} | {100 * o['success'] / len(R):.1f} | {100 * o['death'] / len(R):.1f} | {100 * o['timeout'] / len(R):.1f} | "
              f"{sum(r['dead'][0] for r in dead)} / {sum(r['dead'][1] for r in dead)} | {f'{np.median(t):.0f}（{min(t)}–{max(t)}）' if t else '—'} | {pc([r['deadly'] for r in dead])} | "
              f"{pc([bool(r['ops']) for r in won])} / {pc([bool(r['ops']) for r in dead])} | {pc(heard)} |")
    print("\n### 死在哪里（正常，每份权重最多的三处，按 96 像素格归并）\n\n| 权重 | 死者 | 位置中位 | 局数 | 步 中位 | 横向速度 中位 | 最近的机关（组，距离） |\n|" + "---|" * 7)
    for k, R in D.items():
        if not k.endswith(" normal"):
            continue
        cl = {}
        for r in R:
            if r["outcome"] == "death":
                d = 0 if r["dead"][0] else 1
                cl.setdefault((who[d], r["x"] // 96, r["y"] // 96), []).append(r)
        for key, v in sorted(cl.items(), key=lambda x: -len(x[1]))[:3]:
            n, _ = Counter(r["near"][0] for r in v).most_common(1)[0]
            m = lambda f: f"{np.median([r[f] for r in v]):.0f}"  # noqa: E731
            print(f"| {k[:-7]} | {key[0]} | {m('x')}, {m('y')} | {len(v)} | {m('steps')} | {m('vx')} | {'按钮' if dev[n]['trig'] else '门/平台/其他'} {dev[n]['g']}，{np.median([r['near'][1] for r in v]):.0f} |")
    J = json.loads((HERE / "calm_steps.json").read_text())
    print("\n## 2. 存下的各步权重（第一遍；每步取三个温度中无干扰达 90% 且机制 II 最高者，没有则取两项之和最高者）\n")
    print("| 关 | 家族 | 种子 | 时候 | 温度 | 无干扰 | 其中死亡 | 机制 II | A | B | 不通信较强者 | 兼顾 |\n|" + "---|" * 12)
    best = {}
    for r in J["first"]:
        k = (r["level"], r["family"], r["seed"], r["i"])
        q = (r["none"] >= 90, r["mech2"] + (0 if r["none"] >= 90 else r["none"]))
        if k not in best or q > best[k][0]:
            best[k] = (q, r)
    line = lambda r: (f"| L{r['level']} | {r['family']} | {r['seed']} | {r['at']} | {r['temp']:g} | {r['none']:.1f} | {r['deaths']:.1f} | {r['mech2']:.1f} | {r['A']:.1f} | {r['B']:.1f} | "  # noqa: E731
                      f"{r.get('ref', float('nan')):.1f} | {'是' if r.get('both') else '否'} |")
    for _, r in best.values():
        print(line(r))
    n = {f: (sum(r["both"] for r in J["first"] if r["family"] == f), sum(r["family"] == f for r in J["first"])) for f in ALL}
    print("\n第一遍符合“兼顾”的候选（步 × 温度）：" + "；".join(f"{f} {a} / {b}" for f, (a, b) in n.items()) + "。")
    print("\n### 复核（另一段种子，256 局 + 256 对；不通信选中权重作对照）\n\n| 关 | 家族 | 种子 | 时候 | 温度 | 无干扰 | 其中死亡 | 机制 II | A | B | 不通信较强者 | 兼顾 |\n|" + "---|" * 12)
    for r in J["confirm"]:
        print(line(r).replace("nan", "—"))
    print("\n## 3. 训练时的初筛记录（四家族对等；每步三个温度，各 32 局；取该步机制 II 最高且无干扰 ≥80% 者，没有则记“无”）\n\n| 关 | 家族 | 种子 | 各步 无干扰 / 机制 II |\n|" + "---|" * 4)
    for lv in sc.LEVELS:
        for f in ALL:
            for s in sc.SEEDS:
                C = json.loads(sc.stem(lv, f, s).with_suffix(".json").read_text())["selection"]["candidates"]
                cell = []
                for n in sorted({c["steps"] for c in C}):
                    ok = [c["win"] for c in C if c["steps"] == n and c["win"]["none"] >= .8]
                    w = max(ok, key=lambda x: x["mech2"], default=None)
                    cell.append("无" if w is None else f"{100 * w['none']:.0f}/{100 * w['mech2']:.0f}")
                print(f"| L{lv} | {f} | {s} | {'，'.join(cell)} |")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        kernel_that_says_who_died()
        tr.install()
        asyncio.run({"deaths": deaths, "steps": steps}[sys.argv[1]]())
