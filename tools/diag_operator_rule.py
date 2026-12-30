"""The operator of every group without counting games: the two rules of operator_rule/PLAN.md against retrain/operators.json (diagnosis).

  .venv/bin/python tools/diag_operator_rule.py --derive FILE      the two rules; does not open the list
  .venv/bin/python tools/diag_operator_rule.py --compare FILE     tables
Training levels only: everything goes through dp.TRAIN_LEVELS and assert_train_level.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import dag_pbrs as dp
import route_plan as rp
import stage05_train as s5

D = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_nocomm"
ROLES, REACH, SHARE = ("fb", "wg"), 96, .8
UNITS = [(9, None), (15, None), (21, None), (27, None), (31, None), (17, None), (23, None), (28, None), (17, 1), (27, 0), (28, 3), (28, 4)]


def cost_to(level: int, role: str, opened: frozenset, g: int) -> float | None:
    L = rp.graph(level, role, opened)[0]
    x, y = rp.load_sidecar(level)["spawn"][role]
    n, goals = L.near(int(x // rp.TILE), int(y // rp.TILE)), rp.trigger_nodes(level, role, opened, groups=(g,))
    return rp._dijkstra(level, role, opened, goals)[0].get(n) if n and goals else None


def leaves_without(level: int, role: str, opened: frozenset) -> bool:
    L = rp.graph(level, role, opened)[0]
    x, y = rp.load_sidecar(level)["spawn"][role]
    n, e = L.near(int(x // rp.TILE), int(y // rp.TILE)), rp.exit_node(level, role, opened)
    return bool(n and e) and n in rp._dijkstra(level, role, opened, (e,))[0]


def from_map(level: int) -> dict:
    dp.assert_train_level(level)
    groups = sorted({g for g, *_ in rp.triggers(level)})
    out, opened, turn = {}, frozenset(), 0
    while len(opened) < len(groups):
        turn += 1
        now = {g: [cost_to(level, r, opened, g) for r in ROLES] for g in groups if g not in opened}
        now = {g: c for g, c in now.items() if c != [None, None]}
        if not now:
            break
        for g, c in now.items():
            who, why = None, "both, neither much nearer"
            if None in c:
                who, why = ROLES[c.index(None) ^ 1], "only one gets there"
            else:
                rest = frozenset(groups) - {g}
                need = [not leaves_without(level, r, rest) for r in ROLES]
                if rp.trigger_mode(level, g) == "hold" and need[0] != need[1]:
                    who, why = ROLES[need.index(False)], "the other one needs it held"
                elif min(c) < .5 * max(c):
                    who, why = ROLES[int(c[1] < c[0])], "much nearer"
            out[g] = {"who": who, "why": why, "turn": turn, "cost": c}
        opened |= frozenset(now)
    for g in groups:
        out.setdefault(g, {"who": None, "why": "nobody gets there", "turn": None, "cost": [None, None]})
    return out


async def from_route(level: int, sem) -> dict:
    sk = {n.group: n.primary_operator for n in dp.load_skeleton(level).nodes if n.kind == "group_on"}
    async with sem, s5.LevelEnv(level, points=1) as env:
        e, = await env.play(None, [{"seed": env.ref["seed"], "actions": env.ref["actions"]}], comm=False, greedy=False, obs=False, protocol=None)
        P, n = np.vstack([e["states"][:1], e["states"]]), {d["g"]: [0, 0, 0] for d in env.devices if d["trig"] and d["g"] is not None}
        for t, _f, k, _v in e["events"]:
            d = env.devices[k]
            if d["trig"] and d["g"] is not None:
                near = [float(np.hypot(P[t, 4 * r] - d["x"], P[t, 4 * r + 1] - d["y"])) for r in (0, 1)]
                n[d["g"]][2 if min(near) > REACH else int(near[1] < near[0])] += 1
        out = {}
        for g, c in n.items():
            ref = next((ROLES[r] for r in (0, 1) if c[r] and c[r] >= SHARE * (c[0] + c[1])), None)
            out[g] = {"who": ref if ref == sk.get(g) else None, "skeleton": sk.get(g), "reference": ref, "count": c}
        return {"replay": [e["outcome"], e["steps"], env.ref["steps"]], "groups": out}


async def derive(f: Path, levels) -> None:
    sem = asyncio.Semaphore(4)
    R = await asyncio.gather(*[from_route(lv, sem) for lv in levels])
    f.write_text(json.dumps({str(lv): {"replay": r["replay"], "route": r["groups"], "map": from_map(lv)} for lv, r in zip(levels, R)}, indent=1))


def truth(level: int) -> dict:
    o = json.loads((D / "retrain/operators.json").read_text())["levels"][str(level)]
    out = {}
    for g, (a, b, _) in o["operations_fb_wg_nobody"].items():
        out[g] = "unused" if a + b < 5 else "wg" if int(g) in o["hidden_from"]["fb"] else "fb" if int(g) in o["hidden_from"]["wg"] else "shared"
    return out


def verdict(t: str, who: str | None) -> str:
    if t in ROLES:
        return "推不出" if who is None else "一致" if who == t else "不一致"
    return "一致" if who is None else "不一致"


def compare(f: Path) -> None:
    d = json.loads(f.read_text())
    rows = [(int(lv), g, t, x["route"].get(g, {"who": None}), x["map"].get(g, {"who": None})) for lv, x in d.items() for g, t in truth(int(lv)).items()]
    zh = {"fb": "火娃", "wg": "水娃", "shared": "共用", "unused": "没用上", None: "—"}
    print("重放与参考不同的关：", [(lv, x["replay"]) for lv, x in d.items() if x["replay"][0] != "success" or x["replay"][1] != x["replay"][2]] or "无")
    print("\n| 规则 | 组数 | 一致 | 其中点对人 | 不一致 | 其中点错人 | 推不出 |\n|---|--:|--:|--:|--:|--:|--:|")
    for name, i in (("一：依赖图 + 参考路线", 3), ("二：只用地图", 4)):
        v = [verdict(r[2], r[i]["who"]) for r in rows]
        print(f"| {name} | {len(v)} | {v.count('一致')} | {sum(x == '一致' and r[2] in ROLES for x, r in zip(v, rows))} | {v.count('不一致')} | "
              f"{sum(x == '不一致' and r[2] in ROLES for x, r in zip(v, rows))} | {v.count('推不出')} |")
    line = lambda r: (f"| {r[0]} | {r[1]} | {zh[r[2]]} | {zh[r[3].get('skeleton')]} / {zh[r[3].get('reference')]} | {zh[r[3]['who']]} | {verdict(r[2], r[3]['who'])} | "  # noqa: E731
                      f"{zh[r[4]['who']]} | {r[4].get('why')} {[None if c is None else round(c) for c in r[4].get('cost', [])]} | {verdict(r[2], r[4]['who'])} |")
    head = "| 关 | 组 | 名单 | 依赖图 / 参考 | 规则一 | 对照 | 规则二 | 规则二的理由 [火娃, 水娃代价] | 对照 |\n|--:|--:|---|---|---|---|---|---|---|"
    print("\n### 机制 II 的现用和备选组\n\n" + head)
    for lv, g in UNITS:
        for r in rows:
            if r[0] == lv and int(r[1]) == (g if g is not None else s5.select_mech2_flip_group(lv)[0]):
                print(line(r))
    print("\n### 全部组\n\n" + head)
    for r in rows:
        print(line(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--derive", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=list(dp.TRAIN_LEVELS))
    a = ap.parse_args()
    asyncio.run(derive(a.derive, a.levels)) if a.derive else compare(a.compare)
