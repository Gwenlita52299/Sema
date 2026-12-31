"""The tables of l15_why/RESULT.md from its games/ and inputs_*.json.   diag_l15_tables.py > tables.md"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

O = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_nocomm/l15_why"
G = {}
for f in sorted((O / "games").glob("L*.json")):
    d = json.loads(f.read_text())
    G.setdefault(d["level"], {"sync": d["sync"], "len": d["route_len"], "g": {}})["g"].update(d["games"])
ORDER = ("formal_view", *(f"{f}_s{s}" for f in ("no_comm_mlp", "oracle_comm", "no_comm_gru", "oracle_comm_gru") for s in (1, 2)), "formal_no_comm_mlp", "formal_no_comm_gru")
C = ("none", "hide", "fog", "both", "B_open", "B_fog", "B")
win = lambda R: 100 * np.mean([r["outcome"] == "success" for r in R])  # noqa: E731
FLIP = {15: "2", 17: "1", 21: "3"}

print("## 胜率（%）\n\n| 关 | 权重 | " + " | ".join(C) + " | none 2H | both 2H | B 2H |\n|--:|---|" + "--:|" * 10)
for lv in (15, 17, 21):
    for p in ORDER:
        g = G[lv]["g"]
        print(f"| {lv} | {p} | " + " | ".join(f"{win(g[f'{p}|{c}']):.0f}" for c in C) + " | " +
              " | ".join(f"{win(g[f'{p}|{c}|2H']):.0f}" if f"{p}|{c}|2H" in g else "—" for c in ("none", "both", "B")) + " |")

# where a lost game of A stops: the route index of whoever is behind, between the operations of the reference run
print("\n## A 支（雾＋藏）输掉的局，落后的人停在参考路线的哪一段（%）\n")
S = [(t, g, on, w) for t, g, on, w in G[15]["sync"]]
cut = [0, 100, 150, 200, 240, 300, 340, 400, 439]
print("| 权重 | 输 | " + " | ".join(f"{a}–{b}" for a, b in zip(cut, cut[1:])) + " | 落后的是 F / W |\n|---|--:|" + "--:|" * len(cut))
for p in ORDER:
    R = [r for r in G[15]["g"][f"{p}|both"] if r["outcome"] != "success"]
    m = [min(w["at"] for w in r["who"]) for r in R]
    f = np.mean([r["who"][0]["at"] < r["who"][1]["at"] for r in R])
    print(f"| {p} | {len(R)} | " + " | ".join(f"{100 * x / len(R):.0f}" for x in np.histogram(m, cut)[0]) + f" | {100 * f:.0f} / {100 - 100 * f:.0f} |")

print("\n参考路线上的操作（步，组，开 / 关，谁）：" + "；".join(f"{t} {g}{'开' if on else '关'} {'FW'[w] if w is not None else '-'}" for t, g, on, w in S))

print("\n## B 支：结束时反转组是关着的（%），以及 B 开始就开着，所以关着 = 有人拨了它\n\n| 关 | 权重 | B 胜率 | 结束时关着 | 其中输 |\n|--:|---|--:|--:|--:|")
for lv in (15, 17, 21):
    for p in ORDER:
        R = G[lv]["g"][f"{p}|B"]
        shut = [int(FLIP[lv]) not in r["end_open"] for r in R]
        lost = [r["outcome"] != "success" for r in R]
        print(f"| {lv} | {p} | {win(R):.0f} | {100 * np.mean(shut):.0f} | {100 * np.mean([l for l, s in zip(lost, shut) if s]) if any(shut) else float('nan'):.0f} |")

print("\n## 从头开始的对局得到的奖励（每人每局合计的中位数，A 雾＋藏 / B；两人之和）\n\n| 关 | 权重 | A | B | 最后 200 步 A |\n|--:|---|--:|--:|--:|")
for lv in (15, 17, 21):
    for p in ORDER[1:]:
        a, b = G[lv]["g"][f"{p}|both"], G[lv]["g"][f"{p}|B"]
        print(f"| {lv} | {p} | {np.median([r['reward'] for r in a]):.1f} | {np.median([r['reward'] for r in b]):.1f} | {np.median([r['reward_late'] for r in a]):.1f} |")

print("\n## 输入：按 `view` 的按键重放，路标（航点）与看得见全图时相同的步数比例，F / W；标签差 = `view` 看全图与看遮挡图的动作分布总变差\n\n| 关 | 条件 | 路标相同 F / W | 标签差 F / W |\n|--:|---|---|---|")
for lv in (15, 17, 21):
    w = json.loads((O / f"inputs_{lv}.json").read_text())["way"]
    for c in C[1:]:
        s, t = np.mean([x["same"] for x in w[c]], 0), np.mean([x["tv"] for x in w[c]], 0)
        print(f"| {lv} | {c} | {s[0]:.0%} / {s[1]:.0%} | {t[0]:.2f} / {t[1]:.2f} |")

print("\n## 蒸馏里机制 II 的有效权重（0–1，F / W），和走到路线的几成（两人较小者，中位）\n\n| 关 | 谁在走 | A 权重 | B 权重 | A 走到 | B 走到 |\n|--:|---|---|---|--:|--:|")
for lv in (15, 17, 21):
    d = json.loads((O / f"inputs_{lv}.json").read_text())
    for k, a in d["distill"].items():
        who, mech = k.split("|")
        if mech == "mech2":
            z = [[x for x in a if x["b"] == b] for b in (False, True)]
            q = [np.mean([x["weight"] for x in y], 0) for y in z]
            r = [100 * np.median([min(x["far"]) for x in y]) / (d["route_len"] - 1) for y in z]
            print(f"| {lv} | {who} | {q[0][0]:.2f} / {q[0][1]:.2f} | {q[1][0]:.2f} / {q[1][1]:.2f} | {r[0]:.0f}% | {r[1]:.0f}% |")
