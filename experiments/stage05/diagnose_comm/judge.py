"""Answers of plan.md from trial_games.jsonl.gz. Written before any result of the trial was seen."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
rows = [json.loads(x) for x in gzip.open(HERE / "trial_games.jsonl.gz", "rt")]
G = defaultdict(lambda: defaultdict(list))
for r in rows:
    G[r["arm"], r["level"], r["train_seed"], r["weights"], r["cond"], r["mech"]][r["seed"]].append(r["win"])
TEMP = {(r["arm"], r["level"], r["train_seed"], r["weights"]): r["temp"] for r in rows if r["cond"] == "normal"}


def win(*k) -> float:
    return 100 * float(np.mean([w for v in G[k].values() for w in v]))


def score(a, lv, s, weights="last", cond="normal") -> float:
    return (win(a, lv, s, weights, cond, "mech1") + win(a, lv, s, weights, cond, "mech2")) / 2


def boot(x, y) -> tuple[float, float]:
    """95 % interval of score(x) - score(y) over the game seeds; the training seed is not in it."""
    d = 0
    for m in ("mech1", "mech2"):
        a, b = G[(*x, m)], G[(*y, m)]
        assert a.keys() == b.keys()
        diff = np.array([np.mean(a[k]) - np.mean(b[k]) for k in a])
        d = d + diff[RNG.integers(0, len(diff), (4000, len(diff)))].mean(1) / 2
    return tuple(100 * np.percentile(d, (2.5, 97.5)))


ARMS = [(a, lv, s) for lv in (15, 24) for a in ("N", "C", "D") for s in (1, 2)] + [
    (f, 15, s) for f in ("oracle_comm", "no_comm_mlp", "oracle_comm_gru", "no_comm_gru") for s in (1, 2)]
print("# B 的结果\n\n由 `judge.py` 从 `trial_games.jsonl.gz` 生成；对局种子 9_100_000 起。成绩 = 机制 I 与机制 II 胜率的平均，单位为百分点。\n")
print("## 1. 各段成绩\n\n| 关 | 臂 | 训练种子 | 末尾：成绩 | 机制 I | 机制 II | 无干扰 | 温度 | 按正式规则选中：成绩 | 无干扰 |\n|" + "---|" * 10)
for a, lv, s in ARMS:
    v = [score(a, lv, s), *(win(a, lv, s, "last", "normal", m) for m in ("mech1", "mech2", "none"))]
    print(f"| {lv} | {a} | {s} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {TEMP[a, lv, s, 'last']:g} | {score(a, lv, s, 'chosen'):.1f} | {win(a, lv, s, 'chosen', 'normal', 'none'):.1f} |")

UNITS = [(lv, s) for lv in (15, 24) for s in (1, 2)]
print("\n## 2. 单元内的差（末尾权重；方括号为换对局种子的 95% 区间，不含训练运气）\n\n| 关 | 训练种子 | C−N | D−C | D−N | 无干扰 C−N | 无干扰 D−N |\n|" + "---|" * 7)
D = defaultdict(list)
for lv, s in UNITS:
    cells = []
    for x, y in (("C", "N"), ("D", "C"), ("D", "N")):
        d = score(x, lv, s) - score(y, lv, s)
        lo, hi = boot((x, lv, s, "last", "normal"), (y, lv, s, "last", "normal"))
        D[x + y].append(d)
        cells.append(f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    for x in "CD":
        D["none" + x].append(win(x, lv, s, "last", "normal", "none") - win("N", lv, s, "last", "normal", "none"))
        cells.append(f"{D['none' + x][-1]:+.1f}")
    print(f"| {lv} | {s} | " + " | ".join(cells) + " |")
print("| 平均 | | " + " | ".join(f"{np.mean(D[k]):+.1f}" for k in ("CN", "DC", "DN", "noneC", "noneD")) + " |")

L = {p: [score(p[0], 15, s) - score(p[1], 15, s) for s in (1, 2)] for p in (("oracle_comm_gru", "no_comm_gru"), ("oracle_comm", "no_comm_mlp"))}
print("\n## 3. L15 从头训 120 万步：通信−不通信\n\n| 结构 | 种子 1 | 种子 2 |\n|---|---|---|")
for (x, y), v in L.items():
    print(f"| {x} − {y} | " + " | ".join("{:+.1f} [{:+.1f}, {:+.1f}]".format(d, *boot((x, 15, s, "last", "normal"), (y, 15, s, "last", "normal"))) for s, d in zip((1, 2), v)) + " |")

cn, dc, g = D["CN"], D["DC"], L["oracle_comm_gru", "no_comm_gru"]
ans = {
    "1a 加信道不变差": "成立" if min(cn) >= -5 else "不成立" if np.mean(cn) <= -10 and sum(x < -5 for x in cn) >= 3 else "分不出",
    "1b 加信道有增益": "成立" if np.mean(cn) >= 5 and min(cn) > 0 else "没有显示增益",
    "2 通道梯度挤占移动": "成立" if np.mean(dc) >= 10 and min(dc) > 0 else "不成立" if abs(np.mean(dc)) <= 5 else "分不出",
    "3a L15 是没训到头": "成立" if min(g) >= -10 else "不成立" if max(g) <= -20 else "分不出",
    "3b L15 是种子运气": "成立" if g[0] * g[1] < 0 or abs(g[0] - g[1]) >= 20 else "没有显示"}
print("\n## 4. 按 plan.md 的标准\n\n| 问题 | 判定 |\n|---|---|")
for k, v in ans.items():
    print(f"| {k} | {v} |")
print(f"\n无干扰比 N 低 10 点以上的单元：C {sum(x <= -10 for x in D['noneC'])} 个，D {sum(x <= -10 for x in D['noneD'])} 个。")

print("\n## 5. 末尾权重静音、打乱后的变化\n\n| 关 | 臂 | 训练种子 | 静音 | 打乱 | 无干扰：静音 |\n|" + "---|" * 6)
for lv, s in UNITS:
    for a in "CD":
        base = (a, lv, s, "last", "normal")
        cells = ["{:+.1f} [{:+.1f}, {:+.1f}]".format(score(a, lv, s, "last", c) - score(a, lv, s), *boot((a, lv, s, "last", c), base)) for c in ("muted", "shuffled")]
        print(f"| {lv} | {a} | {s} | " + " | ".join(cells) + f" | {win(a, lv, s, 'last', 'muted', 'none') - win(*base, 'none'):+.1f} |")
