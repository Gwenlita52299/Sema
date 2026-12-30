"""Answers of plan.md from trial_games.jsonl.gz. Written before any training of the trial."""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)


def load(path: Path) -> dict:
    G = defaultdict(lambda: defaultdict(list))
    for r in map(json.loads, gzip.open(path, "rt")):
        G[r["arm"], r["level"], r["train_seed"], r["weights"], r["cond"], r["mech"]][r["seed"]].append(r["win"])
    return G


def win(G, *k) -> float:
    return 100 * float(np.mean([w for v in G[k].values() for w in v]))


def boot(G, x, y) -> str:
    """difference x - y with its 95 % interval over the game seeds; the luck of the training is not in it"""
    a, b = G[x], G[y]
    assert a.keys() == b.keys() and a
    d = np.array([np.mean(a[k]) - np.mean(b[k]) for k in a])
    lo, hi = 100 * np.percentile(d[RNG.integers(0, len(d), (4000, len(d)))].mean(1), (2.5, 97.5))
    return f"{100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def stays_low(rates: list[float]) -> str:
    """1. rates: both training seeds, end and chosen weights of N, of one unit"""
    return "仍 ≤70%" if max(rates) <= 70 else "超过 70%"


def gain(d: list[float], by_mech: dict[str, list[float]]) -> str:
    """2a. C - N of every unit and training seed"""
    if np.mean(d) >= 10 and sum(x > 0 for x in d) >= .8 * len(d) and all(np.mean(v) > 0 for v in by_mech.values()):
        return "成立"
    return "不成立" if np.mean(d) < 5 else "分不出"


def used(d: list[float]) -> str:
    """2b, 2c. what the win rate of C loses when the speech is of the other branch, or the content is shuffled"""
    if np.mean(d) >= 10 and sum(x > 0 for x in d) >= .8 * len(d):
        return "成立"
    return "不成立" if np.mean(d) < 3 else "分不出"


def main() -> None:
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    G = load(Path(args[0]) if args else HERE / "trial_games.jsonl.gz")
    if "--without-L16" in sys.argv:                          # an explanation beside the verdict, never the verdict
        G = {k: v for k, v in G.items() if k[1] != 16}
    cells = sorted({(k[5], k[1], k[2]) for k in G if k[5] != "none"})
    units = sorted({c[:2] for c in cells})
    name = {"mech1": "I", "mech2": "II"}
    print("# 结果\n\n由 `judge.py` 从 `trial_games.jsonl.gz` 生成。单位为百分点；方括号为换对局种子的 95% 区间，不含训练运气。\n")
    print("## 1. 胜率\n\n| 单元 | 训练种子 | 起点 | N 末尾 | N 选中 | C 末尾 | C 选中 | 无干扰：起点 | N 末尾 | C 末尾 |\n|" + "---|" * 10)
    flags = []
    for m, lv, s in cells:
        f = lambda a, w, x=m: win(G, a, lv, s, w, "normal", x)  # noqa: E731
        none = [f(a, "last", "none") for a in ("base", "N", "C")]
        print(f"| {name[m]} L{lv} | {s} | " + " | ".join(f"{x:.1f}" for x in (f("base", "last"), f("N", "last"), f("N", "chosen"), f("C", "last"), f("C", "chosen"), *none)) + " |")
        for a, x in (("N", none[1]), ("C", none[2])):
            if x < 90 or none[0] - x >= 10:
                flags.append(f"{a} L{lv} 种子 {s}：{x:.0f}%（起点 {none[0]:.0f}%）")
        if none[1] - none[2] >= 10:
            flags.append(f"C 比 N 低：L{lv} 种子 {s}，{none[2]:.0f}% 对 {none[1]:.0f}%")
    print("\n**无干扰要单列的：** " + ("；".join(dict.fromkeys(flags)) or "无") + "。")

    print("\n## 2. 差\n\n| 单元 | 训练种子 | N 末尾−起点 | C−N | 静音−正常 | 打乱−正常 | 另一分支的话−同一分支的话 |\n|" + "---|" * 7)
    D = defaultdict(list)
    for m, lv, s in cells:
        k = lambda a, c="normal": (a, lv, s, "last", c, m)  # noqa: E731
        D["cn"].append(win(G, *k("C")) - win(G, *k("N")))
        D["mech", m].append(D["cn"][-1])
        D["other"].append(win(G, *k("C", "speech_same")) - win(G, *k("C", "speech_other")))
        D["shuffled"].append(win(G, *k("C")) - win(G, *k("C", "shuffled")))
        print(f"| {name[m]} L{lv} | {s} | " + " | ".join((boot(G, k("N"), k("base")), boot(G, k("C"), k("N")), boot(G, k("C", "muted"), k("C")), boot(G, k("C", "shuffled"), k("C")),
                                                          boot(G, k("C", "speech_other"), k("C", "speech_same")))) + " |")
    print("\n## 3. 按 plan.md 的标准\n\n| 问题 | 判定 | 数 |\n|---|---|---|")
    for m, lv in units:
        r = [win(G, "N", lv, s, w, "normal", m) for s in (1, 2) for w in ("last", "chosen")]
        print(f"| 1 不通信训到 160 万步：{name[m]} L{lv} | {stays_low(r)} | 最高 {max(r):.1f} |")
    by = {m: D["mech", m] for m in {c[0] for c in cells}}
    for q, v, d in (("2a 加信道有增益", gain(D["cn"], by), D["cn"]), ("2b 话里带着被藏的状态", used(D["other"]), D["other"]), ("2c 用到了内容", used(D["shuffled"]), D["shuffled"])):
        print(f"| {q} | {v} | 平均 {np.mean(d):+.1f}，{sum(x > 0 for x in d)}/{len(d)} 为正 |")
    print("| C−N 按机制 | — | " + "；".join(f"{name[m]} {np.mean(v):+.1f}" for m, v in sorted(by.items())) + " |")


if __name__ == "__main__":
    main()
