"""Tables from games.jsonl.gz (play.py), from the training records and from conflict_set.json. Nothing is played.

  python experiments/stage05/diagnose_comm/analyse.py > experiments/stage05/diagnose_comm/tables.md

Differences in points of win rate with a 95 % bootstrap interval: over matched pairs of games within a level, over levels in the overviews.
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import dag_pbrs as dp  # noqa: E402
import stage05_train as s5  # noqa: E402

T, NAME = HERE.parent / "teachers_v31", {"none": "无干扰", "mech1": "机制 I", "mech2": "机制 II"}
SAME = (("oracle_comm", "no_comm_mlp"), ("oracle_comm_gru", "no_comm_gru"))
rng = np.random.default_rng(0)


def ci(d, scale=100) -> str:
    d = np.asarray(d, float)
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) * scale
    return f"{scale * d.mean():+.1f} [{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}]"


def games() -> dict:
    g = collections.defaultdict(list)
    for r in map(json.loads, gzip.open(HERE / "games.jsonl.gz", "rt")):
        g[r["level"], r["family"], r["weights"], r["cond"], r["mech"]].append(r)
    return g


def pairs(rows) -> np.ndarray:
    """Mean win of every matched pair, in the order of the seeds (single games without interference)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["seed"]].append(r["win"])
    return np.array([np.mean(by[s]) for s in sorted(by)])


def main() -> None:
    g = games()
    levels = sorted({k[0] for k in g})
    print("# 通信教师诊断：表格\n\n由 `analyse.py` 生成。种子 9_000_000 起，此前未用过。\n\n## 1. 正常、静音、打乱\n")
    print("胜率为百分数；差值以种子配对，方括号为 95% 自助区间。“换内容”＝打乱后收到的请求里，内容确实与原来不同的期望比例。\n")
    print("| 关 | 场景 | 家族 | 正常 | 静音 | 打乱 | 正常−静音 | 正常−打乱 | 每局消息 | 换内容 |\n|---|---|---|---|---|---|---|---|---|---|")
    tally = collections.Counter()
    for lv in levels:
        for m in ("none", "mech1", "mech2"):
            for f in s5.COMM:
                k = [g.get((lv, f, "chosen", c, m)) for c in ("normal", "muted", "shuffled")]
                if not k[0]:
                    continue
                a, b, c = map(pairs, k)
                req = collections.defaultdict(collections.Counter)
                for r in k[0]:
                    for _, s, cid, grp in r["said"]:
                        if cid in (1, 2):
                            req[s][cid, grp] += 1
                n = sum(sum(v.values()) for v in req.values())
                changed = sum(sum(x * (1 - x / sum(v.values())) for x in v.values()) for v in req.values()) / max(1, n)
                d1, d2 = ci(a - b), ci(a - c)
                low, high = (float(x) for x in d1.split("[")[1][:-1].split(","))
                tally[m, "有帮助" if low > 0 else "有害" if high < 0 else "分不出"] += 1
                print(f"| {lv} | {NAME[m]} | {f} | {100 * a.mean():.1f} | {100 * b.mean():.1f} | {100 * c.mean():.1f} | {d1} | {d2} | "
                      f"{np.mean([len(r['said']) for r in k[0]]):.1f} | {100 * changed:.0f}% |")
    print("\n正常对静音，区间不含 0 的计数：" + "；".join(f"{NAME[m]} {w} {n}" for (m, w), n in sorted(tally.items())))

    print("\n## 2. 选中的权重与 80 万步的权重（同一批新种子）\n")
    print("| 关 | 场景 | 权重 | " + " | ".join(s5.FAMILIES) + " | GRU 通信−不通信 | MLP 通信−不通信 |\n|---|---|---|" + "---|" * 6)
    for lv in levels:
        for m in ("none", "mech1", "mech2"):
            if (lv, "no_comm_gru", "chosen", "normal", m) not in g:
                continue
            for w, name in (("chosen", "选中"), ("last", "末尾")):
                p = {f: pairs(g[lv, f, w, "normal", m]) for f in s5.FAMILIES}
                print(f"| {lv} | {NAME[m]} | {name} | " + " | ".join(f"{100 * p[f].mean():.1f}" for f in s5.FAMILIES)
                      + f" | {ci(p['oracle_comm_gru'] - p['no_comm_gru'])} | {ci(p['oracle_comm'] - p['no_comm_mlp'])} |")

    rec = {(f, lv): json.loads((T / f / f"level_{lv:02d}.json").read_text())["selection"] for f in s5.FAMILIES for lv in dp.TRAIN_LEVELS}

    def at(f, lv, i, m):                                   # screening games, mean of the three temperatures
        c = rec[f, lv]["candidates"]
        s = sorted({x["steps"] for x in c})[i]
        return float(np.mean([x["win"][m] for x in c if x["steps"] == s]))
    print("\n## 3. 训练过程：同结构、同步数，全部关\n\n初筛成绩（每点 32 局 × 3 个温度取平均），通信−不通信，区间按关自助。\n")
    print("| 结构 | 场景 | 关数 | 蒸馏后 | 20 万 | 40 万 | 60 万 | 80 万 |\n|---|---|---|---|---|---|---|---|")
    for a, b in SAME:
        for m in ("none", "mech1", "mech2"):
            L = [lv for lv in dp.TRAIN_LEVELS if m in s5.selection_scenarios(lv)]
            print(f"| {'GRU' if 'gru' in a else 'MLP'} | {NAME[m]} | {len(L)} | " + " | ".join(ci([at(a, lv, i, m) - at(b, lv, i, m) for lv in L]) for i in range(5)) + " |")
    print("\n各家族的平均曲线（%）：\n\n| 家族 | 场景 | 蒸馏后 | 20 万 | 40 万 | 60 万 | 80 万 | 60→80 万 |\n|---|---|---|---|---|---|---|---|")
    for f in s5.FAMILIES:
        for m in ("none", "mech1", "mech2"):
            L = [lv for lv in dp.TRAIN_LEVELS if m in s5.selection_scenarios(lv)]
            print(f"| {f} | {NAME[m]} | " + " | ".join(f"{100 * np.mean([at(f, lv, i, m) for lv in L]):.1f}" for i in range(5))
                  + f" | {ci([at(f, lv, 4, m) - at(f, lv, 3, m) for lv in L])} |")
    print("\n### 选中权重的步数\n\n| 关 | " + " | ".join(s5.FAMILIES) + " |\n|---|---|---|---|---|")
    for lv in dp.TRAIN_LEVELS:
        print(f"| {lv} | " + " | ".join(f"{rec[f, lv]['steps'] / 1e4:.1f} 万 / T{rec[f, lv]['temperature']:g}" for f in s5.FAMILIES) + " |")
    print("\n选在蒸馏后第一次评测的关数：" + "，".join(f"{f} {sum(rec[f, lv]['steps'] < 2e4 for lv in dp.TRAIN_LEVELS)}" for f in s5.FAMILIES))
    print("\n### 重点关的过程（初筛，三个温度平均，%）\n\n| 关 | 场景 | 家族 | 蒸馏后 | 20 万 | 40 万 | 60 万 | 80 万 |\n|---|---|---|---|---|---|---|---|")
    for lv in levels:
        for m in ("mech1", "mech2"):
            if m in s5.selection_scenarios(lv):
                for f in s5.FAMILIES:
                    print(f"| {lv} | {NAME[m]} | {f} | " + " | ".join(f"{100 * at(f, lv, i, m):.0f}" for i in range(5)) + " |")

    d = json.loads((HERE.parent / "conflict_set.json").read_text())
    print("\n## 4. 选关种子上的差距：全部候选关，不只看差的几关\n\n| 机制 | 关数 | 较好者−较好者 | GRU 通信−不通信 | MLP 通信−不通信 |\n|---|---|---|---|---|")
    for m in ("mech1", "mech2"):
        w = {lv: {**d["levels"][m][lv]["no_comm"], **d["channel_family"][m][lv]["wins"]} for lv in d["levels"][m]}
        best = ci([max(x["oracle_comm"], x["oracle_comm_gru"]) - max(x["no_comm_mlp"], x["no_comm_gru"]) for x in w.values()])
        print(f"| {NAME[m]} | {len(w)} | {best} | {ci([x['oracle_comm_gru'] - x['no_comm_gru'] for x in w.values()])} | {ci([x['oracle_comm'] - x['no_comm_mlp'] for x in w.values()])} |")

    print("\n## 4b. 冲突局成绩更好却没被选中的候选\n\n进入确认阶段的候选中，冲突局均值比选中者高 10 点以上的（选模种子，128 局/场景）。选模均值含无干扰场景，所以 oracle_comm L31 和 no_comm_mlp L5 没有 90% 下限也不会选中；其余 8 段是下限造成的（见 floor_rules.md）。\n")
    print("| 家族 | 关 | 选中者冲突均值 | 被放弃者冲突均值 | 被放弃者无干扰 | 其步数 |\n|---|---|---|---|---|---|")
    for f in s5.FAMILIES:
        for lv in dp.TRAIN_LEVELS:
            use = [m for m in s5.selection_scenarios(lv) if m != "none"]
            c = [x for x in rec[f, lv]["candidates"] if "confirm" in x]
            if not use:
                continue
            mean = lambda x: 100 * float(np.mean([x["confirm"][m] for m in use]))  # noqa: E731
            won = next(x for x in c if (x["steps"], x["temp"]) == (rec[f, lv]["steps"], rec[f, lv]["temperature"]))
            top = max(c, key=mean)
            if mean(top) - mean(won) >= 10:
                print(f"| {f} | {lv} | {mean(won):.0f} | {mean(top):.0f} | {100 * top['confirm']['none']:.0f} | {top['steps'] / 1e4:.0f} 万 |")

    gs = HERE / "grad_share.json"
    if gs.exists():
        print("\n## 5. 一步更新里通道占多少梯度\n\n| 关 | 家族 | 权重 | 步数 | 通道/移动 | 夹角余弦 | 裁剪后移动梯度剩余（有/无通道损失） |\n|---|---|---|---|---|---|---|")
        for r in json.loads(gs.read_text()):
            print(f"| {r['level']} | {r['family']} | {'蒸馏后' if r['weights'] == 'start' else '末尾'} | {r['steps']} | {r['share']:.2f} | {r['cos']:+.2f} | {r['clip_all']:.2f} / {r['clip_move']:.2f} |")


if __name__ == "__main__":
    main()
