"""Answers of PLAN.md (the pilot on five levels) from games_comm.jsonl.gz and games_nocomm.jsonl.gz. Written before any training of the pilot.

One line per game: level, family, train_seed, weights (chosen / last), cond, mech (mech2 / none), seed, theta, win.
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVELS, SEEDS, BET = (15, 17, 21, 27, 31), (1, 2), 50      # BET: always playing for one branch, see PLAN.md, section 3
COMM, NOCOMM = ("oracle_comm", "oracle_comm_gru"), ("no_comm_mlp", "no_comm_gru")
NAME = {"oracle_comm": "MLP", "oracle_comm_gru": "GRU", "no_comm_mlp": "MLP", "no_comm_gru": "GRU"}
CONDS = {"muted": "静音", "shuffled": "打乱内容", "no_report": "丢掉 REPORT", "only_report": "只留 REPORT", "flipped": "REPORT 开关对调",
         "speech_same": "同一分支的话", "speech_other": "另一分支的话"}


def verdict(cells: dict, bet: float = BET) -> dict:
    """cells: (level, seed) -> comm, nocomm, same, other in percent. bet: what always playing for one branch is worth (0: not counted)."""
    assert set(cells) == {(lv, s) for lv in LEVELS for s in SEEDS}
    d = {k: c["comm"] - max(c["nocomm"], bet) for k, c in cells.items()}
    good = sum(all(d[lv, s] >= 10 for s in SEEDS) for lv in LEVELS)
    mean, speech = float(np.mean(list(d.values()))), float(np.mean([c["same"] - c["other"] for c in cells.values()]))
    q = {1: mean >= 25, 2: good >= 4, 3: all(c["nocomm"] <= 70 for c in cells.values()), 4: speech >= 10}
    text = "通过" if all(q.values()) else "不通过" if mean < 10 or good < 3 else "分不出"
    return {"text": text, "q": q, "mean": mean, "levels": good, "speech": speech, "d": d}


def load(*paths: Path) -> dict:
    G = defaultdict(list)
    for r in (json.loads(x) for p in paths for x in gzip.open(p, "rt")):
        G[r["level"], r["train_seed"], r["family"], r["weights"], r["cond"], r["mech"]].append((r["theta"], r["win"]))
    return G


def rate(G, lv, s, f, w="chosen", c="normal", m="mech2", theta=None) -> float:
    return 100 * float(np.mean([x for t, x in G[lv, s, f, w, c, m] if theta is None or t == theta]))


def cell(G, lv, s, w="chosen", calm: float = 0) -> dict | None:
    """The stronger family on both sides; calm: only among families that win so much of the undisturbed games"""
    out = {}
    for side, fams in (("comm", COMM), ("nocomm", NOCOMM)):
        ok = [f for f in fams if rate(G, lv, s, f, w, m="none") >= calm]
        if not ok:
            return None
        f = max(ok, key=lambda x: rate(G, lv, s, x, w))
        out |= {side + "_family": f, side: rate(G, lv, s, f, w), **{f"{side}_{t}": rate(G, lv, s, f, w, theta=t) for t in "AB"}, side + "_none": rate(G, lv, s, f, w, m="none")}
    if w == "chosen":
        f = out["comm_family"]
        out |= {"same": rate(G, lv, s, f, c="speech_same"), "other": rate(G, lv, s, f, c="speech_other")}
    return out


def main(*paths: Path, levels=LEVELS) -> None:
    G = load(*paths)
    C = {(lv, s): cell(G, lv, s) for lv in levels for s in SEEDS}
    print("# 五关小试：结果表\n\n由 `judge.py` 从 `games_comm.jsonl.gz`、`games_nocomm.jsonl.gz` 生成。单位为百分点。\n\n## 判定\n\n| 差的算法 | 判定 | 1 平均差 ≥25 | 2 两种子都 ≥10 的关 ≥4 | 3 不通信都 ≤70 | 4 换话 ≥10 | 去掉 L15 的平均差 |\n|" + "---|" * 7)
    y = lambda b: "是" if b else "否"  # noqa: E731
    for bet, name in ((BET, "**减 max(不通信较强者, 50)：以此为准**"), (0, "减不通信较强者：只作说明")):
        v = verdict(C, bet)
        rest = np.mean([x for (lv, _), x in v["d"].items() if lv != 15])
        print(f"| {name} | **{v['text']}** | {y(v['q'][1])}（{v['mean']:+.1f}） | {y(v['q'][2])}（{v['levels']} 关） | {y(v['q'][3])}（最高 {max(c['nocomm'] for c in C.values()):.1f}） | "
              f"{y(v['q'][4])}（{v['speech']:+.1f}） | {rest:+.1f} |")
    for w, title in (("chosen", "选中权重（判定用）"), ("last", "末尾权重（只作说明）")):
        print(f"\n## 每格较强者：{title}\n\n| 关 | 种子 | 通信 | 合计 | A | B | 无干扰 | 不通信 | 合计 | A | B | 无干扰 | 差 | 差（基准至少 50） |\n|" + "---|" * 14)
        for lv, s in C:
            c = cell(G, lv, s, w)
            print(f"| L{lv} | {s} | " + " | ".join(f"{NAME[c[x + '_family']]} | {c[x]:.1f} | {c[x + '_A']:.1f} | {c[x + '_B']:.1f} | {c[x + '_none']:.1f}" for x in ("comm", "nocomm"))
                  + f" | {c['comm'] - c['nocomm']:+.1f} | {c['comm'] - max(50, c['nocomm']):+.1f} |")
    print("\n## 只算无干扰 ≥90% 的教师\n")
    Q = {k: cell(G, *k, calm=90) for k in C}
    left = [lv for lv in levels if all(Q[lv, s] for s in SEEDS)]
    for bet in (BET, 0):
        d = [Q[lv, s]["comm"] - max(Q[lv, s]["nocomm"], bet) for lv in left for s in SEEDS]
        print(f"- {'基准至少 50（以此为准）' if bet else '原算法'}：两个种子都还在的有 {len(left)} 关（{'、'.join(f'L{x}' for x in left) or '无'}），平均差 {f'{np.mean(d):+.1f}' if d else '—'}。")
    print("- 不合格而出局的格：" + ("；".join(f"L{lv} 种子 {s}" for (lv, s), q in Q.items() if not q) or "无") + "。")
    print("\n## 说话：每个通信家族，选中权重（合计，括号内 A / B）\n")
    have = [c for c in CONDS if any(k[4] == c for k in G)]
    print("| 关 | 种子 | 家族 | 正常 | " + " | ".join(CONDS[c] for c in have) + " |\n|" + "---|" * (4 + len(have)))
    for lv in levels:
        for s in SEEDS:
            for f in COMM:
                print(f"| L{lv} | {s} | {NAME[f]} | " + " | ".join(f"{rate(G, lv, s, f, c=c):.0f}（{rate(G, lv, s, f, c=c, theta='A'):.0f} / {rate(G, lv, s, f, c=c, theta='B'):.0f}）" for c in ("normal", *have)) + " |")
    print("\n## 每份选中权重\n\n| 关 | 种子 | 家族 | 合计 | A | B | 无干扰 | ≥90% |\n|" + "---|" * 8)
    for lv in levels:
        for s in SEEDS:
            for f in COMM + NOCOMM:
                n = rate(G, lv, s, f, m="none")
                print(f"| L{lv} | {s} | {f} | {rate(G, lv, s, f):.1f} | {rate(G, lv, s, f, theta='A'):.1f} | {rate(G, lv, s, f, theta='B'):.1f} | {n:.1f} | {y(n >= 90)} |")


if __name__ == "__main__":
    main(*(map(Path, sys.argv[1:]) if len(sys.argv) > 1 else (HERE / "games_comm.jsonl.gz", HERE / "games_nocomm.jsonl.gz")))
