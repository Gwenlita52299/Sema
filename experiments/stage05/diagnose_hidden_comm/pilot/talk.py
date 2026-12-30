"""How much of each message arrives, and whether it differs between the two branches (PLAN.md, section 4). Written before games_comm.jsonl.gz was read.

  python talk.py > talk.md      chosen weights, normal games of mechanism II, pairs of games of one seed
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRIAL, REPORT, NEED = {15: 2, 17: 1, 21: 3, 27: 0, 31: 3}, 6, 1


def main() -> None:
    G = defaultdict(dict)
    for r in map(json.loads, gzip.open(HERE / "games_comm.jsonl.gz", "rt")):
        if (r["weights"], r["cond"], r["mech"]) == ("chosen", "normal", "mech2"):
            G[r["level"], r["train_seed"], r["family"]][r["seed"], r["theta"]] = r["messages"]
    print("# 说了什么\n\n由 `talk.py` 生成：选中权重、正常对局，只数送达的消息。“只在 A / 只在 B / 两支都有 / 都没有”按同种子的一对局算，单位 %；"
          "REPORT 只算试验那一组。\n\n| 关 | 种子 | 家族 | REPORT 每局 A / B | NEED 每局 A / B | 其他每局 A / B | REPORT：只在 A | 只在 B | 两支都有 | 都没有 | NEED：只在 A | 只在 B | 两支都有 | 都没有 |\n|" + "---|" * 14)
    for (lv, s, f), g in sorted(G.items()):
        seeds = sorted({k[0] for k in g})
        n = lambda th, ok: np.mean([sum(ok(m) for m in g[x, th]) for x in seeds])  # noqa: E731
        kinds = [lambda m: m[2] == REPORT, lambda m: m[2] == NEED, lambda m: m[2] not in (REPORT, NEED)]
        cols = [f"{n('A', k):.1f} / {n('B', k):.1f}" for k in kinds]
        for ok in (lambda m, lv=lv: m[2] == REPORT and m[3] == TRIAL[lv], kinds[1]):
            has = np.array([[any(map(ok, g[x, th])) for th in "AB"] for x in seeds])
            cols += [f"{100 * np.mean((has[:, 0] == a) & (has[:, 1] == b)):.0f}" for a, b in ((1, 0), (0, 1), (1, 1), (0, 0))]
        print(f"| L{lv} | {s} | {'GRU' if 'gru' in f else 'MLP'} | " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main()
