"""Two tables that were asked for in PLAN.md, section 4, but are not in judge.py. Written AFTER the result was seen; for explanation only.  python after.py > after.md"""
import numpy as np
import judge as j

G = j.load(j.HERE / "games_comm.jsonl.gz", j.HERE / "games_nocomm.jsonl.gz")
K = [(lv, s) for lv in j.LEVELS for s in j.SEEDS]
print("# 补充表（看到结果后写，只作说明）\n\n由 `after.py` 生成。\n\n## 只用一种网络，套同一判定\n\n| 网络 | 判定 | 平均差 | 两种子都 ≥10 的关 | 换话 | " + " | ".join(f"L{lv} 种子 {s}" for lv, s in K) + " |\n|" + "---|" * 15)
for cf, nf in zip(j.COMM, j.NOCOMM):
    v = j.verdict({k: {"comm": j.rate(G, *k, cf), "nocomm": j.rate(G, *k, nf), "same": j.rate(G, *k, cf, c="speech_same"), "other": j.rate(G, *k, cf, c="speech_other")} for k in K})
    print(f"| {j.NAME[cf]} | {v['text']} | {v['mean']:+.1f} | {v['levels']} | {v['speech']:+.1f} | " + " | ".join(f"{v['d'][k]:+.1f}" for k in K) + " |")
print("\n## 每格通信较强者在各条件下的平均胜率\n\n| 条件 | 10 格 | 去掉 L15 | 去掉 L15：A | B |\n|---|---|---|---|---|")
for c in ("normal", *j.CONDS):
    r = {t: [j.rate(G, *k, j.cell(G, *k)["comm_family"], c=c, theta=t) for k in K] for t in (None, "A", "B")}
    print(f"| {j.CONDS.get(c, '正常')} | {np.mean(r[None]):.1f} | {np.mean(r[None][2:]):.1f} | {np.mean(r['A'][2:]):.1f} | {np.mean(r['B'][2:]):.1f} |")
