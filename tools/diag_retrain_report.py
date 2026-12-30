"""Tables of retrain/eval/ with the criteria of PLAN.md. .venv/bin/python tools/diag_retrain_report.py [DIR]"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_nocomm/retrain"
E = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "eval"
LV = lambda f, s, lv: json.loads((D / f"weights/s{s}/{f}/level_{lv:02d}.json").read_text())  # noqa: E731
FAMS, valid = ("no_comm_mlp", "no_comm_gru"), {"mech1": {}, "mech2": {}}
for f in sorted(E.glob("mech*.json")):
    d = json.loads(f.read_text())
    m, br = d["mech"], sorted({r[0] for r in d["players"]["view"]}, key=str)
    view = d["players"]["view"]
    lim = {b: min(d["horizon"], float(np.percentile([r[2] for r in view if r[0] == b and r[3]] or [d["horizon"]], 90)) + 25) for b in br}

    def rate(rows, how="main"):
        ok = lambda r: r[3] if how == "main" else r[1] == "success" and (m == "mech1" or r[2] <= lim[r[0]])  # noqa: E731
        return [float(np.mean([ok(r) for r in rows if r[0] == b])) for b in br]
    calm = lambda w: (lambda g: f"{np.mean([o == 'success' for o, _ in g]):.3f}" if g else "同 rule 行")(d["none"].get(w))  # noqa: E731
    v = rate(view)
    print(f"\n### {'机制 I' if m == 'mech1' else '机制 II'} L{d['level']}  view {v[0]:.3f} / {v[1]:.3f}，无干扰 {calm('view')}")
    print(f"\n| 权重 | 主口径两分支 | 合计 | {'固定 H' if m == 'mech1' else '分支时限'}合计 | 无干扰 | 赢局怎么得知 |\n|---|---|--:|--:|--:|---|")
    for who, rows in d["players"].items():
        if who == "view":
            continue
        a, b = rate(rows), rate(rows, "side")
        h = [x for x in d["how"].get(who, []) if x]
        c = Counter(x["how"] for x in h)
        txt = "，".join(f"{k} {n / len(h):.0%}" for k, n in c.most_common()) if h else "—"
        if h:
            txt += f"；猜错绕回 {sum(x['guess'] for x in h) / len(h):.0%}；body 中顶着按 {sum(bool(x.get('pushing')) for x in h if x['how'] == 'body') / max(1, c['body']):.0%}"
        print(f"| {who} | {a[0]:.2f} / {a[1]:.2f} | {np.mean(a):.3f} | {np.mean(b):.3f} | {calm(who)} | {txt} |")
    if f"{FAMS[0]} s1 rule" in d["players"]:
        s = [max(np.mean(rate(d["players"][f"{g} s{k} rule"])) for g in FAMS) for k in (1, 2)]
        ok = max(s) <= .70 and min(v) >= .90
        valid[m][d["level"]] = ok
        print(f"\n较强不通信：种子 1 {s[0]:.3f}，种子 2 {s[1]:.3f} → {'有效' if ok else 'view 不足' if min(v) < .9 and max(s) <= .7 else '无效'}")

print("\n### 初筛曲线（每点每场景 32 局，取该次初筛自己选的温度；只作说明，不参与判定）")
print("\n| 关 | 家族 | 种子 | 场景 | 0 → 80 万步 | 末两次均值 − 前两次均值 | 末段 |\n|---|---|--:|---|---|--:|---|")
for lv in sorted({x for m in valid.values() for x in m}):
    for g in FAMS:
        for k in (1, 2):
            h = LV(g, k, lv)["history"]
            for sc in h[-1]["win"]:
                c = [r["win"][sc] for r in h]
                up = float(np.mean(c[-2:]) - np.mean(c[-4:-2]))
                print(f"| L{lv} | {g[8:]} | {k} | {sc} | {' → '.join(f'{x:.2f}' for x in c)} | {up:+.3f} | {'仍在上升' if up >= .05 - 1e-9 else '未见上升'} |")
print("\n", {m: f"{sum(x.values())}/{len(x)}" for m, x in valid.items()})
