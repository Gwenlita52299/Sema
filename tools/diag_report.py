"""Tables from the games of diag_nocomm.py and diag_variants.py.  .venv/bin/python tools/diag_report.py [DIR] > DIR/tables.md

Every number in the report comes from here. The rule for a level is the registered one: `view` >= 90 % on each branch and the better of
the two families without a channel <= 70 % over both; with 64 pairs a rate is known to about +-4 points.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("fixed", "waited", "saw", "late")
NAMES = {"fixed": "固定走法", "waited": "停下等到变化", "saw": "自己及时看到", "late": "发现得晚仍来得及"}
VIEW, FAMS = "view", ("no_comm_mlp", "no_comm_gru")


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.0f}%" if b else "–"


def games(folder: Path) -> list[str]:
    out = []
    for mech, title in (("mech1", "机制 I"), ("mech2", "机制 II")):
        a, b = ("延迟 0", "延迟 80") if mech == "mech1" else ("A", "B")
        key = "c_start" if mech == "mech1" else "c_flip"
        out += [f"\n### {title}：赢局按信息来源分类\n",
                f"| 关 | 权重 | 胜率 {a} / {b} | " + " | ".join(NAMES[c] for c in CLASSES) + " | 剩余步数中位（最少一成） | 首次能分辨的步数中位 | 对照下胜率 | 对照下动作改变的局 | 隐藏对照胜率 |",
                "|" + "---|" * 12]
        for f in sorted(folder.glob(f"{mech}_*.json")):
            d = json.loads(f.read_text())
            R = d["rows"]
            W = [r for r in R if r["won"]]
            br = sorted({r["branch"] for r in R})
            c = collections.Counter(r["class"] for r in W)
            left = [r["left"] for r in W]
            see = [r["t_see"] for r in W if r["t_see"] is not None]
            ap = [r for r in R if r[key]["applied"]]
            hide = [r for r in R if r["c_hide"]["applied"]]
            rate = [np.mean([r["won"] for r in R if r["branch"] == x]) for x in br]
            out.append(f"| {d['level']} | {d['family'][8:]} | {rate[0]:.2f} / {rate[1]:.2f} | " + " | ".join(pct(c[k], len(W)) for k in CLASSES)
                       + f" | {np.median(left):.0f}（{np.percentile(left, 10):.0f}） | {np.median(see):.0f} | {pct(sum(r[key]['won'] for r in ap), len(ap))}（{len(ap)} 局） | "
                       + f"{pct(sum(r[key]['t_act'] is not None for r in ap), len(ap))} | {pct(sum(r['c_hide']['won'] for r in hide), len(hide))} |")
        why = collections.Counter()
        for f in sorted(folder.glob(f"{mech}_*.json")):
            why.update(r["why"] for r in json.loads(f.read_text())["rows"] if r["class"] == "fixed")
        out.append(f"\n“固定走法”的依据（局数）：{dict(why)}")
    return out


def won(mech: str, g: list, budget: int, horizon: int, limit=None) -> bool:
    branch, res, steps = g
    if res != "s":
        return False
    if limit is not None:
        return steps <= limit[branch]
    return steps - branch <= budget if mech == "mech1" else steps <= horizon


def rates(mech: str, cell: dict, d: dict, limit=None) -> dict:
    out = {}
    for fam, G in cell.items():
        br = sorted({g[0] for g in G})
        out[fam] = [float(np.mean([won(mech, g, d["budget"], 10 ** 9, limit) for g in G if g[0] == b])) for b in br]
    strong = max(np.mean(out[f]) for f in FAMS)
    return {"view": out[VIEW], "nc": float(strong), "ok": bool(min(out[VIEW]) >= .90 and strong <= .70)}


def limits(cell: dict, slack: int) -> dict:
    """Per branch: the 90th percentile of the winning times of `view` in that very branch, plus slack."""
    G = [g for g in cell[VIEW] if g[1] == "s"]
    return {b: (math.ceil(np.percentile([g[2] for g in G if g[0] == b], 90)) + slack if any(g[0] == b for g in G) else 0) for b in {g[0] for g in cell[VIEW]}}


def variants(folder: Path) -> tuple[list[str], dict]:
    out, res = [], {}
    for mech, title in (("mech1", "机制 I"), ("mech2", "机制 II")):
        D = {int(f.stem[-2:]): json.loads(f.read_text()) for f in sorted(folder.glob(f"{mech}_*.json"))}
        table: dict = {}
        for lv, d in D.items():
            for name, cell in d["cells"].items():
                table.setdefault(name, {})[lv] = rates(mech, cell, d)
                for slack in (25, 10):
                    table.setdefault(f"{name}+limit{slack}", {})[lv] = rates(mech, cell, d, limits(cell, slack))
        res[mech] = table
        out += [f"\n### {title}：各改法（view 最差分支 / 较强无通信；**粗体**为两条都满足）\n", "| 改法 | 满足的关数 | " + " | ".join(f"L{lv}" for lv in D) + " |", "|" + "---|" * (len(D) + 2)]
        for name, row in table.items():
            if name.startswith("flip_g"):
                continue
            cells = [(lambda r: "–" if r is None else ("**{}**" if r["ok"] else "{}").format(f"{min(r['view']):.2f}/{r['nc']:.2f}"))(row.get(lv)) for lv in D]
            out.append(f"| {name} | {sum(r['ok'] for r in row.values())} | " + " | ".join(cells) + " |")
        if mech == "mech2":
            out += ["\n### 机制 II：换翻转组（逐组）\n", "| 关 | 现用组 | " + "其他组：view 最差分支 / 较强无通信 |", "|---|---|---|"]
            for lv, d in D.items():
                f = lambda r: ("**{}**" if r["ok"] else "{}").format(f"{min(r['view']):.2f}/{r['nc']:.2f}")  # noqa: E731
                out.append(f"| {lv} | g{d['flip_group'][0]} {f(table['base'][lv])} | "
                           + "；".join(f"g{n[6:]} {f(table[n][lv])}" for n in table if n.startswith("flip_g") and "+" not in n and lv in table[n]) + " |")
    return out, res


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments/stage05/diagnose_nocomm"
    text = ["# 数据表（由 tools/diag_report.py 生成）"] + games(base / "games")
    more, res = variants(base / "variants")
    (base / "variants.json").write_text(json.dumps(res, indent=0))
    print("\n".join(text + more))
