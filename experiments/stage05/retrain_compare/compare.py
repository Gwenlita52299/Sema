"""The families before and after the fix of the waypoints: the five screenings of each run and the weights that were selected.

  python3 compare.py --new DIR [DIR ...] [--old DIR] [--out DIR]

DIR holds <family>/level_XX.json as packed. Reads training records only. Each run has one seed: a difference is not the effect of the fix alone.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ("no_comm_mlp", "no_comm_gru", "oracle_comm", "oracle_comm_gru")
SCENARIOS = ("none", "mech1", "mech2")


def run(f: Path) -> dict:
    d = json.loads(f.read_text())
    ch = d["selection"]
    first = d["history"][0]["steps"]
    return {"memory_rule": d.get("memory_rule"), "grad_steps": d["grad_steps"],
            "screens": [{"steps": h["steps"], "temp": h["temp"], "win": h["win"]} for h in d["history"]],
            "chosen_steps": ch["steps"], "chosen_first_screen": ch["steps"] == first, "chosen_temp": ch["temperature"], "confirm": d["selection_win"]}


def cell(w: dict, digits: int = 2) -> str:
    return "/".join("0" if w[m] == 0 else "1" if w[m] == 1 else f"{w[m]:.{digits}f}".lstrip("0") for m in SCENARIOS if m in w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, nargs="+", required=True)
    ap.add_argument("--old", type=Path, default=HERE.parent / "teachers_v31_old_waypoints")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    runs: dict = {}
    for side, dirs in (("old", [a.old]), ("new", a.new)):
        for d in dirs:
            for fam in FAMILIES:
                for f in sorted((d / fam).glob("level_??.json")):
                    r = run(f)
                    assert (r["memory_rule"] == "own-sight-v3.1") == (side == "new"), f
                    key = (int(f.stem[6:]), fam)
                    assert side not in runs.setdefault(key, {}), f"{f}: twice"
                    runs[key][side] = r
    both = {k: v for k, v in sorted(runs.items()) if len(v) == 2}
    lines = ["# 四家族重训：新旧对照", "", f"由 `compare.py` 从训练记录生成，{len(both)}/96 段。每格是无干扰/机制 I/机制 II，没有该机制的关少一项。",
             "初筛 32 局，列的是当次最好的温度；确认 128 局或 64 对；机制 I 按活跃预算。每段一个种子，新旧差别不能都算作修正的效果。**粗体**表示选中的是第一次初筛（微调开头）的权重。", "",
             "## 选中微调开头权重的段数", "", "| 家族 | 旧 | 新 | 段数 |", "|---|---|---|---|"]
    for fam in FAMILIES:
        v = [r for (_, f), r in both.items() if f == fam]
        lines.append(f"| {fam} | {sum(r['old']['chosen_first_screen'] for r in v)} | {sum(r['new']['chosen_first_screen'] for r in v)} | {len(v)} |")
    lines += ["", "## 无干扰初筛归零的关（任一次为 0）", "", "| 家族 | 旧 | 新 |", "|---|---|---|"]
    for fam in FAMILIES:
        z = {s: [f"L{l}" for (l, f), r in both.items() if f == fam and any(x["win"]["none"] == 0 for x in r[s]["screens"])] for s in ("old", "new")}
        lines.append(f"| {fam} | {'、'.join(z['old']) or '无'} | {'、'.join(z['new']) or '无'} |")
    lines += ["", "## 逐段", "", "| 关 | 家族 | 版本 | 第 1 次 | 第 2 次 | 第 3 次 | 第 4 次 | 第 5 次 | 选中步数 | 确认 |", "|" + "---|" * 10]
    for (l, fam), r in both.items():
        for s, name in (("old", "旧"), ("new", "新")):
            x = r[s]; c = [cell(h["win"]) for h in x["screens"]]; c += ["—"] * (5 - len(c))
            st = f"**{x['chosen_steps']}**" if x["chosen_first_screen"] else str(x["chosen_steps"])
            lines.append(f"| L{l} | {fam} | {name} | " + " | ".join(c) + f" | {st} | {cell(x['confirm'], 3)} |")
    (a.out / "compare.md").write_text("\n".join(lines) + "\n")
    (a.out / "compare.json").write_text(json.dumps({f"L{l} {f}": r for (l, f), r in both.items()}, indent=1) + "\n")
    print(f"{len(both)} runs on both sides; missing new: {sorted({l for (l, f), r in runs.items() if 'new' not in r})}")


main()
