"""Does the choice of the weights (structural-confirm-v1) change what counts as a conflict and Delta J? From stored games only.

  python tools/stage05_sensitivity.py [packed dir] [--partial] --set-only > conflict_rules.md     # no result of a channel family in it
  python tools/stage05_sensitivity.py [packed dir] [--partial] > sensitivity.md

Every family confirms a few finalists (weights x temperature) on 128 games per scenario, selection seeds. The rule prefers any finalist with
>= 90% without interference, however bad it is at the mechanisms. The tables put the chosen finalist beside the best one on the mechanism.
The best of several is too high by chance, on both sides. These are neither the games that choose the levels nor the final test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

NO_COMM, COMM = ("no_comm_mlp", "no_comm_gru"), ("oracle_comm", "oracle_comm_gru")
MECHS, VIEW_MIN, NO_COMM_MAX = {"mech1": "机制 I", "mech2": "机制 II"}, 0.90, 0.70


def finalists(packed: Path, family: str, level: int) -> list[dict] | None:
    path = packed / family / f"level_{level:02d}.json"
    if not path.exists() or not path.with_suffix(".done").exists():
        return None
    s = json.loads(path.read_text())["selection"]
    return [dict(c["confirm"], steps=c["steps"], temp=c["temp"], chosen=(c["steps"], c["temp"]) == (s["steps"], s["temperature"]))
            for c in s["candidates"] if "confirm" in c]


def view_wins(packed: Path, level: int) -> dict[str, tuple[float, float]]:
    from stage05_view_report import games
    d = json.loads((packed / "view" / f"level_{level:02d}.json").read_text())
    rows = games(packed / "view" / f"level_{level:02d}.episodes.json.gz", d["chosen"])
    b = d["active_budget"]
    rate = lambda v, m: float(np.mean([g["win"] and (m != "mech1" or g["steps"] - g["tau"] <= b) for g in v])) if v else float("nan")  # noqa: E731
    return {"mech1": (rate(rows["mech1_0"], "mech1"), rate(rows["mech1_80"], "mech1")), "mech2": (rate(rows["none"], "mech2"), rate(rows["open_B"], "mech2"))}


def table(head: list[str], rows: list[list]) -> str:
    text = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(text, r)) + " |" for r in rows)])


def main() -> None:
    import stage05_train as s5
    ap = argparse.ArgumentParser()
    ap.add_argument("packed", type=Path, nargs="?", default=ROOT / "experiments" / "stage05" / "teachers_v31")
    ap.add_argument("--partial", action="store_true", help="some families are not trained yet: leave their levels out")
    ap.add_argument("--set-only", action="store_true")
    a = ap.parse_args()
    top = lambda cs, m: max(cs, key=lambda c: c[m])  # noqa: E731
    used = lambda cs: next(c for c in cs if c["chosen"])  # noqa: E731
    name = lambda c: f"{c['steps'] // 1000}k/T{c['temp']:g}"  # noqa: E731
    need, missing = NO_COMM if a.set_only else NO_COMM + COMM, []
    print("# " + ("选关口径：按现规则与按更严规则" if a.set_only else "选模敏感性：选中者与各机制最强候选") + "\n")
    print("由 `tools/stage05_sensitivity.py` 从已保存的确认局生成（选模种子，每候选每场景 128 局），不是正式选关，也不是正式测试。取多个候选中的最大值会偏高。")
    for mech, label in MECHS.items():
        rows, sets, gains = [], {"now": [], "strict": []}, {"chosen": [], "best": []}
        for level in s5.dp.TRAIN_LEVELS:
            if mech not in s5.selection_scenarios(level):
                continue
            fs = {f: finalists(a.packed, f, level) for f in need}
            if None in fs.values():
                missing.append(level)
                continue
            now, best = (max(pick(fs[f])[mech] for f in NO_COMM) for pick in (used, lambda cs: top(cs, mech)))
            if a.set_only:
                v = view_wins(a.packed, level)[mech]
                ok = min(v) >= VIEW_MIN
                for key, x in (("now", now), ("strict", best)):
                    if ok and x <= NO_COMM_MAX:
                        sets[key].append(level)
                who = max(((c, f) for f in NO_COMM for c in fs[f]), key=lambda p: p[0][mech])
                rows.append([level, *v, now, best, f"{who[1]} {name(who[0])}（无干扰 {who[0]['none']:.2f}）", "是" if level in sets["now"] else "否",
                             "是" if level in sets["strict"] else "否", "" if ok else "view 未达 90%"])
            else:
                c_now, c_best = max(used(fs[f])[mech] for f in COMM), max(top(fs[f], mech)[mech] for f in COMM)
                gains["chosen"].append(c_now - now)
                gains["best"].append(c_best - best)
                rows.append([level, *(f"{used(fs[f])[mech]:.2f} → {top(fs[f], mech)[mech]:.2f}" for f in need), 100 * (c_now - now), 100 * (c_best - best)])
        print(f"\n## {label}\n")
        if a.set_only:
            print(table(["关", "view 分支 1", "view 分支 2", "较强无通信（选中者）", "无通信候选最大值", "最大值来自", "现规则入选", "更严规则入选", "说明"], rows))
            print(f"\n- 现规则入选 {len(sets['now'])} 关：{sets['now']}\n- 更严规则入选 {len(sets['strict'])} 关：{sets['strict']}"
                  f"\n- 更严规则多排除：{sorted(set(sets['now']) - set(sets['strict']))}")
        else:
            print(table(["关", *(f"{f}（选中 → 最强）" for f in need), "ΔJ 选中者", "ΔJ 两侧都取最强"], rows))
            if rows:
                print(f"\n{len(rows)} 关平均 ΔJ（百分点）：选中者 {100 * np.mean(gains['chosen']):+.1f}；两侧都取最强候选 {100 * np.mean(gains['best']):+.1f}。"
                      "ΔJ = 两个通信家族中较强者 − 两个无通信家族中较强者，四家族对称。")
    if not a.set_only:
        print("\n## 全部确认候选\n")
        rows = [[level, f, name(c) + ("（选中）" if c["chosen"] else ""), *(c.get(m, "–") for m in ("none", "mech1", "mech2"))]
                for level in s5.dp.TRAIN_LEVELS for f in need for c in finalists(a.packed, f, level) or ()]
        print(table(["关", "家族", "候选", "无干扰", "机制 I", "机制 II"], rows))
    if missing:
        if not a.partial:
            raise SystemExit(f"not trained yet: {sorted(set(missing))}")
        print(f"\n尚未训完，未列入：{sorted(set(missing))}")


if __name__ == "__main__":
    main()
