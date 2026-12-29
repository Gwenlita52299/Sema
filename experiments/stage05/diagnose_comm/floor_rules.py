"""Which stored choices each alternative to the 0.90 nominal floor would change. Reads the training records only; plays nothing.

It prints no win rates on purpose: the rules are to be judged by what they mean, not by which family they help.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import stage05_train as s5  # noqa: E402

FAMS = ("oracle_comm", "no_comm_mlp", "oracle_comm_gru", "no_comm_gru")


def upper(p: float, n: int, z: float = 1.96) -> float:
    """Upper end of the 95 % Wilson interval."""
    return (p + z * z / 2 / n + z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n)


# rule(win, the mean of the present rule (it includes the games without interference), best win rate without interference among the candidates compared, number of games) -> larger is better
def conflict(w: dict[str, float]) -> float:
    c = [v for k, v in w.items() if k != "none"]
    return sum(c) / len(c) if c else w["none"]


RULES = {
    "现规则：无干扰 ≥ 90%（筛选时 80%）": lambda w, m, top, n: m + (w["none"] >= (0.9 if n > 32 else 0.8)),
    "a 不设下限，均值不变（各场景等权，含无干扰）": lambda w, m, top, n: m,
    "b 不设下限，只比冲突场景均值": lambda w, m, top, n: conflict(w),
    "c 比最差的场景（与 view 的规则同类）": lambda w, m, top, n: min(w.values()) + 1e-3 * m,
    "d 下限改为 80%，两阶段相同": lambda w, m, top, n: m + (w["none"] >= 0.8),
    "e 相对下限：不低于本段最好的无干扰胜率 10 点": lambda w, m, top, n: m + (w["none"] >= top - 0.1),
    "f 只有显著低于 90% 才算不过（Wilson 95% 上端）": lambda w, m, top, n: m + (upper(w["none"], n) >= 0.9),
    "g 不过 90% 则按差额扣分，不一票否决": lambda w, m, top, n: m - max(0.0, 0.9 - w["none"]),
}


def order(cands, stage, rule, lv):
    n, top = (128 if stage == "confirm" else 32), max(c[stage]["none"] for c in cands)
    return sorted(cands, key=lambda c: (rule({k: c[stage][k] for k in s5.selection_scenarios(lv)}, s5.selection_mean(c[stage], lv), top, n), c["steps"], -c["temp"]), reverse=True)


def main() -> None:
    recs = {(f, int(p.stem[-2:])): json.loads(p.read_text())["selection"] for f in FAMS
            for p in sorted((HERE.parent / "teachers_v31" / f).glob("level_??.json"))}
    print(f"共 {len(recs)} 段。每格：改变选择的关；括号内为该规则在筛选时会放进、但没有确认成绩的关（不补跑确认就不知道最终选谁）。\n")
    print("| 写法 | " + " | ".join(FAMS) + " | 改变段数 | 待确认段数 |\n|---|" + "---|" * 6)
    for name, rule in RULES.items():
        cells, total, open_ = [], 0, 0
        for f in FAMS:
            changed, unknown = [], []
            for (g, lv), s in recs.items():
                if g != f:
                    continue
                conf = [c for c in s["candidates"] if "confirm" in c]
                won = order(conf, "confirm", rule, lv)[0]
                if (won["steps"], won["temp"]) != (s["steps"], s["temperature"]):
                    changed.append(lv)
                if any("confirm" not in c for c in order(s["candidates"], "win", rule, lv)[:s5.N_FINALISTS]):
                    unknown.append(lv)
            total, open_ = total + len(changed), open_ + len(unknown)
            cells.append((", ".join(map(str, changed)) or "无") + (f"（{', '.join(map(str, unknown))}）" if unknown else ""))
        print(f"| {name} | " + " | ".join(cells) + f" | {total} | {open_} |")
        if name.startswith("现规则"):
            assert total == open_ == 0, "the stored rule has to give back the stored choices"


if __name__ == "__main__":
    main()
