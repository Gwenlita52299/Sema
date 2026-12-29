"""Report on `view` of all levels from its packed records (no games are played): python tools/stage05_view_report.py > view_report.md

128 confirmation games per branch and seed (selection seeds, not the test seeds). Mechanism 1 counts a win only within the frozen
B_L of the level, for every seed. The seeds were compared within the budget that each would have got itself (`confirm` in the json).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import stage05_train as s5  # noqa: E402

PACKED = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "stage05" / "teachers_v31"
BRANCHES = ("none", "mech1_0", "mech1_80", "open_B")
NAMES = {"none": "无干扰", "mech1_0": "机制I τ=0", "mech1_80": "机制I τ=80", "open_B": "θ=B"}


def games(path: Path, chosen: dict) -> dict[str, list[dict]]:
    """The games of the chosen weights by branch, `mech1_80` also by the role that is held back."""
    every = json.loads(gzip.decompress(path.read_bytes()))
    rows = next(c["episodes"] for c in every if (c["steps"], c["temp"]) == (chosen["steps"], chosen["temp"]))
    m1, op = rows.get("mech1", []), rows.get("open", [])
    out = {"none": rows["none"], "mech1_0": [g for g in m1 if g["tau"] == 0], "mech1_80": [g for g in m1 if g["tau"] == 80],
           "open_B": [g for g in op if g["theta"] == "B"]}
    out["fb"], out["wg"] = [g for g in out["mech1_80"] if g["tau_fb"]], [g for g in out["mech1_80"] if g["tau_wg"]]
    return {k: v for k, v in out.items() if v}


def in_time(x: dict, b_l: int) -> bool:
    return s5.active_budget_win(x["outcome"], x["steps"], x["tau"], b_l)


def share(g: list[dict], b_l: int) -> float:
    return float(np.mean([in_time(x, b_l) for x in g]))


def main() -> int:
    budgets = {b["level"]: b for b in json.loads((PACKED / "budgets.json").read_text())}
    rows, detail, best, split, solved = [], [], [], [], {b: [] for b in BRANCHES}
    for f in sorted((PACKED / "view").glob("level_*.json")):
        lv, d = int(f.stem[-2:]), json.loads(f.read_text())
        b = budgets[lv]
        for s in d["seeds"]:
            mine, conf = s["seed"] == d["chosen_seed"], s["confirm"]
            g = games(PACKED / "view_seeds" / f"s{s['seed']}" / "view" / f"level_{lv:02d}.episodes.json.gz", s)
            own, _, _ = s5.compute_calibrated_budget([x["steps"] for x in g["none"] if x["win"]], b["ref_steps"], b["horizon"], n_trials=len(g["none"]))
            for k in BRANCHES:                             # the records are those the seed was chosen by
                if k in conf:
                    assert abs(conf[k] - (share(g[k], own) if k.startswith("mech1") else np.mean([x["win"] for x in g[k]]))) < 1e-6, (lv, s["seed"], k)
            conf = {k: share(g[k], b["b_l"]) if k.startswith("mech1") else v for k, v in conf.items()}
            cells = [f"{conf[k]:.2f}" if k in conf else "–" for k in BRANCHES]
            rows.append(f"| {lv} | {s['seed']}{' **选中**' if mine else ''} | " + " | ".join(cells) + " |")
            for k in BRANCHES:
                if k in g and k in conf:
                    if conf[k] < 0.9:
                        n = {o: sum(x["outcome"] == o for x in g[k]) for o in ("death", "timeout")}
                        late = sum(x["win"] and not in_time(x, b["b_l"]) for x in g[k])
                        at = [x["steps"] for x in g[k] if x["outcome"] == "death"]
                        detail.append(f"| {lv} | {s['seed']}{' **选中**' if mine else ''} | {NAMES[k]} | {conf[k]:.2f} | {n['death']} | "
                                      f"{f'{np.median(at):.0f}' if at else '–'} | {n['timeout']} | {late if k.startswith('mech1') else '–'} | {len(g[k])} |")
            if mine:
                for k in BRANCHES:
                    if conf.get(k, 0) >= 0.9:
                        solved[k].append(lv)
                best.append((lv, conf, b))
                if "fb" in g and "wg" in g:
                    split.append(f"| {lv} | {share(g['fb'], b['b_l']):.2f} ({len(g['fb'])}) | {share(g['wg'], b['b_l']):.2f} ({len(g['wg'])}) |")
    short = [lv for lv, _, b in best if b["budget_too_short"]]
    print(f"# view：{len(best)} 关，每关 3 个种子\n\n由 `tools/stage05_view_report.py` 从 `teachers_v31/` 的记录生成。每分支 128 局，选模种子，"
          "机制 I 只计冻结 B_L 时限内的胜局（挑种子时各用候选自己的时限，数字会略有出入）；不是选关成绩，也不是正式测试。\n\n## 达标关数（选中种子，胜率 ≥ 0.90）\n")
    for k in BRANCHES:
        have = [lv for lv, c, _ in best if k in c]
        print(f"- {NAMES[k]}：{len(solved[k])} / {len(have)} 关；未达标：{[lv for lv in have if lv not in solved[k]]}")
    print(f"- 机制 I 两分支都达标：{[lv for lv in solved['mech1_0'] if lv in solved['mech1_80']]}")
    print(f"- 无干扰与 θ=B 都达标：{[lv for lv in solved['open_B'] if lv in solved['none']]}")
    if any(lv == 8 for lv, _, _ in best):
        print("- L8：“最弱分支优先”选中的种子无干扰偏慢（失败多为超时），另两个种子无干扰更高，但在 θ=B 上几乎全败。四家族从它蒸馏，"
              "可能拖低 L8 的无干扰成绩；解读“逐关无干扰 ≥ 90%”和“L1–L8 全通过”时须考虑这一点。选种规则没有因看过成绩而改。")
    if any(lv == 11 for lv, _, _ in best):
        print("- L11：θ=B 三个种子全部超时。事先也没有找到这一关走得通的见证；这不证明走不通，机制 II 按规则记“未解出”。")
        print("- L19：θ=B 三个种子全败（绝大多数为超时）。`witness_v31/` 同样没有见证，记“未见证”；这不证明走不通。")
        print("- L30：θ=B 三个种子也全败，但这一关有已回放核实的 θ=B 通关见证（`witness_v31/level_30.json`，259 步）。关卡走得通，是 view 没学会，不能归为“未见证”。")
    print(f"- 时限不足（B_L < P90）：{short}\n\n## B_L 标定（64 局设计种子）\n\n| 关 | P90 | B_L | H | 时限不足 |\n|--:|--:|--:|--:|---|")
    for lv, _, b in best:
        print(f"| {lv} | {b['p90']:.0f} | {b['b_l']} | {b['horizon']} | {'是' if b['budget_too_short'] else ''} |")
    head = " | ".join(NAMES[k] for k in BRANCHES)
    print(f"\n## 全部种子\n\n| 关 | 种子 | {head} |\n|--:|---|--:|--:|--:|--:|\n" + "\n".join(rows))
    print("\n## 选中种子，τ=80 按被延迟的角色\n\n| 关 | Fireboy 延迟（局数） | Watergirl 延迟（局数） |\n|--:|--:|--:|\n" + "\n".join(split))
    print("\n## 低于 0.90 的分支怎样失败\n\n“超出 B_L”是通关了但超出时限。\n\n| 关 | 种子 | 分支 | 胜率 | 死亡 | 死亡中位步 | 超时 | 超出 B_L | 局数 |\n|--:|---|---|--:|--:|--:|--:|--:|--:|\n" + "\n".join(detail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
