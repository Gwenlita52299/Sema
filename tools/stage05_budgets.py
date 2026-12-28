"""Active budgets B_L of all trained `view` runs, with and without the cap "never above the reference run + 25 steps".

  .venv/bin/python tools/stage05_budgets.py --runs experiments/stage05/teachers_v31          # table, and budgets.json in --runs
  .venv/bin/python tools/stage05_budgets.py --runs experiments/stage05/teachers_v31 --same   # levels where both agree
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def budgets(runs: Path) -> list[dict]:
    rows = []
    for done in sorted((runs / "view").glob("level_*.done")):
        c = json.loads(done.with_suffix(".json").read_text())["budget_calibration"]
        rows.append({
            "level": c["level"], "p90": c["t_nom_view"], "source": c["source"], "win_rate_design": c["win_rate_design"], "n": c["n"],
            "ref_steps": c["ref_steps"], "horizon": c["horizon"], "b_l": c["active_budget"], "b_l_uncapped": c["active_budget_uncapped"],
            "same": c["active_budget"] == c["active_budget_uncapped"], "below_p90": c["active_budget"] < c["t_nom_view"],
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--same", action="store_true", help="print only the levels whose budget does not depend on the cap")
    a = ap.parse_args()
    rows = budgets(a.runs)
    if a.same:
        print(*[r["level"] for r in rows if r["same"]])
        return 0
    (a.runs / "budgets.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("| level | P90 | source | wins | reference | H | B_L | B_L without cap | same | B_L < P90 |\n|--:|--:|---|--:|--:|--:|--:|--:|---|---|")
    for r in rows:
        print(f"| {r['level']} | {r['p90']:.0f} | {r['source']} | {r['win_rate_design']:.2f} | {r['ref_steps']} | {r['horizon']} | {r['b_l']} | "
              f"{r['b_l_uncapped']} | {'yes' if r['same'] else 'no'} | {'yes' if r['below_p90'] else 'no'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
