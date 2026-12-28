"""Active budgets B_L = min(H - 80, P90 + 25) of all trained `view` runs; writes budgets.json in --runs.

  .venv/bin/python tools/stage05_budgets.py --runs experiments/stage05/teachers_v31

"too short" marks B_L < P90: the horizon leaves mech1 less time than `view` itself needs. Such a level stays a candidate.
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
            "ref_steps": c["ref_steps"], "horizon": c["horizon"], "b_l": c["active_budget"],
            "budget_too_short": c["active_budget"] < c["t_nom_view"],
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    a = ap.parse_args()
    rows = budgets(a.runs)
    (a.runs / "budgets.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("| level | P90 | source | wins | reference | H | B_L | too short |\n|--:|--:|---|--:|--:|--:|--:|---|")
    for r in rows:
        print(f"| {r['level']} | {r['p90']:.0f} | {r['source']} | {r['win_rate_design']:.2f} | {r['ref_steps']} | {r['horizon']} | {r['b_l']} | "
              f"{'yes' if r['budget_too_short'] else 'no'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
