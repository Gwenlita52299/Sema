"""How far does a character get towards its subgoal in one takeover (30 steps), playing well and fidgeting on the spot?

`dagger_rewind.DEFAULT_MIN_PROGRESS_TILES` has to lie above what fidgeting gives and below what real play gives. Both are
measured in the engine on the training levels with the same `distance_gain` the recovery standard uses:

  play    every window of `--window` steps of the Stage 0 reference episodes in which no DAG node was completed (a window
          with a new node is progress whatever the distance);
  random  from the same states, both characters take uniformly random actions;
  fidget  from states along those episodes, both characters repeat a movement that leads nowhere for `--window` steps.
          A character that is running or in the air when it begins slides on or falls, which is not fidgeting on the spot:
          `fidget, from rest` leaves those starts out. What remains drifts because a move to one side can be blocked.

    python tools/measure_recovery_progress.py --out results/recovery_progress.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import live_env  # noqa: E402

THRESHOLDS = (1, 2, 3, 4, 5, 6, 8)
# CCG-10 ids, repeated.
FIDGETS = {"stand": (0,), "jump": (5,), "step left, step right": (3, 4), "run left, run right": (1, 2),
           "two left, two right": (1, 1, 2, 2), "three right, three left": (2, 2, 2, 1, 1, 1),
           "jump left, jump right": (6, 7), "two jumps left, two right": (6, 6, 7, 7)}
RANDOM = "random actions"                                  # not fidgeting: may get somewhere by chance


def gains(level: int, start: dict[str, Any], cleared: frozenset[str], steps: list[dict[str, Any]]) -> tuple[float, float] | None:
    """(best role, both roles together), as `judge_recovery` compares them with the threshold."""
    g = [x for x in (dr.distance_gain(level, r, start, cleared, steps) for r in ("fb", "wg")) if x is not None]
    return (max(g), sum(g)) if g else None


def at_rest(rec: dict[str, Any]) -> bool:
    return all(c["grounded"] and abs(c["vx"]) < 1.0 for c in rec["mechanisms"]["chars"].values())


def measure(pool: live_env.LivePool, page: int, level: int, window: int, states: int) -> dict[str, Any]:
    import batch_rollout as br

    actions = json.loads(live_env.REF_ACTIONS.read_text(encoding="utf-8"))[str(level)]["actions"]
    env = pool.open(page, level, br.level_seed(level))
    recs = [env.get_step_record()]
    start = dr.device_states(recs[0])
    cleared = [dr.cleared_nodes(level, recs[0], frozenset(), start)]
    forks = {round(i * (len(actions) - 1) / states) for i in range(states)}
    fidget: list[dict[str, Any]] = []
    for t, a in enumerate(actions):
        if t in forks:
            env.save_snapshot("fork")
            for name, seq in {**FIDGETS, RANDOM: None}.items():
                rng = random.Random(f"{level}/{t}")
                env.load_snapshot("fork")
                after: list[dict[str, Any]] = []
                for k in range(window):
                    after.append(env.step(*([seq[k % len(seq)]] * 2 if seq else (rng.randrange(10), rng.randrange(10)))))
                    if after[-1]["mechanisms"]["terminal"]:
                        break
                if len(after) == window and not after[-1]["mechanisms"]["terminal"]:
                    g = gains(level, recs[t], cleared[t], after)
                    if g:
                        fidget.append({"t": t, "what": name, "best": g[0], "sum": g[1], "rest": at_rest(recs[t])})
            env.load_snapshot("fork")
            env.drop_snapshot("fork")
        recs.append(env.step(*a))
        cleared.append(dr.cleared_nodes(level, recs[-1], cleared[-1], start))
    play = []
    for t in range(0, len(recs) - window - 1, 5):
        g = gains(level, recs[t], cleared[t], recs[t + 1:t + 1 + window])
        play.append({"t": t, "new_node": cleared[t + window] != cleared[t], "best": g and g[0], "sum": g and g[1]})
    return {"level": level, "outcome": recs[-1]["mechanisms"]["terminal"], "play": play, "fidget": fidget}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def passed(ws: list[dict[str, Any]], d: float) -> float | None:
        return round(sum(1 for w in ws if w["best"] is not None and min(w["best"], w["sum"]) >= d) / len(ws), 4) if ws else None

    play = [w for r in rows for w in r["play"]]
    walk = [w for w in play if not w["new_node"]]
    fid = [w for r in rows for w in r["fidget"] if w["what"] != RANDOM]
    rand = [w for r in rows for w in r["fidget"] if w["what"] == RANDOM]
    top = sorted((round(min(w["best"], w["sum"]), 2), r["level"], w["t"], w["what"]) for r in rows for w in r["fidget"] if w["what"] != RANDOM and w["rest"])[-12:]
    return {"levels": len(rows), "play_windows": len(play), "play_windows_with_new_node": len(play) - len(walk),
            "fidget_windows": len(fid), "fidget_windows_from_rest": sum(w["rest"] for w in fid),
            "share_of_windows_that_count_as_progress": {
                str(d): {"play, no new node": passed(walk, d), "fidget": passed(fid, d),
                         "fidget, from rest": passed([w for w in fid if w["rest"]], d), RANDOM: passed(rand, d),
                         **{k: passed([w for w in fid if w["what"] == k], d) for k in FIDGETS}} for d in THRESHOLDS},
            "largest_fidget_gains_from_rest": top}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="*", default=list(cs.TRAIN_LEVELS))
    ap.add_argument("--window", type=int, default=dr.DEFAULT_RECOVERY_STEPS)
    ap.add_argument("--states", type=int, default=10, help="states per level from which to fidget")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for lv in a.levels:
        cs.assert_not_holdout(lv, allow_holdout=False)
    rows: list[dict[str, Any]] = []

    def done(lv: int, row: dict[str, Any]) -> bool:
        rows.append(row)
        print(f"level {lv}: {row['outcome']}, {len(row['play'])} windows of play, {len(row['fidget'])} of fidgeting", flush=True)
        return False

    with live_env.LivePool(a.pages) as pool:
        failed = pool.run(a.levels, lambda i, lv: measure(pool, i, lv, a.window, a.states), done)
    summary = {**summarize(rows), "failed_levels": failed}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "levels": sorted(rows, key=lambda r: r["level"])}), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
