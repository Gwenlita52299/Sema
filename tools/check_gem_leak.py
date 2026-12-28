"""Do the collected gems (and the hints of level 1) tell a student what Mechanism I hides from it: where its partner is, and
whether the partner is delayed?

    python tools/check_gem_leak.py --out leak.json

Pairs of episodes from one snapshot. One character, the student, plays the reference in both. Its partner plays the reference at once
in the first and stands still for the 80 steps of its private delay in the second. As long as the teacher observations of the student are
bit-identical, a teacher cannot tell the two apart; the pictures should not either.

  told_apart    the first step at which the gems (hints) in the scene differ while all observations up to there are identical;
                `pictures_differ`: the student's picture shows it. Since the pictures keep showing the gems the partner took
                (withPartnerGems in page_recorder.js), it should not
  pictures_apart  the first step at which the student's pictures are not byte-identical although all observations up to there are,
                whatever the reason; `compared`: the number of steps looked at
  at_the_gem    distance in px between the partner and the gem at the step after it vanished, for gems the student did not take
  last_gem      error in px of "the partner is where the last gem vanished", over the steps in which the partner is out of the student's
                192 px and has taken one; `start`: error of "it is still where it began", at the same steps

Training levels only; nothing is written that could be trained on.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import live_env as le  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402

RADIUS, DELAY = 192.0, 80
REFS = json.loads(s5.REFS.read_text())
# Gems keep their identity by a mark; they bob a little, so their place is the first one seen.
SCENE_JS = """() => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState(), gems = {};
  let l;                                                   // the camera zooms: places relative to the layer are places on the map
  const at = (k) => [(k.worldPosition.x - l.worldPosition.x) / l.worldScale.x, (k.worldPosition.y - l.worldPosition.y) / l.worldScale.y].map(Math.round);
  const walk = (o) => { for (const k of o.children || []) {
    if (String(k._frame && k._frame.name).startsWith("diamond") && k.visible) gems[k.__leak || (k.__leak = at(k).join())] = 1;
    walk(k); } };
  for (l of s.root.children) if (l.name === "underGround") walk(l);
  return { gems: Object.keys(gems).sort(), hints: (s.tutorialTexts || []).map(t => !!t.shown) }; }"""


def play(env: Any, i: int, level: int, delayed: bool, conflict: Any, steps: int) -> list[dict[str, Any]]:
    env.conflict = conflict
    ref, nodes, horizon, out = REFS[str(level)]["actions"], br.serialize_dag_nodes(level), s5.horizon(level), []
    for t in range(min(steps, len(ref))):
        if env.get_step_record()["mechanisms"]["terminal"]:
            break
        chars = env.bodies()["chars"]
        out.append({**env._call(SCENE_JS), "obs": np.float32(env.teacher_obs(le.ROLES[i], t, None, nodes, horizon)),
                    "ego": chars[le.ROLES[i]], "partner": chars[le.ROLES[1 - i]], "frames": env.capture_dual_frames(le.ROLES[i])})
        act = list(ref[t])
        act[1 - i] = 0 if delayed else act[1 - i]          # the pairs end before the 80 steps are over
        env.step(*act)
    return out


def check(pool: le.LivePool, page: int, level: int) -> list[dict[str, Any]]:
    rows = []
    for i, ego in enumerate(le.ROLES):
        partner = le.ROLES[1 - i]
        now = cs.build_conflict_scenario(level, "mech1", tau_priv=0, seed=1)
        late = replace(now, delayed_role=partner, **{f"private_delay_{partner}": DELAY})
        env = pool.open(page, level, br.level_seed(level), conflict=now)
        env.save_snapshot("leak")
        a = play(env, i, level, False, now, DELAY)
        env.load_snapshot("leak")
        b = play(env, i, level, True, late, DELAY)
        same = next((t for t in range(min(len(a), len(b))) if not np.array_equal(a[t]["obs"], b[t]["obs"])), min(len(a), len(b)))
        row: dict[str, Any] = {"level": level, "ego": ego, "same_observation": same}
        for what in ("gems", "hints"):
            t = next((t for t in range(same) if a[t][what] != b[t][what]), None)
            row[f"told_apart_{what}"] = t
            # Hints fade for 400 ms and the gem's picture is gone at once: look a few steps later, still inside the identical part.
            row[f"pictures_differ_{what}"] = t is not None and any(a[k]["frames"] != b[k]["frames"] for k in range(t, min(same, t + 3)))
        row["pictures_apart"], row["compared"] = next((t for t in range(same) if a[t]["frames"] != b[t]["frames"]), None), same
        at, by_gem, by_start, last = [], [], [], None
        for t in range(1, len(a)):
            for g in set(a[t - 1]["gems"]) - set(a[t]["gems"]):
                xy = tuple(map(float, g.split(",")))
                if math.dist(xy, a[t]["partner"]) < math.dist(xy, a[t]["ego"]):
                    last = xy
                    at.append(round(math.dist(xy, a[t]["partner"]), 1))
            if last and math.dist(a[t]["ego"], a[t]["partner"]) > RADIUS:
                by_gem.append(math.dist(last, a[t]["partner"]))
                by_start.append(math.dist(a[0]["partner"], a[t]["partner"]))
        rows.append({**row, "at_the_gem": at, "last_gem": [round(x, 1) for x in by_gem], "start": [round(x, 1) for x in by_start]})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="+", default=list(se.TRAIN_LEVELS))
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for lv in a.levels:
        cs.assert_not_holdout(lv)
    rows: list[dict[str, Any]] = []
    t0 = time.time()

    def done(lv: int, r: list[dict[str, Any]]) -> bool:
        rows.extend(r)
        print(lv, f"{time.time() - t0:.0f} s", [(x["same_observation"], x["told_apart_gems"], x["told_apart_hints"]) for x in r], flush=True)
        return False

    with le.LivePool(a.pages) as pool:
        failed = pool.run(a.levels, lambda page, lv: check(pool, page, lv), done)
    gems = [r["told_apart_gems"] for r in rows if r["told_apart_gems"] is not None]
    flat = lambda k: [x for r in rows for x in r[k]]  # noqa: E731
    med = lambda v: round(statistics.median(v), 1) if v else None  # noqa: E731
    res = {"pairs": len(rows), "failed": int(failed), "gems_tell_apart": len(gems), "median_step": med(gems),
           "steps_compared": sum(r["compared"] for r in rows),
           "pictures_apart": [(r["level"], r["ego"], r["pictures_apart"]) for r in rows if r["pictures_apart"] is not None],
           "in_the_picture": sum(r["pictures_differ_gems"] for r in rows),
           "hints_tell_apart": [(r["level"], r["ego"], r["told_apart_hints"]) for r in rows if r["told_apart_hints"] is not None],
           "gems_taken_by_partner": len(flat("at_the_gem")), "at_the_gem_median": med(flat("at_the_gem")),
           "at_the_gem_max": max(flat("at_the_gem"), default=None), "hidden_steps": len(flat("last_gem")),
           "last_gem_error_median": med(flat("last_gem")), "start_error_median": med(flat("start")),
           "last_gem_within_192": round(float(np.mean(np.array(flat("last_gem")) <= RADIUS)), 3) if flat("last_gem") else None,
           "start_within_192": round(float(np.mean(np.array(flat("start")) <= RADIUS)), 3) if flat("start") else None}
    a.out.write_text(json.dumps({**res, "rows": rows}, indent=1))
    print(json.dumps(res, indent=1))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
