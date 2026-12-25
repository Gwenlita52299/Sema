"""What path gain (dagger_rewind.SnapshotProgress) is more than moving about on the spot?

At states along the reference solutions of training levels, plays one takeover length of
  - moving on the spot: jumping, stepping left and right, jumping left and right (the pattern that a stuck policy
    shows), with both characters or with one, and
  - the reference solution itself, i.e. real progress,
and prints the distribution of the gain. Such patterns can still carry a character off: over an edge, down a slope. Runs
that end within STAYED_PX of where both stand after a takeover without any key are the ones that count as "on the spot";
the threshold has to lie above everything these reach.

    python tools/measure_recovery_progress.py --pages 3 --out experiments/train_prep/recovery_progress.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_rollout as br  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import live_env as le  # noqa: E402

# On the spot: every pattern is a cycle whose moves cancel out (on open ground).
PATTERNS = {k: tuple(ccg10.CCG10_NAMES.index(n) for n in v.split()) for k, v in {
    "jump": "JUMP_UP", "run": "RUN_L RUN_R", "run2": "RUN_L RUN_L RUN_R RUN_R", "step": "STEP_L STEP_R",
    "jump_lr": "JUMP_L JUMP_R"}.items()}


STAYED_PX = 64                              # two tiles


def places(rec: dict) -> list[float]:
    return [rec["mechanisms"]["chars"][r][k] for r in ("fb", "wg") for k in ("x", "y")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="*", default=list(cs.TRAIN_LEVELS))
    ap.add_argument("--every", type=int, default=100, help="a start every so many steps of the reference")
    ap.add_argument("--steps", type=int, default=dr.DEFAULT_RECOVERY_STEPS)
    ap.add_argument("--settle", type=int, default=dr.DEFAULT_PROGRESS_SETTLE)
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    refs = json.loads(le.REF_ACTIONS.read_text(encoding="utf-8"))
    rows: list[dict] = []

    def play(i: int, lv: int) -> list[dict]:
        env, acts, out = pool.open(i, lv, br.level_seed(lv)), refs[str(lv)]["actions"], []
        start, cleared = dr.start_devices_of(env.get_step_record()), frozenset()
        for t, act in enumerate(acts):
            rec = env.get_step_record()
            cleared = dr.cleared_nodes(lv, rec, cleared, start)
            if t % a.every == a.every // 4 and t + a.steps < len(acts):
                env.save_snapshot("s")
                runs = {"reference": [tuple(x) for x in acts[t : t + a.steps]]}
                for name, p in PATTERNS.items():
                    xs = [p[k % len(p)] for k in range(a.steps)]
                    runs[name] = [(x, x) for x in xs]
                    if name in ("run2", "jump_lr"):
                        runs[name + "/fb"], runs[name + "/wg"] = [(x, 0) for x in xs], [(0, x) for x in xs]
                idle = dr.idle_progress(env, lambda: dr.SnapshotProgress(lv, rec, cleared, start), a.steps)
                rest = places(env.get_step_record())
                for name, xs in runs.items():
                    env.load_snapshot("s")
                    prog = dr.SnapshotProgress(lv, rec, cleared, start)
                    prog.idle = idle
                    for x in xs:
                        nxt = env.step(*x)
                        if nxt["mechanisms"]["terminal"]:
                            break
                        prog.update(nxt)
                    else:
                        out.append({"level": lv, "t": t, "run": name, "gain": round(prog.gain(a.settle), 2), "new_nodes": prog.new_nodes,
                                    "moved_px": round(max(abs(x - y) for x, y in zip(places(nxt), rest)), 1),
                                    "idle": round(idle.gain(a.settle), 2)})
                env.load_snapshot("s")
                env.drop_snapshot("s")
            env.step(*act)
        return out

    def keep(lv: int, res: list[dict]) -> None:
        rows.extend(res)
        print(f"level {lv}: {len(res)} runs", file=sys.stderr, flush=True)

    with le.LivePool(a.pages) as pool:
        failed = pool.run(iter(a.levels), play, keep)
    spot = [r for r in rows if r["run"] != "reference" and r["moved_px"] <= STAYED_PX]
    away, ref = [r for r in rows if r["run"] != "reference" and r["moved_px"] > STAYED_PX], [r for r in rows if r["run"] == "reference"]

    def dist(rs: list[dict]) -> dict:
        g = sorted(r["gain"] for r in rs)
        q = lambda p: g[min(len(g) - 1, int(p * len(g)))]  # noqa: E731
        return {"n": len(g), "p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": g[-1]}

    summary = {"steps": a.steps, "settle": a.settle, "levels": a.levels, "failed_loads": failed,
               "on_the_spot": dist(spot), "carried_off": dist(away), "reference": dist(ref),
               "by_pattern": {k: dist([r for r in spot if r["run"] == k]) for k in sorted({r["run"] for r in spot})},
               "by_threshold": {str(x): {"on_the_spot_passes": sum(r["gain"] >= x for r in spot),
                                         "carried_off_passes": sum(r["gain"] >= x for r in away),
                                         "reference_passes": sum(r["gain"] >= x for r in ref),
                                         "reference_passes_or_new_node": sum(r["gain"] >= x or bool(r["new_nodes"]) for r in ref)}
                                for x in (2, 3, 4, 5, 6, 8, 10)},
               "on_the_spot_largest": sorted(spot, key=lambda r: -r["gain"])[:15],
               "on_the_spot_new_nodes": [[r["level"], r["t"], r["run"], r["new_nodes"]] for r in spot if r["new_nodes"]]}
    text = json.dumps(summary)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
