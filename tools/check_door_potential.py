"""Mechanism II, theta = B: what does the step earn in which the reference run closes the flipped door? (Potential of the state after
minus before, with both characters where they were.) `raw`: by the lever, as before 2026-12-28. `now`: by the door, `door_state.py`.
    python tools/check_door_potential.py --out result.json"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import door_state as ds  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402


def check(pool: le.LivePool, page: int, level: int) -> list[dict]:
    ref, g, rows = json.loads(le.REF_ACTIONS.read_text())[str(level)]["actions"], cs.select_mech2_flip_group(level)[0], []
    env = pool.open(page, level, 1, conflict=cs.build_conflict_scenario(level, "mech2", theta="B", seed=1))
    start = {d["id"]: d for d in env.get_step_record()["mechanisms"]["devices"]}
    p_raw, p_now = dp.get_dag_pbrs(level), ds.pbrs(level, env.get_step_record()["mechanisms"])
    raw = now = frozenset()
    last = None
    first = ds.dag_state(level, env.get_step_record(), start_devices=start).cleared_nodes
    for t, a in enumerate(ref):
        r = env.get_step_record()
        m = r["mechanisms"]
        if m["terminal"]:
            break
        if last and mv._group_state(last, g) != mv._group_state(r, g):
            still = {"mechanisms": {**m, **{k: last["mechanisms"][k] for k in ("chars", "doors")}}}
            f = lambda x, c: dp.DAGState.from_mechanisms(level, x["mechanisms"], prev_cleared=c, start_devices=start)  # noqa: E731
            h = lambda x, c: ds.dag_state(level, x, prev_cleared=c, start_devices=start)  # noqa: E731
            others = lambda x: {k: v for k, v in x["mechanisms"]["groups"].items() if k != str(g)}  # noqa: E731
            rows.append({"level": level, "group": g, "step": t, "door": "opens" if mv._group_state(r, g) else "closes",
                         "only_this_group": others(last) == others(r),
                         "raw": round(p_raw.potential(f(still, raw)) - p_raw.potential(f(last, raw)), 4),
                         "now": round(p_now.potential(h(still, now)) - p_now.potential(h(last, now)), 4)})
        raw = dp.DAGState.from_mechanisms(level, m, prev_cleared=raw, start_devices=start).cleared_nodes
        now = ds.dag_state(level, r, prev_cleared=now, start_devices=start).cleared_nodes
        if last is None:
            assert now == first
        last = r
        env.step(*a)
    return rows or [{"level": level, "group": g, "door": "never moves"}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a, out = ap.parse_args(), []

    def done(lv, r):
        out.extend(r)
        print(*r, sep="\n", flush=True)

    with le.LivePool(1) as pool:
        pool.run([lv for lv in cs.TRAIN_LEVELS if cs.select_mech2_flip_group(lv)], lambda p, lv: check(pool, p, lv), done)
    a.out.write_text(json.dumps(sorted(out, key=lambda x: x["level"]), indent=1) + "\n")


if __name__ == "__main__":
    main()
