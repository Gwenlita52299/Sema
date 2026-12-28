"""What lies on each button when it goes down: a character, a ball or a box. The reference of the levels that have balls or boxes.

  .venv/bin/python experiments/stage05/waypoints/presses.py            # writes presses.json next to this file

The bodies are followed step by step in the engine. A press belongs to the bodies whose centre is above the button (|dx| <= 48 px) and no more
than 80 px from it, at the step in which its state turns to 1; `gap` = distance of centres in px. Levers count as well.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import batch_rollout as br  # noqa: E402
import check_strict_v3 as ck  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import live_env as le  # noqa: E402

LEVELS = (1, 4, 7, 8, 19, 20, 21, 24, 27, 30)


def follow(pool, page: int, level: int) -> list[dict]:
    env, rows = pool.open(page, level, br.level_seed(level), conflict=cs.build_conflict_scenario(level, "none", seed=1), jitter_px=(0, 0)), []
    look = lambda: (env.get_step_record()["mechanisms"], env.device_places(), {r: env.bodies()["chars"][r] for r in le.ROLES})  # noqa: E731
    mech, places, chars = look()
    before = {d["i"]: int(d["state"]) for d in mech["devices"] if d.get("trig")}
    first = {d["i"]: places[d["i"]] for d in mech["devices"] if d["type"] in ("ball", "box")}
    for t, a in enumerate(ck.REFS[str(level)]["actions"], 1):
        env.step(*a)
        mech, places, chars = look()
        bodies = {**chars, **{f'{d["type"]} {d["i"]}': places[d["i"]] for d in mech["devices"] if d["i"] in first}}
        for d in mech["devices"]:
            if d.get("trig") and int(d["state"]) and not before[d["i"]]:
                x, y = places[d["i"]]
                gap = {k: round(float(np.hypot(p[0] - x, p[1] - y))) for k, p in bodies.items()}
                on = [k for k, p in bodies.items() if abs(p[0] - x) <= 48 and gap[k] <= 80]
                rows.append({"level": level, "step": t, "type": d["type"], "group": d["g"], "button": [round(x), round(y)], "pressed_by": on, "gap": gap,
                             "moved_from": {k: np.round(first[int(k.split()[1])]).tolist() for k in on if k not in chars}})
            if d.get("trig"):
                before[d["i"]] = int(d["state"])
        if mech["terminal"]:
            break
    return rows


def main() -> None:
    rows: list[dict] = []
    with le.LivePool(1) as pool:
        failed = pool.run(LEVELS, lambda page, lv: follow(pool, page, lv), lambda _j, r: rows.extend(r) and False)
    assert not failed
    (HERE / "presses.json").write_text("[\n" + ",\n".join(" " + json.dumps(r) for r in rows) + "\n]\n")
    for r in rows:
        print(f'L{r["level"]} step {r["step"]} {r["type"]} group {r["group"]} by {r["pressed_by"] or "NOBODY"} from {r["moved_from"]} gaps {r["gap"]}')


main()
