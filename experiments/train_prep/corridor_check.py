"""How often the corridor detector of DAgger fires on the Stage 0 reference runs, which all win.

    python experiments/train_prep/corridor_check.py experiments/train_prep/corridor_reference.json
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import live_env  # noqa: E402

REF = json.loads(live_env.REF_ACTIONS.read_text())


def play(page, level):
    env, detector, fired, far = pool.open(page, level, br.level_seed(level)), dr.FailureDetector(level), [], 0
    actions = REF[str(level)]["actions"]
    for t, a in enumerate(actions):
        rec = env.step(*a)
        d = [dr._corridor_distance(level, r, rec, detector.skel_pts) for r in ("fb", "wg")]
        far += any(v is not None and v > dr.DEFAULT_CORRIDOR_THRESH_PX for v in d)
        trigger = detector.update(t + 1, rec)
        if trigger:
            fired.append((t + 1, trigger.trigger_type))
            detector.reset()
    return dict(level=level, steps=len(actions), far=round(far / len(actions), 2), fired=len(fired), first=fired[:2],
                kinds=dict(collections.Counter(k for _, k in fired)))


rows = []
with live_env.LivePool(2) as pool:
    pool.run(cs.TRAIN_LEVELS, play, lambda _job, row: rows.append(row) and False)
Path(sys.argv[1]).write_text(json.dumps(sorted(rows, key=lambda r: r["level"]), indent=1))
