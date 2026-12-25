"""Small DAgger batches under the recovery standard, with a scripted player in place of the VLM. NOT training data.

    python experiments/train_prep/dagger_check.py --teacher-ckpt <checkpoint or directory> --levels 1 4 7 --episodes 24 --out results/x/a

The player follows the Stage 0 reference episode for 5 to 60 steps and then goes wrong in one of three ways, so that all kinds of
trigger occur: it stands still, holds one action, or changes to a random action every four steps. It depends only on the
episode's number: runs with two teachers meet the same first failure in every episode.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import dagger_rewind as dr  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env  # noqa: E402


def make_player(env, seed):
    rng = random.Random(seed)
    ref, turn, how = live_env.ref_action_teacher(env.level), rng.randrange(5, 61), rng.choice(("stand", "hold", "wander"))
    held = {r: rng.randrange(1, 10) for r in ("fb", "wg")}

    def play(role, rec, q, t):
        if t < turn:
            return ref(role, rec, q, t)["action_probs"].index(1.0), None
        if how == "wander":
            return random.Random(f"{seed}/{role}/{t // 4}").randrange(10), None
        return held[role] if how == "hold" else 0, None

    return play


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--teacher-ckpt", required=True)
ap.add_argument("--levels", type=int, nargs="+", required=True)
ap.add_argument("--episodes", type=int, default=24)
ap.add_argument("--pages", type=int, default=2)
ap.add_argument("--corridor-thresh", type=float, default=dr.DEFAULT_CORRIDOR_THRESH_PX)
ap.add_argument("--out", required=True)
a = ap.parse_args()
make = gtd.load_teacher(a.teacher_ckpt, levels=a.levels, allow_partial=True)
make.not_for_training = True
cfg = dr.DaggerConfig(levels=tuple(a.levels), max_vlm_steps=160, corridor_threshold_px=a.corridor_thresh, output_dir=a.out)
s = dr.collect_recoveries(cfg, make, make_player, pages=a.pages, max_episodes=a.episodes)
rows = [x for r in map(json.loads, (ROOT / a.out / "episodes.jsonl").read_text().splitlines()) for x in r["segments"][:1]]
s["first_takeovers"] = {"n": len(rows), "accepted": sum(x["outcome"] in dr.USABLE_OUTCOMES for x in rows)}
print(json.dumps({k: v for k, v in s.items() if k not in ("config", "teachers")}, indent=1))
