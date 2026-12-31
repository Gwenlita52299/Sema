"""Games that `view` wins with theta=B, as starts on the way for the families (stage05_train.train(..., b_practice=FILE)).

  .venv/bin/python tools/b_practice.py --level 15 --teachers DIR --out FILE

The first WINS games won, in the order of the seeds, by the `view` of the level in DIR at its own temperature, everything in sight. Seeds SEED0 + 0, 1, ...
belong to the training range (below 1e6), so no game of a selection, of an evaluation or of the test is among them.
"""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SEED0, WINS, TRIES = 970_000, 8, 32


async def make(level: int, teachers: Path) -> dict:
    import stage05_train as s5
    s5.cs.assert_not_holdout(level)
    pol = s5.tt.TeacherPolicy.from_checkpoint(teachers / f"view/level_{level:02d}.pt", device="cpu")
    async with s5.LevelEnv(level, points=1) as env:
        sets = [s5.scenario(level, "open_B", SEED0 + k) for k in range(TRIES)]
        temp = float(pol.metadata["temperature"])
        eps = await env.play(s5.at_temperature(pol.actor, temp), [dict(e, seed=c.seed) for e, c in sets], comm=False, protocol=None, greedy=not temp)
    won = [(e, c, p) for (e, c), p in zip(sets, eps) if p["outcome"] == "success"]
    if len(won) < WINS:
        raise RuntimeError(f"level {level}: only {len(won)} of {TRIES} games won")
    return {"level": level, "flip_groups": list(won[0][1].flip_groups), "view_sha256": hashlib.sha256((teachers / f"view/level_{level:02d}.pt").read_bytes()).hexdigest(), "tried": TRIES, "won": len(won),
            "games": [{"seed": int(c.seed), "jitter": e["jitter"], "actions": p["actions"].astype(int).tolist()} for e, c, p in won[:WINS]]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--teachers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.write_text(json.dumps(asyncio.run(make(a.level, a.teachers)), separators=(",", ":")) + "\n")
