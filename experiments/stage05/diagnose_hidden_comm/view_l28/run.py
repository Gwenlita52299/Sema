"""One more try at `view` on level 28 with group 4 turned round (PLAN.md): tools/diag_l28g4.py with other seeds, twice the steps and new games.

  python run.py train SEED | judge
"""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools"))
import diag_l28g4 as d  # noqa: E402

d.SEEDS, d.PAIRS, d.SEED0 = (5, 6), 256, 9_600_000

if __name__ == "__main__":
    if sys.argv[1] == "train":
        assert int(sys.argv[2]) in d.SEEDS
        sys.argv = [sys.argv[0], "train", "--seed", sys.argv[2], "--out", str(HERE / "weights"), "--steps", "1e6"]
        asyncio.run(d.main())
    else:
        d.use_group()
        (HERE / "eval.json").write_text(json.dumps(asyncio.run(d.judge(HERE / "weights")), indent=1) + "\n")
