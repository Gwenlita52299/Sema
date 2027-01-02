"""What the shares of the draw (50/25/25) come to in steps, in the reinforcement part of level 15: lengths of games from the beginning under training's own
early stop, played with the last weights, and the share of draws from the beginning (0.15 + 0.75 * recent wins) of the training record.
  python shares.py TEACHERS"""
import asyncio, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd() / "tools"))
import stage05_train as s5
T, SEED0, N = Path(sys.argv[1]), 1_299_542_000, 32


async def one(f):
    L = s5.Learner(f); import torch
    st = torch.load(T / f / "level_15.last.pt", weights_only=False); L.actor.load_state_dict(st["actor"])
    n, out = {}, {}
    async with s5.LevelEnv(15, points=1) as env:
        for m in ("none", "mech1", "mech2"):
            eps = [dict(e, stall=s5.stall_steps(c)) for e, c in s5.eval_set(15, m, N, SEED0)]
            E = []
            for i in range(0, N, 16): E += await env.play(L.weights(), eps[i:i + 16], comm=L.comm, protocol=s5.PROTOCOL_STRICT if L.comm else None)
            n[m] = float(np.mean([e["steps"] for e in E]))
    first = np.mean([h["first"] for h in json.load(open(T / f / "level_15.json"))["history"]])
    p = .15 + .75 * first
    # per draw: a nominal game alone, a mechanism as a pair; a piece: 48 steps in 80 %, else up to 1.3 x what is left + 30 (taken as 315 on average, an upper bound); half of them masked
    w = {"none from start": p * .5 * n["none"], "mech1 from start": p * .25 * 2 * n["mech1"], "mech2 from start": p * .25 * 2 * n["mech2"],
         "pieces, clear": (1 - p) * .5 * (.8 * 48 + .2 * 315), "pieces, masked": (1 - p) * .5 * (.8 * 48 + .2 * 315)}
    tot = sum(w.values())
    return f, {"mean length": {k: round(v) for k, v in n.items()}, "first": round(float(first), 2), "draws from the start": round(float(p), 2), "share of steps": {k: round(float(v / tot), 2) for k, v in w.items()}}


async def main():
    for f, r in await asyncio.gather(*[one(f) for f in s5.FAMILIES]): print(f, json.dumps(r))
asyncio.run(main())
