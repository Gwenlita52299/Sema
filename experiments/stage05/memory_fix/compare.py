"""The same games in two kernels: hashes of every observation and of the memory at the end, level by level.

  python compare.py --kernel <repo> --plays <dir with play_NN.pkl> --out <file>        # once for each kernel
  python compare.py --diff <file> <file>
"""
import argparse
import asyncio
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", type=Path)
ap.add_argument("--plays", type=Path)
ap.add_argument("--out", type=Path)
ap.add_argument("--diff", type=Path, nargs=2)
a = ap.parse_args()
if a.diff:
    x, y = (json.loads(f.read_text()) for f in a.diff)
    for level in sorted({*x, *y}, key=int):
        p, q = x.get(level, []), y.get(level, [])
        print(f"L{level}: {len(p)} games, {sum(m[0] != n[0] for m, n in zip(p, q))} with other observations, "
              f"{sum(m[1] != n[1] for m, n in zip(p, q))} with another memory" + ("" if len(p) == len(q) else "  NOT THE SAME GAMES"))
    raise SystemExit
a.plays, a.out = a.plays.resolve(), a.out.resolve()
sys.path.insert(0, str(a.kernel.resolve() / "tools"))
os.chdir(a.kernel)
import stage05_train as s5  # noqa: E402


async def main() -> None:
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for level in s5.dp.TRAIN_LEVELS:
        games, rows = pickle.loads((a.plays / f"play_{level:02d}.pkl").read_bytes()), []
        if str(level) in res:
            continue
        async with s5.LevelEnv(level, points=1) as env:
            for k in range(0, len(games), 8):
                for ep in await env.play(None, [dict(g["cfg"], actions=g["actions"]) for g in games[k:k + 8]], comm=False, protocol=None):
                    rows.append([hashlib.sha256(ep["obs"].tobytes() + ep["states"].tobytes()).hexdigest(),
                                 hashlib.sha256(json.dumps(ep["memory"], sort_keys=True).encode()).hexdigest()])
        res[str(level)] = rows
        print(level, len(rows), flush=True)
        a.out.write_text(json.dumps(res))


asyncio.run(main())
