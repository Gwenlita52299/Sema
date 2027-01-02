"""Plays and judges a pilot (PLAN.md, section 4), written before its first run ended.  python judge.py C   -> pilot_C/games.json.gz, pilot_C/RESULT.json
Chosen weights; also the last ones, which decide nothing. Seeds 1_299_550_000 on, 128 pairs of each mechanism, 128 games without interference."""
import asyncio
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

D, SEED0, N, SEEDS = Path(__file__).resolve().parent / f"pilot_{sys.argv[1]}", 1_299_550_000, 128, (11, 12)


async def play(fam: str, seed: int) -> dict:
    p, out = D / f"s{seed}" / fam / "level_15.pt", {}
    pol = tt.TeacherPolicy.from_checkpoint(p, device="cpu")
    last = s5.Learner(fam)
    st = torch_load(p.with_suffix(".last.pt"))
    last.actor.load_state_dict(st["actor"])
    async with s5.LevelEnv(15, points=1) as env:
        for name, actor in (("chosen", pol.actor), ("last", s5.merged(last.actor, last.k, last.c))):
            for cut in ((False, True) if name == "chosen" and fam in s5.COMM else (False,)):
                res = await s5.evaluate(env, actor, fam in s5.COMM, {"none": N, "mech1": 2 * N, "mech2": 2 * N}, SEED0, float(pol.metadata["temperature"]), cut=cut,
                                        protocol=s5.PROTOCOL_STRICT if fam in s5.COMM else None, active_budget=int(pol.metadata["active_budget"]))
                out[name + (" cut" if cut else "")] = {m: [[r["seed"], r["theta"], r["tau"], bool(r["win"]), bool(r["active_win"]), r["outcome"], r["steps"]] for r in v] for m, v in res.items()}
    return out


def torch_load(p: Path) -> dict:
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)


def judge(games: dict) -> dict:
    """games: {"family seed": {"none": [...], "mech2": [...]}} of the chosen weights"""
    rate = lambda rows, th=None: float(np.mean([r[3] for r in rows if th in (None, r[1])]))  # noqa: E731
    R = {k: {"none": rate(g["none"]), "A": rate(g["mech2"], "A"), "B": rate(g["mech2"], "B"), "mech1": rate(g["mech1"])} for k, g in games.items()}
    fam = {f: [R[f"{f} {s}"] for s in SEEDS] for f in s5.FAMILIES}
    better = {f: float(max(np.mean([r["A"] for r in v]), np.mean([r["B"] for r in v]))) for f, v in fam.items()}
    branch = {f: "A" if np.mean([r["A"] for r in v]) >= np.mean([r["B"] for r in v]) else "B" for f, v in fam.items()}
    one = {
        "none >= 90 % in every run": all(r["none"] >= .9 for r in R.values()),
        "better branch >= 70 % in every family, mean of the seeds": all(x >= .7 for x in better.values()),
        "that branch >= 50 % in every run": all(r[branch[f]] >= .5 for f, v in fam.items() for r in v),
        "theta = A >= 50 %, mean of the 8 runs": float(np.mean([r["A"] for r in R.values()])) >= .5,
    }
    return {"passed": all(one.values()), "conditions": one, "better_branch": better, "branch": branch, "runs": R}


async def main() -> None:
    sem, keys = asyncio.Semaphore(4), [(f, s) for f in s5.FAMILIES for s in SEEDS]

    async def go(k):
        async with sem:
            return await play(*k)
    got = {f"{f} {s}": g for (f, s), g in zip(keys, await asyncio.gather(*[go(k) for k in keys]))}
    with gzip.open(D / "games.json.gz", "wt") as fh:
        json.dump({"seed0": SEED0, "pairs": N, "games": got}, fh, separators=(",", ":"))
    res = {"judged": judge({k: g["chosen"] for k, g in got.items()}), "last_weights_decide_nothing": judge({k: g["last"] for k, g in got.items()}),
           "cut": {k: {m: float(np.mean([r[3] for r in v])) for m, v in g["chosen cut"].items()} for k, g in got.items() if "chosen cut" in g}}
    (D / "RESULT.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["judged"], indent=1))


if __name__ == "__main__":
    asyncio.run(main())
