"""Do the messages help the teachers with a channel? The same games three times: as trained, muted, and with the content received shuffled.

  .venv/bin/python experiments/stage05/diagnose_comm/play.py

normal   as trained.
muted    what is said is not delivered (`cut` of the kernel): the receiver sees an empty queue all game.
shuffled every message arrives when it did and from whom it did, but shows the content of a random other one of the same sender,
         family, level and scenario, taken from the normal games (`shuffle` of the kernel).
Both families without a channel play the same games. `last` = the weights at the end of training (about 8e5 steps), at the temperature with
the best screening score there, for all four families. No training. Seeds 9_000_000 and up, used for nothing before. One line per game.
"""
import argparse
import asyncio
import gzip
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

SEED0, T = 9_000_000, ROOT / "experiments/stage05/teachers_v31"
LEVELS = (11, 15, 17, 21, 23, 24, 27, 30)


def last_weights(family: str, level: int):
    ln = s5.Learner(family)
    ln.actor.load_state_dict(torch.load(T / family / f"level_{level:02d}.last.pt", map_location="cpu", weights_only=False)["actor"])
    c = json.loads((T / family / f"level_{level:02d}.json").read_text())["selection"]["candidates"]
    end = [x for x in c if x["steps"] == max(y["steps"] for y in c)]
    best = max(end, key=lambda x: (s5.family_selection_score(x["win"], level, nominal_floor=s5.SCREEN_FLOOR), -x["temp"]))
    return s5.merged(ln.actor, ln.k, ln.c), float(best["temp"])


def pools(rows: list[dict]) -> dict:
    out = {"req": [[], []], "rep": [[], []]}
    for r in rows:
        for _, sender, cid, group, _ in r["messages"]:
            out["req" if cid in (1, 2) else "rep"][sender].append([cid, group] if cid in (1, 2) else cid)
    return out


async def level_games(lv: int, n: int, write) -> None:
    budget, t_nom = sb._load_frozen_budget(lv, T)
    async with s5.LevelEnv(lv, points=1) as env:
        play = env.play
        for fam in s5.FAMILIES:
            pol = tt.TeacherPolicy.from_checkpoint(T / fam / f"level_{lv:02d}.pt", device="cpu")
            s5.require_current(pol.metadata, fam, lv)
            comm, chosen = fam in s5.COMM, (pol.actor, float(pol.metadata["temperature"]))
            jobs = [("chosen", "normal", *chosen)] + ([("chosen", "muted", *chosen), ("chosen", "shuffled", *chosen)] if comm else [])
            jobs.append(("last", "normal", *last_weights(fam, lv)))
            seen = {}
            for which, cond, actor, temp in jobs:
                for mech in s5.selection_scenarios(lv):
                    if cond == "shuffled":                 # the only change to the kernel configuration
                        async def shuffled(w, eps, _p=pools(seen[mech]), **kw):
                            page, run = env.pool, env.pool.run_page
                            async def run_page(i, ww, cfg):
                                return await run(i, ww, dict(cfg, shuffle=_p))
                            page.run_page = run_page
                            try:
                                return await play(w, eps, **kw)
                            finally:
                                page.run_page = run
                        env.play = shuffled
                    try:
                        res = await s5.evaluate(env, actor, comm, {mech: n if mech != "none" else n // 2}, SEED0, temp, cut=cond == "muted",
                                                active_budget=budget, t_nom=t_nom, protocol=s5.PROTOCOL_STRICT if comm else None)
                    finally:
                        env.play = play
                    if (which, cond) == ("chosen", "normal"):
                        seen[mech] = res[mech]
                    for r in res[mech]:
                        write({"level": lv, "family": fam, "weights": which, "cond": cond, "temp": temp, "mech": mech, "seed": r["seed"], "tau": r["tau"],
                               "theta": r["theta"], "win": bool(r["active_win"] if mech == "mech1" else r["win"]), "outcome": r["outcome"],
                               "steps": r["steps"], "said": [m[:4] for m in r["messages"]]})
            print(lv, fam, "done", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=256, help="per interference scenario; half as many without")
    ap.add_argument("--levels", type=int, nargs="*", default=list(LEVELS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("games.jsonl.gz"))
    a = ap.parse_args()
    sem, lines = asyncio.Semaphore(a.jobs), []

    async def one(lv):
        async with sem:
            await level_games(lv, a.games, lines.append)
    await asyncio.gather(*[one(lv) for lv in a.levels])
    lines.sort(key=lambda r: (r["level"], s5.FAMILIES.index(r["family"]), r["weights"], r["cond"], r["mech"]))
    a.out.write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines).encode(), mtime=0))


if __name__ == "__main__":
    asyncio.run(main())
