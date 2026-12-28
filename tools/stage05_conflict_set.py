"""Choose, before the final test seeds are opened, the levels on which a mechanism is a real conflict (ARCHITECTURE_V3.md §4.1).

  .venv/bin/python tools/stage05_conflict_set.py --teachers experiments/stage05/teachers_v31 --out experiments/stage05/conflict_set.json

Candidates are the 16 temporal-conflict levels (mech1) and the 19 fog-separated levels (mech2). A level is in if
  a. `view` wins >= 90% on each branch (tau = 0 / 80, theta = A / B), and
  b. the better of the two families without a channel wins <= 70% over both branches together.
mech1 counts wins within the active budget, mech2 wins within the fixed horizon. Selection seeds of their own (`SET_SEED0`).

`choose_level` gets no result of a family with a channel: its input type has no place for one. The family that represents the
channel is fixed by a separate function in a separate step and does not touch the list.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

SET_SEED0 = 1_300_000_000        # above every training noise seed (< 2^30), below the final test seeds; used for nothing else
SET_PAIRS = 128
VIEW_MIN, NO_COMM_MAX, MIN_LEVELS = 0.90, 0.70, 6
RULE = "conflict-set-v1"
CANDIDATES = {"mech1": s5.is_mech1_temporal_conflict, "mech2": s5.is_mech2_spatial_conflict}


def candidates(mech: str) -> list[int]:
    return [lv for lv in dp.TRAIN_LEVELS if CANDIDATES[mech](lv)]


def branch_wins(rows: list[dict[str, Any]], mech: str) -> tuple[float, float]:
    """Win rates of the two branches (tau = 0 / 80 or theta = A / B)."""
    first = [r["tau"] == 0 if mech == "mech1" else r["theta"] == "A" for r in rows]
    won = [bool(r["active_win"] if mech == "mech1" else r["win"]) for r in rows]
    return tuple(float(np.mean([w for w, f in zip(won, first) if f is side])) for side in (True, False))


def choose_level(view: tuple[float, float], no_comm_mlp: tuple[float, float], no_comm_gru: tuple[float, float],
                 budget_too_short: bool = False) -> dict[str, Any]:
    """The rule for one level and mechanism, from the branch win rates of `view` and the two families without a channel.

    `budget_too_short` (mech1 with B_L < P90) changes only the words of the reason, not the choice.
    """
    totals = {"no_comm_gru": float(np.mean(no_comm_gru)), "no_comm_mlp": float(np.mean(no_comm_mlp))}
    strong = max(totals, key=totals.get)                                     # a tie goes to the family with memory
    reasons = []
    if min(view) < VIEW_MIN:
        what = "时限不足 (B_L < P90): view does not win in time" if budget_too_short else "未解出: view does not solve both branches"
        reasons.append(f"{what} ({view[0]:.3f} / {view[1]:.3f} < {VIEW_MIN})")
    if totals[strong] > NO_COMM_MAX:
        reasons.append(f"{strong} manages without a channel ({totals[strong]:.3f} > {NO_COMM_MAX})")
    return {"view": list(view), "no_comm": totals,
            "branches": {"no_comm_mlp": list(no_comm_mlp), "no_comm_gru": list(no_comm_gru)}, "strong_no_comm": strong, "in_set": not reasons,
            "budget_too_short": bool(budget_too_short), "why_not": reasons}


def choose_channel_family(totals: dict[str, float]) -> str:
    """The family that stands for the channel, fixed on the same seeds; a tie goes to the MLP."""
    return max(s5.COMM, key=lambda f: totals[f])


def weights_file(teachers: Path, family: str, level: int) -> Path:
    return teachers / family / f"level_{level:02d}.pt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def play(env: s5.LevelEnv, teachers: Path, family: str, mech: str, pairs: int, budget: int, t_nom: float) -> tuple[tuple, tuple]:
    """Branch win rates by the metric of the mechanism, and within the fixed horizon."""
    pol = tt.TeacherPolicy.from_checkpoint(weights_file(teachers, family, env.level), device="cpu")
    comm = family in s5.COMM
    s5.require_current(pol.metadata, family, env.level)
    if comm and pol.metadata.get("protocol") != s5.PROTOCOL_STRICT:
        raise ValueError(f"{family} of level {env.level} was trained with the messages of {pol.metadata.get('protocol')}, not of {s5.PROTOCOL_STRICT}")
    res = await s5.evaluate(env, pol.actor, comm, {mech: 2 * pairs}, SET_SEED0, float(pol.metadata.get("temperature", 0.0)),
                            protocol=s5.PROTOCOL_STRICT if comm else None, active_budget=budget, t_nom=t_nom, clear=family == s5.VIEW)
    return branch_wins(res[mech], mech), branch_wins([dict(r, active_win=r["win"]) for r in res[mech]], mech)


async def run_level(level: int, teachers: Path, pairs: int, families: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    cs.assert_not_holdout(level)
    budget, t_nom = sb._load_frozen_budget(level, teachers)
    out: dict[str, dict] = {}
    async with s5.LevelEnv(level, points=1) as env:
        for mech in ("mech1", "mech2"):
            if CANDIDATES[mech](level):
                res = {f: await play(env, teachers, f, mech, pairs, budget, t_nom) for f in families}
                out[mech] = {f: r[0] for f, r in res.items()}
                out[mech]["fixed_h"] = {f: list(r[1]) for f, r in res.items()}
                out[mech]["budget"] = {"b_l": budget, "p90": t_nom, "horizon": env.H, "budget_too_short": s5.budget_too_short(budget, t_nom)}
    return out


async def run_all(levels: list[int], teachers: Path, pairs: int, jobs: int, families: tuple[str, ...]) -> dict[int, dict]:
    sem = asyncio.Semaphore(jobs)

    async def one(lv: int):
        async with sem:
            return lv, await run_level(lv, teachers, pairs, families)
    return dict(await asyncio.gather(*[one(lv) for lv in levels]))


def check_frozen(path: Path, teachers: Path, root: Path = s5.ROOT) -> dict[str, Any]:
    """The frozen file, if it is committed unchanged and every weights file is the one it was made with. Raises otherwise."""
    rel = str(path.resolve().relative_to(root))
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True)  # noqa: E731
    if git("cat-file", "-e", f"HEAD:{rel}").returncode or git("diff", "--quiet", "HEAD", "--", rel).returncode:
        raise RuntimeError(f"{rel} is not committed as it is on disk")
    d = json.loads(path.read_text())
    if d["rule"] != RULE or d["seed0"] != SET_SEED0 or d["pairs"] != SET_PAIRS or not d["complete"]:
        raise RuntimeError(f"{rel} was not made by the registered rule on all levels")
    if (d["view_min"], d["no_comm_max"], d["min_levels"]) != (VIEW_MIN, NO_COMM_MAX, MIN_LEVELS):
        raise RuntimeError(f"{rel} has other thresholds than the registered ones")
    for m in CANDIDATES:                                   # the list has to follow from the win rates next to it
        if sorted(int(lv) for lv in d["levels"][m]) != sorted(candidates(m)) or set(d["channel_family"][m]) != set(d["levels"][m]):
            raise RuntimeError(f"{rel}: {m} does not cover exactly the candidate levels")
        for lv, r in d["levels"][m].items():
            b = d["budgets"].get(lv, {})
            short = m == "mech1" and s5.budget_too_short(b["b_l"], b["p90"])
            if choose_level(tuple(r["view"]), tuple(r["branches"]["no_comm_mlp"]), tuple(r["branches"]["no_comm_gru"]), short) != r:
                raise RuntimeError(f"{rel}: level {lv}, {m} does not follow from its win rates")
            if choose_channel_family(d["channel_family"][m][lv]["wins"]) != d["channel_family"][m][lv]["family"]:
                raise RuntimeError(f"{rel}: level {lv}, {m} names another family for the channel than its win rates")
        if [int(lv) for lv, r in d["levels"][m].items() if r["in_set"]] != d["chosen"][m]:
            raise RuntimeError(f"{rel}: the list of {m} does not follow from its levels")
    need = {f"{f}/level_{lv:02d}.pt" for lv in dp.TRAIN_LEVELS for f in (s5.VIEW, *s5.FAMILIES)}
    if set(d["weights_sha256"]) != need:
        raise RuntimeError(f"{rel} does not name the weights of every run")
    wrong = [f for f, h in d["weights_sha256"].items() if not (teachers / f).exists() or sha256(teachers / f) != h]
    if wrong:
        raise RuntimeError(f"weights differ from those the set was frozen with: {wrong[:5]}")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS), help="fewer than all: a trial, not usable later")
    ap.add_argument("--pairs", type=int, default=SET_PAIRS)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    for lv in a.levels:
        cs.assert_not_holdout(lv)
    need = [weights_file(a.teachers, f, lv) for lv in a.levels for f in (s5.VIEW, *s5.FAMILIES)]
    gone = [str(p.relative_to(a.teachers)) for p in need if not p.exists()]
    if gone:
        ap.error(f"all runs have to be finished first; missing: {gone[:6]}")
    if a.out.exists() and json.loads(a.out.read_text()).get("complete"):
        ap.error(f"{a.out} is frozen already")

    blind = asyncio.run(run_all(a.levels, a.teachers, a.pairs, a.jobs, (s5.VIEW, "no_comm_mlp", "no_comm_gru")))
    levels = {m: {str(lv): choose_level(r[m]["view"], r[m]["no_comm_mlp"], r[m]["no_comm_gru"],
                                         m == "mech1" and r[m]["budget"]["budget_too_short"]) for lv, r in blind.items() if m in r}
              for m in CANDIDATES}
    heard = asyncio.run(run_all(a.levels, a.teachers, a.pairs, a.jobs, s5.COMM))     # only now, for the representative
    channel = {m: {str(lv): {"family": choose_channel_family(t), "wins": t} for lv, r in heard.items() if m in r
                   for t in ({f: float(np.mean(r[m][f])) for f in s5.COMM},)} for m in CANDIDATES}
    chosen = {m: [int(lv) for lv, r in levels[m].items() if r["in_set"]] for m in CANDIDATES}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "rule": RULE, "view_min": VIEW_MIN, "no_comm_max": NO_COMM_MAX, "min_levels": MIN_LEVELS, "seed0": SET_SEED0, "pairs": a.pairs,
        "complete": set(a.levels) == set(dp.TRAIN_LEVELS) and a.pairs == SET_PAIRS, "chosen": chosen, "levels": levels,
        "budgets": {str(lv): r["mech1"]["budget"] for lv, r in blind.items() if "mech1" in r},
        "mech1_fixed_h": {str(lv): r["mech1"]["fixed_h"] for lv, r in blind.items() if "mech1" in r},
        "channel_family": channel, "weights_sha256": {str(p.relative_to(a.teachers)): sha256(p) for p in need},
    }, indent=1) + "\n")
    print(json.dumps(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
