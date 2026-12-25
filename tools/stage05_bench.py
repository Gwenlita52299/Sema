"""SEMA v3.1 Stage 0.5: win rates of the trained teachers and the Delta J_oracle table (docs/ARCHITECTURE_V3.md 4.1, 7).

  .venv/bin/python tools/stage05_bench.py --teachers checkpoints/stage05_r2 --out experiments/stage05 [--jobs 4]

For every training level: policy played as chosen in model selection (greedy, temperature 0.5 or 1), start positions jittered by up to 16 px, seeds that neither training nor model
selection has seen, the same episodes for every family (paired).
  J                 win rate within the horizon of the level
  strong no-comm    per level, whichever of no_comm_gru / no_comm_mlp scored higher in model selection (on other seeds, so the
                    choice adds no bias here)
  Delta J_oracle    J(oracle_comm) - J(strong no-comm); interval: bootstrap over levels and paired episodes within a level
  cut               oracle_comm with the same weights but no message delivered: does it use what it is told?
A level where the oracle itself does not win says nothing about communication: it is listed as "not solved", and the summary is
given both over all levels and over the solved ones.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

TEST_SEED0 = 2_000_000
N_EPISODES = {"none": 32, "mech1": 96, "mech2": 64}
MECHS = tuple(N_EPISODES)
CORE = tuple(range(1, 9))


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((p + z * z / (2 * n) - h) / d), float((p + z * z / (2 * n) + h) / d)


async def run_level(level: int, teachers: Path) -> dict:
    env, out = s5.LevelEnv(level, points=1), {"level": level, "horizon": s5.horizon(level), "families": {}}
    async with env:
        for fam in s5.FAMILIES:
            path = teachers / fam / f"level_{level:02d}.pt"
            if not path.exists():
                continue
            pol = tt.TeacherPolicy.from_checkpoint(path, device="cpu")
            comm, temp = fam in s5.COMM, float(pol.metadata["temperature"])
            sel = json.loads(path.with_suffix(".json").read_text())
            out["families"][fam] = {"selection": sel["best"], "steps": sel["history"][-1]["steps"], "temperature": temp,
                                    "episodes": await s5.evaluate(env, pol.actor, comm, N_EPISODES, TEST_SEED0, temp)}
            if comm:
                out["families"][fam + " cut"] = {"episodes": await s5.evaluate(env, pol.actor, False, N_EPISODES, TEST_SEED0, temp)}
    return out


def wins(level: dict, family: str, mech: str) -> np.ndarray:
    return np.array([e["win"] for e in level["families"][family]["episodes"][mech]], float)


NO_COMM = tuple(f for f in s5.FAMILIES if f not in s5.COMM)


def better(level: dict, of: tuple[str, ...]) -> str:
    """The family of one side that did better in model selection, i.e. on other seeds than those of the table."""
    return max(of, key=lambda f: level["families"][f]["selection"])


def bootstrap(diffs: list[np.ndarray], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        out.append(np.mean([rng.choice(diffs[i], len(diffs[i])).mean() for i in rng.integers(0, len(diffs), len(diffs))]))
    return tuple(float(x) for x in np.percentile(out, [2.5, 97.5]))


def summarise(levels: list[dict], solved_at: float = 0.9) -> dict:
    rows = []
    for L in levels:
        nc, orc = better(L, NO_COMM), better(L, s5.COMM)
        row = {"level": L["level"], "control": cs.is_independent_control(L["level"]), "strong_no_comm": nc, "oracle": orc}
        for m in MECHS:
            j = {f: float(wins(L, f, m).mean()) for f in s5.FAMILIES}
            row[m] = {**j, "best_oracle": j[orc], "cut": float(wins(L, orc + " cut", m).mean()), "strong": j[nc], "delta": j[orc] - j[nc],
                      "msgs": float(np.mean([e["msgs"] for e in L["families"][orc]["episodes"][m]]))}
        rows.append(row)
    summary = {}
    for m in MECHS:
        for name, pick in (("cooperative", lambda r: not r["control"]), ("controls", lambda r: r["control"]),
                           ("cooperative, solved", lambda r: not r["control"] and r[m]["best_oracle"] >= solved_at)):
            sel = [(r, L) for r, L in zip(rows, levels) if pick(r)]
            if not sel:
                continue
            d = [wins(L, r["oracle"], m) - wins(L, r["strong_no_comm"], m) for r, L in sel]
            summary[f"{m} | {name}"] = {
                "levels": len(sel), "oracle": float(np.mean([r[m]["best_oracle"] for r, _ in sel])),
                "strong_no_comm": float(np.mean([r[m]["strong"] for r, _ in sel])), "delta": float(np.mean([x.mean() for x in d])),
                "ci95": bootstrap(d), "cut": float(np.mean([r[m]["cut"] for r, _ in sel])),
                "msgs": float(np.mean([r[m]["msgs"] for r, _ in sel]))}
    solved = [r["level"] for r in rows if r["none"]["best_oracle"] >= solved_at]
    co = lambda m: summary[f"{m} | cooperative"]["delta"]  # noqa: E731
    gates = {
        "teacher wins >= 90% on every training level (nominal)": len(solved) == len(dp.TRAIN_LEVELS),
        "teacher mean win rate >= 90% (nominal)": float(np.mean([r["none"]["best_oracle"] for r in rows])) >= 0.9
        and len(rows) == len(dp.TRAIN_LEVELS),
        "levels 1-8 all won": all(lv in solved for lv in CORE),
        "Delta J_oracle >= +25% mech1": co("mech1") >= 0.25, "Delta J_oracle >= +25% mech2": co("mech2") >= 0.25,
    }
    return {"rows": rows, "summary": summary, "solved_nominal": solved, "gates": gates}


def markdown(rep: dict) -> str:
    o = ["# Stage 0.5: teachers and Delta J_oracle", "", "J = win rate (held-out seeds). See tools/stage05_bench.py for definitions.",
         "", "| gate (ARCHITECTURE_V3 §7) | result |", "|---|---|"]
    o += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in rep["gates"].items()]
    o += ["", "| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle, messages cut | msgs/ep |", "|---|--:|--:|--:|--:|---|--:|--:|"]
    for k, s in rep["summary"].items():
        o.append(f"| {k.replace(' | ', ' · ')} | {s['levels']} | {s['oracle']:.3f} | {s['strong_no_comm']:.3f} | {s['delta']:+.3f} | "
                 f"[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] | {s['cut']:.3f} | {s['msgs']:.1f} |")
    o += ["", "Per level: oracle MLP / oracle GRU / no-comm MLP / no-comm GRU / best oracle with messages cut; * = chosen for its side in model selection.", "",
          "| level | nominal | mech1 | mech2 | ΔJ mech1 | ΔJ mech2 |", "|--:|---|---|---|--:|--:|"]
    for r in rep["rows"]:
        cell = lambda m: " / ".join([f"{r[m][f]:.2f}{'*' if f in (r['oracle'], r['strong_no_comm']) else ''}"  # noqa: E731
                                     for f in ("oracle_comm", "oracle_comm_gru", "no_comm_mlp", "no_comm_gru")] + [f"{r[m]['cut']:.2f}"])
        o.append(f"| {r['level']}{' (control)' if r['control'] else ''} | {cell('none')} | {cell('mech1')} | {cell('mech2')} | "
                 f"{r['mech1']['delta']:+.2f} | {r['mech2']['delta']:+.2f} |")
    return "\n".join(o) + "\n"


async def run_all(levels: list[int], teachers: Path, jobs: int) -> list[dict]:
    sem = asyncio.Semaphore(jobs)

    async def one(lv: int) -> dict:
        async with sem:
            return await run_level(lv, teachers)
    return list(await asyncio.gather(*[one(lv) for lv in levels]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", type=Path, default=s5.ROOT / "checkpoints" / "stage05_r2")
    ap.add_argument("--out", type=Path, default=s5.ROOT / "experiments" / "stage05")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    have = [lv for lv in dp.TRAIN_LEVELS if all((a.teachers / f / f"level_{lv:02d}.pt").exists() for f in s5.FAMILIES)]
    missing = sorted(set(dp.TRAIN_LEVELS) - set(have))
    if missing:
        print(f"WARNING: levels without all four teachers are left out: {missing}")
    levels = asyncio.run(run_all(have, a.teachers, a.jobs))
    rep = summarise(levels)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "episodes.json").write_text(json.dumps(levels, separators=(",", ":")))
    (a.out / "oracle_delta.json").write_text(json.dumps(rep, indent=1))
    (a.out / "oracle_delta.md").write_text(markdown(rep))
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
