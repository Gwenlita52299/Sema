"""Level 28 with group 4 as the group that is turned round: more seeds of `view`, then the timing of messages. Plan: view_l28_g4/PLAN.md.

  .venv/bin/python tools/diag_l28g4.py train --seed 3 --out DIR
  .venv/bin/python tools/diag_l28g4.py judge --out DIR --file eval.json
  .venv/bin/python tools/diag_l28g4.py after --out DIR --file eval.json --to RESULTS       only if the picked seed is over the line
Only inside this process the choice of the group is replaced; stage05_train.py and conflict_scenarios.py stay as they are.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import numpy as np

import diag_hideable as dh
import diag_message as dm
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train_view as dv
import stage05_train as s5

LEVEL, GROUP, SEEDS, PAIRS, SEED0, SEED_MSG, SEED_HIDE = 28, 4, (3, 4), 128, 1_299_510_000, 1_299_511_000, 1_299_512_000


def use_group() -> None:
    old = s5.cs.select_mech2_flip_group
    s5.cs.select_mech2_flip_group = lambda level, *a, **k: (GROUP,) if int(level) == LEVEL else old(level, *a, **k)
    for m in ("mech2", "open"):
        a, b = (c for _, c in s5.paired_scenario(LEVEL, m, 1))
        assert (a.flip_groups, a.group_phase_overrides, b.flip_groups, b.group_phase_overrides) == ((), {"4": 0}, (4,), {"4": 1})
    assert s5.scenario(LEVEL, "open_B", 1)[1].flip_groups == (GROUP,)


async def judge(d: Path) -> dict:
    runs = []
    for s in SEEDS:
        j = json.loads(dv.weights(d, LEVEL, s).with_suffix(".json").read_text())
        runs.append({"seed": s, "confirm": j["chosen"]["confirm"], "steps": j["chosen"]["steps"], "temp": j["chosen"]["temp"]})
    out = {"level": LEVEL, "group": GROUP, "seed0": SEED0, "pairs": PAIRS, "picked": s5.pick_view(runs)["seed"], "runs": runs, "result": {}}
    async with s5.LevelEnv(LEVEL, points=1) as env:
        for s in dv.OLD_SEEDS + SEEDS:
            res, w = {}, de.weights(dv.weights(d, LEVEL, s))
            for m in ("none", "mech2"):
                S = [s5.lift(c) for _, c in s5.eval_set(LEVEL, m, PAIRS * (1 + (m == "mech2")), SEED0)]
                for c, e in zip(S, await de.games(env, w, S, None)):
                    res.setdefault(m if m == "none" else c.phase_theta, []).append(e["outcome"] == "success")
            out["result"][str(s)] = {k: float(np.mean(v)) for k, v in res.items()}
    r = out["result"][str(out["picked"])]
    out["over_the_line"] = min(r["A"], r["B"]) >= .90
    return out


async def after(d: Path, picked: int, to: Path) -> None:
    rules = json.loads((de.D / "rule.json").read_text())["levels"]
    with tempfile.TemporaryDirectory() as t:                 # teachers_v31 as it is, but for `view` of this level
        t = Path(t)
        for p in dn.TEACHERS.iterdir():
            if p.name != s5.VIEW:
                (t / p.name).symlink_to(p.resolve())
        (t / s5.VIEW).mkdir()
        for p in (dn.TEACHERS / s5.VIEW).iterdir():
            if not p.name.startswith(f"level_{LEVEL}."):
                (t / s5.VIEW / p.name).symlink_to(p.resolve())
        for p in dv.weights(d, LEVEL, picked).parent.glob(f"level_{LEVEL}.*"):
            (t / s5.VIEW / p.name).symlink_to(p.resolve())
        dn.TEACHERS = t
        dh.SEED0 = SEED_HIDE
        for x in ("message", "hideable"):
            (to / x).mkdir(parents=True, exist_ok=True)
        name = f"mech2:{LEVEL}:{GROUP}"
        await asyncio.gather(dm.unit(name, rules, to / "message", SEED_MSG), dh.unit(name, rules, to / "hideable"))


def timing(f: Path) -> dict:
    """The two ways to speak, over the pairs that `view` wins and in which the operations differ"""
    R, out = json.loads(f.read_text())["rows"]["view"], {}
    P = [(R[k], R[k + 1]) for k in range(0, len(R), 2)]
    P = [(p if p[0].get("extra") else p[::-1]) for p in P if all(r["won"] for r in p) and any(r.get("extra") for r in p)]
    ok = lambda r, key, dec, lag: r[key] is not None and r[key] + lag <= dec  # noqa: E731
    out["pairs"], out["extra_in"] = len(P), {b: sum(x["branch"] == b for x, _ in P) for b in "AB"}
    for lag in (1, 10):
        rep = [(ok(x, "t_see", x["dec"], lag), ok(y, "t_see", x["dec"], lag)) for x, y in P]
        out[f"lag_{lag}"] = {"sees_where_needed": float(np.mean([a for a, _ in rep])), "sees_in_the_other": float(np.mean([b for _, b in rep])),
                             "need": float(np.mean([ok(x, "t_need", x["dec"], lag) for x, _ in P])),
                             "report_both": float(np.mean([a and b for a, b in rep])), "report_one": float(np.mean([a != b for a, b in rep])),
                             "report_none": float(np.mean([not (a or b) for a, b in rep]))} if P else None
    q = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])] if v else None  # noqa: E731
    out["decided"], out["seen_where_needed"], out["seen_in_the_other"] = q([x["dec"] for x, _ in P]), q([x["t_see"] for x, _ in P if x["t_see"] is not None]), q([y["t_see"] for _, y in P if y["t_see"] is not None])
    return out


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("train", "judge", "after"))
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--to", type=Path)
    ap.add_argument("--steps", type=float, default=5e5)
    a = ap.parse_args()
    use_group()
    if a.what == "judge":
        a.file.write_text(json.dumps(await judge(a.out), indent=1))
    elif a.what == "after":
        j = json.loads(a.file.read_text())
        assert j["over_the_line"], "the picked seed is not over the line: stop here"
        await after(a.out, j["picked"], a.to)
        (a.to / "timing.json").write_text(json.dumps(timing(a.to / "message" / f"mech2_{LEVEL}_{GROUP}.json"), indent=1))
    else:
        assert a.seed is not None and "teachers_v31" not in str(a.out.resolve())
        s5.cs.assert_not_holdout(LEVEL)
        out = a.out / f"s{a.seed}"
        done = out / s5.VIEW / f"level_{LEVEL:02d}.done"
        if done.exists():
            return
        res = await s5.train_view(LEVEL, s5.VIEW, out, max_steps=a.steps, seed=a.seed, batch=4000, rounds=18,
                                  init=dv.ROOT / f"experiments/stage05/teachers/skill/level_{LEVEL:02d}.raw.pt", log=lambda s: print(s, flush=True))
        done.write_text(json.dumps(res))


if __name__ == "__main__":
    asyncio.run(main())
