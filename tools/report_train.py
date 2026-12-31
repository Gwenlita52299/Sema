"""TRIAL (diagnosis branch only): trains one run of the 5-level trial, under the hiding rule; the two families with a channel also have REPORT.

  .venv/bin/python tools/report_train.py --level 17 --family no_comm_gru --seed 1 --out DIR [--steps 8e5]

Without a channel nothing of report_trial.install() is loaded: the run is that of diag_train.py, with the group of the trial turned round.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import report_trial as rt

COMM, SILENT = ("oracle_comm", "oracle_comm_gru"), ("no_comm_mlp", "no_comm_gru")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, choices=sorted(rt.TRIAL), required=True)
    ap.add_argument("--family", choices=COMM + SILENT, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=float, default=8e5)
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--b-practice", type=Path, help="starts on the way with theta=B for half of them, see tools/b_practice.py; default: none")
    a = ap.parse_args()
    assert "teachers_v31" not in str(a.out.resolve())
    out = a.out / f"s{a.seed}"
    done = out / a.family / f"level_{a.level:02d}.done"
    if done.exists():
        return
    if a.family in COMM:
        rt.install()
    import diag_train as dt
    s5 = dt.s5
    s5.cs.assert_not_holdout(a.level)
    rt.use_groups()
    dt.install({str(a.level): rt.rule_of(a.level)})
    with tempfile.TemporaryDirectory() as tmp:
        init = dt.VIEWS / f"level_{a.level:02d}.raw.pt"
        if a.family in COMM:
            rt.pad_state(init, Path(tmp) / init.name)
            init = Path(tmp) / init.name
        res = asyncio.run(s5.train(a.level, a.family, out, max_steps=a.steps, seed=a.seed, batch=4000, rounds=a.rounds, init=init, b_practice=a.b_practice,
                                   log=lambda s: print(s, flush=True)))
    done.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
