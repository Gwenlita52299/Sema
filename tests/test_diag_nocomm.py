"""The diagnosis switch of batch_rollout.js (branch claude/stage05-diagnose-nocomm): off it changes nothing, on it only changes what is told."""
from __future__ import annotations

import asyncio
import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import diag_nocomm as dn  # noqa: E402
import stage05_train as s5  # noqa: E402

FROZEN = "340cb646652affa9c675855856e126f348ba4ce0"          # the kernel of the selection run
BEFORE_TRIAL = "bca582fd526328daa5fdbc6fa7cb14e6eadc90f6"


def test_seeds_are_nobody_elses():
    lo, hi = dn.SEED0, dn.SEED0 + 1000
    assert 1_299_000_000 <= lo and hi <= 1_300_000_000


def test_switch_only_adds_lines():
    # up to the kernel before the REPORT trial; that this one is the same with the trial off is tested in test_report_trial.py, game by game
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", FROZEN, BEFORE_TRIAL, "--", "tools/recorder/batch_rollout.js"], capture_output=True, text=True).stdout
    gone = [x for x in diff.splitlines() if x.startswith("-") and not x.startswith("---")]
    assert len(gone) == 2, gone                                # the two reads of a trigger's state, now through one variable


def test_off_is_the_frozen_kernel_and_flip_is_the_other_branch():
    async def run():
        async with s5.LevelEnv(15, points=1) as env:
            cas = dn.Case(env, "mech2", 2)
            await cas.measure_poses()
            new = await cas.play(cas.family, cas.sets, obs=True)
            g = s5.select_mech2_flip_group(15)[0]
            flips = {i: "flip" for i in cas.recv[g]}
            idle = [np.zeros((60, 2), int)] * 2
            pair = [s5.lift(c) for c in cas.sets[:2]]                                               # in view from the start
            true = await cas.play(None, pair, actions=idle, obs=True)
            told = await cas.play(None, pair, actions=idle, obs=True, diag=[cas.diag(flips, flips)] * 2)
            page = env.pool.pages[0]
            old = subprocess.run(["git", "-C", str(ROOT), "show", f"{FROZEN}:tools/recorder/batch_rollout.js"], capture_output=True, text=True).stdout
            await page.evaluate(old)
            frozen = await cas.play(cas.family, cas.sets, obs=True)
            return new, frozen, true, told
    new, frozen, true, told = asyncio.run(run())
    for a, b in zip(new, frozen):
        assert a["outcome"] == b["outcome"] and np.array_equal(a["actions"], b["actions"]) and np.array_equal(a["obs"], b["obs"])
    for k in (0, 1):
        assert np.array_equal(told[k]["states"], true[k]["states"])                                 # the game is the same
        assert np.abs(told[k]["obs"][40:] - true[1 - k]["obs"][40:]).max() < 2e-3                   # at rest: what the other branch shows
        assert np.abs(told[k]["obs"][40:] - true[k]["obs"][40:]).max() > .5
