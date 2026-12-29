"""The comparison of rules for the played action changes neither the label nor the default."""
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import compare_action_rules as car  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402

PROBS = [0.0, 0.5, 0.3, 0.12, 0.08, 0, 0, 0, 0, 0]


def test_what_each_rule_may_play():
    p = car.allowed("temperature", PROBS, 0.5)             # squares, over their sum
    assert p[1] == pytest.approx(0.25 / 0.3608) and p[0] == 0 and sum(p) == pytest.approx(1)
    q = car.allowed("floor", PROBS, 0.5)                   # 0.0144 and 0.0064 of 0.3608 are below the floor
    assert [i for i, x in enumerate(q) if x] == [1, 2] and sum(q) == pytest.approx(1)
    assert car.allowed("floor", [0.1] * 10, 1.0) == pytest.approx([0.1] * 10)
    assert car.allowed("temperature", PROBS, 0.0)[1] == 1  # a teacher selected without drawing


def test_the_label_is_the_best_action_under_every_rule():
    kw = {"delta_safe": 0.25, "temperature": 0.6}
    for rule, may in (("temperature", {1, 2, 3, 4}), ("advantage", {1}), ("floor", {1, 2})):
        car.PLAYING.rule, car.PLAYING.temperature = rule, 0.5
        got = [car.select(PROBS, None, rng=random.Random(i), **kw) for i in range(400)]
        assert {g[1] for g in got} == {1} and set(Counter(g[0] for g in got)) == may and all(set(g[2]) == may for g in got)
    car.PLAYING.rule = "advantage"
    assert car.select(PROBS, None, rng=random.Random(3), **kw) == gtd.select_safe_action(PROBS, None, rng=random.Random(3), **kw)
    assert gtd.select_safe_action is car.NOW               # importing the tool changes nothing


def test_the_report_compares_the_same_episodes():
    row = lambda rule, n, outcome: {"level": 2, "family": "oracle_comm", "mechanism": "mech1", "rule": rule, "n": n, "outcome": outcome,  # noqa: E731
                                    "steps": 10, "softlock": False, "other_action": 1, "waiting": 2, "fallback": 0, "cells": 3, "tiles": [["fb", n, 1]],
                                    "NEED said": 2, "NEED labelled": 1, "READY said": 0, "READY labelled": 0}
    rows = [row("advantage", 0, "timeout"), row("advantage", 1, "success"), row("temperature", 0, "success"), row("temperature", 1, "death")]
    r = car.report(rows)["L2 oracle_comm mech1"]
    t = r["temperature"]
    assert (t["win"], t["death"], t["episodes_per_win"], t["only_this_rule_won"], t["only_advantage_won"]) == (0.5, 0.5, 2.0, 1, 1)
    assert (t["tiles_all"], t["tiles_of_wins"], t["NEED_can_be_label"], t["READY_can_be_label"], t["waiting"]) == (2, 1, 0.5, None, 0.2)
    assert r["advantage"]["only_this_rule_won"] == 0 and "floor" not in r
    lo, hi = t["win_95"]
    assert 0.09 < lo < 0.1 and 0.9 < hi < 0.91


def test_the_seeds_are_for_diagnosis_only():
    seeds = {car.episode_seed(lv, m, n, s) for lv in cs.TRAIN_LEVELS for m in car.MECHANISMS for n in (0, 31, 999) for s in (0, 9)}
    assert len(seeds) == len(cs.TRAIN_LEVELS) * 2 * 3 * 2 and 7_000_000 <= min(seeds) and max(seeds) < 8_000_000 < 1_300_000_000
