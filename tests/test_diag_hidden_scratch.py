"""The second trial of experiments/stage05/diagnose_hidden_comm (plan2.md): its criteria and its probe."""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_hidden_comm"
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "tools")]
import scratch  # noqa: E402
import scratch_judge as judge  # noqa: E402


def cells(**kw):
    c = dict(comm=80, nocomm=50, comm_B=70, same=75, other=30)
    return [dict(c, **{k: v[i] if isinstance(v, list) else v for k, v in kw.items()}) for i in range(4)]


@pytest.mark.parametrize("kw,text", [
    ({}, "隐藏后通信能补上"),
    ({"comm_B": [70, 70, 70, 0]}, "隐藏后通信能补上"),
    ({"comm_B": [70, 70, 29, 0]}, "分不出"),
    ({"comm": 50, "comm_B": 95}, "分不出"),                          # bets on B: the total does not rise
    ({"other": 70}, "分不出（有增益，但不是靠传递被藏的状态）"),
    ({"comm": 50, "comm_B": 9}, "现有训练办法教不会"),
    ({"comm": 50, "comm_B": [0, 0, 0, 10]}, "分不出")])
def test_verdict(kw, text):
    assert judge.verdict(cells(**kw))["text"] == text


def test_stuck():
    def rows(said_b, listens):
        return [{"theta": t, "win": [True] * 3, "ops": [[50], [50], [50, 60] if listens else [50]], "before": 50, "heard": True,
                 "said": [[20, 1, 3]] if t == "A" or said_b else [[80, 1, 3]]} for t in "AB" * 8]
    assert judge.stuck(rows(True, True), 3)["where"] == "没人说或没有区别"
    assert judge.stuck(rows(False, False), 3)["where"] == "听了不用"
    r = judge.stuck(rows(False, True), 3)
    assert r["where"] == "别处" and r["said"] == {"A": 100, "B": 0} and r["top"] == ((1, 3), 100) and r["moved"] == 100


def test_who_is_blind_and_seeds():
    assert {lv: scratch.hidden_group(lv) for lv in scratch.LEVELS} == {21: (1, 3), 31: (0, 3), 9: (0, 4)}
    from conflict_scenarios import assert_not_holdout
    for lv in scratch.LEVELS:
        assert_not_holdout(lv)
    assert scratch.SEED0 == 1_299_502_000 and scratch.SEED0 + scratch.PAIRS < 1_300_000_000
    assert "teachers_v31" not in str(scratch.OUT)


def test_probe_and_conditions(monkeypatch):
    """With the formal weights: one NEED of the hidden group arrives, and all conditions are played."""
    s5, tr = scratch.s5, scratch.tr
    load, play = tr.br.RolloutPool.load, s5.LevelEnv.play
    tr.install()

    async def go():
        async with s5.LevelEnv(21, points=1) as env:
            st = tr.T / "oracle_comm_gru/level_21"
            actor, temp = scratch.chosen(st)
            return (await scratch.probe_weights(env, 21, s5.at_temperature(actor, temp), temp, pairs=6),
                    await scratch.play_one(env, 21, "oracle_comm_gru", 0, pairs=6, stem_=st))
    try:
        rows, lines = asyncio.run(go())
    finally:
        tr.br.RolloutPool.load, s5.LevelEnv.play = load, play
    assert len(rows) == 12 and np.mean([r["heard"] for r in rows]) > .5
    assert all(r["heard"] == (r["can"] is not None) for r in rows)
    judge.stuck(rows, 3)
    assert {(x["weights"], x["cond"]) for x in lines if x["mech"] == "mech2"} == {("chosen", c) for c in scratch.CONDS} | {("last", "normal")}


def test_listener_that_never_operates_is_unmoved():
    rows = [{"theta": t, "win": [True] * 3, "ops": [[], [], []], "before": 50, "heard": True, "said": []} for t in "AB" * 4]
    assert judge.stuck(rows, 3)["moved"] == 0
