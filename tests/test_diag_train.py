"""The hiding rule in training: what is hidden from whom, and that nothing else changes."""
import asyncio
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import diag_train as dt  # noqa: E402
import stage05_train as s5  # noqa: E402

NONE = {"all": [], "gates": []}
RULE = {"mech1": {"fb": {"all": [2], "gates": []}, "wg": {"all": [0, 3], "gates": []}}, "mech2": {"fb": dict(NONE), "wg": {"all": [], "gates": [0]}}}
SEED = 1_299_501_000


def rows(e, r):
    return e["obs"][:, r, 218:358].reshape(len(e["obs"]), 20, 7)


def test_only_masked_games_change():
    dev = [{"g": 0, "trig": True}, {"g": 0, "trig": False}, {"g": 2, "trig": False}]
    ep, cc = s5.scenario(5, "none", SEED)
    assert dt.with_rule(ep, dev, RULE) is ep and dt.with_rule({"seed": 1}, dev, RULE) == {"seed": 1}
    m1, c1 = s5.scenario(5, "mech1", SEED)
    lifted = dict(m1, conflict=s5.lift(c1).to_js_config())
    assert dt.with_rule(lifted, dev, RULE) is lifted                                   # what `view` plays
    assert dt.with_rule(dict(m1, conflict=s5._clear_js_conflict(m1["conflict"])), dev, RULE)["conflict"].get("diag") is None
    before = copy.deepcopy(m1)
    out = dt.with_rule(m1, dev, RULE)
    assert m1 == before and out["conflict"]["diag"]["show"] == [{"2": "hide"}, {"0": "hide", "1": "hide"}]
    fog, _ = s5.scenario(9, "fog", SEED)
    assert dt.with_rule(fog, dev, RULE)["conflict"]["diag"]["show"] == [{}, {"1": "hide"}]      # the button stays


def test_memory_of_hidden_groups_is_dropped():
    m1, _ = s5.scenario(5, "mech1", SEED)
    dev = [{"g": 0, "trig": True}, {"g": 0, "trig": False}, {"g": 2, "trig": False}]
    mem = lambda: {"on": {"0": 1, "2": 1}, "recv": {"0": 1, "2": 1}, "turns": {"0": [1, 0], "2": [1, 0]}, "was": {"0": [1, 0], "2": [1, 0]}}  # noqa: E731
    out = dt.with_rule(dict(m1, known={"memory": [mem(), mem()]}), dev, RULE)["known"]["memory"]
    assert all(set(p) == {"0"} for p in out[0].values()) and all(set(p) == {"2"} for p in out[1].values())


def test_in_the_game():
    async def go():
        async with s5.LevelEnv(5, points=3) as env:
            acts = np.random.default_rng(0).integers(0, 10, (150, 2)).tolist()
            eps = [dict(s5.paired_scenario(5, "mech1", SEED + i)[0][0], actions=acts) for i in range(3)]
            a = await env.play(None, eps, comm=False, protocol=None)
            b = await env.play(None, [dt.with_rule(e, env.devices, RULE) for e in eps], comm=False, protocol=None)
            fog = s5.scenario(5, "none", SEED)[0]
            st = env.starts[-1]
            cc = s5.cs.build_conflict_scenario(5, "mech1", tau_priv=0, seed=SEED)
            way = {"seed": 1, "from": st["key"], "t0": st["t0"], "maxLen": 5, "conflict": cc.to_js_config(), "known": env.known(len(env.starts) - 1, cc)}
            c = await env.play(None, [dict(dt.with_rule(way, env.devices, RULE), actions=[[0, 0]] * 5)], comm=False, protocol=None)
            return env.devices, a, b, c, fog
    dev, a, b, c, _ = asyncio.run(go())
    seen = 0
    for x, y in zip(a, b):
        assert np.array_equal(x["states"], y["states"])                                # the game itself is the same
        for r, gone in enumerate(({2}, {0, 3})):
            for i, d in enumerate(dev):
                if d["g"] in gone:
                    seen += int(rows(x, r)[:, i].any())
                    assert not rows(y, r)[:, i].any()
                else:
                    assert np.array_equal(rows(x, r)[:, i], rows(y, r)[:, i])
            assert np.array_equal(x["obs"][:, r, :218], y["obs"][:, r, :218])
    assert seen > 0
    for r, gone in enumerate(({2}, {0, 3})):
        assert not any(rows(c[0], r)[:, i].any() for i, d in enumerate(dev) if d["g"] in gone)
