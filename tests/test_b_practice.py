"""Starts on the way with theta=B for the families (stage05_train.train(..., b_practice=FILE), tools/b_practice.py)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import diag_train as dt  # noqa: E402
import report_trial as rt  # noqa: E402
import stage05_train as s5  # noqa: E402

FILE = ROOT / "experiments/stage05/diagnose_hidden_comm/b_practice/level_15.json"
LEVEL, GROUP = 15, rt.TRIAL[15]


@pytest.fixture(autouse=True)
def groups(monkeypatch):
    monkeypatch.setattr(s5.cs, "select_mech2_flip_group", s5.cs.select_mech2_flip_group)
    monkeypatch.setattr(s5.LevelEnv, "play", s5.LevelEnv.play)
    rt.use_groups()
    dt.install({str(LEVEL): rt.rule_of(LEVEL)})


def with_env(f):
    async def go():
        async with s5.LevelEnv(LEVEL, gamma=0.9995) as env:
            await env.add_b_practice(FILE)
            return await f(env)
    return asyncio.run(go())


def test_the_file_and_the_starts():
    d = json.loads(FILE.read_text())
    assert d["flip_groups"] == [GROUP] and len(d["games"]) == 8 and all(970_000 <= g["seed"] < 970_032 for g in d["games"])

    async def f(env):
        n = len(env.starts)
        assert abs(len(env.b_starts) - n) <= 4 and len({st["key"] for st in env.b_starts}) == len(env.b_starts)
        for st in env.b_starts:
            assert st["cc"].phase_theta == st["fog"].phase_theta == "B" and st["fog"].fog_enabled and not st["cc"].fog_enabled and st["left"] >= 4
        rest, ends = [], []
        by = {i: g["actions"] for i, g in enumerate(d["games"])}
        for st in env.b_starts[::9]:                       # the rest of the game from the snapshot: the same way to the same win, so the gate is turned round once
            i = int(st["key"][1:].split("_")[0])
            rest.append({"seed": 0, "from": st["key"], "t0": st["t0"], "actions": by[i][st["t0"]:], "conflict": s5._no_double_flip_js_conflict(st["cc"])})
            ends.append(st["left"])
        for ep, left in zip(await env.play(None, rest, comm=False, protocol=None), ends):
            assert (ep["outcome"], ep["steps"]) == ("success", left)
    with_env(f)


def test_nothing_hidden_gets_in():
    """With the gate in the other state from the first step on, whoever is not told about it sees and remembers the same; the other one does not."""
    rule = rt.rule_of(LEVEL)["mech2"]
    blind = [r for r in dt.ROLES if GROUP in rule[r]["gates"]]
    assert len(blind) == 1
    b = dt.ROLES.index(blind[0])

    async def f(env):
        eps = []
        for k, st in enumerate(env.b_starts):
            mem = st["memory"]
            assert str(GROUP) not in mem[b]["recv"] and str(GROUP) not in {str(g) for g in mem[b]["recv"]}
            e = {"seed": 1, "from": st["key"], "t0": st["t0"], "maxLen": 1, "conflict": s5._no_double_flip_js_conflict(st["fog"]), "known": {"memory": mem}}
            e = dt.with_rule(e, env.devices, rt.rule_of(LEVEL))
            assert "hide" in e["conflict"]["diag"]["show"][b].values() and set(e["known"]) == {"memory"}
            # The gate is turned round already: once more only counts from its next press on, twice more shows at once (__semaInvertGroups).
            turned = dict(e, conflict=dict(e["conflict"], flip_groups=[GROUP], diag=dict(e["conflict"]["diag"], flip_at=st["t0"], flip_groups=[GROUP])))
            eps += [e, turned]
        out = await env.play(None, eps, comm=False, protocol=None)
        differs = 0
        for one, two in zip(out[::2], out[1::2]):
            assert np.array_equal(one["obs"][0, b], two["obs"][0, b])
            differs += not np.array_equal(one["obs"][0, 1 - b], two["obs"][0, 1 - b])
        assert differs >= 10                               # the test can see a difference where there is one
    with_env(f)


def test_what_is_played():
    async def f(env):
        rng, seen = np.random.default_rng(0), {True: 0, False: 0}
        for k in range(400):
            masked = bool(k % 2)
            e, st, cc = env.b_practice(rng, 5, masked, 80, None)
            js = e["conflict"]
            assert js["flip_groups"] == [] and not js["group_phase_overrides"] and cc.phase_theta == "B" and list(cc.flip_groups) == [GROUP]
            assert js["fog_enabled"] == masked and (e["known"] == {"memory": st["memory"]} if masked else e["known"] == {})
            assert "actions" not in e and "heard" not in e["known"] and st["t0"] <= e["t0"] < env.H
            seen[masked] += e["maxLen"] == s5.SHORT
        assert all(.7 < n / 200 < .9 for n in seen.values())
        e, _, _ = env.b_practice(rng, 5, True, 40, s5.SHORT)
        assert e["maxLen"] == s5.SHORT
    with_env(f)


def test_other_games_are_refused(tmp_path):
    async def go(change):
        d = json.loads(FILE.read_text())
        change(d)
        (tmp_path / "x.json").write_text(json.dumps(d))
        async with s5.LevelEnv(LEVEL, points=1) as env:
            await env.add_b_practice(tmp_path / "x.json")
    with pytest.raises(ValueError):
        asyncio.run(go(lambda d: d.update(flip_groups=[0])))
    with pytest.raises(RuntimeError):
        asyncio.run(go(lambda d: d["games"][0].update(actions=d["games"][0]["actions"][:-20])))
    with pytest.raises(ValueError):
        asyncio.run(s5.train(LEVEL, s5.VIEW, tmp_path, max_steps=1, seed=0, batch=100, b_practice=FILE))


def test_the_verdict():
    sys.path.insert(0, str(FILE.parent))
    from evaluate import verdict
    assert verdict([60, 60], [30, 30], [70, 0]) == "有用"
    assert verdict([60, 59], [30, 30], [70, 0]) == verdict([60, 60], [30, 29], [0, 0]) == verdict([60, 60], [30, 30], [71, 0]) == "分不清"
    assert verdict([45, 45], [0, 9.9], [90, 90]) == "没用" and verdict([45, 45], [0, 10], [0, 0]) == "分不清"
