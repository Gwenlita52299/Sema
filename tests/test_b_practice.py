"""Starts on the way with theta=B for the families (stage05_train.train(..., b_practice=FILE), tools/b_practice.py). Written for the trial at
level 15 (77f54fc of claude/stage05-diagnose-hidden-comm), whose games are tests/data/b_practice_level_15.json. Off by default."""
from __future__ import annotations

import asyncio
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402

FILE = ROOT / "tests/data/b_practice_level_15.json"
LEVEL, GROUP, ROLES = 15, 2, ("fb", "wg")
TURN_AGAIN_JS = """([key, group]) => { window.__semaSnapshot.load(key); const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState();
  window.__semaInvertGroups(s, [group]); window.__semaInvertGroups(s, [group]);
  window.__semaSnapshot.save(key + "_turned"); window.__semaSnapshot.load("level_start"); return key + "_turned"; }"""


def with_env(f, file=FILE, **kw):
    async def go():
        async with s5.LevelEnv(LEVEL, gamma=0.9995, **kw) as env:
            await env.add_b_practice(file)
            return await f(env)
    return asyncio.run(go())


def test_off_by_default():
    assert inspect.signature(s5.train).parameters["b_practice"].default is None and s5.practice_of(None, 0) is None


def test_the_file_and_the_starts():
    d = json.loads(FILE.read_text())
    assert d["flip_groups"] == [GROUP] and len(d["games"]) == 8 and all(970_000 <= g["seed"] < 970_032 for g in d["games"])

    async def f(env):
        assert abs(len(env.b_starts) - len(env.starts)) <= 4 and len({st["key"] for st in env.b_starts}) == len(env.b_starts)
        for st in env.b_starts:
            assert st["cc"].phase_theta == st["fog"].phase_theta == "B" and st["fog"].fog_enabled and not st["cc"].fog_enabled and st["left"] >= 4
        rest, ends = [], []
        for st in env.b_starts[::9]:                       # the rest of the game from the snapshot: the same way to the same win, so the gate is turned round once
            i = int(st["key"][1:].split("_")[0])
            rest.append({"seed": 0, "from": st["key"], "t0": st["t0"], "actions": d["games"][i]["actions"][st["t0"]:],
                         "conflict": s5._no_double_flip_js_conflict(st["cc"])})
            ends.append(st["left"])
        for ep, left in zip(await env.play(None, rest, comm=False, protocol=None), ends):
            assert (ep["outcome"], ep["steps"]) == ("success", left)
    with_env(f)


def test_nothing_hidden_gets_in():
    """With the gate in the other state from the first step on, whoever is not told about it sees and remembers the same; the other one does not."""
    b = ROLES.index(cs.operator_of(LEVEL, GROUP))

    async def f(env):
        page, eps = env.pool.pages[0], []
        for st in env.b_starts:
            assert st["fog"].hides(ROLES[b], GROUP, False) and str(GROUP) not in {str(g) for g in st["memory"][b]["recv"]}
            e = {"seed": 1, "from": st["key"], "t0": st["t0"], "maxLen": 1, "conflict": s5._no_double_flip_js_conflict(st["fog"]),
                 "known": {"memory": st["memory"]}}
            # The snapshot is turned round already: once more only counts from the next press on, twice more shows at once (__semaInvertGroups).
            twice = await page.evaluate(TURN_AGAIN_JS, [st["key"], GROUP])
            eps += [e, dict(e, **{"from": twice})]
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
            assert js["fog_enabled"] == masked and bool(js["hidden"]) == masked
            assert e["known"] == ({"memory": st["memory"]} if masked else {})
            assert "actions" not in e and st["t0"] <= e["t0"] < env.H
            seen[masked] += e["maxLen"] == s5.SHORT
        assert all(.7 < n / 200 < .9 for n in seen.values())
        assert env.b_practice(rng, 5, True, 40, s5.SHORT)[0]["maxLen"] == s5.SHORT
    with_env(f)


def test_other_games_and_no_games_are_refused(tmp_path):
    def go(change):
        d = json.loads(FILE.read_text())
        change(d)
        (tmp_path / "x.json").write_text(json.dumps(d))
        with_env(lambda env: asyncio.sleep(0), tmp_path / "x.json", points=1)
    with pytest.raises(ValueError, match="other games"):
        go(lambda d: d.update(flip_groups=[0]))
    with pytest.raises(RuntimeError, match="no longer wins"):
        go(lambda d: d["games"][0].update(actions=d["games"][0]["actions"][:-20]))
    with pytest.raises(ValueError, match="no start on the way"):
        go(lambda d: d.update(games=[]))
    with pytest.raises(ValueError, match="for the families"):
        asyncio.run(s5.train(LEVEL, s5.VIEW, tmp_path, max_steps=1, seed=0, batch=100, b_practice=FILE))
