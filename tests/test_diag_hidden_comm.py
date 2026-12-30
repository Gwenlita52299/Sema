"""The trial of experiments/stage05/diagnose_hidden_comm: its kernel patch, its start, its replays and its criteria."""
import asyncio
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/stage05/diagnose_hidden_comm"
sys.path.insert(0, str(ROOT / "tools"))


def load(name):
    spec = importlib.util.spec_from_file_location(f"hidden_comm_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t, judge = load("trial"), load("judge")
s5 = t.s5
RULES = json.loads((t.RETRAIN / "rule.json").read_text())["levels"]
FORMAL = t.T / "no_comm_gru"


@pytest.fixture
def bases(tmp_path, monkeypatch):
    """The formal no_comm_gru stands in for the weights of the hiding-rule retraining."""
    for lv in t.UNITS:
        for s in t.SEEDS:
            t_ = tmp_path / f"s{s}/no_comm_gru"
            t_.mkdir(parents=True, exist_ok=True)
            (t_ / f"level_{lv:02d}.last.pt").symlink_to(FORMAL / f"level_{lv:02d}.last.pt")
    monkeypatch.setattr(t, "BASES", tmp_path)


def test_pinned_files_and_seeds():
    t.verify_inputs()
    from conflict_scenarios import assert_not_holdout
    for lv in t.UNITS:
        assert_not_holdout(lv)
    assert t.SEED0 + t.PAIRS < 10_000_000 and t.CHECK_SEED0 + 1000 < t.SEED0
    assert len(t.jobs()) == 16 and "teachers_v31" not in str(t.OUT)


def test_start_adds_only_silent_messages(bases):
    n, c = (s5.Learner(t.ARMS[a], 0) for a in "NC")
    t.warm_start(n, "N", 5, 1), t.warm_start(c, "C", 5, 1)
    x = torch.randn(3, 7, t.br.OBS_DIM_V2)
    y = x.clone()
    y[..., t.QUEUE] = 0
    (a, _, _), (b, m, _) = n.actor(y), c.actor(x)
    assert torch.equal(a, b) and torch.equal(m[0, 0], torch.tensor([2., 0, 0, 0, 0, 0]))
    v = torch.randn(4, c.V[0].weight.shape[1])
    u = v.clone()
    u[:, s5.CRITIC_TQ_SLICE] += 1
    assert torch.equal(c.V(v), c.V(u))


def test_patch_changes_nothing_unless_a_group_is_hidden():
    async def go():
        ln = s5.Learner("oracle_comm_gru", 3)
        w = s5.at_temperature(s5.merged(ln.actor, ln.k, ln.c), 1.0)
        eps = [e for m in ("none", "mech1", "mech2") for e, _ in s5.eval_set(16, m, 4, t.CHECK_SEED0)]
        async with s5.LevelEnv(16, points=1) as env:
            a = await env.play(w, eps, comm=True)
            await env.pool.pages[0].evaluate(t.patched_kernel())
            return a, await env.play(w, eps, comm=True)
    a, b = asyncio.run(go())
    assert sum(len(e["messages"]) for e in a) > 0
    for x, y in zip(a, b):
        assert x["messages"] == y["messages"] and all(np.array_equal(x[k], y[k]) for k in ("actions", "obs", "commActions", "commMask"))


def test_what_may_be_said_does_not_tell_the_hidden_state():
    d = json.loads((HERE / "legal_leak.json").read_text())
    assert all(v["differ"] == 0 for k, v in d.items() if k.endswith("patched"))
    assert d["L5 mech1 pinned"]["differ"] > 0                                    # the reason for the patch


def test_speech_of_the_next_seed():
    js = lambda b: {"phase_theta": "AB"[b], "private_delay_fb": 0, "private_delay_wg": 0}  # noqa: E731
    said = {(t.SEED0 + k, b): np.full((3, 2), 1 + 2 * k + b, np.uint8) for k in (0, 1) for b in (0, 1)}
    eps = [{"seed": t.SEED0 + k, "conflict": js(b)} for k in (0, 1) for b in (0, 1)]
    same, other = (t.with_speech(eps, said, o, 5, 2) for o in (False, True))
    assert [e["commActions"][0][0] for e in same] == [3, 4, 1, 2] and [e["commActions"][0][0] for e in other] == [4, 3, 2, 1]
    assert all(len(e["commActions"]) == 5 and e["commActions"][4] == [0, 0] for e in same)
    assert t.branch({"phase_theta": "A", "private_delay_fb": 0, "private_delay_wg": 80}) == 1


def test_check_passes_on_other_weights(bases):
    assert asyncio.run(t.check((9,), (1,), 4)) == 0


def test_criteria(tmp_path, capsys, monkeypatch):
    assert judge.stays_low([70, 60, 50, 10]) == "仍 ≤70%" and judge.stays_low([70.3, 0, 0, 0]) == "超过 70%"
    up = {"mech1": [20, 20], "mech2": [5]}
    assert judge.gain([20, 20, 5], up) == "成立" and judge.gain([40, 40, -5], {"mech1": [40, 40], "mech2": [-5]}) == "分不出"
    assert judge.gain([4, 4, 4], up) == "不成立" and judge.used([12] * 4) == "成立" and judge.used([2] * 4) == "不成立" and judge.used([6] * 4) == "分不出"
    rows = []
    for arm, p in (("base", 0), ("N", 1), ("C", 3)):
        for w in ("last", "chosen"):
            for c in ["normal"] + (["muted", "shuffled", "speech_same", "speech_other"] if arm == "C" and w == "last" else []):
                for m in ("none", "mech1"):
                    q = 4 if m == "none" else {"normal": p, "speech_same": 3}.get(c, 0)
                    rows += [{"arm": arm, "level": 5, "train_seed": s, "weights": w, "cond": c, "mech": m, "seed": k, "win": k < q} for s in (1, 2) for k in range(4)]
    f = tmp_path / "g.gz"
    f.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    monkeypatch.setattr(sys, "argv", ["judge.py", str(f)])
    judge.main()
    out = capsys.readouterr().out
    assert "| I L5 | 1 | 0.0 | 25.0 | 25.0 | 75.0 | 75.0 | 100.0 | 100.0 | 100.0 |" in out and "| 2a 加信道有增益 | 成立 | 平均 +50.0" in out and "**无干扰要单列的：** 无。" in out
