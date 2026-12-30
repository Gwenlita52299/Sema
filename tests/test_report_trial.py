"""TRIAL: the REPORT message (tools/report_trial.py, cfg.report of batch_rollout.js)."""
from __future__ import annotations

import asyncio
import inspect
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import diag_nocomm as dn  # noqa: E402
import diag_train as dt  # noqa: E402
import report_check as rc  # noqa: E402
import report_trial as rt  # noqa: E402
import stage05_train as s5  # noqa: E402

SEED, sv = 1_299_515_000, s5.sv
KERNEL = (ROOT / "tools/recorder/batch_rollout.js").read_text()


@pytest.fixture(autouse=True)
def groups(monkeypatch):
    monkeypatch.setattr(s5.cs, "select_mech2_flip_group", s5.cs.select_mech2_flip_group)      # put back after each test
    rt.use_groups()


def test_only_the_trial_groups_are_chosen():
    assert {lv: s5.select_mech2_flip_group(lv) for lv in (9, *rt.TRIAL)} == {9: (4,), **{lv: (g,) for lv, g in rt.TRIAL.items()}}
    for lv, g in rt.TRIAL.items():
        m = rt.rule_of(lv)["mech2"]
        assert sorted(m[r]["gates"] for r in m) == [[], [g]] and not m["fb"]["all"] and not m["wg"]["all"]
        assert len(sv.level_of(lv).groups) <= rt.SLOTS
    assert max(len(sv.level_of(lv).groups) for lv in s5.br.se.TRAIN_LEVELS) <= rt.SLOTS


def test_the_choice_knows_nothing_of_the_branch():
    """The function in the kernel is given and reads nothing that says what is turned round, or what the other one is not told."""
    body = KERNEL[KERNEL.index("function reportable("):KERNEL.index("function withReport(")]
    assert not re.search(r"flip|overrid|phase|theta|1 - role|pers1|pers2|open_tasks|\bdoor", body)
    assert body.count("conflict") == 2                     # the argument, and hiddenFrom(conflict, role, i) for the speaker itself


def test_order_of_choice():
    gates = [(3, (100, 0), 1), (1, (50, 0), 0), (2, (50, 0), 1), (5, (300, 0), 1)]
    c = lambda said, step=50, **k: rt.choice(gates, (0, 0), said, step, **k)  # noqa: E731
    assert c({}) == (1, 0)                                                     # nearest, then the smaller number; 5 is out of sight
    assert c({}, hidden=[1]) == (2, 1)
    assert c({1: (0, 49)}) == (2, 1) and c({1: (0, 20), 2: (1, 20)}) == (3, 1)  # what was not said yet comes first
    assert c({1: (0, 20), 2: (1, 20), 3: (1, 20)}) == (1, 0)                   # all said: the nearest again
    assert c({1: (0, 20), 2: (0, 49), 3: (1, 20)}) == (2, 1)                   # a new state at once
    assert c({1: (0, 41), 2: (1, 41), 3: (1, 41)}) is None and c({1: (0, 40), 2: (1, 41), 3: (1, 41)}) == (1, 0)


def play_random(level, mech, pairs, comm, only=None):
    """The same random key presses in both games of a pair, under the rule, with messages; and once more without masks: the truth."""
    async def go():
        async with s5.LevelEnv(level, points=1) as env:
            rng, confs, acts, says = np.random.default_rng(level), [c for _, c in s5.eval_set(level, mech, 2 * pairs, SEED)], [], []
            view = await rc.de.games(env, rc.de.weights(dn.TEACHERS / s5.VIEW / f"level_{level:02d}.pt"), [s5.lift(c) for c in confs], None)
            for k in range(0, len(confs), 2):                                  # what `view` does in one of the games, with some noise
                a = view[k + (k // 2) % 2]["actions"].astype(int)
                a = np.where(rng.random(a.shape) < .03, rng.integers(0, 10, a.shape), a).tolist()
                m = [[only, only]] * len(a) if only is not None else rng.integers(0, 7, (len(a), 2)).tolist()
                acts += [a, a]
                says += [m, m]
            add = lambda eps: [dict(e, actions=a, commActions=m) for e, a, m in zip(eps, acts, says)]  # noqa: E731
            told = await rc.raw(env, None, add(rc.episodes(env, confs, rt.rule_of(level))), comm=comm, report=True, protocol=sv.PROTOCOL)
            true = await rc.raw(env, None, add(rc.episodes(env, confs, lifted=True)), comm=False)
            return env.devices, confs, [s5.br.decode(e) for e in told], [s5.br.decode(e) for e in true]
    return asyncio.run(go())


@pytest.mark.parametrize("level,mech", [(15, "mech2"), (17, "mech2"), (27, "mech2"), (31, "mech2"), (15, "mech1"), (31, "mech1")])
def test_every_report_in_the_game(level, mech):
    dev, confs, told, true = play_random(level, mech, 6, True)
    rule, lv, order = rt.rule_of(level)[mech], sv.level_of(level), sorted(sv.level_of(level).groups)
    hidden = [set(rule[r]["all"]) | set(rule[r]["gates"]) for r in ("fb", "wg")]
    moved = [i for i, d in enumerate(dev) if d["g"] is not None and not d["trig"] and lv.groups[d["g"]].triggers]
    said_n = heard_n = near_hidden = repeats = 0
    for c, e, t in zip(confs, told, true):
        assert np.array_equal(e["states"], t["states"])                        # messages do not touch the game
        A = [dn.absolute(t["obs"][:, r]) for r in (0, 1)]
        arrive = {(m[0], m[1]): m for m in e["messages"] if m[2] == rt.REPORT}
        requests = [m for m in e["messages"] if m[2] in (sv.NEED, sv.HOLD)]
        for m in requests:
            assert m[2] == sv.HOLD and mech == "mech1" or m[3] not in hidden[m[1]]
        said, last = [{}, {}], [None, None]
        for s in range(e["steps"]):
            for r in (0, 1):                                                   # what arrives at s, and how it is told
                if (s, 1 - r) in arrive:
                    last[r] = (*arrive.pop((s, 1 - r))[3:6:2], s)
                want = np.zeros(rt.DIM, np.float32)
                if last[r]:
                    want[order.index(last[r][0])], want[-1] = 1 if last[r][1] else -1, max(0, 1 - (s - last[r][2]) / 60)
                assert np.allclose(e["obs"][s, r, rc.NEW], want, atol=1e-6)
                heard_n += bool(last[r])
            for r in (0, 1):
                pos = tuple(t["obs"][s, r, :2].astype(float) * (1248, 928))
                gates = [(dev[i]["g"], tuple(A[r][s, i, 1:3] * (1248, 928)), int(A[r][s, i, 3] > .5)) for i in moved]
                for g in {g for g, _, _ in gates}:
                    assert len({o for h, _, o in gates if h == g}) == 1        # one state per group, so that a report is true of all its gates
                dist = [np.hypot(xy[0] - pos[0], xy[1] - pos[1]) for _, xy, _ in gates]
                near_hidden += any(d < 192 and g in hidden[r] for d, (g, _, _) in zip(dist, gates))
                now = rt.choice(gates, pos, said[r], s, hidden[r]) if not c.is_role_frozen(("fb", "wg")[r], s) else None
                if min(abs(d - 192) for d in dist) > .05:
                    assert bool(e["commMask"][s, r] >> rt.REPORT & 1) == (now is not None), (s, r)
                if e["commActions"][s, r] == rt.REPORT:
                    assert now is not None
                    m = next((m for m in e["messages"] if m[2] == rt.REPORT and m[0] == s + 1 and m[1] == r), None)
                    assert m or s + 1 == e["steps"]                            # read one step later
                    if m:
                        assert (m[3], m[5]) == now and m[3] not in hidden[r]   # the group of the rule, and the truth
                        assert now[1] == next(o for g, _, o in gates if g == now[0])
                    repeats += now[0] in said[r]
                    said[r][now[0]] = (now[1], s)
                    said_n += 1
    assert said_n > 20 and heard_n > 100 and repeats > 0
    if (level, mech) != (31, "mech1"):
        assert near_hidden > 0                                                 # the blind one did stand by a gate it is not told about


def test_two_games_that_look_the_same_give_the_same_right_to_report():
    """Up to the first difference that a character is told of, turned round or not: its right to REPORT and what it says are the same."""
    n = differs = 0
    for level in (17, 31):
        _, _, told, _ = play_random(level, "mech2", 6, True, only=rt.REPORT)
        for a, b in zip(told[::2], told[1::2]):
            for r in (0, 1):
                T = min(a["steps"], b["steps"])
                d = np.abs(a["obs"][:T, r] - b["obs"][:T, r]).max(1) > 1e-6
                t = int(np.argmax(d)) if d.any() else T
                differs += d.any()
                assert np.array_equal(a["commMask"][:t, r], b["commMask"][:t, r])
                assert [m for m in a["messages"] if m[1] == r and m[0] <= t] == [m for m in b["messages"] if m[1] == r and m[0] <= t]
                n += t
    assert n > 300 and differs > 4


def test_off_and_silent_are_the_kernel_of_before():
    async def go():
        async with s5.LevelEnv(21, points=1) as env:
            return await rc.same(env, pairs=2)
    r = asyncio.run(go())
    assert r["different"] == [] and r["runs"]["messages_of_random"] > 20 and {"view", "skill", "no_comm_gru_s1", "no_comm_mlp_s2"} <= set(r["runs"])


def test_the_switch_refuses_what_it_is_not_made_for():
    async def go():
        async with s5.LevelEnv(21, points=1) as env:
            eps = rc.episodes(env, [s5.scenario(21, "none", SEED)[1]])
            for kw in (dict(comm=True, protocol="strict-v3"), dict(comm=True)):
                with pytest.raises(Exception, match="report needs"):
                    await rc.raw(env, None, [dict(eps[0], actions=[[0, 0]])], report=True, **kw)
            with pytest.raises(Exception, match="inDim"):
                await rc.raw(env, rc.silent_weights(21)["view"][0], eps, report=True)
    asyncio.run(go())


INSIDE = """
import sys; sys.path.insert(0, 'tools')
import inspect, tempfile, numpy as np, torch
from pathlib import Path
import report_trial as rt
s5 = rt.install()
import teacher_obs as to, diag_train as dt
sv = s5.sv
assert (s5.br.OBS_DIM_V2, to.OBS_DIM_V2, to.N_COMM, to.TASK_QUEUE_DIM, to.CRITIC_STATE_DIM) == (393, 393, 7, 25, 80)
for f, n in (('oracle_comm', 156497), ('oracle_comm_gru', 226913)):
    assert s5.Learner(f).weights().size == n
for p in ('strict-v3.2', 'strict-v3'):
    try: sv.kernel_config(17, p)
    except ValueError: continue
    raise AssertionError(p)
assert sv.kernel_config(17, None) == {'report': True} and sv.kernel_config(17, s5.PROTOCOL_STRICT)['protocol'] == 'strict-v3.2'
src = dt.VIEWS / 'level_17.raw.pt'
old = torch.load(src, map_location='cpu', weights_only=False)
with tempfile.TemporaryDirectory() as d:
    rt.pad_state(src, Path(d) / 'v.pt')
    v = s5.Learner('view'); v.load(Path(d) / 'v.pt')
x = torch.randn(64, 384); y = torch.cat([x[:, :374], torch.randn(64, 9), x[:, 374:]], 1)
s = torch.randn(64, 64)
F = torch.nn.functional
def mlp(sd, z, ks):
    for i, k in enumerate(ks): z = F.linear(z, sd[k + '.weight'], sd[k + '.bias']); z = F.relu(z) if i < 2 else z
    return z
old = {n: {k: t.float() for k, t in old[n].items()} for n in ('actor', 'critic')}; a = old['actor']
assert torch.allclose(mlp(a, x, ('fc1', 'fc2', 'fc3'))[:, :10], v.actor(y)[0], atol=1e-5)
assert torch.allclose(mlp(old['critic'], s, ('net.0', 'net.2', 'net.4')), v.V(torch.cat([s, torch.randn(64, 16)], 1)), atol=1e-5)
k, c = s5.input_scale()
assert k[383] == k[384] == 10 and k[374] == k[375] == 1 and k[0] == 20 and k.numel() == 393
# what one has heard is not what one sees, and a report has a value to the critic
p, q = torch.zeros(5, 2, 393), torch.zeros(5, 2, 393); q[:, :, 374:383] = 1
assert not s5.sender_obs_differs(p, q).any()
S = torch.zeros(2, 80); S[1, 70] = 1; S[:, 61:64] = .5
net = torch.nn.Linear(80, 2)
dv = s5.compute_coma_comm_advantage(net, S, torch.tensor([[6, 0], [0, 0]]), [2], 1.0, msg_cost=0.0)
assert abs(float(dv[0, 0]) - float(net.weight[:, 70].sum())) < 1e-6 and float(dv[0, 1]) == 0
g = s5.tt.StrongNoCommGRUActor()
z = torch.randn(3, 393); w = z.clone(); w[:, 358:383] = 9
assert torch.equal(g(z)[0], g(w)[0])
print('fine')
"""


def test_the_training_code_of_the_trial():
    r = subprocess.run([sys.executable, "-c", INSIDE], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("fine"), r.stderr[-2000:]
    with pytest.raises(RuntimeError, match="before"):
        rt.install()                                        # here stage05_train has its own sizes already
    assert s5.br.OBS_DIM_V2 == 384 and rt.LISTENS in inspect.getsource(s5.Learner.update)
    assert dt.FAMILIES == ("no_comm_mlp", "no_comm_gru")
