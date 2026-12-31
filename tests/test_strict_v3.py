"""The strict-v3 message rules have one implementation outside the training kernel (tools/strict_v3.py). Here it is held against
the kernel: the same episodes as kernel messages and as text, on every training level, and what student and teacher see."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
torch = pytest.importorskip("torch")

import check_strict_v3 as ck  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import eval_oracle_delta as eod  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

try:
    import playwright  # noqa: F401
    NO_GAME = None if (le.GW / "games" / "benchmark").exists() else "third_party games not installed"
except ImportError:
    NO_GAME = "playwright not installed"
game = pytest.mark.skipif(NO_GAME is not None, reason=str(NO_GAME))


def rec(fb, wg):
    chars = {r: {"x": p[0], "y": p[1], "vx": 0, "vy": 0, "grounded": True} for r, p in (("fb", fb), ("wg", wg))}
    state = {k: {"x": chars[r]["x"], "y": chars[r]["y"], "alive": True} for r, k in (("fb", "player"), ("wg", "watergirl"))}
    return {"state": {"game_state": state}, "mechanisms": {"terminal": None, "groups": {}, "devices": [], "doors": {}, "chars": chars}}


# ---------------------------------------------------------------- in the game

@game
def test_every_message_of_the_kernel_is_the_same_in_the_text_queue():
    """24 levels, three scenarios, random messages: time, sender, kind, group, task and place, what each side may say at every
    step, and all 393 numbers a teacher sees. `python tools/check_strict_v3.py --only text` does whole episodes."""
    assert len(dp.TRAIN_LEVELS) == 24
    rows = []

    def one(page, level):
        return ck.compare_text(pool, page, level, ck.text_scenarios(level, 1), seed=1, limit=180)

    with le.LivePool(4) as pool:
        failed = pool.run(list(dp.TRAIN_LEVELS), one, lambda _j, r: rows.extend(r) and False)
    assert not failed and len(rows) == 72
    assert [r for r in rows if r["different"]] == []
    for label in ck.TEXT_SCENARIOS:
        said = [r for r in rows if r["scenario"] == label]
        kernel, same = (sum(r[k] for r in said) for k in ("kernel_messages", "identical"))
        assert kernel == same == sum(r["text_messages"] for r in said) and kernel > 100
        assert sum(r["expired"] for r in said) > 0 and sum(r["released"] for r in said) > 0 and \
            not any(r.get("text_not_in_grammar") for r in said)


@game
def test_a_student_sees_no_device_that_the_teacher_is_not_told_about():
    rows = []
    with le.LivePool(4) as pool:
        # 20: many levers and balls; 24: romans; 4: pulleys and hanging boards; 21: wind
        failed = pool.run([20, 24, 4, 21], lambda i, lv: (ck.check_drawn(pool, i, lv, at=(40,)), ck.check_pictures(pool, i, lv, steps=36)),
                          lambda _j, r: rows.append(r) and False)
    assert not failed
    drawn, pictures = ([r for pair in rows for r in pair[k]] for k in (0, 1))
    for r in drawn:
        assert r["hidden_but_drawn"] == [] and r["not_in_picture"] == [] and r["restored"], r
    assert {r["scenario"]: 1 for r in drawn if r["hidden"] > 5 and r["shown"] > 0}.keys() == {"mech1", "mech2"}
    assert sum(r["same_observation"] for r in pictures) > 20 and all(r["picture_differs"] == 0 for r in pictures)


@game
def test_the_python_observation_has_the_signs_and_places_of_the_kernel():
    """Everything up to the queue; the waypoint has a test of its own. By design differ: the angle of a roman, a ball's full turns, and
    0.1 px of rounding, which can decide whether something at the edge of the view is seen."""
    with le.LivePool(1) as pool:
        for level in (1, 5):
            conf = cs.build_conflict_scenario(level, "none", seed=1)
            env = pool.open(0, level, ck.br.level_seed(level), conflict=conf)
            moved = 0
            for t, a in enumerate(ck.REFS[str(level)]["actions"][:40]):
                mech = env.get_step_record()["mechanisms"]
                for role in le.ROLES:
                    js = np.array(env.teacher_obs(role, t, None, [], 300))
                    py = to.build_actor_obs(level, role, mech, step=t, max_steps=300, conflict_cfg=conf)
                    np.testing.assert_allclose(py[:358], js[:358], atol=0.005)
                    moved += abs(js[2]) > 0.05 or abs(js[3]) > 0.05
                env.step(*a)
            assert moved > 10


@game
def test_the_waypoint_is_the_same_in_python_and_in_the_kernel_on_every_training_level():
    """Dimensions 383..391 at every step of the reference, as it is and under both masks. Python gets the places the kernel sees: the
    recorder rounds to 0.1 px, which can decide whether a device at the edge of the view is seen."""
    def check(pool, page, level):
        nodes, seen = ck.br.serialize_dag_nodes(level), set()
        for conf in (cs.build_conflict_scenario(level, "none", seed=1), cs.build_conflict_scenario(level, "mech1", tau_priv=80, seed=1),
                     cs.build_conflict_scenario(level, "mech2", theta="B", seed=1)):
            env, memory = pool.open(page, level, ck.br.level_seed(level), conflict=conf, jitter_px=(0, 0)), {"fb": {}, "wg": {}}
            for t, a in enumerate(ck.REFS[str(level)]["actions"]):
                mech, places = copy.deepcopy(env.get_step_record()["mechanisms"]), env.device_places()
                if mech["terminal"]:
                    break
                for d in mech["devices"]:
                    if places[d["i"]] is not None:
                        d["x"], d["y"] = places[d["i"]]
                for role in le.ROLES:
                    mech["chars"][role]["x"], mech["chars"][role]["y"] = env.bodies()["chars"][role]
                    js = np.array(env.teacher_obs(role, t, None, nodes, 300))
                    py = to.build_actor_obs(level, role, mech, step=t, max_steps=300, conflict_cfg=conf, group_memory=memory[role])
                    np.testing.assert_allclose(py[383:392], js[383:392], atol=1e-4, err_msg=f"level {level}, {conf.mechanism}, step {t}, {role}")
                    seen.add((role, *np.round(js[386:391], 3)))
                env.step(*a)
        return level, len(seen)

    rows = []
    with le.LivePool(2) as pool:
        assert not pool.run(list(dp.TRAIN_LEVELS), lambda page, lv: check(pool, page, lv), lambda _j, r: rows.append(r) and False)
    assert sorted(lv for lv, _ in rows) == list(dp.TRAIN_LEVELS) and all(n > 1 for _, n in rows)


# ---------------------------------------------------------------- without the game

def test_release_passes_after_a_traversal_and_only_then():
    """A request asked for at every gate of every training level; then RELEASE from the same place, and from beyond the gate."""
    gates = passed = 0
    for level in dp.TRAIN_LEVELS:
        side, conf = se.load_sidecar(level), cs.build_conflict_scenario(level, "none", seed=0)
        for group, (x, y), _open in sv.gates_at(sv.level_of(level)):
            for dx, dy in ((-100.0, 0.0), (100.0, 0.0)):
                before = (x + dx, y + dy)
                comm, q = gtd.TeacherComm(level, side, conf), sf.TaskQueue(level=level)
                comm.step = 0
                q.deliver(0)
                ask, about = comm.header("fb", sv.NEED, rec(before, before), q)
                if not ask:
                    continue
                x1, y1 = min((xy for g, xy, _open in sv.gates_at(sv.level_of(level)) if g == about["group"]),
                             key=lambda xy: np.hypot(xy[0] - before[0], xy[1] - before[1]))
                far = 100 / np.hypot(before[0] - x1, before[1] - y1)
                after = (x1 - far * (before[0] - x1), y1 - far * (before[1] - y1))       # 100 px beyond the gate asked for, the nearest
                gates += 1
                q.send("fb", ask, 0, about=about, at=before)
                q.deliver(1)
                comm.step = 1
                for place, ok in ((before, False), (after, True)):
                    r = rec(place, before)
                    text, info = comm.header("fb", sv.RELEASE, r, q)
                    assert text == ("RELEASE #1" if ok else None)    # the protocol itself refuses it, and for the same reason
                    info = info or mv.info_of_task(q.open[1], side)
                    got = mv.validate_message("RELEASE #1", "fb", 0, [r], side, task_info=info)
                    assert got.reason != "insufficient_traversal_evidence"
                    if ok:
                        passed += got.valid
                    else:
                        assert not got.valid, (level, group, got)
    assert gates > 50 and passed == gates


def test_an_illegal_message_is_never_chosen():
    p = tt.TeacherPolicy(tt.OracleCommMLPActor(obs_dim=393).eval(), mode="oracle_comm")
    obs, rng = np.zeros(393, np.float32), np.random.default_rng(0)
    for mask in (0b0000001, 0b0001001, 0b1010011, 0b1111111):
        legal = {c for c in range(7) if mask >> c & 1}
        chosen = {p.act(obs, greedy=False, temperature=5.0, comm_mask=mask, rng=rng).comm_id for _ in range(150)}
        assert chosen <= legal and (len(legal) == 1 or len(chosen) > 1)
        assert p.act(obs, comm_mask=mask).comm_id in legal


def test_order_of_delivery_and_who_may_ask():
    q = sf.TaskQueue()
    q.send("fb", "NEED red gate @1,1", 0, about={"group": 1})
    q.send("wg", "NEED blue gate @2,2", 0, about={"group": 2})
    q.deliver(1)
    assert [(n, k["from"]) for n, k in q.open.items()] == [(1, "fb"), (2, "wg")]
    # In one step: answers, then releases, then requests, whoever spoke first. So a new request finds the old one closed.
    q.send("fb", "NEED red gate @3,3", 1, about={"group": 3})
    q.send("wg", "RELEASE #2", 1)
    q.send("wg", "ACK #1", 1)
    q.deliver(2)
    assert list(q.open) == [1] and q.open[1]["acked"]           # fb still had one open: the second was not added


def test_the_old_benchmark_refuses_to_run(capsys):
    assert eod.main(["--oracle-ckpt", "a.pt"]) != 0
    assert "stage05_bench.py" in capsys.readouterr().err
