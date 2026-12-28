"""Mechanism II, theta = B, turns the doors of a group round: closed while the lever is on. What becomes a label goes by the doors, not by
the lever, and nothing of it, nor of any device a character cannot see, gets into its CoT."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import teacher_obs as tobs  # noqa: E402
import voi_estimator as ve  # noqa: E402
import voi_offline as vo  # noqa: E402
from test_release_rule import game, named, rec  # noqa: E402

LV, G = 4, 4                                               # a lever and its platform; the group that theta turns round on level 4
SIDE = se.load_sidecar(LV)
THING, PLACE, _ = named(SIDE, G)
LEVER = next(d for d in SIDE["devices"] if d.get("group") == G and d["role"] == "trigger")
CONF = {th: cs.build_conflict_scenario(LV, "mech2", theta=th, seed=1) for th in "AB"}


def snap(on, theta=None, wg=None):
    """A record with the lever on or off; with `theta` it says itself what is turned round, as those of live_env do."""
    r = rec(PLACE, {str(G): on})
    if theta:
        r["mechanisms"]["flipped"] = [G] * (theta == "B")
    if wg:
        r["mechanisms"]["chars"]["wg"] = {"x": wg[0], "y": wg[1]}
    return r


def judge(msg, r, conflict=None, **k):
    return gtd.should_suppress_message("fb", msg, r, sidecar=SIDE, conflict=conflict, **k)


FORMS = [lambda c: c, lambda c: c.to_dict(), gtd.conflict_meta]


@pytest.mark.parametrize("theta", "AB")
@pytest.mark.parametrize("on", (0, 1))
def test_a_need_is_a_label_while_the_door_is_closed(theta, on):
    closed = on == (theta == "B")
    want = (False, None) if closed else (True, "unblocked")
    for kind in ("NEED", "HOLD"):
        assert judge(f"{kind} {THING}", snap(on, theta)) == want
        assert all(judge(f"{kind} {THING}", snap(on), form(CONF[theta])) == want for form in FORMS)
    ready = mv.validate_message("READY #1", "fb", 0, [snap(on, theta)], SIDE, task_info={"group": G, "from": "wg"})
    assert ready.valid != closed
    assert judge("READY #1", snap(on), CONF[theta], task_info={"group": G, "from": "wg"})[0] == closed


def test_only_the_flipped_group_is_turned_round():
    assert G in mv.flipped_groups(CONF["B"]) and all(mv.flipped_groups(f(CONF["A"])) == () for f in FORMS) and mv.flipped_groups(None) == ()
    r = rec(PLACE, {str(G): 0, "5": 0})
    r["mechanisms"]["flipped"] = [G]
    assert [mv._group_state(r, g) for g in (G, str(G), 5, "5", 99)] == [1, 1, 0, 0, 0]
    assert mv.trigger_state(r, G) == 0
    assert mv._group_state(rec(PLACE, {str(G): 1}), G) == 1                                   # no conflict: as ever


@pytest.mark.parametrize("theta", "AB")
def test_a_request_is_met_when_the_door_opens(theta):
    at = (float(LEVER["x"]), float(LEVER["y"]))
    shut, open_ = int(theta == "B"), int(theta == "A")
    meets, breaks = [snap(shut, theta), snap(open_, theta, at)], [snap(open_, theta), snap(shut, theta, at)]
    assert mv.validate_message(f"NEED {THING}", "fb", 0, meets, SIDE).valid
    assert mv.validate_message(f"NEED {THING}", "fb", 0, breaks, SIDE).reason == "mechanism_never_activated"
    away = [snap(shut, theta), snap(open_, theta, (at[0] + 300, at[1]))]
    assert mv.validate_message(f"NEED {THING}", "fb", 0, away, SIDE).reason == "no_receiver_attribution"


@pytest.mark.parametrize("theta", "AB")
def test_the_voi_cut_is_at_the_change_and_not_at_the_start(theta):
    steps = [mv.group_record(snap(on, theta)) for on in (0, 0, 1, 1)]
    meta = [{"done": False, "mechanisms": m} for m in steps]
    g0 = mv._group_state(snap(0, theta), G)
    assert ve.find_event_truncation_step(meta, linked_group=str(G), initial_group_state=g0) == 3


# ---------------------------------------------------------------- the aim

def mech(lever, at=(900.0, 100.0)):
    """Level 4 with one lever on or off, and a character far from it."""
    devs = [{"id": d["id"], "type": d["type"], "x": d["x"], "y": d["y"], "g": d.get("group"), **({"trig": 1} if d["role"] == "trigger" else {}),
             "state": int(lever and d.get("group") == G)} for d in SIDE["devices"]]
    return {"groups": {str(G): int(lever), "5": 0}, "devices": devs, "doors": {}, "chars": {"fb": {"x": at[0], "y": at[1]}}}


def test_a_device_out_of_sight_does_not_move_the_aim():
    far = next(p for p in ((100.0, 100.0), (1150.0, 100.0), (100.0, 850.0), (1150.0, 850.0))
               if all(np.hypot(p[0] - d["x"], p[1] - d["y"]) > 200 for d in SIDE["devices"] if d.get("group") == G))
    look = lambda lever, memory: gtd.waypoint_seen(tobs.build_actor_obs(LV, "fb", mech(lever, far), conflict_cfg=CONF["A"], group_memory=memory))  # noqa: E731
    assert look(0, {}) == look(1, {})
    known = {"on": {G: True}, "recv": {G: True}}           # it has seen the platform move: that counts, whatever happens there now
    assert look(0, json.loads(json.dumps(known), object_hook=lambda d: {int(k) if k.isdigit() else k: v for k, v in d.items()})) == look(1, known)


def test_the_aim_is_a_place_on_the_map_wherever_one_stands():
    target = np.array([640.0, 512.0])                      # on the border of two cells: must not flicker with the rounding
    for x, y in np.random.default_rng(0).uniform((40, 40), (1200, 880), (200, 2)):
        obs = np.zeros(384, np.float32)
        obs[:2], obs[374:376] = (x / 1248, y / 928), ((target[0] - x) / 1248, (target[1] - y) / 928)
        assert gtd.waypoint_seen(obs.tolist()) == (640.0, 512.0)


def test_no_text_is_made_from_the_true_state(tmp_path, monkeypatch):
    from test_message_sampling import _episode, _out
    from test_unlabelled_messages import _env

    def never(*a, **k):
        raise AssertionError("the waypoint from the true state must not get into a text")

    monkeypatch.setattr(gtd, "resolve_dag_waypoint", never)
    teacher = lambda role, _r, _q, t: {**_out(0.3), "waypoint": (650.0, 130.0)}  # noqa: E731
    rows = _episode(tmp_path, teacher, steps=5)["samples"]
    assert rows and all(gtd.parse_v3_cot(s["cot"])["aim_cell"] == (5, 1) for s in rows)
    env = _env()
    assert gtd.parse_v3_cot(vo.teacher_decider(env, teacher, None, 0.0)("fb", env.get_step_record(), sf.TaskQueue(level=5), 0, 1)[2])["aim_cell"] == (5, 1)


# ---------------------------------------------------------------- in the game

@game
def test_the_record_agrees_with_the_doors_themselves():
    ref = json.loads(le.REF_ACTIONS.read_text())[str(LV)]["actions"]
    with le.LivePool(1) as pool:
        for theta, conflict in CONF.items():
            env, seen = pool.open(0, LV, 1, conflict=conflict), set()
            for t, a in enumerate(ref[:100]):
                r = env.get_step_record()
                doors = {d["state"] for d in r["mechanisms"]["devices"] if d.get("g") == G and not d.get("trig")}
                assert doors == {mv._group_state(r, G)}, (theta, t)
                assert mv.trigger_state(r, G) == mv._group_state(r, G) ^ (theta == "B")
                seen |= doors
                env.step(*a)
            assert seen == {0, 1}
