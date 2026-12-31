"""The messages of strict-v3.2: RELEASE only after one has passed what one asked for, tasks that run out after 120 steps, and a
HOLD from any distance in Mechanism I. One rule for text, teacher, kernel and validator."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(Path(__file__).resolve().parent)]

import check_strict_v3 as ck  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

game = pytest.mark.skipif(not (ROOT / "third_party" / "GameScaling").exists(), reason="needs the game")
ASK, SIDE5 = "NEED green platform @5,4", se.load_sidecar(5)     # its platform is at (672, 624)
LEFT, RIGHT = (600.0, 624.0), (704.0, 624.0)


def rec(at, groups=None, devices=(), role="fb"):
    chars = {r: {"x": 60.0, "y": 60.0} for r in le.ROLES}
    chars[role] = {"x": at[0], "y": at[1]}
    return {"mechanisms": {"chars": chars, "groups": groups or {}, "devices": list(devices)}, "state": {}}


def asked(protocol=sv.PROTOCOL) -> sf.TaskQueue:
    q = sf.TaskQueue(level=5, protocol=protocol)
    q.send("fb", ASK, 0, at=LEFT)
    q.deliver(1)
    return q


# ---------------------------------------------------------------- RELEASE

def test_queue_and_validator_agree_everywhere():
    """Random places of request and release at every gate and pulley of the training levels, and just before and at the margin."""
    rng, seen = random.Random(0), {True: 0, False: 0}
    for level in se.TRAIN_LEVELS:
        side = se.load_sidecar(level)
        for group, gates in sv.level_of(level).passages.items():
            for _ in range(40):
                gate = rng.choice(gates)
                at = tuple(round(g + rng.uniform(-150, 150), 1) for g in gate)
                zone = sv.zone_of(sv.level_of(level).passages, group, at)
                axis, way = ("x", 1) if zone["side_before"] == "left" else ("x", -1) if zone["side_before"] == "right" else \
                    ("y", -1) if zone["side_before"] == "below" else ("y", 1)
                edge = {"x": zone["x"], "y": zone["y"], axis: zone[axis] + 32 * way}
                near = {**edge, axis: edge[axis] - 0.1 * way}
                assert sv.crossed(zone, (edge["x"], edge["y"])) and not sv.crossed(zone, (near["x"], near["y"])) and not sv.crossed(zone, at)
                now = tuple(round(g + rng.uniform(-150, 150), 1) for g in gate)
                task = {"msg": "x", "from": "fb", "group": group, "zone": zone, "sent_from": at}
                ok = mv.validate_message("RELEASE #1", "fb", 0, [rec(now)], side, task_info=mv.info_of_task(task, side)).valid
                assert ok == sv.crossed(zone, now)
                seen[ok] += 1
    assert min(seen.values()) > 300


def test_nobody_releases_before_passing_whoever_writes_it():
    q = asked()
    assert q.open[1]["zone"] == {"x": 672.0, "y": 624.0, "side_before": "left"} and q.open[1]["group"] == 2
    q.send("fb", "RELEASE #1: clear now", 1, at=(703.9, 624.0))
    q.deliver(2)
    assert list(q.open) == [1] and ("wg", 2) not in q.inbox and q.log[-1]["why"] == "not_passed"
    assert "not released: RELEASE #1" in q.view("fb", 2)
    q.send("fb", "RELEASE #1", 2, at=RIGHT)
    q.deliver(3)
    assert not q.open and q.inbox["wg", 3] == ["Fireboy: RELEASE #1"]
    with pytest.raises(ValueError, match="where fb stands"):
        q.send("fb", "RELEASE #1", 3)


def test_only_the_speakers_own_place_counts():
    task = [(1, "fb", False, False, sv.side_of((672.0, 624.0), LEFT))]
    may = lambda role, at, **k: sv.legal(sv.level_of(5), role, at, (), task, {}, 9, **k).allows(sv.RELEASE)  # noqa: E731
    assert not may("fb", LEFT) and may("fb", RIGHT) and not may("wg", RIGHT)
    assert may("fb", LEFT, protocol=sv.OLD_PROTOCOL)


def test_a_box_a_student_asks_for_has_a_far_side_too():
    level, box = next((lv, d) for lv in se.TRAIN_LEVELS for d in se.load_sidecar(lv)["devices"] if d["type"] == "box")
    q = sf.TaskQueue(level=level)
    q.send("wg", f"NEED {se.group_color(None)} box @{int(box['x'] // 128)},{int(box['y'] // 128)}", 0, at=(box["x"] - 90, box["y"]))
    q.deliver(1)
    assert q.open[1]["zone"]["side_before"] == "left" and "wg:pulley" not in q.sent


# ---------------------------------------------------------------- expiry

@pytest.mark.parametrize("answers", [(), ("ACK #1",), ("ACK #1", "READY #1")])
def test_a_task_runs_out_after_120_steps_without_a_word(answers):
    q = asked()
    for i, a in enumerate(answers):
        q.send("wg", a, 1 + i, at=(0.0, 0.0))
        q.deliver(2 + i)
    heard = dict(q.inbox)
    q.deliver(120)
    assert list(q.open) == [1]
    q.deliver(121)                                          # delivered at step 1
    assert not q.open and q.inbox == heard and q.view("wg", 121) == q.view("fb", 121) == ""
    assert q.expired == [{"t": 121, "n": 1, "from": "fb", "kind": "NEED", "group": 2}] and len(q.log) == 1 + len(answers)
    q.send("fb", ASK, 121, at=LEFT)                         # the cooldown is that of the request, long over
    q.deliver(122)
    assert list(q.open) == [2]


def test_messages_of_that_step_come_first():
    q = asked()
    q.send("fb", "RELEASE #1", 120, at=RIGHT)
    q.deliver(121)
    assert not q.open and not q.expired and q.log[-1]["event"] == "release"
    q = asked()
    q.send("wg", "ACK #1", 120)
    q.deliver(121)
    assert q.log[-1]["event"] == "ack" and not q.open and len(q.expired) == 1


def test_the_teachers_queue_runs_out_alike_and_the_old_one_never():
    for protocol, gone in ((sv.PROTOCOL, True), (sv.OLD_PROTOCOL, False)):
        t, q = to.TeacherTaskQueue(protocol=protocol), asked(protocol)
        t.send_primitive("fb", sv.NEED, 0, group=2, target_xy=(1.0, 2.0), zone={"x": 1.0, "y": 2.0, "side_before": "left"})
        t.deliver(1)
        last = dict(t.last_received)
        for s in (120, 121, 300):
            t.deliver(s), q.deliver(s)
            assert bool(t.open_tasks) == bool(q.open) == (s < 121 or not gone)
        assert t.last_received == last and len(t.expired) == len(q.expired) == gone


def test_a_copy_of_the_queue_is_whole():
    q = asked()
    q.deliver(121)
    q.send("fb", ASK, 121, at=LEFT)
    again = gtd._task_queue_restore(json.loads(json.dumps({**gtd._task_queue_snapshot(q), "inbox": {}})))
    assert (again.level, again.protocol, again.expired) == (5, sv.PROTOCOL, q.expired)
    again.deliver(122)
    assert again.open[2]["zone"] == q.pending[0][3]["zone"]


def test_the_student_is_told():
    text = sf.system_prompt("fb", 5)
    assert f"dropped {sv.EXPIRY} turns" in text and "only after you have passed" in text
    assert "RELEASE" not in sf.system_prompt("fb", 5, comm=False)


# ---------------------------------------------------------------- versions are not mixed

def test_teachers_of_the_old_rules_make_no_data(tmp_path):
    for meta in ({"protocol": sv.OLD_PROTOCOL}, {}):
        p = tt.TeacherPolicy(tt.OracleCommMLPActor(), None, mode="oracle_comm", device="cpu", metadata={"level": 5, **meta})
        with pytest.raises(SystemExit, match="only for replays"):
            gtd.load_teacher(p.save_checkpoint(tmp_path / "a.pt", export_blob=False), levels=[5])
    for rule in (None, "own-sight-v3"):                    # the messages of today, but waypoints from before the memory rule
        p = tt.TeacherPolicy(tt.OracleCommMLPActor(), None, mode="oracle_comm", device="cpu",
                             metadata={"level": 5, "family": "oracle_comm", "protocol": sv.PROTOCOL, "memory_rule": rule,
                                       "scenario_rule": s5.SCENARIO_RULE})
        with pytest.raises(SystemExit, match="memory rule"):
            gtd.load_teacher(p.save_checkpoint(tmp_path / "a.pt", export_blob=False), levels=[5])
    with pytest.raises(ValueError, match="unknown message protocol"):
        sv.kernel_config(5, "strict-v4")
    assert sv.kernel_config(5, None) == {} and "rules" not in sv.kernel_config(5, sv.OLD_PROTOCOL)


@game
def test_the_kernel_refuses_a_version_without_its_rules():
    with le.LivePool(1) as pool:
        env = pool.open(0, 5, ck.br.level_seed(5))
        run = lambda **k: env._call("c => window.__semaBatchRollout(null, c)", {"episodes": [{"seed": 0}], "maxSteps": 3, "obsVersion": 3,  # noqa: E731
                                                                               "comm": True, **k})
        for bad in ({"protocol": sv.PROTOCOL}, {"protocol": "strict-v9"}, {"protocol": sv.OLD_PROTOCOL, "rules": sv.kernel_rules(5)}):
            with pytest.raises(Exception, match="SemaRollout"):
                run(**bad)
        assert "expired" in run(**sv.kernel_config(5, sv.PROTOCOL))["episodes"][0]
        assert "expired" not in run(**sv.kernel_config(5, sv.OLD_PROTOCOL))["episodes"][0]


# ---------------------------------------------------------------- HOLD from afar in Mechanism I

L4 = se.load_sidecar(4)                                     # group 5: a button; group 4: a lever; one pulley


def verdict(msg, at, mechanism, side=L4, groups=None, devices=(), conflict=None):
    q = sf.TaskQueue(level=side["level"])
    return gtd.judge_message("fb", msg, rec(at, groups, devices), q, sidecar=side, conflict=conflict or {"mechanism": mechanism})


def named(side, group):
    d = next(d for d in side["devices"] if (d.get("group") == group and d["role"] != "trigger" if group is not None else d["type"] == "pulley"))
    return f"{se.group_color(group)} {d['type']} @{int(d['x'] // 128)},{int(d['y'] // 128)}", (float(d["x"]), float(d["y"])), d


def test_who_may_ask_for_a_hold_from_afar():
    button, place, _ = named(L4, 5)
    lever, _, _ = named(L4, 4)
    pulley, _, dev = named(L4, None)
    far = (1000.0, 700.0)
    assert gtd.MessageRules().remote_hold
    for mech in ("mech1", "both"):
        assert verdict(f"HOLD {button}", far, mech) == gtd.Verdict(f"HOLD {button}")
        assert verdict(f"HOLD {pulley}", far, mech).msg and not verdict(f"HOLD {pulley}", far, mech).unlabelled
    for mech in ("none", "mech2"):
        assert verdict(f"HOLD {button}", far, mech).unlabelled == verdict(f"HOLD {pulley}", far, mech).unlabelled == "unblocked"
        assert not verdict(f"HOLD {button}", (place[0] + 100, place[1]), mech).unlabelled      # near: as before
    assert verdict(f"NEED {button}", far, "mech1").unlabelled == "unblocked"
    assert verdict(f"HOLD {lever}", far, "mech1").unlabelled == "unblocked"                    # nothing to hold there
    assert verdict(f"HOLD {button}", far, "mech1", groups={"5": 1}).unlabelled == "unblocked"  # on already
    assert verdict("HOLD purple platform @9,7", far, "mech1").unlabelled == "unblocked"        # no such thing
    ends = dev["ends"]
    for by, bad in ((40, False), (60, True)):              # a pulley is in use once its platforms have moved 48 px
        now = {"id": dev["id"], "type": "pulley", "p1": [ends[0][0], ends[0][1] - by], "p2": [ends[1][0], ends[1][1] + by]}
        assert bool(verdict(f"HOLD {pulley}", far, "mech1", devices=[now]).unlabelled) == bad


def test_a_frozen_character_may_ask():
    conf = cs.build_conflict_scenario(4, "mech1", tau_priv=80, delayed_role="fb", seed=0)
    start = tuple(L4["spawn"]["fb"])
    comm, q = gtd.TeacherComm(4, L4, conf), sf.TaskQueue(level=4)
    comm.step, now = 0, rec(start, groups={"5": 0})
    assert conf.is_role_frozen("fb", 0)
    header, info = comm.header("fb", sv.HOLD, now, q)
    v = gtd.judge_message("fb", header, now, q, sidecar=L4, conflict=conf, task_info=info)
    assert v == gtd.Verdict(header) and info["zone"] and mv.asks_ahead(conf)


def test_the_validator_and_the_voi_estimator_use_the_same_rule():
    import voi_estimator as ve

    button, _, _ = named(L4, 5)
    trig = next(d for d in L4["devices"] if d.get("group") == 5 and d["role"] == "trigger")
    steps = [rec((1000.0, 700.0), {"5": 0}), rec((1000.0, 700.0), {"5": 1})]
    steps[1]["mechanisms"]["chars"]["wg"] = {"x": trig["x"], "y": trig["y"]}
    est = ve.OnlineVoIEstimator.__new__(ve.OnlineVoIEstimator)
    est.cfg, est._last_header_step = ve.VoIConfig(), {}
    for mech, ok in (("mech1", True), ("mech2", False), ("none", False)):
        got = mv.validate_message(f"HOLD {button}", "fb", 0, steps, L4, conflict={"mechanism": mech})
        assert got.valid == ok, got
        assert est._check_immediate_validity(f"HOLD {button}", "fb", 0, steps, L4, conflict={"mechanism": mech},
                                             queue_before=[], queue_after=[(1, "x", False, False)])[0] == ok
        est._last_header_step.clear()


def test_no_text_says_that_it_saw_what_is_far_away():
    """The state of the group decides whether a HOLD is a label. Neither the note of a HOLD nor the CoT may mention it."""
    for notes in (gtd.L1_NOTES, gtd.L2_NOTES, gtd.L3_NOTES):
        for note in notes["HOLD"]:
            assert not any(w in note.lower() for w in ("block", "closed", "stuck", "see", "saw", "not active", "inactive", " off ")) or \
                note == "hold the switch steady without stepping off early so the door stays open until I cross"
    import inspect

    assert not {"msg", "conflict", "groups", "mech"} & set(inspect.signature(gtd.build_aligned_cot).parameters)


# ---------------------------------------------------------------- in the game

@game
def test_players_without_messages_and_old_weights_play_as_before():
    """Against digests made with the kernel of the commit before (check_strict_v3.py --only unchanged)."""
    saved = json.loads((ROOT / "experiments" / "train_prep" / "strict_v3" / "release_unchanged.json").read_text())["unchanged"]
    # strict-v3.2 against the last kernel before there was a REPORT or a hidden group
    later = json.loads((ROOT / "experiments" / "train_prep" / "strict_v33" / "unchanged.json").read_text())["unchanged"]
    with le.LivePool(2) as pool:
        got: dict = {}
        failed = pool.run([1, 4], lambda i, lv: ck.silent_and_old(pool.open(i, lv, ck.br.level_seed(lv))), lambda lv, r: got.update({lv: r}) and False)
    assert not failed
    for lv, r in got.items():
        assert {k: v["digests"] for k, v in {**saved[str(lv)], **later[str(lv)]}.items()} == r


@game
def test_orphans_and_the_cut_channel():
    with le.LivePool(1) as pool:
        env = pool.open(0, 20, ck.br.level_seed(20))
        got = ck.check_orphans(env, ROOT / "none")         # untrained weights: those of teachers_loose read another observation
        r = {k: sum(x.get(k, 0) for by in got.values() for x in by.values())
             for k in ("log_differs", "report_log_differs", "expired_differs", "release_mask_differs", "bench_orphans", "orphan_when_sent",
                       "release_without_passage", "about_a_hidden_group", "report_not_in_observation", "RELEASE", "REPORT", "expired")}
        assert r.pop("RELEASE") > 5 and r.pop("REPORT") > 5 and r.pop("expired") > 5 and not any(r.values()), r
        conf, H = cs.build_conflict_scenario(20, "mech1", tau_priv=80, seed=1), 200
        say = np.random.default_rng(1).integers(0, 7, (H, 2)).tolist()
        d = ck.kernel(env, None, [{"seed": 1, "conflict": conf.to_js_config(), "jitter": [0, 0], "commActions": say}], cut=True, horizon=H)[0]
        assert not d["messages"] and not d["expired"] and (d["commActions"] > 0).any() and not np.abs(d["obs"][:, :, 358:383]).any()
