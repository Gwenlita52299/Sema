"""strict-v3.3 (2026-12-31): REPORT, and the rule decider-is-blind-v1. What all levels and versions have in common is in test_strict_v3.py
and test_release_rule.py, the choice of levels and the acceptance in test_stage05_redesign.py."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import action_grammar as ag  # noqa: E402
import check_strict_v3 as ck  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import matrix_runner as mr  # noqa: E402
import mech_validator as mv  # noqa: E402
import pad_checkpoint as pc33  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402
from test_strict_v3 import game  # noqa: E402

LISTED = {15: 2, 17: 1, 21: 3, 27: 0, 31: 3}
OTHER = {"fb": "wg", "wg": "fb"}


# ---------------------------------------------------------------- who is not told what

def test_the_list_is_versioned_and_measured_and_knows_no_holdout_level():
    d = cs.mech2_groups()
    assert (d["version"], d["rule"]) == ("mech2-groups-v1", cs.HIDING_RULE)
    assert {int(k): v for k, v in d["flip_groups"].items()} == LISTED
    assert sorted(map(int, d["operators"])) == list(dp.TRAIN_LEVELS)
    assert "MEASURED" in d["operators_source"] and d["flip_groups_source"]
    for lv in dp.TRAIN_LEVELS:                             # at least 80 % of at least 5 operations, and only what is on the map
        assert {int(g) for g in d["operators"][str(lv)]} <= set(sv.level_of(lv).groups)
        for g, (fb, wg, _) in d["operators"][str(lv)].items():
            share = fb / (fb + wg) if fb + wg else 0.0
            assert cs.operator_of(lv, int(g)) == (None if fb + wg < 5 else "fb" if share >= 0.8 else "wg" if share <= 0.2 else "both")
    for lv, g in LISTED.items():
        assert cs.select_mech2_flip_group(lv) == (g,) and g in cs.fog_separated_groups(lv) and cs.operator_of(lv, g) in OTHER


def test_the_operator_of_the_turned_group_does_not_see_its_gates_and_the_partner_does():
    for lv in dp.TRAIN_LEVELS:
        for theta in "AB":
            c = cs.build_conflict_scenario(lv, "mech2", theta=theta, seed=1)
            assert c.hiding_rule == cs.HIDING_RULE
            for g in cs.select_mech2_flip_group(lv):
                who = cs.operator_of(lv, g)
                for role in OTHER:
                    assert c.hides(role, g) == (role == who) and not c.hides(role, g, is_trigger=True)
                    assert (g in c.hidden_gates(role)) == (role == who)
            assert cs.ConflictConfig.from_dict(json.loads(json.dumps(c.to_dict()))) == c
            js = c.to_js_config()
            assert js["hiding_rule"] == cs.HIDING_RULE and (js["hidden"] or {}) == c.hidden
        none = cs.build_conflict_scenario(lv, "none", seed=1)
        assert not none.hidden and not none.hidden_gates("fb")


def test_a_holdout_level_is_never_masked_silently(tmp_path):
    """Numbers only: no map and no route of a holdout level is opened here."""
    for lv in cs.HOLDOUT_LEVELS:
        with pytest.raises(ValueError, match="holdout level without a measured list"):
            cs.build_conflict_scenario(lv, "mech2", theta="B", allow_holdout=True)
        with pytest.raises(ValueError, match="no list of operators"):
            cs.operator_of(lv, 0)
    cfg = {"models": {b: "x" for b in mr.BASELINES}, "levels": [10], "mechanisms": ["mech2"], "seeds": [0]}
    f = tmp_path / "m.json"
    f.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="not decided"):
        mr.load_config(f, True)
    f.write_text(json.dumps({**cfg, "hiding": cs.PLAIN_FOG}))
    assert mr.load_config(f, True)["hiding"] == "plain-fog"


def test_a_memory_made_without_the_rule_does_not_tell():
    g = LISTED[15]
    c = cs.build_conflict_scenario(15, "mech2", theta="B", seed=1)
    who = cs.operator_of(15, g)
    seen = {"on": {g: True, 9: True}, "recv": {g: 1, 9: 0}, "turns": {g: 2}, "was": {g: False}}
    kept = c.forget(who, seen)
    assert kept["recv"] == {9: 0} and kept["on"] == {9: True} and kept["turns"] == {g: 2}      # its own pulls are its own
    assert c.forget(OTHER[who], seen) == seen


# ---------------------------------------------------------------- REPORT

def legal(level, role, at, conf, *, open_=False, said=None, step=50, **kw):
    lv = sv.level_of(level)
    return sv.legal(lv, role, at, sv.gates_at(lv, None, [open_] * len(lv.devices)), [], {}, step, said=said, **{**sv.rules_for(conf, role, step), **kw})


def test_who_is_blind_may_not_say_what_takes_seeing_the_gate():
    for lv, g in LISTED.items():
        who = cs.operator_of(lv, g)
        conf = cs.build_conflict_scenario(lv, "mech2", theta="A", seed=1)
        for group, at, _ in sv.gates_at(sv.level_of(lv)):
            if group != g:
                continue
            for role in OTHER:
                may = legal(lv, role, at, conf)
                about = [x.group for x in (may.need, may.hold) if x is not None] + ([may.report[0]] if may.report else [])
                if role == who:
                    assert g not in about, (lv, role)
                else:
                    assert may.report is not None and may.allows(sv.REPORT)
            clear = legal(lv, who, at, cs.build_conflict_scenario(lv, "none", seed=1))
            assert clear.report is not None                # it is the rule that silences it


def test_when_a_report_may_be_said_again():
    gates = [(1, (100.0, 100.0), False), (2, (150.0, 100.0), True), (3, (1000.0, 100.0), True)]
    say = lambda said, step, hidden=(): (sv.reportable(gates, (90.0, 100.0), said, step, hidden) or (None,))[0]  # noqa: E731
    assert say({}, 50) == 1                                # the nearest; 3 is too far to be seen
    assert say({1: (False, 45)}, 50) == 2                  # what has not been said goes first
    assert say({1: (False, 45), 2: (True, 48)}, 50) is None
    assert say({1: (False, 40), 2: (True, 48)}, 50) == 1   # ten steps later
    assert say({1: (True, 49), 2: (True, 48)}, 50) == 1    # another state: at once
    assert say({}, 50, {1}) == 2 and say({}, 50, {1, 2}) is None
    conf = cs.build_conflict_scenario(5, "mech1", tau_priv=80, delayed_role="fb", seed=1)
    at = next(xy for g, xy, _ in sv.gates_at(sv.level_of(5)))
    assert legal(5, "fb", at, conf, step=10).report is None          # frozen
    assert not legal(5, "wg", at, None, protocol=sv.V32).allows(sv.REPORT)


def test_a_report_opens_no_task_and_is_heard_by_the_other_one_alone():
    q = to.TeacherTaskQueue()
    q.send_primitive("fb", sv.REPORT, 10, group=2, is_open=True)
    assert q.heard == {"fb": None, "wg": None}
    q.deliver(11)
    assert not q.open_tasks and q.heard["wg"] == {"group": 2, "open": True, "step": 11} and q.heard["fb"] is None
    slots = sorted(sv.level_of(5).groups)
    v = to.encode_report(5, q.heard["wg"], 11)
    assert v[slots.index(2)] == 1.0 and np.count_nonzero(v[:8]) == 1 and v[8] == 1.0
    assert to.encode_report(5, q.heard["wg"], 41)[8] == pytest.approx(0.5) and to.encode_report(5, q.heard["wg"], 99)[8] == 0.0
    assert to.encode_report(5, {**q.heard["wg"], "open": False}, 11)[slots.index(2)] == -1.0
    assert not to.encode_report(5, None, 11).any()
    assert to.audit_messages_orphan_rate([[11, 0, 6, 2, -1, 1]])["orphans"] == 0
    assert to.audit_messages_orphan_rate([[11, 0, 6, 2, 4, 1], [12, 0, 6, 2, -1]])["orphans"] == 2


def l5(state, at_gate=True):
    """Level 5, Fireboy at a gate of group 2 that is open or closed."""
    side = se.load_sidecar(5)
    dev = next(d for d in side["devices"] if d.get("group") == 2 and d["role"] != "trigger")
    chars = {"fb": {"x": dev["x"] + (20.0 if at_gate else 600.0), "y": dev["y"]}, "wg": {"x": 60.0, "y": 60.0}}
    rec = {"mechanisms": {"chars": chars, "groups": {}, "devices": [{**dev, "state": state}]}, "state": {}}
    return side, dev, rec


def test_the_text_of_a_report_goes_there_and_back():
    side, dev, rec = l5(True)
    for is_open in (True, False):
        head = sf.format_msg_v3("REPORT", color=se.group_color(2), obj=dev["type"], cell_xy=(int(dev["x"] // 128), int(dev["y"] // 128)),
                                is_open=is_open, tier="L0")
        for p in (sf.parse_header(head), mv.parse_msg_header(head)):
            assert (p["type"], p["open"], p["obj"]) == ("REPORT", is_open, dev["type"])
        got = mv.validate_message(head, "fb", 0, [rec], side)
        assert (got.valid, got.reason) == ((True, "ok") if is_open else (False, "false_report"))
        assert mv.validate_message(head, "fb", 0, [l5(is_open, at_gate=False)[2]], side).reason == "report_not_seen"
        # true, and near enough, but its sender is not told: then it cannot know
        hidden = {"mechanism": "mech2", "hidden": {"fb": {"all": [], "gates": [2]}, "wg": {"all": [], "gates": []}}}
        assert mv.validate_message(head, "fb", 0, [l5(is_open)[2]], side, conflict=hidden).reason == "report_not_seen"
        q = sf.TaskQueue(level=5)
        q.send("fb", head, 0, at=(rec["mechanisms"]["chars"]["fb"]["x"], dev["y"]))
        q.deliver(1)
        assert not q.open and q.heard["wg"]["group"] == 2 and q.heard["wg"]["open"] is is_open and q.said["fb"][2] == (is_open, 0)
        assert head in q.view("wg", 1) and "Last report" not in q.view("wg", 1)
        later = q.view("wg", 9)
        assert "Last report from Fireboy, 8 turns ago: " + head.partition(" ")[2] in later
        assert "Last report" not in q.view("fb", 9)
    with pytest.raises(ValueError, match="is_open"):
        sf.format_msg_v3("REPORT", color="red", obj="gate", cell_xy=(1, 1))
    assert "REPORT" in sf.system_prompt("fb", 5) and "REPORT" not in sf.system_prompt("fb", 5, comm=False)


def test_the_teacher_writes_a_report_that_the_validator_accepts():
    said = 0
    for level in dp.TRAIN_LEVELS:
        side = se.load_sidecar(level)
        for n, dev in enumerate(side["devices"]):
            if dev["role"] == "trigger" or dev.get("group") is None or not sv.level_of(level).groups[dev["group"]].triggers:
                continue
            for state in (0, 1):
                chars = {"fb": {"x": dev["x"] + 10, "y": dev["y"]}, "wg": {"x": 60.0, "y": 60.0}}
                devices = [{**d, "i": i, "state": state} for i, d in enumerate(side["devices"])]
                rec = {"mechanisms": {"chars": chars, "groups": {}, "devices": devices}, "state": {}}
                comm, q = gtd.TeacherComm(level, side, None), sf.TaskQueue(level=level)
                comm.step = 0
                head, info = comm.header("fb", sv.REPORT, rec, q)
                assert sf.parse_header(head)["open"] is bool(state)
                got = mv.validate_message(head, "fb", 0, [rec], side, task_info=info)
                assert got.valid, (level, n, head, got)
                said += 1
    assert said > 100


def test_the_grammar_takes_a_report_only_with_its_state():
    ok = ag.is_valid_sema_msg
    assert ok("REPORT red platform @1,2 open") and ok("REPORT red platform @1,2 closed: seen here")
    assert not ok("REPORT red platform @1,2") and not ok("REPORT red platform @1,2 ajar") and not ok("REPORT #1")
    assert not ok("NEED red platform @1,2 open")


# ---------------------------------------------------------------- weights of before

@pytest.mark.parametrize("cls", [tt.OracleCommMLPActor, tt.OracleCommGRUActor, tt.StrongNoCommGRUActor])
def test_padded_weights_choose_as_before_whatever_the_new_numbers_are(cls):
    import torch

    torch.manual_seed(3)
    old = cls(obs_dim=to.OBS_DIM_V2).eval()
    new = cls(obs_dim=to.OBS_DIM_V3).eval()
    new.load_state_dict(pc33.pad_actor(old.state_dict()))
    x = torch.randn(6, to.OBS_DIM_V2)
    at = to.REPORT_AT
    y = torch.cat([x[:, :at], torch.randn(6, to.REPORT_DIM), x[:, at:]], 1)
    a, b = old(x), new(y)
    assert torch.allclose(a[0], b[0], atol=1e-6)
    if cls is not tt.StrongNoCommGRUActor:                 # that one has no messages at all
        assert torch.allclose(a[1], b[1][:, :6], atol=1e-6) and not b[1][:, 6].any()
    with pytest.raises(ValueError):
        pc33.pad_actor(new.state_dict())


def test_the_bases_are_the_old_files_padded():
    import torch

    new, old = ROOT / "experiments/stage05/teachers_v33_bases", ROOT / "experiments/stage05/teachers_v31"
    for lv in dp.TRAIN_LEVELS:
        for f, src, key in ((f"view/level_{lv:02d}.pt", old, "actor_state_dict"), (f"skill/level_{lv:02d}.raw.pt", old.parent / "teachers", "actor")):
            a, b = (torch.load(d / f, map_location="cpu", weights_only=False) for d in (src, new))
            assert a[key]["fc1.weight"].shape[1] == 384 and b[key]["fc1.weight"].shape[1] == 393
            assert all(torch.equal(v, b[key][k]) for k, v in pc33.pad(a)[key].items())


# ---------------------------------------------------------------- in the game

@game
def test_in_the_game_the_operator_is_near_the_gate_and_not_told():
    """The reference route under Mechanism II: at every step the kernel tells the operator nothing about the gates of the turned group, in
    no field and no legal message, and Python says the same. Its partner is told when it is near."""
    def check(pool, page, level):
        g, near = LISTED[level], {"operator": 0, "partner": 0}
        who = cs.operator_of(level, g)
        rules, nodes = sv.level_of(level), ck.br.serialize_dag_nodes(level)
        kinds = {to.DEVICE_TYPE_CODE[d["type"]] for d in se.load_sidecar(level)["devices"] if d.get("group") == g and d["role"] != "trigger"}
        for theta in "AB":
            conf = cs.build_conflict_scenario(level, "mech2", theta=theta, seed=1)
            env = pool.open(page, level, ck.br.level_seed(level), conflict=conf, jitter_px=(0, 0))
            for t, a in enumerate(ck.REFS[str(level)]["actions"]):
                mech = env.get_step_record()["mechanisms"]
                if mech["terminal"]:
                    break
                bodies = env.bodies()
                for role in le.ROLES:
                    x = np.array(env.teacher_obs(role, t, None, nodes, 300))
                    rows = x[218:358].reshape(20, 7)
                    told = any(r[0] > 0 and int(round(r[6] * 8)) == g and int(round(r[0] * 8)) in kinds for r in rows)
                    at = bodies["chars"][role]
                    by = min(math.dist(at, xy) for grp, xy, _ in sv.gates_at(rules, bodies["devices"], bodies["states"]) if grp == g) <= sv.RADIUS_PX - 1
                    if role == who:
                        assert not told, (level, theta, t)
                        near["operator"] += by
                    elif by:
                        assert told, (level, theta, t)
                        near["partner"] += 1
                env.step(*a)
        return level, near

    rows = []
    with le.LivePool(3) as pool:
        assert not pool.run(list(LISTED), lambda page, lv: check(pool, page, lv), lambda _j, r: rows.append(r) and False)
    assert len(rows) == 5 and all(n["partner"] > 0 for _, n in rows) and sum(n["operator"] for _, n in rows) > 0, rows


def test_a_gate_in_the_rock_is_in_the_picture_of_who_may_see_it():
    """The turned groups of L15 and L17 slide into the rock: the partner's picture shows them there, the operator's never does."""
    import io
    from PIL import Image
    px = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), int)  # noqa: E731
    root = "() => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState(); return [s.root.children.length, s.game.layers.underGround.worldAlpha]; }"
    with le.LivePool(1) as pool:
        for lv, theta, step, role, told in ((15, "B", 7, "fb", True), (15, "B", 24, "wg", False), (17, "B", 24, "wg", True), (17, "A", 240, "fb", False)):
            conflict = cs.build_conflict_scenario(lv, "mech2", theta=theta, seed=1)
            env = pool.open(0, lv, ck.br.level_seed(lv), conflict=conflict, jitter_px=(0, 0))
            for a in ck.REFS[str(lv)]["actions"][:step]:
                env.step(*a)
            n = next(k for k, (g, trigger, _) in enumerate(sv.level_of(lv).devices) if g == LISTED[lv] and not trigger)
            b, was = env.bodies(), env._call(root)
            assert b["states"][n] and math.dist(b["chars"][role], b["devices"][n]) <= sv.RADIUS_PX        # open, near enough
            shown = px(env.capture_dual_frames(role)[0])
            assert env._call(root) == was                  # the game is as it was
            env._call(ck.TAKE_OUT_JS, [n, True])
            env._frames = None
            without = px(env.capture_dual_frames(role)[0])
            env._call(ck.TAKE_OUT_JS, [n, False])
            changed = int((np.abs(shown - without).max(2) > 24).sum())
            assert changed > 100 if told else changed == 0, (lv, role, changed)
