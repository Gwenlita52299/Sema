"""Second part of the preparations: the recovery standard of DAgger, the sample size of the VoI gate, teachers with a memory."""
import dataclasses
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
torch = pytest.importorskip("torch")

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import route_plan as rp  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_teacher as tt  # noqa: E402
import voi_estimator as ve  # noqa: E402

try:
    import playwright  # noqa: F401
    NO_GAME = None if (le.GW / "games" / "benchmark").exists() else "third_party games not installed"
except ImportError:
    NO_GAME = "playwright not installed"

# ---------------------------------------------------------------- 1. what counts as a recovery (level 5)

SPAWN = {"fb": (416.0, 860.5), "wg": (832.0, 860.5)}
SIDE = se.load_sidecar(5)


def rec(fb=SPAWN["fb"], wg=SPAWN["wg"], *, air=(), dead=(), groups=None, terminal=None):
    chars = {r: {"x": p[0], "y": p[1], "vx": 0, "vy": 0, "grounded": r not in air, "dying": r in dead, "dead": False}
             for r, p in (("fb", fb), ("wg", wg))}
    game = {k: {"x": chars[r]["x"], "y": chars[r]["y"], "alive": r not in dead} for r, k in (("fb", "player"), ("wg", "watergirl"))}
    return {"state": {"game_state": game}, "mechanisms": {"terminal": terminal, "groups": {"0": 0, "2": 0, "3": 0, **(groups or {})},
                                                        "devices": [], "doors": {}, "chars": chars}}


def places(role):
    """Every place of the level where `role` can stand."""
    grid = rp.graph(5, role, None)[0]
    cells = [(c, r) for r in range(grid.h) for c in range(grid.w) if grid.stand(c, r)]
    return [p for p in (((c + 0.5) * rp.TILE, (r + 1) * rp.TILE - rp.FEET) for c, r in cells) if dr.on_safe_ground(5, rec(**{role: p}), role)]


def gain(role, p):
    g = dr.distance_gain(5, role, rec(), frozenset(), [rec(**{role: p})])
    return -math.inf if g is None else g


def towards_goal(tiles, role="fb"):
    """The place that is closest to `tiles` nearer to the subgoal of `role` than its spawn, but not less."""
    return min((p for p in places(role) if gain(role, p) >= tiles), key=lambda p: gain(role, p))


def judge(kind, steps, *, detail=None, role="fb", start=None, cleared=frozenset(), before=frozenset(), dist=lambda *_a: 10.0, **cfg):
    trig = dr.FailureTrigger(kind, 12, role, detail or {})
    entry = dr.RingMetaEntry(t=0, queue_snap={}, hist_by_role={}, step_rec=start or rec(), cleared=before)
    return dr.judge_recovery(5, trig, entry, steps, cleared, cfg=dr.DaggerConfig(levels=(5,), **cfg), sidecar=SIDE, dag_dist_fn=dist)


def test_progress_is_measured_to_the_goal_of_the_snapshot():
    far = towards_goal(6)
    assert dr.distance_gain(5, "fb", rec(), frozenset(), [rec(fb=far)]) >= 6
    assert dr.distance_gain(5, "fb", rec(fb=far), frozenset(), [rec()]) <= -6
    # Completing the subgoal changes "the current subgoal", and its gate the way there; neither changes what was covered.
    done = rec(fb=far, groups={"3": 1, "2": 1, "0": 1})
    assert dr.distance_gain(5, "fb", rec(), frozenset(), [done]) == dr.distance_gain(5, "fb", rec(), frozenset(), [rec(fb=far)])
    # There and back again is nothing; in the air the last place on the ground counts.
    assert dr.distance_gain(5, "fb", rec(), frozenset(), [rec(fb=far), rec()]) == pytest.approx(0.0)
    assert dr.distance_gain(5, "fb", rec(), frozenset(), [rec(), rec(fb=far, air=("fb",))]) == pytest.approx(0.0)
    assert dr.distance_gain(5, "fb", rec(), frozenset(), [rec(fb=far, air=("fb",))]) is None


def test_nobody_gains_more_than_they_moved():
    for dx in range(-600, 700, 8):
        for dy in (0, -64, -192, -300):
            g = dr.distance_gain(5, "fb", rec(), frozenset(), [rec(fb=(416.0 + dx, 860.5 + dy))])
            assert g is None or g <= math.hypot(dx, dy) / 32 + 1e-9


def test_alive_and_out_of_trouble_is_not_enough():
    steps = [rec()] * 30
    reasons, detail = judge("pool_death", steps, detail={"died": ["fb"]})
    assert reasons == ["no_progress"] and detail["new_nodes"] == []
    d = dr.DaggerConfig().min_progress_tiles
    assert judge("pool_death", [rec(fb=towards_goal(d))] * 30, detail={"died": ["fb"]})[0] == []
    assert judge("pool_death", [rec(fb=towards_goal(d))] * 30, detail={"died": ["fb"]}, min_progress_tiles=d + 5)[0] == ["no_progress"]
    # One who comes closer does not make up for the other who runs away by as much.
    there = rec(wg=towards_goal(d + 2, "wg"))
    assert judge("pool_death", [rec(fb=towards_goal(d))] * 30, start=there, detail={"died": ["fb"]})[0] == ["no_progress"]


def test_a_new_node_is_progress_and_a_repeated_one_is_not():
    steps = [rec()] * 30
    died = {"died": ["fb"]}
    assert judge("pool_death", steps, detail=died, cleared=frozenset({"group3_on"}))[0] == []
    assert judge("pool_death", steps, detail=died, cleared=frozenset({"group3_on"}), before=frozenset({"group3_on"}))[0] == ["no_progress"]
    # Passing the exit door before the mechanisms are done is not progress.
    assert judge("pool_death", steps, detail=died, cleared=frozenset({"exit_fb"}))[0] == ["no_progress"]


def test_what_happens_without_the_teacher_is_not_its_progress():
    """A door that was already opening, or a ride on a platform: the same as for a pair that stands still."""
    trig = dr.FailureTrigger("pool_death", 12, "fb", {"died": ["fb"]})
    entry = dr.RingMetaEntry(t=0, queue_snap={}, hist_by_role={}, step_rec=rec())
    far, door = [rec(fb=towards_goal(8))] * 30, frozenset({"group3_open"})

    def reasons(steps, cleared, idle):
        return dr.judge_recovery(5, trig, entry, steps, cleared, cfg=dr.DaggerConfig(levels=(5,)), sidecar=SIDE, idle=idle)[0]

    here = [rec()] * 30
    assert reasons(here, door, (here, frozenset())) == [] and reasons(here, door, (here, door)) == ["no_progress"]
    assert reasons(far, frozenset(), (here, frozenset())) == [] and reasons(far, frozenset(), (far, frozenset())) == ["no_progress"]


def test_signals_without_a_task_are_counted(tmp_path):
    """The trained teachers say READY without a request. It cannot be sent as text; the takeover says how often."""
    from test_data_sft_dagger_v3 import MockSnapshotEnv, _idle_vlm, _make_level5_sidecar

    def teacher(role, _rec, _q, _t):
        return {"action_probs": [0.91] + [0.01] * 9, "comm_id": gtd.COMM_PRIMITIVES.index("READY") if role == "fb" else 0}

    res = dr.run_dagger_episode(
        MockSnapshotEnv(5), _idle_vlm, teacher, episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path,
        cfg=dr.DaggerConfig(levels=(5,), max_rewinds_per_ep=1), seed=7, dag_dist_fn=lambda *_a: 999.0,
        comm_header_fn=lambda *_a: (None, None))
    assert res["segments"][0].untasked_signals == 30 and res["segments"][0].samples == []


def test_each_trigger_has_its_own_way_to_be_over():
    p = towards_goal(8)
    good = [rec(fb=p)] * 30
    # Pool death: past the moment of the death, and standing.
    died = {"died": ["fb"]}
    assert judge("pool_death", good[:12], detail=died)[0] == ["unresolved:pool_death"]
    assert judge("pool_death", [*good, rec(fb=p, air=("fb",))], detail=died)[0] == ["unresolved:pool_death"]
    # Corridor: back inside for as many steps as it takes to leave it.
    n = [0]

    def back_for(k):
        n[0] = 0

        def dist(_lv, _role, _rec):
            n[0] += 1
            return 999.0 if n[0] <= dr.DEFAULT_CORRIDOR_PERSIST - k else 10.0
        return dist

    assert judge("dag_corridor_deviation", good, dist=back_for(5))[0] == []
    assert judge("dag_corridor_deviation", good, dist=back_for(4))[0] == ["unresolved:dag_corridor_deviation"]
    # Stall: away from the place where it was stuck. The partner's progress does not end it.
    assert judge("stall_no_help", good, detail={"anchor": SPAWN["fb"]})[0] == []
    assert judge("stall_no_help", good, detail={"anchor": SPAWN["wg"]}, role="wg")[0] == ["unresolved:stall_no_help"]
    # Dead end: out of it at the end. Being in one is never a recovery, whatever the trigger was.
    rule = SIDE["softlocks"][0]
    x0, y0, x1, y1 = rule["region"]
    stuck = rec(fb=((x0 + x1) / 2, (y0 + y1) / 2), groups=rule["groups"])
    new = frozenset({"group3_on"})
    assert judge("softlock", good, detail={})[0] == []
    assert judge("softlock", [*good, stuck], cleared=new)[0] == ["softlock", "unresolved:softlock"]
    assert judge("pool_death", [*good, stuck], detail=died, cleared=new)[0][0] == "softlock"


def test_corridor_is_the_way_of_the_reference_run():
    way = dr.reference_route(5)
    assert dr.route_distance([(0, 0), (100, 0), (100, 50)], (50, 30)) == pytest.approx(30)      # between two points of the way
    assert dr.route_distance([(0, 0), (100, 0), (100, 50)], (130, 90)) == pytest.approx(50)     # past its end
    assert {r: way[r][0] for r in SPAWN} == {r: pytest.approx(SPAWN[r], abs=8) for r in SPAWN}
    far = max(places("fb"), key=lambda p: dr.route_distance(way["fb"], p))
    assert dr.route_distance(way["fb"], far) > dr.DEFAULT_CORRIDOR_THRESH_PX

    def alarms(steps, conflict=None):
        det = dr.FailureDetector(5, corridor_off=dr.corridor_reference(5, conflict) is not None)
        return [x.trigger_type for t, s in enumerate(steps) if (x := det.update(t, s)) is not None]

    # The whole reference raises none; five steps far from it do, unless the gates start the other way round.
    assert alarms([rec(*p) for p in zip(way["fb"], way["wg"])][:20]) == []
    assert "dag_corridor_deviation" in alarms([rec(fb=far)] * 5) and alarms([rec(fb=far)] * 4) == []
    flipped = cs.build_conflict_scenario(5, "mech2", theta="B", seed=0)
    assert dr.corridor_reference(5, flipped) == "theta_B" and alarms([rec(fb=far)] * 5, flipped) == []
    assert dr.corridor_reference(5, cs.build_conflict_scenario(5, "mech2", theta="A", seed=0)) is None
    assert dr.corridor_reference(9, None) == "level_without_reference"       # won in another way too often, see corridor.json
    chosen = json.loads((dr.ROOT / "experiments/train_prep/corridor.json").read_text())
    assert (chosen["threshold_px"], set(chosen["levels_without_reliable_reference"])) == (dr.DEFAULT_CORRIDOR_THRESH_PX, dr.CORRIDOR_OFF_LEVELS)
    # The takeover is judged by the same distance.
    trig, entry = dr.FailureTrigger("dag_corridor_deviation", 12, "fb"), dr.RingMetaEntry(t=0, queue_snap={}, hist_by_role={}, step_rec=rec())
    kw = dict(cfg=dr.DaggerConfig(levels=(5,)), sidecar=SIDE)
    done = frozenset({"group3_on"})
    assert dr.judge_recovery(5, trig, entry, [rec()] * 30, done, **kw)[0] == []
    assert dr.judge_recovery(5, trig, entry, [rec(fb=far)] * 30, done, **kw)[0] == ["unresolved:dag_corridor_deviation"]


def test_rejections_are_counted_by_reason(tmp_path, monkeypatch):
    """collect_recoveries writes every takeover with its reasons, and only usable segments as samples."""
    def seg(outcome, reasons, n):
        return dr.RecoverySegment("s", 1, 5, "e", dr.FailureTrigger("pool_death", 9, "fb"), 0, 9, 25, outcome,
                                  [{"id": f"{outcome}{i}"} for i in range(n)], 0, reject_reasons=reasons, judgement={"new_nodes": []})

    segs = [seg("recovered", [], 2), seg("success", [], 2), seg("death", ["death"], 0),
            seg("not_recovered", ["unresolved:pool_death", "no_progress"], 0), seg("not_recovered", ["no_progress"], 0)]

    class Pool:
        def __init__(self, *_a, **_k): pass
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def open(self, *_a, **_k): return SimpleNamespace(level=5)

        def run(self, jobs, play, on_result):
            for j in jobs:
                on_result(j, play(0, j))
            return 0

    monkeypatch.setattr(le, "LivePool", Pool)
    monkeypatch.setattr(dr, "run_dagger_episode", lambda *_a, **_k: {
        "episode": "e", "level": 5, "vlm_outcome": "pool_death", "corridor_off": "theta_B", "triggers": [{"trigger_type": "pool_death"}] * 5, "segments": segs,
        "recovery_samples": [s for x in segs for s in x.samples]})
    s = dr.collect_recoveries(dr.DaggerConfig(levels=(5,), output_dir=str(tmp_path / "o")), lambda *_a: (None, None), lambda *_a: None,
                              max_episodes=1)
    assert (s["takeovers"], s["accepted"], s["acceptance_rate"], s["samples"]) == (5, 2, 0.4, 4)
    assert s["rejected"] == {"death": 1, "unresolved:pool_death": 1, "no_progress": 1}
    assert s["all_reject_reasons"]["no_progress"] == 2
    row = json.loads((tmp_path / "o" / "episodes.jsonl").read_text())
    assert s["episodes_without_corridor_trigger"] == {"theta_B": 1}
    assert [x["reasons"] for x in row["segments"]] == [x.reject_reasons for x in segs]


# ---------------------------------------------------------------- 2. sample size of the VoI gate

def event(ep, i, gain, level=None, pred=None):
    def b(extra):
        return ve.BranchRollout(seed=0, rewards=[extra], values=[0.0], dones=[True], tau_event=1, full_episode_return=extra)

    return ve.CalibrationEvent(event_id=f"{ep}/{i:04d}/fb", level=level or cs.TRAIN_LEVELS[ep_no(ep) % 12], sender="fb", emit_step=i,
                               msg_text="", deliver_branches=[b(gain if pred is None else pred)], drop_branches=[b(0.0)], delta_j_inf=gain)


def ep_no(ep):
    return int(ep.lstrip("abcdefghijklmnopqrstuvwxyz"))


def events(n, prefix="s", per=5, **kw):
    return [event(f"{prefix}{k // per}", k % per, 1.0 + 0.01 * k if k % 2 else -1.0 - 0.01 * k, **kw) for k in range(n)]


def gate(score, **kw):
    return ve.run_offline_calibration_gate(score, select_events=events(10, "h"), cfg=ve.VoIConfig(bootstrap_resamples=200), **kw)


def test_gate_needs_200_events_with_an_effect_from_12_levels():
    zeros = [event(f"z{k}", 0, 0.0) for k in range(300)]
    few, enough = gate(events(199) + zeros), gate(events(200) + zeros)
    assert (few.passed, few.status, few.to_dict()["verdict"]) == (None, "insufficient", "样本不足，未判定")
    assert (few.n_events, few.n_effect_events, few.n_zero_events, few.n_effect_levels) == (499, 199, 300, 12)
    assert (enough.passed, enough.status) == (True, "passed")
    # The levels have to come from the events that count.
    one_level_short = [e if e.level != cs.TRAIN_LEVELS[11] else dataclasses.replace(e, level=cs.TRAIN_LEVELS[0]) for e in events(400)]
    res = gate(one_level_short + zeros)
    assert (res.status, res.n_effect_levels) == ("insufficient", 11)
    # Too little data never turns into a failure either.
    wrong = [event(f"s{k}", 0, 1.0, pred=-1.0) for k in range(20)]
    assert gate(wrong).passed is None
    assert gate([]).status == "insufficient"
    with pytest.raises(Exception, match="(?i)holdout"):
        gate(events(5, level=10))


def test_gate_refuses_episodes_used_twice():
    score, select, fit = events(20), events(10, "h"), events(10, "f")
    import critic_ccg as cc

    critic = cc.CCGPrivilegedCritic(state_dim=96, hidden_dim=8)
    kw = dict(critic=critic, calibrate_critic_steps=1)
    for bad in (dict(select_events=score[:1]), dict(select_events=select, fit_events=score[:1], **kw),
                dict(select_events=select, fit_events=select[:1], **kw)):
        with pytest.raises(ValueError, match="episodes used both"):
            ve.run_offline_calibration_gate(score, **bad)
    with pytest.raises(ValueError, match="fit_events"):
        ve.run_offline_calibration_gate(score, select_events=select, **kw)
    with pytest.raises(ValueError, match="select_events"):
        ve.run_offline_calibration_gate(score)
    # A critic that comes already fitted brings its episodes with it.
    s = np.zeros(96, np.float32)
    fit = [dataclasses.replace(e, s_tilde_deliver=s, s_tilde_drop=s) for e in fit]
    ve.fit_offline_critic(fit, critic, ve.VoIConfig(), 1)
    with pytest.raises(ValueError, match="fit this critic earlier"):
        ve.run_offline_calibration_gate(fit, select_events=select, critic=critic)


def test_h_star_is_chosen_without_the_scored_episodes():
    """H = 1 is right on the episodes for the selection and wrong on the scored ones: the gate fails, it does not switch."""
    def ev(ep, i, gain, late):
        r = [0.0, gain] if late else [gain, 0.0]
        mk = lambda x: ve.BranchRollout(seed=0, rewards=x, values=[0.0, 0.0], dones=[False, True], tau_event=2)  # noqa: E731
        off = -0.2 * gain if late else 0.0                 # what H = 1 sees
        return ve.CalibrationEvent(f"{ep}/{i:04d}/fb", cs.TRAIN_LEVELS[ep_no(ep) % 12], "fb", i, "", [mk([r[0] + off, r[1]])],
                                   [mk([0.0, 0.0])], gain)

    val = lambda k: (1 if k % 2 else -1) * (1 + 0.01 * k)  # noqa: E731
    score = [ev(f"s{k // 5}", k % 5, val(k), True) for k in range(240)]
    select = [ev(f"h{k // 5}", k % 5, val(k), False) for k in range(40)]
    res = ve.run_offline_calibration_gate(score, select_events=select, cfg=ve.VoIConfig(horizons=(1, 2), bootstrap_resamples=50))
    assert res.selected_h_star == 1 and res.passed is False
    assert res.per_horizon["2"].passes_gate is True


def test_intervals_resample_episodes_not_messages():
    # 10 episodes of 20 messages, each episode all right or all wrong: 200 messages, but only 10 independent draws.
    evs = [event(f"s{e}", i, 1.0 + 0.01 * i, pred=1.0 if e % 2 else -1.0) for e in range(10) for i in range(20)]
    m = gate(evs).per_horizon["8"]
    lo, hi = m.sign_accuracy_ci95
    assert m.sign_accuracy == 0.5 and lo <= 0.2 and hi >= 0.8
    alone = [dataclasses.replace(e, event_id=f"s{k}/0000/fb") for k, e in enumerate(evs)]
    lo2, hi2 = gate(alone).per_horizon["8"].sign_accuracy_ci95
    assert hi2 - lo2 < 0.2 < hi - lo
    assert m.spearman_rho_ci95[0] <= m.spearman_rho <= m.spearman_rho_ci95[1]
    assert gate(evs[:20]).per_horizon["8"].sign_accuracy_ci95 is None      # one episode has no spread between episodes


def test_the_point_estimate_decides_not_the_interval():
    evs = [event(f"s{k // 4}", k % 4, g, pred=-g if k < 56 else g) for k in range(400) for g in [(1 if k % 2 else -1) * (1 + 0.01 * k)]]
    cfg = ve.VoIConfig(horizons=(8,), spearman_threshold=0.0, bootstrap_resamples=300)
    res = ve.run_offline_calibration_gate(evs, cfg=cfg)
    lo, hi = res.per_horizon["8"].sign_accuracy_ci95
    assert res.per_horizon["8"].sign_accuracy == pytest.approx(0.86) and lo < 0.85 < hi and res.passed is True
    worse = [dataclasses.replace(e, delta_j_inf=-e.delta_j_inf) if 56 <= k < 61 else e for k, e in enumerate(evs)]
    assert ve.run_offline_calibration_gate(worse, cfg=cfg).passed is False


def test_ranks_agree_with_the_point_estimate():
    x, y = [3.0, 1.0, 1.0, 2.0, 5.0], [1.0, 2.0, 2.0, 0.0, 9.0]
    assert np.corrcoef(ve._ranks(np.array(x)), ve._ranks(np.array(y)))[0, 1] == pytest.approx(ve.spearman_rank_corr(x, y))


def test_split_puts_every_level_on_the_scoring_side():
    import voi_offline as vo

    evs = [event(f"L{lv:02d}v{k}", 0, 1.0, level=lv) for lv in cs.TRAIN_LEVELS for k in range(2)]
    sets = vo.split_episodes(evs)
    names = {k: {ve.episode_of(e) for e in v} for k, v in sets.items()}
    assert not (names["fit"] & names["score"] or names["select"] & names["score"] or names["fit"] & names["select"])
    assert {e.level for e in sets["score"]} == set(cs.TRAIN_LEVELS)


# ---------------------------------------------------------------- 3. teachers with messages, with and without a memory

ACTORS = {"oracle_comm": tt.OracleCommMLPActor, "oracle_comm_gru": tt.OracleCommGRUActor, "strong_no_comm": tt.StrongNoCommGRUActor}


def teacher(mode, seed=0, **meta):
    torch.manual_seed(seed)
    return tt.TeacherPolicy(ACTORS[mode](), None, mode=mode, device="cpu", metadata=meta)


def save(root, fam, level, best, *, seed=0, done=True, mode=None, **meta):
    p = root / fam / f"level_{level:02d}.pt"
    teacher(mode or fam, seed, level=level, family=fam, horizon=300 + level, temperature=0.5, **{"comm": True, "protocol": sv.PROTOCOL, "memory_rule": s5.MEMORY_RULE, "scenario_rule": s5.SCENARIO_RULE, **meta}).save_checkpoint(p, export_blob=False)
    p.with_suffix(".json").write_text(json.dumps({"best": best}))
    if done:
        p.with_suffix(".done").write_text("{}")
    return p


def test_every_level_gets_the_better_of_the_two_teachers(tmp_path):
    for lv, mlp, gru in ((1, 0.9, 0.8), (4, 0.7, 0.75), (5, 0.7, 0.7)):
        save(tmp_path, "oracle_comm", lv, mlp, seed=lv)
        save(tmp_path, "oracle_comm_gru", lv, gru, seed=lv)
    make = gtd.load_teacher(tmp_path, levels=[1, 4, 5])
    assert {k: v["mode"] for k, v in make.manifest.items()} == {"1": "oracle_comm", "4": "oracle_comm_gru", "5": "oracle_comm"}
    assert [make.horizon(lv) for lv in (1, 4, 5)] == [301, 304, 305]
    assert len({v["sha256"] for v in make.manifest.values()}) == 3
    with pytest.raises(ValueError, match="no teacher was loaded"):
        make.horizon(7)
    with pytest.raises(SystemExit, match="level 7"):
        gtd.load_teacher(tmp_path, levels=[1, 7])
    # A family that is still being trained is not silently left out of the comparison.
    save(tmp_path, "oracle_comm", 6, 0.5)
    save(tmp_path, "oracle_comm_gru", 6, 0.9, done=False)
    with pytest.raises(SystemExit, match="partial"):
        gtd.load_teacher(tmp_path, levels=[6])
    assert gtd.load_teacher(tmp_path, levels=[6], allow_partial=True).manifest["6"]["mode"] == "oracle_comm"


def test_teachers_without_messages_and_of_other_levels_are_refused(tmp_path):
    gru = save(tmp_path, "no_comm_gru", 5, 0.9, mode="strong_no_comm", comm=False)
    mlp = save(tmp_path, "no_comm_mlp", 5, 0.9, mode="oracle_comm", comm=False)     # an oracle_comm network by its mode
    for p in (gru, mlp):
        with pytest.raises(SystemExit, match="without messages"):
            gtd.load_teacher(p, levels=[5])
    ok = save(tmp_path, "oracle_comm_gru", 5, 0.9)
    assert gtd.load_teacher(ok, levels=[5]).manifest["all"]["mode"] == "oracle_comm_gru"
    with pytest.raises(SystemExit, match="trained on level 5"):
        gtd.load_teacher(ok, levels=[5, 6])


class ObsEnv:
    """The part of LiveGameEnv a teacher sees, on made-up observations: they depend on the step and on what was played."""

    def __init__(self, level=5):
        self.level, self.carried, self.path = level, {}, ()
        self.rec, self.saved, self.asked = {}, {}, []

    def get_step_record(self):
        return self.rec

    def play(self, a):
        self.path, self.rec = (*self.path, a), {}

    def save(self, k):
        self.saved[k] = (self.path, self.rec, self.carried)

    def load(self, k):
        self.path, self.rec, self.carried = self.saved[k]

    def safety_mask(self, _role):
        return [True] * 10

    def bodies(self):
        level = sv.level_of(self.level)
        gate = sv.gates_at(level)[0][1]
        return {"chars": {"fb": gate, "wg": gate}, "devices": [xy for *_, xy in level.devices], "states": [0] * len(level.devices)}

    def obs(self, role, path):
        return np.random.default_rng([le.ROLES.index(role), *path, 77]).normal(size=br.OBS_DIM_V3).astype(np.float32)

    def teacher_obs(self, role, t, _queue, _nodes, _max=300):
        assert t == len(self.path)
        return self.obs(role, self.path)


def from_scratch(policy, env, role, path):
    """Probabilities after feeding the whole history of `path` to the network, starting with an empty memory."""
    h = policy.init_hidden(1)
    for k in range(len(path) + 1):
        out = policy.act(env.obs(role, path[:k]), hidden=h)
        h = out.hidden
    return out


def test_hidden_state_follows_rewinds_forks_and_repeated_questions():
    policy, env, q = teacher("oracle_comm_gru"), ObsEnv(), sf.TaskQueue()
    fn = gtd.make_teacher_policy_fn(policy, 5, env=env)

    def check(role, ask=fn):
        out = ask(role, env.rec, q, len(env.path))
        if out is not None:
            np.testing.assert_array_equal(out.action_logits, from_scratch(policy, env, role, env.path).action_logits)
            legal = out.comm_logits > -1e8                 # nobody has asked for anything: NONE, NEED, and REPORT of the gate it stands at
            assert legal.tolist() == [True, True, False, False, False, False, True]
            np.testing.assert_array_equal(out.comm_logits[legal], from_scratch(policy, env, role, env.path).comm_logits[legal])

    for a in range(6):
        [check(r) for r in le.ROLES]
        if a == 3:
            env.save("fork")                               # as in a twin: both roles have been asked about this step already
        env.play(a)
    for branch in (7, 8):                                  # two branches from the fork, then the episode goes on from there
        env.load("fork")
        for _ in range(4):
            [check(r) for r in le.ROLES]
            env.play(branch)
    env.load("fork")
    [check(r) for r in le.ROLES]
    # Somebody else plays; the teacher only looks.
    for a in (1, 2, 3):
        env.play(a)
        [fn.observe(r, env.rec, q, len(env.path)) for r in le.ROLES]
    env.play(4)
    [check(r) for r in le.ROLES]
    # A step it has not seen is an error, not an empty memory.
    env.play(5)
    env.play(6)
    with pytest.raises(ValueError, match="observe"):
        fn("fb", env.rec, q, len(env.path))
    env.carried = {}
    with pytest.raises(ValueError, match="observe"):
        fn("fb", env.rec, q, len(env.path))
    with pytest.raises(ValueError, match="memory"):
        gtd.make_teacher_policy_fn(policy, 5)


def test_one_request_at_a_time_and_ten_steps_between_two_about_the_same_thing():
    """strict-v3. (Before, a teacher could ask again every 10 steps while its request was open, and the text queue filled up.)"""
    comm, q = gtd.TeacherComm(5, SIDE), sf.TaskQueue(level=5)
    r, beyond = rec(fb=(430.0, 330.0)), rec(fb=(640.0, 433.0))
    said = []
    for t in range(25):
        q.deliver(t)
        comm.step = t
        if t == 4:
            assert comm.header("fb", 4, r, q) == (None, None)            # not yet past the gate, at (576, 433)
            h, info = comm.header("fb", 4, beyond, q)
            assert (h, info["group"], info["origin_pos"], info["from"]) == ("RELEASE #1", 0, (430.0, 330.0), "fb")
            q.send("fb", h, t, about=info, at=(640.0, 433.0))
            continue
        h, info = comm.header("fb", 1, r, q)
        if h:
            assert info["xy"] == comm.rules.trigger(info["group"])       # the lever, not the gate in the way
            assert h.split()[2] != "lever"
            q.send("fb", h, t, about=info, at=(430.0, 330.0))
            said.append(t)
    assert said == [0, 10] and list(q.open) == [2] and len(comm.page_queue(q)["open"]) == 1


@pytest.mark.skipif(NO_GAME is not None, reason=str(NO_GAME))
def test_production_path_is_the_training_kernel():
    import check_teacher_parity as cp

    with le.LivePool(1) as pool:
        for mode in ("oracle_comm", "oracle_comm_gru"):
            p = teacher(mode, seed=3, horizon=420, temperature=0.5)
            res = cp.compare(pool, 0, p, 5, cp.scenarios(5)[{"oracle_comm": 0, "oracle_comm_gru": 2}[mode]], steps=60)
            assert res["ok"], res
            assert res["live"]["messages_sent"] > 0


@pytest.mark.skipif(NO_GAME is not None, reason=str(NO_GAME))
def test_takeover_with_a_memory_in_the_game(tmp_path):
    """A VLM that stands still is taken over twice. Whenever the teacher is asked, it has the memory it would have had, had it
    watched this episode from the start: the observations of the abandoned steps are gone, those before the rewind are not."""
    policy = teacher("oracle_comm_gru", seed=2)
    asked, checked = {}, [0]
    with le.LivePool(1) as pool:
        env = pool.open(0, 5, br.level_seed(5))
        look, act = env.teacher_obs, policy.act

        def teacher_obs(role, t, *a):
            asked[role, t] = look(role, t, *a)
            asked["now"] = role, t
            return asked[role, t]

        def spy(obs, **kw):
            role, t = asked["now"]
            h = policy.init_hidden(1)
            for k in range(t):
                h = act(asked[role, k], hidden=h).hidden
            assert torch.equal(h, kw["hidden"])
            checked[0] += 1
            return act(obs, **kw)

        env.teacher_obs, policy.act = teacher_obs, spy
        fn = gtd.make_teacher_policy_fn(policy, 5, env=env)
        res = dr.run_dagger_episode(env, lambda *_a: (0, None), fn, episode="e", sidecar=SIDE, frames_dir=tmp_path, seed=1,
                                    cfg=dr.DaggerConfig(levels=(5,), recovery_steps=25, max_vlm_steps=80))
    assert [s.trigger.trigger_type for s in res["segments"]][:1] == ["stall_no_help"]
    assert checked[0] >= 2 * (26 + 25)
    for s in res["segments"]:
        assert bool(s.samples) == (s.teacher_outcome in dr.USABLE_OUTCOMES) == (not s.reject_reasons)
