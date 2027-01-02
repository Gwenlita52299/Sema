"""Weights of the REPORT trial are for smoke runs: off by default, marked, and refused by packing, SFT and RL. And REPORTs are judged
with the scenario of their episode."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import behavior_metrics as bm  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import matrix_runner as mr  # noqa: E402
import pack_sft as ps  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sidecar_events as se  # noqa: E402
import smoke_models as sm  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_grpo as tg  # noqa: E402
import train_teacher as tt  # noqa: E402

TRIAL = {"protocol": "strict-v3.2+report-trial", "memory_rule": s5.MEMORY_RULE}


def weights(path: Path, **meta) -> Path:
    policy = tt.TeacherPolicy(tt.OracleCommMLPActor(), None, mode="oracle_comm", device="cpu", metadata={"level": 15, "comm": True, **meta})
    return policy.save_checkpoint(path, export_blob=False)


def test_trial_weights_need_the_flag_and_are_marked(tmp_path):
    p = weights(tmp_path / "level_15.pt", **TRIAL)
    with pytest.raises(SystemExit, match="report-trial"):
        gtd.load_teacher(p, levels=[15])
    make = gtd.load_teacher(p, levels=[15], trial=True)
    assert make.not_for_training and make.manifest["all"]["trial"] and make.manifest["all"]["protocol"] == TRIAL["protocol"]


def test_the_flag_excuses_nothing_else(tmp_path):
    for i, (meta, why) in enumerate((({**TRIAL, "protocol": sv.OLD_PROTOCOL}, "only for replays"), ({**TRIAL, "memory_rule": "own-sight-v3"}, "memory rule"),
                                     ({**TRIAL, "scenario_rule": "another"}, "only for replays"), ({**TRIAL, "comm": False}, "without messages"),
                                     ({**TRIAL, "level": 17}, "trained on level 17"),
                                     ({"protocol": sv.PROTOCOL, "memory_rule": s5.MEMORY_RULE}, "scenarios of None"))):
        with pytest.raises(SystemExit, match=why):
            gtd.load_teacher(weights(tmp_path / f"{i}.pt", **meta), levels=[15], trial=True)
    full = weights(tmp_path / "ok.pt", protocol=sv.PROTOCOL, memory_rule=s5.MEMORY_RULE, scenario_rule=s5.SCENARIO_RULE)
    assert not gtd.load_teacher(full, levels=[15]).not_for_training
    assert gtd.load_teacher(full, levels=[15], trial=True).not_for_training      # the flag alone makes it a smoke run


def test_the_random_teacher_of_the_smoke_runs_loads(tmp_path):
    sm.random_teacher(tmp_path / "t.pt", 0)
    assert gtd.load_teacher(tmp_path / "t.pt", levels=[5]).not_for_training


def test_packing_refuses_smoke_rows(tmp_path):
    (tmp_path / "stage1_main.jsonl").write_text(json.dumps({"not_for_training": True, "level": 15}) + "\n")
    with pytest.raises(SystemExit, match="not_for_training"):
        ps.main([str(tmp_path), "--pack-chunks", "--no-tar"])
    assert not list(tmp_path.glob("packed*"))


def test_rl_refuses_weights_of_smoke_data(tmp_path):
    ckpt = tmp_path / "sft"
    ckpt.mkdir()
    pc.write(ckpt, {**pc.V31, pc.SMOKE: True})
    cfg = tg.TrainGRPOConfig(model=str(ckpt), ref_model=str(ckpt), stage="ctde_ccg", use_ccg10=True, rollout_env="live",
                             output_dir=str(tmp_path / "rl"), device="cpu")
    with pytest.raises(SystemExit, match="smoke-run data"):
        tg.run_training(cfg)
    assert not (tmp_path / "rl").exists()


def report_episode(level, mechanism_theta, sender_is_operator, said_open=None):
    """One REPORT about the gate of the group that may be turned round, by somebody who stands at it."""
    conflict = cs.build_conflict_scenario(level, mechanism="mech2", theta=mechanism_theta, seed=3)
    group = cs.select_mech2_flip_group(level)[0]
    side = se.load_sidecar(level)
    gate = next(d for d in side["devices"] if d.get("group") == group and d.get("role") == "receiver")
    operator = cs.operator_of(level, group)
    sender = operator if sender_is_operator else {"fb": "wg", "wg": "fb"}[operator]
    is_open = mechanism_theta == "B"                       # nobody has touched the lever: turned round, the gate stands open
    said = is_open if said_open is None else said_open
    msg = f"REPORT {se.group_color(group)} {gate['type']} @{int(gate['x'] // 128)},{int(gate['y'] // 128)} {'open' if said else 'closed'}"
    pos = {r: {"x": gate["x"], "y": gate["y"]} for r in ("fb", "wg")}
    step = {"t": 0, "pos": pos, "mech": {"groups": {str(group): 0}}, "fb": {"msg": None}, "wg": {"msg": None}}
    step[sender] = {"msg": msg}
    return {"level": level, "outcome": "timeout", "steps": 1, "steps_log": [step], "conflict": conflict.to_dict()}


@pytest.mark.parametrize("theta", ["A", "B"])
@pytest.mark.parametrize("level", [15, 17, 21, 27, 31])
def test_the_matrix_judges_reports_with_the_scenario(level, theta):
    def audit(**kw):
        ep = report_episode(level, theta, **kw)
        rec = mr.to_record(ep, baseline="sema", mechanism="mech2", seed=0, level=level, tok=None)
        return bm.mech_validator_audit(rec.raw_episode)["reports"], rec.grounding_pass_rate

    assert audit(sender_is_operator=False) == ({"total": 1, "wrong_state": 0, "not_seen": 0}, 1.0)
    assert audit(sender_is_operator=False, said_open=theta == "A") == ({"total": 1, "wrong_state": 1, "not_seen": 0}, 0.0)
    assert audit(sender_is_operator=True) == ({"total": 1, "wrong_state": 0, "not_seen": 1}, 0.0)


def test_a_matrix_whose_cap_ends_inside_the_prefix_is_refused(tmp_path):
    c = {"levels": [27], "mechanisms": ["mech2"], "seeds": [0], "teacher": "t", "models": {b: "m" for b in mr.BASELINES}, "prefix": {"27": ["e.json", 27]}}
    for cap, ok in ((8, False), (27, False), (35, True), (None, True)):
        (tmp_path / "c.json").write_text(json.dumps({**c, "cap": cap}))
        if ok:
            assert mr.load_config(tmp_path / "c.json", False)["cap"] == cap
        else:
            with pytest.raises(SystemExit, match="prefix"):
                mr.load_config(tmp_path / "c.json", False)


def test_the_record_of_a_teacher_episode_says_its_scenario(tmp_path, monkeypatch):
    """Without it a REPORT of the oracle_comm arm is judged as if no group were turned round and nothing hidden."""
    import contextlib
    from types import SimpleNamespace

    import eval_matrix as em
    import live_env
    import voi_offline as vo

    make = lambda env, conflict: (None, None)  # noqa: E731
    make.manifest, make.horizon = {"all": {"path": "t.pt"}}, lambda level: 5
    monkeypatch.setattr(gtd, "load_teacher", lambda *a, **kw: make)
    monkeypatch.setattr(live_env, "LivePool", lambda n: contextlib.nullcontext(SimpleNamespace(open=lambda *a, **kw: SimpleNamespace(level=27))))
    monkeypatch.setattr(vo, "play_episode", lambda *a, **kw: ([], {"outcome": "timeout", "steps": 0, "steps_log": []}))
    (tmp_path / "episodes").mkdir()
    specs = [(f"oracle_{k}", em.MatrixCellSpec("oracle_comm", "mech2", 0, 27), k) for k in (0, 1)]
    done = mr.play_teacher({"cap": None, "teacher": "t", "trial_teachers": True}, specs, tmp_path)
    assert all(ep["conflict"] == specs[0][1].to_conflict_config().to_dict() and ep["conflict"]["hidden"] for ep in done.values())
