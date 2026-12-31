"""The teacher's messages are drawn from the legal ones at the temperature it was selected with. One implementation for the data
generation, its twins, DAgger and VoI; the random numbers depend on the episode, the step and the role only."""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import dagger_rewind as dr  # noqa: E402
import cot_aim  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import pack_sft as ps  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_sft as ts  # noqa: E402
import voi_offline as vo  # noqa: E402
from test_data_sft_dagger_v3 import _make_level5_sidecar  # noqa: E402
from test_unlabelled_messages import ASK, _env, _header  # noqa: E402

SIDE = _make_level5_sidecar()


def _out(p_ask, first=None):
    probs = [1.0 - p_ask, p_ask, 0.0, 0.0, 0.0, 0.0]
    return {"action_probs": [0.91] + [0.01] * 9, "comm_id": int(p_ask > 0.5) if first is None else first,
            "message_probs": probs, "message_temperature": 0.5}


def _teacher(p_ask):
    """Both ask with probability p_ask while they have no open task."""
    return lambda role, rec, q, t: _out(0.0 if any(k["from"] == role for k in q.open.values()) else p_ask)


def _episode(tmp_path, teacher, seed=1, steps=40, **kw):
    return gtd.collect_episode_from_env(
        _env(), teacher, episode="ep", sidecar=SIDE, frames_dir=tmp_path / "f", cfg=gtd.DataGenConfig(levels=(5,), max_steps_per_ep=steps),
        seed=seed, conflict={"mechanism": "mech1"}, comm_header_fn=_header, **{"collect_twins": False, **kw})


def test_the_probabilities_are_those_of_the_training_kernel():
    """The kernel divides the weights by the temperature, masks what is illegal and draws from the softmax."""
    torch = pytest.importorskip("torch")
    import train_teacher as tt

    torch.manual_seed(0)
    for actor, mode in ((tt.OracleCommMLPActor(obs_dim=393), "oracle_comm"),):
        policy, obs = tt.TeacherPolicy(actor.eval(), mode=mode), np.random.default_rng(0).normal(size=393).astype(np.float32)
        out = policy.act(obs, comm_mask=0b010011)
        for temp in (0.25, 0.5, 1.0):
            flat = s5.at_temperature(policy.actor, temp)
            plain = s5.at_temperature(policy.actor, 0.0)
            head = policy.actor.fc3.weight.numel() + policy.actor.fc3.bias.numel()
            assert np.allclose(np.asarray(flat)[-head:] * temp, np.asarray(plain)[-head:], atol=1e-5)
            z = np.where([1, 1, 0, 0, 1, 0, 0], out.comm_logits / temp, -np.inf)
            want = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
            got = gtd.message_probs(out.comm_logits, temp)
            assert np.allclose(got, want, atol=1e-6) and got[2] == got[3] == got[5] == got[6] == 0.0
        assert gtd.message_probs(out.comm_logits, 0.0) is None and gtd.message_probs(out.comm_logits, None) is None


def test_the_draw_follows_the_probabilities_and_nothing_illegal_is_drawn():
    out = gtd.normalize_teacher_output({**_out(0.0), "message_probs": [0.2, 0.5, 0.0, 0.0, 0.3, 0.0]})
    n = collections.Counter(gtd.draw_message(out, 7, t, "fb") for t in range(4000))
    assert set(n) == {0, 1, 4}
    for c, p in ((0, 0.2), (1, 0.5), (4, 0.3)):
        assert abs(n[c] / 4000 - p) < 4 * math.sqrt(p * (1 - p) / 4000)
    assert gtd.draw_message(out, 7, 5, "fb") == gtd.draw_message(out, 7, 5, "fb")
    assert [gtd.draw_message(out, 7, t, "fb") for t in range(50)] != [gtd.draw_message(out, 7, t, "wg") for t in range(50)]


def test_at_temperature_zero_it_says_its_first_choice():
    out = gtd.normalize_teacher_output({"action_probs": [0.1] * 10, "comm_id": sv.NEED})
    assert {gtd.draw_message(out, s, 0, "fb") for s in range(30)} == {sv.NEED}
    rec = gtd.message_record(out, sv.NEED, 3)
    assert rec["teacher_p_speak"] == 1.0 and rec["message_temperature"] == 0.0


def test_the_label_is_what_was_said_and_the_action_is_not_drawn(tmp_path):
    res = _episode(tmp_path, _teacher(0.3))
    said = [s for s in res["samples"] if s["teacher_said"] == "NEED"]
    assert said and all(s["teacher_first_choice"] == "NONE" for s in said)        # the first choice would never have spoken
    assert all((s["msg"] or s["unlabelled_msg"] or "").startswith(ASK) or s["is_silent_negative"] for s in said)
    assert all(s["ccg10_id"] == 0 for s in res["samples"])
    silent = [s for s in res["samples"] if s["teacher_said"] == "NONE" and s["teacher_p_speak"] > 0]
    assert silent and not any(s["is_silent_negative"] for s in silent)            # a draw of silence is no negative by itself
    assert all(s["teacher_p_speak"] == 0.3 and s["message_temperature"] == 0.5 for s in silent)


def test_an_episode_can_be_played_again(tmp_path):
    a, b, c = (_episode(tmp_path, _teacher(0.3), seed=s) for s in (5, 5, 6))
    assert a["samples"] == b["samples"] and all(s["message_seed"] == "5" for s in a["samples"])
    assert [s["teacher_said"] for s in a["samples"]] != [s["teacher_said"] for s in c["samples"]]


def _twin(tmp_path, teacher, seed):
    env = _env()
    return gtd.generate_counterfactual_twin(
        env, teacher, twin_id="tw", episode="ep", trigger_step=0, sender="fb", msg_a=ASK, msg_b=None, base_queue=sf.TaskQueue(),
        receiver_history=[], receiver_history_hashes=[], sidecar=SIDE, frames_dir=tmp_path / "tw", seed=1, message_seed=seed, fork_horizon=24,
        comm_header_fn=lambda role, *_: (ASK.replace("green", "blue"), {"group": 9}) if role == "wg" else (None, None))


def test_the_branches_of_a_twin_differ_only_by_the_message(tmp_path, monkeypatch):
    monkeypatch.setattr(gtd.mv, "validate_message", lambda *a, **k: gtd.mv.ValidationResult(True, "NEED", "ok"))
    monkeypatch.setattr(gtd, "judge_message", lambda who, msg, *a, **k: gtd.Verdict(msg=msg) if msg else gtd.Verdict())
    spoke = 0
    for seed in range(6):
        twin = _twin(tmp_path, lambda role, rec, q, t: _out(0.25 if role == "wg" else 0.0), seed)      # a teacher deaf to the message
        a, b = ([(s["t"], s["msg"], s["action"], s["cot"], s["teacher_said"]) for s in x] for x in (twin.samples_a, twin.samples_b))
        assert a == b and {s["message_seed"] for s in twin.samples_a + twin.samples_b} == {str(seed)}
        spoke += sum(x[1] is not None for x in a)
    assert spoke


def test_a_twin_goes_on_as_the_episode_did(tmp_path, monkeypatch):
    """The receiver is asked again about the step of the fork: it draws what it drew in the episode."""
    monkeypatch.setattr(gtd.mv, "validate_message", lambda *a, **k: gtd.mv.ValidationResult(True, "NEED", "ok"))
    res = _episode(tmp_path, _teacher(0.5), steps=30, collect_twins=True)
    main = {(s["role"], s["t"]): s for s in res["samples"]}
    assert res["twins"]
    for tw in res["twins"]:
        s = tw.samples_a[0]
        assert s["teacher_said"] == main[s["role"], s["t"]]["teacher_said"]


def test_voi_and_dagger_draw_the_same(monkeypatch, tmp_path):
    calls = []
    real = gtd.draw_message
    monkeypatch.setattr(gtd, "draw_message", lambda out, seed, t, role: calls.append((str(seed), t, role)) or real(out, seed, t, role))
    env = _env()
    decide = vo.teacher_decider(env, _teacher(0.4), _header, 0.0)
    q, rec = sf.TaskQueue(level=5), env.get_step_record()
    said = [decide("fb", rec, q, t, 11)[1] for t in range(40)]
    want = [real(gtd.normalize_teacher_output(_out(0.4)), 11, t, "fb") for t in range(40)]
    assert [m is not None for m in said] == [w != 0 for w in want] and calls[0] == ("11", 0, "fb")
    quiet = vo.teacher_decider(env, _teacher(0.4), _header, 0.0, draw=False)      # the reference of the evaluation matrix
    assert not any(quiet("fb", rec, q, t, 11)[1] for t in range(40))

    calls.clear()
    env = _env()
    env.fb_pos, env.death_at_x_lt = [600.0, 660.0], 120.0
    cfg = dr.DaggerConfig(round_idx=1, levels=(5,), rewind_steps=12, recovery_steps=28, max_vlm_steps=40, max_rewinds_per_ep=1)
    res = dr.run_dagger_episode(env, lambda role, *_: (1, None) if role == "fb" else (0, None), _teacher(0.4), episode="e", sidecar=SIDE,
                                frames_dir=tmp_path / "f", cfg=cfg, seed=7, dag_dist_fn=lambda lv, r, rec: 10.0, comm_header_fn=_header)
    assert calls and all(c[0].startswith("7/") for c in calls)
    assert all(s["message_seed"].startswith("7/") and "teacher_p_speak" in s for s in res["recovery_samples"])


def test_how_often_labels_speak_is_counted():
    row = lambda msg, p, said, **k: {"level": 5, "role": "fb", "current": {"extra": ""}, "cot": "c", "msg": msg, "teacher_p_speak": p,  # noqa: E731
                                     "teacher_may_speak": p > 0, "teacher_first_choice": "NONE", "teacher_said": said, **k}
    s = gtd.speech_stats([row(ASK, 0.25, "NEED"), row(None, 0.25, "NONE"), row(None, 0.0, "NONE", cot="other"),
                          row(None, 0.5, "READY", unlabelled_msg="READY #1", cot="other")])
    assert (s["samples"], s["may_speak"], s["said"], s["p_speak_sum"], s["labelled"], s["unlabelled"], s["other"]) == (4, 3, 2, 1.0, 1, 1, 0)
    assert (s["drew_speech"], s["drew_silence"]) == (2, 0)
    assert (s["situations"], s["mixed_situations"], s["mixed_samples"], s["mixed_spoken"]) == (2, 1, 2, 1)


def test_drawn_silence_is_an_ordinary_step_even_at_the_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(gtd, "_is_at_exit_door", lambda *a: True)
    row = lambda p: [s for s in _episode(tmp_path, _teacher(p))["samples"] if s["teacher_said"] == "NONE"]  # noqa: E731
    could = [s for s in row(0.3) if s["teacher_may_speak"]]
    assert could and not any(s["is_silent_negative"] or s["negative_type"] or s["w_msg"] != 1.0 for s in could)
    assert all(s["key"] == bool(s["current"]["extra"]) for s in could)
    could_not = [s for s in row(0.0)]
    assert could_not and all(s["is_silent_negative"] and s["negative_type"] == "at_exit" for s in could_not)
    # The reasoning says where it is and what it does, never why it is silent.
    assert all(gtd.parse_v3_cot(s["cot"]) and s["cot"].split()[-1].startswith("aim:") for s in could)


def test_old_and_new_pictures_do_not_mix(tmp_path):
    rows = _episode(tmp_path, _teacher(0.0), steps=3)["samples"]
    assert {r["image_version"] for r in rows} == {pc.IMAGES}
    chunks = ps.pack_trajectories(rows)
    assert ts.prompt_of_rows(chunks, ts.DEFAULTS) == pc.V31
    old = [{k: v for k, v in r.items() if k != "image_version"} for r in rows]
    with pytest.raises(pc.PromptMismatch, match="images"):
        ts.prompt_of_rows(ps.pack_trajectories(old), ts.DEFAULTS)
    with pytest.raises(ValueError, match="different versions"):
        ps.pack_trajectories(rows[:2] + old[2:])
    assert {r["cot_version"] for r in rows} == {pc.COT} == {cot_aim.VERSION} and all(r["aim_from"] for r in rows)
    far = [{k: v for k, v in r.items() if k != "cot_version"} for r in rows]                   # the aim was the far goal
    with pytest.raises(pc.PromptMismatch, match="cot"):
        ts.prompt_of_rows(ps.pack_trajectories(far), ts.DEFAULTS)
    with pytest.raises(ValueError, match="different versions"):
        ps.pack_trajectories(rows[:2] + far[2:])
    before = [{**r, "cot_version": "next-cell"} for r in rows]                                  # the way to a goal of the old memory rule
    with pytest.raises(pc.PromptMismatch, match="cot"):
        ts.prompt_of_rows(ps.pack_trajectories(before), ts.DEFAULTS)
    assert cot_aim.VERSION.endswith(s5.MEMORY_RULE)
    mute = [{k: v for k, v in r.items() if k != "message_version"} for r in rows]               # before there was a REPORT
    with pytest.raises(pc.PromptMismatch, match="messages"):
        ts.prompt_of_rows(ps.pack_trajectories(mute), ts.DEFAULTS)
    with pytest.raises(ValueError, match="different versions"):
        ps.pack_trajectories(rows[:2] + mute[2:])
    (tmp_path / pc.FILE).write_text(json.dumps({k: v for k, v in pc.V31.items() if k != "images"}))
    with pytest.raises(pc.PromptMismatch, match="images"):                        # a model trained before
        pc.check_checkpoint(tmp_path, pc.V31, unchecked=True)
    js = (Path(__file__).resolve().parents[1] / "tools/recorder/page_recorder.js").read_text()
    assert f'images: "{pc.IMAGES}"' in js
