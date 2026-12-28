"""A teacher's message that a student must not learn: the partner hears it, as in training, and the step teaches nothing about
speaking, neither the message nor silence. One rule for the data generation, DAgger and the VoI measurement."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import dagger_rewind as dr  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import pack_sft as ps  # noqa: E402
import sema_format as sf  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_sft as ts  # noqa: E402
import voi_offline as vo  # noqa: E402
from test_data_sft_dagger_v3 import FakeProcessor, MockSnapshotEnv, _make_level5_sidecar  # noqa: E402

ASK, ZONE = "NEED green platform @5,4", {"x": 700.0, "y": 624.0, "side_before": "left"}


def _env() -> MockSnapshotEnv:
    env = MockSnapshotEnv(5)
    env.fb_pos, env.wg_pos = [640.0, 624.0], [820.0, 860.0]
    return env


def _teacher(script: dict[int, int]):
    """Fireboy says script[t] at step t; nobody moves."""
    return lambda role, rec, q, t: {"action_probs": [0.91] + [0.01] * 9, "comm_id": script.get(t, 0) if role == "fb" else 0}


def _header(role, comm_id, rec, q, _sidecar):
    if comm_id == sv.NEED:
        return ASK, {"group": 2, "key": f"{role}:2"}
    n = q.task_for(role, gtd.COMM_PRIMITIVES[comm_id])
    return (None, None) if n is None else (f"{gtd.COMM_PRIMITIVES[comm_id]} #{n}", {"group": 2, "zone": ZONE, "key": f"{role}:release"})


def _episode(tmp_path, script, steps=6, **rules):
    return gtd.collect_episode_from_env(
        _env(), _teacher(script), episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path / "f",
        cfg=gtd.DataGenConfig(levels=(5,), max_steps_per_ep=steps), seed=1, conflict={"mechanism": "mech1"}, comm_header_fn=_header,
        collect_twins=False, rules=gtd.MessageRules(**rules))


def test_the_partner_hears_what_is_no_label(tmp_path):
    res = _episode(tmp_path, {0: sv.NEED, 2: sv.RELEASE})  # it did not move: a false RELEASE
    by = {(s["role"], s["t"]): s for s in res["samples"]}
    s = by["fb", 2]
    assert s["unlabelled_msg"].startswith("RELEASE #1") and s["unlabelled_reason"] == "false_release_suppressed"
    assert s["msg"] is None and s["comm_primitive"] == "NONE" and not s["is_silent_negative"] and s["negative_type"] is None
    heard = by["wg", 2 + sf.DELAY]["current"]["extra"]
    assert "RELEASE #1" in heard and "Open tasks" not in heard  # the task is over
    assert by["fb", 3]["history"][-1]["msg"] == s["unlabelled_msg"]
    assert (res["unlabelled_messages"], res["silent_negatives"]) == (1, 0)
    assert by["fb", 0]["msg"] and by["fb", 0]["unlabelled_msg"] is None


def test_the_old_way_is_still_there_to_measure(tmp_path):
    res = _episode(tmp_path, {0: sv.NEED, 2: sv.RELEASE}, deliver_refused=False)
    by = {(s["role"], s["t"]): s for s in res["samples"]}
    assert by["fb", 2]["is_silent_negative"] and by["fb", 2]["unlabelled_msg"] is None
    assert "Open tasks" in by["wg", 4]["current"]["extra"]


def test_what_the_protocol_refuses_stays_unsaid():
    q, rec = sf.TaskQueue(), _env().get_step_record()
    q.send("fb", ASK, 0)
    q.deliver(sf.DELAY)
    for msg in (ASK, "ACK #1", "RELEASE #7", "nonsense"):
        v = gtd.judge_message("fb", msg, rec, q, sidecar=_make_level5_sidecar(), task_info={"group": 2, "from": "fb"})
        assert v.msg is None and v.silent and v.unlabelled is None, msg


def test_silence_where_the_teacher_is_silent_is_still_a_negative(tmp_path):
    env = _env()
    env.door1_prog = 0.25
    res = gtd.collect_episode_from_env(
        env, _teacher({}), episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path / "f",
        cfg=gtd.DataGenConfig(levels=(5,), max_steps_per_ep=2), seed=1, collect_twins=False)
    assert [s["is_silent_negative"] for s in res["samples"] if s["role"] == "fb"] == [True, True]


def test_a_step_cannot_be_both(tmp_path):
    row = {**_episode(tmp_path, {}, steps=1)["samples"][0]}
    kw = dict(sample_id="x", level=5, episode="e", role="fb", t=0, seed=0, global_image="g", ego_image="e", extra="", history=[],
              c_star=row["ccg10_id"], c_exec=0, cot=row["cot"], unlabelled_msg="RELEASE #1")
    for more in ({"msg": ASK}, {"msg": None, "is_silent_negative": True}):
        with pytest.raises(ValueError, match="unlabelled"):
            gtd.build_sft_sample(**kw, **more)


def test_a_remote_hold_is_a_label_only_with_the_switch():
    env, sc = _env(), _make_level5_sidecar()
    env.fb_pos = [100.0, 850.0]
    rec, q, far = env.get_step_record(), sf.TaskQueue(), "HOLD green platform @5,4"
    judge = lambda msg, mech, **r: gtd.judge_message("fb", msg, rec, q, rules=gtd.MessageRules(**r), conflict={"mechanism": mech}, sidecar=sc)  # noqa: E731
    assert not gtd.MessageRules().remote_hold and gtd.MessageRules().deliver_refused
    assert judge(far, "mech1").unlabelled == "unblocked"
    assert judge(far, "mech1", remote_hold=True) == gtd.Verdict(far)
    assert judge(far, "mech2", remote_hold=True).unlabelled == "unblocked"
    assert judge(ASK, "mech1", remote_hold=True).unlabelled == "unblocked"  # NEED still means: I am blocked here
    env.groups["2"] = 1
    rec = env.get_step_record()
    assert judge(far, "mech1", remote_hold=True).unlabelled == "unblocked"  # on already


def _weights(rows, mode="sema"):
    """Per step: [(token, weight)] of the supervised turn, and what the model is shown before it."""
    proc = FakeProcessor()
    lab = ts.Labeller(proc.tokenizer, action_mask=True, action_space="ccg10", silent_neg_weight=1.3)
    out = {}
    for chunk in ps.pack_trajectories(rows, chunk_size=8, history_window=1, mode=mode):
        for (msgs, spec), st in zip(ts.chunk_windows(chunk), chunk["steps"]):
            ids = proc.tokenizer.encode("".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs[-1:]))
            got = lab.label_window(ids, spec)
            out[st["t"]] = [(proc.tokenizer.decode([i]), w) for i, w in zip(got["target_ids"], got["weights"])], msgs
    return out


@pytest.mark.parametrize("cot", [True, False])
def test_training_learns_neither_the_message_nor_silence(tmp_path, cot):
    rows = [dict(s, cot=s["cot"] if cot else None) for s in _episode(tmp_path, {0: sv.NEED, 2: sv.RELEASE})["samples"] if s["role"] == "fb"]
    turns = _weights(rows)
    ends = {t: [w for tok, w in toks if tok == ts.THINK_END] for t, (toks, _) in turns.items()}
    assert ends[2] == [0.0] and all(ends[t][0] > 0 for t in ends if t != 2)
    toks, msgs = turns[2]
    assert "<msg>" not in msgs[-1]["content"]
    after = [w for tok, w in toks[[tok for tok, _ in toks].index(ts.THINK_END) + 1:]]
    assert all(w > 0 for w in after)                       # the action is learned as anywhere else
    if cot:
        assert all(w > 0 for tok, w in toks[1:len(rows[2]["cot"])])  # and so is the reasoning
    assert "RELEASE #1" in turns[3][1][-3]["content"]      # as the past of the next step it is shown
    # Without a channel there is nothing to say anywhere, and silence is learned as in every other step.
    toks, msgs = _weights(rows, "no_comm")[2]
    assert all(w > 0 for _, w in toks) and "RELEASE" not in str(msgs)


def test_dagger_marks_them_too(tmp_path, monkeypatch):
    env, sc = _env(), _make_level5_sidecar()
    real = gtd.should_suppress_message                     # the filter lets the requests through; the check afterwards does not
    monkeypatch.setattr(gtd, "should_suppress_message",
                        lambda who, msg, *a, **k: (False, None) if (msg or "").startswith("NEED") else real(who, msg, *a, **k))

    def say(role, rec, q, t):
        lever = env.fb_pos[0] <= 424.0
        if lever and role == "wg":
            env.groups["3"] = 1
        probs = [0.01] * 10
        probs[1 if role == "fb" and not lever else 0] = 0.91
        return {"action_probs": probs, "comm_id": 0 if role == "wg" else sv.RELEASE if any(k["from"] == "fb" for k in q.open.values()) else sv.NEED}

    env.fb_pos, env.death_at_x_lt = [600.0, 660.0], 120.0
    cfg = dr.DaggerConfig(round_idx=1, levels=(5,), rewind_steps=12, recovery_steps=28, max_vlm_steps=40, max_rewinds_per_ep=1)
    res = dr.run_dagger_episode(env, lambda role, *_: (1, None) if role == "fb" else (0, None), say, episode="e", sidecar=sc,
                                frames_dir=tmp_path / "f", cfg=cfg, seed=7, dag_dist_fn=lambda lv, r, rec: 10.0, comm_header_fn=_header)
    fb = {s["t"]: s for s in res["recovery_samples"] if s["role"] == "fb"}
    wg = {s["t"]: s for s in res["recovery_samples"] if s["role"] == "wg"}
    said = {t: s for t, s in fb.items() if s["unlabelled_msg"]}
    assert said and not any(s["is_silent_negative"] or s["msg"] for s in said.values())
    assert any(s["unlabelled_reason"] == "false_release_suppressed" for s in said.values())
    # Also a request found wrong only afterwards (nobody ever switched group 2 on) was heard: not a silent step either.
    assert any(s["unlabelled_reason"].startswith("mech_invalid:") for s in said.values())
    assert all(s["unlabelled_msg"] in wg[t + sf.DELAY]["current"]["extra"] for t, s in said.items() if t + sf.DELAY in wg)


def test_voi_delivers_them_and_measures_only_labels():
    env = _env()
    env.activate_group2_when_wg_moves_left = False
    decide = vo.teacher_decider(env, _teacher({0: sv.NEED, 2: sv.RELEASE}), _header, 0.0)
    events, info = vo.play_episode(env, decide, episode="e", k=1, max_steps=6, seed=0, max_events=4)
    assert [e.msg_text.split(":")[0] for e in events] == [ASK]
    assert info["unlabelled_messages"] == 1
    assert [e.get("event") for e in info["queue_log"]] == ["enqueued", "release"]
