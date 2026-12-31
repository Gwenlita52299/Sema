"""The settings fixed before the real training: prompt, history of one turn, terminal potential, ACK."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import behavior_metrics as bm  # noqa: E402
import ccg10  # noqa: E402
import critic_ccg as cc  # noqa: E402
import eval_sema as es  # noqa: E402
import pack_sft as ps  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_grpo as tg  # noqa: E402
import train_sft as ts  # noqa: E402
import voi_estimator as ve  # noqa: E402

MODEL = ROOT / "models" / "GameScaling-0.8B-S3"
needs_model = pytest.mark.skipif(not (MODEL / "tokenizer_config.json").is_file(), reason="needs the released model's processor")


# ---------------------------------------------------------------- prompt contract

def test_a_model_is_only_asked_with_the_prompt_it_was_trained_on(tmp_path):
    with pytest.raises(pc.PromptMismatch, match="does not say"):
        pc.check_checkpoint(tmp_path, pc.V31)
    pc.check_checkpoint(tmp_path, pc.V31, unchecked=True)
    pc.write(tmp_path, pc.V31)
    pc.check_checkpoint(tmp_path, pc.contract("v3", True, 1, "dual"))
    for other in (("compact", True, 1, "dual"), ("v3", False, 1, "dual"), ("v3", True, 5, "dual"), ("v3", True, 1, "legacy")):
        with pytest.raises(pc.PromptMismatch, match="in training"):       # a known difference is not excused
            pc.check_checkpoint(tmp_path, pc.contract(*other), unchecked=True)


def test_a_server_says_what_its_model_was_trained_with(monkeypatch, tmp_path):
    import requests

    model = {}
    monkeypatch.setattr(requests, "get", lambda url, timeout: type("R", (), {
        "raise_for_status": lambda self: None, "json": lambda self: {"data": [model]}})())
    with pytest.raises(pc.PromptMismatch):
        pc.check_server("http://x/v1", pc.V31)
    model["sema_prompt"] = {**pc.V31, "prompt_style": "full"}
    with pytest.raises(pc.PromptMismatch, match="prompt_style was 'full'"):
        pc.check_server("http://x/v1", pc.V31)
    model.clear()                                          # vLLM: only the path
    pc.write(tmp_path, pc.V31)
    model["root"] = str(tmp_path)
    pc.check_server("http://x/v1", pc.V31)


def test_every_default_is_the_v31_prompt():
    import inspect

    import counterfactual as cf
    import live_env
    import matrix_runner as mr
    import rl_grpo as rg

    cfg = tg.TrainGRPOConfig()
    assert (cfg.prompt_style, cfg.hist_actions, cfg.history, cfg.terminal_potential) == ("v3", "full", 1, "zero")
    v3 = tg.load_config(ROOT / "configs/rl/ctde_ccg_v3.json")
    assert tg.prompt_of(v3) == pc.V31 and v3.terminal_potential == "zero" and not v3.prompt_unchecked
    assert ts.DEFAULTS["prompt_style"] == mr.DEFAULTS["prompt_style"] == "v3" and ts.DEFAULTS["history_window"] == 1
    assert mr.DEFAULTS["hist_actions"] == "full"
    for f in (es.build_messages, es.build_dual_messages, live_env.VLMPolicy.__init__, rg.build_rollout_steps):
        p = inspect.signature(f).parameters
        assert p["prompt_style"].default == "v3" and p["hist_actions"].default is True, f
    assert inspect.signature(sf.system_prompt).parameters["style"].default == "v3"
    assert rg.StepRecord.__dataclass_fields__["prompt_style"].default == "v3"
    # counterfactual.build and replay_step read recordings from before v3.1 and keep what those were made with.
    assert inspect.signature(cf.build_dual_scale_counterfactual).parameters["prompt_style"].default == "v3"


def test_live_training_refuses_another_prompt():
    for change in ({"prompt_style": "compact"}, {"hist_actions": "none"}, {"history": 2}):
        with pytest.raises(ValueError, match="v3.1 prompt"):
            tg.validate_rollout_env(tg.load_config(ROOT / "configs/rl/ctde_ccg_v3.json", {"device": "cpu", **change}))


def test_resume_checks_what_the_checkpoint_was_trained_with(tmp_path):
    cfg = tg.load_config(ROOT / "configs/rl/ctde_ccg_v3.json")
    st = {"stage": cfg.stage, "prompt_style": "v3", "hist_actions": "full", "history": 1, "terminal_potential": "zero"}

    def resume(state):
        (tmp_path / "grpo_state.json").write_text(json.dumps(state))
        return tg.validate_resume_compatibility(tmp_path, cfg)

    resume(st)
    with pytest.raises(ValueError, match="terminal_potential mismatch"):
        resume({**st, "terminal_potential": "keep"})
    with pytest.raises(ValueError, match="terminal_potential: the checkpoint does not record it"):
        resume({k: v for k, v in st.items() if k != "terminal_potential"})
    with pytest.raises(ValueError, match="hist_actions mismatch"):
        resume({**st, "hist_actions": "none"})


def test_sft_data_says_its_prompt():
    row = {"schema_version": "v3.1", "image_version": pc.IMAGES, "cot_version": pc.COT, "message_version": pc.MESSAGES, "history": [], "prompt_style": "full", "current": {"global_image": "g", "ego_image": "e"}}
    assert ts.prompt_of_rows([row], ts.DEFAULTS) == pc.V31               # the config's style is what is rendered
    with pytest.raises(pc.PromptMismatch, match="prompt_style"):
        ts.prompt_of_rows([row], {**ts.DEFAULTS, "prompt_style": None})
    with pytest.raises(pc.PromptMismatch, match="messages"):             # written before there was a REPORT
        ts.prompt_of_rows([{k: v for k, v in row.items() if k != "message_version"}], ts.DEFAULTS)
    with pytest.raises(pc.PromptMismatch, match="history"):
        ts.prompt_of_rows([row], {**ts.DEFAULTS, "history_window": 2})
    with pytest.raises(pc.PromptMismatch, match="hist_actions"):
        ts.prompt_of_rows([{**row, "hist_actions": "none"}], ts.DEFAULTS)


# ---------------------------------------------------------------- one turn of history

def chunk_of(tmp_path, n=4, old=0):
    """A chunk of n steps; `old` changes everything in step 0: pictures, reasoning, message, action."""
    from PIL import Image

    rng = np.random.default_rng(7)
    rows = []
    for t in range(n):
        cur = {}
        for name, size in (("global_image", ts.GLOBAL_SIZE), ("ego_image", ts.EGO_SIZE)):
            px = rng.integers(0, 255, (size[1] // 16, size[0] // 16, 3), dtype=np.uint8)
            if t == 0 and old:
                px = 255 - px
            cur[name] = str(tmp_path / f"{old if t == 0 else 0}_{t}_{name}.png")
            Image.fromarray(px).resize(size, Image.NEAREST).save(cur[name])
        changed = t == 0 and old
        aid = 2
        rows.append({"sample_id": f"s{t}", "episode": "e", "role": "fb", "level": 5, "t": t, "ccg10_id": aid, "schema_version": "v3.1",
                     "action": ccg10.ccg10_string(aid), "msg": "NEED blue platform @4,6: something longer" if changed else "HOLD red button @2,3" if t == 1 else None,
                     "cot": f"fb@{t + (5 if changed else 0)},2 aim:run_r@{t + (6 if changed else 1)},3" + (" and more words" if changed else ""),
                     **cur, "current": {**cur, "extra": "Open tasks:\n#1" if t == 2 else ""}, "history": []})
    return ps.pack_trajectories(rows, chunk_size=n, history_window=1, mode="sema")[0]


@pytest.fixture(scope="module")
def lab():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL)
    return proc, ts.Labeller(proc.tokenizer, action_mask=True, action_space="ccg10")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import smoke_models as sm
    from transformers import AutoModelForImageTextToText

    out = tmp_path_factory.mktemp("tiny")
    sm.tiny_vlm(str(MODEL), out, 0)
    return AutoModelForImageTextToText.from_pretrained(out, dtype=torch.float32, use_kernels=False).eval()


def turn_logits(model, item, k):
    with torch.no_grad():
        return ts.model_forward(model, item)[item["packed_rows"] == k]


TOL = 1e-4                                                 # float32: the rows of a batch are padded and summed in other blocks


@needs_model
def test_an_older_turn_changes_nothing_and_playing_gives_the_same_numbers(tmp_path, lab, tiny):
    proc, labeller = lab
    chunks = [chunk_of(tmp_path, old=o) for o in (0, 1)]
    a, b = (ts.PackedTrajectoryDataset([c], proc, labeller)[0] for c in chunks)
    ts.audit_packed(ts.PackedTrajectoryDataset(chunks, proc, labeller), 0)
    assert not torch.equal(a["pixel_values"], b["pixel_values"]) and a["input_ids"].shape != b["input_ids"].shape
    for k in (2, 3):
        x, y = turn_logits(tiny, a, k), turn_logits(tiny, b, k)
        assert x.shape == y.shape and float((x - y).abs().max()) < TOL
    assert float((turn_logits(tiny, a, 1)[:5] - turn_logits(tiny, b, 1)[:5]).abs().max()) > 100 * TOL     # it does see step 0

    # The context eval_sema.py builds when the model plays, through the server's conversion, without any padding.
    from serve_gamescaling_mps import _convert_messages
    import base64

    url = lambda p: "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()  # noqa: E731
    steps = chunks[0]["steps"]
    for k in (1, 2, 3):
        h, now = steps[k - 1], steps[k]
        asked = es.build_dual_messages(
            "fb", 5, [{"url": (url(h["global_image"]), url(h["ego_image"])), "extra": h.get("extra") or "", "action": h["action"],
                       "msg": h["msg"], "cot": h["cot"]}],
            url(now["global_image"]), url(now["ego_image"]), now.get("extra") or "")
        enc = proc.apply_chat_template(_convert_messages(asked + [{"role": "assistant", "content": "<think>"}]), tokenize=True,
                                       return_dict=True, return_tensors="pt", add_generation_prompt=False, continue_final_message=True)
        mine = a["packed_rows"] == k
        ids = a["target_ids"][mine]
        n_think = enc["input_ids"].shape[1] - int(a["packed_positions"][mine][0])      # the target starts with <think>
        assert enc["input_ids"][0, -n_think:].tolist() == ids[:n_think].tolist()
        answer = ids[n_think:]
        full = torch.cat([enc["input_ids"], answer[None]], 1)
        inputs = {**enc, "input_ids": full, "attention_mask": torch.ones_like(full),
                  "mm_token_type_ids": torch.nn.functional.pad(enc["mm_token_type_ids"], (0, len(answer)))}
        with torch.no_grad():
            alone = tiny(**inputs, logits_to_keep=len(answer) + 1, use_cache=False).logits[0, :-1]
        lp = lambda z: torch.log_softmax(z, -1).gather(1, answer[:, None])  # noqa: E731
        assert float((lp(alone) - lp(turn_logits(tiny, a, k)[n_think:])).abs().max()) < TOL


@needs_model
def test_a_mask_on_one_long_sequence_would_leak(tmp_path, lab, tiny):
    """Why steps are not packed into one sequence: with full attention closed to older turns, linear attention still carries them."""
    proc, _ = lab
    tag = proc.tokenizer.encode(ts.ASSISTANT_TAG, add_special_tokens=False)
    seen = []
    for old in (0, 1):
        ch = chunk_of(tmp_path, old=old)
        if old:                                            # same length, so that positions are the same: only pictures and digits
            ref = chunk_of(tmp_path, old=0)["steps"][0]
            ch["steps"][0].update(action=ref["action"], msg=ref["msg"], cot="fb@8,2 aim:run_r@9,3")
        w = [m for m, _ in ts.chunk_windows(ch)]
        msgs = w[0] + [x for m in w[1:] for x in m[-2:]]
        enc = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False)
        ids = enc["input_ids"][0].tolist()
        start = [i for i in range(len(ids)) if ids[i:i + len(tag)] == tag]
        user = [i for i in range(len(ids)) if proc.tokenizer.decode(ids[i:i + 2]) == "<|im_start|>user"]
        n, first, now = len(ids), user[1], start[2]       # turn 2 may see from turn 1 on, and the system prompt
        full = torch.full((n, n), torch.finfo(torch.float32).min).triu(1)
        full[user[2]:, user[0]:first] = torch.finfo(torch.float32).min
        mask = {"full_attention": full[None, None], "linear_attention": None}
        pos, _ = tiny.model.get_rope_index(enc["input_ids"], image_grid_thw=enc["image_grid_thw"], mm_token_type_ids=enc["mm_token_type_ids"])
        with torch.no_grad():
            emb = tiny.model.get_input_embeddings()(enc["input_ids"])
            pic = tiny.model.get_image_features(enc["pixel_values"], enc["image_grid_thw"], return_dict=True).pooler_output
            emb[enc["input_ids"] == tiny.config.image_token_id] = torch.cat(list(pic))
            h = tiny.model.language_model(inputs_embeds=emb, attention_mask=mask, position_ids=pos).last_hidden_state
            seen.append((n, tiny.lm_head(h[0, now:now + 10])))
    assert seen[0][0] == seen[1][0]
    assert float((seen[0][1] - seen[1][1]).abs().max()) > 10 * TOL


# ---------------------------------------------------------------- a timeout is no end

def test_a_branch_cut_off_by_the_step_limit_goes_on_with_the_critic():
    b = ve.BranchRollout(seed=0, rewards=[1.0, 1.0], values=[0.0, 10.0], dones=[False, False], truncated=True)
    end = dataclasses.replace(b, dones=[False, True], truncated=False)
    ev = ve.CalibrationEvent(event_id="e", level=5, sender="fb", emit_step=0, msg_text="", deliver_branches=[b], drop_branches=[end],
                             delta_j_inf=0.0)
    assert ve.bootstrapped_delta_j(ev, 0.9) == pytest.approx(0.81 * 10)
    assert ve.bootstrapped_delta_j(dataclasses.replace(ev, deliver_branches=[end]), 0.9) == 0.0


def test_offline_critic_learns_the_value_beyond_the_step_limit():
    """Reward 1 per step for ever, episodes cut at 40 steps: the value is 1 / (1 - gamma), and not 0 at the cut."""
    def fit(truncated):
        torch.manual_seed(0)
        critic = cc.CCGPrivilegedCritic(state_dim=96, hidden_dim=32)
        s = np.zeros(96, dtype=np.float32)
        s[0] = 1.0
        br = ve.BranchRollout(seed=0, rewards=[1.0] * 40, values=[0.0] * 40, dones=[False] * 39 + [not truncated], truncated=truncated,
                              s_tilde_steps=[s] * 40, s_tilde_start=s, tau_event=8)
        ev = ve.CalibrationEvent(event_id="e", level=5, sender="fb", emit_step=0, msg_text="", deliver_branches=[br], drop_branches=[br], delta_j_inf=0.0)
        ve.fit_offline_critic([ev], critic, ve.VoIConfig(horizons=(8,), gamma=0.9), 300, 1e-2)
        with torch.no_grad():
            return float(critic.value(torch.from_numpy(s)[None]).reshape(()))

    cut, over = fit(True), fit(False)
    # Taken as an end, the returns are 10 (1 - 0.9^n), n = 0..39: mean 7.5, median 8.7. The loss is a Huber loss, between the two.
    assert over < 8.8 and abs(cut - 10.0) < 0.7


# ---------------------------------------------------------------- ACK

NEED = "NEED green platform @5,4: my route is blocked"


@pytest.mark.parametrize("asker", ["fb", "wg"])
def test_nobody_acks_their_own_request_and_the_real_answer_counts(asker):
    """fb's messages are delivered before wg's, so with asker = fb their own ACK comes first."""
    other = {"fb": "wg", "wg": "fb"}[asker]
    q = sf.TaskQueue()
    q.send(asker, NEED, 0)
    q.deliver(1)
    assert q.task_to_ack(asker) is None and q.task_to_ack(other) == 1
    alone = sf.TaskQueue(**{f.name: getattr(q, f.name) for f in dataclasses.fields(q)})
    alone.open = {k: dict(v) for k, v in q.open.items()}
    alone.log, alone.inbox, alone.pending = [], {}, []
    alone.send(asker, "ACK #1", 1)
    alone.deliver(2)
    assert alone.open[1]["acked"] is False and alone.log[-1]["event"] == "ack_self"
    for r in ("fb", "wg"):
        q.send(r, "ACK #1", 1)
    before = q.open[1]["acked"]
    q.deliver(2)
    assert not before and q.open[1]["acked"] is True
    assert {x["from"]: x["event"] for x in q.log if "ack" in x["event"]} == {asker: "ack_self", other: "ack"}


@pytest.mark.parametrize("asker", ["fb", "wg"])
def test_two_acks_in_one_step_and_only_the_askers_is_illegal(asker):
    other = {"fb": "wg", "wg": "fb"}[asker]
    at = {"pos": {r: {"x": 300.0, "y": 600.0} for r in ("fb", "wg")}, "mech": {"groups": {}}}
    ep = {"level": 5, "queue_log": [{"event": "enqueued", "n": 1, "t": 1, "from": asker, "msg": NEED}],
          "steps_log": [{"t": 0, **at, asker: {"msg": NEED}, other: {"msg": None}},
                        {"t": 1, **at, "fb": {"msg": None}, "wg": {"msg": None}},
                        {"t": 2, **at, "fb": {"msg": "ACK #1"}, "wg": {"msg": "ACK #1"}}]}
    both = bm.mech_validator_audit(ep)
    one = json.loads(json.dumps(ep))
    one["steps_log"][2][asker]["msg"] = None
    assert both["total_messages"] == bm.mech_validator_audit(one)["total_messages"] + 1
    assert both["valid_messages"] == bm.mech_validator_audit(one)["valid_messages"]


def test_online_voi_keeps_the_real_answer_when_both_answer():
    """The queue with and without each message: the answer changes it, the asker's own ACK does not."""
    q = sf.TaskQueue()
    q.send("fb", NEED, 0)
    q.deliver(1)
    changed = {}
    for gone in ("fb", "wg"):
        states = []
        for skip in (None, gone):
            p = sf.TaskQueue(open={k: dict(v) for k, v in q.open.items()}, next_id=q.next_id)
            for r in ("fb", "wg"):
                if r != skip:
                    p.send(r, "ACK #1", 1)
            p.deliver(2)
            states.append([(k, v["acked"]) for k, v in p.open.items()])
        changed[gone] = states[0] != states[1]
    assert changed == {"fb": False, "wg": True}


def test_the_teachers_queue_agrees():
    q = to.TeacherTaskQueue()
    q.send_primitive("fb", 1, 0, group=1, target_xy=(700.0, 600.0))
    q.deliver(1)
    (task,) = q.open_tasks.values()
    q.send_primitive("fb", 5, 1, ref_id=task.task_id)
    assert q.deliver(2)[0]["event"] == "ack_self" and not task.acked
    q.send_primitive("fb", 5, 2)                           # without a number it means a request of the partner; there is none
    q.deliver(3)
    assert not task.acked
    q.send_primitive("wg", 5, 3)
    q.deliver(4)
    assert task.acked
    # The page of the trained teachers: ACK (5) looks for a request whose sender is the receiver of the ACK.
    src = (ROOT / "tools/recorder/batch_rollout.js").read_text(encoding="utf-8")
    ack = src[src.index("cid === 5"):src.index("cid === 3")]
    assert "sender === recv" in ack
