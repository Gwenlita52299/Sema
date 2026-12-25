"""Stage 3 pieces that the pipeline test found wrong: contexts, masks, log probabilities, forks, resume."""
from __future__ import annotations

import dataclasses
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import critic_ccg as cc  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import rl_grpo as rg  # noqa: E402
import sema_format as sf  # noqa: E402
import train_grpo as tg  # noqa: E402
import voi_estimator as ve  # noqa: E402

MODEL = ROOT / "models" / "GameScaling-0.8B-S3"
needs_model = pytest.mark.skipif(not (MODEL / "tokenizer_config.json").is_file(), reason="needs the released model's processor")
NEED = "NEED green platform @5,4: stuck"


def answer(cot="fb@1,2 aim:exit@3,4", msg=None, action=2, close=True):
    s = f"\n{cot}\n" + (f"<msg>{msg}</msg>\n" if msg else "")
    return s + (f"</think>\n\n{ccg10.ccg10_string(action)}" if close else "")


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def labeller(processor):
    from train_sft import Labeller

    return Labeller(processor.tokenizer, action_mask=True, action_space="ccg10")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A random Qwen3.5 of the real layout, in float32."""
    import smoke_models as sm
    from transformers import AutoModelForImageTextToText

    out = tmp_path_factory.mktemp("tiny")
    sm.tiny_vlm(str(MODEL), out, 0)
    return AutoModelForImageTextToText.from_pretrained(out, dtype=torch.float32, use_kernels=False).eval()


# ---------------------------------------------------------------- terminal potential

def test_terminal_potential_switch_only_changes_a_real_end():
    keep, zero = (dp.DAGPBRS(5, config=dp.DAGPBRSConfig(terminal_potential=x)) for x in ("keep", "zero"))
    assert dp.DAGPBRSConfig().terminal_potential == "zero"
    a, b = (dp.DAGState(fb_pos=(200.0 + d, 640.0), wg_pos=(300.0, 640.0)) for d in (0.0, 64.0))
    for end in ({}, {"won": True}, {"died": True}, {"dead_end": True}):
        k, z = keep.team_reward(a, b, **end), zero.team_reward(a, b, **end)
        assert k["phi_end"] == z["phi_end"] == (keep.potential(b) if end else 0.0)
        assert z["r_team"] == pytest.approx(k["r_team"] - keep.config.gamma * k["phi_end"], abs=1e-9)
    assert keep.potential(b) > 0
    with pytest.raises(ValueError):
        dp.DAGPBRSConfig(terminal_potential="off")


def test_branch_can_be_paid_under_the_other_setting():
    b = ve.BranchRollout(seed=1, rewards=[1.0, 2.0], values=[0.0, 0.0], dones=[False, True], full_episode_return=2.98, terminal_phi=5.0,
                         terminal_potential="keep")
    z = ve.with_terminal_potential(b, "zero")
    assert z.rewards == [1.0, pytest.approx(2.0 - 0.99 * 5)] and z.full_episode_return == pytest.approx(2.98 - 0.99 * 0.99 * 5)
    assert ve.with_terminal_potential(z, "keep").rewards == pytest.approx(b.rewards)
    cut = dataclasses.replace(b, dones=[False, False], terminal_phi=0.0)
    assert ve.with_terminal_potential(cut, "zero").rewards == cut.rewards


# ---------------------------------------------------------------- the rollout as training data

def dual_episode(tmp_path, texts):
    from PIL import Image

    log = []
    for t, by_role in enumerate(texts):
        row = {"t": t}
        for i, r in enumerate(("fb", "wg")):
            for name, size in (("global", (448, 320)), ("ego", (256, 256))):
                Image.new("RGB", size, (40 * t, 90 * i, 60 if name == "ego" else 0)).save(tmp_path / f"{t:04d}_{r}_{name}.jpg")
            text = "<think>" + by_role[r]
            row[r] = {"action": ccg10.ccg10_string(2), "msg": sf.extract_msg(text), "text": text, "extra": "", "err": None}
        log.append(row)
    return {"level": 5, "episode": 0, "comm": "msg", "vision_mode": "dual", "steps_log": log}


def test_dual_rollout_keeps_both_views_and_the_cot(tmp_path):
    ep = dual_episode(tmp_path, [{"fb": answer(msg=NEED), "wg": answer()}, {"fb": answer(), "wg": answer()}])
    fb1 = next(s for s in rg.build_rollout_steps(ep, tmp_path, hist_actions=True, max_history=1) if (s.role, s.t) == ("fb", 1))
    assert [p.name for p in fb1.current_image] == ["0001_fb_global.jpg", "0001_fb_ego.jpg"]
    assert fb1.history[0]["cot"] == "fb@1,2 aim:exit@3,4"
    (tmp_path / "0001_wg_ego.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        rg.build_rollout_steps(ep, tmp_path, max_history=1)


def test_training_prompt_is_the_one_the_policy_was_asked(tmp_path):
    """step_to_prompt_chat against eval_sema.build_dual_messages, the other maker of prompts."""
    import base64

    import eval_sema as es

    ep = dual_episode(tmp_path, [{"fb": answer(msg=NEED), "wg": answer()}, {"fb": answer(), "wg": answer()}])
    step = next(s for s in rg.build_rollout_steps(ep, tmp_path, hist_actions=True, max_history=1, prompt_style="v3")
                if (s.role, s.t) == ("fb", 1))
    url = lambda t, v: es.b64_to_data_url(base64.b64encode((tmp_path / f"{t:04d}_fb_{v}.jpg").read_bytes()).decode())  # noqa: E731
    hist = [{"url": (url(0, "global"), url(0, "ego")), "extra": "", "action": ccg10.ccg10_string(2), "msg": NEED,
             "cot": "fb@1,2 aim:exit@3,4"}]
    asked = es.build_dual_messages("fb", 5, hist, url(1, "global"), url(1, "ego"), "", hist_actions=True, prompt_style="v3")

    def flat(msgs):
        out = []
        for m in msgs:
            parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            out.append((m["role"], "".join(p["text"] if p["type"] == "text" else "[img]" for p in parts)))
        return out

    mine = flat(rg.step_to_prompt_chat(step))
    theirs = flat(asked)
    assert mine[: len(theirs)] == theirs and [m[0] for m in mine[len(theirs):]] in ([], ["assistant"])
    assert sum(t.count("[img]") for _, t in mine) == 4


def test_partner_tokens_are_not_trained_on(tmp_path):
    ep = dual_episode(tmp_path, [{"fb": answer(), "wg": answer()}])
    ep["steps_log"][0]["partner"] = "wg"
    assert [s.role for s in rg.build_rollout_steps(ep, tmp_path)] == ["fb"]


# ---------------------------------------------------------------- buckets

@needs_model
@pytest.mark.parametrize("msg,close", [(None, True), (NEED, True), (NEED, False), (None, False)])
def test_buckets_are_disjoint_and_stand_on_the_right_text(processor, labeller, msg, close):
    tok = processor.tokenizer
    ids = tok.encode(answer(msg=msg, close=close, action=8), add_special_tokens=False)
    start, allowed = rg._label_ccg10_tokens(ids, labeller.ccg10_gate, labeller.think_end_id)
    n_allowed = torch.tensor([len(a or ()) for a in allowed])
    gate, message = rg.comm_token_indices(ids, tok)
    cfg = rg.ThreeBucketConfig()
    act, gw, mw = rg.build_three_bucket_masks(len(ids), start, n_allowed, bool(msg), cfg, gate_token_indices=gate,
                                              msg_token_indices=message, branch_token_indices=None if close else ())
    assert float((act + gw + mw).max()) <= 1.0
    words = lambda w: tok.decode([i for i, x in zip(ids, w.tolist()) if x])  # noqa: E731
    assert float(gw.sum()) == (1.0 if msg or close else 0.0)       # one token of weight 1, silent or not
    assert words(gw) == ("<" if msg else "</think>" if close else "")
    assert words(mw).startswith(msg or "") and words(mw)[len(msg or ""):] in ("", "</")
    assert (1 <= int(act.sum()) <= 2) if close else int(act.sum()) == 0


def test_an_empty_bucket_is_not_guessed():
    none = torch.zeros(4, dtype=torch.long)
    masks = rg.build_three_bucket_masks(4, 4, none, False, rg.ThreeBucketConfig(), gate_token_indices=(), msg_token_indices=(),
                                        branch_token_indices=())
    assert sum(float(m.sum()) for m in masks) == 0.0


# ---------------------------------------------------------------- log probabilities

@needs_model
def test_recomputed_logprobs_are_those_of_sampling(tmp_path, processor, labeller, tiny):
    """Sampling feeds the cache token by token, the update runs the whole sequence at once: the same numbers in exact
    arithmetic. In float32 the order of the sums differs, by 2.4e-7 at most here. 1e-5 leaves room for other machines and is 300 times less
    than leaving the CoT out of the history changes."""
    import ctde_rollout as cr

    policy = cr.LocalCCG10Policy(tiny, processor, labeller.ccg10_gate, labeller.think_end_id, temperature=1.0, max_tokens=80,
                                 bf16_autocast=False)
    ep = dual_episode(tmp_path, [{"fb": answer(msg=NEED), "wg": answer()}, {"fb": answer(), "wg": answer()}])
    step = next(s for s in rg.build_rollout_steps(ep, tmp_path, hist_actions=True, max_history=1, prompt_style="v3")
                if (s.role, s.t) == ("fb", 1))
    # A random model never ends its reasoning by itself, so </think> is made likely; the update does the same.
    end = labeller.think_end_id
    head = tiny.get_output_embeddings()
    hook = head.register_forward_hook(lambda _m, _i, out: out.index_add(-1, torch.tensor([end]), torch.full((*out.shape[:-1], 1), 11.0)))
    try:
        text, gen = policy(step, seed=3)
        assert gen["stats"]["action_id"] is not None and len(gen["token_ids"]) == len(gen["logps"])

        def recompute(s):
            ts = rg.tokenize_rollout_step(dataclasses.replace(s, token_ids=gen["token_ids"], target_text=text), processor, labeller,
                                          rg.GRPOConfig())
            with torch.no_grad():
                logits = tg._make_forward_fn("cpu", False)(tiny, ts.item, ts.target_ids.numel())
            return rg.masked_token_logprobs(logits, ts.target_ids, ts.mask_ids, temperature=1.0)[0].numpy()

        diff = np.abs(recompute(step) - np.array(gen["logps"])).max()
        assert diff < 1e-5
        no_cot = dataclasses.replace(step, history=[{**step.history[0], "cot": None}])
        assert np.abs(recompute(no_cot) - np.array(gen["logps"])).max() > 1e-3
    finally:
        hook.remove()
    assert sum(gen["pi_act"]) == pytest.approx(1.0, abs=1e-5)
    start = gen["token_ids"].index(end) + 1
    assert np.exp(sum(gen["logps"][start:])) == pytest.approx(gen["pi_act"][gen["stats"]["action_id"]], abs=1e-5)


@needs_model
def test_answer_without_an_action_is_said_so(processor, labeller, tiny, tmp_path):
    import ctde_rollout as cr

    policy = cr.LocalCCG10Policy(tiny, processor, labeller.ccg10_gate, labeller.think_end_id, temperature=1.0, max_tokens=6,
                                 bf16_autocast=False)
    ep = dual_episode(tmp_path, [{"fb": answer(), "wg": answer()}])
    text, gen = policy(rg.build_rollout_steps(ep, tmp_path)[0], seed=0)
    assert "</think>" not in text and gen["pi_act"] is None and gen["stats"]["think_closed"] is False


@needs_model
def test_static_decoding_without_cuda_is_the_ordinary_one(tiny):
    from transformers import GenerationConfig

    from rla_decode import RolloutDecode

    ids = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]])
    kw = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
          "generation_config": GenerationConfig(max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=1)}
    assert torch.equal(tiny.generate(**kw), tiny.generate(**kw, custom_generate=RolloutDecode(capacity=32)))


# ---------------------------------------------------------------- samplers, budget, resume

def test_other_play_and_plr_over_all_training_levels():
    rng = random.Random(0)
    pool = rg.OtherPlayPartnerPool("sft")
    pool.add_checkpoint("old")
    n = Counter(pool.sample_partner(rng).mode for _ in range(4000))
    assert n["self_play"] / 4000 == pytest.approx(0.5, abs=0.03)
    assert n["historical"] / 4000 == pytest.approx(0.25, abs=0.03) and n["frozen_sft"] / 4000 == pytest.approx(0.25, abs=0.03)
    plr = rg.PLRLevelSampler()
    for _ in range(300):
        lv = plr.sample(rng)
        plr.update(lv, 100.0 if lv == 3 else 0.0)
        p = plr.probs()
        assert max(p.values()) <= 0.15 + 1e-9 and sum(p.values()) == pytest.approx(1.0) and not set(p) & set(cs.HOLDOUT_LEVELS)


def test_forks_stop_at_the_rollout_budget():
    est = ve.OnlineVoIEstimator(ve.VoIConfig(enforce_rollout_budget=True))
    est._check_immediate_validity = lambda *a, **k: (True, "ok")
    main = ve.BranchRollout(seed=1, rewards=[0.0] * 10, values=[0.0] * 10, dones=[False] * 10)
    est.record_main_steps(50)
    asked = []

    def fork(tau, seed):
        asked.append(tau)
        return ve.BranchRollout(seed=seed, rewards=[0.0] * tau, values=[0.0] * tau, dones=[False] * tau)

    got = [est.estimate_online_voi(msg_text="m", msg_tokens=0, sender="fb", emit_step=0, steps=[], sidecar={},
                                   main_deliver_branch=main, fork_drop_fn=fork).reason for _ in range(2)]
    assert asked == [10] and got[1] == "rollout_budget_critic_fallback" and est.extra_rollout_overhead_ratio <= 0.25


def test_resume_brings_back_critic_kl_plr_and_partners(tmp_path):
    def parts():
        critic = cc.CCGPrivilegedCritic()
        return (critic, torch.optim.AdamW(critic.parameters(), lr=1e-3), rg.ThreeBucketConfig().make_kl_controllers(),
                ve.OnlineVoIEstimator(critic=critic), rg.PLRLevelSampler(), rg.OtherPlayPartnerPool("sft"))

    critic, opt, kl, est, plr, pool = parts()
    critic.value(torch.randn(3, 96)).sum().backward()
    opt.step()
    kl[1].beta, est.total_main_steps = 0.077, 41
    plr.update(5, 3.0)
    pool.add_checkpoint("a")
    ck = tmp_path / "checkpoint-iter-0002"
    ck.mkdir()
    torch.save(tg.critic_state(critic, opt, est), ck / "critic.pt")
    (ck / "grpo_state.json").write_text(json.dumps({
        "iteration": 2, "var_ema": plr.score_ema, "plr": {"last_seen": plr.last_seen, "step_count": plr.step_count},
        "other_play_history": pool.historical_checkpoints, "kl_betas": dict(zip(("act", "gate", "msg"), (c.beta for c in kl)))}))
    critic2, opt2, kl2, est2, plr2, pool2 = parts()
    assert tg.load_resume_state(ck, plr2, random.Random(0), partner_pool=pool2) == 2
    tg.load_critic_state(ck, critic2, opt2, kl2, est2, "cpu")
    x = torch.randn(2, 96)
    assert torch.equal(critic.value(x), critic2.value(x)) and opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    assert [c.beta for c in kl2] == [c.beta for c in kl] and est2.total_main_steps == 41
    assert plr2.probs() == plr.probs() and pool2.historical_checkpoints == ["a", str(ck)]
    (ck / "critic.pt").unlink()
    with pytest.raises(SystemExit):
        tg.load_critic_state(ck, critic2, opt2, kl2, est2, "cpu")


def test_live_rollouts_refuse_settings_they_do_not_play():
    cfg = ROOT / "configs/rl/ctde_ccg_v3.json"
    assert tg.load_config(cfg).rollout_env == "live"
    for bad in ({"use_ccg10": False}, {"comm": "none"}, {"rollout_env": "x"}, {"smoke_level": 10}, {"terminal_potential": "x"}):
        with pytest.raises((ValueError, SystemExit)):
            tg.load_config(cfg, bad)
