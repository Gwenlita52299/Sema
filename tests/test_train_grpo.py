import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rl_grpo as rg  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as sp  # noqa: E402
import train_grpo as tg  # noqa: E402


def test_validate_train_levels_blocks_holdout():
    for lv in sp.HOLDOUT:
        with pytest.raises(ValueError):
            tg.validate_train_levels([1, lv])
    with pytest.raises(ValueError):
        tg.validate_train_levels([])
    assert tg.validate_train_levels([1, 2, 3, 5, 8]) == [1, 2, 3, 5, 8]


def test_load_rla_config_and_overrides():
    cfg = tg.load_config(ROOT / "configs/rl/default.json", {"num_iterations": 3, "group_size": 2, "temperature": 0.7})
    assert cfg.stage == "rl_a"
    assert cfg.cap is None                                # Q70: must use sidecar step_cap, not truncated cap
    assert cfg.cudnn_sdp is False                         # must disable cuDNN SDPA for variable-length H100 speed
    assert cfg.prompt_style == "compact" and cfg.history == 1 and cfg.image_height == 288
    assert cfg.num_iterations == 3 and cfg.group_size == 2
    assert cfg.ref_model == cfg.model
    gcfg = cfg.grpo_cfg()
    assert gcfg.stage == "rl_a" and gcfg.beta_action == 0.02 and gcfg.beta_think == 0.02 and gcfg.temperature == 0.7
    assert gcfg.task_std_floor == 0
    assert tg.load_config(None, {"task_std_floor": 0.25}).grpo_cfg().task_std_floor == 0.25


def test_failed_positive_credit_stops_before_observed_milestone():
    from types import SimpleNamespace

    cfg = tg.load_config(None, {"truncate_positive_failures": True}).grpo_cfg()
    with pytest.raises(ValueError, match="only supported for RL-A"):
        tg.load_config(None, {"stage": "rl_b", "truncate_positive_failures": True})
    eps = [rg.EpisodeOutcome(str(i), 5, score, success=i == 0, n_action_tokens=24,
                             n_think_tokens_weighted=6.0, n_messages=1)
           for i, score in enumerate([6, 2, 0, 0, 0, 0, 0, 0])]
    steps = {e.episode_id: [SimpleNamespace(t=t, role=r, n_action_tokens=3, n_think_tokens_weighted=0.75)
                            for r in ("fb", "wg") for t in range(4)] for e in eps}
    sc = {"events": [{"id": "lever", "milestone": True}, {"id": "button", "milestone": True},
                     {"id": "door_motion", "milestone": False}]}
    infos = [{"first_hit": {"lever": 1, "button": 2, "door_motion": 3}} for _ in eps]
    selected, kept = tg.truncate_positive_failures(eps, steps, infos, sc, cfg)
    assert kept["0"] == steps["0"] and kept["2"] == steps["2"]
    assert [(s.role, s.t) for s in kept["1"]] == [("fb", 0), ("fb", 1), ("wg", 0), ("wg", 1)]
    assert infos[1]["credit_before_step"] == 2 and infos[1]["credit_decisions"] == 4
    assert selected[1].n_action_tokens == 12 and selected[1].n_think_tokens_weighted == 3.0
    assert eps[1].n_action_tokens == 24 and len(steps["1"]) == 8
    assert rg.compute_group_advantages(eps, cfg) == rg.compute_group_advantages(selected, cfg)
    assert rg.plan_episode_scales(selected, cfg)["1"] == (8 * 12, 8 * 3.0)


def test_normalized_group_r_var_and_prefix_bank(tmp_path):
    sc_small = {"events": [{"id": "e1", "milestone": True}, {"id": "e2", "milestone": True}]}
    sc_large = {"events": [{"id": f"e{i}", "milestone": True} for i in range(7)]}
    # 50/50 full success vs 0 should give identical normalized variance (0.25) regardless of milestone count
    v_small = tg.normalized_group_r_var([0.0, 4.0], sc_small)
    v_large = tg.normalized_group_r_var([0.0, 14.0], sc_large)
    assert abs(v_small - 0.25) < 1e-9 and abs(v_large - 0.25) < 1e-9

    bank_p = tmp_path / "bank.json"
    bank_p.write_text(json.dumps({
        "5": [{"path": "results/eval/x/L05_00.json", "steps": 25}],
        "10": [{"path": "results/eval/x/L10_00.json", "steps": 20}],   # held-out: must be dropped
    }))
    bank = tg.load_prefix_bank(str(bank_p))
    assert set(bank.keys()) == {5}
    cfg = tg.load_config(ROOT / "configs/rl/default.json")
    ns = tg._eval_args_ns(cfg, prefix=bank[5][0])
    assert ns.prefix.endswith("L05_00.json") and ns.prefix_steps == 25 and ns.cap is None


def test_batched_action_grammar_logits_processor():
    import torch
    import action_grammar as ag

    vocab = ["<think>", "hi", "</think>", "<|action_start|>", "0", " ", ";", "W", "A", "D", "<|action_end|>", "<eos>"]
    g = ag.ActionGrammar(vocab, ("W", "A", "D"))
    decode = lambda ids: "".join(vocab[i] for i in ids)  # noqa: E731
    proc = ag.make_logits_processor(g, decode, prompt_len=1, eos_ids=[11])
    # Row 0 still inside <think> (unconstrained); Row 1 closed </think> (must allow <|action_start|> / space, ban "hi")
    input_ids = torch.tensor([[0, 1], [0, 2]])
    scores = torch.zeros((2, len(vocab)))
    out = proc(input_ids, scores)
    assert torch.isfinite(out[0, 1])                      # Row 0 unconstrained
    assert torch.isinf(out[1, 1]) and out[1, 1] < 0       # Row 1 bans "hi"
    assert torch.isfinite(out[1, 3])                      # Row 1 allows <|action_start|>


def test_compact_prompt_propagates_through_build_rollout_steps(tmp_path):
    from PIL import Image

    fdir = tmp_path / "frames"
    fdir.mkdir()
    for t in (0, 1):
        for r in sf.ROLES:
            Image.new("RGB", (390, 288), (10, 20, 30)).save(fdir / f"{t:04d}_{r}.jpg")
    act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
    ep = {
        "level": 5,
        "outcome": "timeout",
        "steps": 2,
        "steps_log": [
            {"t": 0, "wg": {"text": f"<think>\nwg@1,1 go:R/walk\n</think>\n\n{act}", "token_ids": [198, 42],
                            "action": act, "msg": None, "extra": ""},
             "fb": {"text": f"<think>\nfb@1,1 go:R/walk\n</think>\n\n{act}", "action": act, "msg": None, "extra": ""}},
            {"t": 1, "wg": {"text": f"<think>\n<msg>NEED blue platform @4,6: stuck</msg>\n</think>\n\n{act}",
                            "action": act, "msg": "NEED blue platform @4,6: stuck", "extra": ""},
             "fb": {"text": f"<think>\nfb@1,1 go:R/walk\n</think>\n\n{act}", "action": act, "msg": None, "extra": ""}},
        ],
    }
    recs = rg.build_rollout_steps(ep, fdir, episode_id="L05_g00", max_history=1, prompt_style="compact")
    assert len(recs) == 4
    assert all(r.prompt_style == "compact" for r in recs)
    wg_t0 = [r for r in recs if r.role == "wg" and r.t == 0][0]
    fb_t0 = [r for r in recs if r.role == "fb" and r.t == 0][0]
    assert wg_t0.token_ids == [198, 42] and fb_t0.token_ids is None
    chat = rg.step_to_chat(recs[0], image_height=288)
    sys_txt = chat[0]["content"]
    assert "F1-F12" not in sys_txt and "diamond" not in sys_txt.lower()


def test_sample_level_prefers_high_variance():
    sampler = rg.LevelSampler([1, 3, 5], ema_decay=0.0, min_prob=0.05)
    sampler.update(1, 0.0)
    sampler.update(3, 2.0)
    sampler.update(5, 0.0)
    rng = random.Random(0)
    draws = [tg.sample_level(sampler, rng) for _ in range(400)]
    assert draws.count(3) > 300 and draws.count(1) >= 5 and draws.count(5) >= 5


def test_find_latest_checkpoint_and_eval_args(tmp_path):
    assert tg.find_latest_checkpoint(tmp_path) is None

    c10 = tmp_path / "checkpoint-iter-0010"
    c10.mkdir()
    (c10 / "grpo_state.json").write_text(json.dumps({"iteration": 10}))

    c20 = tmp_path / "checkpoint-iter-0020"
    c20.mkdir()
    (c20 / "grpo_state.json").write_text(json.dumps({"iteration": 20, "has_optimizer": True}))
    (c20 / "optimizer.pt").write_bytes(b"stub")

    # Incomplete / corrupt newer checkpoints must be ignored in favor of c20
    (tmp_path / "checkpoint-iter-0030").mkdir()                                            # missing grpo_state.json
    c40 = tmp_path / "checkpoint-iter-0040"
    c40.mkdir()
    (c40 / "grpo_state.json").write_text("{truncated")                                     # corrupt JSON
    c50 = tmp_path / "checkpoint-iter-0050"
    c50.mkdir()
    (c50 / "grpo_state.json").write_text(json.dumps({"iteration": 50, "has_optimizer": True}))  # missing optimizer.pt
    (tmp_path / ".checkpoint-iter-0060.tmp-999").mkdir()                                   # hidden staging dir

    assert tg.find_latest_checkpoint(tmp_path).name == "checkpoint-iter-0020"

    cfg = tg.load_config(ROOT / "configs/rl/default.json")
    ns = tg._eval_args_ns(cfg)
    assert ns.trace == "frames" and ns.clock == "fixed" and ns.prompt_style == "compact" and ns.history == 1


def test_save_and_resume_restores_optimizer_and_rng_exact_trajectory(tmp_path):
    import torch

    class SaveableLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.lin(x)

        def save_pretrained(self, d: Path):
            torch.save(self.state_dict(), d / "weights.pt")

    class DummyProc:
        def save_pretrained(self, d: Path):
            (d / "proc.json").write_text("{}")

    torch.manual_seed(123)
    m1 = SaveableLinear()
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-2)
    rng1 = random.Random(42)
    sampler1 = rg.LevelSampler([1, 2, 3, 5], ema_decay=0.7, min_prob=0.05)

    # Warm up AdamW moments (exp_avg, exp_avg_sq, step) + advance RNG & sampler state
    x_a = torch.randn(3, 4)
    for _ in range(2):
        opt1.zero_grad()
        (m1(x_a) ** 2).sum().backward()
        opt1.step()
        lv = tg.sample_level(sampler1, rng1)
        _ = rng1.random()
        sampler1.update(lv, 0.35)

    ckpt = tg.save_checkpoint(
        tmp_path, "checkpoint-iter-0002", m1, DummyProc(),
        {"iteration": 2, "var_ema": sampler1.var_ema, "stage": "rl_a"},
        optimizer=opt1, rng=rng1,
    )
    assert tg.is_complete_checkpoint(ckpt)
    assert tg.find_latest_checkpoint(tmp_path) == ckpt
    assert (ckpt / "optimizer.pt").is_file() and (ckpt / "rng_state.pt").is_file()

    # Continue uninterrupted for 1 more step + 8 RNG draws + torch draw
    x_next = torch.randn(3, 4)
    opt1.zero_grad()
    (m1(x_next) ** 2).sum().backward()
    opt1.step()
    w_cont = m1.lin.weight.detach().clone()
    draws_cont = [(tg.sample_level(sampler1, rng1), rng1.random()) for _ in range(8)]

    # Resume from checkpoint into fresh model / optimizer / sampler / rng
    m2 = SaveableLinear()
    m2.load_state_dict(torch.load(ckpt / "weights.pt", map_location="cpu", weights_only=True))
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-2)
    rng2 = random.Random(42)
    sampler2 = rg.LevelSampler([1, 2, 3, 5], ema_decay=0.7, min_prob=0.05)

    start_it = tg.load_resume_state(ckpt, sampler2, rng2, optimizer=opt2)
    assert start_it == 2
    assert sampler2.var_ema == sampler1.var_ema

    x_next_resumed = torch.randn(3, 4)
    assert torch.equal(x_next_resumed, x_next)
    opt2.zero_grad()
    (m2(x_next_resumed) ** 2).sum().backward()
    opt2.step()
    assert torch.allclose(m2.lin.weight.detach(), w_cont, atol=1e-7)
    draws_resumed = [(tg.sample_level(sampler2, rng2), rng2.random()) for _ in range(8)]
    assert draws_resumed == draws_cont


def test_trim_generated_ids_and_local_policy_preserves_sampled_tokens():
    import eval_sema as ev

    vocab = [
        "<think>", "\n", "ok", "</think>", "\n\n",
        "<|action_start|>", "0", " ", ";", "D", "<|action_end|>",
        "<|im_end|>", "<|endoftext|>",
    ]
    vid = {s: i for i, s in enumerate(vocab)}
    decode = lambda ids: "".join(vocab[i] for i in ids)  # noqa: E731
    eos_ids = [vid["<|im_end|>"], vid["<|endoftext|>"]]

    # 1. Completed action followed by batch pad_token_id (<|im_end|>) -> trim right at <|action_end|>
    act_ids = [
        vid["\n"], vid["ok"], vid["</think>"], vid["\n\n"],
        vid["<|action_start|>"], vid["0"], vid[" "], vid["0"], vid[" "], vid["0"],
        vid[";"], vid["D"], vid[";"], vid["D"], vid[";"], vid["D"],
        vid[";"], vid["D"], vid[";"], vid["D"], vid[";"], vid["D"],
        vid["<|action_end|>"],
    ]
    sampled, raw_t = tg.trim_generated_ids(act_ids + [vid["<|im_end|>"], vid["<|im_end|>"]], decode, eos_ids)
    assert sampled == act_ids
    assert vid["<|im_end|>"] not in sampled
    assert raw_t.endswith("<|action_end|>")
    assert ev.finish_text(raw_t).startswith("<think>")

    # 2. Truncated mid-action at max_new_tokens -> finish_text appends <|action_end|>, sampled_ids excludes it
    trunc_ids = act_ids[:-1]
    s_tr, raw_tr = tg.trim_generated_ids(trunc_ids, decode, eos_ids)
    assert s_tr == trunc_ids
    assert vid["<|action_end|>"] not in s_tr
    assert ev.finish_text(raw_tr).endswith("<|action_end|>")

    # 3. Early EOS inside <think> followed by batch padding -> keep ONLY the first sampled EOS token
    early = [vid["\n"], vid["ok"], vid["<|im_end|>"], vid["<|im_end|>"], vid["<|im_end|>"]]
    s_eos, raw_eos = tg.trim_generated_ids(early, decode, eos_ids)
    assert s_eos == [vid["\n"], vid["ok"], vid["<|im_end|>"]]
    assert raw_eos == "\nok"

    # 4. End-to-end LocalModelPolicy returns exact sampled token_ids in 4th tuple element while finishing text
    import torch

    class FakeTok:
        pad_token_id = vid["<|im_end|>"]
        padding_side = "right"

        def __len__(self):
            return len(vocab)

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab[i] for i in ids)

        def convert_tokens_to_ids(self, s):
            return vid.get(s)

    class FakeInputs(dict):
        def to(self, _dev):
            return self

    class FakeProc:
        def __init__(self):
            self.tokenizer = FakeTok()

        def apply_chat_template(self, conv, **_kw):
            # Prompt length 2 ending in <think>
            return FakeInputs(input_ids=torch.tensor([[vid["ok"], vid["<think>"]]], dtype=torch.long))

    class FakeModel:
        device = torch.device("cpu")

        def __init__(self, gen_row):
            self._gen_row = gen_row
            self.last_gen_kwargs = None

        def generate(self, input_ids, **kw):
            self.last_gen_kwargs = kw
            return torch.cat([input_ids, torch.tensor([self._gen_row], dtype=torch.long)], dim=1)

    # Row truncated before <|action_end|>: finished text has <|action_end|>, token_ids does NOT;
    # sampling warpers (top_k/top_p/min_p/typical_p/cutoffs/repetition_penalty) must be explicitly disabled.
    fm = FakeModel(trunc_ids)
    pol = tg.LocalModelPolicy(fm, FakeProc(), temperature=0.7, bf16_autocast=False, max_batch=1)
    try:
        text, _dt, err, meta = pol([{"role": "user", "content": "hi"}], seed=0)
    finally:
        pol.close()
    assert err is None
    assert text.startswith("<think>") and text.endswith("<|action_end|>")
    assert meta == {"token_ids": trunc_ids}
    assert vid["<think>"] not in meta["token_ids"]
    assert vid["<|action_end|>"] not in meta["token_ids"]
    assert fm.last_gen_kwargs["do_sample"] is True
    assert fm.last_gen_kwargs["temperature"] == 0.7
    assert fm.last_gen_kwargs["top_k"] == 0
    assert fm.last_gen_kwargs["top_p"] == 1.0
    assert fm.last_gen_kwargs["min_p"] is None
    assert fm.last_gen_kwargs["typical_p"] == 1.0
    assert fm.last_gen_kwargs["epsilon_cutoff"] == 0.0
    assert fm.last_gen_kwargs["eta_cutoff"] == 0.0
    assert fm.last_gen_kwargs["repetition_penalty"] == 1.0


def test_step2d_tokenizer_excludes_prefilled_think_im_end_nl_and_finish_text():
    ckpt = ROOT / "checkpoints/sft_step2d_msg/final_bf16"
    if not ckpt.exists():
        pytest.skip("Step 2d checkpoint not present locally")

    import torch
    from PIL import Image
    from transformers import AutoProcessor
    import eval_sema as ev
    from train_sft import Labeller

    proc = AutoProcessor.from_pretrained(str(ckpt))
    tok = proc.tokenizer
    lab = Labeller(tok, action_mask=True)
    im = Image.new("RGB", (390, 288), (10, 20, 30))
    cfg = rg.GRPOConfig(stage="rl_a", beta_action=0.02, beta_think=0.02)

    think_id = tok.convert_tokens_to_ids("<think>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731

    # 1. Exact rollout token_ids with non-canonical BPE split (" " + ";" instead of " ;")
    sp_id = tok.encode(" ", add_special_tokens=False)[0]
    semi_id = tok.encode(";", add_special_tokens=False)[0]
    d_id = tok.encode("D", add_special_tokens=False)[0]
    pref_ids = tok.encode("\nwg@1,1 go:R/walk\n</think>\n\n<|action_start|>0 0 0", add_special_tokens=False)
    end_ids = tok.encode("<|action_end|>", add_special_tokens=False)
    sampled_ids = pref_ids + [sp_id, semi_id, sp_id, d_id] * 6 + end_ids

    step = rg.StepRecord(
        episode_id="ep0", level=5, role="wg", t=0, history=[], current_image=Path("x.jpg"),
        current_extra="", target_text=ev.finish_text(decode(sampled_ids)), has_msg=False,
        prompt_style="compact", token_ids=sampled_ids,
    )
    ts = rg.tokenize_rollout_step(step, proc, lab, cfg, image_height=288, image_loader=lambda p, h: im)
    assert ts is not None
    # Exact sampled token IDs preserved (no re-tokenization collapse, no <think>, no <|im_end|>, no trailing \n)
    assert ts.target_ids.tolist() == sampled_ids
    assert ts.target_ids[0].item() != think_id
    assert im_end_id not in ts.target_ids.tolist()
    assert ts.item["input_ids"][0, -len(sampled_ids):].tolist() == sampled_ids
    assert ts.item["input_ids"][0, -len(sampled_ids) - 1].item() == think_id

    # 2. Truncated rollout where finish_text appends <|action_end|>: appended tokens excluded from PG and KL
    trunc_ids = pref_ids + [sp_id, semi_id, sp_id, d_id] * 6
    finished_trunc = ev.finish_text(decode(trunc_ids))
    assert finished_trunc.endswith("<|action_end|>")
    step_trunc = rg.StepRecord(
        episode_id="ep0", level=5, role="wg", t=1, history=[], current_image=Path("x.jpg"),
        current_extra="", target_text=finished_trunc, has_msg=False,
        prompt_style="compact", token_ids=trunc_ids,
    )
    ts_trunc = rg.tokenize_rollout_step(step_trunc, proc, lab, cfg, image_height=288, image_loader=lambda p, h: im)
    assert ts_trunc is not None
    assert ts_trunc.target_ids.tolist() == trunc_ids
    assert "<|action_end|>" not in decode(ts_trunc.target_ids.tolist())

    # 3. Fallback path (token_ids=None) also excludes <think>, <|im_end|>, and trailing \n
    canon_text = "\nwg@1,1 go:R/walk\n</think>\n\n<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
    canon_ids = tok.encode(canon_text, add_special_tokens=False)
    step_fb = rg.StepRecord(
        episode_id="ep0", level=5, role="wg", t=2, history=[], current_image=Path("x.jpg"),
        current_extra="", target_text="<think>" + canon_text, has_msg=False,
        prompt_style="compact", token_ids=None,
    )
    ts_fb = rg.tokenize_rollout_step(step_fb, proc, lab, cfg, image_height=288, image_loader=lambda p, h: im)
    assert ts_fb is not None
    assert ts_fb.target_ids.tolist() == canon_ids
    assert ts_fb.target_ids[0].item() != think_id
    assert im_end_id not in ts_fb.target_ids.tolist()
    assert decode(ts_fb.target_ids.tolist()) == canon_text
    assert ts_fb.item["input_ids"][0, -len(canon_ids):].tolist() == canon_ids
    assert ts_fb.item["input_ids"][0, -len(canon_ids) - 1].item() == think_id

    # Verify logits slicing aligns 1:1 with sampled target_ids (zero unsampled positions in PG or KL)
    vocab_n = len(tok)
    logits = torch.randn(len(canon_ids), vocab_n, requires_grad=True)
    with torch.no_grad():
        lp_old, _ = rg.masked_token_logprobs(logits.detach(), ts_fb.target_ids, ts_fb.mask_ids)
        lp_ref = lp_old - 0.1
    loss, m = rg.step_grpo_loss(
        logits, ts_fb.target_ids, ts_fb.mask_ids, lp_old, lp_ref,
        action_start_idx=ts_fb.action_start_idx, has_msg=False, a_task=1.0, a_eff=0.0, cfg=cfg,
    )
    loss.backward()
    assert m["action_tokens"] == ts_fb.n_action_tokens
    assert abs(m["think_tokens_w"] - ts_fb.n_think_tokens_weighted) < 1e-6


def test_nocomm_context_matches_across_sft_rollout_and_grpo(tmp_path, monkeypatch):
    import asyncio
    import base64
    import concurrent.futures as cf
    import io
    from PIL import Image
    import sema_format as bs
    import eval_sema as ev
    import record_demo as rd

    # 1. Tiny JPEG frame for mocked browser capture3
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), (30, 40, 50)).save(buf, "JPEG", quality=85)
    jpg_b64 = base64.b64encode(buf.getvalue()).decode()

    class FakeKeyboard:
        async def up(self, _k):
            pass

        async def down(self, _k):
            pass

    class FakePage:
        def __init__(self):
            self.keyboard = FakeKeyboard()
            self._cap_calls = 0

        async def evaluate(self, script, arg=None):
            if "capture3" in script:
                self._cap_calls += 1
                return {"frames": {"full": jpg_b64, "hide_fb": jpg_b64, "hide_wg": jpg_b64}}
            if "getState" in script:
                # Step 0 playing (before first capture3), step 1 terminal death (after 1 policy step)
                alive = self._cap_calls < 1
                return {
                    "game_state": {
                        "player": {"x": 200, "y": 500, "vx": 0, "vy": 0, "alive": alive},
                        "watergirl": {"x": 300, "y": 500, "vx": 0, "vy": 0, "alive": True},
                        "fireboy_distance_to_goal": 400.0,
                        "watergirl_distance_to_goal": 400.0,
                    },
                    "terminal": {"isTerminal": not alive, "outcome": None},
                }
            if "drain" in script:
                return {"events": []}
            if "arm" in script:
                return {}
            if "__semaMechanisms" in script:
                return {"groups": {}, "devices": []}
            if "__semaClock.fix" in script:
                return {"aligned": True}
            return None

    class FakeMgr:
        def __init__(self):
            self.page = FakePage()

        async def pause_game(self):
            pass

        async def resume_game(self):
            pass

    async def fake_new_episode(_mgr, _url, _first):
        pass

    monkeypatch.setattr(rd, "new_episode", fake_new_episode)

    act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
    seen_rollout_msgs: list[list[dict]] = []

    def recording_policy(messages, seed=None):
        seen_rollout_msgs.append(messages)
        return f"<think>\nwg@1,1 go:R/walk\n</think>\n\n{act}", 0.01, None

    cfg = tg.load_config(ROOT / "configs/rl/default.json", {"comm": "none", "cap": 3})
    eval_args = tg._eval_args_ns(cfg)
    fdir = tmp_path / "frames"
    pool = cf.ThreadPoolExecutor(max_workers=2)
    try:
        ep = asyncio.run(ev.run_episode(FakeMgr(), "http://local", 5, eval_args, recording_policy, True, pool, fdir, seed=0))
    finally:
        pool.shutdown(wait=True)

    assert ep["comm"] == "none"
    assert len(seen_rollout_msgs) == 2

    # Rollout messages (eval_sema) vs GRPO reconstructed messages (both explicit comm_prompt and inferred from ep["comm"])
    recs_explicit = rg.build_rollout_steps(
        ep, fdir, episode_id="L05_g00", hist_actions=False,
        comm_prompt=sf.comm_enabled(cfg.comm), max_history=cfg.history, prompt_style=cfg.prompt_style,
    )
    recs_inferred = rg.build_rollout_steps(
        ep, fdir, episode_id="L05_g00", hist_actions=False,
        max_history=cfg.history, prompt_style=cfg.prompt_style,
    )
    assert len(recs_explicit) == 2 and len(recs_inferred) == 2

    for rec_exp, rec_inf, roll_msgs in zip(recs_explicit, recs_inferred, seen_rollout_msgs):
        assert rec_exp.comm_prompt is False and rec_inf.comm_prompt is False
        grpo_msgs = rg.step_to_prompt_chat(rec_exp, image_height=cfg.image_height)
        sft_sample = bs.strip_msgs({
            "role": rec_exp.role, "level": 5, "prompt_style": cfg.prompt_style, "hist_actions": "none",
            "msg": "NEED x @1,1", "w_action": 1.0, "action": act,
            "current": {"image": "x.jpg", "extra": "Open tasks:\n#1"},
            "history": [],
        })
        sft_msgs, _ = bs.to_chat(sft_sample)

        expected_sys = sf.system_prompt(rec_exp.role, 5, comm=False, style=cfg.prompt_style)
        assert roll_msgs[0]["content"] == expected_sys
        assert grpo_msgs[0]["content"] == expected_sys
        assert sft_msgs[0]["content"] == expected_sys
        assert "<msg>" not in expected_sys and "Teammate messages" not in expected_sys
        # Turn structure: system + user (+ prefilled assistant "<think>" in GRPO prompt)
        assert [m["role"] for m in roll_msgs] == ["system", "user"]
        assert [m["role"] for m in sft_msgs] == ["system", "user"]
        assert [m["role"] for m in grpo_msgs] == ["system", "user", "assistant"]
        assert grpo_msgs[-1] == {"role": "assistant", "content": "<think>"}

    # Full prompt style also stays aligned when comm=none
    sft_full = bs.strip_msgs({
        "role": "fb", "level": 7, "prompt_style": "full", "msg": "POS 1,1", "w_action": 1.0,
        "action": act, "current": {"image": "x.jpg", "extra": ""}, "history": [],
    })
    sft_full_msgs, _ = bs.to_chat(sft_full)
    roll_full_msgs = ev.build_messages("fb", 7, [], "data:x", "", comm_prompt=sf.comm_enabled("none"), prompt_style="full")
    assert sft_full_msgs[0]["content"] == roll_full_msgs[0]["content"]
    assert "**Communication**" not in sft_full_msgs[0]["content"]


def test_split_prefix_milestones_and_outcomes_payload(tmp_path):
    sidecar = {
        "events": [
            {"id": "group0_on", "milestone": False},
            {"id": "group0_open", "milestone": True},
            {"id": "group1_open", "milestone": True},
            {"id": "group2_open", "milestone": True},
            {"id": "exit_fb", "milestone": True},
        ]
    }
    first_hit = {"group0_on": 5, "group0_open": 12, "group1_open": 20, "group2_open": 21, "exit_fb": None}

    no_pre = tg.split_prefix_milestones(first_hit, sidecar, prefix_steps=0)
    assert no_pre["prefix_milestones"] == []
    assert no_pre["post_prefix_milestones"] == ["group0_open", "group1_open", "group2_open"]

    # Boundary check: track[t] is captured before step t's action executes, so <= 20 is prefix, > 20 is post-handover.
    with_pre = tg.split_prefix_milestones(first_hit, sidecar, prefix_steps=20)
    assert with_pre["prefix_milestones"] == ["group0_open", "group1_open"]
    assert with_pre["post_prefix_milestones"] == ["group2_open"]
    assert with_pre["n_prefix_milestones"] == 2 and with_pre["n_post_prefix_milestones"] == 1

    grpo_cfg = rg.GRPOConfig(stage="rl_a", death_discount=0.5)
    ep0 = {
        "episode": 0, "level": 7, "seed": 7000, "outcome": "timeout", "steps": 600, "cap": 600,
        "death": None, "softlock": None, "n_messages": 3, "messages": {"POS": 2, "NEED": 1},
        "header_error_rate": 0.0, "open_tasks_end": 1,
        "errors": {"unparsed": 2, "illegal_keys": 1, "request": 0, "msg_cut": 1},
        "latency_mean_s": 0.85,
        "prefix": {"src": "p.json", "steps": 20, "pos": {"fb": [1, 2]}},
    }
    ep1 = {
        "episode": 1, "level": 7, "seed": 7001, "outcome": "death", "steps": 45, "cap": 600,
        "death": "fireboy", "softlock": None, "n_messages": 0, "messages": {},
        "header_error_rate": None, "open_tasks_end": 0,
        "errors": {"unparsed": 0, "illegal_keys": 0, "request": 1},
        "latency_mean_s": 0.72,
        "prefix": {"src": "p.json", "steps": 20, "pos": {"fb": [1, 2]}},
    }
    oc0 = rg.EpisodeOutcome("L07_g00", 7, r_task=3.0, success=False, died=False, comm_tokens=18, n_messages=3,
                            bad_headers=0, false_dones=1, n_action_tokens=100, n_think_tokens_weighted=15.0, cot_tokens=60)
    oc1 = rg.EpisodeOutcome("L07_g01", 7, r_task=1.0, success=False, died=True, comm_tokens=0, n_messages=0,
                            bad_headers=0, false_dones=0, n_action_tokens=20, n_think_tokens_weighted=3.0, cot_tokens=10)
    info0 = {"first_hit": first_hit, "raw": 3.0, "milestones_hit": 3, "milestones_total": 4,
             "completion_bonus": 0.0, "skipped_malformed_steps": 1}
    info1 = {"first_hit": {"group0_on": 5, "group0_open": 12, "group1_open": 20, "group2_open": None, "exit_fb": None},
             "raw": 2.0, "milestones_hit": 2, "milestones_total": 4,
             "completion_bonus": 0.0, "skipped_malformed_steps": 0}

    payload = tg.build_outcomes_payload(
        iteration=1, level=7, stage="rl_a", pre_entry={"path": "p.json", "steps": 20},
        rollouts=[(ep0, tmp_path / "f0"), (ep1, tmp_path / "f1")],
        outcomes=[oc0, oc1], infos=[info0, info1],
        tokenized_by_ep={"L07_g00": [object(), object()], "L07_g01": [object()]},
        sidecar=sidecar, grpo_cfg=grpo_cfg,
    )
    assert payload["iteration"] == 1 and payload["group_size"] == 2
    e0, e1 = payload["episodes"]
    assert e0["first_hit"] == first_hit
    assert e0["timeout"] is True and e0["died"] is False
    assert e0["milestones"]["prefix_milestones"] == ["group0_open", "group1_open"]
    assert e0["milestones"]["post_prefix_milestones"] == ["group2_open"]
    assert e0["invalid_actions"] == {"unparsed": 2, "illegal_keys": 1, "request_errors": 0, "no_frames": 0, "skipped_malformed_steps": 1}
    assert e0["comm"]["comm_tokens"] == 18 and e0["comm"]["false_dones"] == 1 and e0["comm"]["msg_cut"] == 1
    assert e0["reward_breakdown"]["r_task"] == 3.0 and e0["reward_breakdown"]["a_task"] > 0
    assert e1["died"] is True and e1["death"] == "fireboy" and e1["timeout"] is False
    assert e1["milestones"]["post_prefix_milestones"] == []
    assert e1["invalid_actions"]["request_errors"] == 1
    assert e1["reward_breakdown"]["a_task"] < 0


def test_classify_update_skip_distinguishes_zero_variance_vs_empty_data():
    cfg = rg.GRPOConfig(stage="rl_a")
    ep_a = rg.EpisodeOutcome("e0", 1, r_task=1.0, success=False, died=False)
    ep_b = rg.EpisodeOutcome("e1", 1, r_task=1.0, success=False, died=False)
    ep_c = rg.EpisodeOutcome("e1", 1, r_task=2.0, success=False, died=False)

    # Zero variance with valid steps
    r1 = tg.classify_update_skip([ep_a, ep_b], {"e0": [object()], "e1": [object()]}, cfg, {"skipped_zero_adv": True})
    assert r1 == {"tokenized_steps": 2, "skipped_zero_variance": True, "skipped_empty_data": False, "skip_reason": "zero_variance"}

    # The same returns do not stop an update whose advantages come from the critic
    r = tg.classify_update_skip([ep_a, ep_b], {"e0": [object()], "e1": [object()]}, rg.GRPOConfig(stage="ctde_ccg"), {"skipped_zero_adv": False})
    assert r["skip_reason"] == "none" and not r["skipped_zero_variance"]

    # Non-zero variance but empty tokenized data
    r2 = tg.classify_update_skip([ep_a, ep_c], {"e0": [], "e1": []}, cfg, {"skipped_zero_adv": True})
    assert r2 == {"tokenized_steps": 0, "skipped_zero_variance": False, "skipped_empty_data": True, "skip_reason": "empty_data"}

    # Both zero variance and empty data
    r3 = tg.classify_update_skip([ep_a, ep_b], {"e0": [], "e1": []}, cfg, {"skipped_zero_adv": True})
    assert r3 == {"tokenized_steps": 0, "skipped_zero_variance": True, "skipped_empty_data": True, "skip_reason": "zero_variance_and_empty_data"}

    # Normal update (neither skipped)
    r4 = tg.classify_update_skip([ep_a, ep_c], {"e0": [object()], "e1": [object()]}, cfg, {"skipped_zero_adv": False})
    assert r4 == {"tokenized_steps": 2, "skipped_zero_variance": False, "skipped_empty_data": False, "skip_reason": "none"}


def test_rollout_trace_roundtrip_keeps_summary_glob_unambiguous(tmp_path):
    import gzip

    path = tmp_path / "L04_g01.json"
    episode = {"level": 4, "steps_log": [{"t": 0, "fb": {"msg": "踩开关"}}]}
    tg._save_rollout(path, episode, keep_trace=False)
    assert json.loads(path.read_text()) == {"level": 4}
    tg._save_rollout(path, episode, keep_trace=True)
    assert list(tmp_path.glob("L*_g*.json")) == [path]
    summary = json.loads(path.read_text())
    assert "steps_log" not in summary
    with gzip.open(tmp_path / summary["steps_file"], "rt") as f:
        assert json.load(f) == episode["steps_log"]


def test_seeded_sampling_is_independent_of_arrival_order_and_batch_size():
    import torch

    scores = torch.tensor([[1., 1., -torch.inf, 0.5], [0.5, 0., 1., -torch.inf]])
    pair = tg.RequestSampler([31, 44], scores.device, temperature=0.8)
    reverse = tg.RequestSampler([44, 31], scores.device, temperature=0.8)
    single = tg.RequestSampler([44], scores.device, temperature=0.8)
    for _ in range(8):
        actual = pair(None, scores)
        assert torch.equal(actual.flip(0), reverse(None, scores.flip(0)))
        assert torch.equal(actual[1:], single(None, scores[1:]))
        assert torch.isneginf(actual[0, 2]) and torch.isneginf(actual[1, 3])
        assert (actual.isfinite().sum(-1) == 1).all()


def test_local_policy_tracks_generate_batch_histogram():
    import concurrent.futures as cf
    import torch

    vocab = ["<think>", "ok", "</think>", "<|action_start|>", "0", " ", ";", "D", "<|action_end|>", "<|im_end|>"]
    vid = {s: i for i, s in enumerate(vocab)}

    class FakeTok:
        pad_token_id = vid["<|im_end|>"]
        padding_side = "right"
        def __len__(self): return len(vocab)
        def decode(self, ids, skip_special_tokens=False): return "".join(vocab[i] for i in ids)
        def convert_tokens_to_ids(self, s): return vid.get(s)

    class FakeInputs(dict):
        def to(self, _dev): return self

    class FakeProc:
        def __init__(self): self.tokenizer = FakeTok()
        def apply_chat_template(self, conv, **_kw):
            bsz = len(conv) if isinstance(conv, list) and conv and isinstance(conv[0], list) else 1
            return FakeInputs(input_ids=torch.full((bsz, 2), vid["<think>"], dtype=torch.long))

    class FakeModel:
        device = torch.device("cpu")
        def generate(self, input_ids, **_kw):
            bsz = input_ids.shape[0]
            tail = torch.tensor([[vid["ok"], vid["<|im_end|>"]]] * bsz, dtype=torch.long)
            return torch.cat([input_ids, tail], dim=1)

    pol = tg.LocalModelPolicy(FakeModel(), FakeProc(), temperature=0.0, bf16_autocast=False, max_batch=4, batch_wait_ms=40.0)
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(pol, [{"role": "user", "content": f"q{i}"}], i) for i in range(4)]
            for f in futs:
                _ = f.result()
        stats = pol.pop_batch_stats()
        assert stats["generate_requests"] == 4
        assert stats["generate_calls"] >= 1
        assert sum(int(k) * v for k, v in stats["generate_batch_hist"].items()) == 4
        assert stats["generate_batch_mean"] == round(4 / stats["generate_calls"], 3)
        # Popping resets the histogram for the next iteration
        empty = pol.pop_batch_stats()
        assert empty == {"generate_calls": 0, "generate_requests": 0, "generate_batch_mean": 0.0, "generate_batch_hist": {}}

        # One of two active games terminates before it can submit requests. The remaining
        # pair should be released promptly, then four requests can coalesce on the next group.
        pol.batch_wait_s = 30
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            pair = [ex.submit(pol, [{"role": "user", "content": f"pair{i}"}], i) for i in range(2)]
            pol.set_active_rollouts(1)
            for future in pair:
                assert future.result(timeout=2)[2] is None
            pol.set_active_rollouts(2)
            full = [ex.submit(pol, [{"role": "user", "content": f"full{i}"}], i) for i in range(4)]
            for future in full:
                assert future.result(timeout=2)[2] is None
        assert pol.pop_batch_stats()["generate_batch_hist"] == {"2": 1, "4": 1}
    finally:
        pol.close()


def test_resume_from_specific_iter_lr_override_ref_mismatch_and_metrics_dedup(tmp_path):
    import torch

    class SaveableLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 2)
        def forward(self, x):
            return self.lin(x)
        def save_pretrained(self, d: Path):
            torch.save(self.lin.state_dict(), d / "weights.pt")

    class DummyProc:
        def save_pretrained(self, d: Path):
            (d / "proc.json").write_text("{}")

    sft_ref = tmp_path / "sft_ref"
    sft_ref.mkdir()
    other_ref = tmp_path / "other_ref"
    other_ref.mkdir()
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()

    m = SaveableLinear()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-6, weight_decay=0.0)
    rng = random.Random(7)
    sampler = rg.LevelSampler([1, 2, 3], ema_decay=0.7, min_prob=0.05)
    sampler.update(2, 0.42)
    (m(torch.randn(2, 4)) ** 2).sum().backward()
    opt.step()

    c10 = tg.save_checkpoint(
        out_dir, "checkpoint-iter-0010", m, DummyProc(),
        {"iteration": 10, "var_ema": sampler.var_ema, "stage": "rl_a",
         "ref_model": str(sft_ref.resolve()), "comm": "msg", "prompt_style": "compact",
         "levels": [1, 2, 3], "lr": 2e-6},
        optimizer=opt, rng=rng,
    )
    c20 = tg.save_checkpoint(
        out_dir, "checkpoint-iter-0020", m, DummyProc(),
        {"iteration": 20, "var_ema": sampler.var_ema, "stage": "rl_a",
         "ref_model": str(sft_ref.resolve()), "comm": "msg", "prompt_style": "compact",
         "levels": [1, 2, 3], "lr": 2e-6},
        optimizer=opt, rng=rng,
    )
    assert c10.is_dir() and c20.is_dir()

    # 1. Fresh run (resume=False) must refuse to overwrite existing checkpoints/metrics
    cfg_fresh = tg.TrainGRPOConfig(model=str(sft_ref), ref_model=str(sft_ref), output_dir=str(out_dir),
                                   levels=[1, 2, 3], resume=False)
    with pytest.raises(ValueError, match="already contains"):
        tg.resolve_resume_checkpoint(out_dir, cfg_fresh)

    # 2. Explicit --resume-from-iter 10 selects iter 10 (not latest iter 20)
    cfg_r10 = tg.TrainGRPOConfig(model=str(sft_ref), ref_model=str(sft_ref), output_dir=str(out_dir),
                                 levels=[1, 2, 3], resume=True, resume_from_iter=10, lr=5e-7)
    picked = tg.resolve_resume_checkpoint(out_dir, cfg_r10)
    assert picked == c10

    # Missing target iter raises clearly
    cfg_r15 = tg.TrainGRPOConfig(model=str(sft_ref), ref_model=str(sft_ref), output_dir=str(out_dir),
                                 levels=[1, 2, 3], resume=True, resume_from_iter=15)
    with pytest.raises(FileNotFoundError, match="checkpoint-iter-0015"):
        tg.resolve_resume_checkpoint(out_dir, cfg_r15)

    # 3. Compatibility check catches ref_model mismatch and ref_model==resume_ckpt while preserving files
    cfg_bad_ref = tg.TrainGRPOConfig(model=str(sft_ref), ref_model=str(other_ref), output_dir=str(out_dir),
                                     levels=[1, 2, 3], resume=True, resume_from_iter=10)
    with pytest.raises(ValueError, match="ref_model mismatch"):
        tg.validate_resume_compatibility(c10, cfg_bad_ref)

    cfg_self_ref = tg.TrainGRPOConfig(model=str(c10), ref_model=str(c10), output_dir=str(out_dir),
                                      levels=[1, 2, 3], resume=True, resume_from_iter=10)
    with pytest.raises(ValueError, match="fixed SFT"):
        tg.validate_resume_compatibility(c10, cfg_self_ref)

    warns = tg.validate_resume_compatibility(c10, cfg_r10)
    assert any("lr explicitly changed" in w for w in warns)

    # 4. Explicit lr_override takes effect AFTER optimizer.load_state_dict()
    m2 = SaveableLinear()
    m2.lin.load_state_dict(torch.load(c10 / "weights.pt", map_location="cpu", weights_only=True))
    opt2 = torch.optim.AdamW(m2.parameters(), lr=5e-7)
    rng2 = random.Random(0)
    sampler2 = rg.LevelSampler([1, 2, 3], ema_decay=0.7, min_prob=0.05)
    start_it = tg.load_resume_state(c10, sampler2, rng2, optimizer=opt2, lr_override=5e-7)
    assert start_it == 10
    assert opt2.param_groups[0]["lr"] == pytest.approx(5e-7)
    assert sampler2.var_ema == pytest.approx(sampler.var_ema)
    # AdamW state (step & moments) was restored, not wiped
    assert len(opt2.state) > 0

    # 5. prepare_metrics_for_resume backs up original and strips duplicate + future (>10) rows
    mp = out_dir / "metrics.jsonl"
    raw_rows = [
        {"iteration": 1, "level": 1},
        {"iteration": 10, "level": 2, "tag": "old"},
        {"iteration": 10, "level": 2, "tag": "new"},
        {"iteration": 11, "level": 3},
        {"iteration": 12, "level": 1},
    ]
    mp.write_text("".join(json.dumps(r) + "\n" for r in raw_rows) + "{corrupt_tail\n")
    clean = tg.prepare_metrics_for_resume(mp, start_iter=10)
    assert clean["kept"] == 2 and clean["dropped"] == 2 and clean["duplicates"] == 1 and clean["corrupt"] == 1
    assert clean["backup"] is not None and Path(clean["backup"]).is_file()
    cleaned_rows = [json.loads(ln) for ln in mp.read_text().splitlines() if ln.strip()]
    assert [r["iteration"] for r in cleaned_rows] == [1, 10]
    assert cleaned_rows[1]["tag"] == "new"


def test_validate_prefix_group_handover_detects_missing_mismatch_and_drift(tmp_path):
    sidecar = {
        "events": [
            {"id": "group0_open", "milestone": True},
            {"id": "group1_open", "milestone": True},
            {"id": "group2_open", "milestone": True},
        ]
    }
    pre = {"path": "p.json", "steps": 20}
    pos_ok = {"fb": {"x": 100.0, "y": 200.0, "alive": True}, "wg": {"x": 150.0, "y": 200.0, "alive": True}}

    def mk_ep(t=20, steps=60, pos=None, pos_src=None, fh=None):
        ep = {
            "steps": steps, "outcome": "timeout",
            "prefix": {"src": "p.json", "steps": 20, "t": t, "pos": pos, "pos_src": pos_src},
        }
        info = {"first_hit": fh if fh is not None else {"group0_open": 10, "group1_open": 20, "group2_open": 35}}
        return (ep, tmp_path / "f"), info

    # 1. Valid handover across group
    r0, i0 = mk_ep(pos=pos_ok, pos_src=pos_ok)
    r1, i1 = mk_ep(pos={"fb": {"x": 104.0, "y": 203.0, "alive": True}, "wg": {"x": 152.0, "y": 200.0, "alive": True}},
                   pos_src=pos_ok, fh={"group0_open": 10, "group1_open": 20, "group2_open": None})
    ok, reason, det = tg.validate_prefix_group_handover([r0, r1], [i0, i1], sidecar, pre, max_drift_px=48.0)
    assert ok is True and reason is None
    assert det["inherited_milestones"] == ["group0_open", "group1_open"]
    assert det["max_src_drift_px"] == 5.0

    # 2. Missing handover (episode ended before handover)
    r_bad, i_bad = mk_ep(t=None, steps=12, pos=None, pos_src=pos_ok)
    ok, reason, _ = tg.validate_prefix_group_handover([r0, r_bad], [i0, i_bad], sidecar, pre)
    assert ok is False and reason == "missing_handover"

    # 3. Inconsistent inherited milestones across group (<= 20 differs)
    r_inc, i_inc = mk_ep(pos=pos_ok, pos_src=pos_ok, fh={"group0_open": 10, "group1_open": 25, "group2_open": 40})
    ok, reason, _ = tg.validate_prefix_group_handover([r0, r_inc], [i0, i_inc], sidecar, pre)
    assert ok is False and reason == "inconsistent_prefix_milestones"

    # 4. Excessive drift vs source recording
    pos_drift = {"fb": {"x": 200.0, "y": 200.0, "alive": True}, "wg": {"x": 150.0, "y": 200.0, "alive": True}}
    r_dr, i_dr = mk_ep(pos=pos_drift, pos_src=pos_ok)
    ok, reason, det = tg.validate_prefix_group_handover([r0, r_dr], [i0, i_dr], sidecar, pre, max_drift_px=48.0)
    assert ok is False and reason == "handover_pos_drift" and det["drift_px"] == 100.0

    # 5. Excessive spread within group even when pos_src is absent
    r_a, i_a = mk_ep(pos=pos_ok, pos_src=None)
    r_b, i_b = mk_ep(pos=pos_drift, pos_src=None)
    ok, reason, det = tg.validate_prefix_group_handover([r_a, r_b], [i_a, i_b], sidecar, pre, max_drift_px=48.0)
    assert ok is False and reason == "group_handover_pos_spread" and det["spread_px"] == 100.0


def test_to_bf16_staged_export_whitelist_excludes_training_state_and_preserves_ckpt(tmp_path):
    import subprocess
    import torch
    from safetensors.torch import load_file, save_file

    to_bf16 = ROOT / "_local_ops/nebius/to_bf16.py"
    if not to_bf16.is_file():
        pytest.skip("to_bf16.py not present")

    ckpt = tmp_path / "checkpoint-iter-0010"
    ckpt.mkdir()
    save_file({"w": torch.randn(4, 4, dtype=torch.float32)}, str(ckpt / "model.safetensors"))
    (ckpt / "config.json").write_text(json.dumps({"dtype": "float32", "text_config": {"torch_dtype": "float32"}}))
    (ckpt / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}))
    (ckpt / "grpo_state.json").write_text(json.dumps({"iteration": 10}))
    (ckpt / "optimizer.pt").write_bytes(b"huge_optimizer_blob")
    (ckpt / "rng_state.pt").write_bytes(b"rng_blob")
    (ckpt / "training_args.bin").write_bytes(b"args_blob")

    # Mirror run_rla_stage_1gpu.sh strict whitelist (ONLY model + processor files)
    whitelist = {
        "model.safetensors.index.json", "config.json", "generation_config.json",
        "processor_config.json", "preprocessor_config.json", "image_processor_config.json",
        "video_preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
        "chat_template.jinja", "chat_template.json",
    }
    stage_src = tmp_path / "stage_src"
    stage_src.mkdir()
    for f in ckpt.iterdir():
        if f.name.endswith(".safetensors") or f.name in whitelist:
            (stage_src / f.name).symlink_to(f.resolve())

    bf16_out = tmp_path / "iter_0010_bf16"
    res = subprocess.run([sys.executable, str(to_bf16), str(stage_src), str(bf16_out)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (bf16_out / "model.safetensors").is_file()
    assert (bf16_out / "tokenizer_config.json").is_file()
    for forbidden in ("optimizer.pt", "rng_state.pt", "grpo_state.json", "training_args.bin"):
        assert not (bf16_out / forbidden).exists()
        assert (ckpt / forbidden).is_file()  # original checkpoint stays 100% resumable
    sd = load_file(str(bf16_out / "model.safetensors"))
    assert sd["w"].dtype == torch.bfloat16
    cfg_out = json.loads((bf16_out / "config.json").read_text())
    assert cfg_out["dtype"] == "bfloat16" and cfg_out["text_config"]["torch_dtype"] == "bfloat16"


def test_watcher_strict_verification_and_known_hosts(tmp_path):
    import importlib.util

    watcher_p = ROOT / "_local_ops/nebius/watch_stage_sync.py"
    if not watcher_p.is_file():
        pytest.skip("watch_stage_sync.py not present")
    spec = importlib.util.spec_from_file_location("watch_stage_sync", watcher_p)
    ws = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ws)

    # 1. Strict SSH host key checking requires known_hosts file
    kh = tmp_path / "known_hosts"
    with pytest.raises(FileNotFoundError):
        ws.build_ssh_opts(kh)
    kh.write_text("test.example ssh-ed25519 AAAA\n")
    opts = ws.build_ssh_opts(kh)
    assert "StrictHostKeyChecking=yes" in opts
    assert f"UserKnownHostsFile={kh}" in opts

    # 2. Staged corrupt file is reported in skipped (never silently treated as ok)
    stage = tmp_path / "stage"
    dst = tmp_path / "local"
    stage.mkdir()
    dst.mkdir()
    (stage / "good.json").write_text('{"a": 1}')
    (stage / "bad.json").write_text("{broken")
    inst = ws.atomic_install_tree(stage, dst)
    assert inst["replaced"] == ["good.json"]
    assert "bad.json" in inst["skipped"]

    # 3. verify_terminal_stage catches gaps, duplicates, missing target, missing outcomes.json
    (dst / "grpo_config.json").write_text("{}")
    (dst / "vram_s.csv").write_text("ts,mem,tot,util\n2026,6000 MiB,81559 MiB,30 %\n")
    (dst / "train_s.log").write_text("started\n")
    (dst / "metrics.jsonl").write_text('{"iteration": 1}\n{"iteration": 3}\n')
    ok, errs = ws.verify_terminal_stage(dst, expected_target_iter=3, require_outcomes=True)
    assert ok is False and any("not consecutive" in e for e in errs)

    # Consecutive 1..2 with complete rollout JSONs + outcomes.json passes
    (dst / "metrics.jsonl").write_text('{"iteration": 1}\n{"iteration": 2}\n')
    for idx, lv in ((0, 7), (1, 5)):
        rd = dst / "rollouts" / f"iter_{idx:04d}_L{lv:02d}"
        rd.mkdir(parents=True)
        (rd / f"L{lv:02d}_g00.json").write_text(json.dumps({"level": lv, "outcome": "timeout"}))
        (rd / "outcomes.json").write_text(json.dumps({"iteration": idx + 1, "episodes": []}))
    ok2, errs2 = ws.verify_terminal_stage(dst, expected_target_iter=2, require_outcomes=True)
    assert ok2 is True and errs2 == []

    # 4. Post-stage bf16 SHA-256 manifest verification catches corruption
    import hashlib
    bf16_d = tmp_path / "bf16_pull"
    bf16_d.mkdir()
    payload_b = b"fake-bf16-safetensors"
    (bf16_d / "model.safetensors").write_bytes(payload_b)
    digest = hashlib.sha256(payload_b).hexdigest()
    (bf16_d / "sha256sums.txt").write_text(f"{digest}  model.safetensors\n")
    ok_sha, errs_sha = ws.verify_sha256_manifest(bf16_d)
    assert ok_sha is True and errs_sha == []
    (bf16_d / "model.safetensors").write_bytes(b"corrupted")
    ok_bad, errs_bad = ws.verify_sha256_manifest(bf16_d)
    assert ok_bad is False and any("sha256 mismatch" in e for e in errs_bad)
