"""Comprehensive unit tests for SEMA v3.1 Stage 2.5, Stage 3, and Stage 4:
  - tools/critic_ccg.py (96-dim augmented Markov encoder, V_phi/Q_phi, analytical CCG-10 advantage, critic loss)
  - tools/voi_estimator.py (multi-step CRN VoI_H, Stage 2.5 offline gate, Stage 3 online single-sided drop fork)
  - tools/rl_grpo.py & tools/train_grpo.py & configs/rl/ctde_ccg_v3.json (3-bucket decoupled gradients,
    strict 1.0==1.0 gate weights, independent adaptive KL, Other-Play 50/25/25, capped PLR <= 0.15)
  - tools/eval_matrix.py & tools/behavior_metrics.py (8x2x3x8 Oral matrix, CCR vs Delta J_oracle,
    3x3 cross-seed matrix, lambda_tok Pareto curve, mech_validator false DONE/RELEASE <5% & silent controls)
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import behavior_metrics as bm  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import critic_ccg as ccg_critic  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import eval_matrix as em  # noqa: E402
import prompt_contract as pc  # noqa: E402
import rl_grpo as rg  # noqa: E402
import sidecar_events as se  # noqa: E402
import train_grpo as tg  # noqa: E402
import voi_estimator as voi  # noqa: E402


# ================================================================== Stage 2.5 / 3: Augmented Critic & CCG-10 Advantage

def _sample_step_state(fb_x=200.0, wg_x=400.0, group3=0, door1_prog=0.0, door2_prog=0.0):
    return {
        "mechanisms": {
            "chars": {
                "fb": {"x": fb_x, "y": 600.0, "vx": 4.0, "vy": 0.0, "grounded": True, "prohibitJump": False,
                       "currentRunForce": 50.0, "alive": True, "isOnIce": False},
                "wg": {"x": wg_x, "y": 800.0, "vx": -2.0, "vy": 0.0, "grounded": True, "prohibitJump": False,
                       "currentRunForce": -25.0, "alive": True, "isOnIce": False},
            },
            "groups": {"0": 0, "2": 0, "3": group3},
            "doors": {
                "door1": {"prog": door1_prog, "open": door1_prog > 0, "up": door1_prog >= 1.0},
                "door2": {"prog": door2_prog, "open": door2_prog > 0, "up": door2_prog >= 1.0},
            },
            "devices": [{"id": "d1", "type": "button", "state": group3}],
        },
        "fireboy_distance_to_goal": 500.0,
        "watergirl_distance_to_goal": 600.0,
    }


def test_augmented_state_encoder_96dim_and_queue_time_level_sensitivity():
    enc = ccg_critic.AugmentedStateEncoder()
    assert enc.dim == 96

    base = _sample_step_state()
    s0 = enc.encode(base, t=10, t_max=300, level=5, task_queue=[])
    assert s0.shape == (96,)
    assert s0.dtype == np.float32
    assert np.all(np.isfinite(s0))

    # Queue override must modify ONLY the TaskQueue slice [48:68] and leave physical slice [0:48] bit-identical
    q_active = [{"from": "wg", "msg": "NEED blue platform @4,6: blocked"}]
    s_q = enc.encode_with_queue_override(base, q_active, t=10, t_max=300, level=5)
    assert np.array_equal(s0[:ccg_critic.PHYS_DIM], s_q[:ccg_critic.PHYS_DIM])
    assert not np.array_equal(
        s0[ccg_critic.PHYS_DIM : ccg_critic.PHYS_DIM + ccg_critic.TASK_QUEUE_DIM],
        s_q[ccg_critic.PHYS_DIM : ccg_critic.PHYS_DIM + ccg_critic.TASK_QUEUE_DIM],
    )

    # Recent aim/msg slice changes when recent history is supplied
    s_h = enc.encode(
        base, t=10, t_max=300, level=5,
        recent_aim_msg={"fb": {"aim_text": "fb@2,5 [haz:0] aim:trigger@4,6", "last_msg": "ACK #1", "steps_since_msg": 1}},
    )
    h_start = ccg_critic.PHYS_DIM + ccg_critic.TASK_QUEUE_DIM
    assert not np.array_equal(s0[h_start : h_start + ccg_critic.RECENT_HISTORY_DIM],
                              s_h[h_start : h_start + ccg_critic.RECENT_HISTORY_DIM])

    # tau_t^rem = (T_max - t) / T_max encoded accurately
    t_idx = ccg_critic.PHYS_DIM + ccg_critic.TASK_QUEUE_DIM + ccg_critic.RECENT_HISTORY_DIM
    s_late = enc.encode(base, t=270, t_max=300, level=5)
    assert math.isclose(float(s0[t_idx]), 290.0 / 300.0, rel_tol=1e-5)
    assert math.isclose(float(s_late[t_idx]), 30.0 / 300.0, rel_tol=1e-5)

    # Unique level_id encodings across all 32 levels
    lv_vecs = {tuple(enc.encode(base, level=lv)[-ccg_critic.LEVEL_DIM:].tolist()) for lv in range(1, 33)}
    assert len(lv_vecs) == 32

    # Direct integration with dag_pbrs.DAGPBRS
    pbrs = dp.get_dag_pbrs(5)
    dstate = dp.DAGState(fb_pos=(200.0, 600.0), wg_pos=(400.0, 800.0), door1_prog=0.2, door2_prog=0.0)
    dinfo = ccg_critic.dag_info_from_pbrs(pbrs, dstate)
    s_dag = enc.encode(base, level=5, dag_info=dinfo)
    assert s_dag.shape == (96,) and np.all(np.isfinite(s_dag))


def test_privileged_critic_analytical_counterfactual_advantage_and_trie_probs():
    torch.manual_seed(0)
    critic = ccg_critic.CCGPrivilegedCritic(state_dim=96, hidden_dim=64)
    s = torch.randn(5, 96)
    v, q = critic(s)
    assert v.shape == (5,)
    assert q.shape == (5, 10, 10)
    # Dueling centering: mean over (10, 10) equals V_phi(s)
    torch.testing.assert_close(q.mean(dim=(-2, -1)), v, atol=1e-5, rtol=1e-5)

    # Exact zero-mean counterfactual baseline: E_{c ~ pi_act}[A_act(c)] == 0 for both fb and wg
    pi_fb = torch.softmax(torch.randn(5, 10), dim=-1)
    pi_wg = torch.softmax(torch.randn(5, 10), dim=-1)
    c_wg = torch.randint(0, 10, (5,))
    c_fb = torch.randint(0, 10, (5,))

    exp_fb = torch.zeros(5)
    exp_wg = torch.zeros(5)
    for c in range(10):
        a_fb_c = ccg_critic.analytical_counterfactual_advantage(q, pi_fb, torch.full((5,), c), c_wg, role="fb")
        a_wg_c = ccg_critic.analytical_counterfactual_advantage(q, pi_wg, torch.full((5,), c), c_fb, role="wg")
        exp_fb += pi_fb[:, c] * a_fb_c
        exp_wg += pi_wg[:, c] * a_wg_c
    torch.testing.assert_close(exp_fb, torch.zeros(5), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(exp_wg, torch.zeros(5), atol=1e-5, rtol=1e-5)

    # Integration with ccg10.CCG10TokenTrie closed-form 2-branch action probabilities
    # Build a synthetic word/char tokenizer that preserves the 2-branch structure of CCG-10
    tok_map: dict[str, int] = {}

    def toy_encode(text: str) -> list[int]:
        # Split on " ;" chunks cleanly so common prefix + branch tokens form a 2-branch trie
        parts = text.replace("<|action_start|>", "<|action_start|>|").replace("<|action_end|>", "|<|action_end|>").split("|")
        out: list[int] = []
        for p in parts:
            if not p:
                continue
            if p.startswith("<|"):
                out.append(tok_map.setdefault(p, len(tok_map)))
            else:
                for ch in p:
                    out.append(tok_map.setdefault(ch, len(tok_map)))
        return out

    trie = ccg10.CCG10TokenTrie(toy_encode)
    assert trie.max_branches_per_action() == 2
    probs = ccg_critic.closed_form_ccg10_probs_from_trie(
        trie,
        lambda _pref, allowed: [math.log(1.0 / len(allowed))] * len(allowed),
    )
    assert probs.shape == (10,)
    assert math.isclose(float(probs.sum().item()), 1.0, abs_tol=1e-6)
    # Unbatched analytical advantage using trie probabilities
    a_single = ccg_critic.analytical_counterfactual_advantage(q[0], probs, 3, 7, role="fb")
    manual = q[0, 3, 7] - (probs * q[0, :, 7]).sum()
    assert math.isclose(float(a_single.item()), float(manual.item()), abs_tol=1e-6)


def test_critic_training_and_offline_counterfactual_calibration():
    torch.manual_seed(42)
    critic = ccg_critic.CCGPrivilegedCritic(state_dim=96, hidden_dim=64)
    n = 48
    s_drop = torch.randn(n, 96)
    # Queue-active states shift features 48..52 positively, causing true Delta return = +1.5 on half, -1.0 on half
    signs = torch.where(torch.arange(n) < n // 2, 1.0, -1.0)
    s_deliv = s_drop.clone()
    s_deliv[:, 48] = signs * 2.0
    delta_tgt = signs * 1.5
    c_fb = torch.randint(0, 10, (n,))
    c_wg = torch.randint(0, 10, (n,))
    returns = delta_tgt * 0.5

    cf_batch = ccg_critic.CounterfactualReturnBatch(
        s_tilde_deliver=s_deliv, s_tilde_drop=s_drop, delta_return_target=delta_tgt,
    )
    res = ccg_critic.calibrate_critic_offline(critic, s_deliv, c_fb, c_wg, returns, cf_batch=cf_batch, steps=120, lr=5e-3)
    assert res["critic_loss_total"] < res["critic_loss_initial"] * 0.25

    with torch.no_grad():
        pred_delta = critic.queue_delta_v(s_deliv, s_drop).tolist()
    assert voi.sign_accuracy(pred_delta, delta_tgt.tolist()) >= 0.95


# ================================================================== Stage 2.5 & 3: VoI Estimator

def test_event_truncation_and_paired_crn_voi():
    steps_meta = [
        {"mechanisms": {"groups": {"3": 0}}, "dying": {}},
        {"mechanisms": {"groups": {"3": 0}}, "dying": {}},
        {"mechanisms": {"groups": {"3": 1}}, "dying": {}},  # linked group flips at step 3!
        {"mechanisms": {"groups": {"3": 1}}, "dying": {}},
    ]
    tau_ev = voi.find_event_truncation_step(steps_meta, linked_group="3", initial_group_state=0)
    assert tau_ev == 3

    # Death truncation
    death_meta = [{"dying": {}}, {"dying": {"fb": True}}, {"dying": {}}]
    assert voi.find_event_truncation_step(death_meta) == 2

    # Paired CRN VoI requires matching seeds
    b_deliv = voi.BranchRollout(seed=101, rewards=[0.2, 0.2, 1.0, 0.0], values=[0.5, 0.7, 1.5, 1.5], dones=[False] * 4, tau_event=3)
    b_drop = voi.BranchRollout(seed=101, rewards=[0.0, 0.0, 0.0, 0.0], values=[0.1, 0.1, 0.1, 0.1], dones=[False] * 4, tau_event=4)
    val, info = voi.compute_paired_crn_voi([b_deliv], [b_drop], horizon=32, gamma=0.99)
    assert info["taus"] == [3]
    assert val > 2.0

    b_bad_seed = voi.BranchRollout(seed=999, rewards=[0.0], values=[0.0], dones=[False])
    with pytest.raises(ValueError, match="CRN seed mismatch"):
        voi.compute_paired_crn_voi([b_deliv], [b_bad_seed], horizon=8)


def test_stage25_offline_calibration_gate_pass_and_fail():
    rng = random.Random(7)
    events: list[voi.CalibrationEvent] = []
    # Construct realistic events with K=4 CRN pairs where H=8 is too short (delayed effect at step 14),
    # while H=32 / tau_event accurately captures Delta J_inf (sign acc >= 85%, rho >= 0.75).
    # Five per episode; 48 episodes on 12 levels give the verdict, 6 others select H*.
    for i in range(270):
        true_gain = rng.uniform(-2.0, 3.0)
        if abs(true_gain) < 0.25:
            true_gain = 1.0 if i % 2 == 0 else -1.0
        delivs, drops = [], []
        for k in range(4):
            seed_k = i * 10 + k
            noise = rng.gauss(0.0, 0.08)
            # Delayed payoff hits around step 14..20 (invisible at H=8, captured cleanly at H=32 & tau_event=22)
            r_d = [0.0] * 40
            r_p = [0.0] * 40
            r_d[14] = true_gain + noise
            v_d = [0.0] * 40
            v_p = [0.0] * 40
            # At step 8, value has noisy signal only; at step 22+, signal already realized in rewards
            v_d[7] = rng.gauss(0.0, 0.8)
            v_p[7] = rng.gauss(0.0, 0.8)
            delivs.append(voi.BranchRollout(seed=seed_k, rewards=r_d, values=v_d, dones=[False] * 40, tau_event=22))
            drops.append(voi.BranchRollout(seed=seed_k, rewards=r_p, values=v_p, dones=[False] * 40, tau_event=22))
        events.append(voi.CalibrationEvent(
            event_id=f"ep{i // 5}/{i % 5:04d}/wg", level=cs.TRAIN_LEVELS[i // 5 % 12], sender="wg", emit_step=20,
            msg_text="NEED blue platform @4,6", deliver_branches=delivs, drop_branches=drops,
            delta_j_inf=true_gain, mech_completed_gain=(true_gain > 0),
        ))

    events, select = events[:240], events[240:]
    res = voi.run_offline_calibration_gate(events, select_events=select, cfg=voi.VoIConfig(gamma=0.99))
    assert res.passed is True and res.status == "passed"
    assert set(res.per_horizon.keys()) == {"8", "32", "64", "tau_event"}
    assert res.per_horizon["32"].sign_accuracy >= 0.85
    assert res.per_horizon["32"].spearman_rho >= 0.75
    assert res.per_horizon["8"].passes_gate is False
    assert res.selected_h_star in (32, 64, "tau_event")

    # Corrupted / inverted labels MUST fail the Stage 2.5 gate
    bad_events = [
        voi.CalibrationEvent(
            event_id=e.event_id, level=e.level, sender=e.sender, emit_step=e.emit_step,
            msg_text=e.msg_text, deliver_branches=e.deliver_branches, drop_branches=e.drop_branches,
            delta_j_inf=-e.delta_j_inf,
        )
        for e in events
    ]
    bad_res = voi.run_offline_calibration_gate(bad_events, select_events=select, cfg=voi.VoIConfig(gamma=0.99))
    assert bad_res.passed is False and bad_res.status == "failed"

    # The same good events, but too few of them: no verdict either way
    few = voi.run_offline_calibration_gate(events[:30], select_events=select, cfg=voi.VoIConfig(gamma=0.99))
    assert few.passed is None and few.status == "insufficient" and few.per_horizon["32"].passes_gate is None


def test_stage3_online_voi_short_circuit_fork_cap_control_variate_and_overhead():
    sc = se.load_sidecar(5)
    # Pick a real device from level 5 sidecar so mech_validator validates proximity & existence
    dev = next(d for d in sc["devices"] if d.get("group") is not None)
    col = se.group_color(dev["group"])
    c_cell, r_cell = int(dev["x"] // 128), int(dev["y"] // 128)
    valid_msg = f"NEED {col} {dev['type']} @{c_cell},{r_cell}"

    steps = [
        {"mechanisms": {"chars": {"wg": {"x": float(dev["x"]), "y": float(dev["y"])}, "fb": {"x": 100.0, "y": 100.0}},
                        "groups": {str(dev["group"]): 0}}}
        for _ in range(100)
    ]

    torch.manual_seed(0)
    critic = ccg_critic.CCGPrivilegedCritic(state_dim=96, hidden_dim=32)
    cfg = voi.VoIConfig(h_star=16, max_forks_per_episode=4, duplicate_window_steps=10, c_false=1.0, lambda_tok=0.01, cv_shrink=0.5)
    est = voi.OnlineVoIEstimator(cfg=cfg, critic=critic)
    est.reset_episode()
    est.record_main_steps(300)

    fork_calls = []

    def fake_drop_fork(horizon_steps: int, seed: int) -> voi.BranchRollout:
        fork_calls.append((horizon_steps, seed))
        return voi.BranchRollout(
            seed=seed,
            rewards=[0.0] * horizon_steps,
            values=[0.1] * horizon_steps,
            dones=[False] * horizon_steps,
            tau_event=horizon_steps,
            s_tilde_start=np.zeros(96, dtype=np.float32),
        )

    main_deliv = voi.BranchRollout(
        seed=77,
        rewards=[0.1] * 16,
        values=[0.5] * 16,
        dones=[False] * 16,
        tau_event=12,
        s_tilde_start=np.ones(96, dtype=np.float32),
    )

    # 1. Hallucinated target -> short-circuited with ZERO fork calls!
    r_hal = est.estimate_online_voi(
        msg_text="NEED purple unicorn @9,7", msg_tokens=10, sender="wg", emit_step=5,
        steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
    )
    assert r_hal.short_circuited is True and r_hal.invalid is True and r_hal.fork_executed is False
    assert math.isclose(r_hal.a_comm, -1.0 - 0.01 * 10, abs_tol=1e-6)
    assert len(fork_calls) == 0

    # 2. False DONE (group inactive) -> short-circuited with ZERO fork calls!
    r_fd = est.estimate_online_voi(
        msg_text="DONE #1", msg_tokens=4, sender="fb", emit_step=6,
        steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
        task_info={"open": True, "group": str(dev["group"])},
    )
    assert r_fd.short_circuited is True and r_fd.invalid is True and len(fork_calls) == 0

    # 3. Valid queue-changing message -> executes ONLY 1 single-sided drop fork of length min(16, 12) = 12 with seed 77
    r_ok1 = est.estimate_online_voi(
        msg_text=valid_msg, msg_tokens=8, sender="wg", emit_step=10,
        steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
        queue_before=[], queue_after=[{"n": 1, "msg": valid_msg}],
        s_tilde_deliver=np.ones(96, dtype=np.float32), s_tilde_drop=np.zeros(96, dtype=np.float32),
    )
    assert r_ok1.fork_executed is True and r_ok1.short_circuited is False and r_ok1.fork_steps == 12
    assert fork_calls == [(12, 77)]

    # 4. Duplicate within <10 steps (step 15 - 10 = 5 < 10) -> short-circuited with ZERO fork!
    r_dup = est.estimate_online_voi(
        msg_text=valid_msg, msg_tokens=8, sender="wg", emit_step=15,
        steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
        queue_before=[], queue_after=[{"n": 2, "msg": valid_msg}],
    )
    assert r_dup.short_circuited is True and r_dup.reason == "duplicate_within_window"
    assert len(fork_calls) == 1

    # 5. Enforce M_fork <= 4 cap per episode (steps 25, 40, 55 execute forks 2, 3, 4; step 70 falls back to Critic)
    for t_step in (25, 40, 55):
        res_k = est.estimate_online_voi(
            msg_text=valid_msg, msg_tokens=8, sender="wg", emit_step=t_step,
            steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
            queue_before=[], queue_after=[{"n": t_step, "msg": valid_msg}],
            s_tilde_deliver=np.ones(96, dtype=np.float32), s_tilde_drop=np.zeros(96, dtype=np.float32),
        )
        assert res_k.fork_executed is True
    assert len(fork_calls) == 4

    r_cap = est.estimate_online_voi(
        msg_text=valid_msg, msg_tokens=8, sender="wg", emit_step=70,
        steps=steps, sidecar=sc, main_deliver_branch=main_deliv, fork_drop_fn=fake_drop_fork,
        queue_before=[], queue_after=[{"n": 70, "msg": valid_msg}],
        s_tilde_deliver=np.ones(96, dtype=np.float32), s_tilde_drop=np.zeros(96, dtype=np.float32),
    )
    assert r_cap.fork_executed is False and r_cap.reason == "fork_cap_critic_fallback"
    assert len(fork_calls) == 4  # never exceeded M_fork == 4

    # 6. Overhead check: 4 forks * 12 steps = 48 fork steps / 300 main steps = 16% < 25%!
    st = est.stats()
    assert st["total_fork_steps"] == 48
    assert st["within_25pct_budget"] is True
    assert st["extra_rollout_overhead_ratio"] < 0.25


# ================================================================== Stage 3: CTDE-CCG Three-Bucket, Adaptive KL, Other-Play & PLR

def test_three_bucket_strict_equal_gate_weights_and_gradient_isolation():
    # Hard redline: unequal silent vs speaking gate weight must raise ValueError!
    with pytest.raises(ValueError, match="Bucket 2 redline"):
        rg.ThreeBucketConfig(gate_silent_weight=0.15, gate_speak_weight=1.0)

    cfg = rg.ThreeBucketConfig(beta_act=0.0, beta_gate=0.0, beta_msg=0.0, target_kl_act=0.005)
    # 10 tokens:
    #   0: CoT token (not gate/msg)
    #   1: binary message gate token
    #   2, 3: <msg> content tokens
    #   4: deterministic action prefix (n_allowed == 1)
    #   5: CCG-10 branch 1 (n_allowed == 4)
    #   6: deterministic middle (n_allowed == 1)
    #   7: CCG-10 branch 2 (n_allowed == 3)
    #   8, 9: deterministic suffix (n_allowed == 1)
    n_t = 10
    mask_ids = torch.tensor([
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [4, -1, -1, -1],
        [1, 2, 3, 4],
        [6, -1, -1, -1],
        [2, 5, 7, -1],
        [8, -1, -1, -1],
        [9, -1, -1, -1],
    ])
    target_ids = torch.tensor([0, 1, 2, 3, 4, 2, 6, 5, 8, 9])
    has_mask = mask_ids[:, 0] >= 0
    n_allowed = torch.where(has_mask, (mask_ids >= 0).sum(dim=-1), torch.zeros(n_t, dtype=torch.long))

    # Speaking step masks
    aw_sp, gw_sp, mw_sp = rg.build_three_bucket_masks(
        n_t, action_start_idx=4, n_allowed=n_allowed, has_msg=True, cfg=cfg,
        gate_token_indices=[1], msg_token_indices=[2, 3],
    )
    # Silent step masks
    aw_si, gw_si, mw_si = rg.build_three_bucket_masks(
        n_t, action_start_idx=4, n_allowed=n_allowed, has_msg=False, cfg=cfg,
        gate_token_indices=[1], msg_token_indices=[],
    )

    # Bucket 1 touches ONLY the 2 CCG-10 branch tokens (positions 5 and 7)!
    assert aw_sp.tolist() == [0, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    assert aw_si.tolist() == [0, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    # Bucket 2 has STRICT equal weight 1.0 == 1.0 on silent and speaking steps!
    assert float(gw_sp[1].item()) == 1.0
    assert float(gw_si[1].item()) == 1.0
    assert float(gw_sp.sum().item()) == float(gw_si.sum().item()) == 1.0
    # Bucket 3 touches ONLY <msg> content tokens (2, 3) when speaking, 0 when silent
    assert mw_sp.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert mw_si.sum().item() == 0.0
    # Strict pairwise disjointness
    assert (aw_sp * gw_sp).sum().item() == 0.0
    assert (aw_sp * mw_sp).sum().item() == 0.0
    assert (gw_sp * mw_sp).sum().item() == 0.0

    # Gradient isolation test 1: ONLY a_comm != 0 (a_act=0, a_gate=0) -> ONLY msg tokens [2, 3] receive gradient!
    logits = torch.randn(n_t, 12, requires_grad=True)
    with torch.no_grad():
        lp_old, _ = rg.masked_token_logprobs(logits.detach(), target_ids, mask_ids)
    loss_m, _ = rg.step_ctde_ccg_loss(
        logits, target_ids, mask_ids, lp_old, lp_old,
        action_start_idx=4, has_msg=True, a_act=0.0, a_comm=1.5, a_gate=0.0,
        cfg=cfg, gate_token_indices=[1], msg_token_indices=[2, 3],
    )
    loss_m.backward()
    assert logits.grad[[2, 3]].abs().sum().item() > 1e-4
    assert logits.grad[[0, 1, 4, 5, 6, 7, 8, 9]].abs().sum().item() == pytest.approx(0.0, abs=1e-7)

    # Gradient isolation test 2: ONLY a_act != 0 -> ONLY the 2 CCG-10 branch tokens [5, 7] receive gradient!
    logits2 = torch.randn(n_t, 12, requires_grad=True)
    with torch.no_grad():
        lp_old2, _ = rg.masked_token_logprobs(logits2.detach(), target_ids, mask_ids)
    loss_a, _ = rg.step_ctde_ccg_loss(
        logits2, target_ids, mask_ids, lp_old2, lp_old2,
        action_start_idx=4, has_msg=True, a_act=1.2, a_comm=0.0, a_gate=0.0,
        cfg=cfg, gate_token_indices=[1], msg_token_indices=[2, 3],
    )
    loss_a.backward()
    assert logits2.grad[[5, 7]].abs().sum().item() > 1e-4
    assert logits2.grad[[0, 1, 2, 3, 4, 6, 8, 9]].abs().sum().item() == pytest.approx(0.0, abs=1e-7)


def test_independent_adaptive_kl_and_ctde_ccg_update_group():
    torch.manual_seed(0)

    class TinyVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.randn(2, 6, 8))

        def forward(self, idx):
            return self.table[idx]

    model = TinyVLM()
    ref = TinyVLM()
    with torch.no_grad():
        # Shift ref logits non-uniformly on bucket 1 (pos 4, 5) to trigger beta_act increase, keep gate/msg identical
        ref.table.copy_(model.table)
        ref.table[:, 4:, 0] += 3.0
        ref.table[:, 4:, 3] += 3.0

    cfg = rg.ThreeBucketConfig(beta_act=0.02, target_kl_act=0.005, beta_gate=0.02, target_kl_gate=0.01,
                               beta_msg=0.01, target_kl_msg=0.02)
    ctrls = cfg.make_kl_controllers()
    mask_ids = torch.tensor([
        [-1, -1, -1],   # 0: gate
        [-1, -1, -1],   # 1: msg
        [-1, -1, -1],   # 2: msg
        [3, -1, -1],    # 3: det action prefix
        [0, 1, 2],      # 4: CCG-10 branch 1
        [3, 4, -1],     # 5: CCG-10 branch 2
    ])
    steps = [
        rg.CTDEStepRecord(
            episode_id="e0", role="fb", t=0, item={"idx": 0},
            target_ids=torch.tensor([1, 2, 3, 3, 1, 4]), mask_ids=mask_ids,
            action_start_idx=3, has_msg=True, a_act=0.8, a_comm=1.2, a_gate=1.2,
            gate_token_indices=(0,), msg_token_indices=(1, 2),
        ),
        rg.CTDEStepRecord(
            episode_id="e0", role="wg", t=0, item={"idx": 1},
            target_ids=torch.tensor([0, 2, 3, 3, 2, 3]), mask_ids=mask_ids,
            action_start_idx=3, has_msg=False, a_act=-0.5, a_comm=0.0, a_gate=0.3,
            gate_token_indices=(0,), msg_token_indices=(),
        ),
    ]
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    res = rg.ctde_ccg_update_group(
        model, ref, opt, steps, cfg, device="cpu", kl_controllers=ctrls,
        ppo_epochs=1, forward_fn=lambda m, it, _n: m(it["idx"]),
    )
    assert res["skipped"] is False
    assert res["grad_norm"] > 0.0
    # High action KL -> beta_act increased above initial 0.02, while near-zero gate/msg KL decreased their betas!
    assert ctrls[0].beta > 0.02
    assert ctrls[1].beta < 0.02
    assert ctrls[2].beta < 0.01


def test_other_play_partner_pool_50_25_25_and_plr_hard_cap_015():
    # 1. Other-Play 50% self-play / 25% historical / 25% frozen SFT
    pool = rg.OtherPlayPartnerPool(frozen_sft_checkpoint="checkpoints/sft_v3")
    pool.add_checkpoint("checkpoints/iter_0010")
    pool.add_checkpoint("checkpoints/iter_0020")
    rng = random.Random(123)
    counts = {"self_play": 0, "historical": 0, "frozen_sft": 0}
    n_draws = 10000
    for _ in range(n_draws):
        sel = pool.sample_partner(rng)
        counts[sel.mode] += 1
        if sel.mode == "historical":
            assert sel.checkpoint in ("checkpoints/iter_0010", "checkpoints/iter_0020")
        elif sel.mode == "frozen_sft":
            assert sel.checkpoint == "checkpoints/sft_v3"
        else:
            assert sel.checkpoint is None
    assert abs(counts["self_play"] / n_draws - 0.50) < 0.02
    assert abs(counts["historical"] / n_draws - 0.25) < 0.02
    assert abs(counts["frozen_sft"] / n_draws - 0.25) < 0.02

    # 2. PLRLevelSampler blocks ALL holdout levels
    for hlv in cs.HOLDOUT_LEVELS:
        with pytest.raises(ValueError):
            rg.PLRLevelSampler(levels=[1, 2, 3, 4, 5, 6, 7, hlv])

    # 3. PLRLevelSampler enforces hard cap <= 0.15 across all 24 train levels even under extreme skew
    plr = rg.PLRLevelSampler(levels=list(cs.TRAIN_LEVELS), ema_decay=0.0, min_prob=0.01, max_prob=0.15)
    assert len(plr.levels) == 24
    for lv in cs.TRAIN_LEVELS:
        plr.update(lv, 1e6 if lv == 3 else 0.0)
    probs = plr.probs()
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-9)
    assert max(probs.values()) <= 0.15 + 1e-9
    assert math.isclose(probs[3], 0.15, abs_tol=1e-9)
    assert min(probs.values()) >= 0.01 - 1e-9

    # 3b. Regression test: single-update extreme outlier on fresh default PLRLevelSampler (1e6 and 1e12)
    for huge in (1e6, 1e12):
        plr_fresh = rg.PLRLevelSampler()
        plr_fresh.update(3, huge)
        p_fresh = plr_fresh.probs()
        assert math.isclose(sum(p_fresh.values()), 1.0, abs_tol=1e-9)
        assert max(p_fresh.values()) <= 0.15 + 1e-9
        assert math.isclose(p_fresh[3], 0.15, abs_tol=1e-9)
        assert min(p_fresh.values()) >= plr_fresh.min_prob - 1e-9

    # 4. Config loader for configs/rl/ctde_ccg_v3.json
    cfg_v3 = tg.load_config(ROOT / "configs/rl/ctde_ccg_v3.json")
    assert cfg_v3.stage == "ctde_ccg"
    assert cfg_v3.use_ccg10 is True
    assert cfg_v3.levels == list(cs.TRAIN_LEVELS)
    assert set(cfg_v3.levels).isdisjoint(cs.HOLDOUT_SET)
    assert cfg_v3.target_kl_act == 0.005
    assert cfg_v3.level_max_prob == 0.15
    assert cfg_v3.silent_think_weight == 1.0
    assert isinstance(tg.build_level_sampler(cfg_v3), rg.PLRLevelSampler)
    op = tg.build_other_play_pool(cfg_v3)
    assert (op.self_play_prob, op.hist_pool_prob, op.frozen_sft_prob) == (0.5, 0.25, 0.25)


# ================================================================== Stage 4: Full Oral Experiment Matrix & Audits

def test_behavior_metrics_mech_validator_and_silent_control_audits():
    sc = se.load_sidecar(5)
    dev = next(d for d in sc["devices"] if d.get("group") is not None)
    g_str = str(dev["group"])
    col = se.group_color(dev["group"])
    c_cell, r_cell = int(dev["x"] // 128), int(dev["y"] // 128)
    trigs = [d for d in sc["devices"] if str(d.get("group")) == g_str and d.get("role") == "trigger"]
    tx, ty = (float(trigs[0]["x"]), float(trigs[0]["y"])) if trigs else (float(dev["x"]), float(dev["y"]))

    # Grounded episode: wg asks at t=0, fb activates group at t=2 and sends valid DONE #1
    ep_good = {
        "level": 5,
        "queue_log": [{"t": 0, "from": "wg", "event": "enqueued", "n": 1, "group": g_str}],
        "steps_log": [
            {"t": 0, "pos": {"wg": {"x": float(dev["x"]), "y": float(dev["y"])}, "fb": {"x": tx, "y": ty}},
             "mech": {"groups": {g_str: 0}},
             "wg": {"msg": f"NEED {col} {dev['type']} @{c_cell},{r_cell}"}, "fb": {"msg": None}},
            {"t": 1, "pos": {"wg": {"x": float(dev["x"]), "y": float(dev["y"])}, "fb": {"x": tx, "y": ty}},
             "mech": {"groups": {g_str: 0}}, "wg": {"msg": None}, "fb": {"msg": None}},
            {"t": 2, "pos": {"wg": {"x": float(dev["x"]), "y": float(dev["y"])}, "fb": {"x": tx, "y": ty}},
             "mech": {"groups": {g_str: 1}}, "wg": {"msg": None}, "fb": {"msg": "DONE #1"}},
        ],
    }
    aud_good = bm.mech_validator_audit(ep_good, sidecar=sc)
    assert aud_good["total_messages"] == 2
    assert aud_good["valid_messages"] == 2
    assert aud_good["false_done_release_rate"] == 0.0
    assert aud_good["passes_false_done_release_gate"] is True

    # Episode with false DONE (group still 0) and false RELEASE (sender hasn't moved)
    ep_bad = {
        "level": 5,
        "queue_log": [{"t": 0, "from": "wg", "event": "enqueued", "n": 1, "group": g_str}],
        "steps_log": [
            {"t": 0, "pos": {"wg": {"x": float(dev["x"]), "y": float(dev["y"])}, "fb": {"x": 50.0, "y": 50.0}},
             "mech": {"groups": {g_str: 0}},
             "wg": {"msg": "RELEASE #1"}, "fb": {"msg": "DONE #1"}},
        ],
    }
    aud_bad = bm.mech_validator_audit(ep_bad, sidecar=sc)
    assert aud_bad["false_done_count"] == 1
    assert aud_bad["false_release_count"] == 1
    assert aud_bad["false_done_release_rate"] == 1.0
    assert aud_bad["passes_false_done_release_gate"] is False

    # Silent control audit on independent levels (3, 6, 12, 26)
    silent_eps = [{"level": lv, "n_messages": 0, "comm_tokens": 0} for lv in cs.INDEPENDENT_CONTROL_LEVELS]
    sil_ok = bm.silent_control_chatter_audit(silent_eps)
    assert sil_ok["n_episodes"] == 4
    assert sil_ok["zero_msg_episode_rate"] == 1.0
    assert sil_ok["passes_silent_chatter_gate"] is True

    chatty_eps = [{"level": lv, "n_messages": 6, "comm_tokens": 40} for lv in cs.INDEPENDENT_CONTROL_LEVELS]
    sil_bad = bm.silent_control_chatter_audit(chatty_eps)
    assert sil_bad["passes_silent_chatter_gate"] is False


def test_stage4_oral_matrix_plan_ccr_cross_seed_pareto_and_report(tmp_path):
    # 1. Exact 7 baselines x 2 mechanisms x 3 seeds x 8 holdout levels = 336 specs: oracle_comm is for training levels only,
    #    where the plan has all 8 baselines.
    plan = em.build_oral_matrix_plan()
    assert len(plan) == 7 * 2 * 3 * 8
    assert {s.baseline for s in plan} == set(em.ORAL_BASELINES) - {"oracle_comm"}
    assert {s.baseline for s in em.build_oral_matrix_plan(levels=[5], allow_holdout=False)} == set(em.ORAL_BASELINES)
    assert {s.mechanism for s in plan} == {"mech1", "mech2"}
    assert {s.seed for s in plan} == {0, 1, 2}
    assert {s.level for s in plan} == set(cs.HOLDOUT_LEVELS)
    # ConflictConfig integration works on holdouts when allow_holdout=True
    with pytest.raises(ValueError, match="holdout level without a measured list"):              # how they are masked is not decided
        plan[0].to_conflict_config()
    ccfg = em.build_oral_matrix_plan(hiding=cs.PLAIN_FOG)[0].to_conflict_config()
    assert ccfg.to_dict()["hiding_rule"] == cs.PLAIN_FOG and not ccfg.hidden
    assert isinstance(ccfg, cs.ConflictConfig) and ccfg.level in cs.HOLDOUT_LEVELS

    # 2. Synthetic full Oral matrix run via run_matrix_eval
    sr_by_baseline = {
        "sema": 0.88,
        "sft_dagger": 0.65,
        "frozen_comm_rule_rl": 0.55,
        "prompt_evolved": 0.45,
        "equal_compute_no_comm": 0.35,
        "sham_comm": 0.33,
        "no_comm": 0.30,
    }
    rng = random.Random(2026)

    holdout_idx = {lv: i for i, lv in enumerate(cs.HOLDOUT_LEVELS)}

    def fake_runner(spec: em.MatrixCellSpec) -> em.EpisodeEvalRecord:
        p = sr_by_baseline[spec.baseline]
        # Uniformly spaced quantiles across the 24 (seed, holdout_level) pairs
        pair_idx = spec.seed * len(cs.HOLDOUT_LEVELS) + holdout_idx[spec.level]
        u = (pair_idx + 0.5) / 24.0
        succ = u < p
        is_comm = spec.baseline not in ("no_comm", "equal_compute_no_comm")
        return em.EpisodeEvalRecord(
            baseline=spec.baseline,
            mechanism=spec.mechanism,
            seed=spec.seed,
            level=spec.level,
            success=succ,
            steps=140 if succ else 300,
            comm_tokens=28 if is_comm else 0,
            n_messages=3 if is_comm else 0,
            died=not succ and rng.random() < 0.3,
            done_release_total=2 if is_comm else 0,
            false_done_release_count=0,
            grounding_pass_rate=0.98 if spec.baseline == "sema" else 0.85,
        )

    main_records = em.run_matrix_eval(fake_runner)
    assert len(main_records) == 336

    # 3. 3x3 cross-seed pairing records
    cs_records = []
    for s_fb in (0, 1, 2):
        for s_wg in (0, 1, 2):
            for lv in cs.HOLDOUT_LEVELS:
                succ = (lv != 32) if s_fb == s_wg else (lv not in (32,))
                cs_records.append(em.EpisodeEvalRecord(
                    baseline="sema", mechanism="mech1", seed=s_fb, level=lv,
                    success=succ, steps=150, comm_tokens=25, n_messages=3,
                    seed_fb=s_fb, seed_wg=s_wg,
                ))

    # 4. lambda_tok rate-distortion sweep records
    pareto_records = []
    for lam, toks, sr_target in (
        (0.0, 90, 0.88),
        (0.005, 45, 0.87),
        (0.01, 24, 0.85),
        (0.02, 12, 0.72),
        (0.05, 3, 0.45),
    ):
        for idx in range(20):
            pareto_records.append(em.EpisodeEvalRecord(
                baseline="sema", mechanism="mech1", seed=0, level=cs.HOLDOUT_LEVELS[idx % 8],
                success=(idx / 20.0) < sr_target, steps=160, comm_tokens=toks, n_messages=max(1, toks // 10),
                lambda_tok=lam,
            ))

    silent_eps = [{"level": lv, "n_messages": 0, "comm_tokens": 0} for lv in cs.INDEPENDENT_CONTROL_LEVELS]
    summary = em.evaluate_oral_matrix(
        main_records,
        cross_seed_records=cs_records,
        pareto_records=pareto_records,
        silent_episodes=silent_eps,
    )

    assert summary["oral_gate_verdict"]["all_oral_gates_passed"] is True
    assert summary["main_matrix"]["cells"]["mech1"]["sema"]["ccr"] == "not measured"
    assert "ccr" in summary["not_measured"] and "oracle_comm" not in summary["main_matrix"]["baselines"]
    assert summary["cross_seed_matrix"]["passes_no_degradation"] is True
    assert summary["rate_distortion_pareto"]["n_pareto_optimal"] >= 4
    assert summary["grounding_and_silent_audit"]["passes_false_done_release_gate"] is True

    # Report generation + CLI smoke check
    md = em.generate_oral_report(summary)
    assert "SEMA v3.1 Stage 4" in md
    assert "3×3 Cross-Seed" in md
    assert "Rate-Distortion Pareto" in md
    assert "Overall: **PASS**" in md

    rec_p = tmp_path / "records.json"
    rec_p.write_text(json.dumps([
        {
            "baseline": r.baseline, "mechanism": r.mechanism, "seed": r.seed, "level": r.level,
            "success": r.success, "steps": r.steps, "comm_tokens": r.comm_tokens, "n_messages": r.n_messages,
            "done_release_total": r.done_release_total, "false_done_release_count": r.false_done_release_count,
        }
        for r in main_records
    ]))
    rc = em.main(["--records", str(rec_p), "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    assert (tmp_path / "out" / "oral_summary.json").is_file()
    assert (tmp_path / "out" / "oral_report.md").is_file()


def test_stage25_offline_gate_rescores_branch_values_after_critic_calibration():
    """Verify Stage 2.5 calibrates V_phi AND re-scores BranchRollout.values from s_tilde_steps before scoring horizons."""
    torch.manual_seed(7)
    rng = random.Random(19)
    critic = ccg_critic.CCGPrivilegedCritic(state_dim=96, hidden_dim=64)
    events: list[voi.CalibrationEvent] = []

    # Payoff occurs at step 15 (past H=8), so at H=8 VoI_8 depends ENTIRELY on terminal bootstrap value V_phi(s_tilde_8).
    # Initial branch.values are intentionally inverted (-true_gain) -> MUST FAIL without critic calibration/rescoring.
    # The first 28 are for the critic, the others give the verdict.
    for i in range(28 + 240):
        gain = rng.uniform(-2.5, 2.5)
        if abs(gain) < 0.4:
            gain = 1.2 if i % 2 == 0 else -1.2
        delivs, drops = [], []
        s_base = np.zeros(96, dtype=np.float32)
        s_base[0] = (i % 7) / 7.0
        s_d_step = s_base.copy()
        s_d_step[48] = float(gain)  # queue feature encodes future payoff
        s_p_step = s_base.copy()
        s_p_step[48] = 0.0

        for k in range(4):
            seed_k = i * 10 + k
            r_d = [0.0] * 20
            r_p = [0.0] * 20
            r_d[15] = gain
            # Bad uncalibrated initial values (inverted sign at step 8!)
            v_d_bad = [-gain] * 20
            v_p_bad = [0.0] * 20
            # s_tilde_steps carries true augmented states: steps 0..14 still have future payoff `gain`, steps 15..19 have 0
            st_d = [s_d_step.copy() if t < 15 else s_base.copy() for t in range(20)]
            st_p = [s_p_step.copy() for _ in range(20)]
            delivs.append(voi.BranchRollout(
                seed=seed_k, rewards=r_d, values=v_d_bad, dones=[False] * 19 + [True],
                tau_event=8, s_tilde_start=s_d_step.copy(), s_tilde_steps=st_d,
            ))
            drops.append(voi.BranchRollout(
                seed=seed_k, rewards=r_p, values=v_p_bad, dones=[False] * 19 + [True],
                tau_event=8, s_tilde_start=s_p_step.copy(), s_tilde_steps=st_p,
            ))
        events.append(voi.CalibrationEvent(
            event_id=f"cal{i // 4}/{i % 4:04d}/wg", level=5 if i < 28 else cs.TRAIN_LEVELS[i // 4 % 12], sender="wg", emit_step=10,
            msg_text="NEED blue platform @4,6", deliver_branches=delivs, drop_branches=drops,
            delta_j_inf=gain, s_tilde_deliver=s_d_step, s_tilde_drop=s_p_step,
        ))

    cfg_h8 = voi.VoIConfig(horizons=(8,), gamma=0.99)
    # Without calibration, inverted values fail gate completely
    fit, events = events[:28], events[28:]
    res_uncal = voi.run_offline_calibration_gate(events, cfg=cfg_h8, critic=critic, calibrate_critic_steps=0)
    assert res_uncal.passed is False
    assert res_uncal.per_horizon["8"].sign_accuracy < 0.2

    # With calibration, V_phi learns the future return AND re-scores branch.values from s_tilde_steps -> gate PASSES!
    res_cal = voi.run_offline_calibration_gate(
        events, fit_events=fit, cfg=cfg_h8, critic=critic, calibrate_critic_steps=160, critic_lr=5e-3,
    )
    assert res_cal.critic_calibrated is True
    assert res_cal.passed is True
    assert res_cal.per_horizon["8"].sign_accuracy >= 0.85
    assert res_cal.per_horizon["8"].spearman_rho >= 0.75


def test_train_grpo_ctde_ccg_end_to_end_wiring(tmp_path, monkeypatch):
    """Verify `train_grpo.run_training()` with `stage='ctde_ccg'` routes through `ctde_ccg_update_group`,
    updates `CCGPrivilegedCritic` & 3 independent KL controllers, and invokes `partner_pool.sample_partner`."""
    from types import SimpleNamespace
    import transformers
    import train_sft

    vocab = ["<think>", "ok", "</think>", "<|action_start|>", "0", " ", ";", "D", "<|action_end|>", "<|im_end|>"]
    vid = {s: i for i, s in enumerate(vocab)}

    class FakeTok:
        pad_token_id = vid["<|im_end|>"]
        padding_side = "right"
        eos_token_id = vid["<|im_end|>"]
        def __len__(self): return len(vocab)
        def decode(self, ids, skip_special_tokens=False): return "".join(vocab[i] for i in ids)
        def encode(self, s, add_special_tokens=False): return [vid.get(ch, 1) for ch in s]
        def convert_tokens_to_ids(self, s): return vid.get(s)

    class FakeProc:
        def __init__(self):
            self.tokenizer = FakeTok()
        def save_pretrained(self, d: Path):
            (d / "proc.json").write_text("{}")

    class FakeVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.randn(16, len(vocab)))
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(model_type="toy", pad_token_id=vid["<|im_end|>"])

        def to(self, *args, **kwargs):
            return self

        def forward(self, input_ids, logits_to_keep=1, use_cache=False, **_kw):
            idx = input_ids[:, -logits_to_keep:].clamp(0, 15)
            return SimpleNamespace(logits=self.table[idx])

        def save_pretrained(self, d: Path):
            torch.save(self.state_dict(), d / "weights.pt")

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: FakeVLM())
    monkeypatch.setattr(train_sft, "Labeller", lambda tok, action_mask=True: SimpleNamespace(tok=tok, grammar=None))
    monkeypatch.setattr(train_sft, "setup_backends", lambda *_a, **_kw: None)

    act_str = ccg10.ccg10_string(2)  # RUN_R
    fake_ep = {
        "episode": 0, "level": 5, "seed": 42, "outcome": "success", "steps": 2, "cap": 40,
        "steps_log": [
            {"t": 0, "pos": {"fb": {"x": 200.0, "y": 500.0}, "wg": {"x": 300.0, "y": 500.0}},
             "mech": {"groups": {"3": 0}},
             "fb": {"action": act_str, "msg": None, "text": f"<think>\n</think>\n\n{act_str}"},
             "wg": {"action": act_str, "msg": "NEED blue platform @4,6", "text": f"<think>\n<msg>NEED blue platform @4,6</msg>\n</think>\n\n{act_str}"}},
            {"t": 1, "pos": {"fb": {"x": 220.0, "y": 500.0}, "wg": {"x": 320.0, "y": 500.0}},
             "mech": {"groups": {"3": 1}},
             "fb": {"action": act_str, "msg": None, "text": f"<think>\n</think>\n\n{act_str}"},
             "wg": {"action": act_str, "msg": None, "text": f"<think>\n</think>\n\n{act_str}"}},
        ],
    }

    async def fake_collect(level, cfg, policy, iter_dir, iter_idx, prefix=None):
        iter_dir.mkdir(parents=True, exist_ok=True)
        fdir = iter_dir / f"L{level:02d}_g00_frames"
        fdir.mkdir(parents=True, exist_ok=True)
        ep_copy = dict(fake_ep, level=level)
        return [(ep_copy, fdir)]

    def fake_build_batch(rollouts, cfg, processor, labeller, grpo_cfg):
        ep, _ = rollouts[0]
        eid = f"L{ep['level']:02d}_g00"
        oc = rg.EpisodeOutcome(eid, ep["level"], r_task=4.0, success=True, n_messages=1, comm_tokens=6,
                               n_action_tokens=2, n_think_tokens_weighted=3.0)
        mask_ids = torch.tensor([[-1, -1, -1], [-1, -1, -1], [3, -1, -1], [0, 1, 2], [3, 4, -1]])
        ts_list = [
            rg.TokenizedStep(eid, "wg", 0, {"input_ids": torch.tensor([[0, 1, 2, 3, 1, 4]])},
                             torch.tensor([1, 2, 3, 1, 4]), mask_ids, 2, True, 6, 2, 2.0),
            rg.TokenizedStep(eid, "fb", 0, {"input_ids": torch.tensor([[0, 1, 2, 3, 2, 3]])},
                             torch.tensor([0, 2, 3, 2, 3]), mask_ids, 2, False, 0, 2, 1.0),
        ]
        info = {"first_hit": {}, "raw": 4.0, "milestones_hit": 2, "milestones_total": 2,
                "completion_bonus": 2.0, "skipped_malformed_steps": 0}
        return [oc], {eid: ts_list}, [info]

    monkeypatch.setattr(tg, "collect_group_rollouts_async", fake_collect)
    monkeypatch.setattr(tg, "build_group_batch", fake_build_batch)

    # Spy on ctde_ccg_update_group, legacy grpo_update_group, and partner_pool.sample_partner
    called = {"ctde": 0, "legacy": 0, "partner_samples": 0}
    orig_ctde = rg.ctde_ccg_update_group
    orig_sample_partner = rg.OtherPlayPartnerPool.sample_partner

    def spy_ctde(*a, **kw):
        called["ctde"] += 1
        return orig_ctde(*a, **kw)

    def fail_legacy(*a, **kw):
        called["legacy"] += 1
        raise AssertionError("Legacy grpo_update_group must NOT be called when stage=='ctde_ccg'")

    def spy_partner(self, rng_obj):
        called["partner_samples"] += 1
        return orig_sample_partner(self, rng_obj)

    monkeypatch.setattr(rg, "ctde_ccg_update_group", spy_ctde)
    monkeypatch.setattr(rg, "grpo_update_group", fail_legacy)
    monkeypatch.setattr(rg.OtherPlayPartnerPool, "sample_partner", spy_partner)

    out_dir = tmp_path / "ctde_run"
    sft = tmp_path / "sft"                                 # the checkpoint has to say that it was trained with the v3.1 prompt
    sft.mkdir()
    pc.write(sft, pc.V31)
    cfg = tg.load_config(
        ROOT / "configs/rl/ctde_ccg_v3.json",
        {
            "output_dir": str(out_dir), "model": str(sft), "ref_model": str(sft), "frozen_sft_partner": str(sft),
            "rollout_env": "eval",                         # the rollouts are made up here; tests/test_stage3.py has real ones
            "device": "cpu",
            "bf16_autocast": False,
            "gradient_checkpointing": False,
            "num_iterations": 1,
            "group_size": 1,
            "save_every": 1,
        },
    )
    res = tg.run_training(cfg)
    assert res["iterations"] == 1
    assert called["ctde"] == 1
    assert called["legacy"] == 0
    assert called["partner_samples"] == 1

    # Verify metrics.jsonl logs partner_mode, critic loss, and 3-bucket KL betas
    rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text().splitlines() if ln.strip()]
    assert len(rows) == 1
    row = rows[0]
    assert row["stage"] == "ctde_ccg"
    assert row["partner_mode"] in ("self_play", "historical", "frozen_sft")
    assert "critic_loss_total" in row and row["critic_loss_total"] > 0.0
    assert "beta_act" in row and "beta_gate" in row and "beta_msg" in row

    # Verify checkpoint grpo_state.json records kl_betas
    st = json.loads((out_dir / "checkpoint-iter-0001" / "grpo_state.json").read_text())
    assert set(st["kl_betas"].keys()) == {"act", "gate", "msg"}
    assert (st["terminal_potential"], st["prompt_style"], st["hist_actions"], st["history"]) == ("zero", "v3", "full", 1)
    assert pc.read(out_dir / "checkpoint-iter-0001") == pc.V31

