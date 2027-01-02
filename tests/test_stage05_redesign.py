"""Pure-Python unit tests for the SEMA v3.1 Stage 0.5 redesign:
  - Masked `strict-v3` comm PPO & zero probability on illegal primitives (no `tr["say"]` supervised clamping)
  - Vectorized COMA counterfactual critic advantage (`Delta V_comm` reverting TaskQueue dims 54:61)
  - Annealed listener-sensitivity auxiliary loss
  - Mech I active-time budget metric (`win & (T - tau) <= B_L`) & fixed-horizon shaping
  - Causal matched-pair distillation weighting (`causal_distill_weights`)
  - `Shaping.trace()` on `theta = B` (no `theta = A` `todo` freeze, no `stray` penalty, non-farmable)
  - `stage05_bench` paired summarization, tiered subsets, dual Mech I metrics, fairness & orphan audit
  - `stage05_audit` 24-level sidecar structure, 4-Axiom verification, SHA-256 & strict zero-holdout guard
"""
from __future__ import annotations

import asyncio
import inspect
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import route_plan as rp  # noqa: E402
import sidecar_events as se  # noqa: E402
import skill_metrics as sm  # noqa: E402
import stage05_audit as s5a  # noqa: E402
import stage05_conflict_set as cset  # noqa: E402
import stage05_bench as s5b  # noqa: E402
import seed_rounds as sr  # noqa: E402
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402

if not sm.GAME.exists():
    # In a git worktree where gitignored `third_party/` lives only in the main repo checkout, locate it in-memory.
    try:
        common_git = Path(subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True).strip())
        main_root = common_git.resolve().parent
        cand_game = main_root / "third_party/GameScaling/evaluation/bench_eval/gameworld/games/gameworld-games/benchmark/12_fireboy-and-watergirl"
        if cand_game.exists():
            sm.GAME = cand_game
            rp.GAME = cand_game
    except Exception:
        pass


class TestMaskedCommAndCOMA(unittest.TestCase):
    def test_no_supervised_say_clamping_in_stage05_train(self):
        src = inspect.getsource(s5)
        self.assertNotIn('tr["say"]', src)
        self.assertNotIn("tr['say']", src)
        self.assertNotIn("0.5 * dc.log_prob", src)

    def test_masked_comm_distribution_zero_prob_on_illegal_primitives(self):
        logits = torch.tensor([[1.0, 5.0, 4.0, 3.0, 2.0, 6.0, 7.0], [0.5, 2.0, -1.0, 3.0, 4.0, 1.0, 9.0]])
        # Row 0: only NONE (bit 0) and NEED (bit 1) legal -> bitmask 0b000011 = 3
        # Row 1: bitmask 0 -> bit 0 (NONE) forced legal automatically
        mask_bits = torch.tensor([0b000011, 0b000000], dtype=torch.uint8)
        dist, legal = s5.masked_comm_distribution(logits, mask_bits)
        probs = dist.probs
        self.assertTrue(bool(legal[0, 0]) and bool(legal[0, 1]))
        self.assertFalse(bool(legal[0, 2:].any()))
        self.assertTrue(bool(legal[1, 0]) and not bool(legal[1, 1:].any()))
        # Illegal primitives must have exact 0.0 probability
        self.assertEqual(float(probs[0, 2:].max()), 0.0)
        self.assertEqual(float(probs[1, 1:].max()), 0.0)
        self.assertAlmostEqual(float(probs[1, 0]), 1.0, places=6)
        # Legal primitives match exact 2-way softmax
        expected_01 = torch.softmax(logits[0, :2], dim=-1)
        np.testing.assert_allclose(probs[0, :2].numpy(), expected_01.numpy(), atol=1e-6)

    def test_coma_counterfactual_advantage_exact_math_and_boundaries(self):
        # Construct deterministic linear critic whose team value V_team(s) = 3.0 * s[54] + 2.0 * s[57] + 10.0 * s[0]
        critic = nn.Linear(to.CRITIC_STATE_DIM, 2, bias=False)
        with torch.no_grad():
            critic.weight.zero_()
            critic.weight[0, 54] = 3.0  # TaskQueue open_count dim
            critic.weight[1, 57] = 2.0  # TaskQueue wg_acked dim
            critic.weight[0, 0] = 10.0  # Non-TaskQueue ego physics dim (must NOT be reverted!)

        # Two episodes: lengths 4 and 3 (total N = 7)
        s = torch.zeros((7, to.CRITIC_STATE_DIM), dtype=torch.float32)
        s[:, 0] = torch.arange(7, dtype=torch.float32)  # changes every step; cancels between s_next and s_drop
        # Episode 1 (0..3):
        #   t=0 -> t=1: fb sends NEED, so s[1, 54] jumps 0 -> 0.5 (Delta V_team = +1.5)
        #   t=3 (terminal): wg sends ACK (no t+1 inside episode 1 -> must NOT peek into ep 2 s[4]!)
        s[1, 54] = 0.5
        s[2, 54] = 0.5
        s[3, 54] = 0.5
        # Episode 2 (4..6):
        #   t=4 -> t=5: wg sends ACK, s[5, 57] jumps 0 -> 1.0 (Delta V_team = +2.0); s[4, 54] = 0.99 (boundary trap!)
        s[4, 54] = 0.99
        s[5, 54] = 0.99
        s[5, 57] = 1.0

        com = torch.zeros((7, 2), dtype=torch.long)
        com[0, 0] = 1  # ep1 t=0 fb sends NEED
        com[1, 1] = 5  # ep1 t=1 wg sends ACK with NO TaskQueue change (s[2, 54:61] == s[1, 54:61]) -> 0 - msg_cost
        com[3, 1] = 5  # ep1 t=3 terminal step -> must be 0.0 (not leaked across ep boundary)
        com[4, 1] = 5  # ep2 t=0 wg sends ACK -> +2.0 - msg_cost

        msg_cost = 0.015
        dv = s5.compute_coma_comm_advantage(critic, s, com, [4, 3], val_std=1.0, msg_cost=msg_cost)
        self.assertEqual(tuple(dv.shape), (7, 2))
        self.assertAlmostEqual(float(dv[0, 0]), 1.5 - msg_cost, places=5)
        self.assertEqual(float(dv[0, 1]), 0.0)           # wg did not send at t=0
        self.assertAlmostEqual(float(dv[1, 1]), -msg_cost, places=5)  # zero-value msg penalized by -msg_cost
        self.assertEqual(float(dv[3, 1]), 0.0)           # terminal step never crosses episode boundary
        self.assertAlmostEqual(float(dv[4, 1]), 2.0 - msg_cost, places=5)
        self.assertEqual(float(dv[4, 0]), 0.0)

    def test_annealed_listener_sensitivity_and_cap(self):
        # Default cutoff is now 0.45 (co-adapting with paired positive-signaling loss)
        self.assertAlmostEqual(s5.annealed_listen_alpha(0.0, alpha0=0.02), 0.02, places=6)
        self.assertAlmostEqual(s5.annealed_listen_alpha(0.225, alpha0=0.02), 0.01, places=6)
        self.assertGreater(s5.annealed_listen_alpha(0.30, alpha0=0.02), 0.0)
        self.assertEqual(s5.annealed_listen_alpha(0.45, alpha0=0.02), 0.0)
        self.assertEqual(s5.annealed_listen_alpha(0.9, alpha0=0.02), 0.0)

        la = torch.tensor([[[10.0] + [-10.0] * 9, [0.0] * 10]], requires_grad=True)
        la_nc = torch.tensor([[[-10.0] * 9 + [10.0], [0.0] * 10]])
        has_inc = torch.tensor([[1.0, 0.0]])
        live = torch.tensor([[1.0, 1.0]])
        val = s5.listener_sensitivity_loss(la, la_nc, has_inc, live, kl_cap=0.5)
        self.assertAlmostEqual(float(val.item()), 0.5, places=5)  # strictly capped at kl_cap
        # Zero when no incoming message
        val_empty = s5.listener_sensitivity_loss(la, la_nc, torch.zeros_like(has_inc), live, kl_cap=0.5)
        self.assertEqual(float(val_empty.item()), 0.0)

    def test_msg_cost_warmup_schedule(self):
        c = 0.015
        self.assertEqual(s5.scheduled_msg_cost(0.0, c), 0.0)
        self.assertEqual(s5.scheduled_msg_cost(0.299, c), 0.0)
        self.assertAlmostEqual(s5.scheduled_msg_cost(0.30, c), 0.0, places=7)
        self.assertAlmostEqual(s5.scheduled_msg_cost(0.475, c), 0.5 * c, places=6)
        self.assertAlmostEqual(s5.scheduled_msg_cost(0.65, c), c, places=7)
        self.assertAlmostEqual(s5.scheduled_msg_cost(0.95, c), c, places=7)
        self.assertEqual(s5.scheduled_msg_cost(0.95, 0.0), 0.0)

    def test_signaling_window_covers_only_the_steps_after_the_first_difference(self):
        a = torch.zeros(60, 2, s5.br.OBS_DIM_V3)
        b = a.clone()
        b[10:, 0, 50] = 1.0                  # Fireboy sees it from step 10 on, Watergirl never
        b[5:, 1, 360] = 1.0                  # a message received is not an observation
        b[5:, 1, 374] = -1.0                 # nor is a REPORT heard
        w = s5.signaling_window(a, b)
        self.assertEqual(torch.nonzero(w[:, 0]).flatten().tolist(), list(range(10, 10 + s5.SIG_WINDOW)))
        self.assertFalse(bool(w[:, 1].any()))
        la, lb = torch.zeros(60, 2, 7), torch.zeros(60, 2, 7)
        lb[40:, 0, 1] = 20.0                 # differs only after the window: no reward
        mask = torch.full((60, 2), 0b11, dtype=torch.long)
        self.assertEqual(float(s5.paired_signaling_loss(la, lb, mask, mask, a, b, alpha_sig=0.15, window=w)), 0.0)
        self.assertLess(float(s5.paired_signaling_loss(la, lb, mask, mask, a, b, alpha_sig=0.15)), -0.01)
        cooling = torch.ones(60, 2, dtype=torch.long)      # one branch on cooldown: the gap is not the sender's doing
        self.assertEqual(float(s5.paired_signaling_loss(la, lb, mask, cooling, a, b, alpha_sig=0.15)), 0.0)
        open_ticket = torch.full((60, 2), 0b10001, dtype=torch.long)      # NONE or RELEASE against NONE or NEED
        self.assertEqual(float(s5.paired_signaling_loss(la, lb, open_ticket, mask, a, b, alpha_sig=0.15)), 0.0)

    def test_paired_signaling_loss_and_annealing(self):
        self.assertAlmostEqual(s5.annealed_sig_alpha(0.0), 0.15, places=6)
        self.assertAlmostEqual(s5.annealed_sig_alpha(0.225), 0.075, places=6)
        self.assertEqual(s5.annealed_sig_alpha(0.45), 0.0)
        self.assertEqual(s5.annealed_sig_alpha(0.8), 0.0)

        T = 4
        obs_a = torch.zeros((T, 2, to.OBS_DIM_V3), dtype=torch.float32)
        obs_b = torch.zeros((T, 2, to.OBS_DIM_V3), dtype=torch.float32)
        mask = torch.full((T, 2), 0b000011, dtype=torch.uint8)  # NONE + NEED legal
        lc_a = torch.tensor([[[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]] * T, requires_grad=True)
        lc_b = torch.tensor([[[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]] * T, requires_grad=True)

        # 1. Identical obs -> exact 0.0 (silent controls & pre-observation steps)
        loss_eq = s5.paired_signaling_loss(lc_a, lc_b, mask, mask, obs_a, obs_b, alpha_sig=0.15)
        self.assertEqual(float(loss_eq.item()), 0.0)

        # 2. Differing ONLY in incoming TaskQueue slice 358:374 -> still exact 0.0
        obs_b_tq = obs_b.clone()
        obs_b_tq[:, 0, 365] = 1.0
        loss_tq = s5.paired_signaling_loss(lc_a, lc_b, mask, mask, obs_a, obs_b_tq, alpha_sig=0.15)
        self.assertEqual(float(loss_tq.item()), 0.0)

        # 3. Differing in sender's local device observation -> strictly negative (encourages divergence!)
        obs_b_loc = obs_b.clone()
        obs_b_loc[:, 0, 221] = 1.0
        loss_div = s5.paired_signaling_loss(lc_a, lc_b, mask, mask, obs_a, obs_b_loc, alpha_sig=0.15)
        self.assertLess(float(loss_div.item()), -0.1)
        loss_div.backward()
        self.assertGreater(float(lc_a.grad[:, 0, :2].abs().max()), 1e-4)

        # 4. Only NONE legal -> exact 0.0 even when obs differ
        mask_none = torch.ones((T, 2), dtype=torch.uint8)
        loss_none = s5.paired_signaling_loss(lc_a.detach(), lc_b.detach(), mask_none, mask_none, obs_a, obs_b_loc, alpha_sig=0.15)
        self.assertEqual(float(loss_none.item()), 0.0)

        # 5. For frac >= 0.45 -> alpha_sig == 0.0 -> exact 0.0
        a_late = s5.annealed_sig_alpha(0.45)
        loss_late = s5.paired_signaling_loss(lc_a.detach(), lc_b.detach(), mask, mask, obs_a, obs_b_loc, alpha_sig=a_late)
        self.assertEqual(float(loss_late.item()), 0.0)

    def test_learner_update_rl_comm_mlp_and_gru(self):
        for fam in ("oracle_comm", "oracle_comm_gru", "no_comm_mlp", "no_comm_gru"):
            learner = s5.Learner(fam, seed=7, lr=3e-4)
            rng = np.random.default_rng(7)
            eps = []
            for _ in range(2):
                T = 10
                obs = rng.normal(0, 0.1, (T, 2, to.OBS_DIM_V3)).astype(np.float32)
                obs[:, :, 365] = (rng.random((T, 2)) < 0.4).astype(np.float32)
                act = rng.integers(0, to.N_ACTIONS, (T, 2)).astype(np.int64)
                lpa = np.full((T, 2), -2.3, dtype=np.float32)
                live = np.ones((T, 2), dtype=np.float32)
                r = rng.normal(0, 0.1, (T, 2)).astype(np.float32)
                s = rng.normal(0, 0.1, (T, to.CRITIC_STATE_DIM)).astype(np.float32)
                ep = {"obs": obs, "act": act, "lpa": lpa, "live": live, "r": r, "s": s, "cut": False, "pair_id": 0}
                if learner.comm:
                    mask = np.full((T, 2), 0b000011, dtype=np.uint8)  # NONE + NEED legal
                    com = rng.integers(0, 2, (T, 2)).astype(np.int64)
                    ep["comm_mask"] = mask
                    ep["com"] = com
                    ep["comm_logp"] = np.full((T, 2), -0.693, dtype=np.float32)
                eps.append(ep)
            stats = learner.update(
                eps,
                gamma=0.99,
                epochs=2,
                minibatch=16,
                alpha_listen=0.02 if learner.comm else 0.0,
                alpha_sig=0.15 if learner.comm else 0.0,
            )
            self.assertIn("coma_dv", stats)
            self.assertIn("listen_kl", stats)
            self.assertIn("sig_l1", stats)
            self.assertTrue(np.isfinite(stats["vloss"]))

    def test_frozen_mech1_agent_receives_proactive_hold_comm_gradient(self):
        learner = s5.Learner("oracle_comm", seed=11, lr=1e-2)
        T = 6
        rng = np.random.default_rng(11)
        obs = rng.normal(0, 0.1, (T, 2, to.OBS_DIM_V3)).astype(np.float32)
        obs[:, 0, 392] = 1.0  # fb is privately frozen in Mech I
        live = np.zeros((T, 2), dtype=np.float32)  # both frozen -> action PPO masked to 0
        mask = np.full((T, 2), 0b000101, dtype=np.uint8)  # NONE (0) + HOLD (2) legal while frozen
        com = np.zeros((T, 2), dtype=np.int64)
        com[1, 0] = 2  # fb emits proactive HOLD while frozen
        s = np.zeros((T, to.CRITIC_STATE_DIM), dtype=np.float32)
        s[2, 55] = 1.0  # TaskQueue records fb_hold at t+1
        ep = {
            "obs": obs,
            "act": np.zeros((T, 2), dtype=np.int64),
            "lpa": np.full((T, 2), -2.3, dtype=np.float32),
            "live": live,
            "r": np.full((T, 2), 0.5, dtype=np.float32),
            "s": s,
            "cut": False,
            "comm_mask": mask,
            "com": com,
            "comm_logp": np.full((T, 2), -0.693, dtype=np.float32),
        }
        before_act_b = learner.actor.fc3.bias[: to.N_ACTIONS].detach().clone()
        before_comm_b = learner.actor.fc3.bias[to.N_ACTIONS :].detach().clone()
        learner.update([ep], gamma=0.99, epochs=1, minibatch=16, ent=0.0, ent_comm=0.01)
        after_act_b = learner.actor.fc3.bias[: to.N_ACTIONS].detach()
        after_comm_b = learner.actor.fc3.bias[to.N_ACTIONS :].detach()
        # Movement action biases must NOT move when live == 0
        self.assertTrue(torch.allclose(before_act_b, after_act_b, atol=1e-7))
        # Comm biases MUST update for proactive HOLD even while frozen!
        self.assertGreater(float((after_comm_b - before_comm_b).abs().max()), 1e-4)


class TestMech1BudgetAndCausalDistill(unittest.TestCase):
    def test_active_budget_metric_and_speed_score(self):
        # tau=80 finishing at T=210 -> active=130 <= 140 -> PASS
        self.assertTrue(s5.active_budget_win("success", steps=210, tau=80, budget=140))
        # tau=0 blindly waiting 80 steps and finishing at T=210 -> active=210 > 140 -> FAIL!
        self.assertFalse(s5.active_budget_win("success", steps=210, tau=0, budget=140))
        # Failure always False
        self.assertFalse(s5.active_budget_win("timeout", steps=100, tau=0, budget=140))
        self.assertFalse(s5.active_budget_win("death", steps=50, tau=0, budget=140))

        self.assertEqual(s5.forest_temple_speed_score("timeout", 100, 0, 120.0, 300), 0.0)
        self.assertAlmostEqual(s5.forest_temple_speed_score("success", 120, 0, 120.0, 300), 1.0, places=6)
        self.assertAlmostEqual(s5.forest_temple_speed_score("success", 200, 80, 120.0, 300), 1.0, places=6)
        mid = s5.forest_temple_speed_score("success", 210, 0, 120.0, 300)
        self.assertAlmostEqual(mid, 0.5, places=5)

    def test_active_budget_calibration_and_bench_metadata_loading(self):
        # Nominal view wins much faster than ref (ref=247, H=400, view wins ~100..110 -> p90=109 -> B_L=134 << 272!)
        win_steps = [100, 102, 103, 104, 105, 106, 107, 108, 109, 110]
        budget, t_nom_view, source = s5.compute_calibrated_budget(win_steps, ref_steps=247, horizon_steps=400, n_trials=10)
        self.assertEqual(source, "nominal_policy")
        self.assertEqual(t_nom_view, 110.0)
        self.assertEqual(budget, 135)
        self.assertLess(budget, 247 + 25)

        # Clamped to H - 80 when t_nom_view + 25 would exceed H - 80
        self.assertEqual(s5.compute_calibrated_budget([290] * 64, ref_steps=227, horizon_steps=400, n_trials=64)[0], 315)  # not 227 + 25
        # L1: P90 = 276 leaves min(350 - 80, 301) = 270, the same for tau = 0 and tau = 80, and is marked
        b1, t1, _ = s5.compute_calibrated_budget([276] * 64, ref_steps=227, horizon_steps=350, n_trials=64)
        self.assertEqual((b1, s5.budget_too_short(b1, t1)), (270, True))
        self.assertFalse(s5.budget_too_short(135, 110.0))
        self.assertEqual(s5.compute_calibrated_budget([200], ref_steps=227, horizon_steps=350, n_trials=64), (252, 227.0, "ref_fallback"))
        for h in (300, 350, 500):
            for t in range(100, h + 1, 7):
                for wins in ([t] * 64, [t]):
                    self.assertLessEqual(s5.compute_calibrated_budget(wins, ref_steps=t, horizon_steps=h, n_trials=64)[0], h - 80)
        for lv in dp.TRAIN_LEVELS:
            self.assertLessEqual(s5.default_active_budget(lv)[0], s5.horizon(lv) - 80)
        b_clamp, t_c, _ = s5.compute_calibrated_budget([210] * 10, ref_steps=250, horizon_steps=300, n_trials=10)
        self.assertEqual(t_c, 210.0)
        self.assertEqual(b_clamp, 220)  # min(300 - 80, 210 + 25) = 220

        # stage05_bench._load_frozen_budget MUST prefer calibrated family `.pt` metadata over stale `view.json` (`ref+25`)!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Write stale uncalibrated `view/level_24.json` with ref+25 = 272
            (root / "view").mkdir(parents=True)
            (root / "view" / "level_24.json").write_text(json.dumps({"active_budget": 272, "t_nom": 247.0}))
            # Write all 4 family checkpoints carrying calibrated `active_budget=135, t_nom_view=110.0`
            for fam in s5.FAMILIES:
                pol = s5.Learner(fam, seed=0).policy(
                    level=24, family=fam, temperature=0.0, active_budget=135, t_nom=110.0, t_nom_view=110.0,
                )
                pol.save_checkpoint(root / fam / "level_24.pt", export_blob=False)
            loaded_b, loaded_tn = s5b._load_frozen_budget(24, root)
            self.assertEqual(loaded_b, 135)
            self.assertEqual(loaded_tn, 110.0)

            # Inconsistent active_budget across families must raise ValueError!
            bad_pol = s5.Learner("no_comm_mlp", seed=0).policy(
                level=24, family="no_comm_mlp", temperature=0.0, active_budget=272, t_nom=247.0, t_nom_view=247.0,
            )
            bad_pol.save_checkpoint(root / "no_comm_mlp" / "level_24.pt", export_blob=False)
            with self.assertRaises(ValueError):
                s5b._load_frozen_budget(24, root)

    def test_causal_distill_weights_masks_pre_observation_divergence(self):
        T = 12
        obs_a = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_b = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        # Role 0 observes branch difference starting at t = 6; role 1 never sees a difference
        obs_b[6:, 0, 221] = 1.0

        y_a = torch.zeros((T, 2, to.N_ACTIONS), dtype=torch.float32)
        y_b = torch.zeros((T, 2, to.N_ACTIONS), dtype=torch.float32)
        # Steps 0..2: view agrees on action 2
        y_a[:3, :, 2] = 1.0
        y_b[:3, :, 2] = 1.0
        # Steps 3..5: view ALREADY diverges (omniscient!) BEFORE t_obs=6
        y_a[3:6, :, 1] = 1.0
        y_b[3:6, :, 2] = 1.0
        # Steps 6..11: view diverges AFTER role 0 has observed branch difference (still before for role 1)
        y_a[6:, :, 1] = 1.0
        y_b[6:, :, 2] = 1.0

        live = torch.ones((T, 2), dtype=torch.float32)
        live[0, 1] = 0.0  # frozen at t=0

        wa, wb = s5.causal_distill_weights(obs_a, obs_b, y_a, y_b, live, live, tv_thresh=0.25)
        # Agreement pre-obs keeps weight 1.0 (except frozen step 0 for role 1)
        self.assertTrue(torch.allclose(wa[:3, 0], torch.ones(3)))
        self.assertEqual(float(wa[0, 1]), 0.0)
        self.assertTrue(torch.allclose(wa[1:3, 1], torch.ones(2)))
        # Omniscient pre-observation divergence (t=3..5) MUST be masked to 0.0 for both roles!
        self.assertTrue(torch.allclose(wa[3:6, :], torch.zeros(3, 2)))
        self.assertTrue(torch.allclose(wb[3:6, :], torch.zeros(3, 2)))
        # Post-observation (t >= 6): role 0 restores full weight 1.0, while blind role 1 stays masked at 0.0!
        self.assertTrue(torch.allclose(wa[6:, 0], torch.ones(6)))
        self.assertTrue(torch.allclose(wa[6:, 1], torch.zeros(6)))

    def test_causal_distill_weights_omniscient_round0_masks_tail(self):
        # Round i == 0: omniscient view diverges at t_div = 3 BEFORE role 0 sees theta.
        # Because view moved differently at t = 3, ego kinematics obs[4:, 0, 0:4] differ at t >= 4!
        # With from_omniscient=True, the ENTIRE non-causal tail t >= 3 must be masked to 0.0.
        T = 10
        obs_a = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_b = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_b[4:, 0, 0] = 0.05  # ego x shifted at t=4 due to omniscient action at t=3!
        obs_b[5:, 1, 221] = 1.0  # role 1 genuinely observes exogenous diff at t=5 BEFORE diverging

        y_a = torch.zeros((T, 2, to.N_ACTIONS), dtype=torch.float32)
        y_b = torch.zeros((T, 2, to.N_ACTIONS), dtype=torch.float32)
        y_a[:3, 0, 2] = 1.0
        y_b[:3, 0, 2] = 1.0
        y_a[3:, 0, 1] = 1.0  # omniscient divergence at t=3 (while obs_a[3,0] == obs_b[3,0]!)
        y_b[3:, 0, 2] = 1.0

        y_a[:5, 1, 2] = 1.0  # role 1 agrees until exogenous t_obs=5, then diverges causally
        y_b[:5, 1, 2] = 1.0
        y_a[5:, 1, 1] = 1.0
        y_b[5:, 1, 2] = 1.0

        live = torch.ones((T, 2), dtype=torch.float32)
        wa, wb = s5.causal_distill_weights(obs_a, obs_b, y_a, y_b, live, live, tv_thresh=0.25, from_omniscient=True)
        # Role 0: steps 0..2 valid (1.0), ENTIRE tail 3..9 masked to 0.0 despite ego kinematics changing at t=4!
        self.assertTrue(torch.allclose(wa[:3, 0], torch.ones(3)))
        self.assertTrue(torch.allclose(wa[3:, 0], torch.zeros(7)))
        self.assertTrue(torch.allclose(wb[3:, 0], torch.zeros(7)))
        # Role 1: causal observation preceded divergence -> keeps full weight 1.0 everywhere!
        self.assertTrue(torch.allclose(wa[:, 1], torch.ones(T)))
        self.assertTrue(torch.allclose(wb[:, 1], torch.ones(T)))


class TestShapingThetaBAndMech1Budget(unittest.TestCase):
    def _make_shaping(self, level: int = 11):
        sc = se.load_sidecar(level)
        devices = [
            {
                "type": d["type"],
                "g": d.get("group"),
                "trig": d["type"] in ("lever", "pusher", "button"),
                "x": float(d["x"]),
                "y": float(d["y"]),
            }
            for d in sc["devices"]
        ]
        sh = s5.Shaping(level, devices, gamma=0.9995)
        sh.travel0 = np.zeros(len(devices), dtype=np.float32)
        sp_fb, sp_wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
        # Synthetic theta=A route that stays at spawn and expects a sync event at step 2
        sh.route = np.tile(np.array([sp_fb[0], sp_fb[1], sp_wg[0], sp_wg[1]], np.float32), (30, 1))
        sh.gates = [frozenset() for _ in range(30)]
        sh.sync = [(2, 2, None, True, 0)]  # theta=A sync event that will NEVER be cleared in this synthetic ep
        sh.holds = [(2, 25, 2)]
        sh.stay = [[10, 10]]
        return sh, sc

    def test_shaping_theta_b_no_todo_freeze_and_no_stray_penalty(self):
        sh, sc = self._make_shaping(11)
        flip = s5.select_mech2_flip_group(11)
        self.assertTrue(len(flip) == 1)
        cc_b = cs.build_conflict_scenario(11, "mech2", theta="B", flip_groups=flip, seed=0)

        # Verify standing still on theta=B earns zero potential gain (only -T * C_STEP)
        T = 10
        dev0 = [1 if (d["g"] in flip and not d["trig"]) else 0 for d in sh.devices]
        sp_fb, sp_wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
        idle_states = np.tile(np.array([sp_fb[0], sp_fb[1], 0, 0, sp_wg[0], sp_wg[1], 0, 0, 0, 0], np.float32), (T, 1))
        obs = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs[:, :, 4] = 1.0  # grounded
        ep_idle = {
            "steps": T,
            "dev0": dev0,
            "events": [],
            "states": idle_states,
            "obs": obs,
            "travel": np.zeros((T, len(sh.devices)), dtype=np.float32),
            "outcome": "timeout",
            "t0": 0,
        }
        tr_idle = sh.trace(ep_idle, None, cc_b)
        self.assertAlmostEqual(float(tr_idle["r"].sum()), -T * sh.C_STEP, places=4)

        # Now move Fireboy toward its exit door (far away from theta=A's route at spawn, without triggering theta=A's sync)
        ex_fb = sc["exits"]["fb"]
        move_states = idle_states.copy()
        for t in range(T):
            alpha = (t + 1) / T
            move_states[t, 0] = sp_fb[0] + alpha * (ex_fb[0] - sp_fb[0])
            move_states[t, 1] = sp_fb[1] + alpha * (ex_fb[1] - sp_fb[1])
        ep_move = dict(ep_idle, states=move_states)
        tr_move = sh.trace(ep_move, None, cc_b)
        # Moving toward exit on theta=B MUST score strictly higher than idling (no todo freeze, no stray penalty!)
        self.assertGreater(float(tr_move["r"].sum()), float(tr_idle["r"].sum()) + 0.5)
        self.assertGreater(tr_move["theta_b_progress"], 5.0)

        # Sparse message cost subtracts exact msg_cost per emitted message when explicitly requested
        com = np.zeros((T, 2), dtype=np.uint8)
        com[0, 0] = 1
        com[3, 1] = 5
        ep_msg = dict(ep_idle, commActions=com)
        tr_msg = sh.trace(ep_msg, None, cc_b, msg_cost=0.015)
        self.assertAlmostEqual(float(tr_msg["r"].sum()), float(tr_idle["r"].sum()) - 2 * 0.015, places=5)
        # Default msg_cost=0.0 in trace() keeps movement rewards identical between comm and no-comm (no double-counting)
        tr_default = sh.trace(ep_msg, None, cc_b)
        self.assertAlmostEqual(float(tr_default["r"].sum()), float(tr_idle["r"].sum()), places=6)

    def test_shaping_theta_b_airborne_dev_changed_no_spurious_spike(self):
        sh, sc = self._make_shaping(11)
        flip = s5.select_mech2_flip_group(11)
        cc_b = cs.build_conflict_scenario(11, "mech2", theta="B", flip_groups=flip, seed=0)
        T = 6
        dev0 = [1 if (d["g"] in flip and not d["trig"]) else 0 for d in sh.devices]
        sp_fb, sp_wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
        states = np.tile(np.array([sp_fb[0], sp_fb[1], 0, 0, sp_wg[0], sp_wg[1], 0, 0, 0, 0], np.float32), (T, 1))
        # At k=3 (rows[3] = states[2]), fb is airborne at a truly off-graph coordinate (node_of == None)
        states[2, 0] = -100.0
        states[2, 1] = -100.0
        self.assertFalse(sh._to_door_status("fb", -100.0, -100.0, frozenset(flip))[0])
        obs = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs[:, :, 4] = 1.0
        obs[3, 0, 4] = 0.0  # ground[3, 0] == False (airborne at k=3!)
        # Toggle a trigger device at step 2 -> dev_changed=True at k=3 while fb is airborne off-graph!
        unrelated_idx = next((i for i, d in enumerate(sh.devices) if d["trig"]), 0)
        ep = {
            "steps": T,
            "dev0": dev0,
            "events": [(2, 0, unrelated_idx, 1)],  # dev_changed while fb is airborne off-graph!
            "states": states,
            "obs": obs,
            "travel": np.zeros((T, len(sh.devices)), dtype=np.float32),
            "outcome": "timeout",
            "t0": 0,
        }
        tr = sh.trace(ep, None, cc_b)
        # Step reward at k=3 (r[2]) must NOT suffer any spurious airborne jump to D_BLOCKED!
        self.assertGreater(float(tr["r"][2].sum()), -0.5)
        self.assertLess(float(np.abs(tr["r"]).max()), 0.5)

    def test_altruism_compatible_theta_b_pbrs_l9_and_l28_zero_farming(self):
        # --- L9 under theta=B (wind g=4 blocking WG): FB walking to lever@208,608 MUST get positive reward!
        sh9, sc9 = self._make_shaping(9)
        cc9 = cs.build_conflict_scenario(9, "mech2", theta="B", flip_groups=(4,), seed=0)
        wind_idx = next(i for i, d in enumerate(sh9.devices) if d["g"] == 4 and not d["trig"])
        dev0 = [0] * len(sh9.devices)
        dev0[wind_idx] = 1  # wind g=4 currently ON (blocking WG)
        sp_wg = sc9["spawn"]["wg"]
        # Floor ledge of lever@208,608 is row 18 (y=592): start FB at (400, 592) and walk left to (208, 592)
        T_walk = 6
        start_row = np.array([400.0, 592.0, 0, 0, sp_wg[0], sp_wg[1], 0, 0, 0, 0], np.float32)
        walk_states = np.tile(start_row, (T_walk, 1))
        for t in range(T_walk):
            walk_states[t, 0] = 400.0 - (t + 1) * (400.0 - 208.0) / T_walk
        obs_w = np.zeros((T_walk, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_w[:, :, 4] = 1.0
        ep_walk = {
            "steps": T_walk, "dev0": dev0, "events": [], "states": walk_states,
            "obs": obs_w, "travel": np.zeros((T_walk, len(sh9.devices)), dtype=np.float32),
            "outcome": "timeout", "t0": 0,
        }
        tr_walk = sh9.trace(ep_walk, {"row": start_row, "t0": 0, "cleared": frozenset()}, cc9)
        # Walking toward lever@208,608 MUST yield strictly positive net shaping reward (excluding tiny step cost)!
        self.assertGreater(float(tr_walk["r"].sum()) + T_walk * sh9.C_STEP, 0.2)

        # Flipping g=4 OFF at the lever yields a large net positive unblocking gain
        flip_states = np.vstack([walk_states, walk_states[-1:]])
        obs_f = np.zeros((T_walk + 1, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_f[:, :, 4] = 1.0
        ep_flip = {
            "steps": T_walk + 1, "dev0": dev0, "events": [(T_walk, 0, wind_idx, 0)],
            "states": flip_states, "obs": obs_f,
            "travel": np.zeros((T_walk + 1, len(sh9.devices)), dtype=np.float32),
            "outcome": "timeout", "t0": 0,
        }
        tr_flip = sh9.trace(ep_flip, {"row": start_row, "t0": 0, "cleared": frozenset()}, cc9)
        flip_step_reward = float(tr_flip["r"][-1].sum()) + sh9.C_STEP
        self.assertGreater(flip_step_reward, 2.0)

        # Closed cycle (walk to lever, flip OFF, flip back ON, walk back to start) -> ZERO cycle-farming!
        cycle_states = np.vstack([walk_states, walk_states[-1:], walk_states[-1:], walk_states[::-1][1:], start_row[None]])
        T_cyc = len(cycle_states)
        obs_c = np.zeros((T_cyc, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs_c[:, :, 4] = 1.0
        ep_cyc = {
            "steps": T_cyc, "dev0": dev0,
            "events": [(T_walk, 0, wind_idx, 0), (T_walk + 1, 0, wind_idx, 1)],
            "states": cycle_states, "obs": obs_c,
            "travel": np.zeros((T_cyc, len(sh9.devices)), dtype=np.float32),
            "outcome": "timeout", "t0": 0,
        }
        tr_cyc = sh9.trace(ep_cyc, {"row": start_row, "t0": 0, "cleared": frozenset()}, cc9)
        self.assertAlmostEqual(float(tr_cyc["r"].sum()), -T_cyc * sh9.C_STEP, places=4)

        # --- L28 under theta=B (g=0 platform closed -> FB door=None, WG door finite): WG walking to lever@112,512 gets positive reward!
        sh28, sc28 = self._make_shaping(28)
        cc28 = cs.build_conflict_scenario(28, "mech2", theta="B", flip_groups=(0,), seed=0)
        g0_idx = next(i for i, d in enumerate(sh28.devices) if d["g"] == 0 and not d["trig"])
        # All other groups open except g=0 closed (so g=0 is the active door blocker for FB!)
        dev0_28 = [1 if (d["g"] is not None and not d["trig"] and d["g"] != 0) else 0 for d in sh28.devices]
        sp_fb28 = sc28["spawn"]["fb"]
        # Floor ledge of lever@112,512 is row 15 (y=496): walk WG from (240, 496) -> (112, 496), then open g=0
        st28_0 = np.array([sp_fb28[0], sp_fb28[1], 0, 0, 240.0, 496.0, 0, 0, 0, 0], np.float32)
        w28 = np.tile(st28_0, (5, 1))
        for t in range(4):
            w28[t, 4] = 240.0 - (t + 1) * (240.0 - 112.0) / 4.0
        w28[4, 4] = 112.0
        obs28 = np.zeros((5, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs28[:, :, 4] = 1.0
        ep28 = {
            "steps": 5, "dev0": dev0_28, "events": [(4, 0, g0_idx, 1)],
            "states": w28, "obs": obs28, "travel": np.zeros((5, len(sh28.devices)), dtype=np.float32),
            "outcome": "timeout", "t0": 0,
        }
        tr28 = sh28.trace(ep28, {"row": st28_0, "t0": 0, "cleared": frozenset()}, cc28)
        # Walking toward lever@112,512 (steps 0..3) gives strictly positive shaping reward!
        self.assertGreater(float(tr28["r"][:4].sum()) + 4 * sh28.C_STEP, 0.1)
        # Opening g=0 at step 4 (unblocking FB's door) gives a large net positive gain!
        self.assertGreater(float(tr28["r"][4].sum()) + sh28.C_STEP, 1.5)

    def test_remote_masking_hides_every_device_type(self):
        """After masking no device beyond the radius is left in an actor's observation, on any training level that has one."""
        missing = {d["type"] for lv in dp.TRAIN_LEVELS for d in se.load_sidecar(lv)["devices"]} - set(cs.DEFAULT_FOG_DYNAMIC_TYPES)
        self.assertEqual(missing, set())
        js = (s5.ROOT / "tools" / "recorder" / "page_recorder.js").read_text()
        listed = js.split("DEFAULT_FOG_TYPES = new Set([")[1].split("])")[0]
        self.assertEqual({w.strip(' \n"') for w in listed.split(",")}, set(cs.DEFAULT_FOG_DYNAMIC_TYPES))

        async def farthest(lv, mech):
            async with s5.LevelEnv(lv, points=1) as env:
                acts = env.ref["actions"][:150]
                cfgs = [{"seed": 3, "actions": acts, "conflict": c.to_js_config()} for _, c in s5.paired_scenario(lv, mech, 990_100)]
                eps = await env.play(None, cfgs, comm=False, protocol=None)
            seen = np.concatenate([e["obs"][:, :, 218:358].reshape(-1, 7) for e in eps])
            seen = seen[np.abs(seen).max(-1) > 0]
            return float(np.hypot(seen[:, 1] * to.MAP_PX_W, seen[:, 2] * to.MAP_PX_H).max(initial=0.0))

        for lv, mech in ((2, "mech1"), (12, "mech1"), (19, "mech1"), (19, "mech2"), (24, "mech1")):
            far = asyncio.run(farthest(lv, mech))
            self.assertLessEqual(far, 192.01, (lv, mech))
            self.assertTrue(far > 0 or lv == 12, (lv, mech))        # nothing comes near anybody in these steps of L12

    def test_message_stats_count_what_was_already_said(self):
        rows = [{"messages": [[1, 0, 1, 2, 1], [5, 0, 1, 2, 2], [6, 1, 5, 2, 2]]}, {"messages": [[1, 0, 1, 2, 1]]}]
        self.assertEqual(s5.message_stats(rows), {"msgs_per_ep": 2.0, "repeat_rate": 0.25})

    def test_theta_b_errands_lead_to_the_other_gates_in_order(self):
        """L28, theta=B (g0 starts open): the way is closed by g3 and g4, so nobody may be sent to the lever of g0."""
        sh, sc = self._make_shaping(28)
        flip = frozenset({0})
        sh.route = np.tile(np.array([*sc["spawn"]["fb"], *sc["spawn"]["wg"]], np.float32), (200, 1))
        sh.route[70, 2:4], sh.route[83, :2], sh.route[132, :2], sh.route[146, :2] = (1158, 700), (516, 348), (117, 476), (462, 820)
        sh.sync = [(70, 4, None, False, 1), (83, 3, None, True, 0), (132, 0, None, True, 0), (146, 1, None, False, 0)]
        todo = sh.b_errands(flip)
        self.assertEqual([[e[:3] for e in t] for t in todo], [[(83, 3, True), (146, 1, False)], [(70, 4, False)]])
        sync, sh.sync = sh.sync, [(60, 4, None, False, 1), (65, 4, None, True, 1), *sh.sync]
        self.assertEqual(sh.b_errands(flip), todo)         # a group that changes several times is one errand
        sh.sync = sync
        cc = cs.build_conflict_scenario(28, "mech2", theta="B", flip_groups=(0,), seed=0)
        g4 = next(i for i, d in enumerate(sh.devices) if d["g"] == 4 and not d["trig"])
        dev0 = [int(d["g"] in (0, 1, 4) and not d["trig"]) for d in sh.devices]

        def run(wg, events=()):
            T = len(wg)
            st = np.tile(np.array([*sc["spawn"]["fb"], 0, 0, 0, 0, 0, 0, 0, 0], np.float32), (T, 1))
            st[:, 4:6] = wg
            obs = np.zeros((T, 2, to.OBS_DIM_V3), np.float32)
            obs[:, :, 4] = 1.0
            ep = {"steps": T, "dev0": dev0, "events": list(events), "states": st, "obs": obs, "outcome": "timeout", "t0": 0,
                  "travel": np.zeros((T, len(sh.devices)), np.float32)}
            return sh.trace(ep, {"row": st[0], "t0": 0, "cleared": frozenset()}, cc)

        gain = lambda tr, T: float(tr["r"].sum()) + T * sh.C_STEP  # noqa: E731
        near, far = (1158.0, 700.0), (1072.0, 720.0)
        self.assertGreater(gain(run([far, near, near]), 3), 0.1)                # towards its own errand, the lever of g4
        self.assertAlmostEqual(gain(run([far, near, far, far]), 4), 0.0, places=4)   # there and back pays nothing
        once = run([near, near, near], [(0, 0, g4, 0)])
        self.assertAlmostEqual(gain(once, 3), sh.BETA * sh.ERRAND_BONUS, places=4)
        again = run([near] * 5, [(0, 0, g4, 0), (1, 0, g4, 1), (2, 0, g4, 0)])
        self.assertAlmostEqual(gain(again, 5), sh.BETA * sh.ERRAND_BONUS, places=4)   # an errand pays once
        self.assertEqual((once["b_left"][0], once["b_left"][-1]), ((2, 1), (2, 0)))

    def test_theta_b_blocked_partner_is_freed_by_the_lift_button(self):
        """L19, theta=B: Fireboy waits above the lifts of g5; Watergirl is drawn to the button she can reach."""
        sh, sc = self._make_shaping(19)
        flip, on = frozenset({5}), frozenset({5})
        fb, wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
        ball = (0, 2, True, (160.0, 380.0))                # Fireboy's errand: the ball that opens g2
        row = lambda w: [*fb, 0, 0, *w, 0, 0, 0, 0]  # noqa: E731
        far = sh.b_distances(row(wg), on, flip, [ball, None], frozenset(), [0, 0])
        near = sh.b_distances(row((1140, 860)), on, flip, [ball, None], frozenset(), [0, 0])
        self.assertEqual(far[0], near[0])
        self.assertLess(near[1], far[1] - 50)
        self.assertLess(far[1], sh.D_BLOCKED)

    def test_shaping_mech1_active_budget_bonus_and_zero_late_bonus(self):
        sh, sc = self._make_shaping(1)
        cc_fast = cs.build_conflict_scenario(1, "mech1", tau_priv=0, delayed_role="fb", seed=0)
        cc_late = cs.build_conflict_scenario(1, "mech1", tau_priv=80, delayed_role="fb", seed=0)
        T = 120
        sp_fb, sp_wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
        states = np.tile(np.array([sp_fb[0], sp_fb[1], 0, 0, sp_wg[0], sp_wg[1], 0, 0, 1.0, 1.0], np.float32), (T, 1))
        obs = np.zeros((T, 2, to.OBS_DIM_V3), dtype=np.float32)
        obs[:, :, 4] = 1.0
        ep = {
            "steps": T,
            "dev0": [0] * len(sh.devices),
            "events": [],
            "states": states,
            "obs": obs,
            "travel": np.zeros((T, len(sh.devices)), dtype=np.float32),
            "outcome": "success",
            "t0": 0,
        }
        # With budget B_L = 100:
        #   tau=80 -> active = 120 - 80 = 40 <= 100 -> gets full R_WIN (+10.0)
        #   tau=0  -> active = 120 - 0 = 120 > 100  -> gets 0.0 win bonus!
        r_within = float(sh.trace(ep, None, cc_late, active_budget=100)["r"].sum())
        r_exceed = float(sh.trace(ep, None, cc_fast, active_budget=100)["r"].sum())
        self.assertAlmostEqual(r_within - r_exceed, sh.R_WIN, places=4)


class TestStage05BenchAndAudit(unittest.TestCase):
    def test_orphan_message_audit(self):
        valid = [
            [10, 0, 1, 2, 1],   # fb opens NEED #1
            [12, 1, 5, 2, 1],   # wg ACKs #1
            [15, 1, 3, 2, 1],   # wg READY #1
            [20, 0, 4, 2, 1],   # fb RELEASEs #1
        ]
        res_ok = s5b.audit_messages(valid)
        self.assertEqual(res_ok["total_msgs"], 4)
        self.assertEqual(res_ok["orphan_msgs"], 0)
        self.assertEqual(res_ok["orphan_rate"], 0.0)

        bad = [
            [5, 1, 5, -1, None],  # orphan ACK (no taskId)
            [10, 0, 1, 2, 1],     # valid NEED #1
            [11, 0, 5, 2, 1],     # self-ACK -> orphan!
            [12, 1, 4, 2, 1],     # wrong-sender RELEASE -> orphan!
            [13, 0, 4, 2, 1],     # valid RELEASE #1
            [14, 0, 4, 2, 1],     # double RELEASE -> orphan!
        ]
        res_bad = s5b.audit_messages(bad)
        self.assertEqual(res_bad["total_msgs"], 6)
        self.assertEqual(res_bad["orphan_msgs"], 4)
        self.assertAlmostEqual(res_bad["orphan_rate"], 4 / 6, places=6)

    def _make_bench_level(self, lv: int, *, fair: bool = True, inject_orphan: bool = False) -> dict:
        ctrl = cs.is_independent_control(lv)
        m1_s = s5.is_mech1_temporal_conflict(lv)
        m2_s = s5.is_mech2_spatial_conflict(lv)
        budget, t_nom = 150, 125.0
        fams = {}
        for fam in s5.FAMILIES:
            is_comm = fam in s5.COMM
            eps = {}
            for mech, n in (("none", 8), ("mech1", 8), ("mech2", 8)):
                lst = []
                for k in range(n):
                    tau = 80 if (mech == "mech1" and k % 2 == 1) else 0
                    theta = "B" if (mech == "mech2" and k % 2 == 1) else "A"
                    if mech == "none" or ctrl:
                        win, steps = True, 125 + tau
                    elif mech == "mech1":
                        if is_comm or not m1_s:
                            win, steps = True, 130 + tau  # active = 130 <= 150
                        else:
                            # No-comm pools by waiting 80 steps: wins raw H_L, fails active budget on tau=0!
                            win, steps = True, (210 if tau == 0 else 210)
                    else:  # mech2
                        if is_comm or not m2_s:
                            win, steps = True, 130
                        else:
                            win, steps = (theta == "A"), 130
                    msgs = []
                    if is_comm and not ctrl and mech != "none":
                        msgs = [[10, 0, 1, 1, 1], [15, 1, 5, 1, 1], [25, 0, 4, 1, 1]]
                        if inject_orphan and k == 0:
                            msgs.append([30, 1, 3, -1, 99])
                    lst.append({
                        "seed": 2_000_000 + k // 2,
                        "win": win,
                        "active_win": s5.active_budget_win("success" if win else "timeout", steps, tau, budget) if mech == "mech1" else win,
                        "outcome": "success" if win else "timeout",
                        "steps": steps,
                        "tau": tau,
                        "tau_fb": tau,
                        "tau_wg": 0,
                        "theta": theta,
                        "msgs": len(msgs),
                        "messages": msgs,
                        "active_budget": budget,
                    })
                eps[mech] = lst
            fams[fam] = {
                "selection": 0.95 if fam in ("oracle_comm", "no_comm_gru") else 0.85,
                "steps": 1_200_000,
                "max_steps": 1_200_000 if (fair or fam != "oracle_comm") else 2_400_000,
                "seed": 0,
                "protocol": s5.PROTOCOL_STRICT if is_comm else None,
                "active_budget": budget,
                "temperature": 0.0,
                "episodes": eps,
            }
            if is_comm:
                cut_eps = {m: [dict(e, win=(m == "none" or ctrl), active_win=(m == "none" or ctrl), msgs=0, messages=[]) for e in eps[m]] for m in eps}
                fams[fam + " cut"] = {"episodes": cut_eps}
        return {
            "level": lv,
            "horizon": 300,
            "active_budget": budget,
            "t_nom": t_nom,
            "mech1_structural": m1_s,
            "mech2_structural": m2_s,
            "families": fams,
        }

    def test_bench_summarise_tiered_dual_fairness_and_orphan_gates(self):
        levels = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
        rep = s5b.summarise(levels, paired=True)
        # Verify exact tiered subset counts across all 24 train levels
        self.assertEqual(rep["summary"]["mech1 | structural_conflict"]["levels"], 16)
        self.assertEqual(rep["summary"]["mech1 | latch_only"]["levels"], 4)
        self.assertEqual(rep["summary"]["mech1 | cooperative"]["levels"], 20)
        self.assertEqual(rep["summary"]["mech1 | controls"]["levels"], 4)
        self.assertEqual(rep["summary"]["mech2 | structural_conflict"]["levels"], 19)
        self.assertEqual(rep["summary"]["mech2 | no_fog_group"]["levels"], 1)  # L5
        self.assertEqual(rep["summary"]["mech2 | cooperative"]["levels"], 20)
        self.assertEqual(rep["summary"]["mech2 | controls"]["levels"], 4)

        # Dual Mech I reporting: raw H_L win rate is 1.0 for both, but active-budget ΔJ = +0.50 on structural levels!
        m1s = rep["summary"]["mech1 | structural_conflict"]
        self.assertAlmostEqual(m1s["oracle"], 1.0, places=5)
        self.assertAlmostEqual(m1s["strong_no_comm"], 0.5, places=5)
        self.assertAlmostEqual(m1s["delta"], 0.5, places=5)
        self.assertAlmostEqual(m1s["raw_strong_no_comm"], 1.0, places=5)
        self.assertGreater(m1s["speed_oracle"], m1s["speed_strong_no_comm"])
        self.assertGreater(m1s["excess_wait_strong"], m1s["excess_wait_oracle"])

        # All gates pass cleanly on clean fair zero-orphan data
        # without a frozen list nothing is accepted: the gate over all structural levels ended with the rule of 2026-12-31
        delta = [k for k in rep["gates"] if k.startswith("Delta J")]
        self.assertEqual([rep["gates"].pop(k) for k in delta], [False])
        self.assertTrue(all(rep["gates"].values()), f"Expected all gates PASS, got {rep['gates']}")
        md = s5b.markdown(rep)
        self.assertIn("Mech I Dual Reporting", md)
        self.assertIn("mech1 · structural_conflict", md)
        self.assertIn("mech2 · no_fog_group", md)

        # Unfair budgets fail the fairness gate
        unfair_levels = [self._make_bench_level(lv, fair=(lv != 1)) for lv in dp.TRAIN_LEVELS]
        rep_unfair = s5b.summarise(unfair_levels, paired=True)
        self.assertFalse(rep_unfair["fairness"]["fair"])
        self.assertFalse(rep_unfair["gates"]["Equal family training budgets & seeds"])

        # Orphan messages fail the orphan gate
        orphan_levels = [self._make_bench_level(lv, inject_orphan=(lv == 1)) for lv in dp.TRAIN_LEVELS]
        rep_orphan = s5b.summarise(orphan_levels, paired=True)
        self.assertGreater(rep_orphan["orphan_audit"]["orphan_msgs"], 0)
        self.assertFalse(rep_orphan["gates"]["Zero orphan messages (strict-v3.3 orphan_rate == 0.0)"])

    def _conflict_set(self, chosen):
        return {"min_levels": cset.MIN_LEVELS, "chosen": {"mech2": chosen},
                "levels": {"mech2": {str(lv): {"strong_no_comm": "no_comm_mlp", "in_set": lv in chosen, "why_not": [] if lv in chosen else ["x"]} for lv in cset.candidates()}},
                "channel_family": {"mech2": {str(lv): {"family": "oracle_comm_gru"} for lv in cset.candidates()}}}

    def test_acceptance_on_the_frozen_levels(self):
        """Mechanism II alone, at least four levels. The assertions about a result of Mechanism I went with its threshold (2026-12-31)."""
        levels = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
        m2 = cset.candidates()
        self.assertEqual((len(m2), cset.MIN_LEVELS), (19, 4))
        for n, result in ((0, "INSUFFICIENT_SCENARIOS"), (3, "INSUFFICIENT_SCENARIOS"), (4, "PASS")):       # three levels never pass
            rep = s5b.summarise(levels, conflict_set=self._conflict_set(m2[:n]))
            self.assertEqual(list(rep["real_conflict"]), ["mech2"])
            self.assertEqual(rep["real_conflict"]["mech2"]["result"], result)
            self.assertEqual([v for k, v in rep["gates"].items() if k.startswith("Delta J")], [result == "PASS"])
            self.assertIn(result, s5b.markdown(rep))
        self.assertFalse([k for k in rep["gates"] if "mech1" in k])
        self.assertAlmostEqual(rep["real_conflict"]["mech2"]["delta"], 0.5)
        self.assertEqual(rep["rows"][0]["mech2"]["strong_family"], "no_comm_mlp")          # the frozen pair, everywhere
        self.assertEqual(rep["rows"][0]["mech2"]["oracle_family"], "oracle_comm_gru")
        self.assertEqual(rep["summary"]["mech1 | structural_conflict"]["levels"], 16)      # Mechanism I stays in the report, as numbers
        self.assertNotIn("m1,m2,时限不足", s5b.markdown(rep))
        tight = [dict(L, t_nom=L["active_budget"] + 1.0) for L in levels]
        self.assertTrue(s5b.summarise(tight)["rows"][0]["budget_too_short"])
        self.assertIn("m1,m2,时限不足", s5b.markdown(s5b.summarise(tight)))
        # a mean of 25 points carried by a few levels does not pass
        for L in levels:
            if L["level"] in m2[:4]:
                for e in L["families"]["no_comm_mlp"]["episodes"]["mech2"]:
                    e["win"] = True
        r = s5b.real_conflict_result(levels, self._conflict_set(m2[:6]))
        self.assertLess(r["delta"], 0.25)
        self.assertEqual(r["result"], "FAIL")

    def test_a_family_without_a_channel_counts_for_half_at_least(self):
        levels = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
        ids = cset.candidates()[:4]
        for L in levels:
            if L["level"] in ids:
                for f, wins in (("no_comm_mlp", 0), ("oracle_comm_gru", 5)):               # of 8: 0 % against 62.5 %
                    for k, e in enumerate(L["families"][f]["episodes"]["mech2"]):
                        e["win"] = k < wins
        r = s5b.real_conflict_result(levels, self._conflict_set(ids))
        self.assertAlmostEqual(r["delta"], 0.125)
        self.assertEqual(r["result"], "FAIL")
        self.assertAlmostEqual(r["plain"]["delta"], 0.625)                                 # reported, decides nothing
        self.assertEqual(r["plain"]["result"], "PASS")
        rep = s5b.summarise(levels, conflict_set=self._conflict_set(ids))
        self.assertEqual([v for k, v in rep["gates"].items() if k.startswith("Delta J")], [False])
        text = s5b.markdown(rep)
        self.assertIn("+0.625", text)
        self.assertIn("2026-12-31", text)
        half = np.array([0.5, 0.5]), np.array([1.0, 0.0])                                  # the floor is taken anew in every draw
        self.assertEqual(s5b.level_gain(*half, 0.5), 0.0)
        self.assertLess(s5b.bootstrap_gain([half], 0.5)[1], 1e-9)

    OK = dict(view=(0.95, 0.92), no_comm_mlp=(0.5, 0.6), no_comm_gru=(0.7, 0.7), operator="fb", swap={"found": 0, "pairs": 6}, timing=[[50, 20, None]] * 29)

    def test_choice_of_real_conflict_levels(self):
        ok = cset.choose_level(**self.OK)
        self.assertTrue(ok["in_set"])                      # 70% exactly is still in
        self.assertEqual(ok["strong_no_comm"], "no_comm_gru")
        self.assertTrue(cset.choose_level(**{**self.OK, "view": (0.9, 0.9)})["in_set"])
        for change, why in ((dict(view=(1.0, 0.89)), "未解出"), (dict(no_comm_mlp=(1.0, 0.5)), "without a channel"), (dict(operator="both"), "single operator"),
                            (dict(operator=None), "single operator"), (dict(swap={"found": 1, "pairs": 6}), "other character"),
                            (dict(timing=[[50, None, None]] * 29), "来不及"), (dict(timing=[]), "不下结论"), (dict(timing=[[50, 20, None]] * 28), "不下结论")):
            r = cset.choose_level(**{**self.OK, **change})
            self.assertFalse(r["in_set"] or r["unchecked"])
            self.assertEqual(len(r["why_not"]), 1)
            self.assertIn(why, r["why_not"][0])
        blank = cset.choose_level(**{**self.OK, "swap": None})                             # never searched: neither in nor out
        self.assertEqual((blank["in_set"], blank["unchecked"], blank["why_not"]), (False, True, []))
        args = dict(view=(1.0, 1.0), no_comm_mlp=(0.5, 0.5), no_comm_gru=(0.5, 0.5), operator="fb", timing=[[50, 20, None]] * 29)
        for pairs, told in ((0, (False, True)), (1, (True, False)), (6, (True, False))):       # no pair searched is not "nothing found"
            r = cset.choose_level(**args, swap={"pairs": pairs, "found": 0, "control": 0})
            self.assertEqual((r["in_set"], r["unchecked"]), told)
        # nothing about a family with a channel can be passed to the rule
        self.assertEqual(list(inspect.signature(cset.choose_level).parameters), ["view", "no_comm_mlp", "no_comm_gru", "operator", "swap", "timing"])
        rows = [{"theta": h, "win": w} for h, w in (("A", True), ("B", False))]
        self.assertEqual(cset.branch_wins(rows), (1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "mech2 only"):
            cset.candidates("mech1")

    def test_a_report_counts_when_heard_before_the_first_own_operation(self):
        self.assertIsNone(cset.share_in_time([]))
        self.assertEqual(cset.share_in_time([[50, 50, None], [50, None, 49], [50, 51, None], [50, None, None]]), 0.5)      # one game of the pair is enough
        self.assertEqual(cset.decision([[100, 200], [104]]), (0, 200))                     # 100 and 104 are the same operation
        self.assertEqual(cset.decision([[100], [111]]), (0, 100))
        self.assertEqual(cset.decision([[], [70]]), (1, 70))
        self.assertIsNone(cset.decision([[100], [110]]))
        nine = [[50, 10, None]] * 27
        self.assertTrue(cset.choose_level(**{**self.OK, "timing": nine + [[50, None, None]] * 3})["in_set"])                   # 90% exactly
        self.assertFalse(cset.choose_level(**{**self.OK, "timing": nine[1:] + [[50, None, None]] * 3})["in_set"])

    def test_no_level_is_taken_out_by_name(self):
        """Levels 16 and 28 fall by the search for a swap, not by their numbers; levels 9 and 23 pass everything that is written down beforehand."""
        good = dict(view=(1.0, 1.0), no_comm_mlp=(0.5, 0.5), no_comm_gru=(0.5, 0.5), timing=[[50, 10, 10]] * 29)
        got = {lv: cset.judge(lv, good) for lv in cset.candidates()}
        self.assertEqual([lv for lv, r in got.items() if r["in_set"]], [4, 8, 9, 15, 17, 21, 23, 27, 31])
        self.assertEqual([lv for lv, r in got.items() if r["unchecked"]], [30])            # there was no pair to search
        for lv in (16, 28):
            self.assertIn("other character", got[lv]["why_not"][0])
        for lv in (9, 23):
            self.assertIn("来不及", cset.judge(lv, {**good, "timing": [[50, 60, None]] * 29})["why_not"][0])
        self.assertFalse(re.search(r"\blevel\s*(==|in|not in)\s*[({\[\d]", inspect.getsource(cset)))

    def test_selection_seeds_are_locked(self):
        """No approval, and none that is uncommitted, of another rule or undated opens them. The one in the repository is for these seeds alone."""
        real, none = cset.check_approved, s5.ROOT / "experiments" / "stage05" / "there_is_none.json"
        with self.assertRaisesRegex(RuntimeError, "locked"):
            real(none)
        first = cset.APPROVAL.with_name("selection_approved.json")                        # that of the first choice opens nothing any more
        with self.assertRaisesRegex(RuntimeError, "not an approval"):
            real(first)
        with mock.patch.object(cset, "check_approved", lambda: real(none)), mock.patch.object(cset, "run_all", side_effect=AssertionError("played")), contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit):
            cset.main(["--teachers", "/nonexistent", "--out", str(cset.LIST)])
        self.assertIn("locked", err.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            root, f = Path(tmp), Path(tmp) / "ok.json"
            self._git(root, "init", "-q")
            good = {"rule": cset.RULE, "seed0": cset.SET_SEED0, "pairs": cset.SET_PAIRS, "approved": "2027-01-01"}
            f.write_text(json.dumps(good))
            with self.assertRaisesRegex(RuntimeError, "not committed"):
                cset.check_approved(f, root)
            self._commit(root)
            self.assertEqual(cset.check_approved(f, root), good)
            for bad in (dict(rule="conflict-set-v1"), dict(seed0=1), dict(pairs=64), dict(approved="")):
                f.write_text(json.dumps({**good, **bad}))
                self._commit(root)
                with self.assertRaisesRegex(RuntimeError, "not an approval"):
                    cset.check_approved(f, root)

    def test_selection_seeds_open_once_in_two_steps(self):
        """First the list, without a family with a channel; these play when the list is committed and pushed, and cannot change it. Another
        --out, a deleted output or a run that was cut short opens neither step again."""
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as away, tempfile.TemporaryDirectory() as far:
            root, t = Path(tmp), Path(away)
            rec, rec2, out = root / "opened.json", root / "opened2.json", root / "a.json"
            for lv in dp.TRAIN_LEVELS:
                for f in (s5.VIEW, *s5.FAMILIES):
                    w = cset.weights_file(t, f, lv)
                    w.parent.mkdir(parents=True, exist_ok=True)
                    w.write_bytes(b"w")
            self._first_round(root, {f"{f}/level_{lv:02d}.pt": "old" if lv == 15 and f != s5.VIEW else cset.sha256(w) for lv in dp.TRAIN_LEVELS for f in (s5.VIEW, *s5.FAMILIES)})
            self._git(Path(far), "init", "-q", "--bare")
            self._git(root, "init", "-q", "-b", "work")
            self._git(root, "remote", "add", "origin", far)
            (root / "code.py").write_text("1")
            self._commit(root)
            real, played, stop, missing = s5b.open_once, [], [True], [4]

            async def run_all(levels, _t, _p, _j, families, seed0):
                self.assertEqual((levels, seed0, sr.guard(seed0 + 127)), ([15], 1_600_000_000, seed0 + 127))        # nothing else, and open only now
                self.assertTrue((rec2 if set(families) & set(s5.COMM) else rec).exists())          # written down before the first game
                played.append(families)
                if stop[0]:
                    raise KeyboardInterrupt
                wins = {s5.VIEW: (1.0, 1.0), "oracle_comm": (1.0, 0.5), "oracle_comm_gru": (1.0, 1.0)}       # level 30 has no pair to search
                return {lv: {**{f: (0.0, 0.0) if lv == 30 and f == s5.VIEW else wins.get(f, (0.5, 0.5)) for f in families}, "timing": [[50, 20, None]] * 29} for lv in levels}

            def go(*more, out=out):
                with mock.patch.object(cset, "OPENED", rec), mock.patch.object(cset, "CHANNEL_OPENED", rec2), mock.patch.object(cset, "run_all", run_all), \
                        mock.patch.object(cset, "LIST", root / "a.json"), \
                        mock.patch.object(cset, "check_approved"), mock.patch.object(cset, "unsearched", lambda: missing), \
                        mock.patch.object(cset.sb, "check_trained_alike"), mock.patch.object(s5, "ROOT", root), \
                        mock.patch.object(cset.sb, "open_once", lambda r, same, resume: real(r, same, resume, root)), \
                        contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(io.StringIO()) as err:
                    check, push = cset.check_list, cset.pushed
                    with mock.patch.object(cset, "check_list", lambda f, w: check(f, w, root)), mock.patch.object(cset, "pushed", lambda f, _r: push(f, root)):
                        try:
                            return cset.main(["--teachers", str(t), "--out", str(out), *more]), said.getvalue()
                        except SystemExit:
                            return None, err.getvalue()
            self.assertIn("[4] have not been searched for a swap", go()[1])
            self.assertFalse(rec.exists())
            missing.clear()
            self.assertIsNone(go("--channel")[0])          # there is no list yet
            with self.assertRaises(KeyboardInterrupt):
                go()
            stop[0] = False
            self.assertIn("opened at", go()[1])
            self.assertIn("list of the second round", go(out=root / "b.json")[1])
            with self.assertRaisesRegex(RuntimeError, "played once"):
                sr.guard(1_600_000_000)                    # closed again after the run that was cut short
            for w, why in ((cset.weights_file(t, s5.VIEW, 1), "nothing else"), (cset.weights_file(t, "oracle_comm", 15), "differ from commit")):
                w.write_bytes(b"other")
                self.assertIn(why, go("--resume")[1])
                w.write_bytes(b"w")
            self.assertEqual(len(played), 1)
            self.assertEqual(go("--resume")[0], 0)
            self.assertEqual(played, [(s5.VIEW, "no_comm_mlp", "no_comm_gru")] * 2)
            d, text = json.loads(rec.read_text()), out.read_text()
            self.assertEqual((d["out_sha256"], len(d["resumed"])), (cset.sha256(out), 1))
            self.assertFalse(set(s5.COMM) & set(re.findall(r"\w+", text.split('"weights_sha256"')[0])))

            self.assertIn("not committed", go("--channel")[1])
            self._commit(root)
            self.assertIn("has not been pushed", go("--channel")[1])
            self._git(root, "push", "-q", "origin", "work")
            stop[0] = True
            with self.assertRaises(KeyboardInterrupt):
                go("--channel")
            stop[0] = False
            self.assertIn("opened at", go("--channel")[1])
            code, said = go("--channel", "--resume")
            self.assertEqual((code, played[2:]), (0, [s5.COMM] * 2))
            self.assertIn("oracle_comm_gru", said)
            self.assertNotRegex(said, r"\d\.\d")           # families, no win rates
            self.assertEqual(out.read_text(), text)
            self._commit(root)
            with mock.patch.object(cset, "OPENED", s5.ROOT / "opened.json"), mock.patch.object(cset, "CHANNEL_OPENED", s5.ROOT / "opened2.json"):
                got = cset.check_frozen(out, t, root)["channel_family"]["mech2"]
                self.assertEqual({lv for lv, r in got.items() if r["family"] == "oracle_comm_gru"}, {"15"})       # the others as in the first round
            out.unlink()
            self.assertIn("opened at", go()[1])
            self.assertIsNone(go("--channel", "--resume")[0])
            self.assertEqual(len(played), 4)

    def test_families_trained_with_other_options_are_not_fair(self):
        for key, other in (("mix", [["none", 1.0]]), ("distill", [1, 1]), ("b_practice", {"file": "x", "starts": 3}), ("backplay", False)):
            level = self._make_bench_level(15)
            self.assertTrue(s5b.verify_family_fairness([level])["fair"])
            level["families"]["no_comm_gru"][key] = other
            got = s5b.verify_family_fairness([level])
            self.assertFalse(got["fair"])
            self.assertIn(key, got["issues"][0])

    def test_seeds_stay_closed_for_families_trained_with_other_options(self):
        same = {"mix": [["none", 1.0]], "distill": [18, 10000], "b_practice": None, "backplay": True, "seed": 0, "max_steps": 800000}
        meta = {f: dict(same) for f in s5.FAMILIES}
        load = lambda path, device: mock.Mock(metadata=meta[Path(path).parent.name])  # noqa: E731
        with mock.patch.object(s5.tt.TeacherPolicy, "from_checkpoint", side_effect=load):
            s5b.check_trained_alike(Path("t"), [15, 17])
            for key in same:
                meta["no_comm_gru"] = {**same, key: "other"}
                with self.assertRaisesRegex(RuntimeError, f"unequal {key}"):
                    s5b.check_trained_alike(Path("t"), [15])

    def test_the_frozen_list_needs_the_record_of_its_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, f, _ = self._frozen_repo(tmp)
            self._commit(root)
            cset.check_frozen(f, root / "t", root)
            for other in (dict(finished=None), dict(out_sha256="0")):
                self._record(root, f, **other)
                self._commit(root)
                with self.assertRaisesRegex(RuntimeError, "committed record"):
                    cset.check_frozen(f, root / "t", root)

    def test_every_level_with_one_operator_is_searched_for_a_swap_first(self):
        units = json.loads(cset.SWAP_FILE.read_text())["units"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cset, "SWAP_FILE", Path(tmp) / "s.json"):
            cset.SWAP_FILE.write_text(json.dumps({"units": {}}))
            self.assertEqual(cset.unsearched(), [4, 8, 9, 15, 16, 17, 21, 23, 27, 28, 30, 31])       # not those with both or an unclear one
            cset.SWAP_FILE.write_text(json.dumps({"units": {**{k: {g: {"found": 0} for g in map(str, range(9))} for k in ("4", "8", "16", "30")}, **units}}))
            self.assertEqual(cset.unsearched(), [])

    def test_the_channel_families_belong_to_the_frozen_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, f, d = self._frozen_repo(tmp)
            self._commit(root)
            lv = d["levels"]["mech2"]
            self.assertEqual(cset.check_frozen(f, root / "t", root)["channel_family"]["mech2"]["15"]["family"], "oracle_comm")
            wins = {"oracle_comm": 0.9, "oracle_comm_gru": 0.8}
            for other, why in ((dict(list_sha256="0"), "was not made after"), (dict(complete=False), "was not made after"),
                               (dict(channel_family={"mech2": {"15": {"family": "oracle_comm", "wins": wins}}}), "exactly the candidate levels"),
                               (dict(channel_family={"mech2": {x: {"family": "oracle_comm_gru", "wins": wins} for x in lv}}), "another family")):
                self._channel(root, f, lv, **other)
                self._commit(root)
                with self.assertRaisesRegex(RuntimeError, why):
                    cset.check_frozen(f, root / "t", root)
            self._channel(root, f, lv)
            self._record(root, cset.channel_file(f), cset.CHANNEL_OPENED, finished=None)
            self._commit(root)
            with self.assertRaisesRegex(RuntimeError, "committed record"):
                cset.check_frozen(f, root / "t", root)

    def test_teachers_that_lose_undisturbed_games_are_named_and_listed_apart(self):
        levels, ids = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS], cset.candidates()[:5]
        rep = s5b.summarise(levels, conflict_set=self._conflict_set(ids))
        self.assertEqual((rep["not_for_production"], rep["real_conflict"]["mech2"]["qualified"]["levels"]), ({}, ids))
        weak = next(L for L in levels if L["level"] == ids[0])
        weak["families"]["oracle_comm_gru"]["episodes"]["none"][0]["win"] = False                  # 7 of 8
        cut = json.loads(json.dumps(weak["families"]["oracle_comm_gru"]))                         # a replay with the messages cut is no teacher
        for e in cut["episodes"]["none"]:
            e["win"] = False
        weak["families"]["oracle_comm_gru cut"] = cut
        rep = s5b.summarise(levels, conflict_set=self._conflict_set(ids))
        r = rep["real_conflict"]["mech2"]
        self.assertEqual(rep["not_for_production"], {ids[0]: {"oracle_comm_gru": 0.875}})
        self.assertEqual((r["levels"], r["result"], r["qualified"]["levels"]), (ids, "PASS", ids[1:]))      # the verdict counts every level
        self.assertIn("oracle_comm_gru 0.875", s5b.markdown(rep))

    def test_the_choice_says_how_many_pairs_it_compared(self):
        got = cset.choose_level((1.0, 1.0), (0.5, 0.5), (0.5, 0.5), "fb", {"found": 0, "pairs": 6}, [[50, 60, None]] * 30)
        self.assertEqual(got["in_time_pairs"], 30)
        self.assertIn("of 30 pairs", got["why_not"][0])

    def test_seeds_of_the_choice_are_unused_elsewhere(self):
        lo, hi = cset.SET_SEED0, cset.SET_SEED0 + cset.SET_PAIRS
        self.assertEqual(lo, 1_600_000_000)
        self.assertGreater(lo, 2**30)
        self.assertGreater(lo, max(sr.SPENT) + cset.SET_PAIRS)
        self.assertLess(hi, s5b.TEST_SEED0)

    @staticmethod
    def _git(root, *a):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)

    def _first_round(self, root, weights):
        """Stand-ins for the files of the first round in `root`; level 15 had another row, and its four families other weights."""
        played = lambda lv: {"view": (1.0, 0.95), "no_comm_mlp": (0.5, 0.5), "no_comm_gru": (0.9, 0.4 if lv in (17, 21, 23, 27, 31) else 0.9), "timing": [[50, 20, None]] * 29}  # noqa: E731
        folder, wins = root / sr.FOLDER, {"oracle_comm": 0.9, "oracle_comm_gru": 0.8}
        folder.mkdir(parents=True, exist_ok=True)
        (folder / sr.FIRST_LIST).write_text(json.dumps({"levels": {"mech2": {str(lv): cset.judge(lv, played(lv)) for lv in cset.candidates()}}, "weights_sha256": weights}))
        (folder / sr.FIRST_CHANNEL).write_text(json.dumps({"channel_family": {"mech2": {str(lv): {"family": "oracle_comm", "wins": wins} for lv in cset.candidates()}}}))
        p = mock.patch.object(sr, "FIRST_FILES", {n: cset.sha256(folder / n) for n in (sr.FIRST_LIST, sr.FIRST_CHANNEL)})
        p.start()
        self.addCleanup(p.stop)

    def _frozen_repo(self, tmp):
        """A repository with a complete, committed conflict_set.json; returns (root, file, content)."""
        root, sums = Path(tmp), {}
        for lv in dp.TRAIN_LEVELS:
            for f in (s5.VIEW, *s5.FAMILIES):
                w = root / "t" / f / f"level_{lv:02d}.pt"
                w.parent.mkdir(parents=True, exist_ok=True)
                w.write_bytes(f"{f}{lv}".encode())
                sums[f"{f}/{w.name}"] = cset.sha256(w)
        played = lambda lv: {"view": (1.0, 0.95), "no_comm_mlp": (0.5, 0.5), "no_comm_gru": (0.9, 0.4 if lv in (15, 17, 21, 23, 27, 31) else 0.9), "timing": [[50, 20, None]] * 29}  # noqa: E731
        levels = {"mech2": {str(lv): cset.judge(lv, played(lv)) for lv in cset.candidates()}}
        d = {"rule": cset.RULE, "view_min": 0.9, "no_comm_max": 0.7, "in_time_min": 0.9, "min_comparable": 29, "min_levels": 4, "seed0": cset.SET_SEED0, "pairs": cset.SET_PAIRS,
             "scenario_rule": s5.SCENARIO_RULE, "swap_search": json.loads(cset.SWAP_FILE.read_text())["version"], "complete": True,
             "chosen": {"mech2": [int(lv) for lv, r in levels["mech2"].items() if r["in_set"]]}, "levels": levels,
             "weights_sha256": sums, "rejudged": [15]}
        self._first_round(root, {k: "old" if k.endswith("_15.pt") and "view" not in k else h for k, h in sums.items()})
        d["first_list_sha256"] = sr.FIRST_FILES[sr.FIRST_LIST]
        f = root / "conflict_set.json"
        f.write_text(json.dumps(d))
        self._record(root, f)
        self._channel(root, f, levels["mech2"])
        self._git(root, "init", "-q")
        return root, f, d

    def _channel(self, root, f, levels, **other):
        """The file of the second step for the list as it is now, with its record."""
        g = cset.channel_file(f)
        g.write_text(json.dumps({"rule": cset.RULE, "seed0": cset.SET_SEED0, "pairs": cset.SET_PAIRS, "complete": True, "list_sha256": cset.sha256(f),
                                 "channel_family": {"mech2": {lv: {"family": "oracle_comm", "wins": {"oracle_comm": 0.9, "oracle_comm_gru": 0.8}} for lv in levels}},
                                 **other}))
        self._record(root, g, cset.CHANNEL_OPENED)

    @staticmethod
    def _record(root, f, record=cset.OPENED, **other):
        r = root / record.relative_to(s5.ROOT)
        r.parent.mkdir(parents=True, exist_ok=True)
        r.write_text(json.dumps({"finished": "now", "out_sha256": cset.sha256(f), **other}))

    def _commit(self, root):
        self._git(root, "add", "-A")
        self._git(root, "commit", "-q", "--no-gpg-sign", "-m", "x")

    def test_test_seeds_stay_closed_without_the_committed_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, f, good = self._frozen_repo(tmp)
            check = lambda: cset.check_frozen(f, root / "t", root=root)  # noqa: E731
            with self.assertRaisesRegex(RuntimeError, "not committed"):
                check()
            self._commit(root)
            self.assertEqual({k: v for k, v in check().items() if k != "channel_family"}, json.loads(json.dumps(good)))
            w = root / "t" / "view" / "level_01.pt"
            old = w.read_bytes()
            w.write_bytes(b"other weights")
            with self.assertRaisesRegex(RuntimeError, "weights differ"):
                check()
            w.write_bytes(old)
            f.write_text(json.dumps(good) + " ")
            with self.assertRaisesRegex(RuntimeError, "not committed"):   # changed after the commit
                check()

    def test_frozen_list_has_to_follow_from_its_own_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, f, good = self._frozen_repo(tmp)
            self._commit(root)

            def broken(change, why):
                d = json.loads(json.dumps(good))
                change(d)
                f.write_text(json.dumps(d))
                self._commit(root)
                with self.assertRaisesRegex(RuntimeError, why):
                    cset.check_frozen(f, root / "t", root=root)

            self.assertEqual(good["chosen"]["mech2"], [15, 17, 21, 23, 27, 31])
            broken(lambda d: d["chosen"]["mech2"].pop(), "the list does not follow")
            broken(lambda d: d["chosen"]["mech2"].append(9), "the list does not follow")
            broken(lambda d: d["levels"]["mech2"]["15"].update(in_set=False), "does not follow from its numbers")
            broken(lambda d: d["levels"]["mech2"]["15"].update(view=[0.5, 1.0]), "does not follow from its numbers")
            broken(lambda d: d["levels"]["mech2"]["15"].update(timing=[[50, 60, None]] * 29), "does not follow from its numbers")
            broken(lambda d: d["levels"]["mech2"]["28"].update(swap={"found": 0, "pairs": 6}), "does not follow from its numbers")
            broken(lambda d: d["levels"]["mech2"].pop("15"), "exactly the candidate levels")
            broken(lambda d: d["levels"].update(mech1={}), "exactly the candidate levels")
            broken(lambda d: d.update(channel_family={}), "exactly the candidate levels")
            broken(lambda d: d.update(scenario_rule="other"), "other lists of groups")
            broken(lambda d: d.update(rule="conflict-set-v1"), "registered rule")
            broken(lambda d: d.update(in_time_min=0.5), "thresholds")

            def unsearched(d):                             # level 30 passes the rest and there was no pair to search for a swap
                d["levels"]["mech2"]["30"] = cset.judge(30, {"view": (1.0, 1.0), "no_comm_mlp": (0.5, 0.5), "no_comm_gru": (0.5, 0.5), "timing": [[50, 20, None]] * 29})
            broken(unsearched, "search for a swap")
            broken(lambda d: d.update(no_comm_max=0.8), "thresholds")
            broken(lambda d: d.update(min_levels=3), "thresholds")
            broken(lambda d: d.update(complete=False), "registered rule")

            def few(d):                                    # an honest list of three levels: no second step, no final test
                for lv in ("15", "17", "21"):
                    r = d["levels"]["mech2"][lv]
                    d["levels"]["mech2"][lv] = cset.judge(int(lv), {"view": (0.5, 0.5), **r["branches"], "timing": r["timing"]})
                d["chosen"]["mech2"] = [23, 27, 31]
            broken(few, "INSUFFICIENT_SCENARIOS")
            broken(lambda d: d["weights_sha256"].pop("view/level_01.pt"), "weights of every run")
            broken(lambda d: d.update(rejudged=[15, 17]), "follows the first one")
            broken(lambda d: d.pop("first_list_sha256"), "follows the first one")

            def other(d):                                  # an honest row of a level that was not to be played again
                r = d["levels"]["mech2"]["17"]
                d["levels"]["mech2"]["17"] = cset.judge(17, {"view": (1.0, 1.0), **r["branches"], "timing": r["timing"]})
            broken(other, "not as in the first list")

    def test_final_test_seeds_open_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, f, _ = self._frozen_repo(tmp)
            rec = root / "opened.json"
            go = lambda resume=False: s5b.open_test_seeds(f, resume, record=rec, root=root)  # noqa: E731
            self._commit(root)
            (root / "code.py").write_text("1")
            with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                go()
            self._commit(root)
            with self.assertRaisesRegex(RuntimeError, "nothing to resume"):
                go(True)
            first = go()
            self.assertEqual((first["pairs"], first["conflict_set_sha256"], first["resumed"]), (128, cset.sha256(f), []))
            with self.assertRaisesRegex(RuntimeError, "opened at"):
                go()
            self._commit(root)                             # the record itself may be committed and pushed meanwhile
            self.assertEqual(len(go(True)["resumed"]), 1)
            (root / "code.py").write_text("2")
            with self.assertRaisesRegex(RuntimeError, "differ from commit"):
                go(True)
            (root / "code.py").write_text("1")
            rec.write_text(json.dumps(dict(json.loads(rec.read_text()), finished="now")))
            with self.assertRaisesRegex(RuntimeError, "finished"):
                go(True)
            self._commit(root)
            rec.unlink()
            with self.assertRaisesRegex(RuntimeError, "is gone"):
                go()

    def test_the_final_test_has_an_approval_of_its_own(self):
        with self.assertRaisesRegex(RuntimeError, "locked"):
            s5b.check_test_approved(s5.ROOT / "there_is_none.json")
        with self.assertRaisesRegex(RuntimeError, "not an approval"):
            s5b.check_test_approved(cset.APPROVAL.with_name("selection_approved.json"))   # that of the choice of levels
        with self.assertRaisesRegex(RuntimeError, "not an approval"):
            s5b.check_test_approved(s5b.TEST_APPROVAL.with_name("final_test_approved.json"))      # that of the first final test

    def test_the_games_of_the_final_test_outlive_a_broken_report(self):
        """They are on the disk before the summary is made; a report made from them later plays nothing and names its commit."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec, out, f = root / "opened.json", root / "out", root / "set.json"
            f.write_text("{}")
            cset.channel_file(f).write_text("{}")
            (root / "tools").mkdir()
            (root / "tools" / "code.py").write_text("wrong")
            self._git(root, "init", "-q")
            self._commit(root)
            games = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
            played, real, real_open = [], s5b.summarise, s5b.open_test_seeds
            real_games = s5b.games_played

            async def run_all(*_a, **_k):
                played.append(1)
                return games

            def go(*more, summarise=real):
                with mock.patch.object(sys, "argv", ["stage05_bench.py", "--teachers", str(root), "--out", str(out), "--conflict-set", str(f), *more]), \
                        mock.patch.object(s5b, "OPENED", rec), mock.patch.object(s5b, "run_all", run_all), mock.patch.object(s5b, "summarise", summarise), \
                        mock.patch.object(s5b, "check_test_approved"), mock.patch.object(s5b, "check_trained_alike"), \
                        mock.patch.object(s5b, "open_test_seeds", lambda c, r: real_open(c, r, rec, root)), \
                        mock.patch.object(s5b, "games_played", lambda c, e: real_games(c, e, rec, root)), \
                        mock.patch.object(cset, "check_frozen", lambda *_: self._conflict_set(cset.candidates()[:4])), \
                        mock.patch.object(Path, "exists", lambda p, real=Path.exists: p.suffix == ".pt" or real(p)), \
                        contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(io.StringIO()) as err:
                    try:
                        return s5b.main(), said.getvalue()
                    except SystemExit:
                        return None, err.getvalue()
            self.assertIsNone(go("--report")[0])           # nothing is played yet
            self.assertFalse(rec.exists())
            with self.assertRaises(ZeroDivisionError):
                go(summarise=lambda *_a, **_k: 1 / 0)
            d = json.loads(rec.read_text())
            self.assertTrue(d["played"] and not d["finished"] and not (out / "oracle_delta_2.md").exists())
            self.assertEqual(d["episodes_sha256"], cset.sha256(out / "episodes_2.json"))
            self.assertIn("--report", go("--resume")[1])
            (root / "tools" / "code.py").write_text("mended")
            self.assertIn("uncommitted", go("--report")[1])
            self._commit(root)
            code, text = go("--report")
            self.assertEqual((code, len(played)), (0, 1))
            self.assertIn("Report made again from the same games", text)
            d = json.loads(rec.read_text())
            self.assertTrue(d["finished"] and d["reports"][0]["commit"] != d["commit"])
            want = json.loads(json.dumps(dict(real(games, conflict_set=self._conflict_set(cset.candidates()[:4])))))
            got = json.loads((out / "oracle_delta_2.json").read_text())
            self.assertEqual({k: got[k] for k in want}, want)
            cset.channel_file(f).write_text("{ }")
            self.assertIn("frozen set is not", go("--report")[1])
            self.assertIn("## Both final tests", text)     # the first one stays in sight
            self.assertIn("FAIL, +0.252 [-0.128, +0.467]", text)
            self.assertEqual((got["first_test"]["mech2"]["result"], got["first_test"]["seed0"]), ("FAIL", 1_500_000_000))
            self.assertFalse((out / "episodes.json").exists() or (out / "oracle_delta.json").exists())
            (out / "episodes_2.json").write_text("[]")
            self.assertIn("does not hold the games", go("--report")[1])
            self.assertIsNone(go()[0])
            self.assertEqual(len(played), 1)

    def test_a_level_trained_anew_that_falls_out_of_the_list_is_named_first(self):
        """Fixed before any new result of level 15: the first paragraph says that the result is without it, its numbers stand there, and the gates do
        not change. In the list, nothing of this is said."""
        levels = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
        for f in s5.COMM:                                  # level 15 is lost by the families with a channel
            for e in next(L for L in levels if L["level"] == 15)["families"][f]["episodes"]["mech2"]:
                e["win"] = False
        four = self._conflict_set([17, 21, 27, 31])
        four["levels"]["mech2"]["15"] = {"strong_no_comm": "no_comm_gru", "why_not": ["no_comm_gru manages without a channel (0.900 > 0.7)"]}
        four["channel_family"]["mech2"]["15"] = {"family": "oracle_comm"}
        opened = lambda: {"opened": "now", "commit": "0" * 40, "pairs": 128, "seed0": s5b.TEST_SEED0, "resumed": []}  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(s5b, "OPENED", Path(tmp) / "opened.json"), contextlib.redirect_stdout(io.StringIO()):
            s5b.write_report(Path(tmp), levels, four, s5b.TEST_SEED0, opened())
            d, text = json.loads((Path(tmp) / "oracle_delta_2.json").read_text()), (Path(tmp) / "oracle_delta_2.md").read_text()
            self.assertEqual((d["real_conflict"]["mech2"]["result"], d["real_conflict"]["mech2"]["levels"]), ("PASS", [17, 21, 27, 31]))
            self.assertEqual(d["gates"], json.loads(json.dumps(s5b.summarise(levels, conflict_set=four)["gates"])))
            first = text.split("\n\n")[1]
            for part in ("名单只剩 4 关，通过不含 L15", "不能说明通信在 L15 有用", "manages without a channel"):
                self.assertIn(part, first)
            gone = d["left_out"]
            self.assertEqual((gone["with_them"]["levels"], gone["with_them"]["per_level"]["15"]["delta"]), ([15, 17, 21, 27, 31], -0.5))
            self.assertEqual(gone["with_them"]["result"], "FAIL")
            self.assertEqual(gone["wins"]["15"]["no_comm_gru"], {"A": 1.0, "B": 0.0})
            self.assertIn("| 15 | 0.000 / 0.000 | ", text)
            self.assertIn("如果把 L15 也算进去：FAIL", text)
            s5b.write_report(Path(tmp), levels, self._conflict_set([15, 17, 21, 27, 31]), s5b.TEST_SEED0, opened())
            self.assertIsNone(json.loads((Path(tmp) / "oracle_delta_2.json").read_text())["left_out"])
            self.assertNotIn("名单只剩", (Path(tmp) / "oracle_delta_2.md").read_text())

    def test_the_second_report_goes_level_by_level_right_behind_the_result(self):
        """Fixed before any new result of level 15: every level with its sign, where a pass comes from, and what was known before."""
        ids, first = [15, 17, 21, 27, 31], s5b.first_test()
        opened = {"opened": "now", "commit": "0" * 40, "pairs": 128, "seed0": s5b.TEST_SEED0, "resumed": []}

        def text(lost):
            levels = [self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS]
            for L in levels:
                for f in s5.COMM if L["level"] in lost else ():
                    won = sum(e["win"] for e in L["families"]["no_comm_mlp"]["episodes"]["mech2"])
                    for k, e in enumerate(L["families"][f]["episodes"]["mech2"]):
                        e["win"] = k < won                 # as often as without a channel: delta J 0
            rep = {**s5b.summarise(levels, conflict_set=self._conflict_set(ids)), "opened": opened, "first_test": first}
            return rep["real_conflict"]["mech2"], s5b.markdown(rep)

        known = "重测之前已经知道另外几关第一次正式测试的 ΔJ（L17 +0.449，L21 +0.449，L27 +0.488，L31 +0.371）；L15 是看过第一次结果之后单独重训的。"
        r, all_won = text([])
        self.assertEqual(r["result"], "PASS")
        self.assertIn("L15 +0.500（> 0）；L17 +0.500（> 0）", all_won)
        self.assertNotIn("没有显示通信有用", all_won)
        r, lost = text([15])
        self.assertEqual((r["result"], r["per_level"][15]["delta"]), ("PASS", 0.0))
        self.assertIn("L15 +0.000（不大于 0）", lost)
        self.assertIn("**通过来自另外 4 关（L17、L21、L27、L31），L15 没有显示通信有用。**", lost)
        r, failed = text([15, 17, 21])
        self.assertEqual(r["result"], "FAIL")
        self.assertIn("**L15 没有显示通信有用。**", failed)
        self.assertNotIn("通过来自", failed)
        for t in (all_won, lost, failed):
            self.assertIn(known, t)
            self.assertTrue(t.index("| mech2 | 5: ") < t.index("逐关 ΔJ（判定") < t.index("| level | with channel"))      # nothing but that row before it
            self.assertTrue(t.split("| mech2 | 5: ")[1].split("\n")[2].startswith("**逐关 ΔJ"))

    def test_final_test_size_is_fixed(self):
        self.assertEqual(s5b.TEST_PAIRS, 128)
        for argv, why in ((["--pairs", "64"], "128 pairs"), (["--pairs", "256"], "128 pairs"), (["--levels", "1"], "all levels together"),
                          (["--design", "x"], "budgets from the weights")):
            with mock.patch.object(sys, "argv", ["stage05_bench.py", "--out", "/nonexistent", *argv]), \
                    mock.patch.object(s5b, "run_all", side_effect=AssertionError("played")), \
                    contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as e:
                s5b.main()
            self.assertEqual(e.exception.code, 2)
            self.assertIn(why, err.getvalue())

    def test_view_is_chosen_by_its_weakest_branch(self):
        game = lambda steps, tau=0, theta="A", won=True: {"win": won, "outcome": "success" if won else "timeout", "steps": steps, "tau": tau, "theta": theta}  # noqa: E731
        rows = {"none": [game(150)] * 4, "mech1": [game(170), game(180), game(250, 80), game(290, 80)],
                "open": [game(200), game(200), game(200, theta="B"), game(200, theta="B", won=False)]}
        got = s5.view_branches(rows, 1, 350, 227)          # its own P90 is 150, so 175 active steps count
        self.assertEqual(got, {"none": 1.0, "mech1_0": 0.5, "mech1_80": 0.5, "open_A": 1.0, "open_B": 0.5})
        self.assertEqual(set(s5.view_branches(rows, 9, 350, 227)), {"none", "open_A", "open_B"})       # no temporal conflict
        self.assertEqual(set(s5.view_branches(rows, 3, 350, 227)), {"none"})
        c = lambda steps, **k: {"steps": steps, "temp": 0.0, "confirm": k}  # noqa: E731
        one_sided, even, later = c(1, none=1.0, open_A=1.0, open_B=0.1), c(2, none=0.8, open_A=0.7, open_B=0.7), c(3, none=0.9, open_A=0.7, open_B=0.7)
        self.assertIs(s5.pick_view([one_sided, even]), even)
        self.assertIs(s5.pick_view([later, even]), later)

    def test_view_trains_with_either_character_held_back(self):
        for lv in (1, 4):                                  # the default role of L4 is always Fireboy
            rng = np.random.default_rng(0)
            got = [s5.view_delay_scenario(lv, k, rng)[1] for k in range(300)]
            taus = [(c.private_delay_fb, c.private_delay_wg) for c in got]
            self.assertTrue(all(min(t) == 0 and max(t) in s5.VIEW_DELAYS for t in taus))
            self.assertGreater(min(sum(t[0] > 0 for t in taus), sum(t[1] > 0 for t in taus)), 100)
            self.assertAlmostEqual(np.mean([max(t) == 80 for t in taus]), 0.5, delta=0.1)

    def test_training_games_leave_time_to_wait_for_a_partner(self):
        (_, c0), (_, c80) = s5.paired_scenario(4, "mech1", 0, delayed_role="fb")
        self.assertEqual((s5.stall_steps(None), s5.stall_steps(c0), s5.stall_steps(c80)), (80, 80, 160))
        for k in range(50):
            ep = {}
            s5.pause_for_partner(ep, c80, [(18, None, 5, True, None)], np.random.default_rng(k))
            who, first, n = ep["pause"]
            self.assertEqual(who, 1)                       # the one that is free to move
            self.assertTrue(0 <= first <= 18 and n >= 85)
        ep = {}
        s5.pause_for_partner(ep, c0, [(18, None, 5, True, None)], np.random.default_rng(0))
        self.assertEqual(ep, {})

    def test_view_takes_the_best_of_its_seeds_and_lists_all(self):
        self.assertAlmostEqual(sum(p for _, p in s5.VIEW_MIX), 1.0)
        weakest, trained = {0: 0.05, 1: 0.7, 2: 0.6}, []

        async def fake(level, family, out, *, seed, **kw):
            trained.append(seed)
            f = out / family / f"level_{level:02d}"
            f.parent.mkdir(parents=True, exist_ok=True)
            for ext in (".pt", ".raw.pt", ".last.pt", ".episodes.json.gz"):
                Path(str(f) + ext).write_text(f"weights {seed}")
            chosen = {"steps": 5, "temp": 0.0, "win": {}, "confirm": {"none": 0.99, "open_B": weakest[seed]}}
            Path(str(f) + ".json").write_text(json.dumps({"chosen": chosen, "budget_calibration": {}, "candidates": []}))
            return {"seed": seed}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(s5, "train_view", fake):
            run = lambda: asyncio.run(s5.train_view_seeds(1, "view", Path(tmp), log=lambda *_: None))  # noqa: E731
            self.assertEqual(run(), {"seed": 1})
            self.assertEqual((Path(tmp) / "view" / "level_01.raw.pt").read_text(), "weights 1")
            d = json.loads((Path(tmp) / "view" / "level_01.json").read_text())
            self.assertEqual((d["chosen_seed"], [r["confirm"]["open_B"] for r in d["seeds"]]), (1, [0.05, 0.7, 0.6]))
            self.assertEqual(run(), {"seed": 1})
            self.assertEqual(trained, [0, 1, 2])           # finished seeds are not trained again
        ep, (_, c80) = {}, s5.paired_scenario(4, "mech1", 0, delayed_role="fb")
        starts = []
        for k in range(200):
            s5.pause_for_partner(ep, c80[1] if isinstance(c80, tuple) else c80, [(74, 5, None, True, 1)], np.random.default_rng(k), 0.5)
            starts.append(ep["pause"][1] == 0)
        self.assertAlmostEqual(np.mean(starts), 0.5, delta=0.12)

    def test_waiting_is_not_cut_in_the_games_of_both_training_paths(self):
        """The games that distillation and RL really ask for, replayed in the kernel with the free character standing still."""
        class Caught(Exception):
            pass

        async def asked(env, start):                       # the configurations of the first training batch
            got = []

            async def catch(weights, cfgs, **kw):
                got.extend(cfgs)
                raise Caught
            real, env.play = env.play, catch
            try:
                await start()
            except Caught:
                pass
            finally:
                env.play = real
            return got

        async def main():
            async with s5.LevelEnv(4, points=1) as env:
                with tempfile.TemporaryDirectory() as tmp:
                    raw = Path(tmp) / "view.pt"
                    torch.save(s5.Learner("view").state(), raw)
                    paths = {"distill": await asked(env, lambda: s5.distill(s5.Learner("no_comm_mlp"), env, raw, np.random.default_rng(0)))}

                    class Same:                            # train() opens an environment of its own; give it this one
                        def __init__(self, *a, **k): pass
                        async def __aenter__(self): return env
                        async def __aexit__(self, *a): return None
                        def __getattr__(self, k): return getattr(env, k)
                    for fam in ("no_comm_mlp", "view"):
                        with mock.patch.object(s5, "LevelEnv", Same):
                            paths[fam] = await asked(env, lambda: s5.train(4, fam, Path(tmp), max_steps=1e4, seed=0, batch=20_000, backplay=False,
                                                                          active_budget=183, t_nom=158.0, log=lambda *_: None))
                for name, cfgs in paths.items():
                    lag = lambda c: max(c["conflict"]["private_delay_fb"], c["conflict"]["private_delay_wg"]) if "conflict" in c else 0  # noqa: E731
                    held = [c for c in cfgs if lag(c) == 80 and "stall" in c]
                    free = [c for c in cfgs if lag(c) == 0 and "stall" in c]
                    self.assertTrue(held and free, name)
                    still = np.zeros((env.H, 2), int).tolist()
                    eps = await env.play(None, [dict(c, actions=still) for c in (held[0], free[0])], comm=False, protocol=None)
                    self.assertGreaterEqual(eps[0]["steps"], 160, name)
                    self.assertEqual(eps[1]["steps"], 81, name)
                # the longest pause on top of the delay: Fireboy sets out at 80, Watergirl only after her pause
                go = np.zeros((env.H, 2), int)
                go[:, 0], go[109:, 1] = 1, 2
                cc = s5.paired_scenario(4, "mech1", 0, delayed_role="fb")[1]
                ep = dict(cc[0], actions=go.tolist(), stall=s5.stall_steps(cc[1]), pause=[1, 0, 80 + 29])
                e = (await env.play(None, [ep], comm=False, protocol=None))[0]
                self.assertGreater(e["steps"], 160)
        asyncio.run(main())

    def test_view_is_evaluated_without_masks(self):
        seen = {}

        class Env:
            level, H = 1, 300
            shape = type("S", (), {"sync": []})()

            async def play(self, weights, cfgs, **kw):
                seen["cfgs"] = cfgs
                return [{"outcome": "success", "steps": 100, "states": np.zeros((1, 12)), "messages": [], "com": np.zeros((1, 2))} for _ in cfgs]

        for clear in (True, False):
            asyncio.run(s5.evaluate(Env(), s5.Learner("no_comm_mlp").actor, False, {"mech1": 2}, 0, 0.0, active_budget=200, t_nom=100.0, clear=clear))
            self.assertEqual({c["conflict"]["mask_remote_partner_signals"] for c in seen["cfgs"]}, {not clear})

    def test_nominal_floor_selection_parity_both_sides(self):
        # family_selection_score enforces lexicographic nominal floor >= 0.90 identically for any family
        s_pass = s5.family_selection_score({"none": 0.94, "mech1": 0.50, "mech2": 0.50})
        s_fail = s5.family_selection_score({"none": 0.38, "mech1": 0.95, "mech2": 0.95})
        self.assertGreater(s_pass, s_fail)
        self.assertGreaterEqual(s_pass, 1.0)
        self.assertLess(s_fail, 1.0)

        # better() in stage05_bench.py prefers none >= 0.90 identically on BOTH oracle and no-comm sides
        lvl = {
            "families": {
                "oracle_comm": {"selection": s_pass, "selection_win": {"none": 0.94, "mech1": 0.60, "mech2": 0.70}},
                "oracle_comm_gru": {"selection": s_fail, "selection_win": {"none": 0.38, "mech1": 0.95, "mech2": 0.95}},
                "no_comm_mlp": {"selection": s_fail, "selection_win": {"none": 0.75, "mech1": 0.95, "mech2": 0.95}},
                "no_comm_gru": {"selection": s_pass, "selection_win": {"none": 0.94, "mech1": 0.55, "mech2": 0.60}},
            }
        }
        self.assertEqual(s5b.better(lvl, s5.COMM), "oracle_comm")
        self.assertEqual(s5b.better(lvl, s5b.NO_COMM), "no_comm_gru")

        # When both candidates pass >= 0.90, higher mean wins on both sides
        lvl_both = {
            "families": {
                "oracle_comm": {"selection": 1.75, "selection_win": {"none": 0.94, "mech1": 0.60, "mech2": 0.70}},
                "oracle_comm_gru": {"selection": 1.88, "selection_win": {"none": 0.91, "mech1": 0.85, "mech2": 0.88}},
                "no_comm_mlp": {"selection": 1.80, "selection_win": {"none": 0.97, "mech1": 0.70, "mech2": 0.73}},
                "no_comm_gru": {"selection": 1.70, "selection_win": {"none": 0.94, "mech1": 0.58, "mech2": 0.58}},
            }
        }
        self.assertEqual(s5b.better(lvl_both, s5.COMM), "oracle_comm_gru")
        self.assertEqual(s5b.better(lvl_both, s5b.NO_COMM), "no_comm_mlp")

    def test_selection_counts_only_scenarios_that_apply(self):
        by = {lv: s5.selection_scenarios(lv) for lv in dp.TRAIN_LEVELS}
        self.assertEqual([lv for lv in by if by[lv] == ("none", "mech2")], [9, 16, 17, 28])
        self.assertEqual([lv for lv in by if by[lv] == ("none", "mech1")], [5])
        self.assertEqual([lv for lv in by if by[lv] == ("none",)], [3, 6, 12, 26])
        self.assertEqual(sum(len(v) == 3 for v in by.values()), 15)
        w = {"none": 1.0, "mech1": 0.0, "mech2": 0.8}
        self.assertAlmostEqual(s5.family_selection_score(w, 9), 1.9)
        self.assertAlmostEqual(s5.family_selection_score(w, 1), 1.6)
        for h_lv in cs.HOLDOUT_LEVELS:
            with self.assertRaises(ValueError):
                s5.selection_scenarios(h_lv)
        # the choice between the two families of a side follows the same rule
        fam = lambda **k: {"selection": 0.0, "selection_win": k}  # noqa: E731
        lvl = {"level": 9, "families": {"oracle_comm": fam(none=1.0, mech1=0.1, mech2=0.8),
                                        "oracle_comm_gru": fam(none=1.0, mech1=1.0, mech2=0.6)}}
        self.assertEqual(s5b.better(lvl, s5.COMM), "oracle_comm")

    def test_finalists_and_winner(self):
        c = lambda steps, temp, none, m2: {"steps": steps, "temp": temp, "win": {"none": none, "mech2": m2}}  # noqa: E731
        cands = [c(4000 + k, t, 0.97, 0.5) for k in range(4) for t in (0.0, 0.5)]
        end = c(800_000, 0.5, 0.75, 0.6)                   # unlucky on the small sample: below even the screening floor
        cands += [c(800_000, 0.0, 0.5, 0.5), end]
        fin = s5.pick_finalists(cands, 9, k=5)
        self.assertEqual(len(fin), 6)
        self.assertIs(fin[-1], end)                        # the last checkpoint always gets a second look
        self.assertEqual((fin[0]["steps"], fin[0]["temp"]), (4003, 0.0))
        for f in fin:
            f["confirm"] = {"none": 0.97, "mech2": 0.5}
        end["confirm"] = {"none": 0.98, "mech2": 0.94}
        self.assertIs(s5.pick_winner(fin, 9), end)
        end["confirm"] = {"none": 0.89, "mech2": 0.94}     # the floor holds on the large sample
        self.assertIsNot(s5.pick_winner(fin, 9), end)
        self.assertGreaterEqual(min(s5.CONFIRM_N.values()), 128)

    def test_final_test_seeds_are_unused_elsewhere(self):
        self.assertGreater(s5b.TEST_SEED0, 2**30)          # training samples actions with seeds below 2**30
        self.assertLess(s5b.TEST_SEED0 + 10_000, 2**31)    # the page reads seeds as int32
        used = [s5.EVAL_SEED0, s5.CONFIRM_SEED0, s5b.DEV_SEED0, s5.DESIGN_SEED0, s5a.WITNESS_SEED0]
        self.assertTrue(all(abs(s5b.TEST_SEED0 - u) > 1_000_000 for u in used))
        self.assertTrue(all(b - a >= 10_000 for a, b in zip(sorted(used), sorted(used)[1:])))

    def test_stage05_audit_structure_axioms_and_holdout_guard(self):
        # Holdout levels must be strictly refused
        for h_lv in cs.HOLDOUT_LEVELS:
            with self.assertRaises(ValueError):
                s5a.audit_level_structure(h_lv)
            with self.assertRaises(ValueError):
                s5a.audit_four_axioms_level(h_lv)

        struct = s5a.audit_all_structure()
        self.assertEqual(struct["counts"]["total"], 24)
        self.assertEqual(struct["counts"]["controls"], 4)
        self.assertEqual(struct["counts"]["cooperative"], 20)
        self.assertEqual(struct["counts"]["mech1_temporal_conflict"], 16)
        self.assertEqual(struct["counts"]["mech1_latch_only"], 4)
        self.assertEqual(struct["counts"]["mech2_spatial_conflict"], 19)
        self.assertEqual(struct["counts"]["mech2_no_fog_group"], 1)
        self.assertEqual(struct["holdout_touched"], [])

        # Confirm L5 is the single cooperative level with 0 fog-separated groups at R=6
        l5 = next(r for r in struct["levels"] if r["level"] == 5)
        self.assertEqual(l5["fog_separated_groups"], [])
        self.assertEqual(l5["mech2_flip_group"], [])
        self.assertFalse(l5["mech2_spatial_conflict"])

        # 4-Axiom check integrated with synthetic bench report
        bench_rep = s5b.summarise([self._make_bench_level(lv) for lv in dp.TRAIN_LEVELS], paired=True)
        ax = s5a.audit_four_axioms_all(bench_report=bench_rep)
        self.assertEqual(ax["holdout_touched"], [])
        self.assertEqual(ax["summary"]["mech1_structural_count"], 16)
        if hasattr(cs.ConflictConfig, "masks_remote_signals"):
            # Post-merge with kernel remote masking enabled: all 16 Mech I structural levels pass Axiom 1-4!
            self.assertEqual(ax["summary"]["mech1_axioms_123_pass"], 16)
            self.assertEqual(ax["summary"]["mech1_all_4_pass"], 16)
            # Turning remote masking OFF on L1 must fail offline Mech I Axiom 1 (proving perturbation tests masking!)
            c_a, c_b = cs.paired_conflict_configs(1, "mech1", delays=(0, 80), seed=0)
            c_a_open = s5.lift(c_a)
            c_b_open = s5.lift(c_b)
            recv = "wg" if c_a.delayed_role == "fb" else "fb"
            self.assertFalse(s5a._check_axiom1_receiver_obs_offline(1, c_a_open, c_b_open, recv))
        else:
            # Pre-merge (without kernel remote masking): offline Mech I Axiom 1 genuinely catches the remote leak!
            c_a, c_b = cs.paired_conflict_configs(1, "mech1", delays=(0, 80), seed=0)
            recv = "wg" if c_a.delayed_role == "fb" else "fb"
            self.assertFalse(s5a._check_axiom1_receiver_obs_offline(1, c_a, c_b, recv))
            # Enabling fog on both branches (same masking radius as kernel Mech I) restores Axiom 1 pass!
            import dataclasses
            self.assertTrue(
                s5a._check_axiom1_receiver_obs_offline(
                    1,
                    dataclasses.replace(c_a, fog_enabled=True),
                    dataclasses.replace(c_b, fog_enabled=True),
                    recv,
                )
            )
        self.assertEqual(ax["summary"]["mech2_structural_count"], 19)
        # All 19 Mech II levels pass local trigger Axiom 1 (min_dist > 192px); 18/19 also hide receiver at t=0 spawn (L24 g=3 spawns within 152px of both)
        self.assertEqual(ax["summary"]["mech2_trigger_ax1_pass"], 19)
        self.assertEqual(ax["summary"]["mech2_axioms_123_pass"], 18)
        self.assertEqual(ax["summary"]["mech2_all_4_pass"], 18)
        l24_ax = next(x for x in ax["levels"] if x["level"] == 24)
        self.assertTrue(l24_ax["mech2"]["trigger_obs_identical"])
        self.assertFalse(l24_ax["mech2"]["spawn_obs_identical"])
        md = s5a.format_audit_markdown(ax)
        self.assertIn("Structural assumptions, not measurements", md)

        # Deterministic SHA-256 helper
        arr = np.arange(20, dtype=np.float32).reshape(2, 10)
        h1 = s5a.compute_states_sha256(arr)
        h2 = s5a.compute_states_sha256(arr.copy())
        arr2 = arr.copy()
        arr2[0, 0] += 1e-4
        h3 = s5a.compute_states_sha256(arr2)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)


if __name__ == "__main__":
    unittest.main()
