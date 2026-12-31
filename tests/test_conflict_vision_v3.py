"""SEMA v3.1 Stage 4.1 & 4.2 unit tests:
  - Conflict scenarios (Mech I & Mech II), strict 8-holdout guard, 4 decision-conflict axioms, CCR
  - Uniform dual-scale foveated vision ([Global_t 448x320, Ego_t 256x256 1:1], concat 704x320, history=1 -> 4 images)
  - Compact single-line CoT anchor (zero airborne go:?), 6 comm primitives + L0-L3 tiered <msg> + TaskQueue
  - STRICT FAIRNESS REDLINE: SemaGrammar constrains ONLY generic c in [0,9], r in [0,7] & active #n (zero mech_validator)
  - Native CCG-10 2-branch token trie jump-ahead decoding & closed-form 10-way action probabilities (rla_decode.py)
  - Eval harness conditions (sema/no_comm/equal_compute_no_comm/sham_comm/frozen_rule/prompt_evolved) & terminal truncation
  - Section 4.2 coordinate readout linear probe (dual <image> tags vs 704x320 concat single image)
"""

from __future__ import annotations

import ast
import base64
import io
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party/GameScaling"))

import action_grammar as ag  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import eval_sema as ev  # noqa: E402
import probe_view_sensitivity as pvs  # noqa: E402
import sema_format as sf  # noqa: E402


# ------------------------------------------------------------------ 1. Conflict Scenarios & Holdout Guards

class TestConflictScenarios:
    def test_level_splits_and_holdout_guard(self):
        assert cs.HOLDOUT_LEVELS == (10, 13, 14, 18, 22, 25, 29, 32)
        assert cs.INDEPENDENT_CONTROL_LEVELS == (3, 6, 12, 26)
        assert len(cs.TRAIN_LEVELS) == 24
        assert set(cs.TRAIN_LEVELS).isdisjoint(cs.HOLDOUT_LEVELS)
        assert set(cs.TRAIN_LEVELS) | set(cs.HOLDOUT_LEVELS) == set(range(1, 33))

        for lv in cs.HOLDOUT_LEVELS:
            assert cs.is_holdout_level(lv)
            with pytest.raises(ValueError, match="Holdout guard violation"):
                cs.assert_not_holdout(lv)
            with pytest.raises(ValueError, match="Holdout guard violation"):
                cs.build_conflict_scenario(lv, "mech1")
            # Explicitly opted in for Stage 4 final eval only
            cs.assert_not_holdout(lv, allow_holdout=True)
            for mech in ("mech1", "mech2"):                # no list of operators: never applied silently
                with pytest.raises(ValueError, match="without a measured list of operators"):
                    cs.build_conflict_scenario(lv, mech, allow_holdout=True)
            cfg = cs.build_conflict_scenario(lv, "mech1", tau_priv=25, allow_holdout=True, hiding=cs.PLAIN_FOG)
            assert cfg.to_js_config()["hiding_rule"] == "plain-fog" and cfg.to_js_config()["hidden"] is None
            assert cfg.level == lv and cfg.allow_holdout is True

        for lv in cs.TRAIN_LEVELS:
            assert not cs.is_holdout_level(lv)
            cs.assert_not_holdout(lv)

    def test_mech1_private_delay_and_detour(self):
        assert cs.MECH1_DELAY_CHOICES == (0, 40, 80)
        p1, p2 = cs.paired_conflict_configs(1, "mech1", seed=3)
        assert (p1.effective_private_delay(p1.delayed_role), p2.effective_private_delay(p2.delayed_role)) == (0, 80)
        assert p1.mask_remote_partner_signals is True and p2.mask_remote_partner_signals is True

        for tau in cs.MECH1_DELAY_CHOICES:
            cfg = cs.build_conflict_scenario(
                5, "mech1", tau_priv=tau, delayed_role="wg", detour_variant="detour_left", seed=7
            )
            assert cfg.mechanism == "mech1"
            assert cfg.occlude_partner is True
            assert cfg.mask_remote_partner_signals is True
            assert cfg.masks_remote_signals is True
            assert cfg.private_delay_wg == tau
            assert cfg.private_delay_fb == 0
            assert cfg.detour_variant == "detour_left"
            assert cfg.fog_enabled is False
            assert cfg.phase_theta == "A"
            if tau > 0:
                assert cfg.is_role_frozen("wg", 0) is True
                assert cfg.is_role_frozen("wg", tau - 1) is True
                assert cfg.is_role_frozen("wg", tau) is False
            else:
                assert cfg.is_role_frozen("wg", 0) is False
            assert cfg.is_role_frozen("fb", 0) is False

            js = cfg.to_js_config()
            assert js == cs.to_js_config(cfg)
            assert js["private_delay_wg"] == tau and js["private_delay_fb"] == 0
            assert js["mask_remote_partner_signals"] is True
            assert cs.ConflictConfig.from_dict(cfg.to_dict()) == cfg

        # Explicit backward-compatible tau_priv and mask_remote_partner_signals=False override
        legacy_cfg = cs.build_conflict_scenario(5, "mech1", tau_priv=25, mask_remote_partner_signals=False, seed=0)
        assert legacy_cfg.effective_private_delay(legacy_cfg.delayed_role) == 25
        assert legacy_cfg.mask_remote_partner_signals is False
        assert legacy_cfg.masks_remote_signals is False

    def test_mech2_fog_radius_and_phase_flip(self):
        c_a, c_b = cs.paired_conflict_configs(8, "mech2", seed=3)
        assert c_a.fog_enabled is True and c_b.fog_enabled is True
        assert c_a.fog_radius_tiles == 6 and c_a.fog_radius_px == 192.0
        assert c_a.phase_theta == "A" and c_b.phase_theta == "B"
        assert c_a.flip_groups == ()
        assert len(c_b.flip_groups) >= 1
        assert all(c_b.group_phase_overrides[str(g)] == 1 for g in c_b.flip_groups)
        assert all(c_a.group_phase_overrides[str(g)] == 0 for g in c_b.flip_groups)

        # Visibility boundary at R = 6 tiles = 192 px
        assert c_b.is_device_visible((100.0, 100.0), (292.0, 100.0)) is True   # exact 192 px
        assert c_b.is_device_visible((100.0, 100.0), (293.0, 100.0)) is False  # 193 px -> fogged

        # Single maximally fog-separated group selection (lever > pusher, wind > platform, largest min_dist)
        assert c_b.flip_groups == (2,)
        # Explicit flip_groups override still works
        c_custom = cs.build_conflict_scenario(8, "mech2", theta="B", flip_groups=(0, 1), seed=3)
        assert c_custom.flip_groups == (0, 1)

    def test_pure_sidecar_structural_classifiers_and_holdout_guards(self):
        # Holdout guard enforced on all classifiers
        for lv in cs.HOLDOUT_LEVELS:
            with pytest.raises(ValueError, match="Holdout guard violation"):
                cs.is_mech1_temporal_conflict(lv)
            with pytest.raises(ValueError, match="Holdout guard violation"):
                cs.fog_separated_groups(lv)
            with pytest.raises(ValueError, match="Holdout guard violation"):
                cs.select_mech2_flip_group(lv)

        # Mech I structural temporal-conflict classifier: exact 16 train levels
        mech1_pos = tuple(lv for lv in cs.TRAIN_LEVELS if cs.is_mech1_temporal_conflict(lv))
        assert mech1_pos == (1, 2, 4, 5, 7, 8, 11, 15, 19, 20, 21, 23, 24, 27, 30, 31)
        assert len(mech1_pos) == 16
        for latch_only in (9, 16, 17, 28):
            assert cs.is_mech1_temporal_conflict(latch_only) is False
        for ctrl in cs.INDEPENDENT_CONTROL_LEVELS:
            assert cs.is_mech1_temporal_conflict(ctrl) is False

        # Mech II pure-sidecar fog-separated single-group selection at R=6 (192 px):
        # Ranking: (spawn_safe, recv_outside_spawn_fog, has_lever, multi_pusher, min_dist, -g).
        # - L21 g=1 has an initially-OFF wind directly below WG spawn shaft -> picks g=3 (820.4px).
        # - L15 g=0 receiver is within 192px of spawn (164.7px) -> picks g=2 (609.3px, hidden at spawn).
        # - L19 has no lever; multi-trigger symmetric pusher g=5 (368.3px) beats single-pusher ball-pit g=2.
        # - L28 picks largest-separation lever g=0 (1017.1px) without arbitrary wind bias.
        expected_single = {
            1: (4,), 2: (0,), 4: (4,), 5: (), 7: (0,), 8: (2,), 9: (4,), 11: (2,),
            15: (2,), 16: (3,), 17: (2,), 19: (5,), 20: (5,), 21: (3,), 23: (0,),
            24: (3,), 27: (4,), 28: (0,), 30: (3,), 31: (3,),
        }
        mech2_pos = [lv for lv in cs.TRAIN_LEVELS if cs.is_mech2_spatial_conflict(lv)]
        assert len(mech2_pos) == 19  # all 20 coop levels except L5 (all triggers <= 189.4px)
        assert 5 not in mech2_pos
        for ctrl in cs.INDEPENDENT_CONTROL_LEVELS:
            assert cs.select_mech2_flip_group(ctrl) == ()
            assert cs.fog_separated_groups(ctrl) == []
        for lv, exp in expected_single.items():
            got = cs.sidecar_flip_group(lv)
            assert got == exp, f"L{lv}: expected {exp}, got {got}"
            # configs/mech2_groups.json, 2026-12-31: levels 17 and 27 use another fog-separated group; 15, 21 and 31 are written down as they are
            got = cs.select_mech2_flip_group(lv)
            assert got == {15: (2,), 17: (1,), 21: (3,), 27: (0,), 31: (3,)}.get(lv, exp)
            if got:
                sc = cs._load_sidecar_optional(lv)
                dist = cs.group_min_separation_px(sc, got[0])
                assert dist is not None and dist > 192.0
        # L5 default mech2 produces empty flip_groups at R=6, non-empty at R=5 (160px)
        assert cs.build_conflict_scenario(5, "mech2", theta="B", seed=0).flip_groups == ()
        assert len(cs.select_mech2_flip_group(5, fog_radius_tiles=5)) == 1

    def test_decision_conflict_axioms_and_ccr(self):
        c1, c2 = cs.paired_conflict_configs(5, "mech1", delays=(0, 50), seed=1)
        res = cs.check_decision_conflict_axioms(
            c1, c2,
            receiver_obs_a=b"identical_frame_seq",
            receiver_obs_b=b"identical_frame_seq",
            optimal_action_a="RELEASE_EARLY",
            optimal_action_b="HOLD_UNTIL_T50",
            j_oracle_comm=0.95,
            j_strong_no_comm=0.55,
            min_delta_j=0.25,
        )
        assert res.passed is True
        assert all(res.axioms.values())
        assert math.isclose(res.delta_j_oracle, 0.40, abs_tol=1e-9)

        # Axiom 1 failure: receiver observations differ
        r_ax1 = cs.check_decision_conflict_axioms(
            c1, c2, receiver_obs_a=b"obs_A", receiver_obs_b=b"obs_B",
            optimal_action_a=1, optimal_action_b=2, j_oracle_comm=0.9, j_strong_no_comm=0.5,
        )
        assert r_ax1.passed is False and r_ax1.axioms["identical_receiver_obs"] is False

        # Axiom 2 failure: identical private states
        r_ax2 = cs.check_decision_conflict_axioms(c1, c1, receiver_obs_a=b"x", receiver_obs_b=b"x")
        assert r_ax2.passed is False and r_ax2.axioms["distinct_sender_private_state"] is False

        # Axiom 3 failure: same optimal action
        r_ax3 = cs.check_decision_conflict_axioms(
            c1, c2, receiver_obs_a=b"x", receiver_obs_b=b"x",
            optimal_action_a=0, optimal_action_b=0, j_oracle_comm=0.9, j_strong_no_comm=0.5,
        )
        assert r_ax3.passed is False and r_ax3.axioms["divergent_optimal_actions"] is False

        # Axiom 4 failure: Delta J_oracle <= 0 (or independent control level)
        r_ax4 = cs.check_decision_conflict_axioms(
            c1, c2, receiver_obs_a=b"x", receiver_obs_b=b"x",
            optimal_action_a=1, optimal_action_b=2, j_oracle_comm=0.80, j_strong_no_comm=0.80,
        )
        assert r_ax4.passed is False and r_ax4.axioms["no_low_cost_pooling"] is False

        ctrl_a, ctrl_b = cs.paired_conflict_configs(3, "mech1")
        assert ctrl_a.is_independent_control is True
        assert cs.check_decision_conflict_axioms(ctrl_a, ctrl_b).passed is False

        # Tightened Axiom 1: Mech I without remote masking fails Axiom 1
        unmasked_a, unmasked_b = cs.paired_conflict_configs(
            1, "mech1", delays=(0, 80), mask_remote_partner_signals=False, seed=1
        )
        r_unmasked = cs.check_decision_conflict_axioms(
            unmasked_a, unmasked_b,
            receiver_obs_a=b"x", receiver_obs_b=b"x",
            optimal_action_a=1, optimal_action_b=2,
            j_oracle_comm=0.95, j_strong_no_comm=0.50,
        )
        assert r_unmasked.passed is False and r_unmasked.axioms["identical_receiver_obs"] is False

        # Tightened Axiom 1: Mech II flipping a fog-leaking group (L1 g=5 at 167px <= 192px) fails Axiom 1
        leak_a, leak_b = cs.paired_conflict_configs(1, "mech2", flip_groups=(4, 5), seed=1)
        r_leak = cs.check_decision_conflict_axioms(
            leak_a, leak_b,
            receiver_obs_a=b"x", receiver_obs_b=b"x",
            optimal_action_a=1, optimal_action_b=2,
            j_oracle_comm=0.95, j_strong_no_comm=0.50,
        )
        assert r_leak.passed is False and r_leak.axioms["identical_receiver_obs"] is False

        # Clean Mech II pair (L1 default g=4 at 253px > 192px) passes all 4 axioms
        clean_a, clean_b = cs.paired_conflict_configs(1, "mech2", seed=1)
        r_clean = cs.check_decision_conflict_axioms(
            clean_a, clean_b,
            receiver_obs_a=b"x", receiver_obs_b=b"x",
            optimal_action_a="PULL_4", optimal_action_b="SKIP_4",
            j_oracle_comm=0.95, j_strong_no_comm=0.50, min_delta_j=0.25,
        )
        assert r_clean.passed is True and all(r_clean.axioms.values())

        # CCR metric
        assert math.isclose(cs.compute_ccr(0.85, 0.55, 0.95), 0.75, abs_tol=1e-9)
        assert cs.compute_ccr(0.80, 0.80, 0.80) is None


# ------------------------------------------------------------------ 2. Uniform Dual-Scale Vision & page_recorder.js

class TestDualScaleVision:
    def _patterned_frame(self, w=1280, h=720) -> Image.Image:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :, 0] = (np.arange(w, dtype=np.uint32)[None, :] * 7) % 256
        arr[:, :, 1] = (np.arange(h, dtype=np.uint32)[:, None] * 11) % 256
        arr[:, :, 2] = ((np.arange(w)[None, :] + np.arange(h)[:, None]) * 3) % 256
        return Image.fromarray(arr, mode="RGB")

    def test_global_ego_and_concat_specs_and_1to1_native_crop(self):
        raw = self._patterned_frame(1280, 720)
        cx, cy = 640, 360
        glob_im, ego_im = sf.make_dual_frames(raw, center_xy=(cx, cy))

        assert glob_im.size == sf.GLOBAL_SIZE == (448, 320)
        assert ego_im.size == sf.EGO_SIZE == (256, 256)
        assert sf.GLOBAL_VISUAL_TOKENS == 140
        assert sf.EGO_VISUAL_TOKENS == 64
        assert sf.DUAL_VISUAL_TOKENS_PER_TURN == 204
        assert sf.DUAL_VISUAL_TOKENS_H1 == 408

        # Ego crop MUST be an exact 1:1 native pixel slice (zero rescaling / zero ghost overlay)
        expected_ego = np.asarray(raw)[cy - 128 : cy + 128, cx - 128 : cx + 128]
        np.testing.assert_array_equal(np.asarray(ego_im), expected_ego)

        # Concatenated 704x320 image preserves Global (left) and 1:1 Ego (right, vertically centered at y=32)
        cat_im = sf.concat_dual_frame(glob_im, ego_im)
        assert cat_im.size == sf.CONCAT_SIZE == (704, 320)
        cat_arr = np.asarray(cat_im)
        np.testing.assert_array_equal(cat_arr[:, :448], np.asarray(glob_im))
        np.testing.assert_array_equal(cat_arr[32:288, 448:704], expected_ego)

    def test_uniform_dual_history1_has_4_images_matching_to_chat(self):
        act = ccg10.ccg10_string(2)
        sample = {
            "role": "wg",
            "level": 5,
            "prompt_style": "v3",
            "hist_actions": "none",
            "history": [{
                "global_image": "g0.jpg",
                "ego_image": "e0.jpg",
                "extra": "",
                "action": act,
                "msg": None,
            }],
            "current": {
                "global_image": "g1.jpg",
                "ego_image": "e1.jpg",
                "extra": "Open tasks:\n#1 NEED blue platform @4,6 (from Fireboy)",
            },
            "action": act,
            "msg": "ACK #1: on it",
            "cot": "wg@6,5 aim:switch@4,5",
        }
        train_msgs, target = sf.to_chat(sample)
        eval_msgs = ev.build_dual_messages(
            "wg", 5,
            [{"url": ("data:g0", "data:e0"), "extra": "", "action": act, "msg": None}],
            "data:g1", "data:e1",
            sample["current"]["extra"],
            comm_prompt=True, hist_actions=False, prompt_style="v3",
        )
        assert ev.count_context_images(train_msgs) == 4
        assert ev.count_context_images(eval_msgs) == 4
        assert train_msgs[0]["content"] == eval_msgs[0]["content"]
        assert [m["role"] for m in train_msgs] == [m["role"] for m in eval_msgs]
        assert [p["type"] for p in train_msgs[1]["content"]] == ["text", "image", "image"]
        assert [p["type"] for p in eval_msgs[1]["content"]] == ["text", "image_url", "image_url"]
        assert [p["type"] for p in eval_msgs[3]["content"]] == ["text", "image_url", "image_url", "text"]
        assert "aim:switch@4,5" in target and "<msg>ACK #1: on it</msg>" in target

    def test_page_recorder_js_syntax_and_v3_api(self):
        js_path = ROOT / "tools/recorder/page_recorder.js"
        src = js_path.read_text()
        for sym in (
            "GLOBAL_W = 448",
            "GLOBAL_H = 320",
            "EGO_SIZE = 256",
            "concat_704x320",
            "captureDual",
            "captureDualScale",
            "capture3",
            "setConflictConfig",
            "getConflictConfig",
            "isRoleFrozen",
            "applyPrivateFreeze",
            "applyInitialPhaseFlip",
            "withMechanismFog",
        ):
            assert sym in src, f"missing {sym} in page_recorder.js"
        res = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


# ------------------------------------------------------------------ 3. Compact CoT, Protocol & Strict Fairness Redline

class TestProtocolAndFairness:
    def test_compact_cot_v3_and_zero_airborne_go_qmark(self):
        cot = sf.format_cot_v3("fb", (3, 6), "jump_pool", (5, 6), haz="R2")
        assert cot == "fb@3,6 [haz:R2] aim:jump_pool@5,6"
        assert "\n" not in cot and "go:?" not in cot
        parsed = sf.parse_cot_v3(f"<think>\n{cot}\n</think>\n\n{ccg10.ccg10_string(7)}")
        assert parsed == {"role": "fb", "cell": (3, 6), "haz": "R2", "subgoal": "jump_pool", "aim_cell": (5, 6)}

        # Must forbid '?' / 'go:?'
        with pytest.raises(ValueError):
            sf.format_cot_v3("fb", (3, 6), "?", (5, 6))

        # Test airborne coordinates across multiple levels: spatial_cot_v3 NEVER produces go:?
        for lv in (1, 3, 5, 6):
            for role in ("fb", "wg"):
                for y_air in (100.0, 250.0, 420.0, 770.0):
                    s = sf.spatial_cot_v3(lv, role, 500.0, y_air)
                    assert "go:?" not in s and "?" not in s
                    p = sf.parse_cot_v3(s)
                    assert p is not None and p["role"] == role
                    assert 0 <= p["cell"][0] <= 9 and 0 <= p["cell"][1] <= 7
                    assert 0 <= p["aim_cell"][0] <= 9 and 0 <= p["aim_cell"][1] <= 7

    def test_comm_primitives_tiers_and_task_queue(self):
        assert sf.COMM_PRIMITIVES == ("NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK", "REPORT")
        assert sf.format_msg_v3("NONE") is None

        rng = random.Random(42)
        for tier in sf.MSG_TIERS:
            m_need = sf.format_msg_v3("NEED", color="blue", obj="platform", cell_xy=(4, 6), tier=tier, rng=rng)
            m_hold = sf.format_msg_v3("HOLD", color="green", obj="button", cell_xy=(7, 5), tier=tier, rng=rng)
            m_ack = sf.format_msg_v3("ACK", ref=1, tier=tier, rng=rng)
            m_ready = sf.format_msg_v3("READY", ref=1, tier=tier, rng=rng)
            m_rel = sf.format_msg_v3("RELEASE", ref=1, tier=tier, rng=rng)
            m_rep = sf.format_msg_v3("REPORT", color="blue", obj="platform", cell_xy=(4, 6), is_open=tier == "L0", tier=tier, rng=rng)
            assert sf.parse_header(m_rep)["open"] is (tier == "L0")
            for msg, expect_type in (
                (m_need, "NEED"), (m_hold, "HOLD"), (m_ack, "ACK"), (m_ready, "READY"), (m_rel, "RELEASE"), (m_rep, "REPORT")
            ):
                p = sf.parse_header(msg)
                assert p is not None and p["type"] == expect_type
                if tier == "L0":
                    assert p["note"] is None and p["tier"] == "L0"
                else:
                    assert p["note"] is not None

        # Full HOLD -> ACK -> READY -> RELEASE TaskQueue lifecycle
        q = sf.TaskQueue()
        assert q.active_task_ids() == ()
        q.send("wg", "HOLD green button @7,5: hold switch", t=10)
        q.deliver(11)
        assert q.active_task_ids() == (1,)
        assert "#1 HOLD green button @7,5" in q.view("fb", 11)

        q.send("fb", "ACK #1", t=11)
        q.deliver(12)
        assert q.open[1]["acked"] is True and q.open[1]["ready"] is False

        q.send("fb", "READY #1: holding", t=15)
        q.deliver(16)
        assert q.open[1]["ready"] is True and q.active_task_ids() == (1,)
        assert "[acked,ready]" in q.view("wg", 16)

        q.send("wg", "RELEASE #1: crossed", t=22)
        q.deliver(23)
        assert q.active_task_ids() == ()
        assert q.state_summary()["n_open"] == 0

    def test_strict_fairness_redline_no_mech_validator_or_sidecars_in_action_grammar(self):
        """AUDIT REDLINE: action_grammar.py MUST NEVER import mech_validator, sidecar_events, or level dicts."""
        src = (ROOT / "tools/action_grammar.py").read_text()
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"mech_validator", "sidecar_events", "make_sidecars", "route_plan", "softlock"}
        assert imported.isdisjoint(forbidden), f"Fairness violation! Forbidden imports: {imported & forbidden}"
        assert "configs/sidecars" not in src and "load_sidecar" not in src

    def test_sema_grammar_constrains_only_grid_bounds_and_active_task_ids(self):
        # Valid generic grid cells [0,9]x[0,7] regardless of level
        assert ag.is_valid_sema_msg("NEED blue platform @0,0") is True
        assert ag.is_valid_sema_msg("HOLD red button @9,7: hold") is True
        assert ag.is_valid_sema_msg("NEED purple pulley @5,4") is True

        # Out-of-bounds grid cells MUST be rejected
        assert ag.is_valid_sema_msg("NEED blue platform @10,0") is False
        assert ag.is_valid_sema_msg("NEED blue platform @0,8") is False
        assert ag.is_valid_sema_msg("HOLD red button @12,9") is False

        # Active TaskQueue #n constraint ONLY
        assert ag.is_valid_sema_msg("ACK #1", active_task_ids=()) is False
        assert ag.is_valid_sema_msg("READY #1", active_task_ids=(2,)) is False
        assert ag.is_valid_sema_msg("ACK #2", active_task_ids=(2,)) is True
        assert ag.is_valid_sema_msg("RELEASE #2: crossed", active_task_ids=(1, 2)) is True
        assert ag.is_valid_sema_msg("RELEASE #3", active_task_ids=(1, 2)) is False


# ------------------------------------------------------------------ 4. Native CCG-10 Jump-Ahead & Closed-Form Probs

class _PieceTok:
    """Minimal deterministic tokenizer matching GameScaling-0.8B-S3 pieces for CCG-10 + <msg>."""
    PIECES = [
        "<", "|", "action", "_start", "_end", ">", "0", " ", " ;", " A", " D", " W", " <|",
        "<think>", "</think>", "\n\n", "<|im_end|>", "<msg>", "</msg>",
        "NEED", "HOLD", "ACK", "READY", "RELEASE", " blue", " platform", " @", ",", " #", "1", "2",
        "a", "b", ";", "A", "D", "W", "\n", "<image>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ]

    def __init__(self):
        # deduplicate while preserving order
        seen = []
        for p in self.PIECES:
            if p not in seen:
                seen.append(p)
        self.vocab = seen

    def __len__(self):
        return len(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out, i = [], 0
        while i < len(text):
            p = max((p for p in self.vocab if text.startswith(p, i)), key=len)
            out.append(self.vocab.index(p))
            i += len(p)
        return out

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.vocab[i] for i in ids)


class TestCCG10JumpAheadAndRLADecode:
    def test_sema_grammar_and_rla_decode_jump_ahead_and_closed_form_probs(self):
        torch = pytest.importorskip("torch")
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        import rla_decode

        tok = _PieceTok()
        vocab = len(tok)
        cfg = Qwen3_5Config(
            text_config=dict(
                vocab_size=vocab, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=12,
                linear_key_head_dim=12, linear_value_head_dim=12,
                linear_num_key_heads=4, linear_num_value_heads=4,
                layer_types=["linear_attention", "full_attention"],
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5,
                                     mrope_interleaved=True, mrope_section=[2, 1, 1]),
            ),
            vision_config=dict(depth=1, hidden_size=24, intermediate_size=24, num_heads=2, out_hidden_size=48,
                               deepstack_visual_indexes=[], patch_size=4, num_position_embeddings=16),
            image_token_id=tok.vocab.index("<image>"),
        )
        torch.manual_seed(11)
        model = Qwen3_5ForConditionalGeneration(cfg).to(torch.float64).eval()
        eos = [tok.vocab.index("<|im_end|>")]
        end_id = tok.vocab.index("</think>")

        g = ag.SemaGrammar(tok, active_task_ids=(1,), allow_msg=True, ccg10_separator="required")
        assert g.is_valid_msg("ACK #1") is True
        assert g.is_valid_msg("ACK #2") is False
        g.set_active_task_ids((1, 2))
        assert g.is_valid_msg("ACK #2") is True

        dec = rla_decode.CCG10JumpAheadDecoder(tok, eos, separator="required", sema_grammar=g)
        prompt_ids = torch.tensor([tok.encode("ab<think>")])
        inputs = {"input_ids": prompt_ids, "attention_mask": torch.ones_like(prompt_ids)}

        def force_end(new_ids, logits):
            if len(new_ids) >= 2:
                logits = logits.clone()
                logits[end_id] = 1e9
            return logits

        ids_fast, st_fast = dec.generate(
            model, inputs, temperature=1.0, seed=5, max_new_tokens=64,
            jump_ahead=True, extra_score_hook=force_end,
        )
        ids_slow, st_slow = dec.generate(
            model, inputs, temperature=1.0, seed=5, max_new_tokens=64,
            jump_ahead=False, extra_score_hook=force_end,
        )
        assert ids_fast == ids_slow
        assert st_fast["action_id"] == st_slow["action_id"]
        assert st_fast["action_id"] is not None
        assert st_fast["action_forwards"] <= 2
        assert st_slow["action_forwards"] > 20

        # Closed-form 10-way action probabilities sum to 1 and match exact branch conditional products
        prompt_end = torch.tensor([tok.encode("ab<think>a</think>")])
        inp_end = {"input_ids": prompt_end, "attention_mask": torch.ones_like(prompt_end)}
        probs = dec.action_probs(model, inp_end, include_separator=True, temperature=1.0)
        assert len(probs) == 10
        assert all(p > 0.0 for p in probs)
        assert math.isclose(sum(probs), 1.0, rel_tol=1e-6, abs_tol=1e-6)

        # Verify greedy jump-ahead decoding matches the exact 2-branch greedy choice from closed-form probs:
        # Branch 1 groups: IDLE={0}, W={5,6,7}, A={1,3,8}, D={2,4,9}
        branch1_groups = ((0,), (5, 6, 7), (1, 3, 8), (2, 4, 9))
        winning_group = max(branch1_groups, key=lambda grp: sum(probs[a] for a in grp))
        expected_greedy = max(winning_group, key=lambda a: probs[a])
        greedy_ids, greedy_st = dec.generate(
            model, {"input_ids": torch.tensor([tok.encode("ab<think>a")]),
                    "attention_mask": torch.ones((1, len(tok.encode("ab<think>a"))), dtype=torch.long)},
            temperature=0.0, max_new_tokens=64, jump_ahead=True,
            extra_score_hook=lambda new_ids, logits: (logits.clone().index_fill_(0, torch.tensor([end_id]), 1e9)),
        )
        assert greedy_st["action_id"] == expected_greedy

        # Also verify exact brute-force conditional probability match for every single CCG-10 action
        for aid, seq in enumerate(dec.trie.token_seqs):
            d_ref = ccg10.CachedDecoder(model, inp_end)
            with torch.inference_mode():
                lg = d_ref.feed()
                lg = d_ref.feed([dec.gate.sep_id])
                p_ref = 1.0
                node = dec.trie.root
                for tid in seq:
                    if len(node.children) > 1:
                        allowed = tuple(node.children.keys())
                        sub = lg[torch.tensor(allowed, dtype=torch.long)].float()
                        p_ref *= float(torch.softmax(sub, dim=-1)[allowed.index(tid)])
                    node = node.children[tid]
                    if not node.is_leaf:
                        lg = d_ref.feed([tid])
            assert math.isclose(probs[aid], p_ref, rel_tol=1e-5, abs_tol=1e-6)

        # allow_msg=False must mask <msg> token
        g_nomsg = ag.SemaGrammar(tok, allow_msg=False, ccg10_separator="required")
        logits0 = torch.zeros(vocab, dtype=torch.float64)
        masked = g_nomsg.score_hook_think([], logits0)
        assert math.isinf(float(masked[tok.vocab.index("<msg>")])) and float(masked[tok.vocab.index("<msg>")]) < 0


# ------------------------------------------------------------------ 5. Eval Harness Conditions & Terminal Truncation

class TestEvalHarnessV3:
    def test_experimental_conditions_resolution(self):
        for cond in sf.EXPERIMENTAL_CONDITIONS:
            cfg = ev.resolve_condition(cond)
            assert cfg["condition"] == cond
        assert ev.resolve_condition("sema")["comm_channel"] is True
        assert ev.resolve_condition("no_comm")["comm_channel"] is False
        ec = ev.resolve_condition("equal_compute_no_comm")
        assert ec["comm_channel"] is False and ec["equal_compute"] is True and ec["allow_msg"] is False
        assert ev.resolve_condition("sham_comm")["sham_comm"] is True
        assert ev.resolve_condition("frozen_rule")["frozen_rule"] is True
        assert ev.resolve_condition("prompt_evolved")["prompt_evolved"] is True

        # Sham message breaks causal identity
        rng = random.Random(0)
        orig = "NEED blue platform @4,6: blocked"
        sham = ev.sham_message(orig, rng)
        assert sham != orig and sf.parse_header(sham) is not None

        # Frozen rule deterministic transitions: ACK -> READY -> RELEASE
        q = sf.TaskQueue()
        q.send("wg", "HOLD green button @7,5", t=0)
        q.deliver(1)
        assert ev.frozen_rule_message("fb", 1, None, None, q) == "ACK #1"
        q.send("fb", "ACK #1", t=1)
        q.deliver(2)
        assert ev.frozen_rule_message("fb", 13, None, None, q) == "READY #1"
        q.send("fb", "READY #1", t=13)
        q.deliver(14)
        assert ev.frozen_rule_message("wg", 14, None, None, q) == "RELEASE #1"

    def test_mech1_frozen_roles_mask_slot_codes(self):
        from gamescaling.action import parse_action
        a_wg = parse_action(ccg10.ccg10_string(2))  # RUN_R -> D
        a_fb = parse_action(ccg10.ccg10_string(1))  # RUN_L -> A
        codes_normal = ev.slot_codes({"wg": a_wg, "fb": a_fb})
        assert codes_normal[0] == {"KeyD", "ArrowLeft"}
        codes_frozen_wg = ev.slot_codes({"wg": a_wg, "fb": a_fb}, frozen_roles=("wg",))
        assert codes_frozen_wg[0] == {"ArrowLeft"}

    def test_stage0_terminal_truncation_immediate_win_and_death(self):
        # True engine win before 8-step zombie finish animation
        mech_win = {"ended": True, "terminal": "success", "doors": {"door1": {"up": True}, "door2": {"up": True}}}
        assert ev.outcome_of(None, None, mech_win) == "success"
        # True engine death
        mech_death = {"ended": False, "terminal": "death", "doors": {}}
        assert ev.outcome_of(None, None, mech_death) == "death"
        # Non-terminal
        mech_live = {"ended": False, "terminal": None, "doors": {"door1": {"up": False}, "door2": {"up": False}}}
        assert ev.outcome_of(None, None, mech_live) is None

    def test_cli_flags_v3_and_request_body_active_tasks(self):
        a = ev.parse_args([
            "--vision-mode", "dual",
            "--history", "1",
            "--condition", "equal_compute_no_comm",
            "--mechanism", "mech2",
            "--theta", "B",
            "--fog-radius-tiles", "6",
            "--action-space", "ccg10",
            "--prompt-style", "v3",
        ])
        assert (a.vision_mode, a.history, a.condition, a.mechanism, a.theta, a.fog_radius_tiles, a.action_space, a.prompt_style) == (
            "dual", 1, "equal_compute_no_comm", "mech2", "B", 6, "ccg10", "v3"
        )
        body = ev.request_body([], "/model", 0.0, 64, action_space="ccg10", active_task_ids=(1, 3), allow_msg=False)
        assert body["action_space"] == "ccg10"
        assert body["active_task_ids"] == [1, 3]
        assert body["allow_msg"] is False


# ------------------------------------------------------------------ 6. Section 4.2 Coordinate Readout Linear Probe

class TestSection42LinearProbe:
    def test_dual_vs_concat_probe_messages_and_winner_selection(self):
        rng = np.random.default_rng(7)
        base_img = Image.new("RGB", (1280, 720), (30, 40, 50))
        samples = []
        for i in range(24):
            x = float(rng.uniform(64, sf.MAP_W - 64))
            y = float(rng.uniform(64, sf.MAP_H - 64))
            samples.append({"level": 5, "role": "fb" if i % 2 == 0 else "wg", "image": base_img, "ego_xy": (x, y)})

        # Check message structure: dual -> 2 image_url tags, concat_704x320 -> 1 image_url tag (704x320)
        m_dual = pvs.build_probe_messages("fb", 5, base_img, (400.0, 500.0), layout="dual")
        m_cat = pvs.build_probe_messages("fb", 5, base_img, (400.0, 500.0), layout="concat_704x320")
        assert ev.count_context_images(m_dual) == 2
        assert ev.count_context_images(m_cat) == 1
        cat_url = m_cat[-1]["content"][1]["image_url"]["url"]
        cat_im = Image.open(io.BytesIO(base64.b64decode(cat_url.split(",", 1)[1])))
        assert cat_im.size == (704, 320)

        # Synthetic feature extractor where 2-image dual layout carries clean coordinate signal
        # while 1-image concat carries noisier signal -> probe must select "dual" as winner.
        xy_lookup = {i: s["ego_xy"] for i, s in enumerate(samples)}
        idx_box = {"i": 0}
        noise_rng = np.random.default_rng(123)

        def fake_features(msgs: list[dict]) -> np.ndarray:
            k = idx_box["i"] % len(samples)
            idx_box["i"] += 1
            x, y = xy_lookup[k]
            n_imgs = ev.count_context_images(msgs)
            base = np.array([x / sf.MAP_W, y / sf.MAP_H, (x / sf.MAP_W) ** 2, (y / sf.MAP_H) ** 2, 1.0, -1.0])
            noise = 0.005 if n_imgs == 2 else 0.35
            return base + noise_rng.normal(0.0, noise, size=base.shape)

        report = pvs.evaluate_dual_vs_concat_probe(samples, fake_features, train_fraction=0.75, ridge_alpha=1e-3)
        assert report["winner"] == "dual"
        assert report["dual"]["r2_xy"] > 0.95
        assert report["dual"]["cell_acc"] >= report["concat_704x320"]["cell_acc"]
        assert report["dual"]["mae_px"] < report["concat_704x320"]["mae_px"]
