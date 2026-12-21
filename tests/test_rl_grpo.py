"""Unit tests for tools/rl_grpo.py: R_task, trace bridge, dual-bucket advantages, gradient isolation, and updates."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rl_grpo as grpo  # noqa: E402
import sidecar_events as se  # noqa: E402


def _make_ep(eid: str, r_task: float, success: bool, comm_tokens: int = 0,
             bad_headers: int = 0, false_dones: int = 0, n_act: int = 100, n_thk: float = 10.0):
    return grpo.EpisodeOutcome(
        episode_id=eid, level=5, r_task=r_task, success=success, comm_tokens=comm_tokens,
        n_messages=1 if comm_tokens else 0, bad_headers=bad_headers, false_dones=false_dones,
        n_action_tokens=n_act, n_think_tokens_weighted=n_thk,
    )


class TestRewardAndAdvantages(unittest.TestCase):
    def test_r_task_matches_sidecar_q55(self):
        sc = se.load_sidecar(5)
        m_ids = [e["id"] for e in sc["events"] if e.get("milestone")]
        self.assertGreaterEqual(len(m_ids), 4)
        r, info = grpo.compute_r_task(sc, {m_ids[0]: 10, m_ids[1]: 20}, success=False, died=True)
        self.assertEqual(r, 2.0)
        self.assertEqual(info["completion_bonus"], 0.0)
        r_full, info_full = grpo.compute_r_task(sc, {eid: 10 for eid in m_ids}, success=True, died=False)
        self.assertEqual(r_full, 2.0 * len(m_ids))
        self.assertEqual(info_full["completion_bonus"], float(len(m_ids)))
        r_disc, _ = grpo.compute_r_task(sc, {m_ids[0]: 10, m_ids[1]: 20}, success=False, died=True, death_discount=0.5)
        self.assertEqual(r_disc, 1.0)

    def test_rl_a_has_zero_eff_advantage(self):
        eps = [_make_ep("e0", 12.0, True, comm_tokens=80),
               _make_ep("e1", 12.0, True, comm_tokens=10),
               _make_ep("e2", 2.0, False, comm_tokens=0)]
        advs, stats = grpo.compute_group_advantages(eps, grpo.GRPOConfig(stage="rl_a"))
        self.assertTrue(all(a.a_eff == 0.0 for a in advs))
        self.assertGreater(advs[0].a_task, 0.0)
        self.assertAlmostEqual(advs[0].a_task, advs[1].a_task)
        self.assertLess(advs[2].a_task, 0.0)
        self.assertEqual(stats["eff_eligible_count"], 0)

    def test_discounted_milestones_keep_small_advantages_with_std_floor(self):
        # Only two of eight failed episodes earned a quarter-point milestone.
        eps = [_make_ep(str(i), 0.25 if i < 2 else 0.0, False) for i in range(8)]
        baseline, original = grpo.compute_group_advantages(eps, grpo.GRPOConfig())
        cfg = grpo.GRPOConfig(task_std_floor=0.25)
        advs, stats = grpo.compute_group_advantages(eps, cfg)
        self.assertAlmostEqual(baseline[0].a_task, 1.732035, places=6)
        self.assertAlmostEqual(advs[0].a_task, 0.1875 / (0.25 + cfg.adv_eps))
        self.assertAlmostEqual(sum(a.a_task for a in advs), 0.0)
        self.assertEqual(stats["r_task_var"], 0.01171875)
        self.assertEqual(stats["r_task_std"], original["r_task_std"])
        self.assertFalse(stats["zero_task_var"])

        same, stats = grpo.compute_group_advantages(eps[:2], cfg)
        self.assertTrue(stats["zero_task_var"])
        self.assertTrue(all(a.a_task == 0 for a in same))
        wide = [_make_ep("a", 1, False), _make_ep("b", 3, False)]
        self.assertEqual(grpo.compute_group_advantages(wide, cfg)[0],
                         grpo.compute_group_advantages(wide, grpo.GRPOConfig())[0])
        centered = grpo.GRPOConfig(norm_task_std=False, task_std_floor=1.0)
        self.assertEqual(grpo.compute_group_advantages(eps, centered)[0][0].a_task, 0.1875)
        for invalid in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                grpo.GRPOConfig(task_std_floor=invalid)

    def test_rl_b_lexicographic_gating_prevents_silence_collapse(self):
        eps = [
            _make_ep("win_verbose", 12.0, True, comm_tokens=160),
            _make_ep("win_concise", 12.0, True, comm_tokens=40),
            _make_ep("fail_silent", 0.0, False, comm_tokens=0),
            _make_ep("fail_talk", 2.0, False, comm_tokens=50),
        ]
        cfg = grpo.GRPOConfig(stage="rl_b", eps_eff=0.5, t_max=320)
        advs, stats = grpo.compute_group_advantages(eps, cfg)
        by_id = {a.episode_id: a for a in advs}
        self.assertEqual(stats["eff_eligible_count"], 2)
        self.assertGreater(by_id["win_concise"].a_eff, 0.0)
        self.assertLess(by_id["win_verbose"].a_eff, 0.0)
        self.assertLessEqual(abs(by_id["win_concise"].a_eff), cfg.eps_eff)
        self.assertFalse(by_id["fail_silent"].eff_eligible)
        self.assertEqual(by_id["fail_silent"].a_eff, 0.0)
        self.assertLess(by_id["fail_silent"].a_task, 0.0)

    def test_rl_b_all_zero_failures_give_zero_eff(self):
        eps = [_make_ep("f0", 0.0, False, comm_tokens=0), _make_ep("f1", 0.0, False, comm_tokens=100)]
        advs, stats = grpo.compute_group_advantages(eps, grpo.GRPOConfig(stage="rl_b"))
        self.assertEqual(stats["eff_eligible_count"], 0)
        self.assertTrue(all(a.a_eff == 0.0 and a.a_task == 0.0 for a in advs))

    def test_rl_b_penalizes_bad_header_and_false_done(self):
        eps = [
            _make_ep("valid", 12.0, True, comm_tokens=60, bad_headers=0),
            _make_ep("hacked", 12.0, True, comm_tokens=20, bad_headers=1),
        ]
        advs, _ = grpo.compute_group_advantages(eps, grpo.GRPOConfig(stage="rl_b", t_max=320, bad_header_penalty=0.25))
        self.assertGreater(advs[0].a_eff, advs[1].a_eff)

    def test_guardrails_and_level_sampler(self):
        ok = grpo.check_rl_b_guardrails(heldout_success=0.42, rl_a_end_heldout_success=0.45, need_rate=0.50)
        self.assertTrue(ok["ok"])
        bad = grpo.check_rl_b_guardrails(heldout_success=0.35, rl_a_end_heldout_success=0.45, need_rate=0.10)
        self.assertTrue(bad["rollback_and_halve_eps"])
        self.assertEqual(len(bad["reasons"]), 2)

        sampler = grpo.LevelSampler([1, 2, 3], ema_decay=0.0, min_prob=0.05)
        sampler.update(1, 0.0)
        sampler.update(2, 4.0)
        sampler.update(3, 1.0)
        p = sampler.probs()
        self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertAlmostEqual(p[1], 0.05)
        self.assertGreater(p[2], p[3])


class TestTraceBridge(unittest.TestCase):
    def _sample_eval_ep(self):
        act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
        return {
            "level": 5,
            "episode": "L05_00",
            "outcome": "timeout",
            "steps": 4,
            "skills": {
                "switch_events": [
                    {"id": "group3_on", "step": 2, "by": "fb"},
                    {"id": "group2_on", "step": None, "by": None},
                ]
            },
            "queue_log": [
                {"t": 1, "from": "wg", "event": "enqueued", "n": 1},
                {"t": 2, "from": "fb", "event": "done", "n": 1},           # supported (group3_on at t=2)
                {"t": 3, "from": "fb", "event": "done_unknown", "n": 9},   # unsupported
                {"t": 3, "from": "wg", "event": "bad_header", "msg": "broken"},
            ],
            "steps_log": [
                {"t": 0, "replay": True,
                 "wg": {"action": act, "msg": None, "text": f"<think>\n\n</think>\n\n{act}", "extra": "", "err": None},
                 "fb": {"action": act, "msg": None, "text": f"<think>\n\n</think>\n\n{act}", "extra": "", "err": None}},
                {"t": 1,
                 "wg": {"action": act, "msg": "NEED blue platform @4,6: stuck",
                        "text": f"<think>\n<msg>NEED blue platform @4,6: stuck</msg>\n</think>\n\n{act}",
                        "extra": "", "err": None},
                 "fb": {"action": act, "msg": None, "text": f"<think>\n\n</think>\n\n{act}", "extra": "", "err": "timeout"}},
                {"t": 2,
                 "wg": {"action": act, "msg": None, "text": f"<think>\n\n</think>\n\n{act}", "extra": "Open tasks:\n#1", "err": None},
                 "fb": {"action": act, "msg": "DONE #1",
                        "text": f"<think>\n<msg>DONE #1</msg>\n</think>\n\n{act}", "extra": "Open tasks:\n#1", "err": None}},
            ],
        }

    def test_milestones_validity_and_outcome_from_eval(self):
        ep = self._sample_eval_ep()
        sc = se.load_sidecar(5)
        cfg = grpo.GRPOConfig(stage="rl_b")
        oc, info = grpo.episode_outcome_from_eval(ep, sc, cfg)
        self.assertEqual(info["milestones_hit"], 1)   # group3_on merged from skills.switch_events
        self.assertEqual(oc.r_task, 1.0)
        self.assertEqual(oc.bad_headers, 1)
        self.assertEqual(oc.false_dones, 1)           # 1 supported + 1 done_unknown -> 1 false_done
        self.assertEqual(oc.n_messages, 2)
        self.assertGreater(oc.comm_tokens, 0)         # empty think steps count 0, msg steps > 0

    def test_build_rollout_steps_skips_replay_and_errors(self):
        ep = self._sample_eval_ep()
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            for t in range(3):
                for r in ("wg", "fb"):
                    (fdir / f"{t:04d}_{r}.jpg").write_bytes(b"fakejpg")
            recs = grpo.build_rollout_steps(ep, fdir, hist_actions=False, max_history=5)
            # t=0 replayed (both skipped); t=1 wg kept, fb err skipped; t=2 both kept -> 3 records
            self.assertEqual([(r.role, r.t, r.has_msg) for r in recs],
                             [("wg", 1, True), ("wg", 2, False), ("fb", 2, True)])
            # History still includes earlier steps (t=0, t=1) so context matches eval
            fb_t2 = [r for r in recs if r.role == "fb" and r.t == 2][0]
            self.assertEqual(len(fb_t2.history), 2)

    def test_tokenize_rollout_step_and_malformed_skip(self):
        import torch

        class FakeProc:
            tokenizer = None

            def apply_chat_template(self, msgs, **_kw):
                return {"input_ids": torch.tensor([[10, 11, 12, 13, 14, 15, 16]])}

        def fake_labeller(ids, target, w_msg, w_action):
            if "BROKEN" in target:
                raise ValueError("unparsed")
            # t0=2 -> 5 target tokens: 2 think, 1 det tag, 1 choice, 1 im_end
            return {"t0": 2, "weights": [w_msg, w_msg, w_action, w_action, w_action],
                    "allowed": [None, None, [14], [15, 16], None]}

        step = grpo.StepRecord(
            episode_id="ep0", level=5, role="wg", t=1, history=[], current_image=Path("x.jpg"),
            current_extra="", target_text="<think>\n<msg>DONE #1</msg>\n</think>\n\n<|action_start|>...<|action_end|>",
            has_msg=True,
        )
        cfg = grpo.GRPOConfig(stage="rl_b")
        tok = grpo.tokenize_rollout_step(step, FakeProc(), fake_labeller, cfg, image_loader=lambda p, h: str(p))
        self.assertIsNotNone(tok)
        self.assertEqual(tok.action_start_idx, 2)
        self.assertEqual(tok.n_action_tokens, 2)      # det tag excluded, choice + im_end = 2
        self.assertEqual(tok.n_think_tokens_weighted, 2.0)
        self.assertGreater(tok.comm_tokens, 0)

        bad_step = grpo.StepRecord(
            episode_id="ep0", level=5, role="wg", t=2, history=[], current_image=Path("x.jpg"),
            current_extra="", target_text="BROKEN", has_msg=False,
        )
        self.assertIsNone(grpo.tokenize_rollout_step(bad_step, FakeProc(), fake_labeller, cfg,
                                                     image_loader=lambda p, h: str(p)))

    def test_tokenize_rollout_step_with_saved_token_ids_excludes_unsampled(self):
        import torch
        import action_grammar as ag

        # Synthetic char-level + tag vocabulary (runs without any model checkpoint on disk)
        vocab = [
            "<|im_start|>", "assistant", "<think>", "</think>", "<|im_end|>", "\n",
            "x", "y", "<", "|", "a", "c", "t", "i", "o", "n", "_", "s", "r", "e", "d", ">",
            "0", " ", ";", "W", "A", "D", " ;", " D",
        ]
        vid = {s: i for i, s in enumerate(vocab)}

        class ToyTok:
            eos_token_id = vid["<|im_end|>"]

            def decode(self, ids, skip_special_tokens=False):
                return "".join(vocab[i] for i in ids)

            def encode(self, s, add_special_tokens=False):
                return [vid[ch] for ch in s]

            def convert_tokens_to_ids(self, s):
                return vid.get(s)

        class ToyProc:
            def __init__(self):
                self.tokenizer = ToyTok()
                self.last_kwargs = None

            def apply_chat_template(self, msgs, **kw):
                self.last_kwargs = kw
                # Prefill prompt ends with <|im_start|> assistant \n <think>
                prompt_ids = [vid["<|im_start|>"], vid["assistant"], vid["\n"], vid["<think>"]]
                return {
                    "input_ids": torch.tensor([prompt_ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(prompt_ids)), dtype=torch.long),
                    "mm_token_type_ids": torch.zeros((1, len(prompt_ids)), dtype=torch.long),
                }

        class ToyLabeller:
            def __init__(self):
                self.tok = ToyTok()
                self.grammar = ag.ActionGrammar(vocab, ("W", "A", "D"))

        def encode_chars(s: str) -> list[int]:
            return [vid[ch] for ch in s]

        # Build sampled token IDs using mixed multi-char (" ;", " D") and single-char (" ", ";", " ", "D") tokens,
        # truncated BEFORE <|action_end|> so target_text contains finish_text's appended <|action_end|>.
        sampled_ids = (
            [vid["\n"], vid["x"], vid["</think>"], vid["\n"]]
            + encode_chars("<|action_start|>0 0 0")
            + [vid[" ;"], vid[" D"], vid[" "], vid[";"], vid[" "], vid["D"]]
            + [vid[" ;"], vid[" D"]] * 4
        )
        proc = ToyProc()
        lab = ToyLabeller()
        cfg = grpo.GRPOConfig(stage="rl_a")
        raw_text = proc.tokenizer.decode(sampled_ids)
        step = grpo.StepRecord(
            episode_id="ep0", level=5, role="wg", t=0, history=[], current_image=Path("x.jpg"),
            current_extra="", target_text="<think>" + raw_text + "<|action_end|>",
            has_msg=False, token_ids=sampled_ids,
        )
        tok_step = grpo.tokenize_rollout_step(step, proc, lab, cfg, image_loader=lambda p, h: str(p))
        self.assertIsNotNone(tok_step)
        self.assertTrue(proc.last_kwargs.get("continue_final_message"))
        self.assertFalse(proc.last_kwargs.get("add_generation_prompt"))
        self.assertEqual(tok_step.target_ids.tolist(), sampled_ids)
        self.assertNotIn(vid["<think>"], tok_step.target_ids.tolist())
        self.assertNotIn(vid["<|im_end|>"], tok_step.target_ids.tolist())
        self.assertEqual(tok_step.item["input_ids"].shape[1], 4 + len(sampled_ids))
        self.assertEqual(tok_step.item["attention_mask"].shape[1], 4 + len(sampled_ids))
        self.assertEqual(tok_step.item["mm_token_type_ids"].shape[1], 4 + len(sampled_ids))
        self.assertEqual(tok_step.item["input_ids"][0, 3].item(), vid["<think>"])
        self.assertEqual(tok_step.item["input_ids"][0, 4:].tolist(), sampled_ids)
        self.assertEqual(tok_step.action_start_idx, 4)  # after [\n, x, </think>, \n]
        self.assertGreater(tok_step.n_action_tokens, 0)

        # Illegal token after </think> must still be rejected cleanly (returns None)
        bad_ids = [vid["\n"], vid["</think>"], vid["x"]]
        bad_step = grpo.StepRecord(
            episode_id="ep0", level=5, role="wg", t=1, history=[], current_image=Path("x.jpg"),
            current_extra="", target_text="<think>\n</think>x", has_msg=False, token_ids=bad_ids,
        )
        self.assertIsNone(grpo.tokenize_rollout_step(bad_step, proc, lab, cfg, image_loader=lambda p, h: str(p)))

    def test_comm_tokens_counts_only_sent_msg_and_excludes_spatial_cot(self):
        act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
        cot_only = f"<think>\nwg@1,1 haz:0 go:R/walk\n</think>\n\n{act}"
        cot_and_msg = f"<think>\nwg@4,6 haz:0 go:wait\n<msg>NEED blue platform @4,6: stuck</msg>\n</think>\n\n{act}"
        msg_only = f"<think>\n<msg>NEED blue platform @4,6: stuck</msg>\n</think>\n\n{act}"

        self.assertEqual(grpo.count_comm_tokens(cot_only), 0)
        self.assertGreater(grpo.count_cot_tokens(cot_only), 0)
        self.assertEqual(grpo.count_comm_tokens(cot_and_msg), grpo.count_comm_tokens(msg_only))
        self.assertGreater(grpo.count_comm_tokens(cot_and_msg), 0)
        self.assertGreater(grpo.count_cot_tokens(cot_and_msg), 0)
        self.assertEqual(grpo.count_cot_tokens(msg_only), 0)

        # Heavy spatial CoT (>400 tokens) with 0 messages must stay at comm_tokens == 0 (never saturating t_max=320),
        # and two winning RL-B episodes with identical heavy CoT must still separate on concise vs verbose <msg>.
        sc = se.load_sidecar(5)
        cfg = grpo.GRPOConfig(stage="rl_b", t_max=320)

        def make_cot_ep(eid: str, msg_text: str | None, n_steps: int = 40):
            steps_log = []
            for t in range(n_steps):
                if t == 0 and msg_text:
                    wg_txt = f"<think>\nwg@4,6 haz:0 go:wait\n<msg>{msg_text}</msg>\n</think>\n\n{act}"
                    wg_msg = msg_text
                else:
                    wg_txt = f"<think>\nwg@1,1 haz:0 go:R/walk\n</think>\n\n{act}"
                    wg_msg = None
                fb_txt = f"<think>\nfb@1,1 haz:0 go:R/walk\n</think>\n\n{act}"
                steps_log.append({
                    "t": t,
                    "wg": {"action": act, "msg": wg_msg, "text": wg_txt, "extra": "", "err": None},
                    "fb": {"action": act, "msg": None, "text": fb_txt, "extra": "", "err": None},
                })
            return {"level": 5, "episode": eid, "outcome": "success", "steps": n_steps, "steps_log": steps_log}

        ep_silent, _ = grpo.episode_outcome_from_eval(make_cot_ep("silent", None), sc, cfg)
        ep_concise, _ = grpo.episode_outcome_from_eval(make_cot_ep("concise", "DONE #1"), sc, cfg)
        ep_verbose, _ = grpo.episode_outcome_from_eval(
            make_cot_ep("verbose", "NEED blue platform @4,6: I am completely stuck here waiting for help"), sc, cfg
        )
        self.assertEqual(ep_silent.comm_tokens, 0)
        self.assertGreater(ep_silent.cot_tokens, 320)
        self.assertGreater(ep_verbose.comm_tokens, ep_concise.comm_tokens)
        self.assertLess(ep_verbose.comm_tokens, cfg.t_max)

        advs, stats = grpo.compute_group_advantages([ep_concise, ep_verbose], cfg)
        self.assertEqual(stats["eff_eligible_count"], 2)
        self.assertGreater(advs[0].a_eff, 0.0)
        self.assertLess(advs[1].a_eff, 0.0)

        # When no message was actually sent (e.g. comm="none" -> msg=None), comm_tokens stays 0 even if text has <msg>
        ep_nomsg_raw = make_cot_ep("nomsg", None, n_steps=1)
        ep_nomsg_raw["steps_log"][0]["wg"]["text"] = cot_and_msg
        ep_nomsg_raw["steps_log"][0]["wg"]["msg"] = None
        ep_nomsg, _ = grpo.episode_outcome_from_eval(ep_nomsg_raw, sc, cfg)
        self.assertEqual(ep_nomsg.comm_tokens, 0)
        self.assertEqual(ep_nomsg.n_messages, 0)

    def test_exit_milestone_prefers_gameapi_distance_and_rejects_closed_door_false_positive(self):
        sc = se.load_sidecar(7)
        ex_wg = sc["exits"]["wg"]  # [911, 863]; real gameAPI door center is ~[911, 899] (+36px vertical offset)
        mech = {"devices": [{"id": sc["devices"][0]["id"], "type": sc["devices"][0]["type"], "x": 0, "y": 0}], "groups": {}}

        # 1. Repro L07 e00 false positive: wg walking at (879.4, 860.5) near closed door (31.7px from sidecar exit,
        #    49.8px from real door) with NO gameAPI distance_to_goal -> must NOT trigger exit_wg!
        ep_legacy_closed = {
            "level": 7, "outcome": "timeout", "steps": 2,
            "steps_log": [
                {"t": 0, "mech": mech, "pos": {"wg": {"x": 879.4, "y": 860.5}, "fb": {"x": 977.0, "y": 202.8}}},
                {"t": 1, "mech": mech, "pos": {"wg": {"x": float(ex_wg[0]), "y": float(ex_wg[1])}}},  # directly on sidecar coord
            ],
        }
        hits_closed = grpo.extract_episode_milestones(ep_legacy_closed, sc)
        self.assertIsNone(hits_closed["exit_wg"])
        self.assertIsNone(hits_closed["exit_fb"])

        # 2. Legacy fallback triggers ONLY when character actually snaps to (ex_x, ex_y + 36) within <1px
        ep_legacy_entered = {
            "level": 7, "outcome": "timeout", "steps": 1,
            "steps_log": [
                {"t": 0, "mech": mech, "pos": {"wg": {"x": float(ex_wg[0]), "y": float(ex_wg[1]) + 36.0}}},
            ],
        }
        self.assertEqual(grpo.extract_episode_milestones(ep_legacy_entered, sc)["exit_wg"], 0)

        # 3. Exact gameAPI distance_to_goal takes strict priority over pos (even if pos matches ex_y+36 or mech missing)
        ep_api_priority = {
            "level": 7, "outcome": "timeout", "steps": 2,
            "steps_log": [
                {"t": 0, "mech": mech,
                 "pos": {"wg": {"x": float(ex_wg[0]), "y": float(ex_wg[1]) + 36.0}},
                 "watergirl_distance_to_goal": 40.27, "fireboy_distance_to_goal": 200.0},
                {"t": 1, "mech": None,
                 "pos": {"wg": {"x": 100.0, "y": 100.0}},
                 "watergirl_distance_to_goal": 0.0, "fireboy_distance_to_goal": 150.0},
            ],
        }
        hits_api = grpo.extract_episode_milestones(ep_api_priority, sc)
        self.assertEqual(hits_api["exit_wg"], 1)   # step 0 rejected by 40.27, step 1 accepted by 0.0 (even with mech=None)
        self.assertIsNone(hits_api["exit_fb"])

        # 4. Also honors distance_to_goal on `final` snapshot
        ep_final = {
            "level": 7, "outcome": "death", "steps": 1,
            "steps_log": [{"t": 0, "mech": mech, "watergirl_distance_to_goal": 50.0, "fireboy_distance_to_goal": 80.0}],
            "final": {"t": 1, "mech": mech, "watergirl_distance_to_goal": 0.0, "fireboy_distance_to_goal": 80.0},
        }
        self.assertEqual(grpo.extract_episode_milestones(ep_final, sc)["exit_wg"], 1)


    def test_single_exit_requires_live_character_contact_and_a_fully_raised_matching_door(self):
        sidecar = se.load_sidecar(3)

        def snapshot(opened, up, alive=True, dying=False):
            return {
                "mech": {"doors": {"door1": {"open": opened, "up": up}}},
                "pos": {"fb": {"x": 383, "y": 540, "alive": alive}},
                "dying": {"fb": dying},
                "fireboy_distance_to_goal": 39.0,
            }

        ep = {"level": 3, "outcome": "timeout", "steps_log": [
            snapshot(True, False), snapshot(False, True), snapshot(True, True, alive=False),
            snapshot(True, True, dying=True), snapshot(True, True), snapshot(True, True),
        ]}
        legacy, _ = grpo.episode_outcome_from_eval(ep, sidecar, grpo.GRPOConfig())
        self.assertEqual(legacy.r_task, 0)
        cfg = grpo.GRPOConfig(count_open_exits=True)
        outcome, info = grpo.episode_outcome_from_eval(ep, sidecar, cfg)
        self.assertEqual(info["first_hit"]["exit_fb"], 4)
        self.assertIsNone(info["first_hit"]["exit_wg"])
        self.assertEqual(outcome.r_task, 1)
        self.assertEqual(info["completion_bonus"], 0)

        ep["final"] = {"mech": {"doors": {"door2": {"open": True, "up": True}}},
                       "pos": {"wg": {"x": 864, "y": 541, "alive": True}}}
        outcome, info = grpo.episode_outcome_from_eval(ep, sidecar, cfg)
        self.assertEqual(info["first_hit"]["exit_wg"], 6)
        self.assertEqual(outcome.r_task, 2)
        self.assertEqual(info["completion_bonus"], 0)
        ep["outcome"] = "success"
        outcome, info = grpo.episode_outcome_from_eval(ep, sidecar, cfg)
        self.assertEqual(info["first_hit"]["exit_fb"], 4)
        self.assertEqual(outcome.r_task, 4)
        self.assertEqual(info["completion_bonus"], 2)


class TestTorchDualBucketLossAndUpdate(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(0)

    def test_action_grammar_masked_logprobs_and_deterministic_exclusion(self):
        torch = self.torch
        logits = torch.randn(6, 10)
        target_ids = torch.tensor([1, 2, 3, 4, 5, 9])
        mask_ids = torch.tensor([
            [-1, -1, -1],
            [-1, -1, -1],
            [3, -1, -1],
            [4, 5, 6],
            [4, 5, 6],
            [-1, -1, -1],
        ])
        logp, n_allowed = grpo.masked_token_logprobs(logits, target_ids, mask_ids)
        self.assertAlmostEqual(float(logp[2].item()), 0.0, places=6)
        self.assertEqual(n_allowed.tolist(), [0, 0, 1, 3, 3, 0])

        action_w, think_w = grpo.build_bucket_masks(6, action_start_idx=2, n_allowed=n_allowed,
                                                    has_msg=True, cfg=grpo.GRPOConfig())
        self.assertEqual(think_w.tolist(), [1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(action_w.tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

        # Non-unit temperature matches log_softmax((logits + mask) / T) across both think and action rows
        temp = 0.6
        lp_t, _ = grpo.masked_token_logprobs(logits, target_ids, mask_ids, temperature=temp)
        lp_scaled, _ = grpo.masked_token_logprobs(logits / temp, target_ids, mask_ids, temperature=1.0)
        self.assertTrue(torch.allclose(lp_t, lp_scaled, atol=1e-6))
        self.assertFalse(torch.allclose(lp_t, logp, atol=1e-3))
        with self.assertRaises(ValueError):
            grpo.masked_token_logprobs(logits, target_ids, mask_ids, temperature=0.0)
        with self.assertRaises(ValueError):
            grpo.GRPOConfig(temperature=0.0)

    def test_eff_advantage_strictly_isolated_from_action_gradients(self):
        torch = self.torch
        cfg = grpo.GRPOConfig(stage="rl_b", beta_action=0.0, beta_think=0.0)
        logits = torch.randn(6, 12, requires_grad=True)
        target_ids = torch.tensor([1, 2, 3, 4, 5, 6])
        mask_ids = torch.tensor([
            [-1, -1, -1],
            [-1, -1, -1],
            [3, -1, -1],
            [4, 5, 6],
            [4, 5, 6],
            [-1, -1, -1],
        ])
        with torch.no_grad():
            logp_old, _ = grpo.masked_token_logprobs(logits.detach(), target_ids, mask_ids)
            logp_ref = logp_old.clone()

        loss, _ = grpo.step_grpo_loss(
            logits, target_ids, mask_ids, logp_old, logp_ref,
            action_start_idx=2, has_msg=True, a_task=0.0, a_eff=0.5, cfg=cfg,
        )
        loss.backward()
        self.assertGreater(float(logits.grad[:2].abs().sum().item()), 1e-4)
        self.assertAlmostEqual(float(logits.grad[2:].abs().sum().item()), 0.0, places=7)

    def test_step_accumulation_matches_hierarchical_group_loss(self):
        torch = self.torch
        cfg = grpo.GRPOConfig(stage="rl_b", beta_action=0.02, beta_think=0.005, lambda_msg=1.5)
        eps = [
            _make_ep("ep0", 12.0, True, comm_tokens=30, n_act=2, n_thk=2.0),
            _make_ep("ep1", 12.0, True, comm_tokens=90, n_act=4, n_thk=2.0 + 2.0 * cfg.silent_think_weight),
        ]
        advs, _ = grpo.compute_group_advantages(eps, cfg)
        scales = grpo.plan_episode_scales(eps, cfg)
        adv_map = {a.episode_id: a for a in advs}

        mask_ids = torch.tensor([[-1, -1], [-1, -1], [0, 1], [0, 1]])
        step_specs = [
            ("ep0", True, torch.randn(4, 6), torch.tensor([2, 3, 0, 1])),
            ("ep1", False, torch.randn(4, 6), torch.tensor([4, 5, 1, 0])),
            ("ep1", True, torch.randn(4, 6), torch.tensor([2, 4, 0, 0])),
        ]
        ref_logits = [torch.randn(4, 6) for _ in step_specs]

        accum_total = 0.0
        ep_act_sums = {"ep0": 0.0, "ep1": 0.0}
        ep_thk_sums = {"ep0": 0.0, "ep1": 0.0}
        for (eid, has_msg, log_t, tgt), log_r in zip(step_specs, ref_logits):
            logp_old, _ = grpo.masked_token_logprobs(log_t.detach(), tgt, mask_ids)
            logp_ref, _ = grpo.masked_token_logprobs(log_r, tgt, mask_ids)
            a = adv_map[eid]
            a_den, t_den = scales[eid]
            loss, _ = grpo.step_grpo_loss(
                log_t, tgt, mask_ids, logp_old, logp_ref,
                action_start_idx=2, has_msg=has_msg, a_task=a.a_task, a_eff=a.a_eff,
                cfg=cfg, action_denom=a_den, think_denom=t_den,
            )
            accum_total += float(loss.item())
            _, m = grpo.step_grpo_loss(
                log_t, tgt, mask_ids, logp_old, logp_ref,
                action_start_idx=2, has_msg=has_msg, a_task=a.a_task, a_eff=a.a_eff,
                cfg=cfg, action_denom=1.0, think_denom=1.0,
            )
            ep_act_sums[eid] += m["loss_action"]
            ep_thk_sums[eid] += m["loss_think"]

        expected_act = 0.5 * (ep_act_sums["ep0"] / eps[0].n_action_tokens + ep_act_sums["ep1"] / eps[1].n_action_tokens)
        expected_thk = 0.5 * (ep_thk_sums["ep0"] / eps[0].n_think_tokens_weighted + ep_thk_sums["ep1"] / eps[1].n_think_tokens_weighted)
        expected = expected_act + cfg.lambda_msg * expected_thk
        self.assertAlmostEqual(accum_total, expected, places=5)

    def test_batched_update_matches_scalar_with_variable_prompts_and_masks(self):
        from types import SimpleNamespace
        from train_grpo import _make_forward_fn

        torch = self.torch

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Parameter(torch.arange(64, dtype=torch.float32).view(8, 8).sin())
                self.calls = []

            def forward(self, input_ids, attention_mask, logits_to_keep, use_cache):
                self.calls.append(len(input_ids))
                return SimpleNamespace(logits=self.table[input_ids[:, -logits_to_keep:]])

        def step(eid, prompt, target):
            ids = torch.tensor([prompt + target])
            item = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            mask = torch.tensor([[-1, -1]] * (len(target) - 2) + [[0, 1], [1, 2]])
            return grpo.TokenizedStep(eid, "fb", 0, item, torch.tensor(target), mask,
                                      len(target) - 2, True, 1, 2, float(len(target) - 2))

        eps = [_make_ep("a", 1, False, n_act=4, n_thk=3), _make_ep("b", 2, False, n_act=2, n_thk=1)]
        data = {"a": [step("a", [5, 3, 2, 7], [2, 1, 2]), step("a", [2], [5, 4, 0, 1])],
                "b": [step("b", [1, 3, 5], [7, 0, 2])]}
        ref = Policy()
        with torch.no_grad():
            ref.table.mul_(0.8)

        def update(batch):
            policy = Policy()
            metrics = grpo.grpo_update_group(
                policy, ref, torch.optim.SGD(policy.parameters(), lr=0.05), eps, data,
                grpo.GRPOConfig(temperature=0.8), device="cpu", ppo_epochs=2,
                forward_fn=_make_forward_fn("cpu", False), update_batch_size=batch,
            )
            return policy, metrics

        scalar, reference = update(1)
        for size in (2, 8):
            batched, metrics = update(size)
            self.assertIn(min(size, 3), batched.calls)
            torch.testing.assert_close(scalar.table, batched.table)
            torch.testing.assert_close(scalar.table.grad, batched.table.grad)
            for key in ("grad_norm", "loss_total", "kl_action", "kl_think", "n_steps"):
                self.assertAlmostEqual(reference[key], metrics[key], places=6)

    def test_grpo_update_group_end_to_end_and_zero_adv_skip(self):
        torch = self.torch

        class TinyPolicy(torch.nn.Module):
            def __init__(self, n_t=4, vocab=8):
                super().__init__()
                self.table = torch.nn.Parameter(torch.zeros(2, n_t, vocab))

            def forward(self, idx):
                return self.table[idx]

        policy = TinyPolicy()
        ref = TinyPolicy()
        opt = torch.optim.SGD(policy.parameters(), lr=0.5)
        cfg = grpo.GRPOConfig(stage="rl_b", beta_action=0.01, beta_think=0.002, eps_eff=0.5)
        mask_ids = torch.tensor([[-1, -1], [-1, -1], [0, 1], [0, 1]])

        def fwd(m, item, n_t):
            return m(item["idx"])

        # Same R_task (win), ep0 concise (30 tok) vs ep1 verbose (150 tok) -> ep0 think target prob must increase!
        eps = [
            _make_ep("ep0", 12.0, True, comm_tokens=30, n_act=2, n_thk=2.0),
            _make_ep("ep1", 12.0, True, comm_tokens=150, n_act=2, n_thk=2.0),
        ]
        tok_by_ep = {
            "ep0": [grpo.TokenizedStep("ep0", "wg", 0, {"idx": 0}, torch.tensor([2, 3, 0, 1]),
                                       mask_ids, 2, True, 30, 2, 2.0)],
            "ep1": [grpo.TokenizedStep("ep1", "wg", 0, {"idx": 1}, torch.tensor([4, 5, 1, 0]),
                                       mask_ids, 2, True, 150, 2, 2.0)],
        }

        res = grpo.grpo_update_group(policy, ref, opt, eps, tok_by_ep, cfg, device="cpu", ppo_epochs=2, forward_fn=fwd)
        self.assertFalse(res["skipped_zero_adv"])
        self.assertGreater(res["grad_norm"], 0.0)
        # Concise episode's think tokens (2, 3) got positive advantage; verbose (4, 5) got negative
        self.assertGreater(float(policy.table[0, 0, 2].item()), 0.0)
        self.assertLess(float(policy.table[1, 0, 4].item()), 0.0)
        # Action logits (positions 2, 3) had a_task == 0 -> must remain untouched (0.0)!
        self.assertAlmostEqual(float(policy.table[:, 2:, :].abs().sum().item()), 0.0, places=6)

        # Tied zero-failure group -> early skip
        tied = [_make_ep("f0", 0.0, False, comm_tokens=0), _make_ep("f1", 0.0, False, comm_tokens=80)]
        skip_res = grpo.grpo_update_group(policy, ref, opt, tied, {}, cfg, device="cpu", forward_fn=fwd)
        self.assertTrue(skip_res["skipped_zero_adv"])

        # Non-unit temperature consistency across cached logp_old/logp_ref and live logp_theta (KL == 0 on epoch 1)
        p_t = TinyPolicy()
        r_t = TinyPolicy()
        with torch.no_grad():
            p_t.table.copy_(torch.randn_like(p_t.table))
            r_t.table.copy_(p_t.table)
        cfg_t = grpo.GRPOConfig(stage="rl_b", beta_action=0.02, beta_think=0.02, eps_eff=0.5, temperature=0.6)
        res_t = grpo.grpo_update_group(
            p_t, r_t, torch.optim.SGD(p_t.parameters(), lr=0.1), eps, tok_by_ep, cfg_t,
            device="cpu", ppo_epochs=1, forward_fn=fwd,
        )
        self.assertAlmostEqual(res_t["kl_action"], 0.0, places=6)
        self.assertAlmostEqual(res_t["kl_think"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
