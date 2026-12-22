from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ccg10  # noqa: E402
import sema_format as sf  # noqa: E402


class _MockTokenizer:
    """Minimal deterministic tokenizer mirroring Qwen3.5-VL's CCG-10 branching."""

    def __init__(self) -> None:
        self._id: dict[str, int] = {}

    def _tok(self, s: str) -> int:
        if s not in self._id:
            self._id[s] = len(self._id)
        return self._id[s]

    def encode(self, text: str) -> list[int]:
        # Split into fixed 12-token prefix + spaced chunks (matching Qwen3.5-VL behavior)
        prefix = "<|action_start|>0 0 0 ;"
        assert text.startswith(prefix)
        rest = text[len(prefix):]
        # 12 deterministic prefix tokens
        toks = [self._tok(f"P{i}") for i in range(12)]
        end_tag = "<|action_end|>"
        assert rest.endswith(end_tag)
        body = rest[:-len(end_tag)]
        for ch in body.split(" "):
            if ch == "":
                continue
            toks.append(self._tok(" " + ch))
        toks.append(self._tok(end_tag))
        return toks


class TestCCG10(unittest.TestCase):
    def test_exact_format_and_zero_jump_lock(self):
        self.assertEqual(len(ccg10.CCG10_STRINGS), 10)
        self.assertEqual(len(set(ccg10.CCG10_STRINGS)), 10)
        # IDLE matches exact GameScaling NOOP_ACTION_TEXT
        self.assertEqual(
            ccg10.ccg10_string(0),
            "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>",
        )
        # No jump action keeps W held in final slot s6
        for aid, slots in enumerate(ccg10.CCG10_SLOTS):
            self.assertFalse(
                ccg10.has_prohibit_jump_lock_risk(slots),
                f"Action {ccg10.CCG10_NAMES[aid]} risks locking prohibitJump",
            )
            self.assertEqual(ccg10.parse_ccg10_id(ccg10.ccg10_string(aid)), aid)

    def test_mirror_group_closure(self):
        expected = {0: 0, 5: 5, 1: 2, 2: 1, 3: 4, 4: 3, 6: 7, 7: 6, 8: 9, 9: 8}
        for aid in range(10):
            m = ccg10.mirror_action_id(aid)
            self.assertEqual(m, expected[aid])
            self.assertEqual(ccg10.mirror_action_id(m), aid)
            self.assertEqual(
                sf.mirror_action(ccg10.ccg10_string(aid)),
                ccg10.ccg10_string(m),
            )

    def test_trie_jump_ahead_and_closed_form_probs(self):
        tok = _MockTokenizer()
        trie = ccg10.CCG10TokenTrie(tok.encode)
        info = trie.verify_structure()
        self.assertEqual(info["num_actions"], 10)
        self.assertEqual(info["common_prefix_len"], 12)
        self.assertLessEqual(info["max_branches"], 2)
        self.assertTrue(info["zero_jump_lock_risk"])

        chunk, node = trie.jump_ahead(())
        self.assertEqual(len(chunk), 12)
        self.assertIsNotNone(node)
        self.assertEqual(len(node.children), 4)  # {' ;', ' W', ' A', ' D'}

        # Uniform probability at every branch sums to exactly 1.0
        probs = trie.action_probs(
            lambda prefix, tids: [math.log(1.0 / len(tids))] * len(tids)
        )
        self.assertEqual(len(probs), 10)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertAlmostEqual(probs[0], 0.25, places=9)  # IDLE = 1/4
        for aid in range(1, 10):
            self.assertAlmostEqual(probs[aid], 1.0 / 12.0, places=9)

    def test_gamescaling_parse_action_compat(self):
        gs_path = ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"
        if not gs_path.exists():
            self.skipTest("third_party GameScaling not installed")
        sys.path.insert(0, str(ROOT / "third_party" / "GameScaling" / "src"))
        try:
            from gamescaling.action import parse_action
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"gamescaling.action unavailable: {exc}")
        for aid, text in enumerate(ccg10.CCG10_STRINGS):
            act = parse_action(text)
            self.assertTrue(act.parsed, f"Failed to parse {ccg10.CCG10_NAMES[aid]}: {text}")
            self.assertEqual(len(act.dropped), 0)
            self.assertEqual(act.mouse, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
