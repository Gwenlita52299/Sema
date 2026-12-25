from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party" / "GameScaling"))
import ccg10  # noqa: E402
import sema_format as sf  # noqa: E402

S3 = "THUSI-Lab/GameScaling-0.8B-S3"
THINK, THINK_END, SEP, EOS = "<think>", "</think>", "\n\n", "<|im_end|>"


class PieceTokenizer:
    """Longest-match tokenizer over the pieces the real GameScaling-0.8B-S3 tokenizer uses for these strings.

    RealTokenizerTest checks that it splits all ten actions exactly like the real one."""
    PIECES = ["<", "|", "action", "_start", "_end", ">", "0", " ", " ;", " A", " D", " W", " <|",
              THINK, THINK_END, SEP, EOS, "a", "b", ";", "A", "D", "W", "\n", "<image>"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out, i = [], 0
        while i < len(text):
            p = max((p for p in self.PIECES if text.startswith(p, i)), key=len)
            out.append(self.PIECES.index(p))
            i += len(p)
        return out

    def decode(self, ids) -> str:
        return "".join(self.PIECES[i] for i in ids)


def real_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(S3, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise unittest.SkipTest(f"{S3} tokenizer is not in the local cache: {type(exc).__name__}")


class TestStrings(unittest.TestCase):
    def test_bytes_of_every_action(self):
        self.assertEqual(ccg10.CCG10_STRINGS, tuple(f"<|action_start|>{b}<|action_end|>" for b in (
            "0 0 0 ; ; ; ; ; ; ",
            "0 0 0 ; A ; A ; A ; A ; A ; A",
            "0 0 0 ; D ; D ; D ; D ; D ; D",
            "0 0 0 ; A ; A ; A ; ; ; ",
            "0 0 0 ; D ; D ; D ; ; ; ",
            "0 0 0 ; W ; W ; ; ; ; ",
            "0 0 0 ; W A ; W A ; A ; A ; A ; A",
            "0 0 0 ; W D ; W D ; D ; D ; D ; D",
            "0 0 0 ; A ; A ; A ; W A ; W A ; A",
            "0 0 0 ; D ; D ; D ; W D ; W D ; D",
        )))

    def test_idle_is_upstream_noop_and_all_parse_back(self):
        from gamescaling.action import NOOP_ACTION_TEXT, Action, parse_action
        self.assertEqual(ccg10.ccg10_string(0).encode(), NOOP_ACTION_TEXT.encode())
        for aid, text in enumerate(ccg10.CCG10_STRINGS):
            act = parse_action(text)
            self.assertTrue(act.parsed, text)
            self.assertEqual(act.steps, [s.split() for s in ccg10.CCG10_SLOTS[aid]])
            self.assertEqual((act.dropped, act.mouse, act.truncated), ([], (0.0, 0.0, 0.0), False))
        # upstream's own renderer writes two spaces around an empty group: same keys, other bytes
        two = Action(steps=[[] for _ in range(6)]).to_text()
        self.assertIn(" ;  ; ", two)
        self.assertEqual(parse_action(two).steps, parse_action(NOOP_ACTION_TEXT).steps)
        self.assertIsNone(ccg10.parse_ccg10_id(two))

    def test_no_action_holds_jump_in_the_last_slot(self):
        for aid, slots in enumerate(ccg10.CCG10_SLOTS):
            self.assertFalse(ccg10.has_prohibit_jump_lock_risk(slots), ccg10.CCG10_NAMES[aid])
            self.assertEqual(ccg10.parse_ccg10_id(ccg10.ccg10_string(aid)), aid)

    def test_mirror_group_closure(self):
        expected = {0: 0, 5: 5, 1: 2, 2: 1, 3: 4, 4: 3, 6: 7, 7: 6, 8: 9, 9: 8}
        for aid in range(10):
            m = ccg10.mirror_action_id(aid)
            self.assertEqual(m, expected[aid])
            self.assertEqual(sf.mirror_action(ccg10.ccg10_string(aid)), ccg10.ccg10_string(m))


class TestTrie(unittest.TestCase):
    def check_structure(self, trie):
        info = trie.verify_structure()
        self.assertEqual(info["common_prefix_len"], 12)
        self.assertEqual(info["branch_positions"], [12, 13, 18])
        self.assertEqual(info["max_branches"], 2)
        self.assertEqual(info["token_lengths"], [22, 29, 29, 25, 25, 24, 31, 31, 31, 31])
        self.assertEqual(len(trie.jump_ahead(())[1].children), 4)

    def test_structure_and_closed_form_probabilities(self):
        trie = ccg10.CCG10TokenTrie(PieceTokenizer().encode)
        self.check_structure(trie)
        probs = trie.action_probs(lambda prefix, tids: [math.log(1.0 / len(tids))] * len(tids))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertAlmostEqual(probs[0], 0.25, places=9)
        for aid in range(1, 10):
            self.assertAlmostEqual(probs[aid], 1.0 / 12.0, places=9)

    def test_real_tokenizer(self):
        tok, mock = real_tokenizer(), PieceTokenizer()
        gate, think_end = ccg10.build_gate(tok)
        self.check_structure(gate.trie)
        for text in ccg10.CCG10_STRINGS:
            self.assertEqual([tok.decode([i]) for i in tok.encode(text, add_special_tokens=False)],
                             [mock.decode([i]) for i in mock.encode(text)])
        self.assertEqual(tok.encode(sf.THINK_EMPTY, add_special_tokens=False)[2:], [think_end, gate.sep_id])


class TestGate(unittest.TestCase):
    def setUp(self):
        self.tok = PieceTokenizer()

    def accepts(self, separator: str, text: str) -> bool:
        gate, _ = ccg10.build_gate(self.tok, separator)
        tail: list[int] = []
        for tid in self.tok.encode(text):
            if tid not in gate.allowed(tail):
                return False
            tail.append(tid)
        return gate.action_id(tail) is not None and gate.allowed(tail) == ()

    def test_blank_line_before_the_action(self):
        for text in ccg10.CCG10_STRINGS:
            self.assertEqual([self.accepts(s, SEP + text) for s in ccg10.SEPARATORS], [True, True, False])
            self.assertEqual([self.accepts(s, text) for s in ccg10.SEPARATORS], [True, False, True])

    def test_everything_else_is_rejected(self):
        a = ccg10.ccg10_string(1)
        for text in (SEP + SEP + a, "\n" + a, " " + a, "a" + a, SEP + "a" + a, a + a, a + SEP,
                     "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>",
                     "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>", SEP, a[:-1]):
            self.assertFalse(self.accepts("optional", text), text)


def tiny_model(seed: int, vocab: int):
    """A random 4-layer Qwen3.5 (the checkpoint's architecture: 3 recurrent layers + 1 attention layer)."""
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16,
                         linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4,
                         layer_types=["linear_attention"] * 3 + ["full_attention"],
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5,
                                              mrope_interleaved=True, mrope_section=[2, 1, 1])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[], patch_size=4, num_position_embeddings=16),
        image_token_id=PieceTokenizer.PIECES.index("<image>"))
    torch.manual_seed(seed)
    return Qwen3_5ForConditionalGeneration(cfg).to(torch.float64).eval()


class TestJumpAheadDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
            cls.tok = PieceTokenizer()
            cls.vocab = len(cls.tok.PIECES)
            cls.models = [tiny_model(s, cls.vocab) for s in range(2)]
        except ImportError as exc:
            raise unittest.SkipTest(f"torch/transformers: {exc}")
        cls.eos = [cls.tok.PIECES.index(EOS)]

    def prompts(self):
        import torch
        for text in ("aab<think>", "b0 0a;<think>ab", "a A D W b<think>\n"):
            ids = torch.tensor([self.tok.encode(text)])
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        # an 8x8-patch picture = 16 image tokens: positions after it need the model's M-RoPE offset
        ids = torch.tensor([self.tok.encode("ab" + "<image>" * 16 + "ba<think>")])
        yield {"input_ids": ids, "attention_mask": torch.ones_like(ids),
               "mm_token_type_ids": (ids == self.tok.PIECES.index("<image>")).long(),
               "image_grid_thw": torch.tensor([[1, 8, 8]]),
               "pixel_values": torch.arange(64 * 96, dtype=torch.float64).reshape(64, 96).sin()}

    def run_both(self, model, inputs, sep, **kw):
        import torch
        gate, end = ccg10.build_gate(self.tok, sep)
        with torch.inference_mode():
            return [ccg10.generate_ccg10(model, inputs, gate, end, self.eos, jump_ahead=j, **kw) for j in (True, False)]

    @staticmethod
    def force_think_end(end, after):
        """The random models rarely write </think> themselves: make them do so after `after` tokens."""
        def hook(ids, logits):
            if len(ids) >= after:
                logits = logits.clone()
                logits[end] = 1e9
            return logits
        return hook

    def test_same_tokens_as_one_by_one(self):
        end = self.tok.PIECES.index(THINK_END)
        seen, done = set(), 0
        for model in self.models:
            for inputs in self.prompts():
                for sep in ccg10.SEPARATORS:
                    for temp, seed in [(0.0, None)] + [(1.0, s) for s in range(3)]:
                        (a, sa), (b, sb) = self.run_both(model, inputs, sep, temperature=temp, seed=seed,
                                                         max_new_tokens=64, score_hook=self.force_think_end(end, 3))
                        self.assertEqual(a, b)
                        self.assertEqual(sa["action_id"], sb["action_id"])
                        if sa["action_id"] is None:                # EOS was sampled inside the reasoning
                            continue
                        done += 1
                        seen.add(sa["action_id"])
                        text = self.tok.decode(a[a.index(end) + 1:])
                        self.assertEqual(text.removeprefix(SEP), ccg10.ccg10_string(sa["action_id"]))
                        self.assertEqual(sa["action_forwards"], sa["decisions"])
                        self.assertLessEqual(sa["decisions"], 2 + (sep == "optional"))
                        self.assertGreater(sb["action_forwards"], 20)
        self.assertGreater(done, 40)
        self.assertGreaterEqual(len(seen), 5)

    def test_greedy_equals_generate_with_the_mask(self):
        import torch
        from transformers import LogitsProcessorList
        end = self.tok.PIECES.index(THINK_END)
        for sep in ccg10.SEPARATORS:
            gate, _ = ccg10.build_gate(self.tok, sep)
            for model in self.models:
                for inputs in self.prompts():
                    more = {k: v for k, v in inputs.items() if k in ("image_grid_thw", "pixel_values")}
                    if more:
                        more["mm_token_type_ids"] = torch.nn.functional.pad(inputs["mm_token_type_ids"], (0, 1))
                    ids = torch.cat([inputs["input_ids"], torch.tensor([[end]])], 1)      # reasoning is over
                    n = ids.shape[1] - 1
                    proc = ccg10.make_ccg10_logits_processor(gate, end, self.eos, prompt_len=n)
                    with torch.inference_mode():
                        ref = model.generate(input_ids=ids, **more, attention_mask=torch.ones_like(ids), do_sample=False,
                                             max_new_tokens=64, eos_token_id=self.eos, pad_token_id=self.eos[0],
                                             logits_processor=LogitsProcessorList([proc]))[0, n:].tolist()
                    (a, st), _ = self.run_both(model, inputs, sep, max_new_tokens=64,
                                               score_hook=self.force_think_end(end, 0))
                    self.assertEqual(ref, a + self.eos)
                    self.assertIsNotNone(st["action_id"])

    def test_length_limit_and_eos(self):
        end = self.tok.PIECES.index(THINK_END)
        inputs = next(iter(self.prompts()))
        for cap in (1, 2, 5, 14, 20):
            (a, sa), (b, _) = self.run_both(self.models[0], inputs, "required", max_new_tokens=cap,
                                            score_hook=self.force_think_end(end, 0))
            self.assertEqual(a, b)
            self.assertEqual((len(a), sa["finish"], sa["action_id"]), (cap, "length", None))

        def eos_now(ids, logits):
            logits = logits.clone()
            logits[self.eos[0]] = 1e9
            return logits
        (a, sa), _ = self.run_both(self.models[0], inputs, "required", score_hook=eos_now)
        self.assertEqual((a, sa["finish"], sa["action_id"]), (self.eos, "stop", None))

    def test_close_think_always_gives_an_action(self):
        """The smoke run's first real step: 256 tokens of reasoning, no </think>, so no action at all."""
        import torch
        end = self.tok.PIECES.index(THINK_END)
        inputs = next(iter(self.prompts()))

        def never(ids, logits):
            logits = logits.clone()
            logits[[end, *self.eos]] = float("-inf")
            return logits

        def eos_now(ids, logits):
            logits = logits.clone()
            logits[self.eos[0] if len(ids) == 3 else 0] = 1e9
            return logits
        for sep in ccg10.SEPARATORS:
            for hook in (never, eos_now):
                (_, cut), _ = self.run_both(self.models[0], inputs, sep, max_new_tokens=64, score_hook=hook)
                self.assertEqual((cut["action_id"], cut["think_closed"]), (None, False))
                for temp, seed in ((0.0, None), (1.0, 1)):
                    (a, sa), (b, _) = self.run_both(self.models[0], inputs, sep, max_new_tokens=64, score_hook=hook,
                                                    temperature=temp, seed=seed, close_think=True)
                    self.assertEqual(a, b)
                    self.assertLessEqual(len(a), 64)
                    self.assertEqual((sa["finish"], sa["think_closed"], a.count(end)), ("stop", True, 1))
                    self.assertIn(sa["action_id"], range(10))
        # A reasoning that ends by itself is not touched.
        for torch_seed in range(3):
            torch.manual_seed(torch_seed)
            kw = dict(max_new_tokens=128, temperature=1.0, seed=torch_seed, score_hook=self.force_think_end(end, 3))
            (a, sa), _ = self.run_both(self.models[0], inputs, "required", **kw)
            (b, sb), _ = self.run_both(self.models[0], inputs, "required", close_think=True, **kw)
            if sa["action_id"] is not None:
                self.assertEqual((a, sb["think_closed"]), (b, False))


class TestEvalAndServe(unittest.TestCase):
    def test_request_field(self):
        import eval_sema as E
        args = E.parse_args([])
        self.assertEqual(args.action_space, "ccg10")       # the v3 prompt, which is the default now, asks for CCG-10
        self.assertNotIn("action_space", E.request_body([], "/model", 1.0, 8))
        self.assertEqual(E.request_body([], "/model", 1.0, 8, action_space="ccg10")["action_space"], "ccg10")
        text, _, _ = E.NoopPolicy()([{"role": "system", "content": ""}])
        self.assertEqual(text, sf.THINK_EMPTY.replace("\n\n<", "\n<", 1) + ccg10.ccg10_string(0))


if __name__ == "__main__":
    unittest.main()
