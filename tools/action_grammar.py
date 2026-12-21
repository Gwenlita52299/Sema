"""Sampling-time action mask for GameScaling's <|action_start|> format (SEMA per-role action space).

After the model closes its reasoning (``</think>``) the continuation is constrained to

    <ws>* <|action_start|> 0 0 0 ; G ; G ; G ; G ; G ; G <|action_end|>

where each group G is empty or holds 1-4 keys from KEYS separated by spaces (mouse fixed at 0). Free text
inside <think> is unconstrained. The constraint is applied token-by-token by checking, with a partial
regex match, which vocabulary tokens keep the generated tail a viable prefix of that language.

Both SEMA roles emit the same model-space keys (W/A/D; the env maps Fireboy's to arrows), so one
grammar serves both agents.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

import regex  # supports partial matching; a transformers dependency

THINK_END = "</think>"
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"


def action_pattern(keys: Iterable[str]) -> str:
    k = "(?:" + "|".join(sorted({regex.escape(x) for x in keys}, key=len, reverse=True)) + ")"
    # whitespace runs are capped so a sampler cannot pad an action with spaces until max_tokens
    group = rf" {{0,3}}(?:{k}(?: {{1,3}}{k}){{0,3}})? {{0,3}}"
    return (rf"\s{{0,4}}{regex.escape(ACTION_START)}0 {{1,3}}0 {{1,3}}0 {{0,3}};"
            rf"(?:{group};){{5}}{group}{regex.escape(ACTION_END)}")


class ActionGrammar:
    """Vocabulary-indexed checker: which token ids may follow a given generated tail."""

    _MAX_CACHE = 16384

    def __init__(self, token_strings: list[str], keys: Iterable[str] = ("W", "A", "D")):
        self.pattern = regex.compile(action_pattern(keys))
        body_chars = set(" \t\n;0" + "".join(keys))
        charset = body_chars | set(ACTION_START + ACTION_END)
        # Anchor prefixes covering every grammar position where ACTION_START / ACTION_END
        # (or substrings thereof) can appear, pruning English words formed from letters in
        # "<|action_start|>" / "<|action_end|>" once at init instead of scanning them every step.
        tag_anchors = [""]
        tag_anchors.extend(ACTION_START[:i] for i in range(1, len(ACTION_START)))
        tag_anchors.extend(
            f"{ACTION_START}{p}"
            for p in (
                "", "0", "0 ", "0 0", "0 0 ", "0 0 0", "0 0 0 ",
                "0 0 0 ;", "0 0 0 ;;", "0 0 0 ;;;", "0 0 0 ;;;;", "0 0 0 ;;;;;", "0 0 0 ;;;;;;",
            )
        )
        tag_anchors.extend(f"{ACTION_START}0 0 0 ;;;;;;{ACTION_END[:i]}" for i in range(1, len(ACTION_END)))

        self.buckets: dict[str, list[tuple[int, str]]] = defaultdict(list)
        singles = set()
        for tid, s in enumerate(token_strings):
            if not s or not (set(s) <= charset):
                continue
            if not (set(s) <= body_chars) and not any(self.viable(a + s) for a in tag_anchors):
                continue
            self.buckets[s[0]].append((tid, s))
            if len(s) == 1:
                singles.add(s)
        # Every grammar character must exist as a 1-char token, otherwise a viable prefix could be a dead end.
        need = set(ACTION_START + ACTION_END + ";0 " + "".join(keys))
        self.missing_chars = sorted(need - singles)
        self._allowed_cache: dict[str, tuple[int, ...]] = {}
        self._complete_cache: dict[str, bool] = {}

    def viable(self, text: str) -> bool:
        return self.pattern.fullmatch(text, partial=True) is not None

    def complete(self, text: str) -> bool:
        hit = self._complete_cache.get(text)
        if hit is not None:
            return hit
        res = self.pattern.fullmatch(text) is not None
        if len(self._complete_cache) >= self._MAX_CACHE:
            self._complete_cache.clear()
        self._complete_cache[text] = res
        return res

    def allowed_tuple(self, tail: str) -> tuple[int, ...]:
        """Cached tuple of token ids that keep `tail` (text generated after </think>) a viable prefix."""
        hit = self._allowed_cache.get(tail)
        if hit is not None:
            return hit
        out: list[int] = []
        for ch, lst in self.buckets.items():
            if not self.viable(tail + ch):
                continue
            for tid, s in lst:
                if self.viable(tail + s):
                    out.append(tid)
        res = tuple(out)
        if len(self._allowed_cache) >= self._MAX_CACHE:
            self._allowed_cache.clear()
        self._allowed_cache[tail] = res
        return res

    def allowed(self, tail: str) -> list[int]:
        """Token ids that keep `tail` (text generated after </think>) a viable prefix."""
        return list(self.allowed_tuple(tail))


def constrained_tail(generated_text: str) -> str | None:
    """Text after the last </think>, or None while still reasoning (unconstrained)."""
    i = generated_text.rfind(THINK_END)
    return None if i < 0 else generated_text[i + len(THINK_END):]


def make_logits_processor(grammar: ActionGrammar, decode: Callable[[list[int]], str], prompt_len: int,
                          eos_ids: list[int]):
    """transformers LogitsProcessor enforcing the grammar after </think> for any batch size >= 1."""
    import torch
    from transformers import LogitsProcessor

    eos_tuple = tuple(eos_ids)

    class _P(LogitsProcessor):
        def __init__(self) -> None:
            self._idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
            self._cache_dev: torch.device | None = None
            self._prev_len: int = -1
            self._done_rows: list[bool] = []

        def _get_idx(self, ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
            if self._cache_dev != device:
                self._idx_cache.clear()
                self._cache_dev = device
            t = self._idx_cache.get(ids)
            if t is None:
                t = torch.tensor(ids, device=device, dtype=torch.long)
                if len(self._idx_cache) >= 4096:
                    self._idx_cache.clear()
                self._idx_cache[ids] = t
            return t

        def __call__(self, input_ids, scores):
            seq_len = int(input_ids.shape[1])
            if seq_len <= prompt_len:
                self._prev_len = seq_len
                self._done_rows = []
                return scores

            bsz = int(input_ids.shape[0])
            if seq_len != self._prev_len + 1 or len(self._done_rows) != bsz:
                self._done_rows = [False] * bsz
            self._prev_len = seq_len

            # Single GPU->CPU sync for the whole batch instead of one per row.
            gen_rows = input_ids[:, prompt_len:].tolist()
            out = None
            for b in range(bsz):
                if self._done_rows[b]:
                    ids = eos_tuple
                else:
                    tail = constrained_tail(decode(gen_rows[b]))
                    if tail is None:
                        continue
                    if grammar.complete(tail):
                        self._done_rows[b] = True
                        ids = eos_tuple
                    else:
                        ids = grammar.allowed_tuple(tail) or eos_tuple
                if out is None:
                    out = scores.clone()
                row = torch.full_like(scores[b], float("-inf"))
                idx = self._get_idx(ids, scores.device)
                row[idx] = scores[b, idx]
                out[b] = row
            return scores if out is None else out

    return _P()
