"""Sampling-time action & protocol grammars for SEMA v3.1.

STRICT FAIRNESS REDLINE (docs/ARCHITECTURE_V3.md §3.1.6):
  Test-time `SemaGrammar` / token masks MUST constrain ONLY:
    1. Generic grid bounds `c in [0, 9], r in [0, 7]`,
    2. Currently active `TaskQueue` task IDs `#n` passed at runtime,
    3. Generic language-level protocol syntax (7 primitives NONE/NEED/HOLD/READY/RELEASE/ACK/REPORT)
       and native `CCG-10` 2-branch token trie (`tools/ccg10.py`).
  NEVER import `mech_validator.py`, sidecar files, or level mechanism dictionaries here!

Exports:
  - Legacy `ActionGrammar`, `action_pattern`, `constrained_tail`, `make_logits_processor`
    (preserved 100% for backwards compatibility with existing servers/trainers).
  - v3.1 `SemaGrammar`, `msg_header_pattern`, `is_valid_sema_msg`, `make_sema_logits_processor`
    integrating generic `<msg>` header bounds + active `#n` with native `CCG-10` 2-branch trie.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable, Sequence

import regex  # supports partial matching; a transformers dependency

import ccg10

THINK_END = "</think>"
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
MSG_START = "<msg>"
MSG_END = "</msg>"

# Level-agnostic, generic grid bounds & vocabulary ONLY (NO level mechanism dictionaries!)
GRID_COL_PATTERN = r"[0-9]"       # c in [0, 9]
GRID_ROW_PATTERN = r"[0-7]"       # r in [0, 7]
GENERIC_COLORS: tuple[str, ...] = (
    "red", "green", "blue", "yellow", "pink", "cyan", "purple", "white", "orange", "any",
)
GENERIC_OBJECTS: tuple[str, ...] = (
    "platform", "door", "button", "lever", "box", "ball", "pulley", "wind", "bar", "gate", "bridge", "switch",
)


# ------------------------------------------------------------------ Legacy ActionGrammar (preserved)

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


# ------------------------------------------------------------------ SEMA v3.1 SemaGrammar (Fairness-Compliant)

def msg_header_pattern(
    active_task_ids: Sequence[int] = (),
    *,
    allow_note: bool = True,
    max_note_chars: int = 128,
) -> str:
    """Regex for `<msg>` body constrained ONLY by generic grid [0,9]x[0,7] and active TaskQueue `#n`.

    NEVER incorporates level mechanism dictionaries or `mech_validator` knowledge.
    """
    colors = "|".join(GENERIC_COLORS)
    objs = "|".join(GENERIC_OBJECTS)
    spatial = rf"(?:NEED|HOLD) (?:{colors}) (?:{objs}) @{GRID_COL_PATTERN},{GRID_ROW_PATTERN}"
    clean_ids = sorted({int(n) for n in active_task_ids if int(n) >= 1})
    report = rf"REPORT (?:{colors}) (?:{objs}) @{GRID_COL_PATTERN},{GRID_ROW_PATTERN} (?:open|closed)"
    branches = [spatial, report]
    if clean_ids:
        id_alt = "|".join(str(n) for n in clean_ids)
        branches.append(rf"(?:READY|RELEASE|ACK) #(?:{id_alt})")
    header = "(?:" + "|".join(branches) + ")"
    if allow_note:
        note = rf"(?:: [^\n<>]{{0,{int(max_note_chars)}}})?"
        return header + note
    return header


def is_valid_sema_msg(text: str, active_task_ids: Sequence[int] = ()) -> bool:
    """Check whether a `<msg>` body satisfies the generic v3.1 grammar (c in [0,9], r in [0,7], active #n)."""
    pat = regex.compile(msg_header_pattern(active_task_ids, allow_note=True))
    return pat.fullmatch(text.strip()) is not None


class SemaGrammar:
    """SEMA v3.1 sampling-time grammar combining:
      - Generic `<msg>` constraints (c in [0,9], r in [0,7], active TaskQueue `#n` ONLY), and
      - Native `CCG-10` 2-branch Jump-Ahead Token Trie (`tools/ccg10.py`) after `</think>`.

    Strictly zero level-specific or `mech_validator` dependencies.
    """

    def __init__(
        self,
        tokenizer,
        *,
        active_task_ids: Sequence[int] = (),
        allow_msg: bool = True,
        ccg10_separator: str = "optional",
        max_note_chars: int = 128,
    ):
        self.tokenizer = tokenizer
        self.allow_msg = bool(allow_msg)
        self.max_note_chars = int(max_note_chars)
        self.gate, self.think_end_id = ccg10.build_gate(tokenizer, separator=ccg10_separator)
        self.trie = self.gate.trie
        self._active_task_ids: tuple[int, ...] = ()
        self._msg_body_pat = None
        self._msg_full_pat = None
        self._msg_cache: dict[tuple[tuple[int, ...], str], tuple[int, ...]] = {}
        self.set_active_task_ids(active_task_ids)

        # Pre-index vocabulary strings once for fast <msg> prefix masking when inside <msg>...</msg>.
        vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else None
        self._token_strings: list[str] = []
        self._msg_start_banned_ids: tuple[int, ...] = ()
        self._msg_after_bracket_ids: tuple[int, ...] = ()
        if vocab_size is not None:
            self._token_strings = [self._decode_one(i) for i in range(vocab_size)]
            self._msg_start_banned_ids = tuple(
                i for i, s in enumerate(self._token_strings) if "<m" in s
            )
            # The released tokenizer has no token for the tag: it writes "<", "msg", ">".
            self._msg_after_bracket_ids = tuple(i for i, s in enumerate(self._token_strings) if s.startswith("m"))
            self._msg_buckets: dict[str, list[tuple[int, str]]] = defaultdict(list)
            for tid, s in enumerate(self._token_strings):
                if s and "\n" not in s and "\r" not in s:
                    self._msg_buckets[s[0]].append((tid, s))
        else:
            self._msg_buckets = defaultdict(list)

    def _decode_one(self, tid: int) -> str:
        try:
            return self.tokenizer.decode([tid], skip_special_tokens=False)
        except TypeError:
            return self.tokenizer.decode([tid])

    def _decode_seq(self, ids: Sequence[int]) -> str:
        try:
            return self.tokenizer.decode(list(ids), skip_special_tokens=False)
        except TypeError:
            return self.tokenizer.decode(list(ids))

    @property
    def active_task_ids(self) -> tuple[int, ...]:
        return self._active_task_ids

    def set_active_task_ids(self, task_ids: Sequence[int]) -> None:
        clean = tuple(sorted({int(n) for n in task_ids if int(n) >= 1}))
        if clean == self._active_task_ids and self._msg_full_pat is not None:
            return
        self._active_task_ids = clean
        body = msg_header_pattern(clean, allow_note=True, max_note_chars=self.max_note_chars)
        self._msg_body_pat = regex.compile(body)
        self._msg_full_pat = regex.compile(body + regex.escape(MSG_END))
        self._msg_cache.clear()

    def is_valid_msg(self, body: str) -> bool:
        return self._msg_body_pat.fullmatch(body.strip()) is not None

    def viable_msg_tail(self, msg_tail: str) -> bool:
        """True if `msg_tail` (text generated after `<msg>`) is a viable prefix of `<valid_body></msg>`."""
        return self._msg_full_pat.fullmatch(msg_tail, partial=True) is not None

    def allowed_msg_tokens(self, msg_tail: str) -> tuple[int, ...]:
        """Token ids keeping `msg_tail` a viable prefix of the generic `<msg>` grammar."""
        if not self._msg_buckets:
            return ()
        key = (self._active_task_ids, msg_tail)
        hit = self._msg_cache.get(key)
        if hit is not None:
            return hit
        out: list[int] = []
        for ch, lst in self._msg_buckets.items():
            if not self.viable_msg_tail(msg_tail + ch):
                continue
            for tid, s in lst:
                if self.viable_msg_tail(msg_tail + s):
                    out.append(tid)
        res = tuple(out)
        if len(self._msg_cache) >= 8192:
            self._msg_cache.clear()
        self._msg_cache[key] = res
        return res

    def allowed_action_tokens(self, action_tail_ids: Sequence[int]) -> tuple[int, ...]:
        """O(1) CCG-10 2-branch trie lookup for tokens following `</think>`."""
        return self.gate.allowed(action_tail_ids)

    def jump_ahead_action(self, action_tail_ids: Sequence[int]) -> tuple[tuple[int, ...], int | None]:
        """Return deterministic chunk of forced action tokens and resolved CCG-10 action_id (if leaf)."""
        tail = list(action_tail_ids)
        chunk: list[int] = []
        while True:
            allowed = self.gate.allowed(tail)
            if len(allowed) != 1:
                break
            tid = allowed[0]
            chunk.append(tid)
            tail.append(tid)
        return tuple(chunk), self.gate.action_id(tail)

    def _ban_msg_start(self, text: str, logits):
        ids = self._msg_start_banned_ids + (self._msg_after_bracket_ids if text.endswith("<") else ())
        if ids:
            logits = logits.clone()
            logits[list(ids)] = float("-inf")
        return logits

    def score_hook_think(self, new_ids: Sequence[int], logits):
        """Logit mask applied strictly BEFORE `</think>` (compatible with `ccg10.generate_ccg10`)."""
        text = self._decode_seq(new_ids)
        if not self.allow_msg:
            return self._ban_msg_start(text, logits)
        # Check if currently inside an unclosed <msg>...</msg>
        last_open = text.rfind(MSG_START)
        if last_open < 0:
            return logits
        last_close = text.rfind(MSG_END)
        if last_close > last_open:
            # Already emitted one <msg> this turn -> forbid emitting a second <msg>
            return self._ban_msg_start(text, logits)
        msg_tail = text[last_open + len(MSG_START):]
        allowed = self.allowed_msg_tokens(msg_tail)
        if not allowed:
            return logits
        import torch
        masked = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(allowed, device=logits.device, dtype=torch.long)
        masked[idx] = logits[idx]
        return masked

    def make_logits_processor(self, prompt_len: int, eos_ids: Sequence[int]):
        """Transformers LogitsProcessor enforcing `<msg>` bounds before `</think>` and CCG-10 after `</think>`."""
        import torch
        from transformers import LogitsProcessor

        eos_tuple = tuple(eos_ids)
        grammar = self

        class _SemaProcessor(LogitsProcessor):
            def __call__(self, input_ids, scores):
                seq_len = int(input_ids.shape[1])
                if seq_len <= prompt_len:
                    return scores
                gen_rows = input_ids[:, prompt_len:].tolist()
                out = None
                for b, row in enumerate(gen_rows):
                    if grammar.think_end_id in row:
                        tail_ids = row[len(row) - row[::-1].index(grammar.think_end_id):]
                        ids = grammar.allowed_action_tokens(tail_ids) or eos_tuple
                        if out is None:
                            out = scores.clone()
                        masked = torch.full_like(scores[b], float("-inf"))
                        idx = torch.tensor(ids, device=scores.device, dtype=torch.long)
                        masked[idx] = scores[b, idx]
                        out[b] = masked
                    else:
                        new_row = grammar.score_hook_think(row, scores[b])
                        if new_row is not scores[b]:
                            if out is None:
                                out = scores.clone()
                            out[b] = new_row
                return scores if out is None else out

        return _SemaProcessor()


def make_sema_logits_processor(
    grammar: SemaGrammar,
    prompt_len: int,
    eos_ids: Sequence[int],
):
    """Convenience constructor returning a `LogitsProcessor` for `SemaGrammar`."""
    return grammar.make_logits_processor(prompt_len=prompt_len, eos_ids=eos_ids)
