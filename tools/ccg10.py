"""SEMA v3.1 CCG-10 canonical action basis & 2-branch Jump-Ahead Token Trie.

Every CCG-10 action is a byte-exact native GameScaling 6-slot string:
  <|action_start|>0 0 0 ; s1 ; s2 ; s3 ; s4 ; s5 ; s6<|action_end|>
An empty slot adds nothing after its ";" (single spaces, as in gamescaling.action.NOOP_ACTION_TEXT):
  <|action_start|>0 0 0 ; A ; A ; A ; ; ; <|action_end|>
Upstream's own Action.to_text() joins the groups with " ; " and so writes TWO spaces around an empty group; both
spellings parse to the same keys, but they are different tokens, and only the single-space one is CCG-10.
Zero vocabulary modifications, zero new special tokens, 100% compatible with
gamescaling.action.parse_action, and guaranteed s3..s6 release of W on all jump
blocks so Fireboy & Watergirl's `prohibitJump` flag automatically resets.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

THINK_END = "</think>"

# Exact 10 orthogonal canonical blocks (docs/ARCHITECTURE_V3.md §2.1).
CCG10_NAMES: tuple[str, ...] = (
    "IDLE",
    "RUN_L",
    "RUN_R",
    "STEP_L",
    "STEP_R",
    "JUMP_UP",
    "JUMP_L",
    "JUMP_R",
    "STRIDE_JUMP_L",
    "STRIDE_JUMP_R",
)

CCG10_SLOTS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("", "", "", "", "", ""),              # 0: IDLE (matches official NOOP_ACTION_TEXT)
    ("A", "A", "A", "A", "A", "A"),        # 1: RUN_L (keeps s6=A for continuous push force)
    ("D", "D", "D", "D", "D", "D"),        # 2: RUN_R
    ("A", "A", "A", "", "", ""),           # 3: STEP_L (half-step + -7*vx brake)
    ("D", "D", "D", "", "", ""),           # 4: STEP_R
    ("W", "W", "", "", "", ""),            # 5: JUMP_UP (s3..s6 release W -> unlocks prohibitJump)
    ("W A", "W A", "A", "A", "A", "A"),    # 6: JUMP_L (0ms jump + air carry + W released)
    ("W D", "W D", "D", "D", "D", "D"),    # 7: JUMP_R
    ("A", "A", "A", "W A", "W A", "A"),    # 8: STRIDE_JUMP_L (+100ms stride + jump + s6 releases W)
    ("D", "D", "D", "W D", "W D", "D"),    # 9: STRIDE_JUMP_R
)

ACTION_START, ACTION_END = "<|action_start|>", "<|action_end|>"


def render_slots(slots: Sequence[str]) -> str:
    """6 slots -> the canonical action string (single spaces, trailing space when the last slot is empty)."""
    body = "0 0 0" + "".join(f" ; {s}" if s else " ;" for s in slots)
    return ACTION_START + body + ("" if slots[-1] else " ") + ACTION_END


# Exact byte-level GameScaling strings.
CCG10_STRINGS: tuple[str, ...] = tuple(render_slots(slots) for slots in CCG10_SLOTS)

CCG10_ID_BY_NAME: dict[str, int] = {name: i for i, name in enumerate(CCG10_NAMES)}
CCG10_ID_BY_STRING: dict[str, int] = {s: i for i, s in enumerate(CCG10_STRINGS)}

# Strict left-right mirror permutation: (0)(5)(1 2)(3 4)(6 7)(8 9).
MIRROR_PERM: tuple[int, ...] = (0, 2, 1, 4, 3, 5, 7, 6, 9, 8)


def mirror_action_id(action_id: int) -> int:
    """Exact mirror image of a CCG-10 action id (A <-> D)."""
    return MIRROR_PERM[action_id]


def mirror_action_slots(slots: Sequence[str]) -> tuple[str, ...]:
    """Swap A <-> D inside each slot string."""
    swap = {"A": "D", "D": "A"}
    out = []
    for s in slots:
        parts = [swap.get(k, k) for k in s.split()]
        out.append(" ".join(parts))
    return tuple(out)


def ccg10_string(action_id: int) -> str:
    return CCG10_STRINGS[action_id]


def ccg10_name(action_id: int) -> str:
    return CCG10_NAMES[action_id]


def ccg10_slots(action_id: int) -> tuple[str, str, str, str, str, str]:
    return CCG10_SLOTS[action_id]


def parse_ccg10_id(text: str) -> int | None:
    """Return exact CCG-10 action id if `text` matches a canonical string, else None."""
    s = text.strip()
    return CCG10_ID_BY_STRING.get(s)


def has_prohibit_jump_lock_risk(slots: Sequence[str]) -> bool:
    """True if any jump action keeps W held through the final slot s6 (would lock prohibitJump)."""
    if not slots:
        return False
    used_w = any("W" in slot.split() for slot in slots)
    return used_w and ("W" in slots[-1].split())


@dataclass
class TrieNode:
    """Node in the CCG-10 token prefix trie."""
    children: dict[int, "TrieNode"]
    action_ids: tuple[int, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def is_branch(self) -> bool:
        return len(self.children) > 1


class CCG10TokenTrie:
    """Compiled O(1) integer-table token trie with Jump-Ahead deterministic segments.

    Given a HuggingFace-style `encode(text) -> list[int]` callable (add_special_tokens=False),
    compiles all 10 canonical action strings into a compact trie where every single-child
    chain is collapsed into a deterministic chunk that can be appended directly to KV cache
    without model sampling.
    """

    def __init__(self, encode: Callable[[str], list[int]]):
        self.token_seqs: tuple[tuple[int, ...], ...] = tuple(
            tuple(encode(s)) for s in CCG10_STRINGS
        )
        # Build raw trie
        raw_root: dict[int, dict] = {}
        leaf_map: dict[tuple[int, ...], int] = {}
        for aid, seq in enumerate(self.token_seqs):
            if seq in leaf_map:
                raise ValueError(f"Duplicate token sequence for actions {leaf_map[seq]} and {aid}")
            leaf_map[seq] = aid
            cur = raw_root
            for tid in seq:
                cur = cur.setdefault(tid, {})

        # Convert to TrieNode with reachable action sets
        self.root = self._freeze(raw_root, ())
        # Precompute common deterministic prefix across all 10 actions
        self.common_prefix: tuple[int, ...] = self._common_prefix(self.token_seqs)
        # Precompute jump-ahead chunks from every branch node child
        self.branch_positions: tuple[int, ...] = tuple(sorted(self._collect_branch_depths(self.root, 0)))

    def _freeze(self, node_dict: dict[int, dict], path: tuple[int, ...]) -> TrieNode:
        matching = tuple(
            aid for aid, seq in enumerate(self.token_seqs)
            if len(seq) >= len(path) and seq[:len(path)] == path
        )
        children = {tid: self._freeze(sub, path + (tid,)) for tid, sub in node_dict.items()}
        return TrieNode(children=children, action_ids=matching)

    @staticmethod
    def _common_prefix(seqs: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
        if not seqs:
            return ()
        limit = min(len(s) for s in seqs)
        k = 0
        while k < limit and all(s[k] == seqs[0][k] for s in seqs):
            k += 1
        return seqs[0][:k]

    def _collect_branch_depths(self, node: TrieNode, depth: int) -> set[int]:
        out: set[int] = set()
        if node.is_branch:
            out.add(depth)
        for child in node.children.values():
            out.update(self._collect_branch_depths(child, depth + 1))
        return out

    def max_branches_per_action(self) -> int:
        """Maximum number of branch decisions needed to uniquely select any CCG-10 action."""
        worst = 0
        for seq in self.token_seqs:
            node = self.root
            branches = 0
            for tid in seq:
                if node.is_branch:
                    branches += 1
                node = node.children[tid]
            worst = max(worst, branches)
        return worst

    def walk(self, action_tokens: Sequence[int]) -> TrieNode | None:
        node = self.root
        for tid in action_tokens:
            node = node.children.get(tid)
            if node is None:
                return None
        return node

    def allowed(self, action_tokens: Sequence[int]) -> tuple[int, ...]:
        """O(len(action_tokens)) allowed next token ids (or () if complete / invalid)."""
        node = self.walk(action_tokens)
        if node is None or node.is_leaf:
            return ()
        return tuple(node.children.keys())

    def jump_ahead(self, action_tokens: Sequence[int]) -> tuple[tuple[int, ...], TrieNode | None]:
        """Return all deterministic (n_allowed == 1) suffix tokens starting from `action_tokens`."""
        node = self.walk(action_tokens)
        if node is None:
            return (), None
        chunk: list[int] = []
        while len(node.children) == 1:
            tid, nxt = next(iter(node.children.items()))
            chunk.append(tid)
            node = nxt
        return tuple(chunk), node

    def action_probs(
        self,
        branch_logprobs_fn: Callable[[tuple[int, ...], tuple[int, ...]], Iterable[float]],
    ) -> list[float]:
        """Compute exact closed-form probabilities Π_act(c | h_t) for all 10 CCG-10 actions.

        `branch_logprobs_fn(prefix_tokens, allowed_next_ids)` must return log-probabilities
        (log_softmax over `allowed_next_ids`) aligned with `allowed_next_ids`.
        """
        probs = [0.0] * len(self.token_seqs)

        def dfs(prefix: tuple[int, ...], node: TrieNode, log_p: float) -> None:
            if node.is_leaf:
                for aid in node.action_ids:
                    probs[aid] = math.exp(log_p)
                return
            if len(node.children) == 1:
                tid, nxt = next(iter(node.children.items()))
                dfs(prefix + (tid,), nxt, log_p)
                return
            tids = tuple(node.children.keys())
            lps = list(branch_logprobs_fn(prefix, tids))
            for tid, lp in zip(tids, lps):
                dfs(prefix + (tid,), node.children[tid], log_p + lp)

        chunk, start = self.jump_ahead(())
        if start is not None:
            dfs(chunk, start, 0.0)
        return probs

    def verify_structure(self) -> dict:
        """Return a diagnostic summary verifying the 2-branch Jump-Ahead invariant."""
        return {
            "num_actions": len(self.token_seqs),
            "common_prefix_len": len(self.common_prefix),
            "token_lengths": [len(s) for s in self.token_seqs],
            "branch_positions": list(self.branch_positions),
            "max_branches": self.max_branches_per_action(),
            "zero_jump_lock_risk": not any(has_prohibit_jump_lock_risk(s) for s in CCG10_SLOTS),
        }


SEPARATORS = ("optional", "required", "none")


class CCG10ActionGate:
    """Allowed next tokens after `</think>`: an optional "\\n\\n" token (sema_format.THINK_EMPTY), then the trie.

    separator: "optional" accepts the action with or without the blank line (the model chooses: one more two-way
    decision before the action), "required" forces it (the SFT format, `</think>\\n\\n<|action_start|>`), "none"
    forbids it (the format of GameScaling's own system prompt).
    """

    def __init__(self, trie: CCG10TokenTrie, sep_id: int | None = None, separator: str = "optional"):
        if separator not in SEPARATORS:
            raise ValueError(f"separator must be one of {SEPARATORS}, not {separator!r}")
        if separator != "none" and sep_id is None:
            raise ValueError(f"separator={separator!r} needs the token id of '\\n\\n'")
        if separator != "none" and sep_id in trie.root.children:
            raise ValueError("the separator token is also the first token of an action")
        self.trie, self.sep_id, self.separator = trie, sep_id, separator

    def _split(self, tail: Sequence[int]) -> tuple[bool, Sequence[int]]:
        if self.separator != "none" and tail and tail[0] == self.sep_id:
            return True, tail[1:]
        return False, tail

    def allowed(self, tail: Sequence[int]) -> tuple[int, ...]:
        """Allowed ids after the tokens `tail` that follow `</think>`; () = action complete (or invalid)."""
        if not tail and self.separator == "required":
            return (self.sep_id,)
        if not tail and self.separator == "optional":
            return (self.sep_id, *self.trie.root.children)
        seen, action = self._split(tail)
        if self.separator == "required" and not seen:
            return ()
        return self.trie.allowed(action)

    def action_id(self, tail: Sequence[int]) -> int | None:
        node = self.trie.walk(self._split(tail)[1])
        return node.action_ids[0] if node is not None and node.is_leaf else None


def build_gate(tokenizer, separator: str = "optional") -> tuple[CCG10ActionGate, int]:
    """(gate, </think> id) for a Hugging Face tokenizer; raises when it does not tokenize CCG-10 as assumed."""
    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))
    think, sep = encode(THINK_END), encode("\n\n")
    if len(think) != 1 or len(sep) != 1:
        raise ValueError(f"</think> or a blank line is not one token: {think}, {sep}")
    trie = CCG10TokenTrie(encode)
    for text, seq in zip(CCG10_STRINGS, trie.token_seqs):         # no merge across the borders of the action
        if tuple(encode(THINK_END + "\n\n" + text)) != (think[0], sep[0], *seq) or \
                tuple(encode(THINK_END + text)) != (think[0], *seq):
            raise ValueError(f"tokens merge across the start of the action: {text}")
    return CCG10ActionGate(trie, sep[0], separator), think[0]


def make_ccg10_logits_processor(
    gate: CCG10ActionGate | CCG10TokenTrie,
    think_end_id: int,
    eos_ids: Sequence[int],
    prompt_len: int = 0,
):
    """Transformers LogitsProcessor: after the last generated `</think>` only the gate's tokens keep their scores
    (then EOS once the action is complete). Text before `</think>` is not touched."""
    import torch
    from transformers import LogitsProcessor

    if isinstance(gate, CCG10TokenTrie):
        gate = CCG10ActionGate(gate, separator="none")
    eos_tuple = tuple(eos_ids)

    class _CCG10Processor(LogitsProcessor):
        def __call__(self, input_ids, scores):
            out = None
            for b, row in enumerate(input_ids[:, prompt_len:].tolist()):
                if think_end_id not in row:
                    continue
                tail = row[len(row) - row[::-1].index(think_end_id):]
                idx = torch.tensor(gate.allowed(tail) or eos_tuple, device=scores.device, dtype=torch.long)
                if out is None:
                    out = scores.clone()
                out[b] = float("-inf")
                out[b, idx] = scores[b, idx]
            return scores if out is None else out

    return _CCG10Processor()


# ------------------------------------------------------------------ jump-ahead decoding

class CachedDecoder:
    """Feeds token chunks of any length to a transformers model, keeping its cache (KV and recurrent states).
    One unpadded prompt. After the prompt no attention mask is passed: Qwen3.5 would derive the positions of the whole
    sequence from it instead of those of the new tokens."""

    def __init__(self, model, inputs: dict):
        import inspect
        self.model = model
        names = inspect.signature(model.forward).parameters
        self.cache_arg = "cache" if "cache" in names else "past_key_values"
        self.inputs, self.cache = dict(inputs), None
        mask = self.inputs.pop("attention_mask", None)
        if self.inputs["input_ids"].shape[0] != 1 or (mask is not None and not bool(mask.all())):
            raise ValueError("CachedDecoder takes one prompt without padding")
        self.device = self.inputs["input_ids"].device
        self.forwards = 0
        inner = getattr(model, "model", None)
        if hasattr(inner, "rope_deltas"):          # M-RoPE offset of the previous request; a text-only prompt keeps it
            inner.rope_deltas = None

    def feed(self, ids: Sequence[int] | None = None):
        """Append `ids` (None = the prompt) and return the next-token logits, shape (vocab,)."""
        import torch
        if ids is None:
            kw = self.inputs
        else:
            kw = {"input_ids": torch.tensor([list(ids)], device=self.device, dtype=torch.long)}
        out = self.model(**kw, **{self.cache_arg: self.cache}, use_cache=True, logits_to_keep=1)
        self.cache = getattr(out, self.cache_arg)
        self.forwards += 1
        return out.logits[0, -1]

    def fork(self) -> "CachedDecoder":
        """The same context, to be continued differently: recurrent states cannot be cut back, so the cache is copied."""
        other = copy.copy(self)
        other.cache = copy.deepcopy(self.cache)
        return other


def _noise(keys, n: int):
    """Uniform numbers in (0, 1), float64, (rows, n): splitmix64 of (key, index). The same on every device and for every batch."""
    import torch

    def shift(z, k: int):                                      # to the right, filling with zeros
        return (z >> k) & ((1 << (64 - k)) - 1)

    z = keys[:, None] + torch.arange(1, n + 1, device=keys.device) * -7046029254386353131      # 0x9E3779B97F4A7C15 as int64
    z = (z ^ shift(z, 30)) * -4658895280553007687              # 0xBF58476D1CE4E5B9
    z = (z ^ shift(z, 27)) * -7723592293110705685              # 0x94D049BB133111EB
    return (shift(z ^ shift(z, 31), 11).double() + 0.5) * 2.0 ** -53


def draw(logits, keys, temperature: float) -> tuple[list[int], list[float]]:
    """One index per row of `logits`, from softmax(row / T), and its log probability (T <= 0: argmax, at T = 1).

    `keys`: one int64 per row (`key`), so every row of a batch can have a generator of its own. The index with the largest
    logit / T + Gumbel noise is taken, and the noise of an index depends on the key and the index only. So logits that differ
    a little give another index only where two are nearly level; with a cumulative sum over the vocabulary, a difference in the
    sixth digit already changes which of the many unlikely tokens is met.
    """
    import torch
    x = logits.detach().float()
    if x.device.type == "mps":                                 # no float64 there
        x = x.cpu()
    # float64: in float32 torch's log_softmax on the CPU is off by some 1e-4 over a vocabulary of 248 thousand tokens.
    x = x.double()
    if temperature > 0:
        x = x / temperature
        i = (x - (-_noise(keys.to(x.device), x.shape[-1]).log()).log()).argmax(-1, keepdim=True)
    else:
        i = x.argmax(-1, keepdim=True)
    return i[:, 0].tolist(), (x.gather(1, i) - torch.logsumexp(x, -1, keepdim=True))[:, 0].tolist()


def key(generator, temperature: float) -> int:
    """The number `draw` needs for one token."""
    import torch
    return int(torch.randint(0, 2 ** 63 - 1, (), dtype=torch.int64, generator=generator)) if temperature > 0 else 0


def _pick(logits, allowed: Sequence[int] | None, temperature: float, generator, keyed: bool = False) -> tuple[int, float]:
    """Sample one id from softmax(logits / T) restricted to `allowed` (None = all); T <= 0 = argmax. Also its log
    probability in that distribution (for T <= 0: at T = 1). `keyed`: with `draw` instead of torch.multinomial."""
    import torch
    x = logits.detach().float().cpu()
    if allowed is not None:
        x = x[torch.tensor(allowed, dtype=torch.long)]
    if keyed:
        (i,), (logp,) = draw(x[None], torch.tensor([key(generator, temperature)]), temperature)
        return (i if allowed is None else allowed[i]), logp
    if temperature <= 0:
        i = int(x.argmax())
    else:
        i = int(torch.multinomial(torch.softmax(x / temperature, dim=-1), 1, generator=generator))
    x = x.double()                                             # as in draw
    logp = float(torch.log_softmax(x / temperature if temperature > 0 else x, dim=-1)[i])
    return (i if allowed is None else allowed[i]), logp


def _action_probs_here(dec: CachedDecoder, logits, gate: CCG10ActionGate, at: Sequence[int], temperature: float) -> list[float]:
    """Probabilities of the 10 actions with `dec` at the first branch of the trie (action tokens `at` written)."""
    import torch
    temp = temperature if temperature > 0 else 1.0
    at = tuple(at)

    def branch(prefix: tuple[int, ...], allowed: tuple[int, ...]) -> list[float]:
        x = logits if prefix == at else dec.fork().feed(prefix[len(at):])
        x = x.detach().float().cpu()[torch.tensor(allowed, dtype=torch.long)]
        return torch.log_softmax(x / temp, dim=-1).tolist()

    return gate.trie.action_probs(branch)


def generate_ccg10(model, inputs: dict, gate: CCG10ActionGate, think_end_id: int, eos_ids: Sequence[int], *,
                   temperature: float = 0.0, max_new_tokens: int = 256, seed: int | None = None,
                   score_hook: Callable | None = None, stop_fn: Callable[[list[int]], bool] | None = None,
                   jump_ahead: bool = True, close_think: bool = False, think_budget: int | None = None,
                   record: dict | None = None, keyed: bool = False) -> tuple[list[int], dict]:
    """Free text up to `</think>`, then exactly one CCG-10 action; returns (new token ids, stats). Batch size 1.

    Tokens with one legal continuation are never sampled. With jump_ahead=True they are written into the cache as one
    chunk together with the last sampled token, so the action costs one forward per decision; jump_ahead=False feeds
    them one by one (the reference the tests compare with). Random numbers are drawn only at real decisions, so both
    settings give the same tokens for the same seed.
      score_hook(new_ids, logits) -> logits  before `</think>` only (e.g. a minimum thinking length)
      stop_fn(new_ids) -> bool               before `</think>` only (stop strings)
      close_think: write `</think>` when the reasoning ends without it (EOS) or would leave no room for an action. Without
        it such an answer has no action at all. stats["think_closed"] says so: that token was not sampled, so do not
        train on its probability.
      think_budget: exactly this many tokens before `</think>`, which is then written (stats["think_closed"]): the
        compute-matched control of Stage 4. Not for training either.
      record: filled for RL. "logps": log probability of every returned token in the distribution it was drawn from (0 for
        tokens that were not drawn); "pi_act": the probabilities of all 10 actions in this context (two extra short
        forwards per second-level branch), or None without an action.
      keyed: draw as batch_sampler.BatchedCCG10 does. The same distribution, but other tokens for the same seed.
    """
    import torch
    generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    dec = CachedDecoder(model, inputs)
    out: list[int] = []
    eos = set(eos_ids)
    logits = dec.feed()
    stats = {"finish": "length", "action_id": None, "decisions": 0, "action_forwards": 0, "think_closed": False}
    # </think>, the separator and the longest action
    room = 2 + max(map(len, gate.trie.token_seqs)) if close_think else 0
    logps: list[float] = []
    if record is not None:
        record.update(logps=logps, pi_act=None)
    if think_budget is not None:
        if think_budget < 0:
            raise ValueError("think_budget must be >= 0")
        max_new_tokens = max(max_new_tokens, think_budget + 2 + max(map(len, gate.trie.token_seqs)))
    never = torch.tensor([think_end_id, *eos_ids], device=logits.device) if think_budget is not None else None
    while len(out) < max_new_tokens:
        if think_budget is not None:
            if len(out) == think_budget:
                stats["think_closed"] = True
                out.append(think_end_id)
                logps.append(0.0)
                break
            logits = logits.clone()
            logits[never] = float("-inf")
        if room and len(out) == max_new_tokens - room:
            stats["think_closed"] = True
            out.append(think_end_id)
            logps.append(0.0)
            break
        x = logits if score_hook is None else score_hook(out, logits)
        tid, lp = _pick(x, None, temperature, generator, keyed)
        if room and tid in eos and len(out) < max_new_tokens - room:
            stats["think_closed"] = True
            tid, lp = think_end_id, 0.0
        out.append(tid)
        logps.append(lp)
        if tid == think_end_id:
            break
        if tid in eos or (stop_fn is not None and stop_fn(out)):
            stats["finish"] = "stop"
            break
        if len(out) < max_new_tokens:
            logits = dec.feed([tid])
    think_forwards = dec.forwards
    if out and out[-1] == think_end_id:
        tail: list[int] = []
        pending = [think_end_id]                          # generated but not in the cache yet
        while len(out) < max_new_tokens:
            allowed = gate.allowed(tail)
            if not allowed:
                break
            if len(allowed) == 1:
                tid, lp = allowed[0], 0.0
                if not jump_ahead:
                    dec.feed(pending)
                    pending = []
            else:
                logits = dec.feed(pending)
                if record is not None and record["pi_act"] is None and gate._split(tail)[1]:   # not at the separator
                    record["pi_act"] = _action_probs_here(dec, logits, gate, gate._split(tail)[1], temperature)
                tid, lp = _pick(logits, allowed, temperature, generator, keyed)
                stats["decisions"] += 1
                pending = []
            tail.append(tid)
            out.append(tid)
            logps.append(lp)
            pending.append(tid)
        stats["action_id"] = gate.action_id(tail)
        if stats["action_id"] is not None:
            stats["finish"] = "stop"
    stats.update(forwards=dec.forwards, action_forwards=dec.forwards - think_forwards, new_tokens=len(out))
    return out, stats
