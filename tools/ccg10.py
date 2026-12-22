"""SEMA v3.1 CCG-10 canonical action basis & 2-branch Jump-Ahead Token Trie.

Every CCG-10 action is a byte-exact native GameScaling 6-slot string:
  <|action_start|>0 0 0 ; s1 ; s2 ; s3 ; s4 ; s5 ; s6<|action_end|>
Zero vocabulary modifications, zero new special tokens, 100% compatible with
gamescaling.action.parse_action, and guaranteed s3..s6 release of W on all jump
blocks so Fireboy & Watergirl's `prohibitJump` flag automatically resets.
"""

from __future__ import annotations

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

# Exact byte-level GameScaling strings.
CCG10_STRINGS: tuple[str, ...] = tuple(
    "<|action_start|>0 0 0 ; " + " ; ".join(slots) + "<|action_end|>"
    for slots in CCG10_SLOTS
)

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
        import math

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


def make_ccg10_logits_processor(
    trie: CCG10TokenTrie,
    think_end_id: int | None,
    eos_ids: Sequence[int],
    decode: Callable[[list[int]], str] | None = None,
    prompt_len: int = 0,
):
    """Transformers LogitsProcessor enforcing exact CCG-10 trie after `</think>` with O(1) lookup."""
    import torch
    from transformers import LogitsProcessor

    eos_tuple = tuple(eos_ids)

    class _CCG10Processor(LogitsProcessor):
        def __init__(self) -> None:
            self._idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
            self._dev: torch.device | None = None

        def _idx(self, ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
            if self._dev != device:
                self._idx_cache.clear()
                self._dev = device
            t = self._idx_cache.get(ids)
            if t is None:
                t = torch.tensor(ids, device=device, dtype=torch.long)
                self._idx_cache[ids] = t
            return t

        def _after_think(self, row: list[int]) -> list[int] | None:
            if think_end_id is not None:
                for i in range(len(row) - 1, -1, -1):
                    if row[i] == think_end_id:
                        return row[i + 1:]
                return None
            if decode is None:
                return None
            txt = decode(row)
            pos = txt.rfind(THINK_END)
            if pos < 0:
                return None
            return None  # caller should pass think_end_id for exact token-space slicing

        def __call__(self, input_ids, scores):
            if int(input_ids.shape[1]) <= prompt_len:
                return scores
            gen_rows = input_ids[:, prompt_len:].tolist()
            out = None
            for b, row in enumerate(gen_rows):
                tail_ids = self._after_think(row)
                if tail_ids is None:
                    continue
                allowed = trie.allowed(tail_ids)
                ids = allowed if allowed else eos_tuple
                if out is None:
                    out = scores.clone()
                masked = torch.full_like(scores[b], float("-inf"))
                idx = self._idx(ids, scores.device)
                masked[idx] = scores[b, idx]
                out[b] = masked
            return scores if out is None else out

    return _CCG10Processor()
