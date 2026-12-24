"""SEMA v3.1 rollout decoding: single-token CUDA graph + native CCG-10 2-branch Jump-Ahead decoding.

Preserves `DecodeBatch` and `RolloutDecode` (used by RL rollouts with Transformers 5.26), and adds:
  - `CCG10JumpAheadDecoder`: native 2-branch token-trie jump-ahead decoding integrated with
    `tools/ccg10.py` and optional fairness-compliant `action_grammar.SemaGrammar` (generic grid
    bounds c in [0,9], r in [0,7] + active TaskQueue `#n` only).
  - `closed_form_ccg10_probs(...)`: exact closed-form 10-way action distribution
    `Pi_act(c | h_t) = P(t_12) * P(t_b2 | t_12)` from 1-2 branch forwards (for Stage 2/3 distillation & MARL).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
from transformers import StaticCache

import ccg10


class DecodeBatch:
    """Reuse only buffers and the captured forward. Every new prompt resets all cache layers."""

    def __init__(self, model, size, capacity):
        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.input_ids = torch.empty((size, 1), device=model.device, dtype=torch.long)
        self.positions = torch.empty((4, size, 1), device=model.device, dtype=torch.long)
        self.valid = torch.zeros((size, 1, 1, capacity), device=model.device, dtype=torch.bool)
        self.graph = None
        self.warmup = 2

    def prefill(self, input_ids, generation_config, kwargs):
        # Keep cache addresses stable across prompts and clear both recurrent and attention state.
        self.cache.reset()
        kwargs['cache'] = self.cache
        width = input_ids.shape[1]
        self.valid.zero_()
        prefix = self.valid[:, 0, 0, :width]
        mask = kwargs.get('attention_mask')
        if mask is None:
            prefix.fill_(True)
        else:
            prefix.copy_(mask)
        self.positions.copy_(kwargs['position_ids'][..., -1:])
        result = self.model._prefill(input_ids, generation_config, kwargs, is_first_iteration=True)
        return result.logits[:, -1]

    def forward(self):
        # A single new token sees all valid keys, excluding left padding and unused cache slots.
        masks = {'full_attention': self.valid, 'linear_attention': None}
        return self.model(input_ids=self.input_ids, position_ids=self.positions, attention_mask=masks,
                          cache=self.cache, use_cache=True, logits_to_keep=1, return_dict=True).logits[:, -1]

    def step(self, tokens, position):
        self.input_ids[:, 0].copy_(tokens)
        self.valid[..., position].fill_(True)
        self.positions.add_(1)
        if self.input_ids.device.type != 'cuda':          # there is nothing to capture on the CPU or MPS
            return self.forward()
        if self.warmup:
            self.warmup -= 1
            return self.forward()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            # A captured cast must read the current master weights after every optimizer step.
            with torch.cuda.graph(self.graph), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                self.logits = self.forward()
        self.graph.replay()
        return self.logits


class RolloutDecode:
    """HF custom_generate callback. The processor, sampler and stopping criteria stay outside capture.

    When `ccg10_gate` and `think_end_id` are provided, skips sampling on deterministic CCG-10
    single-continuation tokens (2-branch jump-ahead) while staying compatible with batched CUDA graphs.
    """

    def __init__(
        self,
        capacity: int = 1024,
        *,
        ccg10_gate: ccg10.CCG10ActionGate | None = None,
        think_end_id: int | None = None,
        jump_ahead: bool = True,
    ):
        self.batches = {}
        self.capacity = capacity
        self.ccg10_gate = ccg10_gate
        self.think_end_id = think_end_id
        self.jump_ahead = bool(jump_ahead)

    def _forced_ccg10_tokens(self, input_ids: torch.Tensor, prompt_len: int, unfinished: torch.Tensor):
        """If every unfinished row has a single deterministic next CCG-10 token, return that token vector."""
        if not (self.jump_ahead and self.ccg10_gate is not None and self.think_end_id is not None):
            return None
        size = int(input_ids.shape[0])
        forced: list[int | None] = [None] * size
        for b in range(size):
            if not bool(unfinished[b]):
                continue
            gen = input_ids[b, prompt_len:].tolist()
            if self.think_end_id not in gen:
                return None
            tail = gen[len(gen) - gen[::-1].index(self.think_end_id):]
            allowed = self.ccg10_gate.allowed(tail)
            if len(allowed) != 1:
                return None
            forced[b] = allowed[0]
        return forced

    def __call__(self, model, input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs):
        size, width = input_ids.shape
        if generation_config.max_length > self.capacity or size % 2:
            return model._sample(input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs)
        if size not in self.batches:
            self.batches[size] = DecodeBatch(model, size, self.capacity)
        batch = self.batches[size]
        logits = batch.prefill(input_ids, generation_config, model_kwargs)
        unfinished = torch.ones(size, dtype=torch.bool, device=input_ids.device)
        while True:
            forced = self._forced_ccg10_tokens(input_ids, width, unfinished)
            if forced is not None:
                tokens = torch.tensor(
                    [t if t is not None else int(generation_config._pad_token_tensor) for t in forced],
                    device=input_ids.device,
                    dtype=torch.long,
                )
            else:
                scores = logits_processor(input_ids, logits.to(dtype=torch.float32, copy=True))
                if generation_config.do_sample:
                    tokens = torch.multinomial(scores.softmax(dim=-1), num_samples=1).squeeze(1)
                else:
                    tokens = scores.argmax(dim=-1)
            tokens = torch.where(unfinished, tokens, generation_config._pad_token_tensor)
            input_ids = torch.cat([input_ids, tokens[:, None]], dim=1)
            unfinished = unfinished & ~stopping_criteria(input_ids, None)
            if not unfinished.any():
                return input_ids
            logits = batch.step(tokens, input_ids.shape[1] - 1)


# ------------------------------------------------------------------ Native CCG-10 Jump-Ahead Decoder

class CCG10JumpAheadDecoder:
    """High-level SEMA v3.1 decoder combining `ccg10.generate_ccg10` (2-branch jump-ahead)
    with optional `SemaGrammar` (fairness-compliant generic `<msg>` constraints) and exact
    closed-form 10-way action probabilities `Pi_act(c | h_t)`.
    """

    def __init__(
        self,
        tokenizer,
        eos_ids: Sequence[int],
        *,
        separator: str = "optional",
        sema_grammar=None,
    ):
        self.tokenizer = tokenizer
        self.eos_ids = tuple(int(i) for i in eos_ids)
        self.sema_grammar = sema_grammar
        if sema_grammar is not None:
            self.gate = sema_grammar.gate
            self.think_end_id = sema_grammar.think_end_id
        else:
            self.gate, self.think_end_id = ccg10.build_gate(tokenizer, separator=separator)
        self.trie = self.gate.trie

    def generate(
        self,
        model,
        inputs: dict[str, Any],
        *,
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = None,
        active_task_ids: Sequence[int] | None = None,
        min_think_tokens: int = 0,
        stop_strings: Sequence[str] = (),
        jump_ahead: bool = True,
        extra_score_hook: Callable | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Decode free/constrained `<think>` up to `</think>`, then jump-ahead decode 1 of 10 CCG-10 actions."""
        if self.sema_grammar is not None and active_task_ids is not None:
            self.sema_grammar.set_active_task_ids(active_task_ids)

        banned_early = [self.think_end_id, *self.eos_ids]

        def score_hook(new_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
            x = logits
            if min_think_tokens > 0 and len(new_ids) < min_think_tokens:
                x = x.clone()
                x[banned_early] = float("-inf")
            if self.sema_grammar is not None:
                x = self.sema_grammar.score_hook_think(new_ids, x)
            if extra_score_hook is not None:
                x = extra_score_hook(new_ids, x)
            return x

        stop_fn = None
        if stop_strings:
            stops = tuple(stop_strings)

            def _stop(new_ids: list[int]) -> bool:
                try:
                    tail = self.tokenizer.decode(new_ids[-32:], skip_special_tokens=False)
                except TypeError:
                    tail = self.tokenizer.decode(new_ids[-32:])
                return any(tail.endswith(s) for s in stops)

            stop_fn = _stop

        return ccg10.generate_ccg10(
            model,
            inputs,
            self.gate,
            self.think_end_id,
            self.eos_ids,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            score_hook=score_hook,
            stop_fn=stop_fn,
            jump_ahead=jump_ahead,
        )

    def action_probs(
        self,
        model,
        inputs: dict[str, Any],
        *,
        prefix_after_prompt: Sequence[int] = (),
        include_separator: bool = True,
        temperature: float = 1.0,
    ) -> list[float]:
        """Compute exact closed-form `Pi_act(c | h_t)` for all 10 CCG-10 actions via the 2-branch trie.

        `inputs` should end at `</think>` (or pass `prefix_after_prompt` ending with `</think>`).
        Only evaluates the 1st branch (`pos 12`, 4-way) and the 3 2nd-level branches (`W`, `A`, `D`),
        using exact conditional log-softmax over legal trie children.
        """
        return closed_form_ccg10_probs(
            model,
            inputs,
            self.gate,
            prefix_after_prompt=prefix_after_prompt,
            include_separator=include_separator,
            temperature=temperature,
        )


def closed_form_ccg10_probs(
    model,
    inputs: dict[str, Any],
    gate: ccg10.CCG10ActionGate,
    *,
    prefix_after_prompt: Sequence[int] = (),
    include_separator: bool = True,
    temperature: float = 1.0,
) -> list[float]:
    """Compute exact closed-form 10-way probability vector `Pi_act(c | h_t)` on the CCG-10 2-branch trie.

    Uses `ccg10.CCG10TokenTrie.action_probs` with independent `CachedDecoder` evaluations for each
    trie branch prefix (exact for both full-attention and linear-attention/recurrent Qwen3.5 layers).
    """
    temp = max(1e-6, float(temperature))
    sep_prefix: tuple[int, ...] = (
        (gate.sep_id,) if (include_separator and gate.separator != "none" and gate.sep_id is not None) else ()
    )
    base_prefix = tuple(int(i) for i in prefix_after_prompt) + sep_prefix

    def branch_logprobs(action_prefix: tuple[int, ...], allowed_ids: tuple[int, ...]) -> list[float]:
        dec = ccg10.CachedDecoder(model, inputs)
        with torch.inference_mode():
            logits = dec.feed()
            full_prefix = base_prefix + action_prefix
            if full_prefix:
                logits = dec.feed(full_prefix)
            sub = logits[torch.tensor(allowed_ids, device=logits.device, dtype=torch.long)].detach().float() / temp
            lps = torch.log_softmax(sub, dim=-1).cpu().tolist()
        return [float(v) for v in lps]

    probs = gate.trie.action_probs(branch_logprobs)
    total = sum(probs)
    if total > 0 and not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        probs = [p / total for p in probs]
    return probs
