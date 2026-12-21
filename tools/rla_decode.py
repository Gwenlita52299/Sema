"""Single-token CUDA graph for batched Qwen3.5 rollouts with Transformers 5.26."""

import torch
from transformers import StaticCache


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
    """HF custom_generate callback. The processor, sampler and stopping criteria stay outside capture."""

    def __init__(self, capacity=1024):
        self.batches = {}
        self.capacity = capacity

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
