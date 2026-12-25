"""Batched sampling for Stage 3: many pages ask, one thread answers them in batches.

`BatchedCCG10` decodes a batch of prompts with the result `ccg10.generate_ccg10(..., inverse_cdf=True)` gives for each of them alone: the same random
numbers (they belong to the request, see `Request.seed`), the same tokens, log probabilities and `pi_act` up to rounding. In
float32 rounding is about 1e-6; in bf16 the other rows of a batch change the last bits, and now and then a token.

How rows stay independent in Qwen3.5: prompts are padded on the left, the padding is masked, the linear attention layers get
zeros there (their convolution starts from zeros anyway and a zero input leaves the recurrent state at zero), and every row
carries its own M-RoPE positions. A row that is done leaves the batch. Rows that wrote `</think>` wait and then take the action
together: the forced tokens in one forward, and one more for every second-level branch of the trie.

`BatchService` is the queue between the pages and the models. Its backend can be anything with
`generate(requests) -> answers` (one Answer per Request, in order); BatchedCCG10 is the one for a model in this process.
"""
from __future__ import annotations

import copy
import inspect
import queue
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import ccg10
import rl_grpo as rg


class PolicyError(RuntimeError):
    """The model failed, not a page: the iteration cannot go on."""


@dataclass
class Request:
    inputs: dict[str, Any]                                 # rl_grpo.encode_prompt: one prompt, no padding
    seed: int                                              # eval_sema.request_seed(episode, step, role)


@dataclass
class Answer:
    ids: list[int]
    logps: list[float]
    pi_act: list[float] | None
    stats: dict[str, Any]


class Backend(Protocol):
    def generate(self, requests: Sequence[Request]) -> list[Answer]: ...


# ------------------------------------------------------------------ cache rows

def _states(layer: Any) -> list[dict[Any, Any]]:
    return [d for d in (getattr(layer, "conv_states", None), getattr(layer, "recurrent_states", None)) if isinstance(d, dict)]


def _rows(cache: Any, idx: Any) -> Any:
    """A new cache with the rows `idx` (KV and linear attention states); nothing is shared with the old one."""
    out = copy.copy(cache)
    out.layers = []
    for layer in cache.layers:
        new = copy.copy(layer)
        if getattr(layer, "keys", None) is not None:
            new.keys, new.values = layer.keys[idx], layer.values[idx]
        for name in ("conv_states", "recurrent_states"):
            d = getattr(layer, name, None)
            if isinstance(d, dict):
                setattr(new, name, {k: None if v is None else v[idx] for k, v in d.items()})
        out.layers.append(_own(new))
    return out


def _own(layer: Any) -> Any:
    """copy.copy shares the small bookkeeping objects of a linear attention layer, some of which are updated in place."""
    import torch

    for k, v in list(vars(layer).items()):
        if k in ("keys", "values", "conv_states", "recurrent_states"):
            continue
        if torch.is_tensor(v):
            setattr(layer, k, v.clone())
        elif isinstance(v, (dict, list)):
            setattr(layer, k, copy.deepcopy(v))
    return layer


def _merge(caches: Sequence[Any], lengths: Sequence[int]) -> Any:
    """One cache from caches of one row each, whose last `lengths[i]` KV positions are real; KV padded on the left."""
    import torch

    width = max(lengths)
    out = copy.copy(caches[0])
    out.layers = []
    for parts in zip(*(c.layers for c in caches)):
        new = _own(copy.copy(parts[0]))
        if getattr(new, "keys", None) is not None:
            for name in ("keys", "values"):
                setattr(new, name, torch.cat([torch.nn.functional.pad(getattr(p, name)[:, :, -n:], (0, 0, width - n, 0))
                                              for p, n in zip(parts, lengths)]))
        for name in ("conv_states", "recurrent_states"):
            d = getattr(new, name, None)
            if isinstance(d, dict):
                setattr(new, name, {k: None if v is None else torch.cat([getattr(p, name)[k] for p in parts]) for k, v in d.items()})
        out.layers.append(new)
    return out


# ------------------------------------------------------------------ decoding

@dataclass
class _Row:
    at: int                                                # index of the request
    generator: Any
    ids: list[int] = field(default_factory=list)
    logps: list[float] = field(default_factory=list)
    finish: str = "length"


class BatchedCCG10:
    """Backend for a Qwen3.5 model in this process. The gate must write the separator (as in RL), not choose it."""

    def __init__(self, model: Any, gate: ccg10.CCG10ActionGate, think_end_id: int, eos_ids: Sequence[int], *, temperature: float,
                 max_tokens: int, bf16_autocast: bool = False, pad_id: int = 0):
        self.model, self.gate, self.think_end, self.eos = model, gate, int(think_end_id), set(eos_ids)
        self.temperature, self.max_tokens, self.autocast, self.pad_id = float(temperature), int(max_tokens), bool(bf16_autocast), int(pad_id)
        self.cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        tail: list[int] = []
        while len(gate.allowed(tail)) == 1:
            tail.append(gate.allowed(tail)[0])
        if not gate._split(tail)[1]:
            raise ValueError("the separator before the action must not be a choice (ccg10.build_gate(..., 'required'))")
        self.forced = tail                                 # after </think>, up to the first choice

    # ------------------------------------------------------------ forward

    def _forward(self, cache: Any, ids: Any, mask: Any, pos: Any, **extra: Any) -> tuple[Any, Any]:
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1,
                         **{self.cache_arg: cache}, **extra)
        return out.logits[:, -1], getattr(out, self.cache_arg)

    def _collate(self, requests: Sequence[Request], device: Any) -> tuple[dict[str, Any], Any, Any]:
        """Left-padded model inputs, the attention mask, and the position of the next token of every row."""
        import torch

        width = max(r.inputs["input_ids"].shape[1] for r in requests)
        pad = lambda x, v: torch.nn.functional.pad(x, (width - x.shape[1], 0), value=v)  # noqa: E731
        ids = torch.cat([pad(r.inputs["input_ids"], self.pad_id) for r in requests])
        mask = torch.cat([pad(torch.ones_like(r.inputs["input_ids"]), 0) for r in requests])
        kinds = torch.cat([pad(r.inputs["mm_token_type_ids"] if "mm_token_type_ids" in r.inputs else torch.zeros_like(r.inputs["input_ids"]), 0)
                           for r in requests])
        extra = {}
        for k in ("pixel_values", "image_grid_thw"):       # a row without pictures adds none
            have = [r.inputs[k] for r in requests if r.inputs.get(k) is not None]
            if have:
                extra[k] = torch.cat(have).to(device)
        pos, _ = self.model.model.get_rope_index(ids, mm_token_type_ids=kinds, image_grid_thw=extra["image_grid_thw"].cpu() if extra else None,
                                                 attention_mask=mask)
        after = pos.amax(dim=(0, 2)) + 1                   # M-RoPE: pictures take fewer positions than tokens
        return {"ids": ids.to(device), "pos": pos.to(device), "extra": extra}, mask.to(device), after.to(device)

    def generate(self, requests: Sequence[Request]) -> list[Answer]:
        import torch

        device = next(self.model.parameters()).device
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.autocast):
            return self._generate(requests, device)

    def _generate(self, requests: Sequence[Request], device: Any) -> list[Answer]:
        import torch

        x, mask, after = self._collate(requests, device)
        logits, cache = self._forward(None, x["ids"], mask, x["pos"], **x["extra"])
        del x
        rows = [_Row(i, torch.Generator().manual_seed(int(r.seed))) for i, r in enumerate(requests)]
        done: list[_Row] = []
        parked: list[tuple[_Row, Any, int, int]] = []      # row, its cache, real KV positions, next position
        while rows:
            u = torch.tensor([ccg10.uniform(r.generator, self.temperature) for r in rows], dtype=torch.float64)
            stay = []
            for j, (r, tid, lp) in enumerate(zip(rows, *ccg10.draw(logits, u, self.temperature))):
                r.ids.append(tid)
                r.logps.append(lp)
                if tid == self.think_end:
                    if len(r.ids) + len(self.forced) < self.max_tokens:
                        parked.append((r, _rows(cache, slice(j, j + 1)) if len(rows) > 1 else cache, int(mask[j].sum()), int(after[j])))
                    done.append(r)
                elif tid in self.eos:
                    r.finish = "stop"
                    done.append(r)
                elif len(r.ids) >= self.max_tokens:
                    done.append(r)
                else:
                    stay.append(j)
            if not stay:
                break
            if len(stay) < len(rows):
                rows, idx = [rows[j] for j in stay], torch.tensor(stay, device=device)
                cache, mask, after = _rows(cache, idx), mask[idx], after[idx]
            mask = torch.cat([mask, mask.new_ones(len(rows), 1)], 1)
            pos = after[None, :, None].expand(3, -1, 1)
            after = after + 1
            logits, cache = self._forward(cache, torch.tensor([[r.ids[-1]] for r in rows], device=device), mask, pos)
        del cache, logits

        parked.sort(key=lambda p: p[0].at)
        table = self._action_logits(parked, device) if parked else {}
        where = {id(p[0]): i for i, p in enumerate(parked)}
        out: list[Answer | None] = [None] * len(requests)
        for r in done:
            out[r.at] = self._act(r, table, where.get(id(r)))
        return out  # type: ignore[return-value]

    # ------------------------------------------------------------ the action

    def _action_logits(self, parked: list, device: Any) -> dict[tuple[int, ...], tuple[tuple[int, ...], Any]]:
        """{tokens after </think> up to a choice: (allowed tokens, their logits for every parked row, on the CPU)}"""
        import torch

        n = [p[2] for p in parked]
        cache = _merge([p[1] for p in parked], n)
        mask = torch.zeros((len(n), max(n)), dtype=torch.long, device=device)
        for i, k in enumerate(n):
            mask[i, max(n) - k:] = 1
        after = torch.tensor([p[3] for p in parked], device=device)

        def feed(cache: Any, mask: Any, after: Any, chunk: list[int]) -> tuple[Any, Any, Any, Any]:
            b = mask.shape[0]
            mask = torch.cat([mask, mask.new_ones(b, len(chunk))], 1)
            pos = (after[:, None] + torch.arange(len(chunk), device=device))[None].expand(3, -1, -1)
            logits, cache = self._forward(cache, torch.tensor([chunk] * b, device=device), mask, pos)
            return logits, cache, mask, after + len(chunk)

        table: dict[tuple[int, ...], tuple[tuple[int, ...], Any]] = {}

        def explore(tail: list[int], chunk: list[int], cache: Any, mask: Any, after: Any) -> None:
            logits, cache, mask, after = feed(cache, mask, after, chunk)
            allowed = self.gate.allowed(tail)
            table[tuple(tail)] = (allowed, logits.detach().float()[:, torch.tensor(allowed, device=device)].cpu())
            for tid in allowed:
                more = [tid]
                while len(self.gate.allowed(tail + more)) == 1:
                    more.append(self.gate.allowed(tail + more)[0])
                if self.gate.allowed(tail + more):
                    explore(tail + more, more, _fork(cache), mask, after)

        explore(list(self.forced), [self.think_end, *self.forced], cache, mask, after)
        return table

    def _act(self, r: _Row, table: dict, i: int | None) -> Answer:
        """The end of ccg10.generate_ccg10 for one row, with the logits already there."""
        import torch

        stats = {"finish": r.finish, "action_id": None, "decisions": 0, "think_closed": False}
        pi_act = None
        if r.ids[-1] == self.think_end:
            tail: list[int] = []
            skip = len(self.forced) - len(self.gate._split(self.forced)[1])      # the separator is not part of the trie's paths
            while len(r.ids) < self.max_tokens:
                allowed = self.gate.allowed(tail)
                if not allowed:
                    break
                if len(allowed) == 1:
                    tid, lp = allowed[0], 0.0
                else:
                    x = table[tuple(tail)][1][i]
                    if pi_act is None:
                        temp = self.temperature if self.temperature > 0 else 1.0
                        head = tuple(self.forced[:skip])
                        pi_act = self.gate.trie.action_probs(
                            lambda prefix, _allowed: torch.log_softmax(table[head + tuple(prefix)][1][i] / temp, dim=-1).tolist())
                    k, lp = ccg10._pick(x, None, self.temperature, r.generator, inverse_cdf=True)
                    tid = allowed[k]
                    stats["decisions"] += 1
                tail.append(tid)
                r.ids.append(tid)
                r.logps.append(lp)
            stats["action_id"] = self.gate.action_id(tail)
            if stats["action_id"] is not None:
                stats["finish"] = "stop"
        stats["new_tokens"] = len(r.ids)
        return Answer(r.ids, r.logps, pi_act, stats)


def _fork(cache: Any) -> Any:
    """The same rows, to be continued differently: linear attention states are updated in place, so they are copied."""
    out = _rows(cache, slice(None))
    for layer in out.layers:
        for d in _states(layer):
            for k, v in d.items():
                d[k] = None if v is None else v.clone()
    return out


# ------------------------------------------------------------------ the queue

def out_of_memory(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or (
        isinstance(exc, RuntimeError) and any(s in str(exc).lower() for s in ("out of memory", "not enough memory", "can't allocate memory")))


def free_cache() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


class BatchService:
    """Collects the requests of all pages and answers them in batches, one batch at a time, whichever model it is for.

    A batch starts when it is full, when every page waits for an answer, or when its oldest request has waited `wait_ms`.
    Without memory for a batch, its size is halved for the rest of the run and the same requests are answered in parts, with
    the same result. `min_free_mb` does that before the memory is gone, for the CPU (and MPS), where running out does not raise
    an exception but ends the process.
    """

    def __init__(self, batch_size: int, wait_ms: float = 25.0, *, min_free_mb: float = 0.0):
        self.limit, self.wait_s, self.min_free_mb = max(1, int(batch_size)), wait_ms / 1000.0, float(min_free_mb)
        self.waiting: dict[int, deque[tuple[float, Backend, Request, Future]]] = {}
        self.busy = 0                                      # pages that may still ask something before the batch starts
        self.cond = threading.Condition()
        self.error: BaseException | None = None
        self.closed = False
        self.reset_stats()
        self.thread = threading.Thread(target=self._run, name="batch-sampler", daemon=True)
        self.thread.start()

    def reset_stats(self) -> None:
        self.sizes: Counter = Counter()
        self.seconds = 0.0
        self.shrunk: list[dict[str, Any]] = []

    def stats(self) -> dict[str, Any]:
        n = sum(self.sizes.values())
        return {"batches": n, "batch_mean": round(sum(k * v for k, v in self.sizes.items()) / n, 2) if n else 0.0,
                "batch_hist": {str(k): v for k, v in sorted(self.sizes.items())}, "model_seconds": round(self.seconds, 3),
                "batch_limit": self.limit, "batch_shrunk": list(self.shrunk)}

    # ------------------------------------------------------------ for the pages

    def __enter__(self) -> "BatchService":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.thread.join(60)

    def page(self) -> "_Page":
        """`with service.page():` around a thread that asks, so that nobody waits for a page that is not playing."""
        return _Page(self)

    def ask(self, asked: Sequence[tuple[Backend, Request]]) -> list[Answer]:
        """All requests one page can make at once; blocks until they are answered."""
        futures: list[Future] = []
        inside = getattr(threading.current_thread(), "_sema_page", None) is self
        with self.cond:
            if self.error is not None or self.closed:
                raise PolicyError("the sampler has stopped") from self.error
            now = time.monotonic()
            for backend, req in asked:
                f: Future = Future()
                self.waiting.setdefault(id(backend), deque()).append((now, backend, req, f))
                futures.append(f)
            self.busy -= inside
            self.cond.notify_all()
        try:
            return [f.result() for f in futures]
        finally:
            with self.cond:
                self.busy += inside

    # ------------------------------------------------------------ the thread

    def _next(self) -> list[tuple[float, Backend, Request, Future]] | None:
        with self.cond:
            while True:
                queues = [q for q in self.waiting.values() if q]
                if self.closed and not queues:
                    return None
                if queues:
                    q = max(queues, key=len) if any(len(q) >= self.limit for q in queues) else min(queues, key=lambda q: q[0][0])
                    left = q[0][0] + self.wait_s - time.monotonic()
                    if len(q) >= self.limit or self.busy <= 0 or left <= 0 or self.closed:
                        return [q.popleft() for _ in range(min(len(q), self.limit))]
                    self.cond.wait(left)
                else:
                    self.cond.wait()

    def _shrink(self, size: int, why: str) -> None:
        self.limit = max(1, size // 2)
        self.shrunk.append({"from": size, "to": self.limit, "why": why[:200]})
        print(f"[sampler] batch {size} -> {self.limit}: {why[:200]}", flush=True)

    def _run(self) -> None:
        while (batch := self._next()) is not None:
            while batch:
                if self.min_free_mb and min(len(batch), self.limit) > 1:
                    import psutil

                    free = psutil.virtual_memory().available / 2 ** 20
                    if free < self.min_free_mb:
                        self._shrink(min(len(batch), self.limit), f"{free:.0f} MB free, {self.min_free_mb:.0f} wanted")
                now, answers, failed = batch[: self.limit], None, None
                t0 = time.perf_counter()
                try:
                    answers = now[0][1].generate([x[2] for x in now])
                    if len(answers) != len(now):
                        raise RuntimeError(f"{len(answers)} answers to {len(now)} requests")
                except BaseException as exc:  # noqa: BLE001 - handed to the pages that wait for it
                    failed = exc.with_traceback(None)      # its frames hold the tensors of the batch
                self.seconds += time.perf_counter() - t0
                if failed is None:
                    self.sizes[len(now)] += 1
                    for x, a in zip(now, answers):
                        x[3].set_result(a)
                    batch = batch[len(now):]
                elif out_of_memory(failed) and len(now) > 1:
                    free_cache()
                    self._shrink(len(now), f"{type(failed).__name__}: {failed}")
                else:
                    self._fail(failed, batch)
                    return

    def _fail(self, exc: BaseException, batch: list) -> None:
        with self.cond:
            self.error = exc
            for x in [*batch, *(x for q in self.waiting.values() for x in q)]:
                err = PolicyError(f"{type(exc).__name__}: {exc}")
                err.__cause__ = exc
                x[3].set_exception(err)
            self.waiting.clear()


class _Page:
    def __init__(self, service: BatchService):
        self.s = service

    def __enter__(self) -> BatchService:
        threading.current_thread()._sema_page = self.s  # type: ignore[attr-defined]
        with self.s.cond:
            self.s.busy += 1
        return self.s

    def __exit__(self, *exc: Any) -> None:
        threading.current_thread()._sema_page = None  # type: ignore[attr-defined]
        with self.s.cond:
            self.s.busy -= 1
            self.s.cond.notify_all()


class BatchedPolicy:
    """What ctde_rollout.LocalCCG10Policy is, for many threads: `ask_all([(policy, step, seed), ...])` or `policy(step, seed)`."""

    def __init__(self, service: BatchService, backend: Backend, processor: Any, image_loader: Callable | None = None):
        self.service, self.backend, self.processor, self.image_loader = service, backend, processor, image_loader
        self.spare: queue.LifoQueue = queue.LifoQueue()    # a tokenizer must not be used by two threads at once
        self.count = threading.Lock()
        self.calls, self.seconds, self.tokens = 0, 0.0, 0

    def encode(self, step: rg.StepRecord, seed: int) -> Request:
        try:
            proc = self.spare.get_nowait()
        except queue.Empty:
            proc = copy.deepcopy(self.processor)
        try:
            return Request(dict(rg.encode_prompt(step, proc, image_loader=self.image_loader)), int(seed))
        finally:
            self.spare.put(proc)

    def finish(self, a: Answer, seconds: float) -> tuple[str, dict[str, Any]]:
        with self.count:
            self.calls, self.seconds, self.tokens = self.calls + 1, self.seconds + seconds, self.tokens + len(a.ids)
        text = "<think>" + self.processor.tokenizer.decode(a.ids, skip_special_tokens=False)
        return text, {"token_ids": a.ids, "logps": a.logps, "pi_act": a.pi_act, "stats": a.stats}

    def __call__(self, step: rg.StepRecord, seed: int) -> tuple[str, dict[str, Any]]:
        return ask_all([(self, step, seed)])[0]


def ask_all(asked: Sequence[tuple[Callable, rg.StepRecord, int]]) -> list[tuple[str, dict[str, Any]]]:
    """The answers to several requests of one page, batched where the policies can do that."""
    if not all(isinstance(p, BatchedPolicy) for p, _, _ in asked) or len({id(p.service) for p, _, _ in asked}) != 1:
        return [p(step, seed) for p, step, seed in asked]
    t0 = time.perf_counter()
    answers = asked[0][0].service.ask([(p.backend, p.encode(step, seed)) for p, step, seed in asked])
    took = (time.perf_counter() - t0) / len(asked)
    return [p.finish(a, took) for (p, _, _), a in zip(asked, answers)]
