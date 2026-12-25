"""The batched sampler against ccg10.generate_ccg10, one request at a time; the queue; pages that fail."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_sampler as bs  # noqa: E402
import ccg10  # noqa: E402
import rl_grpo as rg  # noqa: E402

MODEL = ROOT / "models" / "GameScaling-0.8B-S3"
needs_model = pytest.mark.skipif(not (MODEL / "tokenizer_config.json").is_file(), reason="needs the released model's processor")
MAX_TOKENS, T = 60, 1.0
TOL = 1e-4                                                 # log probability, float32


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import smoke_models as sm
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = tmp_path_factory.mktemp("tiny")
    sm.tiny_vlm(str(MODEL), out, 0)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(out, dtype=torch.float32, use_kernels=False).eval()
    gate, end = ccg10.build_gate(proc.tokenizer, "required")
    # Random weights never end their reasoning: </think> gets a bonus, so that answers have all lengths up to the limit.
    model.get_output_embeddings().register_forward_hook(
        lambda _m, _i, o: o.index_add(-1, torch.tensor([end]), torch.full((*o.shape[:-1], 1), 9.5)))
    return model, proc, gate, end, rg._tokenizer_eos_ids(proc.tokenizer)


def picture(rng, size):
    from PIL import Image

    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def requests(proc, n=9):
    """One and two turns of two pictures, one picture, text only, long and short text: all left paddings and picture counts."""
    rng, out = np.random.default_rng(0), []
    for i in range(n):
        two = lambda: (picture(rng, (448, 320)), picture(rng, (256, 256)))  # noqa: E731
        turn = lambda im, extra: {"image": im, "extra": extra, "action": ccg10.ccg10_string(2), "msg": None, "cot": "fb@1,2 aim:run_r@3,4"}  # noqa: E731
        if i % 3 == 2:                                     # no picture at all
            enc = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "Say something. " * (1 + 7 * i)}]},
                                            {"role": "assistant", "content": [{"type": "text", "text": "<think>"}]}], tokenize=True,
                                           return_dict=True, return_tensors="pt", add_generation_prompt=False, continue_final_message=True)
        else:
            one = i == 4
            enc = rg.encode_prompt(rg.StepRecord(
                episode_id="", level=5, role=("fb", "wg")[i % 2], t=i, history=[] if i % 3 else [turn(two(), "Open tasks:\n#1" * i)],
                current_image=picture(rng, (448, 320)) if one else two(), current_extra="x " * (5 * i), target_text="", has_msg=False), proc,
                image_loader=lambda im, _h=0: im)
        out.append(bs.Request(dict(enc), seed=1000 + i))
    return out


def alone(setup, r, temperature=T, max_tokens=MAX_TOKENS):
    model, _, gate, end, eos = setup
    record = {}
    with torch.no_grad():
        ids, stats = ccg10.generate_ccg10(model, r.inputs, gate, end, eos, temperature=temperature, max_new_tokens=max_tokens, seed=r.seed,
                                          record=record, keyed=True)
    return ids, record["logps"], record["pi_act"], stats


def backend(setup, temperature=T, max_tokens=MAX_TOKENS):
    model, proc, gate, end, eos = setup
    return bs.BatchedCCG10(model, gate, end, eos, temperature=temperature, max_tokens=max_tokens, pad_id=proc.tokenizer.pad_token_id)


def same(answer, ref):
    ids, logps, pi, stats = ref
    assert answer.ids == ids
    assert np.abs(np.subtract(answer.logps, logps)).max() < TOL
    assert (answer.pi_act is None) == (pi is None) and (pi is None or np.abs(np.subtract(answer.pi_act, pi)).max() < TOL)
    assert {k: answer.stats[k] for k in answer.stats} == {k: stats[k] for k in answer.stats}


@needs_model
@pytest.mark.parametrize("temperature", [1.0, 0.7, 0.0])
def test_a_batch_gives_what_every_request_gets_alone(setup, temperature):
    reqs = requests(setup[1])
    refs = [alone(setup, r, temperature) for r in reqs]
    if temperature:
        lengths = [len(r[0]) for r in refs]
        assert len(set(lengths)) >= 5 and any(r[3]["action_id"] is not None for r in refs)
    for a, ref in zip(backend(setup, temperature).generate(reqs), refs):
        same(a, ref)


@needs_model
def test_neither_the_company_nor_the_order_matters(setup):
    reqs = requests(setup[1])
    refs = [alone(setup, r) for r in reqs]
    b = backend(setup)
    for order in ([3, 0, 8, 5], [8, 1], [6, 7, 2, 4, 0], [5], [2, 5, 8]):
        for i, a in zip(order, b.generate([reqs[i] for i in order])):
            same(a, refs[i])


@needs_model
def test_answers_cut_by_the_token_limit(setup):
    """The limit falls into the reasoning, on </think>, into the forced start of the action, and between its two choices."""
    reqs = requests(setup[1], 4)
    n = min(len(alone(setup, r)[0]) for r in reqs)
    for limit in {1, 2, 3, max(1, n - 24), max(1, n - 12), max(1, n - 3), n - 1, n}:
        b = backend(setup, max_tokens=limit)
        for a, r in zip(b.generate(reqs), reqs):
            same(a, alone(setup, r, max_tokens=limit))


@needs_model
def test_every_step_of_an_answer_without_padding_or_with(setup):
    """The padding itself: one prompt with 1 to 200 masked tokens on its left has the logits it has without them."""
    r = requests(setup[1], 1)[0]
    b = backend(setup)
    device = torch.device("cpu")
    with torch.no_grad():
        x, mask, after = b._collate([r], device)
        ref, _ = b._forward(None, x["ids"], mask, x["pos"], **x["extra"])
        for n in (1, 3, 64, 200):
            pad = lambda t, v: torch.nn.functional.pad(t, (n, 0), value=v)  # noqa: E731
            got, _ = b._forward(None, pad(x["ids"], 5), pad(mask, 0), pad(x["pos"], 0), **x["extra"])
            assert float((got - ref).abs().max()) < TOL, n


def test_draw_is_the_distribution():
    x = torch.tensor([[0.0, 1.0, 2.0, -1.0]]).expand(20000, -1)
    g = torch.Generator().manual_seed(0)
    ids, lps = ccg10.draw(x, torch.randint(0, 2 ** 63 - 1, (20000,), generator=g), 0.8)
    p = torch.softmax(x[0] / 0.8, -1)
    assert torch.allclose(torch.bincount(torch.tensor(ids), minlength=4) / 20000, p, atol=0.012)
    assert lps[0] == pytest.approx(float(p[ids[0]].log()), abs=1e-6)
    many, _ = ccg10.draw(x, torch.arange(20000), 0.8)      # keys next to each other are as good as any
    assert torch.allclose(torch.bincount(torch.tensor(many), minlength=4) / 20000, p, atol=0.012)
    u = ccg10._noise(torch.arange(4), 250_000)
    assert 0 < u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 2e-3 and abs(torch.corrcoef(u)[0, 1:]).max() < 0.01


def test_noise_is_splitmix64_and_a_small_change_of_the_logits_rarely_changes_the_token():
    def ref(k, i, m=2 ** 64 - 1):
        z = (k + (i + 1) * 0x9E3779B97F4A7C15) & m
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        return (((z ^ (z >> 31)) >> 11) + 0.5) * 2.0 ** -53

    k = 1234567890123456789
    assert ccg10._noise(torch.tensor([k]), 50)[0].tolist() == [ref(k, i) for i in range(50)]
    g = torch.Generator().manual_seed(0)
    z = torch.randn(1, 248_320, generator=g).expand(40, -1)            # flat: every token is a tail token
    keys = torch.randint(0, 2 ** 63 - 1, (40,), generator=g)
    near = z + 1e-3 * torch.randn(z.shape, generator=g)                # a hundred times what float32 rounding does
    assert sum(a == b for a, b in zip(ccg10.draw(z, keys, 1.0)[0], ccg10.draw(near, keys, 1.0)[0])) >= 39


# ---------------------------------------------------------------- the queue

class Echo:
    """A backend without a model; `fail(n)` says what to raise for a batch of n."""

    def __init__(self, fail=lambda n: None):
        self.fail, self.sizes = fail, []

    def generate(self, reqs):
        err = self.fail(len(reqs))
        if err is not None:
            raise err
        self.sizes.append(len(reqs))
        return [bs.Answer([r.seed], [0.0], None, {}) for r in reqs]


def many_pages(service, backend, pages, rounds, per=2):
    got, errors = {}, []
    together = threading.Barrier(pages)

    def play(i):
        try:
            with service.page():
                together.wait(10)
                for t in range(rounds):
                    seeds = [1000 * i + 10 * t + k for k in range(per)]
                    got[i, t] = [a.ids[0] for a in service.ask([(backend, bs.Request({}, s)) for s in seeds])] == seeds
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=play, args=(i,)) for i in range(pages)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert not any(t.is_alive() for t in threads)
    return got, errors


def test_a_batch_starts_when_all_pages_wait():
    e = Echo()
    with bs.BatchService(64, wait_ms=10_000) as s:         # nobody waits ten seconds
        t0 = time.monotonic()
        got, errors = many_pages(s, e, pages=4, rounds=5)
        assert time.monotonic() - t0 < 5 and not errors and len(got) == 20 and all(got.values())
        assert max(e.sizes) == 8 and sum(e.sizes) == 40


@pytest.mark.parametrize("err", [torch.OutOfMemoryError("CUDA out of memory"), RuntimeError("MPS backend out of memory"),
                                 RuntimeError("[enforce fail] DefaultCPUAllocator: can't allocate memory")])
def test_without_memory_the_batch_is_halved_and_nothing_is_lost(err):
    e = Echo(lambda n: err if n > 2 else None)
    with bs.BatchService(8, wait_ms=2000) as s:
        got, errors = many_pages(s, e, pages=4, rounds=6)
        assert not errors and len(got) == 24 and all(got.values())
        assert s.limit == 2 and [x["to"] for x in s.stats()["batch_shrunk"]] == [4, 2] and max(e.sizes) == 2


def test_little_free_memory_halves_the_batch_before_it_is_gone(monkeypatch):
    import psutil

    free = iter([10, 10])
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": next(free, 9000) * 2 ** 20})())
    e = Echo()
    with bs.BatchService(8, wait_ms=2000, min_free_mb=500) as s:
        got, errors = many_pages(s, e, pages=4, rounds=4)
        assert not errors and all(got.values()) and s.limit == 2


@pytest.mark.parametrize("err", [ValueError("a bug"), torch.OutOfMemoryError("out of memory")])
def test_a_model_that_fails_stops_everyone(err):
    e = Echo(lambda n: err)                                # out of memory even for one request
    with bs.BatchService(4, wait_ms=5) as s:
        _, errors = many_pages(s, e, pages=3, rounds=2)
        assert len(errors) == 3 and all(isinstance(x, bs.PolicyError) for x in errors)


@needs_model
def test_a_halved_batch_gives_the_same_answers(setup):
    reqs = requests(setup[1], 6)
    refs = [alone(setup, r) for r in reqs]
    real = backend(setup)

    class Small:
        def generate(self, rs):
            if len(rs) > 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real.generate(rs)

    small = Small()
    with bs.BatchService(6, wait_ms=5) as s:
        for a, ref in zip(s.ask([(small, r) for r in reqs]), refs):
            same(a, ref)
        assert s.limit in (1, 2)


def test_log_probabilities_are_those_of_the_update_over_the_whole_vocabulary():
    """float32 log_softmax on the CPU misses this by 1e-4 once a confident distribution has 248 thousand small terms."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 248_320, generator=g) * 1.5
    z[torch.arange(4), torch.arange(4) * 1000] = 18.0      # one likely token and a long tail
    ids, lp = ccg10.draw(z, torch.arange(4), 1.0)
    want = rg.masked_token_logprobs(z, torch.tensor(ids), torch.full((4, 1), -1), temperature=1.0)[0]
    assert max(abs(a - b) for a, b in zip(lp, want.tolist())) < 2e-6
    one = ccg10._pick(z[0], None, 0.0, None)               # evaluation and serving
    assert one[0] == 0 and abs(one[1] - float(torch.log_softmax(z[0].double(), -1)[0])) < 1e-12
    f32 = torch.log_softmax(z, -1).gather(1, torch.tensor(ids)[:, None])[:, 0]
    print("float32 log_softmax is off by", float((f32 - want).abs().max()))


# ---------------------------------------------------------------- pages that fail

class Cfg:
    group_size, cap, seed, rollout_retries, comm, conflict_mechanism, history = 4, 5, 0, 2, "msg", "none", 1


@pytest.fixture
def played(monkeypatch):
    """collect_group with episodes that only ask and wait; `crash(k, attempt)` says whether the page fails."""
    import ctde_rollout as cr
    import live_env
    import voi_estimator as ve

    tries, opened, discarded = {}, [], []

    class Pool:
        n = 3

        def open(self, page, level, seed, conflict=None):
            opened.append(page)
            return object()

        def discard(self, page):
            discarded.append(page)

    class Episode:
        def __init__(self, env, cfg, policies, *, seed, cap, frames_dir, partner_role):
            self.k, self.policy, self.dir = int(frames_dir.name[5:7]), policies["fb"], frames_dir

        def run(self, critic, est, device):
            est.record_main_steps(10)
            assert not list(self.dir.iterdir())            # nothing left of a try before this one
            (self.dir / "0000.jpg").write_bytes(b"x")
            a = [self.policy.service.ask([(self.policy.backend, bs.Request({}, 100 * self.k + t))])[0].ids[0] for t in range(3)]
            tries[self.k] = tries.get(self.k, 0) + 1
            if Pool.crash(self.k, tries[self.k]):
                raise live_env.PageError("Target crashed")
            return {"answers": a}

    monkeypatch.setattr(cr, "Episode", Episode)

    def go(tmp_path, crash, backend=None):
        Pool.crash = staticmethod(crash)
        est, report = ve.OnlineVoIEstimator(), {}
        with bs.BatchService(8, wait_ms=5) as s:
            policy = bs.BatchedPolicy(s, backend or Echo(), None)
            got = cr.collect_group(Pool(), 5, Cfg, policy, None, None, est, tmp_path / "it", 0, report=report)
        return got, est, report, tries, discarded

    return go


def test_a_crashed_page_costs_a_try_and_nothing_else(played, tmp_path):
    import json

    got, est, report, tries, discarded = played(tmp_path, lambda k, n: k == 1 and n == 1 or k == 3 and n <= 2)
    assert [e["episode"] for e, _ in got] == [0, 1, 2, 3] and [e["answers"] for e, _ in got] == [[100 * k + t for t in range(3)] for k in range(4)]
    assert (report["page_failures"], report["episodes_lost"]) == (3, 0) and len(discarded) == 3
    assert est.total_main_steps == 40                      # a failed try leaves nothing in the counters
    log = json.loads((tmp_path / "it" / "page_failures.json").read_text())
    assert sorted((x["episode"], x["try"], x["lost"]) for x in log) == [(1, 1, False), (3, 1, False), (3, 2, False)]


def test_a_lost_episode_is_written_down(played, tmp_path):
    import json

    got, est, report, tries, _ = played(tmp_path, lambda k, n: k == 2)
    assert [e["episode"] for e, _ in got] == [0, 1, 3] and report["episodes_lost"] == 1 and tries[2] == 3
    log = json.loads((tmp_path / "it" / "page_failures.json").read_text())
    assert [x["lost"] for x in log] == [False, False, True] and all("crashed" in x["error"] for x in log)


def test_all_episodes_lost_or_a_broken_model_stops_the_run(played, tmp_path):
    import ctde_rollout as cr

    with pytest.raises(cr.NoEpisodes, match="all 4 episodes were lost"):
        played(tmp_path / "a", lambda k, n: True)
    with pytest.raises(bs.PolicyError, match="a bug"):
        played(tmp_path / "b", lambda k, n: False, Echo(lambda n: ValueError("a bug")))


# ---------------------------------------------------------------- the real game

ASK = "<think>\nfb@4,5 aim:stride_l@3,5\n<msg>NEED green platform @5,4: my route is completely blocked here</msg>\n</think>\n\n"
SILENT = "<think>\nfb@4,5 aim:hold@3,5\n</think>\n\n"
WRITES_ON = "<think>\nfb@4,5 aim:hold@3,5 and so on"           # the token limit: no action


class Scripted:
    """Answers from the prompt's text and the seed alone. Not from the pictures: gems and liquids move from the moment a page
    has loaded, so two loads of a level differ in a few pixels, whatever the sampler does."""

    def __init__(self, tok):
        self.tok, self.sizes = tok, []

    def generate(self, reqs):
        import random
        import zlib

        self.sizes.append(len(reqs))
        out = []
        for r in reqs:
            text = zlib.crc32(np.asarray(r.inputs["input_ids"][0].tolist(), dtype=np.int64).tobytes())
            rng = random.Random(f"{r.seed}/{text}")
            u, a = rng.random(), ccg10.ccg10_string(rng.randrange(10))
            say = WRITES_ON if u < 0.1 else (ASK if u < 0.6 else SILENT) + a
            ids = self.tok.encode(say, add_special_tokens=False)
            out.append(bs.Answer(ids, [-rng.random() for _ in ids], None, {}))
        return out


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    """play(pages, batch, breaks) -> (group, estimator, report, folder): four episodes of training level 5 with forks."""
    import critic_ccg as cc
    import ctde_rollout as cr
    import live_env
    import train_grpo as tg
    import voi_estimator as ve
    from transformers import AutoProcessor

    if not (live_env.GW / "games" / "benchmark").exists() or not (MODEL / "tokenizer_config.json").is_file():
        pytest.skip("needs third_party games and the released model's processor")
    proc = AutoProcessor.from_pretrained(MODEL)
    cfg = tg.load_config(ROOT / "configs/rl/ctde_ccg_v3.json", {
        "device": "cpu", "conflict_mechanism": "none", "smoke_level": 5, "smoke_ref_prefix": True, "verify_forks": True, "group_size": 4,
        "cap": 6, "voi_h_star": 3})
    torch.manual_seed(0)
    critic = cc.CCGPrivilegedCritic(state_dim=cc.AugmentedStateEncoder().dim, hidden_dim=32)

    def play(pages, batch, breaks=None, timeout=180.0):
        out, report = tmp_path_factory.mktemp("group"), {}
        est = ve.OnlineVoIEstimator(ve.VoIConfig(h_star=3, max_extra_rollout_ratio=10.0, enforce_rollout_budget=True), critic=critic)
        backend = Scripted(proc.tokenizer)
        with bs.BatchService(batch, wait_ms=20) as service, live_env.LivePool(pages, call_timeout_s=timeout) as pool:
            if breaks:
                breaks(pool)
            group = cr.collect_group(pool, 5, cfg, bs.BatchedPolicy(service, backend, proc, image_loader=cr.open_image), None, critic, est,
                                     out, 0, "cpu", report)
        return group, est, report, out, backend

    return play


def same_group(a, b):
    """Every field of every episode, except the log probabilities' last bits, which this backend does not have."""
    import json

    assert len(a) == len(b) == 4
    for (x, _), (y, _) in zip(a, b):
        assert json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def test_pages_and_batches_do_not_change_an_episode(game, tmp_path):
    import json

    one, est1, *_ = game(1, 1)
    many, est4, report, out, backend = game(3, 4)
    same_group(one, many)
    assert max(backend.sizes) > 2                          # pages did share batches
    assert (est1.fork_count, est1.total_fork_steps, est1.total_main_steps) == (est4.fork_count, est4.total_fork_steps, est4.total_main_steps)
    msgs = [m for e, _ in many for m in e["critic"]["messages"]]
    forks = [m for m in msgs if m["forked"]]
    assert forks and all(m["check"][k] for m in forks for k in ("same_start", "same_rewards", "same_critic_states", "same_tokens", "same_pictures"))
    # Answers without an action: counted, and as many as there are in the log.
    logged = sum(bool(s[r].get("no_action")) for e, _ in many for s in e["steps_log"] for r in ("fb", "wg"))
    assert logged > 0 and logged == sum(e["errors"].get("no_action", 0) for e, _ in many)
    assert report == {"page_failures": 0, "episodes_lost": 0, "pages": 3} and not (out / "page_failures.json").exists()
    assert [json.loads((out / f"L05_g{k:02d}.json").read_text())["episode"] for k in range(4)] == [0, 1, 2, 3]


def test_a_browser_that_crashes_and_one_that_hangs(game):
    """One renderer is killed and another loops for ever, in the middle of an episode. The group comes out as without them."""
    import json

    def breaks(pool):
        import asyncio

        opened, lock, load = [], threading.Lock(), pool.open

        def broken(i, *a, **k):
            env = load(i, *a, **k)
            with lock:
                nth = len(opened)
                opened.append(i)
            step, count = env.step, [0]

            def go(*aa):
                count[0] += 1
                if count[0] == 7 and nth == 0:             # the reference takes five steps, then the policy plays
                    async def crash():
                        s = await env._page.context.new_cdp_session(env._page)
                        await s.send("Page.crash")

                    asyncio.run_coroutine_threadsafe(crash(), pool._loop)
                if count[0] == 7 and nth == 1:
                    pool.call_timeout_s = 5.0
                    try:
                        env._call("() => { while (true) {} }")
                    finally:
                        pool.call_timeout_s = 60.0
                return step(*aa)

            env.step = go
            return env

        pool.open = broken

    good, est, *_ = game(3, 4)
    got, est2, report, out, _ = game(3, 4, breaks, 60.0)
    same_group(good, got)
    assert est.total_main_steps == est2.total_main_steps and est.fork_count == est2.fork_count
    assert report["page_failures"] == 2 and report["episodes_lost"] == 0
    log = json.loads((out / "page_failures.json").read_text())
    assert len(log) == 2 and not any(x["lost"] for x in log) and sorted(x["error"] for x in log) == [
        "TimeoutError: no answer after 5 s", "the page crashed"]
