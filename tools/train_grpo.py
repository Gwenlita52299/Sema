"""Outer GRPO training driver for SEMA RL-A (task milestones) and RL-B (lexicographic `<msg>` efficiency).

Connects live in-process policy rollouts (`tools/eval_sema.py --trace frames --clock fixed` over G concurrent
headless browsers) directly to the dual-bucket grammar-masked GRPO updater (`tools/rl_grpo.py`), using
variance-weighted `LevelSampler` (Q57) strictly over training levels (never touching `stuck_points.HOLDOUT`).

Usage:
    .venv/bin/python tools/train_grpo.py --config configs/rl/rla_step2d_msg.json
    .venv/bin/python tools/train_grpo.py --config configs/rl/rla_step2d_msg.json --iterations 2 --group-size 2 --cap 40
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import contextlib
import datetime as dt
import gzip
import json
import math
import os
import queue as queue_mod
import random
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "third_party/GameScaling/evaluation/bench_eval/gameworld",
          ROOT / "third_party/GameScaling"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import critic_ccg as ccg_critic  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import eval_sema as ev  # noqa: E402
import prompt_contract as pc  # noqa: E402
import rl_grpo as rg  # noqa: E402
import sema_format as sf  # noqa: E402
import mech_validator as mv  # noqa: E402
import sidecar_events as se  # noqa: E402
import voi_estimator as voi  # noqa: E402

EOS_STRINGS = ("<|im_end|>", "<|endoftext|>")


@dataclass
class TrainGRPOConfig:
    # Model & output
    model: str = "checkpoints/sft_step2d_msg/final_bf16"
    ref_model: str = ""                         # defaults to `model` (RL-A); set to RL-A final for RL-B
    output_dir: str = "checkpoints/rla_step2d_msg"
    device: str = "cuda"                        # "cuda" | "mps" | "cpu"
    dtype: str = "float32"                      # master weight dtype ("float32" + bf16_autocast recommended)
    bf16_autocast: bool = True
    cudnn_sdp: bool = False                     # False disables cuDNN SDPA (avoids ~2.6-8s plan-build overhead on H100)
    gradient_checkpointing: bool = True
    ref_device: str = "same"                    # "same" (bf16 on GPU, ~1.7 GB) | "cpu"

    # Rollout environment (must match SFT checkpoint format)
    levels: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8])
    comm: str = "msg"                           # "msg" | "none" (paired Q62/Q63 control)
    view: str = "occluded"
    clock: str = "fixed"
    softlock: str = "stop"
    cap: int | None = None                      # None uses sidecar step_cap (Q70); set only for smoke tests
    history: int = 1                            # these three as in prompt_contract.V31; the checkpoint has to say the same
    hist_actions: str = "full"
    image_height: int = sf.COMPACT_HEIGHT
    crop_viewport: bool = True
    prompt_style: str = "v3"
    allow_smoke_model: bool = False             # SMOKE RUNS ONLY: weights made with smoke-run data are refused otherwise
    prompt_unchecked: bool = False              # start from weights that do not say which prompt they were trained with
    temperature: float = 1.0
    max_tokens: int = 96
    group_size: int = 8                         # G episodes per level per iteration
    rollout_workers: int = 4                    # concurrent headless browsers sharing the live in-process model
    rollout_batch_size: int = 8                 # micro-batch concurrent fb/wg & cross-episode requests on GPU
    rollout_batch_wait_ms: float = 25.0         # max wait to coalesce concurrent requests into one generate() batch
    rollout_retries: int = 2                    # live: tries after the first for an episode whose page crashed or hung
    rollout_page_timeout_s: float = 180.0       # live: a page that does not answer a call for so long counts as crashed
    rollout_float32: bool = False               # live: sample without bf16 autocast. In bf16 an answer depends on its batch (last bits, some tokens)
    rollout_min_free_mb: float = 1024.0         # live, cpu/mps: with less memory free the batch size is halved (0: off)
    rollout_sync_workers: bool = False          # shrink the target batch as headless games finish
    rollout_seed_per_request: bool = False      # keep stochastic draws tied to (episode, step, role) across batches
    rollout_cuda_graph: bool = False            # opt into static-cache Qwen3.5 decoding on CUDA
    prefix_bank: str = ""                       # optional JSON {level: [{path, steps}, ...]} for mid-episode starts
    prefix_prob: float = 0.0                    # probability of starting a group from a prefix_bank entry
    prefix_max_drift_px: float = 48.0           # max allowed handover position drift (px) vs source or across group
    headless: bool = True

    # GRPO / optimizer
    stage: str = "rl_a"                         # "rl_a" | "rl_b"
    num_iterations: int = 80
    ppo_epochs: int = 1
    update_batch_size: int = 1                  # sampled decisions per forward/backward, one optimizer step per group
    lr: float = 2e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    clip_low: float = 0.2
    clip_high: float = 0.2
    beta_action: float = 0.02
    beta_think: float = 0.02
    lambda_msg: float = 1.0
    norm_task_std: bool = True
    task_std_floor: float = 0.0
    truncate_positive_failures: bool = False    # RL-A: limit credit to decisions preceding real task progress
    silent_think_weight: float = 0.15
    death_discount: float = 1.0
    count_open_exits: bool = False

    # RL-B lexicographic efficiency (inactive when stage == "rl_a")
    eps_eff: float = 0.5
    t_max: int = 320
    min_eff_r_task: float = 1.0
    eff_require_success: bool = False
    bad_header_penalty: float = 0.25
    false_done_penalty: float = 0.25

    # LevelSampler (Q57) & bookkeeping
    level_ema_decay: float = 0.7
    level_min_prob: float = 0.02
    level_sampler_mode: str = "variance"        # "variance" (legacy) | "plr" (v3.1 capped <= 0.15)
    level_max_prob: float = 0.15                # v3.1 PLR hard probability cap per level
    plr_staleness_coef: float = 0.2
    seed: int = 0
    save_every: int = 10
    keep_rollout_frames: bool = False
    keep_rollout_traces: bool = False           # retain step data for milestone and communication audits
    resume: bool = False
    resume_from_iter: int | None = None

    # SEMA v3.1 CTDE-CCG MARL (Stage 3)
    use_ccg10: bool = False
    target_kl_act: float = 0.005
    beta_gate: float = 0.02
    target_kl_gate: float = 0.01
    beta_msg: float = 0.01
    target_kl_msg: float = 0.02
    lambda_gate: float = 1.0
    lambda_tok: float = 0.01
    c_false: float = 1.0
    voi_h_star: int = 32
    voi_max_forks: int = 4
    voi_cv_shrink: float = 0.5
    other_play_self_prob: float = 0.50
    other_play_hist_prob: float = 0.25
    other_play_sft_prob: float = 0.25
    frozen_sft_partner: str = ""
    critic_lr: float = 3e-4
    critic_hidden_dim: int = 256
    conflict_mechanism: str = "none"            # "none" | "mech1" | "mech2" | "both"
    # "live": ctde_rollout.py, the only one with drop forks, partners and CCG-10 sampling; "eval": eval_sema.run_episode
    rollout_env: str = "eval"
    terminal_potential: str = dp.DAGPBRSConfig.terminal_potential    # "zero" (Phi = 0 where the episode really ends) | "keep"
    voi_max_extra_ratio: float = 0.25           # forks may add at most this share of the main steps (section 6.2)
    trainable_last_layers: int = 0              # train only the last N language layers; 0 = everything
    # Pipeline tests only. The samplers are asked and updated as always, but these decide what is played.
    verify_forks: bool = False                  # replay every fork with the message and compare with the episode
    smoke_ref_prefix: bool = False              # play the reference up to its first request, then the policy
    smoke_level: int | None = None
    smoke_replay: str | None = None             # output_dir of a finished run: train on its recorded episodes, play nothing
    smoke_partners: list[str] = field(default_factory=list)   # partner mode of iteration 1, 2, ...

    def grpo_cfg(self) -> rg.GRPOConfig:
        return rg.GRPOConfig(
            stage=self.stage,
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            beta_action=self.beta_action,
            beta_think=self.beta_think,
            lambda_msg=self.lambda_msg,
            norm_task_std=self.norm_task_std,
            task_std_floor=self.task_std_floor,
            eps_eff=self.eps_eff,
            t_max=self.t_max,
            min_eff_r_task=self.min_eff_r_task,
            eff_require_success=self.eff_require_success,
            bad_header_penalty=self.bad_header_penalty,
            false_done_penalty=self.false_done_penalty,
            silent_think_weight=1.0 if self.stage == "ctde_ccg" else self.silent_think_weight,
            death_discount=self.death_discount,
            count_open_exits=self.count_open_exits,
            temperature=self.temperature,
        )

    def three_bucket_cfg(self) -> rg.ThreeBucketConfig:
        return rg.ThreeBucketConfig(
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            temperature=self.temperature,
            beta_act=self.beta_action,
            target_kl_act=self.target_kl_act,
            beta_gate=self.beta_gate,
            target_kl_gate=self.target_kl_gate,
            lambda_gate=self.lambda_gate,
            gate_silent_weight=1.0,
            gate_speak_weight=1.0,
            beta_msg=self.beta_msg,
            target_kl_msg=self.target_kl_msg,
            lambda_msg=self.lambda_msg,
            lambda_tok=self.lambda_tok,
            c_false=self.c_false,
        )


def build_level_sampler(cfg: TrainGRPOConfig) -> rg.LevelSampler | rg.PLRLevelSampler:
    """Build either legacy variance LevelSampler or v3.1 capped PLRLevelSampler (<= 0.15)."""
    if cfg.level_sampler_mode == "plr" or cfg.stage == "ctde_ccg":
        return rg.PLRLevelSampler(
            levels=list(cfg.levels),
            ema_decay=cfg.level_ema_decay,
            min_prob=cfg.level_min_prob,
            max_prob=cfg.level_max_prob,
            staleness_coef=cfg.plr_staleness_coef,
        )
    return rg.LevelSampler(list(cfg.levels), ema_decay=cfg.level_ema_decay, min_prob=cfg.level_min_prob)


def build_other_play_pool(cfg: TrainGRPOConfig) -> rg.OtherPlayPartnerPool:
    """Build SEMA v3.1 Other-Play partner mixing pool (50% self / 25% historical / 25% frozen SFT)."""
    frozen = cfg.frozen_sft_partner or cfg.ref_model or cfg.model
    return rg.OtherPlayPartnerPool(
        frozen_sft_checkpoint=frozen,
        self_play_prob=cfg.other_play_self_prob,
        hist_pool_prob=cfg.other_play_hist_prob,
        frozen_sft_prob=cfg.other_play_sft_prob,
    )


def prompt_of(cfg: TrainGRPOConfig) -> dict[str, Any]:
    return pc.contract(cfg.prompt_style, cfg.hist_actions, cfg.history, "dual" if cfg.stage == "ctde_ccg" else "legacy")


def validate_rollout_env(cfg: TrainGRPOConfig) -> None:
    if cfg.rollout_env not in ("eval", "live"):
        raise ValueError(f"rollout_env must be 'eval' or 'live', got {cfg.rollout_env!r}")
    if cfg.rollout_env == "live":
        if cfg.stage != "ctde_ccg" or not cfg.use_ccg10 or cfg.clock != "fixed" or not sf.comm_enabled(cfg.comm):
            raise ValueError("rollout_env 'live' is for stage 'ctde_ccg' with use_ccg10, clock 'fixed' and messages")
        if cfg.prefix_bank:
            raise ValueError("rollout_env 'live' does not play prefix_bank")
        dp.DAGPBRSConfig(terminal_potential=cfg.terminal_potential)
        pc.require_v31(prompt_of(cfg), "rollout_env 'live'")
    elif cfg.smoke_replay:
        raise ValueError("smoke_replay reads the episodes of rollout_env 'live'")
    if cfg.smoke_level is not None:
        validate_train_levels([cfg.smoke_level])


def validate_train_levels(levels: list[int]) -> list[int]:
    """Enforce Layer-4 fairness redline: RL training must NEVER touch the 8 held-out levels."""
    lvs = [int(x) for x in levels]
    if not lvs:
        raise ValueError("levels must be non-empty")
    bad = sorted(set(lvs) & se.HOLDOUT)
    if bad:
        raise ValueError(f"Refusing to run RL on held-out levels {bad} (HOLDOUT={sorted(se.HOLDOUT)})")
    return lvs


def load_config(path: Path | None, overrides: dict[str, Any] | None = None) -> TrainGRPOConfig:
    data: dict[str, Any] = {}
    if path is not None:
        raw = json.loads(path.read_text())
        data.update({k: v for k, v in raw.items() if not k.startswith("_")})
    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})
    cfg = TrainGRPOConfig(**data)
    cfg.levels = validate_train_levels(cfg.levels)
    if not isinstance(cfg.update_batch_size, int) or cfg.update_batch_size < 1:
        raise ValueError("update_batch_size must be a positive integer")
    if cfg.truncate_positive_failures and cfg.stage != "rl_a":
        raise ValueError("truncate_positive_failures is only supported for RL-A")
    if cfg.resume_from_iter is not None:
        if int(cfg.resume_from_iter) <= 0:
            raise ValueError(f"resume_from_iter must be >= 1, got {cfg.resume_from_iter}")
        cfg.resume_from_iter = int(cfg.resume_from_iter)
        cfg.resume = True
    if not cfg.ref_model:
        cfg.ref_model = cfg.model
    validate_rollout_env(cfg)
    return cfg


def sample_level(sampler: rg.LevelSampler | rg.PLRLevelSampler, rng: random.Random) -> int:
    probs = sampler.probs()
    lvs = list(probs.keys())
    weights = [probs[lv] for lv in lvs]
    return rng.choices(lvs, weights=weights, k=1)[0]


def load_prefix_bank(path: str) -> dict[int, list[dict]]:
    """Load optional mid-episode prefix bank: `{level: [{"path": ..., "steps": N}, ...]}`."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    raw = json.loads(p.read_text())
    out: dict[int, list[dict]] = {}
    for k, items in raw.items():
        lv = int(k)
        if lv in se.HOLDOUT:
            continue
        valid = [it for it in (items or []) if it.get("path") and int(it.get("steps") or 0) > 0]
        if valid:
            out[lv] = valid
    return out


def normalized_group_r_var(r_vals: list[float], sidecar: dict) -> float:
    """Variance of `R_task / R_max` where `R_max = 2 * milestones_total`, preventing high-milestone levels from
    dominating `LevelSampler` purely due to reward magnitude."""
    if not r_vals:
        return 0.0
    n_ms = sum(1 for e in (sidecar.get("events") or []) if e.get("milestone"))
    r_max = max(1.0, 2.0 * float(n_ms))
    norm = [float(r) / r_max for r in r_vals]
    mean = sum(norm) / len(norm)
    return sum((x - mean) ** 2 for x in norm) / len(norm)


# ------------------------------------------------------------------ live in-process batched policy for on-policy rollouts

def trim_generated_ids(
    raw_gen_ids: list[int],
    decode,
    eos_ids: Sequence[int],
    stop_str: str = "<|action_end|>",
) -> tuple[list[int], str]:
    """Slice `raw_gen_ids` to the exact sampled token IDs before batch padding / post-stop tokens.

    Returns `(sampled_ids, raw_text)`:
      - If `stop_str` completed before any EOS, stops right at the token completing `stop_str`.
      - Else if an EOS token was emitted (e.g. early stop inside `<think>`), keeps through that first
        sampled EOS token and strips trailing `EOS_STRINGS` from `raw_text`.
      - Else (`max_new_tokens` reached), returns all `raw_gen_ids` untouched (excluding anything
        `eval_sema.finish_text` may later append for game execution).
    """
    eos_set = set(eos_ids)
    first_eos = next((i for i, tid in enumerate(raw_gen_ids) if tid in eos_set), None)
    pre_eos = raw_gen_ids if first_eos is None else raw_gen_ids[:first_eos]
    pre_text = decode(pre_eos)
    if stop_str in pre_text:
        if len(pre_eos) > 0 and stop_str not in decode(pre_eos[:-1]):
            k = len(pre_eos)
        else:
            k = next(j for j in range(1, len(pre_eos) + 1) if stop_str in decode(pre_eos[:j]))
        sampled = list(pre_eos[:k])
        txt = decode(sampled)
        ep = txt.find(stop_str)
        if ep >= 0:
            txt = txt[: ep + len(stop_str)]
        return sampled, txt

    if first_eos is not None:
        sampled = list(raw_gen_ids[: first_eos + 1])
        txt = pre_text
        for eos_s in EOS_STRINGS:
            if txt.endswith(eos_s):
                txt = txt[: -len(eos_s)]
        return sampled, txt

    return list(raw_gen_ids), pre_text


class RequestSampler:
    """Last logits processor for seeded evaluation and rollouts with variable request order."""

    def __init__(self, seeds, device, temperature: float):
        import torch

        self.generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        import torch

        # The grammar has already constrained these logits. Draw from that same distribution
        # once per request and let generate's argmax consume the chosen token.
        logits = scores if self.temperature == 1.0 else scores / self.temperature
        probabilities = logits.softmax(dim=-1)
        chosen = torch.stack([
            torch.multinomial(row, num_samples=1, generator=generator)
            for row, generator in zip(probabilities, self.generators, strict=True)
        ])
        return torch.full_like(scores, -torch.inf).scatter_(1, chosen, 0.0)


class LocalModelPolicy:
    """Thread-safe micro-batched in-process rollout policy sharing the live PyTorch model with the GRPO trainer.

    Coalesces concurrent (fb/wg and multi-worker) requests arriving within `batch_wait_ms` up to `max_batch` into a
    single left-padded `model.generate()` call, enforcing the exact W/A/D `ActionGrammar` per batch row.
    """

    def __init__(self, model, processor, temperature: float = 1.0, max_tokens: int = 96,
                 bf16_autocast: bool = True, action_keys: tuple[str, ...] = ("W", "A", "D"),
                 max_batch: int = 8, batch_wait_ms: float = 25.0, seed_per_request: bool = False,
                 cuda_graph: bool = False):
        from action_grammar import ActionGrammar
        self.model = model
        self.processor = processor
        self.tok = processor.tokenizer
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.bf16_autocast = bool(bf16_autocast)
        self.max_batch = max(1, int(max_batch))
        self.batch_wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        self.seed_per_request = seed_per_request
        self.custom_generate = None
        if cuda_graph:
            if model.device.type != "cuda" or not self.bf16_autocast or model.config.model_type != "qwen3_5":
                raise ValueError("rollout_cuda_graph requires Qwen3.5 with CUDA and bf16 autocast")
            from rla_decode import RolloutDecode
            self.custom_generate = RolloutDecode()
        self.eos_ids = [i for s in EOS_STRINGS if (i := self.tok.convert_tokens_to_ids(s)) is not None]
        if self.tok.pad_token_id is None and self.eos_ids:
            self.tok.pad_token_id = self.eos_ids[0]
        strings = [self.tok.decode([i], skip_special_tokens=False) for i in range(len(self.tok))]
        self.grammar = ActionGrammar(strings, list(action_keys))
        self._q: queue_mod.Queue = queue_mod.Queue()
        self._stop = threading.Event()
        self._stats_lock = threading.Lock()
        self._batch_hist: dict[int, int] = {}
        self._batch_limit = self.max_batch
        self._worker = threading.Thread(target=self._batch_loop, daemon=True)
        self._worker.start()

    def reset_batch_stats(self) -> None:
        with self._stats_lock:
            self._batch_hist.clear()

    def pop_batch_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            hist = dict(self._batch_hist)
            self._batch_hist.clear()
        total_calls = sum(hist.values())
        total_reqs = sum(k * v for k, v in hist.items())
        return {
            "generate_calls": total_calls,
            "generate_requests": total_reqs,
            "generate_batch_mean": round(total_reqs / total_calls, 3) if total_calls else 0.0,
            "generate_batch_hist": {str(k): hist[k] for k in sorted(hist)},
        }

    def close(self) -> None:
        self._stop.set()
        self._q.put(None)
        self._worker.join(timeout=5.0)

    def set_active_rollouts(self, count: int) -> None:
        """Notify the batching thread immediately when an environment can no longer submit requests."""
        self._q.put(min(self.max_batch, max(1, 2 * count)))

    def _run_batch(self, batch: list[tuple[list[dict], int | None, threading.Event, list]]) -> None:
        import torch
        from transformers import LogitsProcessorList
        from action_grammar import make_logits_processor
        from serve_gamescaling_mps import _convert_messages

        t0 = time.perf_counter()
        with self._stats_lock:
            bsz = len(batch)
            self._batch_hist[bsz] = self._batch_hist.get(bsz, 0) + 1
        try:
            conv = []
            for messages, _seed, _ev, _out in batch:
                mm = _convert_messages(messages)
                # Match eval_sema.request_body verbatim: prefill "<think>" with continue_final_message=True
                if not mm or mm[-1].get("role") != "assistant":
                    mm = mm + [{"role": "assistant", "content": "<think>"}]
                conv.append(mm)

            prev_side = getattr(self.tok, "padding_side", "right")
            self.tok.padding_side = "left"
            try:
                inputs = self.processor.apply_chat_template(
                    conv if len(conv) > 1 else conv[0],
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": len(conv) > 1},
                    add_generation_prompt=False,
                    continue_final_message=True,
                ).to(self.model.device)
            finally:
                self.tok.padding_side = prev_side

            prompt_len = int(inputs["input_ids"].shape[1])
            decode = lambda ids: self.tok.decode(ids, skip_special_tokens=False)  # noqa: E731
            procs = LogitsProcessorList([make_logits_processor(self.grammar, decode, prompt_len, self.eos_ids)])
            # ActionGrammar forces eos_ids on the token immediately after <|action_end|>, so
            # native eos_token_id stops the batch without paying StopStringCriteria's per-token
            # full-sequence decode overhead; trim_generated_ids() slices right at <|action_end|>.
            gen_kwargs: dict[str, Any] = dict(
                max_new_tokens=self.max_tokens,
                eos_token_id=self.eos_ids,
                pad_token_id=self.eos_ids[0],
                use_cache=True,
                logits_processor=procs,
            )
            if self.custom_generate is not None:
                gen_kwargs["custom_generate"] = self.custom_generate
            seeds = [item[1] for item in batch]
            seeded = self.seed_per_request and self.temperature > 0 and all(s is not None for s in seeds)
            if seeded:
                procs.append(RequestSampler(seeds, self.model.device, self.temperature))
            if self.temperature <= 0 or seeded:
                gen_kwargs.update(do_sample=False, repetition_penalty=1.0)
            else:
                # Disable all extra sampling warpers (e.g. Transformers default top_k=50 or checkpoint top_p/min_p)
                # so the behavior policy matches `rl_grpo.masked_token_logprobs(..., temperature=self.temperature)`.
                gen_kwargs.update(
                    do_sample=True,
                    temperature=self.temperature,
                    top_k=0,
                    top_p=1.0,
                    min_p=None,
                    typical_p=1.0,
                    epsilon_cutoff=0.0,
                    eta_cutoff=0.0,
                    repetition_penalty=1.0,
                )

            dev_type = self.model.device.type
            ac_ctx = (torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
                      if (self.bf16_autocast and dev_type in ("cuda", "cpu")) else contextlib.nullcontext())

            seed0 = None if seeded else seeds[0]
            with torch.inference_mode(), ac_ctx:
                if seed0 is not None:
                    torch.manual_seed(int(seed0))
                    if dev_type == "cuda":
                        torch.cuda.manual_seed(int(seed0))
                out = self.model.generate(**inputs, **gen_kwargs)

            elapsed = time.perf_counter() - t0
            for raw_gen_ids, (_messages, _seed, done_ev, box) in zip(out[:, prompt_len:].tolist(), batch, strict=True):
                sampled_ids, raw_text = trim_generated_ids(raw_gen_ids, decode, self.eos_ids)
                box.append((ev.finish_text(raw_text), elapsed, None, {"token_ids": sampled_ids}))
                done_ev.set()
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - t0
            err = f"{type(exc).__name__}: {exc}"[:300]
            for _messages, _seed, done_ev, box in batch:
                box.append(("", elapsed, err, None))
                done_ev.set()

    def _batch_loop(self) -> None:
        while not self._stop.is_set():
            item = self._q.get()
            if item is None:
                break
            if isinstance(item, int):
                self._batch_limit = item
                continue
            batch = [item]
            if self._batch_limit > 1:
                deadline = time.perf_counter() + self.batch_wait_s
                while len(batch) < self._batch_limit:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    try:
                        nxt = self._q.get(timeout=rem)
                    except queue_mod.Empty:
                        break
                    if nxt is None:
                        self._stop.set()
                        break
                    if isinstance(nxt, int):
                        self._batch_limit = nxt
                        continue
                    batch.append(nxt)
            self._run_batch(batch)

    def __call__(self, messages: list[dict], seed: int | None = None) -> tuple[str, float, str | None, dict[str, Any] | None]:
        done_ev = threading.Event()
        box: list[tuple[str, float, str | None, dict[str, Any] | None]] = []
        self._q.put((messages, seed, done_ev, box))
        done_ev.wait()
        return box[0]


# ------------------------------------------------------------------ parallel rollout collection (G episodes / level)

def _eval_args_ns(cfg: TrainGRPOConfig, prefix: dict | None = None) -> SimpleNamespace:
    pre_path = None
    pre_steps = 0
    if prefix:
        p = Path(prefix["path"])
        pre_path = str(p if p.is_absolute() else (ROOT / p))
        pre_steps = int(prefix["steps"])
    return SimpleNamespace(
        comm=cfg.comm,
        view=cfg.view,
        clock=cfg.clock,
        softlock=cfg.softlock,
        cap=cfg.cap,
        history=cfg.history,
        hist_actions=cfg.hist_actions,
        image_height=cfg.image_height,
        crop_viewport=cfg.crop_viewport,
        prompt_style=cfg.prompt_style,
        vision_mode="dual" if cfg.stage == "ctde_ccg" else "legacy",
        mechanism=cfg.conflict_mechanism,
        action_space="ccg10" if cfg.use_ccg10 else "keys",
        trace="frames",
        prefix=pre_path,
        prefix_steps=pre_steps,
        prefix_keep=None,
    )


def recorded_group(iter_dir: Path) -> list[tuple[dict, Path]]:
    """What ctde_rollout.collect_group returned for this iteration, from the files it left."""
    files = sorted(iter_dir.glob("L*_g*.json"))
    if not files:
        raise FileNotFoundError(f"no recorded episodes in {iter_dir}")
    return [(json.loads(f.read_text(encoding="utf-8")), f.with_name(f"{f.stem}_frames")) for f in files]


async def collect_group_rollouts_async(
    level: int,
    cfg: TrainGRPOConfig,
    policy,
    iter_dir: Path,
    iter_idx: int,
    prefix: dict | None = None,
) -> list[tuple[dict, Path]]:
    """Run G episodes on `level` across `cfg.rollout_workers` concurrent headless browsers sharing `policy`."""
    from env.game_launcher import GameLauncher, append_url_suffix
    from record_demo import free_port, make_manager

    iter_dir.mkdir(parents=True, exist_ok=True)
    eval_args = _eval_args_ns(cfg, prefix=prefix)
    launcher = GameLauncher("12_fireboy-and-watergirl", port=free_port())
    base_url = launcher.start()
    n_workers = max(1, min(cfg.rollout_workers, cfg.group_size))
    queue: asyncio.Queue[int] = asyncio.Queue()
    for k in range(cfg.group_size):
        queue.put_nowait(k)
    results: dict[int, tuple[dict, Path]] = {}
    pool = cf.ThreadPoolExecutor(max_workers=n_workers * 2)
    active_workers = n_workers
    if cfg.rollout_sync_workers:
        policy.set_active_rollouts(active_workers)

    async def worker() -> None:
        nonlocal active_workers
        mgr, first = None, True
        try:
            while True:
                try:
                    k = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                ep_seed = ev.episode_seed(cfg.seed + iter_idx * 100, level, k)
                url = append_url_suffix(
                    base_url,
                    f"?level={level}&sema_seed={ep_seed}"
                    + ("&sema_clock=fixed" if cfg.clock == "fixed" else ""),
                )
                if mgr is None:
                    mgr = make_manager(url, None, 1280, 720)
                    mgr.config.headless = cfg.headless
                    first = True
                fdir = iter_dir / f"L{level:02d}_g{k:02d}_frames"
                res = await ev.run_episode(mgr, url, level, eval_args, policy, first, pool, fdir, seed=ep_seed)
                first = False
                res["episode"] = k
                _save_rollout(iter_dir / f"L{level:02d}_g{k:02d}.json", res, cfg.keep_rollout_traces)
                errors = res.get("errors") or {}
                if errors.get("request") or errors.get("no_frames"):
                    raise RuntimeError(f"Invalid rollout L{level} episode {k}: {errors}")
                if cfg.clock == "fixed" and not res["clock"]["at_fix"]["aligned"]:
                    raise RuntimeError(f"Start clock misaligned L{level} episode {k}: {res['clock']}")
                results[k] = (res, fdir)
                queue.task_done()
        finally:
            if cfg.rollout_sync_workers:
                active_workers -= 1
                policy.set_active_rollouts(active_workers)
            if mgr is not None:
                await mgr.close()

    try:
        await asyncio.gather(*(worker() for _ in range(n_workers)))
    finally:
        pool.shutdown(wait=False)
        launcher.stop()

    return [results[k] for k in range(cfg.group_size)]


def build_group_batch(
    rollouts: list[tuple[dict, Path]],
    cfg: TrainGRPOConfig,
    processor,
    labeller,
    grpo_cfg: rg.GRPOConfig,
) -> tuple[list[rg.EpisodeOutcome], dict[str, list[rg.TokenizedStep]], list[dict]]:
    """Convert raw `(ep_dict, frames_dir)` rollouts into `(outcomes, tokenized_by_ep, diag_infos)`."""
    outcomes: list[rg.EpisodeOutcome] = []
    tokenized_by_ep: dict[str, list[rg.TokenizedStep]] = {}
    infos: list[dict] = []
    hist_actions = cfg.hist_actions != "none"
    comm_prompt = sf.comm_enabled(cfg.comm)

    for k, (ep, fdir) in enumerate(rollouts):
        lv = int(ep["level"])
        eid = f"L{lv:02d}_g{k:02d}"
        sidecar = se.load_sidecar(lv)
        step_recs = rg.build_rollout_steps(
            ep,
            fdir,
            episode_id=eid,
            hist_actions=hist_actions,
            comm_prompt=comm_prompt,
            max_history=cfg.history,
            require_frames=True,
            prompt_style=cfg.prompt_style,
        )
        tok_steps: list[rg.TokenizedStep] = []
        skipped = 0
        for rec in step_recs:
            ts = rg.tokenize_rollout_step(rec, processor, labeller, grpo_cfg, image_height=cfg.image_height)
            if ts is None:
                skipped += 1
            else:
                tok_steps.append(ts)
        oc, info = rg.episode_outcome_from_eval(
            ep, sidecar, grpo_cfg, tokenized_steps=tok_steps, episode_id=eid,
            tokenizer=getattr(processor, "tokenizer", None),
        )
        info["skipped_malformed_steps"] = skipped
        info["outcome"] = ep.get("outcome")
        info["steps"] = ep.get("steps")
        outcomes.append(oc)
        tokenized_by_ep[eid] = tok_steps
        infos.append(info)
    return outcomes, tokenized_by_ep, infos


def truncate_positive_failures(
    outcomes: list[rg.EpisodeOutcome],
    tokenized_by_ep: dict[str, list[rg.TokenizedStep]],
    infos: list[dict],
    sidecar: dict,
    grpo_cfg: rg.GRPOConfig,
) -> tuple[list[rg.EpisodeOutcome], dict[str, list[rg.TokenizedStep]]]:
    """Keep the full rollout for evaluation, but avoid reinforcing stalls after the last paid milestone.

    The state at t is observed before the decision at t. Both players receive credit through t-1.
    Recompute the per-episode token denominators for the retained decisions only. GRPO still uses
    the actual final outcome, including the death discount, and the full group of episode rewards.
    """
    advantages, _ = rg.compute_group_advantages(outcomes, grpo_cfg)
    milestones = [event["id"] for event in sidecar["events"] if event.get("milestone")]
    selected = tokenized_by_ep.copy()
    training_outcomes = outcomes.copy()
    for i, (episode, info, adv) in enumerate(zip(outcomes, infos, advantages, strict=True)):
        if episode.success or adv.a_task <= 0:
            continue
        hits = info["first_hit"]
        stop = max((hits[key] for key in milestones if hits.get(key) is not None), default=0)
        steps = [s for s in tokenized_by_ep[episode.episode_id] if s.t < stop]
        info["credit_before_step"] = stop
        info["credit_decisions"] = len(steps)
        selected[episode.episode_id] = steps
        training_outcomes[i] = replace(
            episode,
            n_action_tokens=sum(s.n_action_tokens for s in steps),
            n_think_tokens_weighted=sum(s.n_think_tokens_weighted for s in steps),
        )
    return training_outcomes, selected


# ------------------------------------------------------------------ model loading, checkpointing & main loop

def _make_forward_fn(device_type: str, bf16_autocast: bool):
    import torch

    def forward_fn(model, item: dict, n_t: int):
        ac_ctx = (torch.autocast(device_type=device_type, dtype=torch.bfloat16)
                  if (bf16_autocast and device_type in ("cuda", "cpu")) else contextlib.nullcontext())
        with ac_ctx:
            out = model(**item, logits_to_keep=n_t + 1, use_cache=False)
            return out.logits[:, :-1].squeeze(0)

    return forward_fn


def _encode_py_rng_state(rng: random.Random) -> list:
    ver, internal, gauss = rng.getstate()
    return [int(ver), list(internal), gauss]


def _restore_py_rng_state(rng: random.Random, encoded: Any) -> None:
    if isinstance(encoded, (list, tuple)) and len(encoded) == 3:
        rng.setstate((int(encoded[0]), tuple(int(x) for x in encoded[1]), encoded[2]))


def is_complete_checkpoint(ckpt_dir: Path) -> bool:
    """Return True only when `ckpt_dir` finished writing `grpo_state.json` and all declared state files."""
    if not ckpt_dir.is_dir():
        return False
    state_p = ckpt_dir / "grpo_state.json"
    if not state_p.is_file():
        return False
    try:
        st = json.loads(state_p.read_text())
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(st, dict) or "iteration" not in st:
        return False
    if st.get("has_optimizer") and not (ckpt_dir / "optimizer.pt").is_file():
        return False
    if st.get("has_torch_rng") and not (ckpt_dir / "rng_state.pt").is_file():
        return False
    return True


def save_checkpoint(
    out_dir: Path,
    tag: str,
    model,
    processor,
    state: dict,
    optimizer=None,
    rng: random.Random | None = None,
    extra: dict[str, Any] | None = None,
    prompt: dict[str, Any] | None = None,
) -> Path:
    """Atomically write model, processor, optimizer, RNG, and GRPO metadata into `out_dir / tag`."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / tag
    tmp_dir = out_dir / f".{tag}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(tmp_dir)
        processor.save_pretrained(tmp_dir)
        if prompt is not None:
            pc.write(tmp_dir, prompt)
        full_state = dict(state)
        if optimizer is not None:
            torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
            full_state["has_optimizer"] = True
        else:
            full_state["has_optimizer"] = False

        if extra is not None:
            torch.save(extra, tmp_dir / "critic.pt")

        rng_payload: dict[str, Any] = {"torch_rng": torch.random.get_rng_state()}
        if torch.cuda.is_available():
            rng_payload["cuda_rng_all"] = torch.cuda.get_rng_state_all()
        torch.save(rng_payload, tmp_dir / "rng_state.pt")
        full_state["has_torch_rng"] = True

        if rng is not None:
            full_state["py_rng_state"] = _encode_py_rng_state(rng)

        (tmp_dir / "grpo_state.json").write_text(json.dumps(full_state, indent=1))

        old_dir: Path | None = None
        if ckpt_dir.exists():
            old_dir = out_dir / f".{tag}.old-{os.getpid()}"
            if old_dir.exists():
                shutil.rmtree(old_dir)
            ckpt_dir.rename(old_dir)
        tmp_dir.rename(ckpt_dir)
        if old_dir is not None:
            shutil.rmtree(old_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return ckpt_dir


def _norm_path(p: str) -> str:
    path = Path(p)
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def _save_rollout(path: Path, episode: dict, keep_trace: bool) -> None:
    summary = {k: v for k, v in episode.items() if k != "steps_log"}
    if keep_trace:
        trace = path.with_suffix(".steps.json.gz")
        tmp = path.with_name(f".{trace.name}.tmp-{os.getpid()}")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as f:
            json.dump(episode["steps_log"], f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, trace)
        summary["steps_file"] = trace.name
    _atomic_write_text(path, json.dumps(summary, ensure_ascii=False))


def _sync_cuda(device) -> None:
    import torch
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _cuda_peak_mb(device) -> tuple[float, float]:
    import torch
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        alloc = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        resv = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
        return round(alloc, 2), round(resv, 2)
    return 0.0, 0.0


def split_prefix_milestones(
    first_hit: dict[str, int | None],
    sidecar: dict,
    prefix_steps: int,
) -> dict[str, Any]:
    """Partition reached milestone events into prefix-replayed (`<= prefix_steps`) vs post-handover (`> prefix_steps`).

    In `eval_sema.run_episode`, `track[t]` is captured BEFORE step `t`'s action executes, so when `prefix_steps > 0`,
    `track[0..prefix_steps]` reflects the initial + prefix-replayed trajectory up through handover, while `t > prefix_steps`
    reflects transitions newly achieved after the policy took over.
    """
    ms_ids = [e["id"] for e in (sidecar.get("events") or []) if e.get("milestone")]
    hit_all = [eid for eid in ms_ids if first_hit.get(eid) is not None]
    pre_n = max(0, int(prefix_steps or 0))
    if pre_n > 0:
        pre_ms = [eid for eid in hit_all if int(first_hit[eid]) <= pre_n]
        post_ms = [eid for eid in hit_all if int(first_hit[eid]) > pre_n]
    else:
        pre_ms = []
        post_ms = hit_all
    return {
        "prefix_steps": pre_n,
        "milestones_total_ids": ms_ids,
        "prefix_milestones": pre_ms,
        "post_prefix_milestones": post_ms,
        "n_prefix_milestones": len(pre_ms),
        "n_post_prefix_milestones": len(post_ms),
    }


def validate_prefix_group_handover(
    rollouts: Sequence[tuple[dict, Path]],
    infos: Sequence[dict],
    sidecar: dict,
    pre_entry: dict | None,
    max_drift_px: float = 48.0,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Verify every episode in a prefix-started group handed over cleanly before training on it.

    Rejects the whole group (so caller falls back to from-scratch rollouts) when any episode has:
      1. Missing handover (`prefix` dict or handover `pos` absent, `t != prefix_steps`, or ended before handover).
      2. Inconsistent inherited milestones (`first_hit <= prefix_steps`) across episodes in the group.
      3. Excessive handover position drift vs `pos_src` or excessive spread across the group (> `max_drift_px`).
    """
    if not pre_entry:
        return True, None, {}
    pre_steps = int(pre_entry.get("steps") or 0)
    if pre_steps <= 0:
        return True, None, {}

    inherited_by_ep: list[tuple[str, ...]] = []
    handover_positions: list[dict[str, tuple[float, float]]] = []
    max_src_drift = 0.0
    max_group_spread = 0.0

    for idx, ((ep, _fdir), info) in enumerate(zip(rollouts, infos)):
        ep_pre = ep.get("prefix")
        if not isinstance(ep_pre, dict):
            return False, "missing_handover", {"episode_idx": idx, "detail": "episode missing prefix metadata"}
        pos = ep_pre.get("pos")
        handover_t = ep_pre.get("t")
        steps = int(ep.get("steps") or 0)
        if not isinstance(pos, dict) or handover_t != pre_steps or steps <= pre_steps:
            return False, "missing_handover", {
                "episode_idx": idx, "handover_t": handover_t, "expected_steps": pre_steps,
                "ep_steps": steps, "outcome": ep.get("outcome"), "has_pos": isinstance(pos, dict),
            }

        role_xy: dict[str, tuple[float, float]] = {}
        pos_src = ep_pre.get("pos_src") if isinstance(ep_pre.get("pos_src"), dict) else None
        for role in sf.ROLES:
            rp = pos.get(role)
            if not isinstance(rp, dict) or "x" not in rp or "y" not in rp or rp.get("alive") is False:
                return False, "missing_handover", {
                    "episode_idx": idx, "role": role, "detail": "missing or dead character at handover",
                }
            xy = (float(rp["x"]), float(rp["y"]))
            role_xy[role] = xy
            if pos_src is not None:
                sp_r = pos_src.get(role)
                if isinstance(sp_r, dict) and "x" in sp_r and "y" in sp_r:
                    drift = math.hypot(xy[0] - float(sp_r["x"]), xy[1] - float(sp_r["y"]))
                    if drift > max_src_drift:
                        max_src_drift = drift
                    if drift > max_drift_px:
                        return False, "handover_pos_drift", {
                            "episode_idx": idx, "role": role, "drift_px": round(drift, 2),
                            "max_drift_px": float(max_drift_px), "pos": rp, "pos_src": sp_r,
                        }

        handover_positions.append(role_xy)
        ms_split = split_prefix_milestones(dict(info.get("first_hit") or {}), sidecar, pre_steps)
        inherited_by_ep.append(tuple(ms_split["prefix_milestones"]))

    if len(set(inherited_by_ep)) > 1:
        return False, "inconsistent_prefix_milestones", {
            "inherited_by_episode": [list(x) for x in inherited_by_ep],
        }

    for role in sf.ROLES:
        pts = [hp[role] for hp in handover_positions]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                spread = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                if spread > max_group_spread:
                    max_group_spread = spread
                if spread > max_drift_px:
                    return False, "group_handover_pos_spread", {
                        "role": role, "ep_i": i, "ep_j": j,
                        "spread_px": round(spread, 2), "max_drift_px": float(max_drift_px),
                    }

    return True, None, {
        "prefix_steps": pre_steps,
        "inherited_milestones": list(inherited_by_ep[0]) if inherited_by_ep else [],
        "max_src_drift_px": round(max_src_drift, 2),
        "max_group_spread_px": round(max_group_spread, 2),
    }


def classify_update_skip(
    outcomes: Sequence[rg.EpisodeOutcome],
    tokenized_by_ep: dict[str, Sequence[rg.TokenizedStep]],
    grpo_cfg: rg.GRPOConfig,
    upd: dict[str, Any],
) -> dict[str, Any]:
    """Distinguish zero-variance advantage skips from empty-tokenized-data skips."""
    tokenized_steps = sum(len(tokenized_by_ep.get(o.episode_id) or []) for o in outcomes)
    advs, _ = rg.compute_group_advantages(outcomes, grpo_cfg)
    has_adv_signal = any(abs(a.a_task) > 1e-12 or abs(a.a_eff) > 1e-12 for a in advs)
    skipped_empty = tokenized_steps == 0
    # Stage ctde_ccg takes its advantages from the critic: equal returns in the group do not stop its update.
    skipped_zero_var = not has_adv_signal and grpo_cfg.stage != "ctde_ccg"
    if skipped_empty and skipped_zero_var:
        reason = "zero_variance_and_empty_data"
    elif skipped_empty:
        reason = "empty_data"
    elif skipped_zero_var:
        reason = "zero_variance"
    elif upd.get("skipped_zero_adv"):
        reason = "other_skip"
    else:
        reason = "none"
    return {
        "tokenized_steps": tokenized_steps,
        "skipped_zero_variance": skipped_zero_var,
        "skipped_empty_data": skipped_empty,
        "skip_reason": reason,
    }


def build_outcomes_payload(
    iteration: int,
    level: int,
    stage: str,
    pre_entry: dict | None,
    rollouts: Sequence[tuple[dict, Path]],
    outcomes: Sequence[rg.EpisodeOutcome],
    infos: Sequence[dict],
    tokenized_by_ep: dict[str, Sequence[rg.TokenizedStep]],
    sidecar: dict,
    grpo_cfg: rg.GRPOConfig,
    prefix_fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-episode `outcomes.json` payload with raw `first_hit`, rewards, comm, outcomes, invalid actions, and prefix split."""
    import behavior_metrics

    advs, group_stats = rg.compute_group_advantages(outcomes, grpo_cfg)
    adv_map = {a.episode_id: a for a in advs}
    episodes_out: list[dict[str, Any]] = []

    for (ep, _fdir), oc, info in zip(rollouts, outcomes, infos):
        ep_prefix = ep.get("prefix")
        pre_steps = int(((ep_prefix or {}).get("steps")) or ((pre_entry or {}).get("steps")) or 0)
        first_hit = dict(info.get("first_hit") or {})
        ms_split = split_prefix_milestones(first_hit, sidecar, pre_steps)
        ep_errs = dict(ep.get("errors") or {})
        behavior = behavior_metrics.episode_metrics(behavior_metrics.from_eval(ep)) if ep.get("steps_log") else None
        adv = adv_map.get(oc.episode_id)
        tok_steps = tokenized_by_ep.get(oc.episode_id) or []

        episodes_out.append({
            "episode_id": oc.episode_id,
            "episode": ep.get("episode"),
            "level": int(ep.get("level", level)),
            "seed": ep.get("seed"),
            "outcome": ep.get("outcome"),
            "steps": ep.get("steps"),
            "cap": ep.get("cap"),
            "success": bool(oc.success),
            "died": bool(oc.died),
            "death": ep.get("death"),
            "timeout": ep.get("outcome") == "timeout",
            "softlock": ep.get("softlock"),
            "first_hit": first_hit,
            "count_open_exits": grpo_cfg.count_open_exits,
            "milestones": ms_split,
            "prefix": ep_prefix,
            "reward_breakdown": {
                "r_task": float(oc.r_task),
                "raw_reward": float(info.get("raw", 0.0)),
                "milestones_hit": int(info.get("milestones_hit", 0)),
                "milestones_total": int(info.get("milestones_total", 0)),
                "completion_bonus": float(info.get("completion_bonus", 0.0)),
                "death_discount": float(grpo_cfg.death_discount),
                "a_task": round(float(adv.a_task), 6) if adv is not None else 0.0,
                "a_eff": round(float(adv.a_eff), 6) if adv is not None else 0.0,
            },
            "comm": {
                "n_messages": int(oc.n_messages),
                "ep_n_messages": int(ep.get("n_messages") or 0),
                "messages": dict(ep.get("messages") or {}),
                "comm_tokens": int(oc.comm_tokens),
                "cot_tokens": int(oc.cot_tokens),
                "bad_headers": int(oc.bad_headers),
                "false_dones": int(oc.false_dones),
                "header_error_rate": ep.get("header_error_rate"),
                "open_tasks_end": ep.get("open_tasks_end"),
                "msg_cut": int(ep_errs.get("msg_cut", 0)),
            },
            "invalid_actions": {
                "unparsed": int(ep_errs.get("unparsed", 0)),
                "illegal_keys": int(ep_errs.get("illegal_keys", 0)),
                "request_errors": int(ep_errs.get("request", 0)),
                "no_frames": int(ep_errs.get("no_frames", 0)),
                "skipped_malformed_steps": int(info.get("skipped_malformed_steps", 0)),
            },
            "tokenized_steps": len(tok_steps),
            "credit_before_step": info.get("credit_before_step"),
            "credit_decisions": info.get("credit_decisions", len(tok_steps)),
            "behavior": behavior["roles"] if behavior else {},
            "message_behavior": behavior["messages"] if behavior else {},
            "n_action_tokens": int(oc.n_action_tokens),
            "n_think_tokens_weighted": round(float(oc.n_think_tokens_weighted), 3),
            "latency_mean_s": ep.get("latency_mean_s"),
        })

    return {
        "iteration": int(iteration),
        "level": int(level),
        "stage": stage,
        "prefix_entry": pre_entry,
        "prefix_fallback": prefix_fallback,
        "group_size": len(episodes_out),
        "group_stats": group_stats,
        "episodes": episodes_out,
    }


def critic_state(critic, critic_optimizer, voi_est) -> dict[str, Any] | None:
    if critic is None:
        return None
    return {"state_version": ccg_critic.STATE_VERSION, "critic": critic.state_dict(), "optimizer": critic_optimizer.state_dict(),
            "voi": {k: getattr(voi_est, k) for k in VOI_COUNTERS}}


VOI_COUNTERS = voi.OnlineVoIEstimator.COUNTERS


def load_critic_state(ckpt_dir: Path, critic, critic_optimizer, kl_controllers, voi_est, device) -> None:
    """The rest of a Stage 3 run: without it a resumed run starts over with a random critic and the first KL weights."""
    import torch

    f = ckpt_dir / "critic.pt"
    if not f.is_file():
        raise SystemExit(f"{ckpt_dir} has no critic.pt: it is not a Stage 3 checkpoint that can be continued")
    st = torch.load(f, map_location=device, weights_only=True)
    ccg_critic.check_state_version(st.get("state_version"), str(f))
    critic.load_state_dict(st["critic"])
    critic_optimizer.load_state_dict(st["optimizer"])
    for k in VOI_COUNTERS:
        setattr(voi_est, k, st["voi"][k])
    betas = json.loads((ckpt_dir / "grpo_state.json").read_text())["kl_betas"]
    for c, k in zip(kl_controllers, ("act", "gate", "msg")):
        c.beta = float(betas[k])


def load_resume_state(
    ckpt_dir: Path,
    sampler: rg.LevelSampler | rg.PLRLevelSampler,
    rng: random.Random,
    optimizer=None,
    lr_override: float | None = None,
    weight_decay_override: float | None = None,
    partner_pool: rg.OtherPlayPartnerPool | None = None,
) -> int:
    """Restore iteration counter, LevelSampler/PLRLevelSampler EMA, optimizer state, and Python/PyTorch RNG states.

    When `lr_override` (or `weight_decay_override`) is provided, reapplies it onto `optimizer.param_groups`
    after `optimizer.load_state_dict()` so explicit hyperparameter changes take effect on resume.
    """
    st = json.loads((ckpt_dir / "grpo_state.json").read_text())
    start_iter = int(st.get("iteration", 0))
    ema_target = getattr(sampler, "var_ema", None)
    if ema_target is None:
        ema_target = getattr(sampler, "score_ema", {})
    for k, v in (st.get("var_ema") or {}).items():
        lk = int(k)
        if lk in ema_target:
            ema_target[lk] = float(v)
    if "plr" in st and isinstance(sampler, rg.PLRLevelSampler):
        sampler.last_seen.update({int(k): int(v) for k, v in st["plr"]["last_seen"].items()})
        sampler.step_count = int(st["plr"]["step_count"])
    if partner_pool is not None:
        for p in (st.get("other_play_history") or []):
            partner_pool.add_checkpoint(str(p))
        partner_pool.add_checkpoint(str(ckpt_dir))         # it joined the pool right after it was saved
    if "py_rng_state" in st:
        _restore_py_rng_state(rng, st["py_rng_state"])

    opt_p = ckpt_dir / "optimizer.pt"
    rng_p = ckpt_dir / "rng_state.pt"
    if (optimizer is not None and opt_p.is_file()) or rng_p.is_file():
        import torch
        if optimizer is not None and opt_p.is_file():
            opt_sd = torch.load(opt_p, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(opt_sd)
            if lr_override is not None:
                old_lrs = [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups]
                for pg in optimizer.param_groups:
                    pg["lr"] = float(lr_override)
                if any(abs(ol - float(lr_override)) > 0.0 for ol in old_lrs):
                    print(f"[grpo] overriding resumed optimizer lr: {old_lrs} -> {float(lr_override)}", flush=True)
            if weight_decay_override is not None:
                old_wds = [float(pg.get("weight_decay", 0.0)) for pg in optimizer.param_groups]
                for pg in optimizer.param_groups:
                    pg["weight_decay"] = float(weight_decay_override)
                if any(abs(ow - float(weight_decay_override)) > 0.0 for ow in old_wds):
                    print(f"[grpo] overriding resumed weight_decay: {old_wds} -> {float(weight_decay_override)}", flush=True)
        if rng_p.is_file():
            rng_sd = torch.load(rng_p, map_location="cpu", weights_only=True)
            if "torch_rng" in rng_sd:
                torch.random.set_rng_state(rng_sd["torch_rng"])
            if "cuda_rng_all" in rng_sd and torch.cuda.is_available():
                if len(rng_sd["cuda_rng_all"]) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(rng_sd["cuda_rng_all"])
    return start_iter


def _ckpt_iter_key(p: Path) -> tuple[int, str]:
    tail = p.name.removeprefix("checkpoint-iter-")
    return (int(tail), p.name) if tail.isdigit() else (-1, p.name)


def find_latest_checkpoint(out_dir: Path) -> Path | None:
    """Return the newest complete `checkpoint-iter-*` directory, ignoring incomplete/corrupt writes."""
    cks = [p for p in out_dir.glob("checkpoint-iter-*") if is_complete_checkpoint(p)]
    if not cks:
        return None
    cks.sort(key=_ckpt_iter_key)
    return cks[-1]


def resolve_resume_checkpoint(out_dir: Path, cfg: TrainGRPOConfig) -> Path | None:
    """Resolve and strictly verify the checkpoint to resume from without mutating any existing files."""
    if cfg.resume_from_iter is not None:
        target_iter = int(cfg.resume_from_iter)
        ckpt_dir = out_dir / f"checkpoint-iter-{target_iter:04d}"
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(
                f"Requested --resume-from-iter {target_iter}, but {ckpt_dir} does not exist (history preserved)."
            )
        if not is_complete_checkpoint(ckpt_dir):
            raise ValueError(
                f"Checkpoint {ckpt_dir} is incomplete/corrupt; refusing to resume (history preserved)."
            )
        st = json.loads((ckpt_dir / "grpo_state.json").read_text())
        if int(st.get("iteration", -1)) != target_iter:
            raise ValueError(
                f"Checkpoint {ckpt_dir} records iteration={st.get('iteration')} != requested {target_iter} (history preserved)."
            )
        if not (st.get("has_optimizer") and st.get("has_torch_rng") and "py_rng_state" in st):
            raise ValueError(
                f"Checkpoint {ckpt_dir} is missing full optimizer/RNG state (has_optimizer={st.get('has_optimizer')}, "
                f"has_torch_rng={st.get('has_torch_rng')}, has_py_rng={'py_rng_state' in st}); refusing to resume."
            )
        return ckpt_dir

    if cfg.resume:
        latest = find_latest_checkpoint(out_dir)
        if latest is None:
            any_ckpts = list(out_dir.glob("checkpoint-iter-*"))
            if any_ckpts:
                raise ValueError(
                    f"Found checkpoint directories in {out_dir} ({[p.name for p in any_ckpts]}), "
                    "but none are complete; refusing to restart from iter 0 (history preserved)."
                )
            return None
        st = json.loads((latest / "grpo_state.json").read_text())
        if not (st.get("has_optimizer") and st.get("has_torch_rng") and "py_rng_state" in st):
            raise ValueError(
                f"Latest checkpoint {latest} is missing full optimizer/RNG state; refusing to resume."
            )
        return latest

    # Fresh run guard: never silently overwrite an existing output_dir containing prior history.
    if (out_dir / "metrics.jsonl").exists() or any(out_dir.glob("checkpoint-iter-*")):
        raise ValueError(
            f"Output directory {out_dir} already contains metrics.jsonl or checkpoints; "
            "pass --resume / --resume-from-iter or use a new --output-dir to preserve history."
        )
    return None


def validate_resume_compatibility(ckpt_dir: Path, cfg: TrainGRPOConfig) -> list[str]:
    """Validate fixed-ref and structural compatibility before mutating any files; raise on hard mismatch."""
    st = json.loads((ckpt_dir / "grpo_state.json").read_text())
    mismatches: list[str] = []
    warnings: list[str] = []

    if st.get("stage") and st["stage"] != cfg.stage:
        mismatches.append(f"stage mismatch: checkpoint={st['stage']!r} vs config={cfg.stage!r}")
    if st.get("comm") and st["comm"] != cfg.comm:
        mismatches.append(f"comm mismatch: checkpoint={st['comm']!r} vs config={cfg.comm!r}")
    if st.get("prompt_style") and st["prompt_style"] != cfg.prompt_style:
        mismatches.append(f"prompt_style mismatch: checkpoint={st['prompt_style']!r} vs config={cfg.prompt_style!r}")
    for k in ("hist_actions", "history", "terminal_potential"):
        if k in st and st[k] != getattr(cfg, k):
            mismatches.append(f"{k} mismatch: checkpoint={st[k]!r} vs config={getattr(cfg, k)!r}")
        elif k not in st and cfg.stage == "ctde_ccg":      # written since the defaults changed: an older run had others
            mismatches.append(f"{k}: the checkpoint does not record it, the config says {getattr(cfg, k)!r}")

    cur_ref = _norm_path(cfg.ref_model)
    if cur_ref == str(ckpt_dir.resolve()):
        mismatches.append(f"ref_model must remain fixed SFT and cannot equal resumed checkpoint {ckpt_dir}")
    if st.get("ref_model"):
        ckpt_ref = _norm_path(st["ref_model"])
        if ckpt_ref != cur_ref:
            mismatches.append(f"ref_model mismatch: checkpoint={ckpt_ref!r} vs config={cur_ref!r}")

    if st.get("levels") and sorted(int(x) for x in st["levels"]) != sorted(int(x) for x in cfg.levels):
        warnings.append(f"levels changed on resume: checkpoint={st['levels']} -> config={cfg.levels}")
    if st.get("lr") is not None and abs(float(st["lr"]) - float(cfg.lr)) > 0.0:
        warnings.append(f"lr explicitly changed on resume: checkpoint={st['lr']} -> config={cfg.lr}")

    if mismatches:
        raise ValueError(
            "Resume compatibility check failed (existing history preserved): " + "; ".join(mismatches)
        )
    return warnings


def prepare_metrics_for_resume(metrics_path: Path, start_iter: int) -> dict[str, Any]:
    """Ensure `metrics.jsonl` has no duplicate or `iteration > start_iter` rows, backing up original if modified."""
    if not metrics_path.is_file():
        return {"kept": 0, "dropped": 0, "backup": None, "duplicates": 0}

    raw_lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_iter: dict[int, dict[str, Any]] = {}
    duplicates = 0
    dropped_future = 0
    corrupt = 0

    for ln in raw_lines:
        try:
            rec = json.loads(ln)
            it_n = int(rec["iteration"])
        except Exception:  # noqa: BLE001
            corrupt += 1
            continue
        if it_n > start_iter:
            dropped_future += 1
            continue
        if it_n in by_iter:
            duplicates += 1
        by_iter[it_n] = rec

    needs_rewrite = (dropped_future > 0) or (duplicates > 0) or (corrupt > 0)
    backup_path: Path | None = None
    if needs_rewrite:
        backup_path = metrics_path.with_name(f"metrics.jsonl.bak.iter{start_iter:04d}.{int(time.time())}")
        shutil.copy2(metrics_path, backup_path)
        ordered = [by_iter[k] for k in sorted(by_iter)]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered)
        _atomic_write_text(metrics_path, text)
        print(
            f"[grpo] cleaned metrics.jsonl for resume at iter {start_iter} "
            f"(kept={len(ordered)}, dropped_future={dropped_future}, duplicates={duplicates}, corrupt={corrupt}; "
            f"original preserved at {backup_path})",
            flush=True,
        )
    return {"kept": len(by_iter), "dropped": dropped_future, "duplicates": duplicates, "corrupt": corrupt,
            "backup": str(backup_path) if backup_path else None}


def set_trainable(model, last_layers: int) -> list[Any]:
    """Freeze all but the last `last_layers` language layers (0 = train everything); returns what the optimizer gets."""
    if last_layers > 0:
        layers = model.model.language_model.layers
        if last_layers > len(layers):
            raise ValueError(f"trainable_last_layers={last_layers}, the model has {len(layers)}")
        for p in model.parameters():
            p.requires_grad_(False)
        for p in layers[-last_layers:].parameters():
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def _critic_data_of_eval(ep: dict, oc: rg.EpisodeOutcome, sidecar: dict, state_encoder) -> dict[str, Any]:
    """The critic's view of an `eval_sema.run_episode` rollout. That environment has no forks and no DAG-PBRS rewards:
    the reward is the milestone score at the end, and no message gets a value."""
    steps = ep.get("steps_log") or []
    start = next((i for i, x in enumerate(steps) if x.get("replay") is not True), len(steps))
    t_max = max(1, int(ep.get("cap") or sidecar.get("step_cap") or 300))
    q, recent, states, actions = sf.TaskQueue(level=int(ep["level"])), {"fb": {}, "wg": {}}, [], []
    for x in steps:
        t = int(x["t"])
        q.deliver(t)
        if t >= int(steps[start]["t"] if start < len(steps) else 0):
            states.append(state_encoder.encode({**x, "mechanisms": mv.as_open(x.get("mechanisms") or x.get("mech") or {}, ep.get("conflict"))}, t=t, t_max=t_max, level=int(ep["level"]), recent_aim_msg={r: {**v, **ccg_critic.heard_of(q, r, t)} for r, v in recent.items()},
                                               task_queue=[q.open[n] for n in sorted(q.open)]))
            actions.append([ccg10.parse_ccg10_id((x.get(r) or {}).get("action") or "") or 0 for r in ("fb", "wg")])
        for r in ("fb", "wg"):
            rr = x.get(r) or {}
            recent[r]["last_action_id"] = ccg10.parse_ccg10_id(rr.get("action") or "") or 0
            if rr.get("msg"):
                recent[r]["last_msg"] = rr["msg"]
                q.send(r, rr["msg"], t, at=mv._char_pos({"mechanisms": x.get("mech") or x.get("mechanisms")}, r) or mv._char_pos({"mechanisms": {"chars": x.get("pos")}}, r))
    if states:
        states.append(states[-1])                          # the state after the last step is not recorded
    rewards = [-0.01] * len(actions)
    if rewards:
        rewards[-1] += float(oc.r_task) - (5.0 if oc.died and not oc.success else 0.0)
    return {"start": start, "states": states, "rewards": rewards, "ended": ep.get("outcome") != "timeout", "actions": actions,
            "messages": []}


def build_ctde_ccg_step_records_and_update_critic(
    rollouts: Sequence[tuple[dict, Path]],
    outcomes: Sequence[rg.EpisodeOutcome],
    tokenized_by_ep: dict[str, Sequence[rg.TokenizedStep]],
    sidecar: dict,
    cfg: TrainGRPOConfig,
    critic: ccg_critic.CCGPrivilegedCritic,
    critic_optimizer,
    state_encoder: ccg_critic.AugmentedStateEncoder,
    voi_est: voi.OnlineVoIEstimator,
    device,
    *,
    tokenizer=None,
) -> tuple[list[rg.CTDEStepRecord], dict[str, float]]:
    """The `CTDEStepRecord`s of a group, and one step of the critic.

    A_act comes from Q_phi and the policy's own action probabilities at sampling time. A_comm is what the forks of
    ctde_rollout.py measured, minus lambda_tok per token and c_false for an invalid message. A message without a measured
    value (`rollout_env` "eval") gets no advantage and is counted. The critic learns from the GAE returns of all steps, those
    of a partner included; an episode that ran out of steps is cut off, not over, and is bootstrapped.
    """
    import numpy as np
    import torch

    ctde_steps: list[rg.CTDEStepRecord] = []
    batch: dict[str, list] = {"s": [], "fb": [], "wg": [], "ret": []}
    n = {"voi_missing": 0, "no_action_steps": 0, "no_policy_probs": 0, "invalid_msgs": 0}

    for (ep, _fdir), oc in zip(rollouts, outcomes):
        data = ep.get("critic") or _critic_data_of_eval(ep, oc, sidecar, state_encoder)
        if not data["rewards"]:
            continue
        start, rewards, actions = data["start"], data["rewards"], data["actions"]
        rows = ep["steps_log"][start:]
        worth = {(m["t"], m["role"]): m for m in data["messages"]}
        arr = np.asarray(data["states"], dtype=np.float32)
        critic.eval()
        with torch.no_grad():
            v, q_mats = critic(torch.from_numpy(arr).to(device))
        v, q_mats = v.reshape(-1).cpu().tolist(), q_mats.cpu()
        dones = [False] * (len(rewards) - 1) + [bool(data["ended"])]
        _, returns = ccg_critic.compute_gae_returns(rewards, v[:-1], dones, next_value=v[-1], gamma=voi_est.cfg.gamma, lam=0.95)
        batch["s"].append(arr[:-1])
        batch["fb"] += [a[0] for a in actions]
        batch["wg"] += [a[1] for a in actions]
        batch["ret"] += returns

        at = {int(x["t"]): i for i, x in enumerate(rows)}
        for st in tokenized_by_ep.get(oc.episode_id) or ():
            i = at[st.t]
            row = rows[i].get(st.role) or {}
            c_self, c_part = actions[i] if st.role == "fb" else reversed(actions[i])
            branch: tuple[int, ...] | None = None
            a_act = 0.0
            if row.get("no_action"):
                branch = ()                                # nothing was chosen: standing still is not credited to a token
                n["no_action_steps"] += 1
            else:
                pi = row.get("pi_act")
                if pi is None:
                    n["no_policy_probs"] += 1
                    pi = [1.0 / ccg_critic.NUM_ACTIONS] * ccg_critic.NUM_ACTIONS
                a_act = float(ccg_critic.analytical_counterfactual_advantage(
                    q_mats[i], torch.tensor(pi, dtype=torch.float32), c_self, c_part, role=st.role))
            gate = msg = None
            if tokenizer is not None:
                gate, msg = rg.comm_token_indices(st.target_ids.tolist(), tokenizer)
            n_msg = len(msg) if msg is not None else st.comm_tokens
            m = worth.get((st.t, st.role))
            a_comm = 0.0
            if st.has_msg and m is None:
                n["voi_missing"] += 1
            elif st.has_msg:
                a_comm = rg.compute_comm_advantage(m["voi"], n_msg, invalid=m["invalid"], lambda_tok=cfg.lambda_tok, c_false=cfg.c_false)
                n["invalid_msgs"] += bool(m["invalid"])
            ctde_steps.append(rg.CTDEStepRecord(
                episode_id=st.episode_id, role=st.role, t=st.t, item=st.item, target_ids=st.target_ids, mask_ids=st.mask_ids,
                action_start_idx=st.action_start_idx, has_msg=st.has_msg, a_act=a_act, a_comm=a_comm, a_gate=a_comm,
                gate_token_indices=gate, msg_token_indices=msg, branch_token_indices=branch, msg_tokens=n_msg,
                invalid_msg=bool(m and m["invalid"]), voi_est=float(m["voi"]) if m else 0.0, action_id=c_self,
                logp_sampled=tuple(row["logps"]) if row.get("logps") is not None else None))

    metrics: dict[str, float] = {"critic_loss_total": 0.0}
    if batch["s"]:
        critic.train()
        critic_optimizer.zero_grad(set_to_none=True)
        loss, metrics = ccg_critic.compute_critic_loss(
            critic, torch.from_numpy(np.concatenate(batch["s"])).to(device), torch.tensor(batch["fb"], device=device),
            torch.tensor(batch["wg"], device=device), torch.tensor(batch["ret"], dtype=torch.float32, device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0, error_if_nonfinite=True)
        critic_optimizer.step()
        critic.eval()
    return ctde_steps, {**metrics, **n}


class Partners:
    """The model that plays the other role in Other-Play. One at a time stays loaded: in bf16, or in float32 where
    the learner samples in float32 too (answers that must not depend on their batch); the reference, bf16, is not shared then."""

    def __init__(self, make_policy: Callable[[Any], Any], device, ref_path: str, ref_model, float32: bool = False):
        self.make_policy, self.device, self.float32 = make_policy, device, float32
        self.ref_path, self.ref_model, self.path, self.policy = ref_path, ref_model, None, None

    def get(self, sel: rg.PartnerSelection):
        import torch
        from transformers import AutoModelForImageTextToText

        if sel.mode == "self_play":
            return None
        if sel.checkpoint != self.path:
            self.policy = None                             # free the last one first
            if _norm_path(sel.checkpoint) == self.ref_path and not self.float32:
                model = self.ref_model
            else:
                model = AutoModelForImageTextToText.from_pretrained(
                    sel.checkpoint, dtype=torch.float32 if self.float32 else torch.bfloat16, use_kernels=False).to(self.device).eval()
            self.policy, self.path = self.make_policy(model), sel.checkpoint
        return self.policy


def run_training(cfg: TrainGRPOConfig) -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from train_sft import Labeller, setup_backends

    setup_backends({"cudnn_sdp": cfg.cudnn_sdp})
    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    ev.episode_seed(cfg.seed + (cfg.num_iterations - 1) * 100, 32, cfg.group_size - 1)       # stops now, not weeks later, if the last iteration would draw a closed seed

    # Validate resume / non-overwrite BEFORE creating or mutating any files in out_dir.
    resume_ckpt = resolve_resume_checkpoint(out_dir, cfg)
    resume_warnings: list[str] = []
    start_iter = 0
    model_src = cfg.model
    if resume_ckpt is not None:
        resume_warnings = validate_resume_compatibility(resume_ckpt, cfg)
        for w in resume_warnings:
            print(f"[grpo] warning: {w}", flush=True)
        st_preview = json.loads((resume_ckpt / "grpo_state.json").read_text())
        start_iter = int(st_preview.get("iteration", 0))
        model_src = str(resume_ckpt)
        print(f"[grpo] resuming from {resume_ckpt} at global iteration {start_iter}", flush=True)
        if start_iter >= cfg.num_iterations:
            print(
                f"[grpo] already at iteration {start_iter} >= target {cfg.num_iterations}; "
                "skipping training to prevent duplicate iterations.",
                flush=True,
            )
            return {
                "iterations": 0,
                "start_iter": start_iter,
                "end_iter": start_iter,
                "output_dir": str(out_dir),
                "final": str(resume_ckpt),
            }

    sources = [path if Path(path).is_absolute() else ROOT / path
               for path in sorted({str(model_src), str(cfg.ref_model), str(cfg.frozen_sft_partner or cfg.ref_model)})]
    for path in sources:
        pc.check_checkpoint(path, prompt_of(cfg), unchecked=cfg.prompt_unchecked)
    smoke = [str(path) for path in sources if pc.is_smoke(path)]
    if smoke and not cfg.allow_smoke_model:
        raise SystemExit(f"made with smoke-run data (not_for_training): {smoke}")
    trained_with = {**prompt_of(cfg), **({pc.SMOKE: True} if smoke else {})}

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if resume_ckpt is not None:
        prepare_metrics_for_resume(metrics_path, start_iter)

    cfg_text = json.dumps(asdict(cfg), indent=1)
    _atomic_write_text(out_dir / f"grpo_config_stage_{start_iter + 1:04d}_{cfg.num_iterations:04d}.json", cfg_text)
    _atomic_write_text(out_dir / "grpo_config.json", cfg_text)

    device = torch.device(cfg.device)
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.dtype]
    rng = random.Random(cfg.seed)
    sampler = build_level_sampler(cfg)
    partner_pool = build_other_play_pool(cfg)
    prefix_bank = load_prefix_bank(cfg.prefix_bank)

    print(f"[grpo] loading policy {model_src} ({cfg.dtype} on {device})", flush=True)
    processor = AutoProcessor.from_pretrained(model_src)
    # Hub kernels can resolve a new remote revision at the first eval -> train switch.
    # Use the local implementation for both policies, including on offline workers.
    model = AutoModelForImageTextToText.from_pretrained(model_src, dtype=torch_dtype, use_kernels=False).to(device)
    model.train()
    model.eval()
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ref_dev = device if cfg.ref_device == "same" else torch.device(cfg.ref_device)
    print(f"[grpo] loading frozen ref {cfg.ref_model} (bfloat16 on {ref_dev})", flush=True)
    ref_model = AutoModelForImageTextToText.from_pretrained(
        cfg.ref_model, dtype=torch.bfloat16, use_kernels=False
    ).to(ref_dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    live = cfg.rollout_env == "live"
    labeller = Labeller(processor.tokenizer, action_mask=True, **({"action_space": "ccg10"} if live else {}))
    optimizer = torch.optim.AdamW(set_trainable(model, cfg.trainable_last_layers), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if resume_ckpt is not None:
        start_iter = load_resume_state(
            resume_ckpt,
            sampler,
            rng,
            optimizer=optimizer,
            lr_override=cfg.lr,
            weight_decay_override=cfg.weight_decay,
            partner_pool=partner_pool,
        )
    grpo_cfg = cfg.grpo_cfg()
    three_bucket_cfg = cfg.three_bucket_cfg() if cfg.stage == "ctde_ccg" else None
    kl_controllers = three_bucket_cfg.make_kl_controllers() if three_bucket_cfg is not None else None
    state_encoder = ccg_critic.AugmentedStateEncoder() if cfg.stage == "ctde_ccg" else None
    critic = None
    if state_encoder is not None:
        with torch.random.fork_rng(devices=[]):            # its first weights are part of the seed
            torch.manual_seed(cfg.seed)
            critic = ccg_critic.CCGPrivilegedCritic(state_dim=state_encoder.dim, hidden_dim=cfg.critic_hidden_dim).to(device)
    critic_optimizer = (
        torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=1e-4)
        if critic is not None
        else None
    )
    voi_est = (
        voi.OnlineVoIEstimator(
            cfg=voi.VoIConfig(
                h_star=cfg.voi_h_star,
                max_forks_per_episode=cfg.voi_max_forks,
                c_false=cfg.c_false,
                lambda_tok=cfg.lambda_tok,
                cv_shrink=cfg.voi_cv_shrink,
                max_extra_rollout_ratio=cfg.voi_max_extra_ratio,
                enforce_rollout_budget=True,
            ),
            critic=critic,
        )
        if critic is not None
        else None
    )

    if resume_ckpt is not None and critic is not None:
        load_critic_state(resume_ckpt, critic, critic_optimizer, kl_controllers, voi_est, device)
    game = learner = partners = service = None
    if live:
        import batch_sampler
        import ctde_rollout
        import live_env

        service = batch_sampler.BatchService(cfg.rollout_batch_size, cfg.rollout_batch_wait_ms,
                                             min_free_mb=0.0 if device.type == "cuda" else cfg.rollout_min_free_mb)

        autocast = cfg.bf16_autocast and not cfg.rollout_float32

        def make_policy(m):
            return batch_sampler.BatchedPolicy(service, batch_sampler.BatchedCCG10(
                m, labeller.ccg10_gate, labeller.think_end_id, rg._tokenizer_eos_ids(processor.tokenizer), temperature=cfg.temperature,
                max_tokens=cfg.max_tokens, bf16_autocast=autocast, pad_id=processor.tokenizer.pad_token_id or 0),
                processor, image_loader=ctde_rollout.open_image)

        learner = make_policy(model)
        partners = Partners(make_policy, device, _norm_path(cfg.ref_model), ref_model, float32=not autocast)
        game = None if cfg.smoke_replay else live_env.LivePool(
            max(1, min(cfg.rollout_workers, cfg.group_size)), headless=cfg.headless, call_timeout_s=cfg.rollout_page_timeout_s).__enter__()
    policy = LocalModelPolicy(
        model, processor, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
        bf16_autocast=cfg.bf16_autocast, max_batch=cfg.rollout_batch_size,
        batch_wait_ms=cfg.rollout_batch_wait_ms,
        seed_per_request=cfg.rollout_seed_per_request,
        cuda_graph=cfg.rollout_cuda_graph,
    )
    forward_fn = _make_forward_fn(device.type, cfg.bf16_autocast)
    history: list[dict] = []
    norm_ref_model = _norm_path(cfg.ref_model)

    def _state_payload(iter_num: int) -> dict[str, Any]:
        ema_map = getattr(sampler, "var_ema", None) or getattr(sampler, "score_ema", {})
        payload: dict[str, Any] = {
            "iteration": iter_num,
            "var_ema": ema_map,
            "stage": cfg.stage,
            "ref_model": norm_ref_model,
            "comm": cfg.comm,
            "prompt_style": cfg.prompt_style,
            "hist_actions": cfg.hist_actions,
            "history": cfg.history,
            "terminal_potential": cfg.terminal_potential,
            "levels": list(cfg.levels),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "other_play_history": list(partner_pool.historical_checkpoints),
        }
        if isinstance(sampler, rg.PLRLevelSampler):
            payload["plr"] = {"last_seen": sampler.last_seen, "step_count": sampler.step_count}
        if kl_controllers is not None:
            payload["kl_betas"] = {
                "act": kl_controllers[0].beta,
                "gate": kl_controllers[1].beta,
                "msg": kl_controllers[2].beta,
            }
        return payload

    try:
        for it in range(start_iter, cfg.num_iterations):
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            policy.reset_batch_stats()
            if live:
                learner.calls, learner.seconds, learner.tokens = 0, 0.0, 0
                service.reset_stats()
                roll_report: dict[str, Any] = {}

            level = sample_level(sampler, rng)
            partner_sel = partner_pool.sample_partner(rng)
            sampled = {"level": level, "partner_mode": partner_sel.mode}
            if cfg.smoke_level is not None:
                level = cfg.smoke_level
            if it < len(cfg.smoke_partners):
                partner_sel = rg.PartnerSelection(cfg.smoke_partners[it], {
                    "self_play": lambda: None, "frozen_sft": lambda: partner_pool.frozen_sft_checkpoint,
                    "historical": lambda: partner_pool.historical_checkpoints[-1]}[cfg.smoke_partners[it]]())
            sidecar = se.load_sidecar(level)
            iter_dir = out_dir / "rollouts" / f"iter_{it:04d}_L{level:02d}"
            pre_entry = None
            prefix_fallback: dict[str, Any] | None = None
            if cfg.prefix_prob > 0 and level in prefix_bank and rng.random() < cfg.prefix_prob:
                pre_entry = rng.choice(prefix_bank[level])

            model.eval()
            _sync_cuda(device)
            started_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
            t0 = time.perf_counter()
            if cfg.smoke_replay:
                rollouts = recorded_group(Path(cfg.smoke_replay) / "rollouts" / iter_dir.name)
            elif live:
                rollouts = ctde_rollout.collect_group(game, level, cfg, learner, partners.get(partner_sel), critic, voi_est,
                                                      iter_dir, it, device, roll_report)
            else:
                rollouts = asyncio.run(collect_group_rollouts_async(level, cfg, policy, iter_dir, it, prefix=pre_entry))
            _sync_cuda(device)
            t_roll = time.perf_counter() - t0
            batch_stats = policy.pop_batch_stats()
            roll_alloc_mb, roll_resv_mb = _cuda_peak_mb(device)

            t1 = time.perf_counter()
            outcomes, tokenized_by_ep, infos = build_group_batch(rollouts, cfg, processor, labeller, grpo_cfg)
            t_tok = time.perf_counter() - t1

            if pre_entry is not None:
                ho_ok, ho_reason, ho_details = validate_prefix_group_handover(
                    rollouts, infos, sidecar, pre_entry, max_drift_px=cfg.prefix_max_drift_px
                )
                if not ho_ok:
                    print(
                        f"[iter {it + 1:03d}/{cfg.num_iterations}] L{level:02d} prefix handover invalid "
                        f"({ho_reason}: {ho_details}); discarding prefix rollouts and falling back to from-scratch.",
                        flush=True,
                    )
                    prefix_fallback = {
                        "attempted_prefix": pre_entry,
                        "reason": ho_reason,
                        "details": ho_details,
                        "discarded_rollout_s": round(t_roll, 3),
                    }
                    shutil.rmtree(iter_dir, ignore_errors=True)
                    pre_entry = None
                    policy.reset_batch_stats()
                    model.eval()
                    _sync_cuda(device)
                    t0_fb = time.perf_counter()
                    rollouts = asyncio.run(collect_group_rollouts_async(level, cfg, policy, iter_dir, it, prefix=None))
                    _sync_cuda(device)
                    t_roll = time.perf_counter() - t0_fb
                    batch_stats = policy.pop_batch_stats()
                    roll_alloc_mb, roll_resv_mb = _cuda_peak_mb(device)

                    t1_fb = time.perf_counter()
                    outcomes, tokenized_by_ep, infos = build_group_batch(rollouts, cfg, processor, labeller, grpo_cfg)
                    t_tok = time.perf_counter() - t1_fb

            effective_lr = float(optimizer.param_groups[0]["lr"])
            _sync_cuda(device)
            t2 = time.perf_counter()
            if cfg.stage == "ctde_ccg" and three_bucket_cfg is not None and critic is not None:
                ctde_steps, critic_m = build_ctde_ccg_step_records_and_update_critic(
                    rollouts,
                    outcomes,
                    tokenized_by_ep,
                    sidecar,
                    cfg,
                    critic,
                    critic_optimizer,
                    state_encoder,
                    voi_est,
                    device=device,
                    tokenizer=processor.tokenizer if live else None,
                )
                upd = rg.ctde_ccg_update_group(
                    model,
                    ref_model,
                    optimizer,
                    ctde_steps,
                    three_bucket_cfg,
                    device=device,
                    kl_controllers=kl_controllers,
                    ppo_epochs=cfg.ppo_epochs,
                    max_grad_norm=cfg.max_grad_norm,
                    forward_fn=forward_fn,
                )
                upd["skipped_zero_adv"] = bool(upd.get("skipped", False))
                upd["kl_action"] = float(upd.get("kl_act", 0.0))
                upd.update(critic_m)
                if voi_est is not None:
                    upd["voi_overhead_ratio"] = voi_est.extra_rollout_overhead_ratio
                    upd["voi"] = voi_est.stats()
            else:
                training_outcomes, training_steps = outcomes, tokenized_by_ep
                if cfg.truncate_positive_failures:
                    training_outcomes, training_steps = truncate_positive_failures(
                        outcomes, tokenized_by_ep, infos, sidecar, grpo_cfg,
                    )
                upd = rg.grpo_update_group(
                    model,
                    ref_model,
                    optimizer,
                    training_outcomes,
                    training_steps,
                    grpo_cfg,
                    device=device,
                    ppo_epochs=cfg.ppo_epochs,
                    max_grad_norm=cfg.max_grad_norm,
                    forward_fn=forward_fn,
                    update_batch_size=cfg.update_batch_size,
                )
            _sync_cuda(device)
            t_upd = time.perf_counter() - t2
            finished_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
            peak_alloc_mb, peak_resv_mb = _cuda_peak_mb(device)

            r_vals = [o.r_task for o in outcomes]
            r_mean = sum(r_vals) / max(1, len(r_vals))
            r_var = sum((r - r_mean) ** 2 for r in r_vals) / max(1, len(r_vals))
            r_norm_var = normalized_group_r_var(r_vals, sidecar)
            sampler.update(level, r_norm_var)

            skip_info = classify_update_skip(outcomes, tokenized_by_ep, grpo_cfg, upd)
            outcomes_payload = build_outcomes_payload(
                it + 1, level, cfg.stage, pre_entry, rollouts, outcomes, infos, tokenized_by_ep, sidecar, grpo_cfg,
                prefix_fallback=prefix_fallback,
            )
            _atomic_write_text(iter_dir / "outcomes.json", json.dumps(outcomes_payload, indent=2, ensure_ascii=False))

            if not cfg.keep_rollout_frames:
                for _, fdir in rollouts:
                    shutil.rmtree(fdir, ignore_errors=True)

            rec = {
                "iteration": it + 1,
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "level": level,
                "stage": cfg.stage,
                "partner_mode": partner_sel.mode,
                "partner_checkpoint": partner_sel.checkpoint,
                "sampled": sampled,
                "prefix": pre_entry,
                "prefix_fallback": prefix_fallback,
                "group_size": len(outcomes),
                "success_rate": sum(o.success for o in outcomes) / max(1, len(outcomes)),
                "death_rate": sum(o.died for o in outcomes) / max(1, len(outcomes)),
                "mean_r_task": r_mean,
                "var_r_task": r_var,
                "var_r_task_norm": r_norm_var,
                "r_tasks": r_vals,
                "mean_msgs": round(sum(o.n_messages for o in outcomes) / max(1, len(outcomes)), 2),
                "mean_comm_tokens": round(sum(o.comm_tokens for o in outcomes) / max(1, len(outcomes)), 1),
                "mean_cot_tokens": round(sum(o.cot_tokens for o in outcomes) / max(1, len(outcomes)), 1),
                "bad_headers": sum(o.bad_headers for o in outcomes),
                "false_dones": sum(o.false_dones for o in outcomes),
                "skipped_steps": sum(i["skipped_malformed_steps"] for i in infos),
                "rollout_s": round(t_roll, 6),
                "tokenize_s": round(t_tok, 6),
                "update_s": round(t_upd, 6),
                "cuda_peak_allocated_mb": peak_alloc_mb,
                "cuda_peak_reserved_mb": peak_resv_mb,
                "cuda_rollout_peak_allocated_mb": roll_alloc_mb,
                "cuda_rollout_peak_reserved_mb": roll_resv_mb,
                "effective_lr": effective_lr,
                "update_batch_size": cfg.update_batch_size,
                "count_open_exits": cfg.count_open_exits,
                "truncate_positive_failures": cfg.truncate_positive_failures,
                "policy_calls": learner.calls if live else None,
                "policy_seconds": round(learner.seconds, 3) if live else None,
                "policy_tokens": learner.tokens if live else None,
                "sampler": {**service.stats(), **roll_report} if live else None,
                "optimizer_steps": 0 if upd["skipped_zero_adv"] else max(1, cfg.ppo_epochs),
                **batch_stats,
                **skip_info,
                **upd,
            }
            history.append(rec)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[iter {it + 1:03d}/{cfg.num_iterations}] L{level:02d} "
                f"succ={rec['success_rate']:.2f} dead={rec['death_rate']:.2f} "
                f"R={rec['mean_r_task']:.2f} (nvar={rec['var_r_task_norm']:.4f}) "
                f"msgs={rec['mean_msgs']:.1f} skip={rec['skip_reason']} "
                f"lr={effective_lr:.2e} bmean={batch_stats['generate_batch_mean']:.2f} "
                f"vram={peak_alloc_mb:.0f}/{peak_resv_mb:.0f}MB "
                f"loss={rec['loss_total']:.4f} kl_a={rec.get('kl_action', 0.0):.4f} "
                f"({t_roll:.3f}s roll / {t_tok:.3f}s tok / {t_upd:.3f}s upd)",
                flush=True,
            )

            if cfg.save_every > 0 and (it + 1) % cfg.save_every == 0:
                saved_ckpt = save_checkpoint(
                    out_dir, f"checkpoint-iter-{it + 1:04d}", model, processor,
                    _state_payload(it + 1),
                    optimizer=optimizer, rng=rng, extra=critic_state(critic, critic_optimizer, voi_est), prompt=trained_with,
                )
                partner_pool.add_checkpoint(str(saved_ckpt))
    finally:
        policy.close()
        if game is not None:
            game.__exit__(None, None, None)
        if service is not None:
            service.close()

    last_ckpt_tag = f"checkpoint-iter-{cfg.num_iterations:04d}"
    already_saved_full = is_complete_checkpoint(out_dir / last_ckpt_tag)
    save_checkpoint(
        out_dir, "final", model, processor,
        _state_payload(cfg.num_iterations),
        optimizer=None if already_saved_full else optimizer,
        rng=rng, extra=critic_state(critic, critic_optimizer, voi_est), prompt=trained_with,
    )
    return {
        "iterations": len(history),
        "start_iter": start_iter,
        "end_iter": cfg.num_iterations,
        "output_dir": str(out_dir),
        "final": str(out_dir / "final"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--ref-model", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from-iter", type=int, default=None)
    a = ap.parse_args(argv)
    overrides = {
        "num_iterations": a.iterations,
        "group_size": a.group_size,
        "rollout_workers": a.workers,
        "cap": a.cap,
        "device": a.device,
        "output_dir": a.output_dir,
        "ref_model": a.ref_model,
        "lr": a.lr,
        "save_every": a.save_every,
        "resume": True if (a.resume or a.resume_from_iter is not None) else None,
        "resume_from_iter": a.resume_from_iter,
    }
    cfg = load_config(a.config, overrides)
    run_training(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
