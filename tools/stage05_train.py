"""SEMA v3.1 Stage 0.5: train privileged CCG-10 teachers in the real Box2D kernel (docs/ARCHITECTURE_V3.md §4.1, §5.2).

  .venv/bin/python tools/stage05_train.py --all --jobs 4 --out checkpoints/stage05_v3
  .venv/bin/python tools/stage05_train.py --level 9 --family view --out checkpoints/stage05_v3 --init checkpoints/stage05/skill/level_09.raw.pt
  .venv/bin/python tools/stage05_train.py --level 9 --family oracle_comm --out checkpoints/stage05_v3 --init checkpoints/stage05_v3/view/level_09.raw.pt

Architecture & fairness (strict parity across all four families):
  - `oracle_comm`      3-layer MLP (393 -> 240 -> 240 -> 17), `strict-v3.3` grounded `#n` protocol
  - `no_comm_mlp`      identical 3-layer MLP with channel disabled (separates channel from capacity)
  - `oracle_comm_gru`  GRU actor (394 -> 240 -> 128 -> GRU(128) -> 17), `strict-v3.3` grounded `#n` protocol
  - `no_comm_gru`      identical GRU actor with everything heard zeroed and comm disabled ("strong no-comm")

Key v3.1 redesign components:
  1. `Shaping.trace()` on `theta = B`: no `theta = A` `todo` freeze and no `stray` penalty from `theta = A`'s route;
     uses true tile-graph `to_door(role, x, y, on)` + DAG-PBRS milestone/door progress + win/death/step reward.
  2. Self-generated `theta = B` backplay pool (never applies `theta = B` gate inversion onto `theta = A` ref snapshots).
  3. End-to-end RL communication under `protocol="strict-v3.3"` (zero rule-supervised comm clamping):
     - Masked categorical distribution over the 7 primitives using `commMask` (`-1e9` on illegal primitives).
     - Vectorized COMA counterfactual critic credit assignment `Delta V_comm = V_team(s_{t+1}) - V_team(s_{t+1}^{drop})`
       reverting what was heard (critic dims `54:80`) to `s_t[54:80]` in one batched critic pass.
     - Sparse message cost `c_msg` (default `0.015`) so silent controls converge to `0.0 msgs/ep` and chatter vanishes.
     - Annealed listener-sensitivity auxiliary loss (linearly annealed to 0 over the first 25% of training, KL-capped).
  4. Matched paired rollouts `(theta_A, theta_B)` and `(tau=0, tau=80)` + causal distillation weighting (masks
     pre-observation omniscient divergence steps so MLP and GRU inherit locomotion without mode-averaging collapse).
  5. Mech I active-time budget shaping: per-level frozen `B_L = ceil(T_nom(L) + 25)` with fixed `maxSteps = H_L`
     (`obs[11]` never leaks `tau`).

Since 2026-12-31 the masked games follow `conflict_scenarios.hidden_by_rule` and the families with a channel have REPORT (strict_v3.py).
Weights with the observation of before (384 numbers) are carried over by tools/pad_checkpoint.py; `view` and `skill` play the same games then.
Mix of the scenarios, length of the distillation and practice from the middle of games with theta = B are options; what they are in the
formal training is not decided, the defaults are those of the pilot.

Holdout levels `{10, 13, 14, 18, 22, 25, 29, 32}` are strictly refused.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import hashlib
import gzip
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import route_plan as rp  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "configs" / "stage0" / "ref_actions.json"
STRICT = {15: 1, 23: 1, 30: 2}
FAMILIES = ("oracle_comm", "no_comm_gru", "oracle_comm_gru", "no_comm_mlp")
VIEW = "view"
COMM = ("oracle_comm", "oracle_comm_gru")
SKILL, FIRST_LEVEL = "skill", 6
PROTOCOL_STRICT = sv.PROTOCOL                              # sv.OLD_PROTOCOL only replays weights that were trained with it

# How a character remembers doors out of its sight (`sawTriggers` in batch_rollout.js). Families trained before 2026-12-28 had waypoints that
# pointed back to a lever just pulled and carry no such mark; they rely on them, so they are neither compared nor mixed with new ones.
MEMORY_RULE = "own-sight-v3.1"
# What the masks hide and which group is turned round. Families trained under other rules are neither compared nor mixed with new ones.
SCENARIO_RULE = f"{cs.HIDING_RULE}/{cs.mech2_groups()['version']}"

# Balanced scenario mixes:
# - Families train on matched pairs of Mech I (tau=0, tau=80), matched pairs of Mech II (theta=A, theta=B), and nominal.
#   Default of the pilot, `--mix`. Mechanism I is no longer judged (docs/ARCHITECTURE_V3.md §4.1); its share is the user's decision.
MIX = (("none", 0.2), ("mech1", 0.4), ("mech2", 0.4))
DISTILL_ROUNDS, DISTILL_BATCH = 18, 10_000
B_SHARE = 0.5                                             # with `--b-practice`: of the starts on the way, how many in a game with theta=B
# - View: 50% theta=A (15% none, 30% mech1, 5% open_A; without masks open_A is the very same game as none) / 50% open_B.
VIEW_MIX = (("none", 0.15), ("mech1", 0.30), ("open_A", 0.05), ("open_B", 0.50))
VIEW_PAUSE, VIEW_PAUSE_AT_START = 0.70, 0.50              # share of its delayed games with a practice pause; of these, from step 0
VIEW_SEEDS = (0, 1, 2)                                    # on every level; the best by pick_view() is used, all are reported
VIEW_DELAYS = (20, 40, 60, 80)
MASK_EASE_RADIUS = 48                                     # tiles: farther than any two points of a level (39 x 29)

TEMPERATURES = (0.0, 0.5, 1.0)
# Model selection of the four families, fixed before any benchmark result (see family_selection_score / pick_finalists):
SELECTION_RULE = "structural-confirm-v1"
NOMINAL_FLOOR, SCREEN_FLOOR, N_FINALISTS = 0.90, 0.80, 5
VIEW_RULE, VIEW_EVAL_EVERY = "view-weakest-branch-v1", 100_000
SCREEN_N: dict[str, int] = {"none": 32, "mech1": 32, "mech2": 32}
CONFIRM_N: dict[str, int] = {"none": 128, "mech1": 128, "mech2": 128}
JITTER_PX = 16
EVAL_SEED0 = 1_000_000                                     # screening; training seeds are taken modulo this number
CONFIRM_SEED0 = 1_010_000                                  # confirmation of the finalists (also selection, never the benchmark)
DESIGN_SEED0 = 3_000_000
SHORT = 48
QUANT = 8
BUDGET_DELTA = 25
MECH1_PAIR_DELAYS: tuple[int, int] = (0, 80)
DEFAULT_MSG_COST = 0.015
MSG_COST_WARMUP_START = 0.30
MSG_COST_WARMUP_END = 0.65
DEFAULT_BETA_COMA = 1.0
DEFAULT_ALPHA_LISTEN = 0.02
LISTEN_ANNEAL_FRAC = 0.45
LISTEN_KL_CAP = 0.5
DEFAULT_ALPHA_SIG = 0.15
SIG_ANNEAL_FRAC = 0.45
CALIBRATION_N = 64                     # design-seed games behind the P90 of the nominal win time
SIG_WINDOW = 24                        # steps after the sender first sees a difference in which L_sig acts (> 2 comm cooldowns)
CRITIC_TQ_SLICE = slice(54, to.CRITIC_STATE_DIM)           # TaskQueue (54..60) and reports heard (64..79); 61..63 are constant in a game


# ------------------------------------------------------------------ Sidecar structural helpers (kernel-aligned)

def require_current(meta: dict[str, Any], family: str, level: int) -> None:
    """Refuse a family that was trained in a kernel with the old waypoints. `view` and the skills saw no mask and are not concerned."""
    if family in FAMILIES and meta.get("memory_rule") != MEMORY_RULE:
        raise ValueError(f"{family} of level {level} was trained with the memory rule {meta.get('memory_rule')!r}, not {MEMORY_RULE!r}")
    if family in FAMILIES and meta.get("scenario_rule") != SCENARIO_RULE:
        raise ValueError(f"{family} of level {level} was trained with the scenarios of {meta.get('scenario_rule')!r}, not of {SCENARIO_RULE!r}")


def is_mech1_temporal_conflict(level: int, *, allow_holdout: bool = False) -> bool:
    """True iff `level` has a momentary `pusher` or `pulley` (16 train levels; False for latch-only & silent controls)."""
    cs.assert_not_holdout(level, allow_holdout=allow_holdout)
    if hasattr(cs, "is_mech1_temporal_conflict"):
        return bool(cs.is_mech1_temporal_conflict(level, allow_holdout=allow_holdout))
    if cs.is_independent_control(level):
        return False
    sc = cs._load_sidecar_optional(level)
    if not sc:
        return False
    return any(str(d.get("type", "")) in ("pusher", "pulley") for d in (sc.get("devices") or ()))


def fog_separated_groups(level: int, fog_radius_tiles: int = cs.MECH2_FOG_RADIUS_TILES, *, allow_holdout: bool = False) -> list[int]:
    """Controllable groups whose min trigger-receiver Euclidean distance strictly exceeds `fog_radius_tiles * 32` px."""
    cs.assert_not_holdout(level, allow_holdout=allow_holdout)
    if hasattr(cs, "fog_separated_groups"):
        return list(cs.fog_separated_groups(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout))
    sc = cs._load_sidecar_optional(level)
    if not sc:
        return []
    fog_px = float(fog_radius_tiles * cs.TILE_PX)
    by_id = {d["id"]: d for d in (sc.get("devices") or ())}
    out: list[int] = []
    for g in cs._controllable_groups(sc):
        info = (sc.get("groups") or {}).get(str(g)) or {}
        trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
        recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
        if not trigs or not recvs:
            continue
        md = min(math.hypot(float(t["x"]) - float(r["x"]), float(t["y"]) - float(r["y"])) for t in trigs for r in recvs)
        if md > fog_px:
            out.append(int(g))
    return sorted(out)


def select_mech2_flip_group(level: int, fog_radius_tiles: int = cs.MECH2_FOG_RADIUS_TILES, *, allow_holdout: bool = False) -> tuple[int, ...]:
    """Pure sidecar single-group selector `(g*,)` prioritizing `lever > pusher`, `wind > platform`, largest `min_dist`."""
    cs.assert_not_holdout(level, allow_holdout=allow_holdout)
    if hasattr(cs, "select_mech2_flip_group"):
        return tuple(int(g) for g in cs.select_mech2_flip_group(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout))
    cands = fog_separated_groups(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout)
    if not cands:
        return ()
    sc = cs._load_sidecar_optional(level)
    if not sc:
        return (cands[0],)
    by_id = {d["id"]: d for d in (sc.get("devices") or ())}

    def score(g: int) -> tuple[int, int, float, int]:
        info = (sc.get("groups") or {}).get(str(g)) or {}
        trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
        recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
        has_lever = int(any(str(t.get("type", "")) == "lever" for t in trigs))
        has_wind = int(any(str(r.get("type", "")) == "wind" for r in recvs))
        md = min(math.hypot(float(t["x"]) - float(r["x"]), float(t["y"]) - float(r["y"])) for t in trigs for r in recvs)
        return (has_lever, has_wind, md, -int(g))

    return (max(cands, key=score),)


def is_mech2_spatial_conflict(level: int, fog_radius_tiles: int = cs.MECH2_FOG_RADIUS_TILES, *, allow_holdout: bool = False) -> bool:
    """True iff `level` has at least one fog-separated controllable group under `fog_radius_tiles`."""
    cs.assert_not_holdout(level, allow_holdout=allow_holdout)
    if hasattr(cs, "is_mech2_spatial_conflict"):
        return bool(cs.is_mech2_spatial_conflict(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout))
    return (not cs.is_independent_control(level)) and bool(select_mech2_flip_group(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout))


# ------------------------------------------------------------------ Horizon, Active-Time Budget & Metrics

def horizon(level: int, refs: dict | None = None) -> int:
    n = (refs or json.loads(REFS.read_text()))[str(level)]["steps"]
    return max(300, math.ceil(1.5 * n / 50) * 50)


def default_active_budget(level: int, delta: int = BUDGET_DELTA, refs: dict | None = None) -> tuple[int, float]:
    """Deterministic fallback `(B_L, T_nom)` from reference length when no calibrated nominal policy exists yet."""
    t_nom = float((refs or json.loads(REFS.read_text()))[str(level)]["steps"])
    return min(horizon(level, refs) - MECH1_PAIR_DELAYS[1], int(math.ceil(t_nom + delta))), t_nom


def budget_too_short(active_budget: int, t_nom_view: float) -> bool:
    """B_L < P90 ("时限不足"): the horizon leaves less than the time `view` itself takes. Reported; nothing is changed for it."""
    return int(active_budget) < float(t_nom_view)


def active_budget_win(outcome: str, steps: int, tau: int, budget: int) -> bool:
    """Primary Mech I metric: `J_mech1 = I[win & (T - tau) <= B_L]`."""
    return outcome == "success" and (int(steps) - int(tau)) <= int(budget)


def forest_temple_speed_score(outcome: str, steps: int, tau: int, t_nom: float, horizon_steps: int) -> float:
    """Continuous Forest Temple speed score `J_speed in [0, 1]`: 0 on failure, 1 at/faster than `T_nom` active steps."""
    if outcome != "success":
        return 0.0
    active = float(int(steps) - int(tau))
    span = max(1.0, float(horizon_steps) - float(t_nom))
    return float(max(0.0, min(1.0, 1.0 - max(0.0, active - float(t_nom)) / span)))


# ------------------------------------------------------------------ End-to-End RL Comm, COMA & Causal Distillation Math

def masked_comm_distribution(
    comm_logits: torch.Tensor,
    comm_mask_bits: torch.Tensor,
) -> tuple[torch.distributions.Categorical, torch.Tensor]:
    """Construct masked categorical distribution over the 7 `strict-v3` primitives.

    Illegal primitives (bit `c == 0`) have logits set to `-1e9` so their probability is exactly 0.
    Bit 0 (`NONE`) is always forced legal as a safety invariant.
    """
    bits = torch.arange(to.N_COMM, device=comm_logits.device, dtype=torch.long)
    legal = ((comm_mask_bits.to(device=comm_logits.device, dtype=torch.long).unsqueeze(-1) >> bits) & 1).bool()
    legal = legal.clone()
    legal[..., 0] = True
    masked_logits = comm_logits.masked_fill(~legal, -1e9)
    return torch.distributions.Categorical(logits=masked_logits), legal


def compute_coma_comm_advantage(
    critic_net: nn.Module,
    s_all: torch.Tensor,
    com_all: torch.Tensor,
    ep_lengths: list[int],
    val_std: float,
    msg_cost: float = DEFAULT_MSG_COST,
) -> torch.Tensor:
    """Vectorized COMA counterfactual critic credit assignment `Delta V_comm` in ONE batched critic forward pass.

    For every episode step `t < T - 1` where agent `c` emitted a non-NONE message (`com[t, c] > 0`),
    constructs counterfactual state `s_drop` at `t + 1` where what was heard, `s[t+1, 54:80]`,
    is reverted to the pre-message state `s[t, 54:80]`, and computes:
        Delta V_comm(t, c) = [V_team(s_{t+1}) - V_team(s_{t+1}^{drop})] - msg_cost
    Steps where `com[t, c] == 0` or `t == T - 1` receive `0.0`.
    """
    N = int(s_all.shape[0])
    device = s_all.device
    delta_v = torch.zeros((N, 2), dtype=torch.float32, device=device)
    if N == 0:
        return delta_v

    src_list: list[int] = []
    nxt_list: list[int] = []
    offset = 0
    com_any = (com_all[:, 0] > 0) | (com_all[:, 1] > 0)
    for L in ep_lengths:
        if L > 1:
            local = torch.nonzero(com_any[offset : offset + L - 1], as_tuple=False).squeeze(-1)
            if local.numel() > 0:
                idx = (local + offset).tolist()
                src_list.extend(idx)
                nxt_list.extend(i + 1 for i in idx)
        offset += L

    if not src_list:
        return delta_v

    src_idx = torch.tensor(src_list, dtype=torch.long, device=device)
    nxt_idx = torch.tensor(nxt_list, dtype=torch.long, device=device)
    M = int(src_idx.numel())
    s_next = s_all[nxt_idx]
    s_drop = s_next.clone()
    s_drop[:, CRITIC_TQ_SLICE] = s_all[src_idx, CRITIC_TQ_SLICE]

    with torch.no_grad():
        v_both = critic_net(torch.cat([s_next, s_drop], dim=0))
        if v_both.dim() == 2:
            v_team = v_both.sum(dim=-1)
        else:
            v_team = v_both
        v_team = v_team * float(val_std)
        dv = v_team[:M] - v_team[M:]

    sent_mask = com_all[src_idx] > 0
    dv_col = dv.unsqueeze(-1).expand(M, 2) - float(msg_cost)
    delta_v[src_idx] = torch.where(sent_mask, dv_col, torch.zeros_like(dv_col))
    return delta_v


def annealed_listen_alpha(frac: float, alpha0: float = DEFAULT_ALPHA_LISTEN, cutoff: float = LISTEN_ANNEAL_FRAC) -> float:
    """Linearly anneal listener-sensitivity weight from `alpha0` at `frac=0` to `0.0` at `frac >= cutoff`."""
    if alpha0 <= 0.0 or cutoff <= 0.0 or frac >= cutoff:
        return 0.0
    return float(alpha0) * max(0.0, 1.0 - max(0.0, float(frac)) / float(cutoff))


def scheduled_msg_cost(
    frac: float,
    msg_cost: float = DEFAULT_MSG_COST,
    warmup_start: float = MSG_COST_WARMUP_START,
    warmup_end: float = MSG_COST_WARMUP_END,
) -> float:
    """Message-cost warmup schedule: `0.0` for `frac < warmup_start`, linear ramp to `msg_cost` over
    `[warmup_start, warmup_end]`, and full `msg_cost` thereafter (so silent controls converge to `0.0 msgs/ep`).
    """
    f = float(frac)
    if msg_cost <= 0.0 or f < float(warmup_start):
        return 0.0
    if f >= float(warmup_end):
        return float(msg_cost)
    return float(msg_cost) * (f - float(warmup_start)) / max(1e-6, float(warmup_end) - float(warmup_start))


def annealed_sig_alpha(frac: float, alpha0: float = DEFAULT_ALPHA_SIG, cutoff: float = SIG_ANNEAL_FRAC) -> float:
    """Linearly anneal positive-signaling weight from `alpha0` at `frac=0` to `0.0` at `frac >= cutoff`."""
    if alpha0 <= 0.0 or cutoff <= 0.0 or frac >= cutoff:
        return 0.0
    return float(alpha0) * max(0.0, 1.0 - max(0.0, float(frac)) / float(cutoff))


def sender_obs_differs(obs_a: torch.Tensor, obs_b: torch.Tensor, tol: float = 1e-3) -> torch.Tensor:
    """Where a sender's own local observation (without what it heard, `teacher_obs.heard_slice`) differs across a pair."""
    diff = (torch.as_tensor(obs_a, dtype=torch.float32) - torch.as_tensor(obs_b, dtype=torch.float32)).abs()
    if diff.shape[-1] >= to.OBS_DIM_V1 + to.TASK_QUEUE_DIM:
        diff[..., to.heard_slice(diff.shape[-1])] = 0.0
    return diff.max(dim=-1).values > float(tol)


def signaling_window(obs_a: torch.Tensor, obs_b: torch.Tensor, steps: int = SIG_WINDOW) -> torch.Tensor:
    """`(T, 2)` mask of the `steps` steps from each sender's first difference on, for the common steps of one pair.

    Up to that point the two episodes are the same run, so the difference is the private fact itself (`theta` or `tau`). Later the
    trajectories have drifted apart and `L_sig` could be earned by announcing any position, which tells the listener nothing.
    """
    seen = sender_obs_differs(obs_a, obs_b).long().cumsum(0) > 0
    return seen & (seen.long().cumsum(0) <= steps)


def paired_signaling_loss(
    lc_a: torch.Tensor,
    lc_b: torch.Tensor,
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
    obs_a: torch.Tensor,
    obs_b: torch.Tensor,
    *,
    alpha_sig: float = DEFAULT_ALPHA_SIG,
    obs_tol: float = 1e-3,
    window: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eccles et al. (NeurIPS 2019) Positive-Signaling Loss `L_sig` on matched pairs `(A, B)`.

    For sender steps where both branches have the same legal comm primitives and not only NONE (`has_choice`) AND the
    sender's own local observation differs across the pair (`||obs_A - obs_B||_inf > obs_tol`, excluding
    what was heard so silent controls and pre-observation steps get exact `0.0`), returns:
        L_sig = -alpha_sig * E[ ||pi_comm(.|o_A) - pi_comm(.|o_B)||_1 ]
    `window` (`signaling_window`) restricts it to the steps right after the sender first sees the difference.
    Strictly `0.0` when `obs_A == obs_B`, when no non-NONE comm is legal, or when `alpha_sig <= 0.0`.
    """
    if alpha_sig <= 0.0 or lc_a.numel() == 0 or lc_b.numel() == 0:
        return lc_a.new_tensor(0.0)
    da, legal_a = masked_comm_distribution(lc_a, mask_a)
    db, legal_b = masked_comm_distribution(lc_b, mask_b)
    # Different legal sets give a gap for free: on cooldown only NONE is legal, which rewarded speaking all the time, and only an
    # open ticket can be released, which rewarded RELEASE right after NEED, so that the listener's queue was empty again at once.
    has_choice = (legal_a.sum(dim=-1) > 1) & (legal_a == legal_b).all(dim=-1)
    eligible = has_choice & sender_obs_differs(obs_a, obs_b, obs_tol)
    if window is not None:
        eligible = eligible & window
    if not eligible.any():
        return lc_a.new_tensor(0.0)
    l1_div = (da.probs - db.probs).abs().sum(dim=-1)
    return -float(alpha_sig) * l1_div[eligible].mean()


def listener_sensitivity_loss(
    la: torch.Tensor,
    la_no_comm: torch.Tensor,
    has_incoming: torch.Tensor,
    live: torch.Tensor,
    kl_cap: float = LISTEN_KL_CAP,
) -> torch.Tensor:
    """Bounded KL sensitivity `E[min(kl_cap, KL(pi_act(.|obs) || pi_act(.|obs_no_comm)))]` on incoming-task steps.

    Returns the positive bounded mean KL (caller subtracts `alpha_listen * value` from total loss to encourage
    receiver responsiveness while preventing policy KL explosion).
    """
    mask = (has_incoming > 0.5) & (live > 0.5)
    if not mask.any():
        return la.new_tensor(0.0)
    log_p = F.log_softmax(la, dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(la_no_comm.detach(), dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0, max=float(kl_cap))
    return kl[mask].mean()


def causal_distill_weights(
    obs_a: np.ndarray | torch.Tensor,
    obs_b: np.ndarray | torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    live_a: torch.Tensor,
    live_b: torch.Tensor,
    *,
    tv_thresh: float = 0.25,
    obs_tol: float = 1e-5,
    from_omniscient: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal distillation step weights for a matched pair `(A, B)`.

    For each role `r in {0, 1}`:
      - Finds the first step `t_obs[r]` where `obs_a[t, r]` and `obs_b[t, r]` differ by more than `obs_tol`.
      - For pre-observation steps `t < t_obs[r]`, computes total variation `tv = 0.5 * |y_a - y_b|_1`
        between `view`'s target action distributions and downweights/masks divergent steps
        (`w = live * max(0, 1 - tv / tv_thresh)`), preventing omniscient mode-averaging collapse.
      - When `from_omniscient=True` (DAgger round 0, where omniscient `view` rolls out `(A, B)`):
        if `view` diverges (`tv >= tv_thresh`) at any step `t_div < t_obs[r]` BEFORE role `r` has observed
        any difference between branches, then subsequent kinematic differences at `t > t_div` are non-causal
        consequences of `view`'s omniscient action — so the ENTIRE post-divergence tail `t >= t_div` is masked
        to `0.0`!
      - Otherwise (no pre-observation divergence), steps `t >= t_obs[r]` retain full `live` weight.
    """
    oa = torch.as_tensor(obs_a, dtype=torch.float32)
    ob = torch.as_tensor(obs_b, dtype=torch.float32)
    wa = live_a.clone().to(dtype=torch.float32)
    wb = live_b.clone().to(dtype=torch.float32)
    common = min(int(oa.shape[0]), int(ob.shape[0]), int(y_a.shape[0]), int(y_b.shape[0]))
    if common <= 0:
        return wa, wb

    thresh = max(1e-6, float(tv_thresh))
    for r in (0, 1):
        diff = (oa[:common, r] - ob[:common, r]).abs().max(dim=-1).values > obs_tol
        nz = torch.nonzero(diff, as_tuple=False)
        t_obs = int(nz[0].item()) if nz.numel() > 0 else common
        if t_obs > 0:
            tv = 0.5 * (y_a[:t_obs, r] - y_b[:t_obs, r]).abs().sum(dim=-1)
            if from_omniscient:
                div_nz = torch.nonzero(tv >= thresh, as_tuple=False)
                if div_nz.numel() > 0:
                    t_div = int(div_nz[0].item())
                    if t_div > 0:
                        agree_w = (1.0 - tv[:t_div] / thresh).clamp(0.0, 1.0)
                        wa[:t_div, r] *= agree_w
                        wb[:t_div, r] *= agree_w
                    wa[t_div:, r] = 0.0
                    wb[t_div:, r] = 0.0
                    continue
            agree_w = (1.0 - tv / thresh).clamp(0.0, 1.0)
            wa[:t_obs, r] *= agree_w
            wb[:t_obs, r] *= agree_w
    return wa, wb


# ------------------------------------------------------------------ Shaping & Centralized Critic State

class Shaping:
    """Reward and centralized critic state, computed for whole episodes.

    On `theta = A` / nominal / Mech I:
      - Reference route advancement (`BETA`, `OWN`) with `todo` sync ordering, DAG skeleton milestones,
        door progress (`W_DOOR`), and route `stray` difference.
      - Under Mech I with frozen active budget `B_L`, full `R_WIN` is awarded iff `(T - tau) <= B_L`
        (reduced/zero bonus if `(T - tau) > B_L`, while keeping fixed `maxSteps = H_L` so `obs[11]` never leaks `tau`).
    On `theta = B` (`flipped` non-empty):
      - NEVER freezes progress on `theta = A`'s `todo` sync events and NEVER penalizes `stray` from `theta = A`'s route.
      - Uses true tile-graph shortest distance `to_door(role, x, y, on)` (with finite `D_BLOCKED + subgoal_dist`
        potential fallback when a flipped gate currently blocks the door) + DAG-PBRS milestones/door progress
        + win/death/step reward, so `view` freely discovers alternate/direct `theta = B` solutions without reward farming.
    """
    BETA, OWN, W_DOOR, R_WIN, C_DEATH, C_STEP = 0.05, 0.7, 1.0, 10.0, 2.0, 0.01
    W_GATE, W_STRAY = 1.0, 0.5
    REACH_PX, AHEAD, LEAD, BRUSH = 48, 20, 12, 10
    D_BLOCKED = 280.0
    D_HELP_OFFSET = 80.0
    ERRAND_BONUS = 40.0                                    # an errand done on theta=B, in units of distance
    LATE_WIN_SCALE = 0.0
    direct = True
    strict = 0

    def __init__(self, level: int, devices: list, gamma: float):
        self.level, self.gamma = level, gamma
        self.p = dp.get_dag_pbrs(level)
        self.group = [d["g"] for d in devices]
        has_recv = {d["g"] for d in devices if d["g"] is not None and not d["trig"]}
        self.counts = [d["g"] is not None and (not d["trig"] or d["g"] not in has_recv) for d in devices]
        self.momentary = frozenset(d["g"] for d in devices if d["g"] is not None and d["trig"] and d["type"] == "pusher")
        self.pulleys: dict[int, str] = {}
        nodes = [n.id for n in self.p.skeleton.nodes if n.kind == "pulley_used"]
        for nid in nodes:
            x, y = map(float, nid.removesuffix("_used").split("@")[1].split(","))
            cand = [(math.hypot(d["x"] - x, d["y"] - y), i) for i, d in enumerate(devices) if d["type"] == "pulley"]
            if cand:
                self.pulleys[min(cand)[1]] = nid
        self.travel0 = None
        self.gates = None
        self.route = None
        self.devices, self.sync, self.stay, self.holds = devices, [], [], []
        self.cache: dict = {}
        sp = self.p.sidecar["spawn"]
        self.spawn = np.array([sp["fb"][0], sp["fb"][1], 0, 0, sp["wg"][0], sp["wg"][1], 0, 0, 0, 0], np.float32)

    def groups_of(self, dev_state) -> frozenset:
        return frozenset(int(g) for g, c, s in zip(self.group, self.counts, dev_state) if c and s)

    def find_sync(self, ep: dict, opened: list) -> None:
        self.sync = []
        for t in range(1, len(opened)):
            for g in opened[t] ^ opened[t - 1]:
                near = [(min((math.hypot(d["x"] - self.route[t][2 * c], d["y"] - self.route[t][2 * c + 1]) for d in self.devices
                              if d["g"] == g and d["trig"]), default=1e9), c) for c in (0, 1)]
                self.sync.append((t, g, None, g in opened[t], min(near)[1]))
        k = 0
        while k < len(self.sync):
            t, g, _, _, who = self.sync[k]
            back = next((e for e in self.sync[k + 1:] if e[1] == g), None)
            if back and back[4] == who and back[0] - t <= self.BRUSH:
                self.sync.remove(back)
                del self.sync[k]
                k = 0
            else:
                k += 1
        for i in self.pulleys:
            way = (ep["travel"][:, i] - self.travel0[i]) * 928
            moved = np.flatnonzero(way * np.sign(way[np.abs(way).argmax()]) > 8)
            if len(moved):
                self.sync.append((int(moved[0]) + 1, None, i, True, None))
        self.sync.sort(key=lambda e: e[0])
        self.holds = [(t, next((e[0] for e in self.sync if e[0] > t and e[1] == g and not e[3]), len(opened)), g)
                      for t, g, _, state, _ in self.sync if g is not None and state]
        self.stay = []
        for t, *_ in self.sync:
            gone = [np.flatnonzero(np.hypot(*(self.route[t:, 2 * c:2 * c + 2] - self.route[t, 2 * c:2 * c + 2]).T) > 2 * self.REACH_PX)
                    for c in (0, 1)]
            self.stay.append([t + int(g[0]) if len(g) else len(self.route) for g in gone])

    def right(self, g: int, on: frozenset, t: int) -> bool:
        """Legacy helper: is group g as the reference route needs it at point t?"""
        now = (g in on) == (g in self.gates[t]) or (self.direct and g in on and not any(g in x for x in self.gates[:t + 1]))
        return now or (g not in on and any(d["g"] == g and d["type"] == "wind" for d in self.devices))

    def lost(self, on: frozenset, t: int) -> int:
        return sum(a <= t < b - self.AHEAD and g not in on for a, b, g in self.holds)

    def elsewhere(self, e: tuple, row) -> bool:
        t, _, _, state, who = e
        return state and who is not None and math.hypot(*(self.route[t, 2 * who:2 * who + 2] - row[4 * who:4 * who + 2])) > 1.5 * self.REACH_PX

    def to_door(self, role: str, x: float, y: float, on: frozenset) -> float | None:
        return self._to_door_status(role, x, y, on)[1]

    def _to_door_status(self, role: str, x: float, y: float, on: frozenset) -> tuple[bool, float | None]:
        key = ("door_st", role, int(x // rp.TILE), int(y // rp.TILE), on)
        if key not in self.cache:
            n, e = rp.graph(self.level, role, on)[0].node_of(x, y), rp.exit_node(self.level, role, on)
            if n is None:
                self.cache[key] = (False, None)
            elif e is None:
                self.cache[key] = (True, None)
            else:
                self.cache[key] = (True, rp._dijkstra(self.level, role, on, (e,))[0].get(n))
        return self.cache[key]

    def _trigger_nodes(self, role: str, on: frozenset, target_groups: frozenset[int]) -> tuple:
        """Cached standing tile-graph nodes directly at triggers of `target_groups`."""
        key = ("trig_nodes", role, on, target_groups)
        if key not in self.cache:
            G, adj, *_ = rp.graph(self.level, role, on)
            nodes: list = []
            for d in self.devices:
                if not d["trig"] or d["g"] not in target_groups:
                    continue
                tc, tr = int(d["x"] // rp.TILE), int(d["y"] // rp.TILE)
                near = sorted(
                    (abs(c - tc) + abs(r - tr), (c, r))
                    for (c, r) in adj
                    if abs(c - tc) <= 2 and abs(r - tr) <= 2
                )
                if near:
                    nodes.append(near[0][1])
                else:
                    nd = G.node_of(d["x"], d["y"])
                    if nd is not None:
                        nodes.append(nd)
            self.cache[key] = tuple(dict.fromkeys(nodes))
        return self.cache[key]

    def to_triggers(self, role: str, x: float, y: float, on: frozenset, target_groups: frozenset[int]) -> float | None:
        """Shortest tile-graph distance from `(x, y)` to the nearest reachable trigger of `target_groups`."""
        return self._to_triggers_status(role, x, y, on, target_groups)[1]

    def _to_triggers_status(
        self, role: str, x: float, y: float, on: frozenset, target_groups: frozenset[int],
    ) -> tuple[bool, float | None]:
        key = ("trig_st", role, int(x // rp.TILE), int(y // rp.TILE), on, target_groups)
        if key not in self.cache:
            G = rp.graph(self.level, role, on)[0]
            n = G.node_of(x, y)
            if n is None:
                self.cache[key] = (False, None)
            else:
                targets = self._trigger_nodes(role, on, target_groups)
                if not targets:
                    self.cache[key] = (True, None)
                else:
                    self.cache[key] = (True, rp._dijkstra(self.level, role, on, targets)[0].get(n))
        return self.cache[key]

    def b_errands(self, flipped: frozenset) -> list[list[tuple[int, int, bool, tuple]]]:
        """What each character still has to do on `theta = B`: the device changes of the reference run without the flipped groups.

        `(t, group, state, (x, y))` per role in reference order, `(x, y)` = where that character stood when it happened.
        Of a group that changes several times only the last change counts: a lever moved to and fro pays once, and the changes in
        between are asked for by whoever is blocked (b_distances). Letting go of a button is no errand (it would pay for leaving).
        """
        real = {d["g"] for d in self.devices if d["trig"]}
        out: list[list] = [[], []]
        last = {g: t for t, g, *_ in self.sync}
        for t, g, _i, state, who in self.sync:
            if last[g] != t:
                continue
            if g not in real or who is None or g in flipped or (not state and g in self.momentary):
                continue
            out[who].append((t, g, state, (float(self.route[t, 2 * who]), float(self.route[t, 2 * who + 1]))))
        return out

    def to_point(self, role: str, x: float, y: float, on: frozenset, xy: tuple[float, float]) -> float | None:
        """Tile-graph distance from `(x, y)` to the standing node at `xy` (None: not reachable, or not on the graph)."""
        key = ("pt", role, int(x // rp.TILE), int(y // rp.TILE), on, xy)
        if key not in self.cache:
            G = rp.graph(self.level, role, on)[0]
            n, goal = G.node_of(x, y), G.node_of(*xy) or G.near(int(xy[0] // rp.TILE), int(xy[1] // rp.TILE))
            self.cache[key] = None if n is None or goal is None else rp._dijkstra(self.level, role, on, (goal,))[0].get(n)
        return self.cache[key]

    def b_distances(self, row, on: frozenset, flipped: frozenset, errand: list, wind_flipped: frozenset, held: list) -> list[float]:
        """Effective distance of both characters on `theta = B`, a function of (positions, `on`, next errands) only.

        1. The goal of a character is the place of its next errand, else its door.
        2. A goal that cannot be reached is blocked by some group: the flipped one is tried first, then the others of the level.
           Whoever is closer to a trigger of that group goes there, unless busy with a reachable errand that comes earlier in the
           reference run than the one that is blocked. If no single
           change opens the way (a lift that has to be ridden), it is the trigger of the flipped group.
        3. A flipped fan that blows blocks as well, though the tile graph has no wall there.
        """
        xy = [(float(row[4 * c]), float(row[4 * c + 1])) for c in (0, 1)]
        roles = ("fb", "wg")
        raw = [self.to_point(roles[c], *xy[c], on, errand[c][3]) if errand[c] else self.to_door(roles[c], *xy[c], on) for c in (0, 1)]
        d_eff = [float(raw[c]) if raw[c] is not None else self.D_BLOCKED + min(80.0, float(held[c])) for c in (0, 1)]

        def busy(c: int, stuck: int | None) -> bool:
            theirs = errand[stuck] if stuck is not None else None
            return errand[c] is not None and raw[c] is not None and (theirs is None or errand[c][0] < theirs[0])

        def send(groups: frozenset, stuck: int | None = None) -> int | None:
            # a button works only while somebody stands on it: that does not help the one who has to pass
            cand = [(d, c) for c in (0, 1) if not busy(c, stuck) and not (c == stuck and groups & self.momentary)
                    for d in (self.to_triggers(roles[c], *xy[c], on, groups),) if d is not None]
            if not cand:
                return None
            d, h = min(cand)
            d_eff[h] = float(d) + self.D_HELP_OFFSET
            return h

        others = sorted({d["g"] for d in self.devices if d["trig"] and d["g"] is not None} - flipped)
        blocked = sorted((c for c in (0, 1) if raw[c] is None), key=lambda c: errand[c] is None)
        for c in blocked:
            for h in [*sorted(flipped), *others]:
                now = on ^ {h}
                open_ = (self.to_point(roles[c], *xy[c], now, errand[c][3]) if errand[c] else self.to_door(roles[c], *xy[c], now)) is not None
                if open_ and send(frozenset({h}), c) is not None:
                    return d_eff
        blowing = wind_flipped & on
        if blowing:
            h = send(blowing)
            if h is not None:
                b = 1 - h
                d_eff[b] = self.D_BLOCKED + (0.5 * float(raw[b]) if raw[b] is not None else min(80.0, float(held[b])))
        elif flipped - wind_flipped:
            for c in blocked:
                if send(flipped - wind_flipped, c) is not None:
                    break
        return d_eff

    def _dist(self, role: str, x: float, y: float, cleared: frozenset, on: frozenset) -> tuple[str, float | None]:
        key = (role, int(x // QUANT), int(y // QUANT), cleared, on)
        d = self.cache.get(key)
        if d is None:
            pos = ((key[1] + 0.5) * QUANT, (key[2] + 0.5) * QUANT)
            st = dp.DAGState(fb_pos=pos, wg_pos=pos, groups_on=on, groups_open=on, cleared_nodes=cleared)
            goal = self.p.role_subgoal(role, st)
            on_graph = dp.rp.graph(self.level, role, on)[0].node_of(*pos) is not None
            d = self.cache[key] = (goal.node_id, self.p.d_dag(role, pos, goal.target_xy, on) if on_graph else None)
        return d

    def _clear(self, cleared: frozenset, row, on: frozenset, used: frozenset) -> frozenset:
        return dp.DAGState.from_rollout_step(self.level, row, groups_on=on, groups_open=on, pulleys_used=used,
                                             prev_cleared=cleared).cleared_nodes

    def trace(
        self,
        ep: dict,
        start: dict | None = None,
        conflict=None,
        *,
        active_budget: int | None = None,
        msg_cost: float = 0.0,
    ) -> dict:
        """Compute per-step rewards `r (T, 2)` and critic diagnostics for one episode."""
        T = ep["steps"]
        dev = list(ep["dev0"])
        by_step: dict[int, list] = {}
        for t, _f, i, v in ep["events"]:
            by_step.setdefault(t, []).append((i, v))
        rows = np.vstack([(start or {}).get("row", self.spawn)[None], ep["states"]])
        cleared = (start or {}).get("cleared", frozenset())
        used: frozenset = frozenset()
        on = self.groups_of(dev)
        n_nodes, w = max(1, len(self.p.skeleton.nodes)), self.p.node_weight
        phi = np.zeros(T + 1, np.float32)
        prog = np.zeros((T + 1, 2), np.float32)
        dist = np.zeros((T + 1, 2), np.float32)
        groups = np.zeros((T + 1, 8), np.float32)
        ground = np.vstack([ep["obs"][:, :, 4], np.zeros((1, 2), np.float32)]) > 0
        flipped = frozenset(conflict.flip_groups) if conflict and conflict.phase_theta == "B" else frozenset()
        held = [0.0, 0.0]
        at = [(start or {}).get("t0", 0)] * 2 if self.route is not None else None
        base0 = self.BETA * sum(at) if (at and not flipped) else 0.0
        stray = np.zeros((T + 1, 2), np.float32)
        b_todo: list[list] = [[], []]
        b_off = [0.0, 0.0]                                 # keeps the potential continuous when the next errand begins
        b_left: list[tuple[int, int]] = []
        if flipped and self.route is not None:
            b_todo = self.b_errands(flipped)
            for c, n_left in enumerate((start or {}).get("b_left", ())):
                b_todo[c] = b_todo[c][len(b_todo[c]) - n_left:]
        b_pos = np.array(rows[0], np.float64)              # last places on the ground: in the air nobody changes the distance
        wind_flipped = frozenset(
            g for g in flipped
            if any(d["g"] == g and d["type"] == "wind" for d in self.devices)
            and (self.gates is None or g not in self.gates[-1])
        )
        prev_d_eff: list[float] | None = None
        d_eff_init: list[float] | None = None
        d_eff_last: list[float] | None = None
        todo = [[e for e in self.sync if e[4] in (c, None) and e[0] > (at[c] if at else 0)] for c in (0, 1)]
        sets, opened, exits = [], [], [self.p._exits["fb"], self.p._exits["wg"]]
        base, frontier, last = 0.0, 0.0, None
        gained = np.zeros((T + 1, 2), np.float32)

        for k in range(T + 1):
            if k:
                ch = by_step.get(k - 1)
                if ch:
                    for i, v in ch:
                        dev[i] = v
                    on = self.groups_of(dev)
                for i, nid in self.pulleys.items():
                    if nid not in used and abs(ep["travel"][k - 1, i] - self.travel0[i]) * 928 >= 2 * dp.PULLEY_USED_PX:
                        used = used | {nid}
            r = rows[k]
            near = tuple(math.hypot(r[a] - e[0], r[a + 1] - e[1]) <= dp.EXIT_CLEAR_DIST_PX for a, e in ((0, exits[0]), (4, exits[1])))
            key = (on, used, near, r[8] >= 0.99, r[9] >= 0.99)
            if key != last:
                cleared, last = self._clear(cleared, r, on, used), key
                base = sum(w(n) for n in cleared if not n.startswith("exit_"))
                frontier = min(1.0, len(self.p.frontier_nodes(cleared)) / 4)

            if not flipped:
                for mine in todo:
                    while mine and ((mine[0][1] in on) == mine[0][3] if mine[0][2] is None else self.pulleys[mine[0][2]] in used) and \
                            not (self.strict > 1 and self.elsewhere(mine[0], r)):
                        mine.pop(0)

            for c, role in enumerate(("fb", "wg")):
                if ground[k, c] or not k:
                    d = self._dist(role, r[4 * c], r[4 * c + 1], cleared, on)[1]
                    held[c] = held[c] if d is None else d

                if flipped:
                    # theta=B: NEVER freeze on theta=A's `todo` sync events and NEVER penalize `stray`!
                    if ground[k, c] or not k:
                        if not k or rp.graph(self.level, role, on)[0].node_of(r[4 * c], r[4 * c + 1]) is not None:
                            b_pos[4 * c:4 * c + 2] = r[4 * c:4 * c + 2]
                    # Unconstrained route index purely for diagnostics (no todo stop, no stray penalty)
                    if at and k:
                        lo, hi = at[c] + 1, min(at[c] + self.AHEAD, len(self.route) - 1) + 1
                        if hi > lo:
                            q = self.route[lo:hi, 2 * c:2 * c + 2]
                            hit = np.flatnonzero((q[:, 0] - r[4 * c]) ** 2 + (q[:, 1] - r[4 * c + 1]) ** 2 <= self.REACH_PX ** 2)
                            if len(hit):
                                at[c] += int(hit[-1]) + 1
                    stray[k, c] = 0.0
                else:
                    if at and k:
                        stop = next((e[0] for e in self.sync if e[0] >= at[c] and (
                            e in todo[0] or e in todo[1] or (e[4] in (c, None) and (e[1] is None or not e[3]) and at[1 - c] < e[0] - (0 if self.strict else self.LEAD)))),
                            len(self.route))
                        lo, hi = at[c] + 1, min(at[c] + self.AHEAD, stop, len(self.route) - 1) + 1
                        if hi > lo and not (self.strict and self.lost(on, at[c])):
                            q = self.route[lo:hi, 2 * c:2 * c + 2]
                            hit = np.flatnonzero((q[:, 0] - r[4 * c]) ** 2 + (q[:, 1] - r[4 * c + 1]) ** 2 <= self.REACH_PX ** 2)
                            if self.strict > 1 and len(hit):
                                off = np.hypot(*(q - self.route[at[c], 2 * c:2 * c + 2]).T)
                                hit = [h for h in hit if off[h] > 2 * self.REACH_PX or off[:h + 1].max() <= 2 * self.REACH_PX]
                            if len(hit):
                                n = int(hit[-1]) + 1
                                at[c] += n
                                gained[k, c] += self.OWN * self.BETA * n
                                gained[k, 1 - c] += (1 - self.OWN) * self.BETA * n
                    if at:
                        q = self.route[at[c], 2 * c:2 * c + 2]
                        stray[k, c] = self.W_STRAY * min(1.0, math.hypot(q[0] - r[4 * c], q[1] - r[4 * c + 1]) / 128)

            if flipped:
                # Potential on theta=B (identical for view and all 4 families): see b_distances. Errands are done once and in
                # order, so nothing can be farmed; without open errands it depends on (positions, on) alone.
                done = [False, False]
                for c in (0, 1):
                    while b_todo[c] and (b_todo[c][0][1] in on) == b_todo[c][0][2]:
                        b_todo[c].pop(0)
                        done[c] = bool(k)
                raw_eff = self.b_distances(b_pos, on, flipped, [b[0] if b else None for b in b_todo], wind_flipped, held)
                for c in (0, 1):
                    if done[c]:
                        b_off[c] = prev_d_eff[c] - self.ERRAND_BONUS - raw_eff[c]
                d_eff = [raw_eff[c] + b_off[c] for c in (0, 1)]
                b_left.append((len(b_todo[0]), len(b_todo[1])))
                if prev_d_eff is not None:
                    for c in (0, 1):
                        delta_d = prev_d_eff[c] - d_eff[c]
                        gained[k, c] += self.OWN * self.BETA * delta_d
                        gained[k, 1 - c] += (1 - self.OWN) * self.BETA * delta_d
                else:
                    d_eff_init = list(d_eff)
                    base0 = self.BETA * (2.0 * (self.D_BLOCKED + 80.0) - sum(d_eff))
                prev_d_eff = d_eff
                d_eff_last = d_eff

            dist[k] = held
            phi[k] = base + self.W_DOOR * (1.5 * min(r[8], r[9]) + 0.5 * max(r[8], r[9]))
            if (not flipped) and self.strict and at:
                phi[k] -= self.W_GATE * self.lost(on, min(at))
            prog[k] = len(cleared) / n_nodes, frontier
            opened.append(on)
            for g in on:
                if g < 8:
                    groups[k, g] = 1
            sets.append(cleared)

        both = phi[1:] - phi[:-1] - self.C_STEP
        if ep["outcome"] == "success":
            is_mech1 = conflict is not None and conflict.mechanism in ("mech1", "both")
            from_start = start is None or int(start.get("t0", 0)) == 0
            if is_mech1 and active_budget is not None and from_start:
                tau = max(int(conflict.private_delay_fb), int(conflict.private_delay_wg))
                win_bonus = self.R_WIN if (T - tau) <= int(active_budget) else self.R_WIN * self.LATE_WIN_SCALE
            else:
                win_bonus = self.R_WIN
            both[-1] += win_bonus
        elif ep["outcome"] == "death":
            both[-1] -= self.C_DEATH

        rew = gained[1:] + 0.5 * both[:, None] - (stray[1:] - stray[:-1])
        if msg_cost > 0.0 and "commActions" in ep:
            emitted = (ep["commActions"][:T] > 0).astype(np.float32)
            rew = rew - float(msg_cost) * emitted

        phi = phi + base0 + gained.cumsum(0).sum(1) - stray.sum(1)
        theta_b_progress = (
            float((d_eff_init[0] + d_eff_init[1]) - (d_eff_last[0] + d_eff_last[1]))
            if (d_eff_init is not None and d_eff_last is not None)
            else 0.0
        )
        return {
            "r": rew,
            "phi": phi,
            "prog": prog,
            "dist": dist,
            "groups": groups,
            "rows": rows,
            "cleared": sets,
            "route": min(at) if at else 0,
            "open": opened,
            "theta_b_progress": theta_b_progress,
            "b_left": b_left,
        }

    def critic(self, ep: dict, tr: dict, conflict, H: int) -> np.ndarray:
        """The 80 numbers of teacher_obs.build_critic_state for states 0..T-1 before each decision."""
        T, o = ep["steps"], ep["obs"]
        s = np.zeros((T, to.CRITIC_STATE_DIM), np.float32)
        t = ep["t0"] + np.arange(T)
        delays = (conflict.private_delay_fb, conflict.private_delay_wg) if conflict else (0, 0)
        delay_scale = float(max(80, max(cs.MECH1_DELAY_CHOICES)))
        for a, r in ((0, 0), (12, 1)):
            s[:, a:a + 9] = o[:, r, 0:9]
            s[:, a + 9] = o[:, r, 10]
            s[:, a + 10] = np.clip((delays[r] - t) / delay_scale, 0, 1)
            s[:, a + 11] = 1
            s[:, 24 + 3 * r:27 + 3 * r] = o[:, r, 14:17]
        s[:, 30:38] = tr["groups"][:-1]
        n = min(8, ep["travel"].shape[1])
        first = self.travel_start(ep)[None]
        s[:, 38:38 + n] = np.clip(np.vstack([first, ep["travel"][:-1]])[:, :n], -2, 2)
        s[:, 46] = tr["prog"][:-1, 0]
        s[:, 47:49] = np.minimum(2, tr["dist"][:-1] / 40)
        s[:, 49] = tr["phi"][:-1] / 10
        for k, (a, e) in enumerate(((0, "fb"), (4, "wg"))):
            ex = self.p._exits[e]
            s[:, 50 + k] = np.hypot(tr["rows"][:-1, a] - ex[0], tr["rows"][:-1, a + 1] - ex[1]) <= 40
        s[:, 52] = tr["prog"][:-1, 1]
        s[:, 53] = 1 - t / H
        # Dims 54..60, 64..79: what was heard (reverted in COMA counterfactual credit assignment)
        s[:, 54] = o[:, 0, 373]
        s[:, 55], s[:, 56] = o[:, 1, 365] * o[:, 1, 366], o[:, 0, 365] * o[:, 0, 366]
        s[:, 57:59], s[:, 59:61] = o[:, ::-1, 371], o[:, ::-1, 372]
        s[:, 61], s[:, 62] = min(1.0, delays[0] / delay_scale), min(1.0, delays[1] / delay_scale)
        s[:, 63] = 1.0 if conflict and conflict.phase_theta == "B" else 0.0
        s[:, 64:80] = o[:, :, to.REPORT_AT:to.REPORT_AT + to.REPORT_SLOTS].reshape(T, -1)
        return s

    def travel_start(self, ep: dict) -> np.ndarray:
        return ep["travel"][0] if len(ep["travel"]) else np.zeros(len(ep["dev0"]), np.float32)


# ------------------------------------------------------------------ Browser Environment Wrapper

DEVICES_JS = """() => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState();
  return s.objects.map(o => { const p = o.options.properties || {}, k = p.group == null ? null : parseInt(p.group, 10);
    return {type: o.options.type, g: Number.isNaN(k) ? null : k, trig: o.signal != null, x: o.options.x, y: o.options.y}; }); }"""
SAVE_JS = """([acts, H, key]) => { const n = window.__semaBatchRollout(null, {episodes: [{seed: 0, actions: acts}], maxSteps: H,
  obsVersion: 2, comm: false, keepEnd: true}).steps; window.__semaSnapshot.save(key); return n; }"""
SAVE_CONFLICT_JS = """([epCfg, H, key]) => { window.__semaSnapshot.load('level_start');
  const n = window.__semaBatchRollout(null, {episodes: [epCfg], maxSteps: H, obsVersion: 2, comm: false, keepEnd: true}).episodes[0].steps;
  window.__semaSnapshot.save(key); window.__semaSnapshot.load('level_start'); return n; }"""


class LevelEnv:
    """One browser page with one training level, nominal ref snapshots, and self-generated theta=B snapshots."""

    def __init__(self, level: int, gamma: float = 0.997, points: int = 80):
        dp.assert_train_level(level)
        self.level, self.gamma = level, gamma
        self.ref = json.loads(REFS.read_text())[str(level)]
        self.H, self.every = horizon(level), 2 if level in STRICT and points >= 80 else max(3, self.ref["steps"] // points)
        self.starts: list[dict] = []
        self.b_starts: list[dict] = []                     # self-generated theta=B snapshots (never mixed with theta=A ref)
        self._b_next_slot = 0
        self._b_cap = 24

    async def __aenter__(self) -> "LevelEnv":
        self.pool = br.RolloutPool(1)
        await self.pool.__aenter__()
        await self.pool.load(0, self.level)
        self.devices = await self.pool.pages[0].evaluate(DEVICES_JS)
        self.dag = br.serialize_dag_nodes(self.level)
        self.shape = Shaping(self.level, self.devices, self.gamma)
        ep = (await self.play(None, [{"seed": 0, "actions": self.ref["actions"]}], comm=False, protocol=None))[0]
        if ep["outcome"] != "success":
            raise RuntimeError(f"level {self.level}: the reference run no longer wins: {ep['outcome']}")
        self.shape.travel0 = ep["travel"][0]
        self.shape.route = np.vstack([self.shape.spawn[None], ep["states"]])[:, [0, 1, 4, 5]]
        tr = self.shape.trace(ep)
        self.shape.gates = tr["open"]
        self.shape.find_sync(ep, tr["open"])
        fog = scenario(self.level, "fog", 0)[0]["conflict"]
        page = self.pool.pages[0]
        await page.evaluate("() => window.__semaSnapshot.save('level_start')")
        for t in range(self.every, ep["steps"] - 3, self.every):
            await page.evaluate(SAVE_JS, [self.ref["actions"][t - self.every:t], self.H, f"ref{t}"])
            self.starts.append({"key": f"ref{t}", "t0": t, "row": ep["states"][t - 1], "cleared": tr["cleared"][t]})
        await page.evaluate("() => { window.__semaSnapshot.load('level_start'); }")
        for k in range(0, len(self.starts), 24):
            part = self.starts[k:k + 24]
            seen = await self.play(None, [{"seed": 0, "actions": self.ref["actions"][:st["t0"]], "conflict": fog} for st in part],
                                   comm=False, protocol=None)
            for st, e in zip(part, seen):
                st["memory"] = e["memory"]
        return self

    async def save_b_snapshot(self, ep: dict, tr: dict, cc: cs.ConflictConfig, jitter: list[int], t_snap: int) -> dict | None:
        """Capture a self-generated theta=B snapshot at step `t_snap` from a high-progress theta=B trajectory."""
        if t_snap < 8 or t_snap >= ep["steps"] - 3:
            return None
        slot = self._b_next_slot % self._b_cap
        self._b_next_slot += 1
        key = f"b_snap_{slot}"
        ep_cfg = {
            "seed": 0,
            "conflict": cc.to_js_config(),
            "jitter": list(jitter),
            "actions": ep["actions"][:t_snap].tolist(),
        }
        await self.pool.pages[0].evaluate(SAVE_CONFLICT_JS, [ep_cfg, self.H, key])
        snap = {
            "key": key,
            "t0": int(t_snap),
            "row": ep["states"][t_snap - 1].copy(),
            "cleared": tr["cleared"][t_snap],
            "b_left": tr["b_left"][t_snap],
            "cc": cc,
        }
        if slot < len(self.b_starts):
            self.b_starts[slot] = snap
        else:
            self.b_starts.append(snap)
        return snap

    async def add_b_practice(self, file: Path) -> None:
        """Starts on the way with theta=B for the families, as many as there are nominal ones: snapshots of games that `view` won with theta=B.
        file: {"level", "flip_groups", "games": [{"seed", "jitter", "actions"}]}, see tools/b_practice.py; the same file for all four families.
        What a character remembers at such a start comes from the same game played once more under the mask, theta=B from its first step, so it holds
        what this character itself could see and nothing else. No reference snapshot is used, and nothing is turned round afterwards."""
        d = json.loads(Path(file).read_text())
        page, games = self.pool.pages[0], []
        for g in d["games"]:
            js, cc = scenario(self.level, "open_B", g["seed"])
            fog = cs.build_conflict_scenario(self.level, "mech2", theta="B", seed=g["seed"])
            if d["level"] != self.level or list(cc.flip_groups) != d["flip_groups"] or list(fog.flip_groups) != d["flip_groups"] or js["jitter"] != g["jitter"]:
                raise ValueError(f"{file} was made for other games than those of level {self.level}")
            games.append((cc, fog, {"seed": 0, "conflict": cc.to_js_config(), "jitter": g["jitter"], "actions": g["actions"]}))
        eps = await self.play(None, [e for _, _, e in games], comm=False, protocol=None)
        if any(ep["outcome"] != "success" or ep["steps"] != len(e["actions"]) for ep, (_, _, e) in zip(eps, games)):
            raise RuntimeError(f"{file}: a game of `view` no longer wins")
        new: list[tuple[dict, dict]] = []
        total = sum(ep["steps"] for ep in eps)
        for i, (ep, (cc, fog, e)) in enumerate(zip(eps, games)):
            tr, n = self.shape.trace(ep, None, cc), max(1, round(len(self.starts) * ep["steps"] / total))
            for t in np.unique(np.linspace(self.every, ep["steps"] - 4, n).astype(int)).tolist():
                await page.evaluate(SAVE_CONFLICT_JS, [dict(e, actions=e["actions"][:t]), self.H, f"b{i}_{t}"])
                new.append(({"key": f"b{i}_{t}", "t0": t, "row": ep["states"][t - 1].copy(), "cleared": tr["cleared"][t], "b_left": tr["b_left"][t],
                             "cc": cc, "fog": fog, "left": ep["steps"] - t}, dict(e, conflict=fog.to_js_config(), actions=e["actions"][:t])))
        for k in range(0, len(new), 24):
            seen = await self.play(None, [e for _, e in new[k:k + 24]], comm=False, protocol=None)
            for (st, _), ep in zip(new[k:k + 24], seen):
                st["memory"] = ep["memory"]
        self.b_starts = [st for st, _ in new]
        if not self.b_starts:
            raise ValueError(f"{file} gives no start on the way: practice from games with theta=B would do nothing")

    def b_practice(self, rng: np.random.Generator, s: int, masked: bool, late: int, max_len: int | None) -> tuple[dict, dict, cs.ConflictConfig]:
        """One game from a start of add_b_practice: (config, start, conflict). max_len None: the lengths of the nominal ones in RL."""
        st = self.b_starts[int(rng.integers(len(self.b_starts)))]
        cc, t0, left = st["fog"] if masked else st["cc"], st["t0"], st["left"]
        t0 += int(rng.integers(0, late if max_len else max(1, min(late, self.H - t0 - left - 20))))
        if max_len is None:
            max_len = SHORT if rng.random() < 0.8 else int(1.3 * left) + 30
        return ({"seed": s, "from": st["key"], "t0": t0, "maxLen": max_len, "conflict": _no_double_flip_js_conflict(cc),
                 "known": {"memory": st["memory"]} if masked else {}}, st, cc)

    def known(self, k: int, conflict) -> dict:
        """What characters have seen before nominal start k (no synthetic `heard` messages), without what `conflict` hides from them."""
        st = self.starts[k]
        out: dict[str, Any] = {}
        if conflict is not None:
            flip = {str(g) for g in conflict.flip_groups} if conflict.phase_theta == "B" else set()
            turned = lambda d: {g: 1 - v if g in flip else v for g, v in d.items()}  # noqa: E731
            swapped = lambda d: {g: v[::-1] if g in flip else v for g, v in d.items()}  # noqa: E731
            out["memory"] = [conflict.forget(r, dict(m, recv=turned(m["recv"]), turns=swapped(m["turns"]), was=swapped(m["was"])))
                             for r, m in zip(("fb", "wg"), st["memory"])]
        return out

    async def __aexit__(self, *exc) -> None:
        await self.pool.__aexit__(*exc)

    async def play(
        self,
        weights,
        episodes: list[dict],
        *,
        comm: bool,
        greedy: bool = False,
        obs: bool = True,
        protocol: str | None = PROTOCOL_STRICT,
        cut: bool = False,
    ) -> list[dict]:
        cfg: dict[str, Any] = {
            "episodes": episodes,
            "maxSteps": self.H,
            "greedy": greedy,
            "obs": obs,
            "obsVersion": sv.OBS_VERSION,
            "comm": comm,
            "dagNodes": self.dag,
            "travel": True,
        }
        cfg.update(sv.kernel_config(self.level, protocol))
        if cut:
            cfg["cut"] = True
        res = await self.pool.run_page(0, weights, cfg)
        return [br.decode(e, obs_dim=br.OBS_DIM_V3 if cfg["obsVersion"] == sv.OBS_VERSION else br.OBS_DIM_V2) for e in res["episodes"]]


# ------------------------------------------------------------------ Scenarios & Matched Pairs

def lift(cc: cs.ConflictConfig) -> cs.ConflictConfig:
    """Clear-view version of a conflict config: disable both Mech II fog and Mech I remote partner masking, and what else they hide."""
    updates: dict[str, Any] = {"fog_enabled": False, "hiding_rule": cs.PLAIN_FOG, "hidden": {}}
    if hasattr(cc, "mask_remote_partner_signals"):
        updates["mask_remote_partner_signals"] = False
    return dataclasses.replace(cc, **updates)


def _clear_js_conflict(js_conf: dict[str, Any]) -> dict[str, Any]:
    out = dict(js_conf, fog_enabled=False, hiding_rule=cs.PLAIN_FOG, hidden=None)
    if "mask_remote_partner_signals" in out:
        out["mask_remote_partner_signals"] = False
    return out


def _no_double_flip_js_conflict(cc: cs.ConflictConfig) -> dict[str, Any]:
    """Conflict JS config for a theta=B snapshot whose gates are already inverted (avoids double-inversion)."""
    out = cc.to_js_config()
    out["flip_groups"] = []
    out["group_phase_overrides"] = {}
    return out


def practice_of(file: Path | None, starts: int) -> dict[str, Any] | None:
    """What the metadata of a run say about its practice from games with theta=B; None without it."""
    if file is None:
        return None
    return {"file": Path(file).name, "sha256": hashlib.sha256(Path(file).read_bytes()).hexdigest(), "starts": starts, "share": B_SHARE}


def _jitter_for(level: int, seed: int) -> list[int]:
    j = np.random.default_rng([int(seed), int(level)]).integers(-JITTER_PX, JITTER_PX + 1, 2)
    return [int(j[0]), int(j[1])]


def scenario(level: int, mechanism: str, seed: int) -> tuple[dict, cs.ConflictConfig]:
    """Single episode from `level_start`."""
    if mechanism == "fog":
        cc = cs.build_conflict_scenario(level, "mech2", theta="A", seed=seed)
    elif mechanism == "open":
        cc = lift(cs.build_conflict_scenario(level, "mech2", seed=seed))
    elif mechanism == "open_A":
        cc = lift(cs.build_conflict_scenario(level, "mech2", theta="A", seed=seed))
    elif mechanism == "open_B":
        cc = lift(cs.build_conflict_scenario(level, "mech2", theta="B", seed=seed))
    elif mechanism == "mech1":
        tau = MECH1_PAIR_DELAYS[int(seed) % 2]
        cc = cs.build_conflict_scenario(level, "mech1", tau_priv=tau, seed=seed)
    else:
        cc = cs.build_conflict_scenario(level, mechanism, seed=seed)
    return {"seed": int(seed), "conflict": cc.to_js_config(), "jitter": _jitter_for(level, seed)}, cc


def view_delay_scenario(level: int, seed: int, rng: np.random.Generator) -> tuple[dict, cs.ConflictConfig]:
    """mech1 training game of `view`: either character is held back, as in the evaluation, half of the time by 80 steps and
    otherwise by 20 to 60, which leads up to waiting that long. Games without a delay are the `none` scenario already."""
    tau = int(rng.choice(VIEW_DELAYS, p=(1 / 6, 1 / 6, 1 / 6, 1 / 2)))
    cc = cs.build_conflict_scenario(level, "mech1", tau_priv=tau, delayed_role=("fb", "wg")[int(rng.integers(2))], seed=seed)
    return {"seed": int(seed), "conflict": cc.to_js_config(), "jitter": _jitter_for(level, seed)}, cc


def ease_mask(ccs: list[cs.ConflictConfig], rng: np.random.Generator, g: float, hide: float) -> list[cs.ConflictConfig]:
    """Training only, with `--mask-ease`: the same easier mask for all games of a pair. They see as far as a radius drawn between that of the
    mechanism and, at g = 1, the whole level; what the rule hides is hidden with probability `hide`. g = 0 is the mask of the mechanism."""
    if g <= 0:
        return ccs
    r = int(round(rng.uniform(cs.MECH2_FOG_RADIUS_TILES, cs.MECH2_FOG_RADIUS_TILES + g * (MASK_EASE_RADIUS - cs.MECH2_FOG_RADIUS_TILES))))
    plain = {} if rng.random() < hide else {"hidden": {}, "hiding_rule": cs.PLAIN_FOG}
    return [dataclasses.replace(cc, fog_radius_tiles=r, **plain) for cc in ccs]


def piece_length(u: float, left: int, masked: bool, masked_to_end: float | None = None) -> int:
    """How long a game from a point of the route may go on, `u` uniform in [0, 1): a short piece in 80 % and else to the end of the route and
    beyond. `--masked-to-end`: of the pieces under the mask of mechanism II, that share goes on to the end."""
    return SHORT if u < (1 - masked_to_end if masked and masked_to_end else 0.8) else int(1.3 * left) + 30


def stall_steps(cc: cs.ConflictConfig | None) -> int:
    """Training games stop when neither character has come to a new place for so many steps. A delay does not count: with 80 steps
    in all, a game was cut at step 81 exactly when one character was held back by 80 and the other rightly waited."""
    return 80 + (max(cc.private_delay_fb, cc.private_delay_wg) if cc is not None else 0)


def pause_for_partner(ep: dict, cc: cs.ConflictConfig, sync: list, rng: np.random.Generator, at_start: float = 0.0) -> None:
    """Training only: the character that is not held back stands still for a while before one of the first events that need both.
    This is how waiting is found where one early move cannot be undone (L4: the ball lifts the pulley once)."""
    lags = cc.private_delay_fb, cc.private_delay_wg
    if max(lags):
        who = int(lags[0] > lags[1])
        at_t = sync[min(int(rng.geometric(0.6)), len(sync)) - 1][0]
        ep["pause"] = [who, max(0, at_t - int(rng.integers(0, 25))), max(lags) + int(rng.integers(5, 30))]
        if at_start and rng.random() < at_start:
            ep["pause"][1] = 0


def paired_scenario(
    level: int,
    mechanism: str,
    seed: int,
    *,
    delayed_role: str | None = None,
    delays: tuple[int, int] = MECH1_PAIR_DELAYS,
) -> list[tuple[dict, cs.ConflictConfig]]:
    """Construct matched paired episodes sharing identical `(seed, jitter)` for fair low-variance training/eval."""
    jit = _jitter_for(level, seed)
    if mechanism == "mech1":
        c0, c1 = cs.paired_conflict_configs(level, "mech1", delayed_role=delayed_role, delays=delays, seed=seed)
        return [
            ({"seed": int(seed), "conflict": c0.to_js_config(), "jitter": list(jit)}, c0),
            ({"seed": int(seed), "conflict": c1.to_js_config(), "jitter": list(jit)}, c1),
        ]
    if mechanism in ("mech2", "open"):
        c_a, c_b = cs.paired_conflict_configs(level, "mech2", seed=seed)
        if mechanism == "open":
            c_a, c_b = lift(c_a), lift(c_b)
        return [
            ({"seed": int(seed), "conflict": c_a.to_js_config(), "jitter": list(jit)}, c_a),
            ({"seed": int(seed), "conflict": c_b.to_js_config(), "jitter": list(jit)}, c_b),
        ]
    ep, cc = scenario(level, mechanism, seed)
    return [(ep, cc)]


def eval_set(level: int, mechanism: str, n: int, seed0: int) -> list[tuple[dict, cs.ConflictConfig]]:
    """Balanced paired evaluation set: mech1 uses matched `(0, 80)` pairs; mech2/open use matched `(A, B)` pairs."""
    if mechanism == "mech1":
        n_pairs = max(1, (int(n) + 1) // 2)
        out: list[tuple[dict, cs.ConflictConfig]] = []
        for k in range(n_pairs):
            role = ("fb", "wg")[k % 2]
            out.extend(paired_scenario(level, "mech1", seed0 + k, delayed_role=role, delays=MECH1_PAIR_DELAYS))
        return out[:n] if n % 2 else out
    if mechanism in ("mech2", "open"):
        n_pairs = max(1, (int(n) + 1) // 2)
        out = []
        for k in range(n_pairs):
            out.extend(paired_scenario(level, mechanism, seed0 + k))
        return out[:n] if n % 2 else out
    return [scenario(level, mechanism, seed0 + k) for k in range(n)]


# ------------------------------------------------------------------ Input Scaling & Learner (MAPPO + COMA)

def input_scale() -> tuple[torch.Tensor, torch.Tensor]:
    """(scale, shift) folded into first linear layer via `merged()` so exported models read raw observations."""
    k, c = torch.ones(br.OBS_DIM_V3), torch.zeros(br.OBS_DIM_V3)
    k[0], k[1], c[0], c[1] = 20, 15, 0.5, 0.5
    at = to.REPORT_AT + to.REPORT_DIM                      # the waypoint
    k[[12, 13]], k[[at, at + 1]] = 5, 10
    for i in range(218, 358, 7):
        k[i + 1:i + 3] = 5
    return k, c


def merged(actor: nn.Module, k: torch.Tensor, c: torch.Tensor) -> nn.Module:
    out = copy.deepcopy(actor)
    first = out.enc[0] if isinstance(out, tt.StrongNoCommGRUActor) else out.fc1
    with torch.no_grad():
        n = len(k)
        first.bias -= first.weight[:, :n] @ (k * c)
        first.weight[:, :n] *= k
    return out


class Learner:
    """CTDE-MAPPO with end-to-end RL `strict-v3` communication + COMA counterfactual critic credit assignment."""

    def __init__(self, family: str, seed: int = 0, lr: float = 5e-4):
        torch.manual_seed(seed)
        self.family, self.comm, self.gru = family, family in COMM, family.endswith("_gru")
        self.actor = (tt.OracleCommGRUActor if self.comm else tt.StrongNoCommGRUActor)() if self.gru else tt.OracleCommMLPActor()
        self.critic = tt.CentralizedCritic()
        self.critic.net[-1] = nn.Linear(self.critic.hidden_dim, 2)
        self.V = self.critic.net
        self.k, self.c = input_scale()
        self.grad_steps = {"distill": 0, "ppo": 0}
        self.opt = torch.optim.Adam([{"params": self.actor.parameters(), "lr": lr},
                                     {"params": self.critic.parameters(), "lr": 1e-3}], eps=1e-5)
        self.lr, self.mean, self.var, self.count = lr, 0.0, 1.0, 1e-4
        self.gen = np.random.default_rng(seed)

    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "norm": (self.mean, self.var)}

    def load(self, path: Path) -> None:
        st = torch.load(path, map_location="cpu", weights_only=False)
        actor_sd = st["actor"]
        n_in = next(iter(actor_sd.values())).shape[1] - ("gru.weight_ih_l0" in actor_sd)
        if n_in != to.ACTOR_OBS_DIM:
            raise ValueError(f"{path} reads {n_in} numbers, not the {to.ACTOR_OBS_DIM} of now: carry it over with tools/pad_checkpoint.py")
        if not self.gru:
            if set(actor_sd.keys()) == set(self.actor.state_dict().keys()):
                self.actor.load_state_dict(actor_sd)
        else:
            # Load GRU weights if source is compatible GRU; otherwise GRU learns cleanly via causal distillation.
            if set(actor_sd.keys()) == set(self.actor.state_dict().keys()):
                self.actor.load_state_dict(actor_sd)
        if self.comm:
            # Mild initial preference for NONE so legal strict-v3 primitives still get immediate RL exploration.
            with torch.no_grad():
                head = self.actor.act_head if self.gru else self.actor.fc3
                head.bias[to.N_ACTIONS:].zero_()
                head.bias[to.N_ACTIONS] = 2.0
        self.critic.load_state_dict(st["critic"])
        self.mean, self.var = st["norm"]

    def policy(self, **meta) -> tt.TeacherPolicy:
        critic, std = tt.CentralizedCritic(), math.sqrt(self.var)
        with torch.no_grad():
            for a, b in ((0, 0), (2, 2)):
                critic.net[a].load_state_dict(self.V[b].state_dict())
            critic.net[-1].weight.copy_(self.V[-1].weight.sum(0, keepdim=True) * std)
            critic.net[-1].bias.copy_(self.V[-1].bias.sum(0, keepdim=True) * std + 2 * self.mean)
        mode = ("oracle_comm_gru" if self.comm else "strong_no_comm") if self.gru else "oracle_comm"
        return tt.TeacherPolicy(merged(self.actor, self.k, self.c), critic, mode=mode, metadata=dict(meta, comm=self.comm))

    def weights(self) -> np.ndarray:
        return merged(self.actor, self.k, self.c).export_v8_weights()

    def update(
        self,
        eps: list[dict],
        *,
        gamma: float,
        lam: float = 0.95,
        epochs: int = 8,
        minibatch: int = 512,
        clip: float = 0.2,
        ent: float = 0.005,
        ent_comm: float = 0.01,
        beta_coma: float = DEFAULT_BETA_COMA,
        msg_cost: float = DEFAULT_MSG_COST,
        alpha_listen: float = 0.0,
        alpha_sig: float = 0.0,
    ) -> dict:
        std = math.sqrt(self.var)
        sizes = [len(e["r"]) for e in eps]
        s_cat = torch.from_numpy(np.concatenate([e["s"] for e in eps]))
        with torch.no_grad():
            v = torch.split(self.V(s_cat) * std + self.mean, sizes)
        for e, ve in zip(eps, v):
            ve_np, r, adv, last = ve.numpy(), e["r"], np.zeros_like(e["r"]), np.zeros(2, np.float32)
            nxt = ve_np[-1] if e["cut"] else np.zeros(2, np.float32)
            for t in range(len(r) - 1, -1, -1):
                delta = r[t] + gamma * nxt - ve_np[t]
                last = delta + gamma * lam * last
                adv[t], nxt = last, ve_np[t]
            e["adv"], e["ret"], e["v"] = adv, adv + ve_np, ve_np

        ret = np.concatenate([e["ret"] for e in eps])
        n, m, var = len(ret), float(ret.mean()), float(ret.var())
        tot, d = self.count + n, m - self.mean
        self.var = max(1e-2, (self.var * self.count + var * n + d * d * self.count * n / tot) / tot)
        self.mean, self.count = self.mean + d * n / tot, min(tot, 2e5)

        cat = lambda k: torch.from_numpy(np.concatenate([e[k] for e in eps]))  # noqa: E731
        obs_raw = cat("obs")
        act, lpa, live, S = (cat(k) for k in ("act", "lpa", "live", "s"))
        obs_has_inc = ((obs_raw[..., 365] > 0.5) | (obs_raw[..., to.REPORT_AT + to.REPORT_SLOTS] > 0)).float()  # a task, or a fresh report
        obs = (obs_raw - self.c) * self.k

        A_raw = cat("adv")
        A = (A_raw - A_raw.mean(0)) / (A_raw.std(0) + 1e-6)
        R = (cat("ret") - self.mean) / math.sqrt(self.var)
        V0 = (cat("v") - self.mean) / math.sqrt(self.var)

        # End-to-end RL comm advantage = centered team GAE + beta_coma * COMA counterfactual Delta V_comm
        coma_dv_mean = 0.0
        if self.comm:
            com = cat("com").long()
            comm_mask = cat("comm_mask").long() if "comm_mask" in eps[0] else torch.full_like(com, (1 << to.N_COMM) - 1)
            old_lpc = cat("comm_logp").float() if "comm_logp" in eps[0] else torch.zeros_like(lpa)
            team_adv = A_raw.sum(dim=-1, keepdim=True).expand(-1, 2)
            team_adv_c = team_adv - team_adv.mean()
            dv_coma = compute_coma_comm_advantage(self.V, S, com, sizes, std, msg_cost=msg_cost)
            emitted = com > 0
            if emitted.any():
                coma_dv_mean = float(dv_coma[emitted].mean().item())
            a_comm_raw = team_adv_c + float(beta_coma) * dv_coma
            # Divide by std WITHOUT re-centering dv_coma so zero-value messages keep negative advantage (-msg_cost).
            a_comm = a_comm_raw / a_comm_raw.std(unbiased=False).clamp_min(1e-6)
        else:
            com = comm_mask = old_lpc = a_comm = None

        offs = np.concatenate([[0], np.cumsum(sizes)])

        # Identify matched episode pairs `(ep_i, ep_j)` tagged with the same `pair_id` for positive-signaling loss L_sig
        ep_pairs: list[tuple[int, int]] = []
        pair_groups_ep: list[list[int]] = []
        if self.gru or (self.comm and alpha_sig > 0.0):      # GRU minibatches keep pairs together, with or without a channel
            by_pid: dict[Any, list[int]] = {}
            singles: list[int] = []
            for idx_e, e in enumerate(eps):
                pid = e.get("pair_id")
                if pid is not None:
                    by_pid.setdefault(pid, []).append(idx_e)
                else:
                    singles.append(idx_e)
            for grp in by_pid.values():
                if len(grp) == 2:
                    ep_pairs.append((grp[0], grp[1]))
                pair_groups_ep.append(grp)
            for idx_e in singles:
                pair_groups_ep.append([idx_e])
        else:
            pair_groups_ep = [[i] for i in range(len(eps))]

        # Precompute flat paired step indices for fast MLP L_sig evaluation
        mlp_pair_a = mlp_pair_b = None
        if self.comm and alpha_sig > 0.0 and (not self.gru) and ep_pairs:
            pa_list, pb_list, pw_list = [], [], []
            for i_a, i_b in ep_pairs:
                L_c = min(sizes[i_a], sizes[i_b])
                if L_c > 0:
                    pa_list.append(torch.arange(offs[i_a], offs[i_a] + L_c))
                    pb_list.append(torch.arange(offs[i_b], offs[i_b] + L_c))
                    win = signaling_window(obs_raw[offs[i_a]:offs[i_a] + L_c], obs_raw[offs[i_b]:offs[i_b] + L_c])
                    keep = win.any(-1)
                    pa_list[-1], pb_list[-1] = pa_list[-1][keep], pb_list[-1][keep]
                    pw_list.append(win[keep])
            if pa_list:
                mlp_pair_a = torch.cat(pa_list)
                mlp_pair_b = torch.cat(pb_list)
                mlp_pair_w = torch.cat(pw_list)

        stats: list[tuple[float, float, float, float, float, float]] = []
        kl = 0.0
        for _ in range(epochs):
            if self.gru:
                g_order = self.gen.permutation(len(pair_groups_ep))
                parts, cur, size = [], [], 0
                for gi in g_order:
                    grp = pair_groups_ep[int(gi)]
                    cur.extend(grp)
                    size += sum(sizes[i] for i in grp)
                    if size >= minibatch:
                        parts.append(cur)
                        cur, size = [], 0
                if cur:
                    parts.append(cur)
            else:
                perm = torch.from_numpy(self.gen.permutation(n))
                parts = list(perm.split(minibatch))

            for part in parts:
                if self.gru:
                    idx = torch.cat([torch.arange(offs[i], offs[i + 1]) for i in part])
                    T = max(sizes[i] for i in part)
                    x = torch.zeros(len(part), 2, T, obs.shape[-1])
                    mask = torch.zeros(len(part), T, dtype=torch.bool)
                    for b, i in enumerate(part):
                        L = offs[i + 1] - offs[i]
                        x[b, :, :L] = obs[offs[i]:offs[i + 1]].transpose(0, 1)
                        mask[b, :L] = True
                    la_raw, lc_raw = (y.view(len(part), 2, T, -1).transpose(1, 2) for y in self.actor(x.flatten(0, 1))[:2])
                    la, lc = la_raw[mask], lc_raw[mask]
                else:
                    idx = part
                    la, lc, _ = self.actor(obs[idx])

                w = live[idx]
                da = torch.distributions.Categorical(logits=la)
                lp = da.log_prob(act[idx])
                ratio = torch.exp((lp - lpa[idx]).clamp(-20.0, 20.0))
                a = A[idx]
                k_live = w.sum().clamp(min=1.0)
                loss = (
                    -(torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * w).sum() / k_live
                    - ent * (da.entropy() * w).sum() / k_live
                )

                ent_c_val, kl_c_val, listen_val, sig_val = 0.0, 0.0, 0.0, 0.0
                if self.comm:
                    dc, legal = masked_comm_distribution(lc, comm_mask[idx])
                    # Do NOT mask by `live`: strict-v3 intentionally permits frozen Mech I agents to send proactive HOLD!
                    has_choice = legal.sum(dim=-1) > 1
                    if has_choice.any():
                        lpc = dc.log_prob(com[idx])
                        log_diff_c = (lpc - old_lpc[idx]).clamp(-20.0, 20.0)
                        ratio_c = log_diff_c.exp()
                        ac = a_comm[idx]
                        comm_obj = torch.minimum(ratio_c * ac, ratio_c.clamp(1 - clip, 1 + clip) * ac)
                        loss = loss - (comm_obj + ent_comm * dc.entropy())[has_choice].mean()
                        with torch.no_grad():
                            ent_c_val = float(dc.entropy()[has_choice].mean().item())
                            kl_c_val = float(((ratio_c - 1.0) - log_diff_c)[has_choice].mean().item())

                    if alpha_listen > 0.0 and (obs_has_inc[idx] > 0.5).any():
                        with torch.no_grad():
                            if self.gru:
                                x_nc = x.clone()
                                x_nc[..., to.heard_slice(x.shape[-1])] = 0.0
                                la_nc = self.actor(x_nc.flatten(0, 1))[0].view(len(part), 2, T, -1).transpose(1, 2)[mask]
                            else:
                                obs_nc = obs[idx].clone()
                                obs_nc[..., to.heard_slice(obs.shape[-1])] = 0.0
                                la_nc = self.actor(obs_nc)[0]
                        l_sens = listener_sensitivity_loss(la, la_nc, obs_has_inc[idx], w, kl_cap=LISTEN_KL_CAP)
                        loss = loss - float(alpha_listen) * l_sens
                        listen_val = float(l_sens.detach().item())

                    if alpha_sig > 0.0:
                        l_sig = None
                        if self.gru and ep_pairs:
                            pos_in_part = {ep_i: b for b, ep_i in enumerate(part)}
                            lca_l, lcb_l, mka_l, mkb_l, oa_l, ob_l, w_l = [], [], [], [], [], [], []
                            for i_a, i_b in ep_pairs:
                                if i_a in pos_in_part and i_b in pos_in_part:
                                    ba, bb = pos_in_part[i_a], pos_in_part[i_b]
                                    L_c = min(sizes[i_a], sizes[i_b])
                                    if L_c > 0:
                                        lca_l.append(lc_raw[ba, :L_c])
                                        lcb_l.append(lc_raw[bb, :L_c])
                                        mka_l.append(comm_mask[offs[i_a]:offs[i_a] + L_c])
                                        mkb_l.append(comm_mask[offs[i_b]:offs[i_b] + L_c])
                                        oa_l.append(obs_raw[offs[i_a]:offs[i_a] + L_c])
                                        ob_l.append(obs_raw[offs[i_b]:offs[i_b] + L_c])
                                        w_l.append(signaling_window(oa_l[-1], ob_l[-1]))
                            if lca_l:
                                l_sig = paired_signaling_loss(
                                    torch.cat(lca_l), torch.cat(lcb_l),
                                    torch.cat(mka_l), torch.cat(mkb_l),
                                    torch.cat(oa_l), torch.cat(ob_l),
                                    alpha_sig=alpha_sig, window=torch.cat(w_l),
                                )
                        elif (not self.gru) and mlp_pair_a is not None and len(mlp_pair_a) > 0:
                            n_p = len(mlp_pair_a)
                            if n_p > minibatch:
                                sel_p = torch.from_numpy(self.gen.choice(n_p, minibatch, replace=False))
                                pa, pb, pw = mlp_pair_a[sel_p], mlp_pair_b[sel_p], mlp_pair_w[sel_p]
                            else:
                                pa, pb, pw = mlp_pair_a, mlp_pair_b, mlp_pair_w
                            lc_a = self.actor(obs[pa])[1]
                            lc_b = self.actor(obs[pb])[1]
                            l_sig = paired_signaling_loss(
                                lc_a, lc_b, comm_mask[pa], comm_mask[pb], obs_raw[pa], obs_raw[pb],
                                alpha_sig=alpha_sig, window=pw,
                            )
                        if l_sig is not None:
                            loss = loss + l_sig
                            sig_val = float((-l_sig.detach() / max(1e-8, float(alpha_sig))).item())

                vp = self.V(S[idx])
                vc = V0[idx] + (vp - V0[idx]).clamp(-0.2, 0.2)
                vl = 0.5 * torch.max((vp - R[idx]) ** 2, (vc - R[idx]) ** 2).mean()

                self.opt.zero_grad(set_to_none=True)
                (loss + vl).backward()
                self.grad_steps["ppo"] += 1
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.opt.step()

                with torch.no_grad():
                    kl_a = float((((ratio - 1) - (lp - lpa[idx])) * w).sum() / k_live)
                    kl = max(kl_a, kl_c_val)
                    stats.append((float(da.entropy().mean()), ent_c_val, float(vl), kl, listen_val, sig_val))
            if kl > 0.03:
                break

        s = np.mean(stats, 0) if stats else np.zeros(6)
        return {
            "ent": round(float(s[0]), 3),
            "ent_c": round(float(s[1]), 3),
            "vloss": round(float(s[2]), 3),
            "kl": round(float(s[3]), 4),
            "coma_dv": round(coma_dv_mean, 4),
            "listen_kl": round(float(s[4]), 4),
            "sig_l1": round(float(s[5]), 4),
        }


# ------------------------------------------------------------------ Evaluation & Calibration

def at_temperature(actor: nn.Module, temperature: float) -> np.ndarray:
    if temperature:
        actor = copy.deepcopy(actor)
        head = actor.act_head if isinstance(actor, tt.StrongNoCommGRUActor) else actor.fc3
        with torch.no_grad():
            head.weight /= temperature
            head.bias /= temperature
    return actor.export_v8_weights()


def compute_calibrated_budget(
    win_steps: list[int],
    ref_steps: int,
    horizon_steps: int,
    *,
    n_trials: int,
    delta: int = BUDGET_DELTA,
    max_delay: int = MECH1_PAIR_DELAYS[1],
) -> tuple[int, float, str]:
    """Compute frozen `(active_budget, t_nom_view, source)` from design-seed nominal wins.

    Uses `t_nom_view = ceil(p90(win_steps))` when at least half of design trials win, else `ref_steps`,
    and sets `active_budget = min(horizon - max_delay, t_nom_view + delta)`. Until 2026-12-28 it was also held at
    `ref_steps + delta` or less, and at `t_nom_view + 10` or more, even beyond `horizon - max_delay`.
    """
    if len(win_steps) >= max(1, n_trials // 2):
        t_nom_view = float(math.ceil(float(np.percentile(win_steps, 90))))
        source = "nominal_policy"
    else:
        t_nom_view = float(ref_steps)
        source = "ref_fallback"
    budget = min(int(horizon_steps) - int(max_delay), int(math.ceil(t_nom_view)) + int(delta))
    return int(budget), float(t_nom_view), source


async def calibrate_active_budget(
    env: LevelEnv,
    actor: nn.Module,
    *,
    temperature: float = 0.0,
    n: int = CALIBRATION_N,
    seed0: int = DESIGN_SEED0,
    delta: int = BUDGET_DELTA,
) -> dict[str, Any]:
    """Calibrate per-level frozen active-time budget `B_L = min(H_L - 80, t_nom_view + delta)` on design seeds."""
    sets = eval_set(env.level, "none", n, seed0)
    weights = at_temperature(actor, temperature)
    eps = await env.play(weights, [e for e, _ in sets], comm=False, greedy=not temperature, obs=False, protocol=None)
    win_steps = [int(ep["steps"]) for ep in eps if ep["outcome"] == "success"]
    budget, t_nom_view, source = compute_calibrated_budget(
        win_steps, int(env.ref["steps"]), int(env.H), n_trials=len(eps), delta=delta,
    )
    return {
        "level": env.level,
        "t_nom": round(t_nom_view, 2),
        "t_nom_view": round(t_nom_view, 2),
        "budget_delta": int(delta),
        "active_budget": int(budget),
        "horizon": int(env.H),
        "ref_steps": int(env.ref["steps"]),
        "budget_too_short": budget_too_short(budget, t_nom_view),
        "win_rate_design": round(len(win_steps) / max(1, len(eps)), 3),
        "source": source,
        "seed0": int(seed0),
        "n": int(n),
    }


def selection_scenarios(level: int) -> tuple[str, ...]:
    """Scenarios that count for model selection on `level`, from the pure sidecar labels alone.

    `none` always; `mech1` only on the 16 temporal-conflict levels; `mech2` only on the 19 fog-separated levels.
    So latch-only levels select on (none, mech2), L5 on (none, mech1), the four silent controls on (none,).
    """
    out = ["none"]
    if is_mech1_temporal_conflict(level):
        out.append("mech1")
    if is_mech2_spatial_conflict(level):
        out.append("mech2")
    return tuple(out)


def selection_mean(w_eval: dict[str, float], level: int | None = None) -> float:
    """Mean win rate over the scenarios that apply to `level` (every scenario of `w_eval` when `level` is None)."""
    keys = [k for k in ("none", "mech1", "mech2") if k in w_eval] if level is None else selection_scenarios(level)
    return float(np.mean([float(w_eval[k]) for k in keys]))


def family_selection_score(w_eval: dict[str, float], level: int | None = None, *, nominal_floor: float = NOMINAL_FLOOR) -> float:
    """Lexicographic nominal-floor score, the same for all 4 families: `1 + mean` at or above the floor, `mean` below it.

    The floor is meant for the large confirmation sample (`CONFIRM_N`), never for the small screening sample.
    """
    mean_v = selection_mean(w_eval, level)
    return (1.0 + mean_v) if float(w_eval["none"]) >= float(nominal_floor) else mean_v


def pick_finalists(cands: list[dict[str, Any]], level: int, k: int = N_FINALISTS) -> list[dict[str, Any]]:
    """The `k` best screened candidates plus, always, the last checkpoint at its best temperature.

    `cands`: `{"steps", "temp", "win"}` in the order of training. Screening uses the lenient `SCREEN_FLOOR`; ties go to the
    later checkpoint, then to the lower temperature.
    """
    key = lambda c: (family_selection_score(c["win"], level, nominal_floor=SCREEN_FLOOR), c["steps"], -c["temp"])  # noqa: E731
    ranked = sorted(cands, key=key, reverse=True)
    end = max(c["steps"] for c in cands)
    last = next(c for c in ranked if c["steps"] == end)
    out = ranked[:k]
    return out if any(c is last for c in out) else [*out, last]


def pick_winner(finalists: list[dict[str, Any]], level: int) -> dict[str, Any]:
    """The finalist with the best score on the confirmation sample (`confirm`); same tie-breaks as the screening."""
    return max(finalists, key=lambda c: (family_selection_score(c["confirm"], level), c["steps"], -c["temp"]))


def view_branches(rows: dict[str, list[dict[str, Any]]], level: int, horizon_steps: int, ref_steps: int) -> dict[str, float]:
    """Win rate of `view` on every branch that counts on `level`, from the games of one candidate.

    mech1 counts wins within the budget that this candidate itself would get: P90 of its own games without interference.
    The frozen B_L is calibrated afterwards, on design seeds, from the candidate that is chosen.
    """
    use, rate = selection_scenarios(level), lambda v: float(np.mean(v))  # noqa: E731
    out = {"none": rate([r["win"] for r in rows["none"]])}
    if "mech1" in use:
        b, _, _ = compute_calibrated_budget([r["steps"] for r in rows["none"] if r["win"]], ref_steps, horizon_steps, n_trials=len(rows["none"]))
        for tau in MECH1_PAIR_DELAYS:
            out[f"mech1_{tau}"] = rate([active_budget_win(r["outcome"], r["steps"], r["tau"], b) for r in rows["mech1"] if r["tau"] == tau])
    if "mech2" in use:
        for th in ("A", "B"):
            out[f"open_{th}"] = rate([r["win"] for r in rows["open"] if r["theta"] == th])
    return out


def pick_view(finalists: list[dict[str, Any]]) -> dict[str, Any]:
    """The finalist whose weakest branch is best (what the choice of real-conflict levels asks of `view`), then the best mean."""
    return max(finalists, key=lambda c: (min(c["confirm"].values()), float(np.mean(list(c["confirm"].values()))), c["steps"], -c["temp"]))


def message_stats(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Messages per episode and the share whose (sender, primitive, group) was already said in the same episode."""
    total = repeated = 0
    for r in rows:
        said = {tuple(int(v) for v in m[1:4]) for m in r["messages"]}
        total += len(r["messages"])
        repeated += len(r["messages"]) - len(said)
    return {"msgs_per_ep": round(total / max(1, len(rows)), 2), "repeat_rate": round(repeated / max(1, total), 3)}


async def evaluate(
    env: LevelEnv,
    actor: nn.Module,
    comm: bool,
    n: dict[str, int],
    seed0: int,
    temperature: float,
    *,
    protocol: str | None = PROTOCOL_STRICT,
    cut: bool = False,
    active_budget: int | None = None,
    t_nom: float | None = None,
    clear: bool = False,
) -> dict[str, list[dict]]:
    """Play the evaluation set of every scenario in `n`. `clear` takes the masks off, which is what `view` sees."""
    out: dict[str, list[dict]] = {}
    weights = at_temperature(actor, temperature)
    fallback_budget, fallback_tnom = default_active_budget(env.level)
    eff_budget = fallback_budget if active_budget is None else int(active_budget)
    eff_tnom = fallback_tnom if t_nom is None else float(t_nom)
    play_comm = True if cut else bool(comm)
    for mech, k in n.items():
        sets = eval_set(env.level, mech, k, seed0)
        if clear:
            sets = [(dict(e, conflict=lift(c).to_js_config()), c) for e, c in sets]
        eps = await env.play(
            weights,
            [e for e, _ in sets],
            comm=play_comm,
            greedy=not temperature,
            obs=False,
            protocol=protocol if play_comm else None,
            cut=cut,
        )
        rows = []
        for e, (_, c) in zip(eps, sets):
            tau = max(int(c.private_delay_fb), int(c.private_delay_wg))
            msgs = e.get("messages") or []
            win = e["outcome"] == "success"
            act_win = active_budget_win(e["outcome"], e["steps"], tau, eff_budget) if mech == "mech1" else win
            excess_wait = (float(e["steps"] - tau) - eff_tnom) if win else None
            speed = forest_temple_speed_score(e["outcome"], e["steps"], tau, eff_tnom, env.H)
            rows.append({
                "seed": c.seed,
                "win": win,
                "active_win": act_win,
                "outcome": e["outcome"],
                "steps": int(e["steps"]),
                "tau_fb": int(c.private_delay_fb),
                "tau_wg": int(c.private_delay_wg),
                "tau": tau,
                "theta": c.phase_theta,
                "msgs": len(msgs),
                "messages": msgs,
                "active_budget": eff_budget,
                "excess_wait": round(excess_wait, 2) if excess_wait is not None else None,
                "speed": round(speed, 4),
            })
        out[mech] = rows
    return out


# ------------------------------------------------------------------ Causal Distillation (MLP & GRU)

async def distill(
    learner: Learner,
    env: LevelEnv,
    path: Path,
    rng: np.random.Generator,
    rounds: int = DISTILL_ROUNDS,
    batch: int = DISTILL_BATCH,
    alpha_sig: float = DEFAULT_ALPHA_SIG,
    mix: tuple[tuple[str, float], ...] = MIX,
    mask_ease: float | None = None,
) -> None:
    """Causal matched-pair DAgger distillation from `view` into MLP or GRU families.

    - Uses matched pairs `(theta_A, theta_B)` and `(tau=0, tau=80)` so pre-observation divergence
      steps are downweighted/masked via `causal_distill_weights()` (preventing omniscient mode-averaging).
    - NEVER applies rule-supervised loss on the comm head. From round 1 on, the same positive-signaling loss as in RL
      (`paired_signaling_loss`) already acts on the matched pairs. Otherwise the messages heard during distillation have
      nothing to do with theta and the listener is taught to ignore them; once they depend on theta, the labels of `view`,
      which depend on theta as well, teach it to listen. Without a channel the term does not exist; data, rounds, labels
      and batches are the same for all four families.
    - Gives GRU actors full sequence unrolls and extra optimization epochs so hidden states initialize cleanly.
    """
    view = Learner(VIEW)
    view.load(path)
    data: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]] = []    # matched pairs stay together
    opt = torch.optim.Adam(learner.actor.parameters(), 1e-3 if learner.gru else 5e-4, eps=1e-5)

    for i in range(rounds):
        pair_groups: list[tuple[list[dict], list[tuple[dict | None, cs.ConflictConfig]]]] = []
        n_pairs = max(6, batch // 600)
        for _ in range(n_pairs):
            s = int(rng.integers(1, 2**30))
            mech = str(rng.choice([m for m, _ in mix], p=[p for _, p in mix]))
            if mech in ("mech1", "mech2"):
                role = ("fb", "wg")[int(rng.integers(2))]
                ps = paired_scenario(env.level, mech, s % EVAL_SEED0, delayed_role=role)
                if mask_ease:                              # every radius, hidden or not: what RL goes through later
                    ccs = ease_mask([cc for _, cc in ps], rng, 1.0, 0.5)
                    ps = [(dict(e, conflict=cc.to_js_config()), cc) for (e, _), cc in zip(ps, ccs)]
                cfgs_p = [dict(ep_cfg, seed=s, stall=stall_steps(cc)) for ep_cfg, cc in ps]
                info_p = [(None, cc) for _, cc in ps]
                pair_groups.append((cfgs_p, info_p))
            else:
                ep_cfg, cc = scenario(env.level, "none", s % EVAL_SEED0)
                pair_groups.append(([dict(ep_cfg, seed=s, stall=stall_steps(cc))], [(None, cc)]))
            # Nominal A-branch backplay snippets (never apply theta=B onto theta=A ref snapshots)
            if env.b_starts and rng.random() < B_SHARE:    # only with b_practice: half of them from games won with theta=B
                cfg_bp, st_b, cc_b = env.b_practice(rng, s, True, 40, SHORT)
                pair_groups.append(([cfg_bp], [(st_b, cc_b)]))
            elif env.starts:
                k = int(rng.integers(len(env.starts)))
                cc_fog = scenario(env.level, "fog", int(rng.integers(EVAL_SEED0)))[1]
                cfg_bp = {
                    "seed": s,
                    "from": env.starts[k]["key"],
                    "t0": env.starts[k]["t0"] + int(rng.integers(0, 40)),
                    "maxLen": SHORT,
                    "known": env.known(k, cc_fog),
                    "conflict": cc_fog.to_js_config(),
                }
                pair_groups.append(([cfg_bp], [(env.starts[k], cc_fog)]))

        flat_cfgs = [c for cfgs_p, _ in pair_groups for c in cfgs_p]
        flat_info = [inf for _, info_p in pair_groups for inf in info_p]
        flat_clear = [dict(c, conflict=_clear_js_conflict(c["conflict"])) if "conflict" in c else c for c in flat_cfgs]

        if i == 0:
            played = await env.play(view.weights(), flat_clear, comm=False, protocol=None)
            replay_cfgs = [dict(c, actions=ep["actions"].tolist()) for c, ep in zip(flat_cfgs, played)]
            other = await env.play(None, replay_cfgs, comm=False, protocol=None)
        else:
            played = await env.play(learner.weights(), flat_cfgs, comm=learner.comm, protocol=PROTOCOL_STRICT if learner.comm else None)
            replay_cfgs = [dict(c, actions=ep["actions"].tolist()) for c, ep in zip(flat_clear, played)]
            other = await env.play(None, replay_cfgs, comm=False, protocol=None)

        # Build causally-weighted distillation trajectories per pair group
        cursor = 0
        for cfgs_p, info_p in pair_groups:
            m_len = len(cfgs_p)
            sub_played = played[cursor : cursor + m_len]
            sub_other = other[cursor : cursor + m_len]
            cursor += m_len

            items = []
            for ep, o, (st, cc) in zip(sub_played, sub_other, info_p):
                mine, seen = (o, ep) if i == 0 else (ep, o)
                n_steps = min(len(mine["obs"]), len(seen["obs"]))
                if n_steps <= 0:
                    continue
                live = torch.ones(n_steps, 2, dtype=torch.float32)
                if cc is not None and st is None:
                    live[: min(n_steps, cc.private_delay_fb), 0] = 0.0
                    live[: min(n_steps, cc.private_delay_wg), 1] = 0.0
                with torch.no_grad():
                    y = torch.softmax(view.actor((torch.from_numpy(seen["obs"][:n_steps].copy()) - view.c) * view.k)[0], dim=-1)
                x_scaled = (torch.from_numpy(mine["obs"][:n_steps].copy()) - learner.c) * learner.k
                cm = torch.from_numpy(mine["commMask"][:n_steps].astype(np.int64)) if learner.comm and i > 0 else None
                items.append((mine["obs"][:n_steps], x_scaled, y, live, cm))

            if len(items) == 2:
                w0, w1 = causal_distill_weights(
                    items[0][0], items[1][0], items[0][2], items[1][2], items[0][3], items[1][3],
                    from_omniscient=(i == 0),
                )
                data.append([(items[0][1], items[0][2], w0, items[0][4]), (items[1][1], items[1][2], w1, items[1][4])])
            else:
                for _, x_s, y, live, _cm in items:
                    data.append([(x_s, y, live, None)])

        # Keep recent window bounded so RAM/time stay lean while preserving diversity
        while sum(map(len, data)) > 600:
            data.pop(0)

        n_epochs = (6 if learner.gru else 3) if (i == 0 or i == rounds - 1) else (4 if learner.gru else 2)
        for _ in range(n_epochs):
            order = learner.gen.permutation(len(data))
            for part in np.array_split(order, max(1, sum(map(len, data)) // 16)):
                rows = [it for g in part for it in data[g]]
                T = max(len(it[0]) for it in rows)
                x = torch.zeros(len(rows), 2, T, br.OBS_DIM_V3)
                y = torch.zeros(len(rows), 2, T, to.N_ACTIONS)
                m = torch.zeros(len(rows), 2, T)
                for b, it in enumerate(rows):
                    n_s = len(it[0])
                    x[b, :, :n_s] = it[0].transpose(0, 1)
                    y[b, :, :n_s] = it[1].transpose(0, 1)
                    m[b, :, :n_s] = it[2].transpose(0, 1)
                la, lc = (o.view(len(rows), 2, T, -1) for o in learner.actor(x.flatten(0, 1))[:2])
                denom = m.sum().clamp(min=1.0)
                loss = -((y * torch.log_softmax(la, -1)).sum(-1) * m).sum() / denom
                if learner.comm and alpha_sig > 0.0:
                    sig, b = [], 0
                    for g in part:
                        if len(data[g]) == 2 and data[g][0][3] is not None:
                            n_c = min(len(data[g][0][0]), len(data[g][1][0]))
                            raw = [it[0][:n_c] / learner.k + learner.c for it in data[g]]
                            sig.append([lc[b, :, :n_c].transpose(0, 1), lc[b + 1, :, :n_c].transpose(0, 1),
                                        *(it[3][:n_c] for it in data[g]), *raw, signaling_window(*raw)])
                        b += len(data[g])
                    if sig:
                        *args, win = (torch.cat(z) for z in zip(*sig))
                        loss = loss + paired_signaling_loss(*args, alpha_sig=alpha_sig, window=win)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                learner.grad_steps["distill"] += 1
                nn.utils.clip_grad_norm_(learner.actor.parameters(), 0.5)
                opt.step()


# ------------------------------------------------------------------ Main Training Loop

async def train(
    level: int,
    family: str,
    out: Path,
    *,
    max_steps: float,
    seed: int,
    batch: int,
    backplay: bool = True,
    init: Path | None = None,
    target: float = 0.93,
    direct: bool | None = None,
    rounds: int = DISTILL_ROUNDS,
    distill_batch: int = DISTILL_BATCH,
    mix: tuple[tuple[str, float], ...] = MIX,
    b_practice: Path | None = None,
    mask_ease: float | None = None,
    masked_to_end: float | None = None,
    msg_cost: float = DEFAULT_MSG_COST,
    beta_coma: float = DEFAULT_BETA_COMA,
    alpha_listen: float = DEFAULT_ALPHA_LISTEN,
    alpha_sig: float = DEFAULT_ALPHA_SIG,
    active_budget: int | None = None,
    t_nom: float | None = None,
    log=print,
) -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, level])
    tune = family != SKILL
    if [m for m, _ in mix] != [m for m, _ in MIX] or min(p for _, p in mix) < 0 or abs(sum(p for _, p in mix) - 1) > 1e-9:
        raise ValueError(f"the mix needs shares of {[m for m, _ in MIX]} that add up to 1, got {mix}")
    if b_practice is not None and (family not in FAMILIES or not backplay):
        raise ValueError("b_practice is for the families, with backplay; `view` makes its own starts with theta=B")
    if mask_ease is not None and (family not in FAMILIES or not 0 < mask_ease < 1):
        raise ValueError("mask_ease is for the families: the share of the steps, between 0 and 1, after which the mask is the full one")
    if masked_to_end is not None and (family not in FAMILIES or not backplay or not 0 < masked_to_end < 1):
        raise ValueError("masked_to_end is for the families, with backplay: a share between 0 and 1")
    family_mix = mix
    learner, t_start = Learner(family, seed, lr=3e-4 if tune else 5e-4), time.time()
    mix, n_eval = (
        (VIEW_MIX, {"none": 16, "mech1": 16, "open": 24}) if family == VIEW else
        (family_mix, {m: SCREEN_N[m] for m in selection_scenarios(level)}) if tune else
        ((("none", 0.75), ("fog", 0.25)), {"none": 16, "fog": 8})
    )
    init_meta: dict[str, Any] = {}
    if init:
        init_meta = torch.load(init, map_location="cpu", weights_only=False)
        if init_meta.get("protocol") not in (None, PROTOCOL_STRICT):
            raise ValueError(f"{init} was trained with the messages of {init_meta['protocol']}, not of {PROTOCOL_STRICT}")
        learner.load(init)
    path = out / family / f"level_{level:02d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    env = LevelEnv(level, gamma=0.9995 if tune else 0.997)
    if direct is None:
        direct = bool(init_meta.get("direct", True))
    if active_budget is None and "active_budget" in init_meta:
        active_budget = int(init_meta["active_budget"])
        t_nom = float(init_meta.get("t_nom_view", init_meta.get("t_nom", env.ref["steps"])))

    async with env:
        env.shape.direct, env.shape.strict = direct, STRICT.get(level, 0)
        env.shape.C_STEP = 0.002 if tune else Shaping.C_STEP

        # Freeze per-level active budget B_L before distillation/RL/selection when training families
        cal_info: dict[str, Any] | None = init_meta.get("budget_calibration") if isinstance(init_meta, dict) else None
        t_nom_view: float | None = (
            float(init_meta["t_nom_view"])
            if isinstance(init_meta, dict) and "t_nom_view" in init_meta
            else None
        )
        if active_budget is None or (family in FAMILIES and t_nom_view is None and init):
            if family in FAMILIES and init:
                v_tmp = Learner(VIEW)
                v_tmp.load(init)
                cal_info = await calibrate_active_budget(env, merged(v_tmp.actor, v_tmp.k, v_tmp.c), temperature=0.0)
                active_budget = int(cal_info["active_budget"])
                t_nom = float(cal_info["t_nom_view"])
                t_nom_view = float(cal_info["t_nom_view"])
            elif active_budget is None:
                active_budget, t_nom = default_active_budget(level)
        if t_nom is None:
            t_nom = float(t_nom_view if t_nom_view is not None else env.ref["steps"])
        if t_nom_view is None:
            t_nom_view = float(t_nom)

        starts = env.starts if backplay else []
        pace = np.zeros(len(starts))
        first, mean_len, steps, it, best, streak, hist = 0.5 if tune and init else 0.0, 150.0, 0, 0, -1.0, 0, []
        best_win: dict[str, float] = {}
        cands: list[dict[str, Any]] = []                   # families: every checkpoint x temperature
        b_win_ema = 0.0

        if b_practice is not None:
            await env.add_b_practice(b_practice)
        if family in FAMILIES and init:
            await distill(learner, env, init, rng, rounds, distill_batch, alpha_sig=alpha_sig, mix=family_mix, mask_ease=mask_ease)

        next_eval, eval_every, clock = (0 if family in FAMILIES and init else VIEW_EVAL_EVERY if family == VIEW else 200_000), VIEW_EVAL_EVERY if family == VIEW else 200_000, np.zeros(3)
        protocol = PROTOCOL_STRICT if learner.comm else None

        def run_meta(w: dict[str, float], tp: float, at_steps: int) -> dict[str, Any]:
            return {
                "level": level,
                "family": family,
                "win": w,
                "selection_win": w,
                "temperature": tp,
                "steps": at_steps,
                "max_steps": int(max_steps),
                "horizon": env.H,
                "active_budget": int(active_budget),
                "t_nom": float(t_nom),
                "t_nom_view": float(t_nom_view),
                "budget_delta": BUDGET_DELTA,
                "protocol": protocol,
                "memory_rule": MEMORY_RULE,
                **({"scenario_rule": SCENARIO_RULE, "mix": [list(m) for m in family_mix], "distill": [int(rounds), int(distill_batch)],
                    "b_practice": practice_of(b_practice, len(env.b_starts)), **({"mask_ease": float(mask_ease)} if mask_ease else {}),
                    **({"masked_to_end": float(masked_to_end)} if masked_to_end else {})} if family in FAMILIES else {}),
                "msg_cost": float(msg_cost) if learner.comm else 0.0,
                "beta_coma": float(beta_coma) if learner.comm else 0.0,
                "alpha_sig": float(alpha_sig) if learner.comm else 0.0,
                "seed": int(seed),
                "backplay": bool(backplay),
            }

        def raw_state(st_: dict) -> dict:
            return dict(st_, direct=direct, active_budget=int(active_budget), t_nom=float(t_nom), t_nom_view=float(t_nom_view),
                        **({"protocol": protocol} if protocol else {}))

        kept: dict[int, tuple[tt.TeacherPolicy, dict]] = {}    # families: steps -> weights of that checkpoint

        while True:
            p_first = 1.0 if not starts else (0.35 + 0.55 * first if family == VIEW else 0.15 + 0.75 * first)
            cfgs: list[dict] = []
            info: list[tuple[dict | None, int | None, cs.ConflictConfig | None, list[int] | None, int | None]] = []
            n_target_eps = int(np.clip(batch / max(20.0, mean_len), 8, 96))
            pair_counter = 0

            while len(cfgs) < n_target_eps:
                s = int(rng.integers(1, 2**30))
                if rng.random() < p_first:
                    mech = str(rng.choice([m for m, _ in mix], p=[p for _, p in mix]))
                    if family in FAMILIES and mech in ("mech1", "mech2"):
                        # Matched pairs `(tau=0, tau=80)` and `(theta=A, theta=B)` for all 4 families
                        role = ("fb", "wg")[int(rng.integers(2))]
                        ps = paired_scenario(level, mech, s % EVAL_SEED0, delayed_role=role)
                        if mask_ease:
                            g = max(0.0, 1.0 - steps / (mask_ease * max_steps))
                            ccs = ease_mask([cc for _, cc in ps], rng, g, 1.0 - g)
                            ps = [(dict(e, conflict=cc.to_js_config()), cc) for (e, _), cc in zip(ps, ccs)]
                        pid = pair_counter
                        pair_counter += 1
                        for ep_cfg, cc in ps:
                            e = dict(ep_cfg, seed=s, stall=stall_steps(cc))
                            if env.shape.sync and rng.random() < 0.35:
                                pause_for_partner(e, cc, env.shape.sync, rng)
                            cfgs.append(e)
                            info.append((None, None, cc, e.get("jitter"), pid))
                    else:
                        if family == VIEW and mech == "mech1":
                            e, cc = view_delay_scenario(level, s % EVAL_SEED0, rng)
                        else:
                            e, cc = scenario(level, mech, s % EVAL_SEED0)
                        if family == VIEW:                 # sees everything in every scenario, mech1 included
                            cc = lift(cc)
                            e["conflict"] = cc.to_js_config()
                        e.update(seed=s, stall=stall_steps(cc))
                        if family == VIEW and env.shape.sync and rng.random() < VIEW_PAUSE:
                            pause_for_partner(e, cc, env.shape.sync, rng, VIEW_PAUSE_AT_START)
                        if family == VIEW and cc.phase_theta == "B" and b_win_ema < 0.05 and rng.random() < 0.5:
                            e["explore"] = [80, 0.2]
                        elif not tune and first < 0.05 and rng.random() < 0.5:
                            e["explore"] = [80, 0.2]
                        cfgs.append(e)
                        info.append((None, None, cc, e.get("jitter"), None))
                else:
                    # Backplay: NEVER put theta=B onto theta=A `ref` snapshots!
                    use_b_snap = (len(env.b_starts) > 0 and rng.random() < B_SHARE)      # families: only with b_practice
                    if use_b_snap and family in FAMILIES:
                        e, bs, cc = env.b_practice(rng, s, bool(rng.random() < 0.5), 80, None)
                        cfgs.append(e)
                        info.append((bs, None, cc, None, None))
                    elif use_b_snap:
                        bs = env.b_starts[int(rng.integers(len(env.b_starts)))]
                        left = max(SHORT, env.H - bs["t0"])
                        cfgs.append({
                            "seed": s,
                            "from": bs["key"],
                            "t0": bs["t0"],
                            "maxLen": SHORT if rng.random() < 0.7 else min(left, 2 * SHORT),
                            "conflict": _no_double_flip_js_conflict(bs["cc"]),
                        })
                        info.append((bs, None, bs["cc"], None, None))
                    else:
                        w = (1.1 - pace) ** 2
                        k = int(rng.choice(len(starts), p=w / w.sum()))
                        left = env.ref["steps"] - starts[k]["t0"]
                        late = int(rng.integers(0, max(1, min(80, env.H - starts[k]["t0"] - left - 20))))
                        u = float(rng.random())
                        bp_cfg: dict[str, Any] = {
                            "seed": s,
                            "from": starts[k]["key"],
                            "t0": starts[k]["t0"] + late,
                        }
                        if rng.random() < 0.5 * (1 - pace[k]):
                            bp_cfg["explore"] = [12, 0.25]
                        if not tune and level in STRICT and rng.random() < 0.5 * (1 - pace[k]):
                            bp_cfg["pause"] = [int(rng.integers(2)), int(rng.integers(0, 16)), int(rng.integers(2, 6)), int(rng.integers(1, 10))]
                        if rng.random() < 0.5:
                            # Strictly theta=A only on theta=A ref snapshots!
                            fog = cs.build_conflict_scenario(level, "mech2", theta="A", seed=s % EVAL_SEED0)
                            fog = lift(fog) if family == VIEW else fog
                            bp_cfg["conflict"] = fog.to_js_config()
                        else:
                            fog = None
                        bp_cfg["maxLen"] = piece_length(u, left, fog is not None, masked_to_end)
                        bp_cfg["known"] = env.known(k, fog)
                        cfgs.append(bp_cfg)
                        info.append((starts[k], k, fog, None, None))

            weights, t0 = learner.weights(), time.time()
            eps = await env.play(weights, cfgs, comm=learner.comm, protocol=protocol)
            t1 = time.time()

            batch_eps, before = [], steps
            best_b_candidate: tuple[float, dict, dict, cs.ConflictConfig, list[int]] | None = None
            for ep, (st_dict, k_ref, cc, jit, pid) in zip(eps, info):
                T, won = ep["steps"], ep["outcome"] == "success"
                tr = env.shape.trace(
                    ep,
                    st_dict,
                    cc,
                    active_budget=active_budget if family in FAMILIES else None,
                    # Keep movement reward & critic targets 100% identical across all 4 families;
                    # msg_cost is applied once inside compute_coma_comm_advantage() for the comm head.
                    msg_cost=0.0,
                )
                live = np.ones((T, 2), np.float32)
                if st_dict is None and cc is not None:
                    live[: min(T, cc.private_delay_fb), 0] = 0.0
                    live[: min(T, cc.private_delay_wg), 1] = 0.0
                    first += 0.02 * (won - first)
                    if cc.phase_theta == "B" and cc.flip_groups:
                        b_win_ema += 0.05 * (won - b_win_ema)
                        if family == VIEW and backplay and (won or tr["theta_b_progress"] > 12.0) and T >= 20:
                            score_b = (1000.0 if won else 0.0) + tr["theta_b_progress"]
                            if best_b_candidate is None or score_b > best_b_candidate[0]:
                                best_b_candidate = (score_b, ep, tr, cc, jit or [0, 0])
                elif k_ref is not None and (cc is None or cc.phase_theta == "A"):
                    a, L = starts[k_ref]["t0"], env.ref["steps"]
                    got = 1.0 if won else 0.5 if L - a < 0.8 * SHORT else 1.0
                    if not won:
                        got *= min(1.0, (tr["route"] - a) / max(1, min(SHORT if ep["outcome"] == "death" else min(T, 0.8 * SHORT), L - a)))
                        got *= 0.5 if ep["outcome"] == "death" else 1.0
                    pace[k_ref] += 0.2 * (got - pace[k_ref])

                item: dict[str, Any] = {
                    "obs": ep["obs"],
                    "act": ep["actions"].astype(np.int64),
                    "lpa": ep["logp"],
                    "live": live,
                    "r": tr["r"],
                    "s": env.shape.critic(ep, tr, cc, env.H),
                    "cut": st_dict is not None and ep["outcome"] == "timeout" and ep["t0"] + T < env.H
                    and not (k_ref is not None and env.shape.strict and tr["route"] - starts[k_ref]["t0"] < T // 5),
                }
                if learner.comm:
                    item["com"] = ep["commActions"].astype(np.int64) if "commActions" in ep else np.zeros((T, 2), np.int64)
                    item["comm_logp"] = ep["commLogp"].astype(np.float32) if "commLogp" in ep else np.zeros((T, 2), np.float32)
                    item["comm_mask"] = ep["commMask"].astype(np.uint8) if "commMask" in ep else np.ones((T, 2), np.uint8)
                if pid is not None:
                    item["pair_id"] = pid
                batch_eps.append(item)
                steps += T

            # Capture one self-generated theta=B snapshot per update when view makes progress on theta=B
            if best_b_candidate is not None:
                _, ep_b, tr_b, cc_b, jit_b = best_b_candidate
                t_snap = int(rng.integers(max(8, ep_b["steps"] // 4), max(9, (3 * ep_b["steps"]) // 4)))
                await env.save_b_snapshot(ep_b, tr_b, cc_b, jit_b, t_snap)

            mean_len = 0.8 * mean_len + 0.2 * float(np.mean([e["steps"] for e in eps]))
            frac = min(1.0, steps / max(1.0, max_steps))
            for g, lr in zip(learner.opt.param_groups, (learner.lr, 1e-3)):
                g["lr"] = lr * (1 - 0.8 * frac)

            t2 = time.time()
            cur_alpha_listen = annealed_listen_alpha(frac, alpha_listen) if learner.comm else 0.0
            cur_alpha_sig = annealed_sig_alpha(frac, alpha_sig) if learner.comm else 0.0
            eff_msg_cost = scheduled_msg_cost(frac, msg_cost) if learner.comm else 0.0
            st = learner.update(
                batch_eps,
                gamma=env.gamma,
                ent=0.005 * (1 - 0.8 * max(frac, first)),
                ent_comm=0.04 * (1.0 - 0.85 * frac),
                beta_coma=beta_coma,
                msg_cost=eff_msg_cost,
                alpha_listen=cur_alpha_listen,
                alpha_sig=cur_alpha_sig,
            )
            it += 1
            clock += [t1 - t0, t2 - t1, time.time() - t2]

            if steps >= next_eval or before < max_steps <= steps or steps >= 2 * max_steps:
                next_eval += eval_every
                score = -1.0
                win: dict[str, float] = {}
                temp = 0.0
                for tp in TEMPERATURES:
                    res = await evaluate(
                        env,
                        merged(learner.actor, learner.k, learner.c),
                        learner.comm,
                        n_eval,
                        EVAL_SEED0,
                        tp,
                        protocol=protocol,
                        active_budget=active_budget,
                        t_nom=t_nom,
                        clear=family == VIEW,
                    )
                    w_eval: dict[str, float] = {}
                    for m_key, r_list in res.items():
                        if m_key == "mech1" and family in FAMILIES:
                            w_eval[m_key] = float(np.mean([e["active_win"] for e in r_list]))
                        else:
                            w_eval[m_key] = float(np.mean([e["win"] for e in r_list]))
                    if family == VIEW:
                        open_a = [e["win"] for e in res["open"] if e["theta"] == "A"]
                        open_b = [e["win"] for e in res["open"] if e["theta"] == "B"]
                        w_eval["open_A"] = float(np.mean(open_a)) if open_a else 0.0
                        w_eval["open_B"] = float(np.mean(open_b)) if open_b else 0.0
                        # Protect nominal >= 90% while rewarding balanced A/B mastery
                        sc = 0.35 * w_eval["none"] + 0.15 * w_eval["mech1"] + 0.25 * w_eval["open_A"] + 0.25 * w_eval["open_B"]
                        if w_eval["none"] < 0.9:
                            sc -= 0.2 * (0.9 - w_eval["none"])
                        cands.append({"steps": steps, "temp": tp, "win": w_eval, "screen": sc})
                    elif tune:
                        sc = family_selection_score(w_eval, level, nominal_floor=SCREEN_FLOOR)
                        w_eval = {m: w_eval[m] for m in selection_scenarios(level)}
                        cands.append({"steps": steps, "temp": tp, "win": w_eval})
                    else:
                        sc = w_eval["none"] + 0.1 * w_eval["fog"]
                    if sc > score:
                        score, win, temp = sc, w_eval, tp

                row = {
                    "level": level,
                    "family": family,
                    "steps": steps,
                    "min": round((time.time() - t_start) / 60, 1),
                    "win": {m: round(x, 2) for m, x in win.items()},
                    "temp": temp,
                    "first": round(first, 2),
                    "pace": round(float(pace.mean()), 2) if len(pace) else None,
                    "ok": round(float((pace > 0.6).mean()), 2) if len(pace) else None,
                    "b_snaps": len(env.b_starts),
                    "alpha_listen": round(cur_alpha_listen, 4),
                    "alpha_sig": round(cur_alpha_sig, 4),
                    "eff_msg_cost": round(eff_msg_cost, 4),
                    **st,
                    "sec": {k: round(float(x)) for k, x in zip(("play", "reward", "learn"), clock)},
                }
                hist.append(row)
                log(json.dumps(row))
                torch.save(learner.state(), path.with_suffix(".last.pt"))
                if tune:                                   # the choice is made after training, see below
                    best, best_win = max(best, score), dict(win) if score >= best else best_win
                    kept[steps] = (learner.policy(), copy.deepcopy(learner.state()))
                elif score >= best:
                    best = score
                    best_win = dict(win)
                    learner.policy(**run_meta(win, temp, steps)).save_checkpoint(path, export_blob=False)
                    torch.save(raw_state(learner.state()), path.with_suffix(".raw.pt"))

                check_keys = ("none", "mech1", "open_A", "open_B") if family == VIEW else ("none",)
                # The families never stop early: equal budgets mean equal steps.
                streak = streak + 1 if family not in FAMILIES and min(win[k] for k in check_keys) >= target else 0
                path.with_suffix(".json").write_text(json.dumps({
                    "best": best,
                    "selection_win": best_win,
                    "max_steps": int(max_steps),
                    "seed": int(seed),
                    "active_budget": int(active_budget),
                    "t_nom": float(t_nom),
                    "t_nom_view": float(t_nom_view),
                    "budget_delta": BUDGET_DELTA,
                    "protocol": protocol,
                    "memory_rule": MEMORY_RULE,
                    "grad_steps": dict(learner.grad_steps),
                    "history": hist,
                }, indent=1))
                if streak >= (4 if family == VIEW else 2) or steps >= max_steps * (2 if not tune and win["none"] < 0.5 else 1):
                    break

        if family == VIEW:                                 # screened on few games, chosen on many, like the families
            order = sorted(cands, key=lambda c: (c["screen"], c["steps"], -c["temp"]), reverse=True)
            finalists = order[:N_FINALISTS]
            last = max((c for c in cands if c["steps"] == steps), key=lambda c: c["screen"])
            finalists += [] if any(c is last for c in finalists) else [last]
            games = []
            for c in finalists:
                res = await evaluate(env, kept[c["steps"]][0].actor, False, {"none": 128, "mech1": 256, "open": 256}, CONFIRM_SEED0, c["temp"],
                                     protocol=None, active_budget=active_budget, t_nom=t_nom, clear=True)
                c["confirm"] = view_branches(res, level, env.H, int(env.ref["steps"]))
                games.append({"steps": c["steps"], "temp": c["temp"], "episodes": res})
            won_by = pick_view(finalists)
            best, best_win = min(won_by["confirm"].values()), dict(won_by["win"])
            pol, st_best = kept[won_by["steps"]]
            pol.metadata.update(run_meta(best_win, won_by["temp"], won_by["steps"]), confirm=won_by["confirm"], selection_rule=VIEW_RULE)
            pol.save_checkpoint(path, export_blob=False)
            torch.save(raw_state(st_best), path.with_suffix(".raw.pt"))
            path.with_suffix(".episodes.json.gz").write_bytes(gzip.compress(json.dumps(games, separators=(",", ":")).encode(), mtime=0))
            d = json.loads(path.with_suffix(".json").read_text())
            d.update(best=best, selection_win=best_win, selection_rule=VIEW_RULE, chosen=won_by, candidates=cands)
            path.with_suffix(".json").write_text(json.dumps(d, indent=1))
            log(json.dumps({"level": level, "family": family, "chosen": won_by}))
        if family in FAMILIES:
            finalists, games = pick_finalists(cands, level), []
            for c in finalists:
                res = await evaluate(env, kept[c["steps"]][0].actor, learner.comm, {m: CONFIRM_N[m] for m in selection_scenarios(level)},
                                     CONFIRM_SEED0, c["temp"], protocol=protocol, active_budget=active_budget, t_nom=t_nom)
                c["confirm"] = {m: float(np.mean([e["active_win" if m == "mech1" else "win"] for e in r])) for m, r in res.items()}
                if learner.comm:
                    c["messages"] = {m: message_stats(r) for m, r in res.items()}
                games.append({"steps": c["steps"], "temp": c["temp"], "episodes": res})
            won_by = pick_winner(finalists, level)
            best, best_win = family_selection_score(won_by["confirm"], level), won_by["confirm"]
            pol, st_best = kept[won_by["steps"]]
            pol.metadata.update(run_meta(best_win, won_by["temp"], won_by["steps"]), selection_rule=SELECTION_RULE, trained_steps=steps)
            pol.save_checkpoint(path, export_blob=False)
            torch.save(raw_state(st_best), path.with_suffix(".raw.pt"))
            # Every game of the confirmation stage, so that the choice can be checked without the weights
            path.with_suffix(".episodes.json.gz").write_bytes(gzip.compress(json.dumps(games, separators=(",", ":")).encode(), mtime=0))
            js = json.loads(path.with_suffix(".json").read_text())
            js.update(best=best, selection_win=best_win, selection={
                "rule": SELECTION_RULE, "scenarios": list(selection_scenarios(level)), "screen_seed0": EVAL_SEED0, "screen_n": SCREEN_N,
                "confirm_seed0": CONFIRM_SEED0, "confirm_n": CONFIRM_N, "nominal_floor": NOMINAL_FLOOR, "screen_floor": SCREEN_FLOOR,
                "steps": won_by["steps"], "temperature": won_by["temp"], "candidates": cands,
            })
            path.with_suffix(".json").write_text(json.dumps(js, indent=1))
            log(json.dumps({"level": level, "family": family, "chosen": {k: won_by[k] for k in ("steps", "temp", "win", "confirm")}}))

        # After view finishes, calibrate frozen active_budget B_L from best view checkpoint and persist into .pt, .raw.pt, AND .json!
        if family == VIEW and path.exists():
            best_pol = tt.TeacherPolicy.from_checkpoint(path, device="cpu")
            cal = await calibrate_active_budget(env, best_pol.actor, temperature=float(best_pol.metadata.get("temperature", 0.0)))
            best_pol.save_checkpoint(path, export_blob=False, extra_meta={
                "active_budget": cal["active_budget"],
                "t_nom": cal["t_nom_view"],
                "t_nom_view": cal["t_nom_view"],
                "budget_delta": cal["budget_delta"],
                "budget_calibration": cal,
            })
            raw_p = path.with_suffix(".raw.pt")
            if raw_p.exists():
                raw_st = torch.load(raw_p, map_location="cpu", weights_only=False)
                raw_st.update(
                    active_budget=cal["active_budget"],
                    t_nom=cal["t_nom_view"],
                    t_nom_view=cal["t_nom_view"],
                    budget_calibration=cal,
                )
                torch.save(raw_st, raw_p)
            json_p = path.with_suffix(".json")
            if json_p.exists():
                j_data = json.loads(json_p.read_text())
                j_data.update(
                    active_budget=cal["active_budget"],
                    t_nom=cal["t_nom_view"],
                    t_nom_view=cal["t_nom_view"],
                    budget_delta=cal["budget_delta"],
                    budget_calibration=cal,
                )
                json_p.write_text(json.dumps(j_data, indent=1))
            active_budget, t_nom, t_nom_view = int(cal["active_budget"]), float(cal["t_nom_view"]), float(cal["t_nom_view"])

    return {
        "level": level,
        "family": family,
        "best": best,
        "steps": steps,
        "win": max(hist, key=lambda h: sum(h["win"].values()))["win"],
        "direct": direct,
        "active_budget": int(active_budget),
        "t_nom": float(t_nom),
        "t_nom_view": float(t_nom_view),
    }


async def train_view(level: int, family: str, out: Path, *, target: float = 0.93, **kw) -> dict:
    """Train clear-view `view` policy with fixed theta=B Shaping & self-generated theta=B backplay."""
    return await train(level, family, out, direct=True, target=target, **kw)


async def train_view_seeds(level: int, family: str, out: Path, *, seed: int = 0, **kw) -> dict:
    """`view` with each of VIEW_SEEDS, then the one whose weakest branch is best, on the same confirmation games.

    `view` is a teacher and a measure of solvability, not a side of the comparison; each family has one seed. The runs are kept
    under view_seeds/, a finished one is not repeated, and the record of the chosen one lists the results of all.
    """
    del seed
    runs, name = [], f"level_{level:02d}"
    for s in VIEW_SEEDS:
        done = out / "view_seeds" / f"s{s}" / family / f"{name}.done"
        res = json.loads(done.read_text()) if done.exists() else await train_view(level, family, done.parents[1], seed=s, **kw)
        done.write_text(json.dumps(res))
        d = json.loads(done.with_suffix(".json").read_text())
        runs.append({"seed": s, **d["chosen"], "budget_calibration": d["budget_calibration"], "candidates": d["candidates"], "result": res})
    best = pick_view(runs)
    src, dst = out / "view_seeds" / f"s{best['seed']}" / family, out / family
    dst.mkdir(parents=True, exist_ok=True)
    for ext in (".pt", ".raw.pt", ".last.pt", ".episodes.json.gz", ".json"):
        shutil.copy(src / f"{name}{ext}", dst / f"{name}{ext}")
    d = json.loads((dst / f"{name}.json").read_text())
    d.update(chosen_seed=best["seed"], seeds=[{k: v for k, v in r.items() if k != "result"} for r in runs])
    (dst / f"{name}.json").write_text(json.dumps(d, indent=1))
    kw["log"](json.dumps({"level": level, "family": family, "chosen_seed": best["seed"], "confirm": {r["seed"]: r["confirm"] for r in runs}}))
    return best["result"]


def queue(jobs: list[tuple[int, str]], n: int, args: argparse.Namespace) -> int:
    raw = lambda j: args.out / j[1] / f"level_{j[0]:02d}.raw.pt"  # noqa: E731
    done = lambda j: (args.out / j[1] / f"level_{j[0]:02d}.done").exists()  # noqa: E731
    running: list[tuple[subprocess.Popen, tuple]] = []
    failed: list[tuple] = []
    todo = [j for j in jobs if not done(j)]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)

    def base(j: tuple) -> tuple | None:
        return (j[0], VIEW) if j[1] in FAMILIES else (j[0], SKILL) if j[1] == VIEW else (FIRST_LEVEL, SKILL) if j[0] != FIRST_LEVEL else None

    while todo or running:
        ready = [j for j in todo if base(j) is None or done(base(j))]
        while ready and len(running) < n:
            lv, fam = j = ready.pop(0)
            todo.remove(j)
            logf = args.out / fam / f"level_{lv:02d}.log"
            logf.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, __file__, "--level", str(lv), "--family", fam, "--out", str(args.out),
                "--steps", str(args.steps), "--tune-steps", str(args.tune_steps), "--view-steps", str(args.view_steps),
                "--seed", str(args.seed), "--batch", str(args.batch),
                "--msg-cost", str(args.msg_cost), "--beta-coma", str(args.beta_coma),
                "--alpha-listen", str(args.alpha_listen), "--alpha-sig", str(args.alpha_sig),
                "--rounds", str(args.rounds), "--distill-batch", str(args.distill_batch), "--mix", *map(str, args.mix),
                *(["--mask-ease", str(args.mask_ease)] if args.mask_ease and fam in FAMILIES else []),
                *(["--masked-to-end", str(args.masked_to_end)] if args.masked_to_end and fam in FAMILIES else []),
                *(["--b-practice", str(args.b_practice)] if args.b_practice and fam in FAMILIES and is_mech2_spatial_conflict(lv) else []),
            ]
            if fam == SKILL and raw(j).exists():
                cmd += ["--init", str(raw(j))]
            else:
                cmd += ["--init", str(raw(base(j)))] if base(j) else []
            running.append((subprocess.Popen(cmd, stdout=logf.open("w"), stderr=subprocess.STDOUT), j))
        if not running:
            print("cannot start, what they build on is missing:", todo, flush=True)
            failed += todo
            break
        time.sleep(2)
        for p, j in list(running):
            if p.poll() is not None:
                running.remove((p, j))
                if p.returncode:
                    failed.append(j)
                last = (args.out / j[1] / f"level_{j[0]:02d}.log").read_text().strip().splitlines()[-1:]
                print(j, "exit", p.returncode, last, flush=True)
    print("failed:", failed, flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int)
    ap.add_argument("--family", choices=(SKILL, VIEW, *FAMILIES), default=SKILL)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS))
    ap.add_argument("--families", nargs="*", choices=FAMILIES, default=list(FAMILIES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "stage05_v3")
    ap.add_argument("--steps", type=float, default=3e6, help="decision-step budget for skill")
    ap.add_argument("--tune-steps", type=float, default=8e5, help="decision-step budget for each family")
    ap.add_argument("--view-steps", type=float, default=8e5, help="decision-step budget for clear-view policy")
    ap.add_argument("--batch", type=int, default=4000, help="decision steps per PPO update")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-backplay", action="store_true")
    ap.add_argument("--rounds", type=int, default=DISTILL_ROUNDS, help="causal DAgger distillation rounds before RL")
    ap.add_argument("--distill-batch", type=int, default=DISTILL_BATCH, help="decision steps per distillation round")
    ap.add_argument("--mix", type=float, nargs=3, default=[p for _, p in MIX], metavar=("NONE", "MECH1", "MECH2"),
                    help="shares of the scenarios in distillation and training of the families")
    ap.add_argument("--b-practice", type=Path, metavar="DIR",
                    help="families: half of the starts on the way lie in games with theta=B, from DIR/level_XX.json (tools/b_practice.py); default: none")
    ap.add_argument("--masked-to-end", type=float, metavar="SHARE",
                    help="families: this share of the practice pieces under the mask of mechanism II goes on to the end of the route, instead of 0.2")
    ap.add_argument("--mask-ease", type=float, metavar="SHARE",
                    help="families: masks begin easy (the whole level seen, nothing hidden) and are the full ones after this share of the steps; default: always full")
    ap.add_argument("--msg-cost", type=float, default=DEFAULT_MSG_COST, help="sparse cost per emitted non-NONE message")
    ap.add_argument("--beta-coma", type=float, default=DEFAULT_BETA_COMA, help="weight on COMA counterfactual Delta V_comm")
    ap.add_argument("--alpha-listen", type=float, default=DEFAULT_ALPHA_LISTEN, help="initial annealed listener-sensitivity weight")
    ap.add_argument("--alpha-sig", type=float, default=DEFAULT_ALPHA_SIG, help="initial annealed positive-signaling weight")
    ap.add_argument("--init", type=Path, help="start from this .raw.pt checkpoint")
    a = ap.parse_args()
    if a.all:
        # Level by level, so that a finished level can be packed and pushed; FIRST_LEVEL's skill is what the other skills start from.
        order = sorted(a.levels, key=lambda lv: lv != FIRST_LEVEL)
        return queue(
            [(lv, f) for lv in order for f in (SKILL, VIEW, *a.families)],
            a.jobs,
            a,
        )
    budget = {SKILL: a.steps, VIEW: a.view_steps}.get(a.family, a.tune_steps)
    res = asyncio.run((train_view_seeds if a.family == VIEW else train)(
        a.level,
        a.family,
        a.out,
        max_steps=budget,
        seed=a.seed,
        batch=a.batch,
        backplay=not a.no_backplay,
        init=a.init,
        rounds=a.rounds,
        distill_batch=a.distill_batch,
        mix=tuple((m, p) for (m, _), p in zip(MIX, a.mix)),
        b_practice=a.b_practice and a.b_practice / f"level_{a.level:02d}.json",
        **({"mask_ease": a.mask_ease, "masked_to_end": a.masked_to_end} if a.family in FAMILIES else {}),
        msg_cost=a.msg_cost,
        beta_coma=a.beta_coma,
        alpha_listen=a.alpha_listen,
        alpha_sig=a.alpha_sig,
        log=lambda s: print(s, flush=True),
    ))
    (a.out / a.family / f"level_{a.level:02d}.done").write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
