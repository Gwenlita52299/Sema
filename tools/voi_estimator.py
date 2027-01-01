"""SEMA v3.1 Multi-Step Paired CRN VoI Estimator (Stage 2.5 Offline Calibration Gate & Stage 3 Online).

Implements docs/ARCHITECTURE_V3.md Section 6.2:
  VoI_H(m_t^i) = (1/K) * sum_{k=1..K} (G_{tau_k, k}^deliver - G_{tau_k, k}^drop)
  G_{tau, k}^{(u)} = sum_{l=0}^{tau-1} gamma^l r_{t+1+l}^{(u, xi_k)} + gamma^tau V_phi(s_tilde_{t+1+tau}^{(u, xi_k)})
  tau_k = min(H, tau_event_k)

Two-stage admission:
  1. Stage 2.5 Offline Calibration Gate:
       - Runs paired Common Random Numbers (CRN) forks (K=4) across H in {8, 32, 64, "tau_event"}
         against full-episode Delta J_inf.
       - Optionally calibrates V_phi(s_tilde_t) on the real fork returns.
       - Fits the critic, selects H* and scores H* on three separate sets of episodes.
       - The verdict is sign accuracy >= 85% and Spearman rho >= 0.75 of H* on the scored episodes (point estimates; 95%
         intervals by resampling whole episodes are reported with them). Below 200 events with Delta J != 0 from 12
         training levels there is no verdict: neither passed nor failed.
  2. Stage 3 Online Low-Overhead Estimator (<25% extra rollout cost):
       - Short-circuits mech_validator-invalid, hallucinated, or duplicate (<10 steps) messages directly
         to `-c_false - lambda_tok * len(m)` with ZERO fork rollout.
       - For valid queue-changing messages (capped at M_fork <= 4 per episode), uses the main rollout
         as K=1 `deliver` branch (zero extra deliver cost) and forks ONLY 1 short `drop` branch of length
         `tau = min(H*, tau_event)` from `snap_{t+1}` with shared seed `xi_1`, using Critic queue-delta
         `Delta V_phi(s_tilde_{t+1}) = V_phi(s_tilde_{t+1}^deliver) - V_phi(s_tilde_{t+1}^drop)` as a
         variance-reducing control variate.
"""

from __future__ import annotations

import math
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import critic_ccg as ccg_critic  # noqa: E402
import mech_validator as mv  # noqa: E402

CALIBRATION_HORIZONS: tuple[int | str, ...] = (8, 32, 64, "tau_event")
DELTA_J_EPS = 1e-9                          # smaller differences of two returns are rounding
VERDICTS = {"passed": "通过", "failed": "未通过", "insufficient": "样本不足，未判定"}


# ------------------------------------------------------------------ config & branch records

@dataclass
class VoIConfig:
    gamma: float = 0.99
    horizons: tuple[int | str, ...] = CALIBRATION_HORIZONS
    calibration_k: int = 4
    sign_acc_threshold: float = 0.85
    spearman_threshold: float = 0.75
    min_effect_events: int = 200            # scored events with Delta J != 0 below which the gate gives no verdict
    min_effect_levels: int = 12             # training levels these must come from
    bootstrap_resamples: int = 2000         # for the 95% intervals
    h_star: int = 32
    max_forks_per_episode: int = 4          # M_fork <= 4
    duplicate_window_steps: int = 10        # <10 steps duplicate short-circuit
    c_false: float = 1.0
    lambda_tok: float = 0.01
    cv_shrink: float = 0.5                  # control variate weight in [0, 1] blending TD residual with Delta V_phi
    enforce_rollout_budget: bool = False    # use the critic instead of a fork that would go over it
    max_extra_rollout_ratio: float = 0.25   # <25% extra rollout budget redline

    def __post_init__(self) -> None:
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if self.max_forks_per_episode < 0:
            raise ValueError("max_forks_per_episode must be >= 0")
        if not (0.0 <= self.cv_shrink <= 1.0):
            raise ValueError(f"cv_shrink must be in [0, 1], got {self.cv_shrink}")


@dataclass
class BranchRollout:
    """One deliver or drop trajectory suffix starting from `snap_{t+1}` under CRN seed `seed`."""
    seed: int
    rewards: list[float]                    # per-step team rewards r_{t+1}, ..., r_{t+L}
    values: list[float]                     # critic V_phi(s_tilde_{t+1+l}) after each step l (len == len(rewards))
    dones: list[bool]                       # terminal flags after each step l
    tau_event: int | None = None            # optional precomputed event truncation step (1-indexed, <= len(rewards))
    steps_meta: list[dict[str, Any]] = field(default_factory=list)  # optional step states for event detection
    s_tilde_start: np.ndarray | None = None  # optional s_tilde_{t+1} (96,) for Delta V_phi / calibration
    s_tilde_steps: list[np.ndarray] | None = None  # optional per-step s_tilde_{t+1+l} (96,) for post-calibration V_phi rescoring
    full_episode_return: float | None = None  # optional full-episode J_inf for Stage 2.5 calibration
    terminal_phi: float = 0.0               # raw Phi(s_T) if the branch really ended (DAGPBRS.team_reward "phi_end")
    terminal_potential: str = "zero"        # the setting `rewards` were computed with
    truncated: bool = False                 # played to the step limit: `full_episode_return` lacks what would have followed
    terminal_at_start: bool = False         # the episode had ended before the first step of the branch


def with_terminal_potential(branch: BranchRollout, setting: str, gamma: float = 0.99) -> BranchRollout:
    """The same branch, paid under the other `DAGPBRSConfig.terminal_potential`. Only a real end makes a difference."""
    if setting == branch.terminal_potential or not branch.rewards:
        return replace(branch, terminal_potential=setting)
    d = gamma * branch.terminal_phi * (-1.0 if setting == "zero" else 1.0)
    full = branch.full_episode_return
    return replace(branch, terminal_potential=setting, rewards=[*branch.rewards[:-1], branch.rewards[-1] + d],
                   full_episode_return=None if full is None else full + gamma ** (len(branch.rewards) - 1) * d)


@dataclass
class CalibrationEvent:
    """One offline Stage 2.5 message event with K paired CRN (deliver, drop) forks and ground-truth Delta J_inf."""
    event_id: str
    level: int
    sender: str
    emit_step: int
    msg_text: str
    deliver_branches: list[BranchRollout]
    drop_branches: list[BranchRollout]
    delta_j_inf: float                      # ground-truth full-episode return gain (J^deliver - J^drop)
    mech_completed_gain: bool = False       # whether linked mechanism/traversal succeeded due to message
    s_tilde_deliver: np.ndarray | None = None
    s_tilde_drop: np.ndarray | None = None
    weight: float = 1.0                     # messages of this kind in the episode for each one that was forked (voi_offline.choose_events)

    @property
    def kind(self) -> str:
        return self.msg_text.partition(" ")[0]


def bootstrapped_delta_j(ev: CalibrationEvent, gamma: float = 0.99) -> float:
    """Delta J_inf with the critic's `values` for what a branch cut off by the step limit did not play. A branch that really
    ended adds nothing. Unscored branches (`values` all 0) leave the observed difference as it is."""
    def tail(b: BranchRollout) -> float:
        return gamma ** len(b.rewards) * float(b.values[-1]) if b.truncated and b.values else 0.0

    pairs = list(zip(ev.deliver_branches, ev.drop_branches))
    return float(ev.delta_j_inf) + (sum(tail(a) - tail(b) for a, b in pairs) / len(pairs) if pairs else 0.0)


@dataclass
class HorizonMetrics:
    horizon: int | str
    sign_accuracy: float
    spearman_rho: float
    rmse: float
    mae: float
    mean_std_across_k: float
    mean_tau: float
    passes_gate: bool | None                # None: too few events to say
    sign_accuracy_ci95: tuple[float, float] | None = None      # None: fewer than two episodes
    spearman_rho_ci95: tuple[float, float] | None = None
    spearman_rho_effect_only: float = 0.0   # without the events with Delta J = 0


@dataclass
class OfflineCalibrationResult:
    passed: bool | None                     # None: no verdict
    selected_h_star: int | str
    sign_acc_threshold: float
    spearman_threshold: float
    per_horizon: dict[str, HorizonMetrics]
    n_events: int
    critic_calibrated: bool = False
    critic_metrics: dict[str, float] = field(default_factory=dict)
    status: str = "insufficient"            # key of VERDICTS
    n_effect_events: int = 0                # scored events with Delta J != 0
    n_zero_events: int = 0                  # scored events with Delta J = 0; they do not count for the sign accuracy
    n_effect_levels: int = 0
    min_effect_events: int = 200
    min_effect_levels: int = 12
    n_episodes: dict[str, int] = field(default_factory=dict)
    selection_per_horizon: dict[str, HorizonMetrics] = field(default_factory=dict)
    weighted: dict[str, Any] = field(default_factory=dict)     # `as_often_as_said` and `by_kind`: beside the verdict, not part of it

    def to_dict(self) -> dict[str, Any]:
        def table(rows: dict[str, HorizonMetrics]) -> dict[str, Any]:
            ci = lambda x: None if x is None else [round(v, 4) for v in x]  # noqa: E731
            return {
                k: {
                    "horizon": v.horizon,
                    "sign_accuracy": round(v.sign_accuracy, 4),
                    "sign_accuracy_ci95": ci(v.sign_accuracy_ci95),
                    "spearman_rho": round(v.spearman_rho, 4),
                    "spearman_rho_ci95": ci(v.spearman_rho_ci95),
                    "spearman_rho_effect_only": round(v.spearman_rho_effect_only, 4),
                    "rmse": round(v.rmse, 6),
                    "mae": round(v.mae, 6),
                    "mean_std_across_k": round(v.mean_std_across_k, 6),
                    "mean_tau": round(v.mean_tau, 2),
                    "passes_gate": v.passes_gate,
                }
                for k, v in rows.items()
            }

        return {
            "passed": self.passed,
            "status": self.status,
            "verdict": VERDICTS[self.status],
            "selected_h_star": self.selected_h_star,
            "sign_acc_threshold": self.sign_acc_threshold,
            "spearman_threshold": self.spearman_threshold,
            "n_events": self.n_events,
            "events_with_effect": self.n_effect_events,
            "events_without_effect": self.n_zero_events,
            "levels_with_effect": self.n_effect_levels,
            "min_events_with_effect": self.min_effect_events,
            "min_levels_with_effect": self.min_effect_levels,
            "episodes": dict(self.n_episodes),
            "critic_calibrated": self.critic_calibrated,
            "critic_metrics": dict(self.critic_metrics),
            "per_horizon": table(self.per_horizon),
            "selection_per_horizon": table(self.selection_per_horizon),
            **self.weighted,
        }


# ------------------------------------------------------------------ statistics & event truncation

def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact Spearman rank correlation coefficient with tie averaging (returns 0.0 for constant/short inputs)."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def sign_accuracy(preds: Sequence[float], targets: Sequence[float], *, eps: float = 1e-9) -> float:
    """Fraction of events where sign(pred) matches sign(target) (ignoring strictly zero targets)."""
    if len(preds) != len(targets):
        raise ValueError("preds and targets must have same length")
    valid = [(p, t) for p, t in zip(preds, targets) if abs(t) > eps]
    if not valid:
        return 1.0 if all(abs(p) <= eps for p in preds) else 0.0
    matches = sum(1 for p, t in valid if (p > eps and t > eps) or (p < -eps and t < -eps))
    return matches / float(len(valid))


def find_event_truncation_step(
    steps_meta: Sequence[dict[str, Any]],
    *,
    linked_group: str | None = None,
    initial_group_state: int | None = None,
    zone: dict[str, Any] | None = None,
    requester_role: str | None = None,
) -> int:
    """Compute `tau_event` (1-indexed step count >= 1) for early truncation when:
      1. linked mechanism group transitions, OR
      2. requester crosses the controlled zone, OR
      3. death, softlock, or episode win/terminal occurs.
    Returns `len(steps_meta)` if no early event occurs.
    """
    n = len(steps_meta)
    if n == 0:
        return 0
    g0 = initial_group_state
    for idx, st in enumerate(steps_meta):
        step_num = idx + 1
        # 3. Death / softlock / win / terminal
        if st.get("done") or st.get("died") or st.get("softlock") or st.get("win") or st.get("success"):
            return step_num
        dying = st.get("dying") or {}
        if dying.get("fb") or dying.get("wg"):
            return step_num
        # 1. Linked mechanism transition
        if linked_group is not None:
            mech = st.get("mechanisms") or st.get("mech") or {}
            gt = mv._group_state({"mechanisms": mech}, linked_group)
            if g0 is None:
                g0 = gt
            elif gt != g0:
                return step_num
        # 2. Partner / requester crosses controlled zone
        if zone is not None and requester_role is not None:
            p = mv._char_pos(st, requester_role)
            if p is not None:
                zx, zy = float(zone["x"]), float(zone["y"])
                side = zone.get("side_before", "left")
                if (
                    (side == "left" and p[0] >= zx + mv.CROSS_MARGIN_PX)
                    or (side == "right" and p[0] <= zx - mv.CROSS_MARGIN_PX)
                    or (side == "below" and p[1] <= zy - mv.CROSS_MARGIN_PX)
                    or (side == "above" and p[1] >= zy + mv.CROSS_MARGIN_PX)
                ):
                    return step_num
    return n


def discounted_return_with_bootstrap(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    *,
    tau: int,
    gamma: float = 0.99,
) -> float:
    """Compute truncated bootstrapped return:
      G_tau = sum_{l=0}^{tau-1} gamma^l r_l + (0 if terminal else gamma^tau V_phi(s_tilde_tau))
    """
    n = len(rewards)
    if n == 0 or tau <= 0:
        return float(values[0]) if values else 0.0
    eff_tau = min(int(tau), n)
    total = 0.0
    discount = 1.0
    ended = False
    for ell in range(eff_tau):
        total += discount * float(rewards[ell])
        discount *= gamma
        if ell < len(dones) and dones[ell]:
            ended = True
            break
    if not ended:
        v_boot = float(values[eff_tau - 1]) if values else 0.0
        total += discount * v_boot
    return total


def _resolve_tau(branch: BranchRollout, horizon: int | str) -> int:
    max_len = len(branch.rewards)
    if max_len == 0:
        return 0
    tau_ev = branch.tau_event if branch.tau_event is not None else max_len
    tau_ev = max(1, min(max_len, int(tau_ev)))
    if horizon == "tau_event":
        return tau_ev
    h_int = int(horizon)
    return max(1, min(h_int, tau_ev, max_len))


def compute_paired_crn_voi(
    deliver_branches: Sequence[BranchRollout],
    drop_branches: Sequence[BranchRollout],
    *,
    horizon: int | str = 32,
    gamma: float = 0.99,
    require_matching_seeds: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Compute multi-step paired Common Random Numbers (CRN) VoI:

      VoI_H(m_t^i) = (1/K) * sum_{k=1..K} (G_{tau_k, k}^deliver - G_{tau_k, k}^drop)
      with tau_k = min(H, tau_event_k).
    """
    if len(deliver_branches) != len(drop_branches):
        raise ValueError(
            f"deliver/drop branch count mismatch: {len(deliver_branches)} vs {len(drop_branches)}"
        )
    k_count = len(deliver_branches)
    if k_count == 0:
        return 0.0, {"k": 0, "diffs": [], "taus": [], "std": 0.0}

    diffs: list[float] = []
    taus: list[int] = []
    for k, (deliv, drop) in enumerate(zip(deliver_branches, drop_branches)):
        if require_matching_seeds and deliv.seed != drop.seed:
            raise ValueError(f"CRN seed mismatch at pair {k}: deliver={deliv.seed} vs drop={drop.seed}")
        tau_deliv = _resolve_tau(deliv, horizon)
        tau_drop = _resolve_tau(drop, horizon)
        # Paired truncation at min(H, tau_event_k) using earliest event across the matched pair
        tau_k = min(tau_deliv, tau_drop) if (tau_deliv > 0 and tau_drop > 0) else max(tau_deliv, tau_drop)
        g_deliv = discounted_return_with_bootstrap(deliv.rewards, deliv.values, deliv.dones, tau=tau_k, gamma=gamma)
        g_drop = discounted_return_with_bootstrap(drop.rewards, drop.values, drop.dones, tau=tau_k, gamma=gamma)
        diffs.append(g_deliv - g_drop)
        taus.append(tau_k)

    mean_voi = sum(diffs) / float(k_count)
    std_voi = statistics.pstdev(diffs) if k_count > 1 else 0.0
    return mean_voi, {
        "k": k_count,
        "diffs": diffs,
        "taus": taus,
        "mean_tau": sum(taus) / float(k_count),
        "std": std_voi,
    }


# ------------------------------------------------------------------ Stage 2.5 Offline Calibration Gate

def _rescore_branch_with_critic(
    branch: BranchRollout,
    critic: ccg_critic.CCGPrivilegedCritic,
) -> BranchRollout:
    """Re-score `branch.values` using calibrated `critic.value(s_tilde_steps)` when `s_tilde_steps` is present."""
    if not branch.s_tilde_steps:
        return branch
    dev = next(critic.parameters()).device
    arr = np.stack([np.asarray(s, dtype=np.float32) for s in branch.s_tilde_steps], axis=0)
    with torch.no_grad():
        new_vals = critic.value(torch.from_numpy(arr).to(device=dev, dtype=torch.float32)).detach().cpu().tolist()
    return replace(branch, values=[float(v) for v in new_vals])


CUT_OFF_ROUNDS = 3                          # fits of the offline critic when branches were cut off by the step limit


def _fit_critic_once(events: Sequence[CalibrationEvent], critic: ccg_critic.CCGPrivilegedCritic, c: VoIConfig, steps: int,
                     lr: float, *, bootstrap: bool) -> dict[str, float] | None:
    """One fit to the returns of all branches; `bootstrap`: the branches' `values` continue those that were cut off."""
    deliv_states, drop_states, delta_targets = [], [], []
    step_states: list[np.ndarray] = []
    step_returns: list[float] = []
    for ev in events:
        sd, sp = ev.s_tilde_deliver, ev.s_tilde_drop
        if sd is None and ev.deliver_branches and ev.deliver_branches[0].s_tilde_start is not None:
            sd = ev.deliver_branches[0].s_tilde_start
        if sp is None and ev.drop_branches and ev.drop_branches[0].s_tilde_start is not None:
            sp = ev.drop_branches[0].s_tilde_start
        if sd is not None and sp is not None:
            deliv_states.append(sd)
            drop_states.append(sp)
            delta_targets.append(bootstrapped_delta_j(ev, c.gamma) if bootstrap else float(ev.delta_j_inf))

        # Per-step MC return targets from branches that carry s_tilde_steps
        for branch in (*ev.deliver_branches, *ev.drop_branches):
            if branch.s_tilde_steps and len(branch.s_tilde_steps) == len(branch.rewards):
                n_b = len(branch.rewards)
                g_rem = float(branch.values[-1]) if bootstrap and branch.truncated else 0.0
                mc_after = [0.0] * n_b
                for idx in range(n_b - 1, -1, -1):
                    mc_after[idx] = g_rem
                    g_rem = float(branch.rewards[idx]) + (0.0 if branch.dones[idx] else c.gamma * g_rem)
                step_states += [np.asarray(s, dtype=np.float32) for s in branch.s_tilde_steps]
                step_returns += mc_after

    if not (deliv_states or step_states):
        return None
    dev = next(critic.parameters()).device
    cf_batch = None
    if deliv_states:
        cf_batch = ccg_critic.CounterfactualReturnBatch(
            s_tilde_deliver=torch.from_numpy(np.stack(deliv_states, axis=0)).to(dev, dtype=torch.float32),
            s_tilde_drop=torch.from_numpy(np.stack(drop_states, axis=0)).to(dev, dtype=torch.float32),
            delta_return_target=torch.tensor(delta_targets, dtype=torch.float32, device=dev))
    if step_states:
        v_s = torch.from_numpy(np.stack(step_states, axis=0)).to(dev, dtype=torch.float32)
        v_r = torch.tensor(step_returns, dtype=torch.float32, device=dev)
        v_coef = 1.0
    else:
        v_s = cf_batch.s_tilde_deliver  # type: ignore[union-attr]
        v_r = cf_batch.delta_return_target  # type: ignore[union-attr]
        v_coef = 0.1
    zeros_a = torch.zeros(v_s.shape[0], dtype=torch.long, device=dev)
    return ccg_critic.calibrate_critic_offline(
        critic, v_s, zeros_a, zeros_a, v_r, cf_batch=cf_batch, steps=steps, lr=lr,
        cfg=ccg_critic.CriticLossConfig(value_coef=v_coef, q_coef=0.05, cf_calib_coef=2.0))


def episode_of(ev: CalibrationEvent) -> str:
    """Event ids are <episode>/<step>/<role>."""
    return ev.event_id.split("/")[0]


def _check_separate(sets: dict[str, set[str]]) -> None:
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = sorted(sets[a] & sets[b])
            if both:
                raise ValueError(f"episodes used both to {a} and to {b}: {both[:5]}{' ...' if len(both) > 5 else ''}")


def fit_offline_critic(events: Sequence[CalibrationEvent], critic: ccg_critic.CCGPrivilegedCritic, c: VoIConfig, steps: int,
                       lr: float = 1e-3) -> dict[str, float]:
    """Fit V_phi to the returns of all branches of `events`. A branch cut off by the step limit is continued with the critic
    itself, in rounds: fit, take V of the last state into the targets, fit again. The critic remembers the episodes."""
    scored, metrics = list(events), {}
    cut = sum(x.truncated for ev in events for x in (*ev.deliver_branches, *ev.drop_branches))
    for rnd in range(CUT_OFF_ROUNDS if cut else 1):
        fit = _fit_critic_once(scored, critic, c, steps, lr, bootstrap=rnd > 0)
        if fit is None:
            break
        metrics = {**fit, "critic_loss_initial": metrics.get("critic_loss_initial", fit["critic_loss_initial"]),
                   "truncated_branches": float(cut)}
        critic.fitted_episodes = getattr(critic, "fitted_episodes", frozenset()) | {episode_of(ev) for ev in events}
        scored = rescore_events(events, critic)
    return metrics


def rescore_events(events: Sequence[CalibrationEvent], critic: ccg_critic.CCGPrivilegedCritic) -> list[CalibrationEvent]:
    """The events with the bootstrap `values` of all branches that carry `s_tilde_steps` taken from `critic`."""
    critic.eval()
    return [replace(ev, deliver_branches=[_rescore_branch_with_critic(x, critic) for x in ev.deliver_branches],
                    drop_branches=[_rescore_branch_with_critic(x, critic) for x in ev.drop_branches]) for ev in events]


def _ranks(x: np.ndarray) -> np.ndarray:
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2.0)[inv]


def cluster_bootstrap_ci(preds: Sequence[float], targets: Sequence[float], effect: Sequence[bool], clusters: Sequence[str], *,
                         resamples: int, seed: int = 0) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """95% percentile intervals of (sign accuracy, Spearman rho), drawing whole clusters (episodes) with replacement:
    the messages of one episode share its trajectory and are not independent. None with fewer than two clusters."""
    names = sorted(set(clusters))
    if len(names) < 2 or resamples < 1:
        return None, None
    p, t, eff = np.asarray(preds, float), np.asarray(targets, float), np.asarray(effect, bool)
    right = ((p > DELTA_J_EPS) & (t > DELTA_J_EPS)) | ((p < -DELTA_J_EPS) & (t < -DELTA_J_EPS))
    member = np.asarray(clusters)
    rows = [np.flatnonzero(member == n) for n in names]
    rng = np.random.default_rng(seed)
    acc, rho = [], []
    for _ in range(resamples):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        if eff[i].any():
            acc.append(right[i][eff[i]].mean())
        a, b = _ranks(p[i]), _ranks(t[i])
        a, b = a - a.mean(), b - b.mean()
        d = math.sqrt(float(a @ a) * float(b @ b))
        if d > 1e-12:
            rho.append(float(a @ b) / d)

    def ci(x: list[float]) -> tuple[float, float] | None:
        return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x else None

    return ci(acc), ci(rho)


def _has_effect(ev: CalibrationEvent) -> bool:
    """Did the message change the observed return? What the critic adds behind the step limit does not count."""
    return abs(ev.delta_j_inf) > DELTA_J_EPS


def _score_horizons(events: Sequence[CalibrationEvent], c: VoIConfig, *, intervals: bool) -> dict[str, HorizonMetrics]:
    targets = [bootstrapped_delta_j(ev, c.gamma) for ev in events]
    effect = [_has_effect(ev) for ev in events]
    out: dict[str, HorizonMetrics] = {}
    for h in c.horizons if events else ():
        voi = [compute_paired_crn_voi(ev.deliver_branches, ev.drop_branches, horizon=h, gamma=c.gamma) for ev in events]
        preds = [v for v, _ in voi]
        eff_p, eff_t = [p for p, e in zip(preds, effect) if e], [t for t, e in zip(targets, effect) if e]
        s_acc = sign_accuracy(eff_p, eff_t)
        rho = spearman_rank_corr(preds, targets)
        errs = [p - t for p, t in zip(preds, targets)]
        acc_ci, rho_ci = cluster_bootstrap_ci(preds, targets, effect, [episode_of(ev) for ev in events],
                                              resamples=c.bootstrap_resamples) if intervals else (None, None)
        out[str(h)] = HorizonMetrics(
            horizon=h,
            sign_accuracy=s_acc,
            spearman_rho=rho,
            rmse=math.sqrt(sum(e * e for e in errs) / len(errs)),
            mae=sum(abs(e) for e in errs) / len(errs),
            mean_std_across_k=sum(float(i["std"]) for _, i in voi) / len(voi),
            mean_tau=sum(float(i["mean_tau"]) for _, i in voi) / len(voi),
            passes_gate=(s_acc >= c.sign_acc_threshold) and (rho >= c.spearman_threshold),
            sign_accuracy_ci95=acc_ci,
            spearman_rho_ci95=rho_ci,
            spearman_rho_effect_only=spearman_rank_corr(eff_p, eff_t),
        )
    return out


def _weighted_spearman(p: Sequence[float], t: Sequence[float], w: Sequence[float]) -> float:
    """Spearman's rho as if event i were there w[i] times."""
    wt = np.asarray(w, float)

    def ranks(x: Sequence[float]) -> np.ndarray:
        _, inv = np.unique(np.asarray(x, float), return_inverse=True)
        n = np.bincount(inv, weights=wt)
        return (np.cumsum(n) - n / 2.0)[inv]

    a, b = ranks(p), ranks(t)
    a, b = a - np.average(a, weights=wt), b - np.average(b, weights=wt)
    d = math.sqrt(float((wt * a) @ a) * float((wt * b) @ b))
    return float((wt * a) @ b) / d if d > 1e-12 else 0.0


def weighted_results(events: Sequence[CalibrationEvent], c: VoIConfig, h_star: int | str) -> dict[str, Any]:
    """The same scores with every event counted as often as its kind was said (each episode forks some of each kind, so rare kinds are
    over-represented), and one line per kind. REPORT always has a line."""
    if not events:
        return {}
    targets, w = [bootstrapped_delta_j(ev, c.gamma) for ev in events], np.asarray([ev.weight for ev in events], float)
    effect = np.asarray([_has_effect(ev) for ev in events])
    preds = {h: [compute_paired_crn_voi(ev.deliver_branches, ev.drop_branches, horizon=h, gamma=c.gamma)[0] for ev in events] for h in c.horizons}
    right = {h: np.asarray([sign_accuracy([p], [t]) for p, t in zip(ps, targets)]) for h, ps in preds.items()}

    def share(h: Any, i: np.ndarray) -> float | None:      # None: no such message changed anything
        return round(float(np.average(right[h][i], weights=w[i])), 4) if i.any() else None

    kinds = np.asarray([ev.kind for ev in events])
    return {
        "as_often_as_said": {str(h): {"sign_accuracy": share(h, effect), "spearman_rho": round(_weighted_spearman(preds[h], targets, w), 4)} for h in c.horizons},
        "by_kind": {k: {"said": round(float(w[kinds == k].sum()), 2), "forked": int((kinds == k).sum()), "with_effect": int((effect & (kinds == k)).sum()),
                        "mean_delta_j": round(float(np.average(np.asarray(targets)[kinds == k], weights=w[kinds == k])), 4) if (kinds == k).any() else None,
                        "mean_voi_h_star": round(float(np.average(np.asarray(preds[h_star])[kinds == k], weights=w[kinds == k])), 4) if (kinds == k).any() else None,
                        "sign_accuracy_h_star": share(h_star, effect & (kinds == k))} for k in sorted({*kinds, "REPORT"})},
    }


def select_h_star(per_horizon: dict[str, HorizonMetrics]) -> int | str:
    """Lowest RMSE among the horizons over the thresholds (ties: shorter), else the best composite score."""
    passing = [m for m in per_horizon.values() if m.passes_gate]
    if passing:
        return min(passing, key=lambda m: (round(m.rmse, 6), m.mean_tau)).horizon
    return max(per_horizon.values(), key=lambda m: (m.sign_accuracy + m.spearman_rho - 0.1 * m.rmse)).horizon


def run_offline_calibration_gate(
    events: Sequence[CalibrationEvent],
    *,
    fit_events: Sequence[CalibrationEvent] | None = None,
    select_events: Sequence[CalibrationEvent] | None = None,
    cfg: VoIConfig | None = None,
    critic: ccg_critic.CCGPrivilegedCritic | None = None,
    calibrate_critic_steps: int = 0,
    critic_lr: float = 1e-3,
) -> OfflineCalibrationResult:
    """Stage 2.5 Offline Calibration Gate. `events` give the verdict and nothing else.

      1. With `critic` and `calibrate_critic_steps`: fits V_phi(s_tilde) to `fit_events` (`fit_offline_critic`) and takes the
         bootstrap values of all other events from it.
      2. Selects H* among `cfg.horizons` on `select_events` (`select_h_star`). Not needed for a single horizon.
      3. Compares VoI_H with Delta J_inf on `events` for every horizon; H* has to reach sign accuracy >= 85% and
         Spearman rho >= 0.75 there. The other horizons are only reported.

    The three sets must not share an episode, and a critic must not have been fitted to an episode it is used on: both raise.
    With fewer than `cfg.min_effect_events` scored events with Delta J != 0, or from fewer than `cfg.min_effect_levels` training
    levels, the status is "insufficient" and `passed` is None: neither passed nor failed.
    """
    c = cfg or VoIConfig()
    score, select, fit = list(events), list(select_events or ()), list(fit_events or ())
    for lv in sorted({ev.level for ev in (*score, *select, *fit)}):
        cs.assert_not_holdout(lv, allow_holdout=False)
    calibrate = critic is not None and calibrate_critic_steps > 0
    if calibrate and not fit:
        raise ValueError("fitting the critic needs its own episodes: pass fit_events")
    if fit and not calibrate:
        raise ValueError("fit_events without a critic to fit")
    if score and len(c.horizons) > 1 and not select:
        raise ValueError("selecting H* needs its own episodes: pass select_events")
    sets = {"fit the critic": {episode_of(e) for e in fit}, "select H*": {episode_of(e) for e in select},
            "score": {episode_of(e) for e in score}}
    _check_separate(sets)
    if critic is not None:
        _check_separate({"fit this critic earlier": set(getattr(critic, "fitted_episodes", ())),
                         "select or score with it": sets["select H*"] | sets["score"]})

    critic_metrics: dict[str, float] = {}
    if calibrate:
        critic_metrics = fit_offline_critic(fit, critic, c, calibrate_critic_steps, critic_lr)
        if critic_metrics:
            score, select = rescore_events(score, critic), rescore_events(select, critic)

    selection = _score_horizons(select, c, intervals=False)
    h_star = c.horizons[0] if len(c.horizons) == 1 else select_h_star(selection) if selection else c.h_star
    per_horizon = _score_horizons(score, c, intervals=True)

    effect = [ev for ev in score if _has_effect(ev)]
    levels = {ev.level for ev in effect if ev.level in cs.TRAIN_LEVELS}
    if len(effect) < c.min_effect_events or len(levels) < c.min_effect_levels:
        status, passed = "insufficient", None
        for m in (*per_horizon.values(), *selection.values()):
            m.passes_gate = None
    else:
        passed = bool(per_horizon[str(h_star)].passes_gate)
        status = "passed" if passed else "failed"

    return OfflineCalibrationResult(
        passed=passed,
        selected_h_star=h_star,
        sign_acc_threshold=c.sign_acc_threshold,
        spearman_threshold=c.spearman_threshold,
        per_horizon=per_horizon,
        n_events=len(score),
        critic_calibrated=bool(critic_metrics),
        critic_metrics=critic_metrics,
        status=status,
        n_effect_events=len(effect),
        n_zero_events=len(score) - len(effect),
        n_effect_levels=len(levels),
        min_effect_events=c.min_effect_events,
        min_effect_levels=c.min_effect_levels,
        n_episodes={"fit": len(sets["fit the critic"]), "select": len(sets["select H*"]), "score": len(sets["score"])},
        selection_per_horizon=selection,
        weighted=weighted_results(score, c, h_star),
    )


# ------------------------------------------------------------------ Stage 3 Online Low-Overhead Estimator

@dataclass
class OnlineVoIResult:
    voi: float
    a_comm: float
    invalid: bool
    short_circuited: bool
    reason: str
    fork_executed: bool
    fork_steps: int
    raw_voi: float = 0.0
    delta_v_cv: float = 0.0
    msg_tokens: int = 0


def _canonical_header_key(msg_text: str) -> str | None:
    parsed = mv.parse_msg_header(msg_text)
    if parsed is None:
        return None
    mtype = parsed["type"]
    if mtype == "REPORT":                                  # another state is another message
        return "REPORT:{}:{}@{},{}:{}".format(parsed["color"], parsed["obj"], *parsed["cell"], int(parsed["open"]))
    if mtype in ("NEED", "HOLD", "DO"):
        c, r = parsed["cell"]
        return f"{mtype}:{parsed['color']}:{parsed['obj']}@{c},{r}"
    return f"{mtype}:#{parsed['ref']}"


def _queue_changed(queue_before: Sequence[Any] | None, queue_after: Sequence[Any] | None) -> bool:
    if queue_before is None or queue_after is None:
        return True
    return list(queue_before) != list(queue_after)


class OnlineVoIEstimator:
    """Stage 3 Online Low-Overhead VoI Estimator (<25% extra rollout cost).

    Per-episode workflow:
      1. Call `reset_episode()` at episode start.
      2. For each emitted message `m_t^i`:
         - Invalid / hallucinated (`mech_validator`) or duplicate (<10 steps) or non-queue-changing
           -> short-circuited immediately to `A_comm = -c_false - lambda_tok * len(m)` with ZERO forks.
         - Valid queue-changing message:
             - If `forks_used < M_fork` (<= 4):
               Uses main rollout suffix as K=1 `deliver` branch (0 extra steps), forks ONLY 1 short
               `drop` branch of length `tau = min(H*, tau_event)` from `snap_{t+1}` with shared seed `xi_1`,
               and applies Critic queue-delta `Delta V_phi(s_tilde_{t+1})` as a control variate.
             - If `forks_used >= M_fork`:
               Uses calibrated Critic queue-delta `Delta V_phi(s_tilde_{t+1})` with 0 fork steps.
      3. Call `record_main_steps(n)` to monitor `extra_rollout_overhead_ratio < 0.25`.
    """

    def __init__(
        self,
        cfg: VoIConfig | None = None,
        critic: ccg_critic.CCGPrivilegedCritic | None = None,
    ):
        self.cfg = cfg or VoIConfig()
        self.critic = critic
        self.forks_used: int = 0
        self._last_header_step: dict[tuple[str, str], int] = {}
        self.total_main_steps: int = 0
        self.total_fork_steps: int = 0
        self.short_circuit_count: int = 0
        self.fork_count: int = 0
        self.cap_fallback_count: int = 0

    COUNTERS = ("total_main_steps", "total_fork_steps", "fork_count", "short_circuit_count", "cap_fallback_count")

    def for_one_episode(self) -> "OnlineVoIEstimator":
        """An estimator with counters of its own, for episodes that are played at the same time. The share of extra steps then
        holds for every episode by itself, so it holds for the run, and no episode depends on which others are finished."""
        return OnlineVoIEstimator(self.cfg, self.critic)

    def add(self, other: "OnlineVoIEstimator") -> None:
        for k in self.COUNTERS:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def reset_episode(self) -> None:
        self.forks_used = 0
        self._last_header_step.clear()

    def record_main_steps(self, n_steps: int) -> None:
        self.total_main_steps += max(0, int(n_steps))

    @property
    def extra_rollout_overhead_ratio(self) -> float:
        return self.total_fork_steps / float(max(1, self.total_main_steps))

    def _check_immediate_validity(
        self,
        msg_text: str,
        sender: str,
        emit_step: int,
        steps: list[dict[str, Any]],
        sidecar: dict[str, Any],
        *,
        task_info: dict[str, Any] | None = None,
        conflict: Any = None,
        queue_before: Sequence[Any] | None = None,
        queue_after: Sequence[Any] | None = None,
    ) -> tuple[bool, str]:
        parsed = mv.parse_msg_header(msg_text)
        if parsed is None:
            return False, "malformed_header"

        hkey = _canonical_header_key(msg_text)
        if hkey is not None:
            prev_t = self._last_header_step.get((sender, hkey))
            if prev_t is not None and (emit_step - prev_t) < self.cfg.duplicate_window_steps:
                return False, "duplicate_within_window"

        mtype = parsed["type"]
        if mtype in ("NEED", "DO", "HOLD"):
            hits = mv._match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
            if not hits:
                return False, "hallucinated_target"
            if 0 <= emit_step < len(steps) and not mv.request_sites(
                    mtype, hits, mv._char_pos(steps[emit_step], sender), steps[emit_step], sidecar, conflict):
                return False, "sender_not_at_obstacle"
        else:
            # Lifecycle message (ACK / READY / DONE / RELEASE) or REPORT: validate immediately via mech_validator
            vres = mv.validate_message(
                msg_text, sender, emit_step, steps, sidecar, task_info=task_info, horizon=1,
                conflict=conflict if mtype == "REPORT" else None,
            )
            if not vres.valid:
                return False, vres.reason

        if mtype != "REPORT" and not _queue_changed(queue_before, queue_after):   # a REPORT opens no task: it changes what is known
            return False, "no_queue_change"

        if hkey is not None:
            self._last_header_step[(sender, hkey)] = emit_step
        return True, "ok"

    def _critic_delta_v(
        self,
        s_tilde_deliver: np.ndarray | torch.Tensor | None,
        s_tilde_drop: np.ndarray | torch.Tensor | None,
    ) -> float:
        if self.critic is None or s_tilde_deliver is None or s_tilde_drop is None:
            return 0.0
        dev = next(self.critic.parameters()).device
        sd = torch.as_tensor(s_tilde_deliver, dtype=torch.float32, device=dev)
        sp = torch.as_tensor(s_tilde_drop, dtype=torch.float32, device=dev)
        if sd.ndim == 1:
            sd = sd.unsqueeze(0)
        if sp.ndim == 1:
            sp = sp.unsqueeze(0)
        with torch.no_grad():
            dv = self.critic.queue_delta_v(sd, sp)
        return float(dv.squeeze().item())

    def estimate_online_voi(
        self,
        *,
        msg_text: str,
        msg_tokens: int,
        sender: str,
        emit_step: int,
        steps: list[dict[str, Any]],
        sidecar: dict[str, Any],
        main_deliver_branch: BranchRollout,
        fork_drop_fn: Callable[[int, int], BranchRollout],
        task_info: dict[str, Any] | None = None,
        conflict: Any = None,
        queue_before: Sequence[Any] | None = None,
        queue_after: Sequence[Any] | None = None,
        s_tilde_deliver: np.ndarray | torch.Tensor | None = None,
        s_tilde_drop: np.ndarray | torch.Tensor | None = None,
    ) -> OnlineVoIResult:
        """Estimate online Stage 3 VoI and communication advantage `A_comm(m_t^i)`:

          A_comm(m_t^i) = VoI_{H*}(m_t^i) - lambda_tok * len(m_t^i) - c_false * I[invalid]

        `fork_drop_fn(horizon_steps, seed)` is invoked ONLY when the message is valid, non-duplicate,
        queue-changing, and `self.forks_used < M_fork`.
        """
        tok_len = max(0, int(msg_tokens))
        is_valid, reason = self._check_immediate_validity(
            msg_text,
            sender,
            emit_step,
            steps,
            sidecar,
            task_info=task_info,
            conflict=conflict,
            queue_before=queue_before,
            queue_after=queue_after,
        )
        if not is_valid:
            self.short_circuit_count += 1
            a_comm = -self.cfg.c_false - self.cfg.lambda_tok * tok_len
            return OnlineVoIResult(
                voi=0.0,
                a_comm=a_comm,
                invalid=True,
                short_circuited=True,
                reason=reason,
                fork_executed=False,
                fork_steps=0,
                msg_tokens=tok_len,
            )

        delta_v = self._critic_delta_v(
            s_tilde_deliver if s_tilde_deliver is not None else main_deliver_branch.s_tilde_start,
            s_tilde_drop,
        )

        # Sent in the last step: nothing follows that a fork could compare. After a real end the message is worth nothing,
        # after a step limit only the critic can say.
        if not main_deliver_branch.rewards:
            v = delta_v if not main_deliver_branch.terminal_at_start else 0.0
            return OnlineVoIResult(voi=v, a_comm=v - self.cfg.lambda_tok * tok_len, invalid=False, short_circuited=False,
                                   reason="last_step", fork_executed=False, fork_steps=0, raw_voi=v, delta_v_cv=delta_v,
                                   msg_tokens=tok_len)

        # Enforce M_fork <= 4 cap per episode, and the share of extra steps over the whole run
        tau_budget = _resolve_tau(main_deliver_branch, self.cfg.h_star)
        over_budget = self.cfg.enforce_rollout_budget and (
            self.total_fork_steps + tau_budget > self.cfg.max_extra_rollout_ratio * self.total_main_steps)
        if over_budget or self.forks_used >= self.cfg.max_forks_per_episode:
            self.cap_fallback_count += 1
            a_comm = delta_v - self.cfg.lambda_tok * tok_len
            return OnlineVoIResult(
                voi=delta_v,
                a_comm=a_comm,
                invalid=False,
                short_circuited=False,
                reason="rollout_budget_critic_fallback" if over_budget else "fork_cap_critic_fallback",
                fork_executed=False,
                fork_steps=0,
                raw_voi=delta_v,
                delta_v_cv=delta_v,
                msg_tokens=tok_len,
            )

        # Single-sided drop fork: main rollout is K=1 deliver branch, fork ONLY 1 short drop branch
        drop_branch = fork_drop_fn(tau_budget, main_deliver_branch.seed)
        if drop_branch.seed != main_deliver_branch.seed:
            raise ValueError(
                f"Online CRN drop fork must share seed xi_1={main_deliver_branch.seed}, got {drop_branch.seed}"
            )

        self.forks_used += 1
        self.fork_count += 1
        fork_len = len(drop_branch.rewards)
        self.total_fork_steps += fork_len

        raw_voi, _ = compute_paired_crn_voi(
            [main_deliver_branch],
            [drop_branch],
            horizon=self.cfg.h_star,
            gamma=self.cfg.gamma,
        )

        # Control variate using Critic queue-delta Delta V_phi(s_tilde_{t+1})
        if self.critic is not None and (s_tilde_deliver is not None or main_deliver_branch.s_tilde_start is not None) and (
            s_tilde_drop is not None or drop_branch.s_tilde_start is not None
        ):
            if delta_v == 0.0 and drop_branch.s_tilde_start is not None:
                delta_v = self._critic_delta_v(
                    s_tilde_deliver if s_tilde_deliver is not None else main_deliver_branch.s_tilde_start,
                    drop_branch.s_tilde_start,
                )
            voi_est = delta_v + (1.0 - self.cfg.cv_shrink) * (raw_voi - delta_v)
        else:
            voi_est = raw_voi

        a_comm = voi_est - self.cfg.lambda_tok * tok_len
        return OnlineVoIResult(
            voi=voi_est,
            a_comm=a_comm,
            invalid=False,
            short_circuited=False,
            reason="ok_single_sided_drop_fork",
            fork_executed=True,
            fork_steps=fork_len,
            raw_voi=raw_voi,
            delta_v_cv=delta_v,
            msg_tokens=tok_len,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "total_main_steps": self.total_main_steps,
            "total_fork_steps": self.total_fork_steps,
            "extra_rollout_overhead_ratio": round(self.extra_rollout_overhead_ratio, 4),
            "within_25pct_budget": self.extra_rollout_overhead_ratio <= 0.25,
            "fork_count": self.fork_count,
            "short_circuit_count": self.short_circuit_count,
            "cap_fallback_count": self.cap_fallback_count,
        }


def compute_dag_pbrs_branch_rewards(
    dag_pbrs_obj: Any,
    dag_states: Sequence[Any],
    *,
    won_at_end: bool = False,
    died_at_end: bool = False,
) -> list[float]:
    """Compute per-step policy-invariant `DAG-PBRS` team rewards along a deliver/drop branch."""
    if len(dag_states) < 2:
        return []
    rewards: list[float] = []
    n_trans = len(dag_states) - 1
    for i in range(n_trans):
        is_last = i == n_trans - 1
        out = dag_pbrs_obj.team_reward(
            dag_states[i],
            dag_states[i + 1],
            won=(won_at_end and is_last),
            died=(died_at_end and is_last),
        )
        rewards.append(float(out["r_team"] if isinstance(out, dict) and "r_team" in out else out["reward"]))
    return rewards


# ------------------------------------------------------------------ Snapshot.js CRN Fork Bridge (Playwright)

class SnapshotCRNForkRunner:
    """Async bridge to Stage 0 `window.__semaSnapshot` + `window.__semaRng` for live paired CRN forks.

    Used during Stage 2.5 offline calibration (K=4 paired deliver/drop forks) and Stage 3 online
    single-sided `drop` forks from `snap_{t+1}`.
    """

    def __init__(self, page: Any):
        self.page = page

    async def save_snapshot(self, key: str) -> None:
        await self.page.evaluate("(k) => window.__semaSnapshot.save(k)", key)

    async def restore_snapshot(self, key: str, *, rng_seed: int | None = None) -> None:
        await self.page.evaluate(
            """({k, seed}) => {
                window.__semaSnapshot.load(k);
                if (seed !== null && seed !== undefined && window.__semaRng && window.__semaRng.setState) {
                    window.__semaRng.setState(seed);
                }
            }""",
            {"k": key, "seed": rng_seed},
        )

    async def drop_snapshot(self, key: str) -> None:
        await self.page.evaluate("(k) => window.__semaSnapshot.drop(k)", key)
