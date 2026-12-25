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
       - Evaluates sign accuracy (>= 85%) and Spearman rank correlation (rho >= 0.75), selects optimal H*,
         and emits a hard pass/fail gate verdict before allowing Stage 3 policy gradients. Fitting the critic, choosing
         H* and scoring take events of different episodes; with fewer than 200 scored events with Delta J != 0, or from
         fewer than 12 training levels, there is no verdict at all.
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


# ------------------------------------------------------------------ config & branch records

@dataclass
class VoIConfig:
    gamma: float = 0.99
    horizons: tuple[int | str, ...] = CALIBRATION_HORIZONS
    calibration_k: int = 4
    sign_acc_threshold: float = 0.85
    spearman_threshold: float = 0.75
    min_effect_events: int = 200            # scored events with Delta J != 0 without which there is no verdict
    min_levels: int = 12                    # training levels these come from
    bootstrap_samples: int = 2000           # resampled sets of episodes for the 95% intervals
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

    @property
    def episode(self) -> str:
        """The episode it was forked from: `event_id` is "<episode>/<step>/<role>"."""
        return self.event_id.split("/")[0]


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
    sign_accuracy_ci95: tuple[float, float] | None = None       # episodes resampled; None with fewer than two
    spearman_ci95: tuple[float, float] | None = None
    spearman_rho_effect: float = 0.0        # over the events with Delta J != 0 only; not part of the gate


@dataclass
class OfflineCalibrationResult:
    passed: bool | None                     # None: the sample is too small, neither passed nor failed
    selected_h_star: int | str
    sign_acc_threshold: float
    spearman_threshold: float
    per_horizon: dict[str, HorizonMetrics]
    n_events: int
    critic_calibrated: bool = False
    critic_metrics: dict[str, float] = field(default_factory=dict)
    n_zero_events: int = 0                  # Delta J = 0: count for the rank correlation, not for the sign accuracy
    levels: list[int] = field(default_factory=list)             # of the events with Delta J != 0
    episodes: dict[str, int] = field(default_factory=dict)      # how many each part had: fit, select, score
    shortfall: list[str] = field(default_factory=list)          # what is missing for a verdict

    @property
    def verdict(self) -> str:
        return {None: "样本不足，未判定", True: "通过", False: "未通过"}[self.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "shortfall": list(self.shortfall),
            "selected_h_star": self.selected_h_star,
            "sign_acc_threshold": self.sign_acc_threshold,
            "spearman_threshold": self.spearman_threshold,
            "n_events": self.n_events,
            "n_effect_events": self.n_events - self.n_zero_events,
            "n_zero_events": self.n_zero_events,
            "levels": list(self.levels),
            "episodes": dict(self.episodes),
            "critic_calibrated": self.critic_calibrated,
            "critic_metrics": dict(self.critic_metrics),
            "per_horizon": {
                k: {
                    "horizon": v.horizon,
                    "sign_accuracy": round(v.sign_accuracy, 4),
                    "sign_accuracy_ci95": v.sign_accuracy_ci95 and [round(x, 4) for x in v.sign_accuracy_ci95],
                    "spearman_rho": round(v.spearman_rho, 4),
                    "spearman_ci95": v.spearman_ci95 and [round(x, 4) for x in v.spearman_ci95],
                    "spearman_rho_effect": round(v.spearman_rho_effect, 4),
                    "rmse": round(v.rmse, 6),
                    "mae": round(v.mae, 6),
                    "mean_std_across_k": round(v.mean_std_across_k, 6),
                    "mean_tau": round(v.mean_tau, 2),
                    "passes_gate": v.passes_gate,
                }
                for k, v in self.per_horizon.items()
            },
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


def _spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    """`spearman_rank_corr` for the thousands of resamples."""
    def ranks(v: np.ndarray) -> np.ndarray:
        _, inv, n = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - 0.5 * (n - 1))[inv]

    if len(x) < 2:
        return 0.0
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(np.clip(rx @ ry / d, -1.0, 1.0)) if d > 1e-12 else 0.0


def cluster_bootstrap_ci(
    preds: Sequence[float], targets: Sequence[float], episodes: Sequence[str], *, samples: int = 2000, seed: int = 0, eps: float = 1e-9,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """95% percentile intervals of sign accuracy and Spearman rho. Whole episodes are drawn, not events: the messages of
    one episode share its scenario and its critic errors and are not independent."""
    names = sorted(set(episodes))
    if len(names) < 2 or samples < 1:
        return None, None
    p, t = np.asarray(preds, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    members = [np.flatnonzero([e == n for e in episodes]) for n in names]
    right = ((p > eps) & (t > eps)) | ((p < -eps) & (t < -eps))
    effect = np.abs(t) > eps
    rng = np.random.default_rng(seed)
    accs, rhos = [], []
    for _ in range(samples):
        idx = np.concatenate([members[k] for k in rng.integers(len(names), size=len(names))])
        n = int(effect[idx].sum())
        if n:
            accs.append(float((right & effect)[idx].sum()) / n)
        rhos.append(_spearman_np(p[idx], t[idx]))

    def ci(xs: list[float]) -> tuple[float, float] | None:
        return tuple(float(q) for q in np.percentile(xs, (2.5, 97.5))) if xs else None  # type: ignore[return-value]

    return ci(accs), ci(rhos)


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
            groups = mech.get("groups") or {}
            gt = int(groups.get(str(linked_group), groups.get(linked_group, 0)))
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


EFFECT_EPS = 1e-9                           # a Delta J below this is 0 (rounding of the sums)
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


def rescored(events: Sequence[CalibrationEvent], critic: ccg_critic.CCGPrivilegedCritic) -> list[CalibrationEvent]:
    """The events with the bootstrap `values` of all branches with `s_tilde_steps` taken from `critic`."""
    critic.eval()
    return [replace(ev, deliver_branches=[_rescore_branch_with_critic(x, critic) for x in ev.deliver_branches],
                    drop_branches=[_rescore_branch_with_critic(x, critic) for x in ev.drop_branches]) for ev in events]


def fit_offline_critic(events: Sequence[CalibrationEvent], critic: ccg_critic.CCGPrivilegedCritic, *, steps: int,
                       lr: float = 1e-3, cfg: VoIConfig | None = None) -> dict[str, float]:
    """Fit V_phi(s_tilde) on the paired returns (Delta J_inf) and, where `s_tilde_steps` is there, on the discounted return
    of every step. A branch cut off by the step limit is continued with the critic itself, in rounds: fit, take V of the
    last state into the targets, fit again. The critic remembers the episodes: the gate refuses to score it on them."""
    c = cfg or VoIConfig()
    metrics: dict[str, float] = {}
    evs = list(events)
    cut = sum(x.truncated for ev in evs for x in (*ev.deliver_branches, *ev.drop_branches))
    for rnd in range(CUT_OFF_ROUNDS if cut else 1):
        fit = _fit_critic_once(evs, critic, c, steps, lr, bootstrap=rnd > 0)
        if fit is None:
            break
        metrics = {**fit, "critic_loss_initial": metrics.get("critic_loss_initial", fit["critic_loss_initial"]),
                   "truncated_branches": float(cut)}
        evs = rescored(events, critic)
    if metrics:
        critic.fitted_on_episodes = frozenset(getattr(critic, "fitted_on_episodes", ())) | {ev.episode for ev in events}
    return metrics


def _score_horizons(events: Sequence[CalibrationEvent], c: VoIConfig, *, intervals: bool) -> dict[str, HorizonMetrics]:
    targets = [bootstrapped_delta_j(ev, c.gamma) for ev in events]
    out: dict[str, HorizonMetrics] = {}
    for h in c.horizons:
        got = [compute_paired_crn_voi(ev.deliver_branches, ev.drop_branches, horizon=h, gamma=c.gamma) for ev in events]
        preds, n = [v for v, _ in got], len(got)
        errs = [p - t for p, t in zip(preds, targets)]
        s_acc, rho = sign_accuracy(preds, targets), spearman_rank_corr(preds, targets)
        effect = [(p, t) for p, t in zip(preds, targets) if abs(t) > EFFECT_EPS]
        ci_acc, ci_rho = cluster_bootstrap_ci(preds, targets, [ev.episode for ev in events], samples=c.bootstrap_samples) \
            if intervals else (None, None)
        out[str(h)] = HorizonMetrics(
            horizon=h, sign_accuracy=s_acc, spearman_rho=rho,
            rmse=math.sqrt(sum(e * e for e in errs) / n), mae=sum(map(abs, errs)) / n,
            mean_std_across_k=sum(float(i["std"]) for _, i in got) / n, mean_tau=sum(float(i["mean_tau"]) for _, i in got) / n,
            passes_gate=s_acc >= c.sign_acc_threshold and rho >= c.spearman_threshold,
            sign_accuracy_ci95=ci_acc, spearman_ci95=ci_rho,
            spearman_rho_effect=spearman_rank_corr(*map(list, zip(*effect))) if effect else 0.0)
    return out


def run_offline_calibration_gate(
    events: Sequence[CalibrationEvent],
    *,
    select_events: Sequence[CalibrationEvent] | None = None,
    fit_events: Sequence[CalibrationEvent] | None = None,
    cfg: VoIConfig | None = None,
    critic: ccg_critic.CCGPrivilegedCritic | None = None,
    calibrate_critic_steps: int = 0,
    critic_lr: float = 1e-3,
) -> OfflineCalibrationResult:
    """Stage 2.5 Offline Calibration Gate. Three parts, no episode in two of them (`ValueError` otherwise):
      1. `fit_events`: `critic` is fitted to them if `calibrate_critic_steps` > 0 (`fit_offline_critic`). A critic given here
         also gives the bootstrap values of the other two parts.
      2. `select_events`: H* is chosen on them: lowest RMSE among the horizons that meet both thresholds, else the best
         composite score. Needed unless `cfg.horizons` has a single entry.
      3. `events`: the final score. The verdict is about H*: sign accuracy >= 85% and Spearman rho >= 0.75, as point
         estimates. The 95% intervals (episodes resampled) are reported and do not decide.
    With fewer than `cfg.min_effect_events` scored events with Delta J != 0, or from fewer than `cfg.min_levels` training
    levels, `passed` is None: neither passed nor failed.
    """
    c = cfg or VoIConfig()
    parts = {"fit": list(fit_events or ()), "select": list(select_events or ()), "score": list(events)}
    eps = {k: {ev.episode for ev in v} for k, v in parts.items()}
    fitted_before = set(getattr(critic, "fitted_on_episodes", ()) or ())
    for a, b, both in (("fit", "select", eps["fit"] & eps["select"]), ("fit", "score", eps["fit"] & eps["score"]),
                       ("select", "score", eps["select"] & eps["score"]),
                       ("the critic's earlier fit", "select/score", fitted_before & (eps["select"] | eps["score"]))):
        if both:
            raise ValueError(f"the same episodes in {a} and {b}: {sorted(both)[:5]}. Fitting the critic, choosing H* and "
                             "scoring need different episodes")
    unknown = {ev.level for v in parts.values() for ev in v} - set(cs.TRAIN_LEVELS)
    if unknown:
        raise ValueError(f"levels {sorted(unknown)} are not training levels")
    if calibrate_critic_steps > 0 and (critic is None or not parts["fit"]):
        raise ValueError("fitting the critic needs `critic` and `fit_events`, from other episodes than those scored")
    if parts["score"] and len(c.horizons) > 1 and not parts["select"]:
        raise ValueError("choosing H* among several horizons needs `select_events`, from other episodes than those scored")

    metrics = fit_offline_critic(parts["fit"], critic, steps=calibrate_critic_steps, lr=critic_lr, cfg=c) \
        if calibrate_critic_steps > 0 else {}
    if critic is not None and (metrics or fitted_before):
        parts = {k: rescored(v, critic) for k, v in parts.items()}

    h_star = c.horizons[0] if len(c.horizons) == 1 else c.h_star
    if len(c.horizons) > 1 and parts["select"]:
        chosen = _score_horizons(parts["select"], c, intervals=False).values()
        passing = [m for m in chosen if m.passes_gate]
        best = min(passing, key=lambda m: (round(m.rmse, 6), m.mean_tau)) if passing else \
            max(chosen, key=lambda m: m.sign_accuracy + m.spearman_rho - 0.1 * m.rmse)
        h_star = best.horizon

    per_horizon = _score_horizons(parts["score"], c, intervals=True) if parts["score"] else {}
    effect = [ev for ev in parts["score"] if abs(bootstrapped_delta_j(ev, c.gamma)) > EFFECT_EPS]
    levels = sorted({ev.level for ev in effect})
    shortfall = []
    if len(effect) < c.min_effect_events:
        shortfall.append(f"ΔJ≠0 的打分事件 {len(effect)} 个，至少要 {c.min_effect_events} 个")
    if len(levels) < c.min_levels:
        shortfall.append(f"它们来自 {len(levels)} 个训练关，至少要 {c.min_levels} 个")
    if shortfall:
        for m in per_horizon.values():
            m.passes_gate = None
    return OfflineCalibrationResult(
        passed=None if shortfall else per_horizon[str(h_star)].passes_gate,
        selected_h_star=h_star,
        sign_acc_threshold=c.sign_acc_threshold,
        spearman_threshold=c.spearman_threshold,
        per_horizon=per_horizon,
        n_events=len(parts["score"]),
        critic_calibrated=bool(metrics),
        critic_metrics=metrics,
        n_zero_events=len(parts["score"]) - len(effect),
        levels=levels,
        episodes={k: len(v) for k, v in eps.items()},
        shortfall=shortfall,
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
            if 0 <= emit_step < len(steps):
                sender_p = mv._char_pos(steps[emit_step], sender)
                if sender_p is not None and mtype != "DO":
                    near = any(
                        mv._dist(sender_p, (float(d["x"]), float(d["y"]))) <= mv.BLOCKED_DIST_PX
                        for d in hits
                    )
                    if not near:
                        return False, "sender_not_at_obstacle"
        else:
            # Lifecycle message (ACK / READY / DONE / RELEASE): validate immediately via mech_validator
            vres = mv.validate_message(
                msg_text, sender, emit_step, steps, sidecar, task_info=task_info, horizon=1,
            )
            if not vres.valid:
                return False, vres.reason

        if not _queue_changed(queue_before, queue_after):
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
