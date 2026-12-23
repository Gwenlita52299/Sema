"""SEMA v3.1 Decision-Conflict Scenarios (docs/ARCHITECTURE_V3.md §4.1).

Implements the two runtime conflict mechanisms without modifying original Forest Temple maps:
  - Mechanism I  (Temporal Sync Conflict): partner occlusion + private start freeze delay
                 `tau_priv in {0, 25, 50}` steps (or detour variant) visible only to the delayed role.
  - Mechanism II (Spatial Aggregation Conflict): render-layer fog-of-war masking remote dynamic
                 mechanisms beyond `R = 6` tiles (`192 px`) from ego + fog-region initial door/group
                 phase flip `theta in {"A", "B"}`.

Also enforces the strict 8-level zero-touch holdout split `{10, 13, 14, 18, 22, 25, 29, 32}`,
tags the 4 zero-conflict independent silent controls `(3, 6, 12, 26)`, and provides the
4-axiom decision-conflict verifier plus `Delta J_oracle` / `CCR` helpers.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SIDECARS_DIR = ROOT / "configs" / "sidecars"

# Strict zero-touch evaluation holdout levels (ARCHITECTURE_V3.md §5.1, §7)
HOLDOUT_LEVELS: tuple[int, ...] = (10, 13, 14, 18, 22, 25, 29, 32)
HOLDOUT_SET: frozenset[int] = frozenset(HOLDOUT_LEVELS)
ALL_LEVELS: tuple[int, ...] = tuple(range(1, 33))
TRAIN_LEVELS: tuple[int, ...] = tuple(lv for lv in ALL_LEVELS if lv not in HOLDOUT_SET)

# Zero-conflict independent controls (Delta J_oracle ~ 0 -> test silent restraint)
INDEPENDENT_CONTROL_LEVELS: tuple[int, ...] = (3, 6, 12, 26)
INDEPENDENT_CONTROL_SET: frozenset[int] = frozenset(INDEPENDENT_CONTROL_LEVELS)

MECHANISMS: tuple[str, ...] = ("none", "mech1", "mech2", "both")
MECH1_DELAY_CHOICES: tuple[int, ...] = (0, 25, 50)
MECH1_DETOUR_VARIANTS: tuple[str | None, ...] = (None, "detour_left", "detour_right", "detour_gem")
MECH2_FOG_RADIUS_TILES: int = 6
MECH2_THETA_CHOICES: tuple[str, ...] = ("A", "B")
TILE_PX: int = 32
DEFAULT_FOG_DYNAMIC_TYPES: tuple[str, ...] = (
    "platform",
    "bar",
    "door",
    "lever",
    "pusher",
    "button",
    "box",
    "ball",
    "pulley",
    "wind",
)


def is_holdout_level(level: int) -> bool:
    """True iff `level` is in the strict 8-level zero-touch holdout set."""
    return int(level) in HOLDOUT_SET


def is_independent_control(level: int) -> bool:
    """True iff `level` is one of the 4 zero-conflict silent control levels."""
    return int(level) in INDEPENDENT_CONTROL_SET


def assert_not_holdout(level: int, allow_holdout: bool = False) -> None:
    """Raise ValueError if `level` is a holdout level and `allow_holdout` is False."""
    lv = int(level)
    if lv < 1 or lv > 32:
        raise ValueError(f"Level must be in [1, 32], got {level!r}")
    if lv in HOLDOUT_SET and not allow_holdout:
        raise ValueError(
            f"Holdout guard violation: level {lv} is in HOLDOUT_LEVELS {HOLDOUT_LEVELS}. "
            "Pass allow_holdout=True ONLY in Stage 4 final evaluation."
        )


def _load_sidecar_optional(level: int) -> dict[str, Any] | None:
    p = SIDECARS_DIR / f"level_{int(level):02d}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _controllable_groups(sidecar: dict[str, Any] | None) -> list[int]:
    """Return sorted group ids that have both at least one trigger and at least one receiver."""
    if not sidecar:
        return []
    groups = sidecar.get("groups") or {}
    out: list[int] = []
    for g_str, info in groups.items():
        if (info.get("triggers") or []) and (info.get("receivers") or []):
            try:
                out.append(int(g_str))
            except ValueError:
                continue
    return sorted(out)


def _preferred_delayed_role(sidecar: dict[str, Any] | None, rng: random.Random) -> str:
    """Prefer delaying the stuck/requester role if known from sidecar, else choose via rng."""
    if sidecar:
        stuck = sidecar.get("stuck_points") or []
        roles = [sp.get("stuck_role") for sp in stuck if sp.get("stuck_role") in ("fb", "wg")]
        if roles:
            return rng.choice(roles)
    return rng.choice(("fb", "wg"))


@dataclass(frozen=True)
class ConflictConfig:
    """Runtime configuration for SEMA v3.1 Mechanism I & Mechanism II conflict scenarios."""

    level: int
    mechanism: str = "none"
    occlude_partner: bool = True
    # Mechanism I: temporal synchronization conflict
    private_delay_fb: int = 0
    private_delay_wg: int = 0
    delayed_role: str | None = None
    detour_variant: str | None = None
    # Mechanism II: spatial fog-of-war + initial phase flip conflict
    fog_enabled: bool = False
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES
    phase_theta: str = "A"
    flip_groups: tuple[int, ...] = ()
    group_phase_overrides: dict[str, int] = field(default_factory=dict)
    fog_dynamic_types: tuple[str, ...] = DEFAULT_FOG_DYNAMIC_TYPES
    # Metadata & holdout guard
    seed: int | None = None
    allow_holdout: bool = False

    def __post_init__(self) -> None:
        assert_not_holdout(self.level, allow_holdout=self.allow_holdout)
        if self.mechanism not in MECHANISMS:
            raise ValueError(f"mechanism must be one of {MECHANISMS}, got {self.mechanism!r}")
        if self.private_delay_fb < 0 or self.private_delay_wg < 0:
            raise ValueError("private_delay_fb and private_delay_wg must be >= 0")
        if self.delayed_role not in (None, "fb", "wg"):
            raise ValueError(f"delayed_role must be None, 'fb', or 'wg', got {self.delayed_role!r}")
        if self.detour_variant not in MECH1_DETOUR_VARIANTS:
            raise ValueError(f"detour_variant must be one of {MECH1_DETOUR_VARIANTS}, got {self.detour_variant!r}")
        if self.fog_radius_tiles <= 0:
            raise ValueError(f"fog_radius_tiles must be > 0, got {self.fog_radius_tiles}")
        if self.phase_theta not in MECH2_THETA_CHOICES:
            raise ValueError(f"phase_theta must be one of {MECH2_THETA_CHOICES}, got {self.phase_theta!r}")

    @property
    def fog_radius_px(self) -> float:
        return float(self.fog_radius_tiles * TILE_PX)

    @property
    def is_independent_control(self) -> bool:
        return self.level in INDEPENDENT_CONTROL_SET

    def effective_private_delay(self, role: str) -> int:
        if role == "fb":
            return int(self.private_delay_fb)
        if role == "wg":
            return int(self.private_delay_wg)
        raise ValueError(f"Unknown role {role!r}; expected 'fb' or 'wg'")

    def is_role_frozen(self, role: str, step: int) -> bool:
        """True if `role` is privately frozen at decision `step` (0-indexed after unfreeze)."""
        return int(step) < self.effective_private_delay(role)

    def is_device_visible(self, ego_xy: tuple[float, float], device_xy: tuple[float, float]) -> bool:
        """True if a dynamic mechanism at `device_xy` is visible to an ego agent at `ego_xy`."""
        if not self.fog_enabled:
            return True
        return math.hypot(float(ego_xy[0]) - float(device_xy[0]), float(ego_xy[1]) - float(device_xy[1])) <= self.fog_radius_px

    def private_state_signature(self) -> tuple[Any, ...]:
        """Hashable tuple summarizing the hidden private state `theta` for axiom checks."""
        return (
            self.mechanism,
            int(self.private_delay_fb),
            int(self.private_delay_wg),
            self.delayed_role,
            self.detour_variant,
            bool(self.fog_enabled),
            int(self.fog_radius_tiles),
            self.phase_theta,
            tuple(sorted(int(g) for g in self.flip_groups)),
            tuple(sorted((str(k), int(v)) for k, v in self.group_phase_overrides.items())),
        )

    def to_js_config(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for page_recorder.js and batch_rollout.js."""
        return {
            "level": int(self.level),
            "mechanism": self.mechanism,
            "occlude_partner": bool(self.occlude_partner),
            "private_delay_fb": int(self.private_delay_fb),
            "private_delay_wg": int(self.private_delay_wg),
            "delayed_role": self.delayed_role,
            "detour_variant": self.detour_variant,
            "fog_enabled": bool(self.fog_enabled),
            "fog_radius_tiles": int(self.fog_radius_tiles),
            "fog_radius_px": self.fog_radius_px,
            "phase_theta": self.phase_theta,
            "flip_groups": [int(g) for g in self.flip_groups],
            "group_phase_overrides": {str(k): int(v) for k, v in self.group_phase_overrides.items()},
            "fog_dynamic_types": list(self.fog_dynamic_types),
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.to_js_config()
        d["seed"] = self.seed
        d["allow_holdout"] = bool(self.allow_holdout)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConflictConfig":
        return cls(
            level=int(d["level"]),
            mechanism=str(d.get("mechanism", "none")),
            occlude_partner=bool(d.get("occlude_partner", True)),
            private_delay_fb=int(d.get("private_delay_fb", 0)),
            private_delay_wg=int(d.get("private_delay_wg", 0)),
            delayed_role=d.get("delayed_role"),
            detour_variant=d.get("detour_variant"),
            fog_enabled=bool(d.get("fog_enabled", False)),
            fog_radius_tiles=int(d.get("fog_radius_tiles", MECH2_FOG_RADIUS_TILES)),
            phase_theta=str(d.get("phase_theta", "A")),
            flip_groups=tuple(int(g) for g in (d.get("flip_groups") or ())),
            group_phase_overrides={str(k): int(v) for k, v in (d.get("group_phase_overrides") or {}).items()},
            fog_dynamic_types=tuple(d.get("fog_dynamic_types") or DEFAULT_FOG_DYNAMIC_TYPES),
            seed=d.get("seed"),
            allow_holdout=bool(d.get("allow_holdout", False)),
        )


def to_js_config(cfg: ConflictConfig | None) -> dict[str, Any]:
    """Module-level convenience wrapper returning the JS runtime config dict."""
    if cfg is None:
        return {
            "level": None,
            "mechanism": "none",
            "occlude_partner": True,
            "private_delay_fb": 0,
            "private_delay_wg": 0,
            "delayed_role": None,
            "detour_variant": None,
            "fog_enabled": False,
            "fog_radius_tiles": MECH2_FOG_RADIUS_TILES,
            "fog_radius_px": float(MECH2_FOG_RADIUS_TILES * TILE_PX),
            "phase_theta": "A",
            "flip_groups": [],
            "group_phase_overrides": {},
            "fog_dynamic_types": list(DEFAULT_FOG_DYNAMIC_TYPES),
        }
    return cfg.to_js_config()


def build_conflict_scenario(
    level: int,
    mechanism: str = "mech1",
    *,
    tau_priv: int | None = None,
    delayed_role: str | None = None,
    detour_variant: str | None = None,
    theta: str | None = None,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    flip_groups: Sequence[int] | None = None,
    occlude_partner: bool = True,
    seed: int | None = None,
    allow_holdout: bool = False,
) -> ConflictConfig:
    """Build a deterministic `ConflictConfig` for a given level and conflict mechanism.

    Args:
        level: Forest Temple level index in 1..32.
        mechanism: One of "none", "mech1", "mech2", "both".
        tau_priv: Mech I private freeze delay in steps (default sampled from {0, 25, 50}).
        delayed_role: Which role ("fb" or "wg") receives `tau_priv` (default inferred from sidecar or rng).
        detour_variant: Optional Mech I detour variant (None, "detour_left", "detour_right", "detour_gem").
        theta: Mech II initial phase branch ("A" = nominal, "B" = flipped fog-region group phase).
        fog_radius_tiles: Mech II fog visibility radius in 32px tiles (default 6 = 192px).
        flip_groups: Explicit group IDs eligible for phase flip under Mech II (default controllable groups).
        occlude_partner: Whether partner sprite is hidden from each agent's frames (default True).
        seed: Optional RNG seed for reproducible sampling of `tau_priv`, `delayed_role`, and `theta`.
        allow_holdout: Must be False everywhere except Stage 4 final evaluation.
    """
    assert_not_holdout(level, allow_holdout=allow_holdout)
    if mechanism not in MECHANISMS:
        raise ValueError(f"mechanism must be one of {MECHANISMS}, got {mechanism!r}")

    rng = random.Random(0 if seed is None else int(seed) * 1009 + int(level) * 37)
    sidecar = _load_sidecar_optional(level)

    delay_fb = 0
    delay_wg = 0
    eff_delayed_role: str | None = None
    eff_detour = detour_variant
    if mechanism in ("mech1", "both"):
        if tau_priv is None:
            tau_val = rng.choice(MECH1_DELAY_CHOICES)
        else:
            tau_val = int(tau_priv)
            if tau_val < 0:
                raise ValueError(f"tau_priv must be >= 0, got {tau_priv}")
        eff_delayed_role = delayed_role if delayed_role in ("fb", "wg") else _preferred_delayed_role(sidecar, rng)
        if eff_delayed_role == "fb":
            delay_fb = tau_val
        else:
            delay_wg = tau_val

    fog_enabled = mechanism in ("mech2", "both")
    eff_theta = "A"
    eff_flip_groups: tuple[int, ...] = ()
    group_overrides: dict[str, int] = {}
    if fog_enabled:
        eff_theta = theta if theta is not None else rng.choice(MECH2_THETA_CHOICES)
        if eff_theta not in MECH2_THETA_CHOICES:
            raise ValueError(f"theta must be one of {MECH2_THETA_CHOICES}, got {eff_theta!r}")
        candidate_groups = (
            tuple(sorted(set(int(g) for g in flip_groups)))
            if flip_groups is not None
            else tuple(_controllable_groups(sidecar))
        )
        # Choose up to 2 controllable groups for clean A/B branch contrast:
        # theta="A" keeps default initial phases (0); theta="B" flips the target group(s) (1).
        target_groups = candidate_groups[:2] if len(candidate_groups) >= 2 else candidate_groups
        if eff_theta == "B":
            eff_flip_groups = target_groups
            group_overrides = {str(g): 1 for g in target_groups}
        else:
            eff_flip_groups = ()
            group_overrides = {str(g): 0 for g in target_groups}

    return ConflictConfig(
        level=int(level),
        mechanism=mechanism,
        occlude_partner=bool(occlude_partner),
        private_delay_fb=delay_fb,
        private_delay_wg=delay_wg,
        delayed_role=eff_delayed_role,
        detour_variant=eff_detour,
        fog_enabled=fog_enabled,
        fog_radius_tiles=int(fog_radius_tiles),
        phase_theta=eff_theta,
        flip_groups=eff_flip_groups,
        group_phase_overrides=group_overrides,
        seed=seed,
        allow_holdout=allow_holdout,
    )


def paired_conflict_configs(
    level: int,
    mechanism: str = "mech1",
    *,
    delayed_role: str | None = None,
    delays: tuple[int, int] = (0, 50),
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    flip_groups: Sequence[int] | None = None,
    seed: int = 0,
    allow_holdout: bool = False,
) -> tuple[ConflictConfig, ConflictConfig]:
    """Construct a matched conflict pair (theta_1, theta_2) for counterfactual / Delta J_oracle tests."""
    if mechanism == "mech1":
        c1 = build_conflict_scenario(
            level, "mech1", tau_priv=delays[0], delayed_role=delayed_role, seed=seed, allow_holdout=allow_holdout
        )
        c2 = build_conflict_scenario(
            level, "mech1", tau_priv=delays[1], delayed_role=c1.delayed_role, seed=seed, allow_holdout=allow_holdout
        )
        return c1, c2
    if mechanism == "mech2":
        c1 = build_conflict_scenario(
            level,
            "mech2",
            theta="A",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
        )
        c2 = build_conflict_scenario(
            level,
            "mech2",
            theta="B",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
        )
        return c1, c2
    if mechanism == "both":
        c1 = build_conflict_scenario(
            level,
            "both",
            tau_priv=delays[0],
            delayed_role=delayed_role,
            theta="A",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
        )
        c2 = build_conflict_scenario(
            level,
            "both",
            tau_priv=delays[1],
            delayed_role=c1.delayed_role,
            theta="B",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
        )
        return c1, c2
    raise ValueError(f"paired_conflict_configs requires mechanism in ('mech1', 'mech2', 'both'), got {mechanism!r}")


# ------------------------------------------------------------------ Decision-conflict axioms & metrics


@dataclass(frozen=True)
class AxiomCheckResult:
    """Result of checking the 4 decision-conflict axioms (ARCHITECTURE_V3.md §4.1)."""

    passed: bool
    axioms: dict[str, bool]
    reasons: tuple[str, ...]
    delta_j_oracle: float | None = None


def compute_delta_j_oracle(j_oracle_comm: float, j_strong_no_comm: float) -> float:
    """Theoretical communication headroom Delta J_oracle = J_oracle_comm - J_strong_no_comm."""
    return float(j_oracle_comm) - float(j_strong_no_comm)


def compute_ccr(j_policy: float, j_strong_no_comm: float, j_oracle_comm: float, eps: float = 1e-6) -> float | None:
    """Normalized Communication Capture Rate: CCR(pi) = (J(pi) - J_strong_no_comm) / Delta J_oracle.

    Returns None when Delta J_oracle <= eps (e.g. zero-conflict independent control levels).
    """
    delta = compute_delta_j_oracle(j_oracle_comm, j_strong_no_comm)
    if delta <= eps:
        return None
    return (float(j_policy) - float(j_strong_no_comm)) / delta


def check_decision_conflict_axioms(
    cfg_a: ConflictConfig,
    cfg_b: ConflictConfig,
    *,
    receiver_obs_a: Any = None,
    receiver_obs_b: Any = None,
    optimal_action_a: Any = None,
    optimal_action_b: Any = None,
    j_oracle_comm: float | None = None,
    j_strong_no_comm: float | None = None,
    min_delta_j: float = 0.0,
) -> AxiomCheckResult:
    """Verify the four decision-conflict axioms from ARCHITECTURE_V3.md §4.1:

    1. identical_receiver_obs:        receiver visible history o_{<=t}^j is identical under theta_1 and theta_2.
    2. distinct_sender_private_state: sender possesses distinct private states theta_1 != theta_2.
    3. divergent_optimal_actions:     optimal receiver actions differ: a*(theta_1) != a*(theta_2).
    4. no_low_cost_pooling:           oracle communication strictly beats Bayesian-strong no-comm
                                      (Delta J_oracle = J_oracle_comm - J_strong_no_comm > min_delta_j).
    """
    reasons: list[str] = []

    same_level = cfg_a.level == cfg_b.level
    if not same_level:
        reasons.append(f"level mismatch: {cfg_a.level} != {cfg_b.level}")

    # Axiom 1: identical receiver visible observation
    if receiver_obs_a is not None or receiver_obs_b is not None:
        if isinstance(receiver_obs_a, (bytes, bytearray)) and isinstance(receiver_obs_b, (bytes, bytearray)):
            ax1 = bytes(receiver_obs_a) == bytes(receiver_obs_b)
        else:
            ax1 = receiver_obs_a == receiver_obs_b
    else:
        # Structural check when raw observations are not supplied: partner must be occluded
        # (and for Mech II, fog must be enabled so remote flipped mechanisms are hidden).
        ax1 = same_level and cfg_a.occlude_partner and cfg_b.occlude_partner
        if cfg_a.mechanism in ("mech2", "both") or cfg_b.mechanism in ("mech2", "both"):
            ax1 = ax1 and cfg_a.fog_enabled and cfg_b.fog_enabled
    if not ax1:
        reasons.append("axiom 1 failed: receiver visible observations differ or partner/fog not occluded")

    # Axiom 2: distinct sender private state
    ax2 = same_level and (cfg_a.private_state_signature() != cfg_b.private_state_signature())
    if not ax2:
        reasons.append("axiom 2 failed: sender private states theta_1 and theta_2 are identical")

    # Axiom 3: divergent optimal receiver actions a*(theta_1) != a*(theta_2)
    if optimal_action_a is not None or optimal_action_b is not None:
        ax3 = optimal_action_a != optimal_action_b
    else:
        # Structural check: independent controls have no cross-agent decision conflict
        ax3 = (not cfg_a.is_independent_control) and ax2
    if not ax3:
        reasons.append("axiom 3 failed: optimal receiver actions do not diverge across private states")

    # Axiom 4: no low-cost pooling (Delta J_oracle > min_delta_j)
    delta_j: float | None = None
    if j_oracle_comm is not None and j_strong_no_comm is not None:
        delta_j = compute_delta_j_oracle(j_oracle_comm, j_strong_no_comm)
        ax4 = delta_j > float(min_delta_j)
    else:
        ax4 = (not cfg_a.is_independent_control) and ax1 and ax2
    if not ax4:
        reasons.append(
            f"axiom 4 failed: Delta J_oracle ({delta_j}) does not exceed min_delta_j ({min_delta_j})"
            if delta_j is not None
            else "axiom 4 failed: scenario allows low-cost pooling / independent control"
        )

    axioms = {
        "identical_receiver_obs": ax1,
        "distinct_sender_private_state": ax2,
        "divergent_optimal_actions": ax3,
        "no_low_cost_pooling": ax4,
    }
    return AxiomCheckResult(
        passed=all(axioms.values()),
        axioms=axioms,
        reasons=tuple(reasons),
        delta_j_oracle=delta_j,
    )
