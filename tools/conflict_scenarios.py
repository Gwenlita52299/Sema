"""SEMA v3.1 Decision-Conflict Scenarios (docs/ARCHITECTURE_V3.md §4.1).

Implements the two runtime conflict mechanisms without modifying original Forest Temple maps:
  - Mechanism I  (Temporal Sync Conflict): partner occlusion + remote partner door/device masking
                 beyond `R = 6` tiles (`192 px`) + private start freeze delay
                 `tau_priv in {0, 40, 80}` steps (paired benchmark `(0, 80)`, or detour variant)
                 visible only to the delayed role (keeping `phase_theta="A"` unflipped).
  - Mechanism II (Spatial Aggregation Conflict): render-layer fog-of-war masking remote dynamic
                 mechanisms beyond `R = 6` tiles (`192 px`) from ego + fog-region initial door/group
                 phase flip `theta in {"A", "B"}` on a single fog-separated group `g*`.

Since 2026-12-31 a masked character is also not told what its decision depends on, however near it is (`hidden_by_rule`, rule
`decider-is-blind-v1`). This takes one measured list per training level, configs/mech2_groups.json: who operates which group, and on five
levels which group is turned round. The holdout levels have none, so a masked game there has to ask for `plain-fog` explicitly.

Also enforces the strict 8-level zero-touch holdout split `{10, 13, 14, 18, 22, 25, 29, 32}`,
tags the 4 zero-conflict independent silent controls `(3, 6, 12, 26)`, and provides the
4-axiom decision-conflict verifier plus `Delta J_oracle` / `CCR` helpers.
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_rounds as sr  # noqa: E402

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
MECH1_DELAY_CHOICES: tuple[int, ...] = (0, 40, 80)
MECH1_TEMPORAL_DEVICE_TYPES: tuple[str, ...] = ("pusher", "pulley")
MECH1_DETOUR_VARIANTS: tuple[str | None, ...] = (None, "detour_left", "detour_right", "detour_gem")
MECH2_FOG_RADIUS_TILES: int = 6
MECH2_THETA_CHOICES: tuple[str, ...] = ("A", "B")
GROUPS_FILE: Path = Path(__file__).resolve().parents[1] / "configs" / "mech2_groups.json"
HIDING_RULE, PLAIN_FOG = "decider-is-blind-v1", "plain-fog"  # what a character is not told under a mask, besides what is far away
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
    "hanging",
    "roman",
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


def is_mech1_temporal_conflict(level: int, *, allow_holdout: bool = False) -> bool:
    """Pure sidecar classifier: True iff level has a momentary `pusher` or counterweight `pulley`.

    Zero holdout touch (enforces `assert_not_holdout`) and zero test-set peeking:
    classifies 16 train levels as temporal-conflict, False for latch-only levels (9, 16, 17, 28)
    and silent controls (3, 6, 12, 26).
    """
    assert_not_holdout(level, allow_holdout=allow_holdout)
    sidecar = _load_sidecar_optional(level)
    if not sidecar:
        return False
    return any(str(d.get("type") or "") in MECH1_TEMPORAL_DEVICE_TYPES for d in (sidecar.get("devices") or ()))


def group_min_separation_px(sidecar: dict[str, Any] | None, group: int) -> float | None:
    """Return min Euclidean distance (px) between any trigger and any receiver of `group`."""
    if not sidecar:
        return None
    info = (sidecar.get("groups") or {}).get(str(int(group)))
    if not info:
        return None
    by_id = {d["id"]: d for d in (sidecar.get("devices") or ()) if "id" in d}
    trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
    recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
    if not trigs or not recvs:
        return None
    return min(
        math.hypot(float(t["x"]) - float(r["x"]), float(t["y"]) - float(r["y"]))
        for t in trigs
        for r in recvs
    )


def fog_separated_groups(
    level: int,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    *,
    allow_holdout: bool = False,
) -> list[int]:
    """Pure sidecar classifier: sorted controllable groups with `min_dist(trig, recv) > fog_radius_px`."""
    assert_not_holdout(level, allow_holdout=allow_holdout)
    if int(fog_radius_tiles) <= 0:
        raise ValueError(f"fog_radius_tiles must be > 0, got {fog_radius_tiles}")
    fog_radius_px = float(int(fog_radius_tiles) * TILE_PX)
    sidecar = _load_sidecar_optional(level)
    if not sidecar:
        return []
    out: list[int] = []
    for g in _controllable_groups(sidecar):
        dist = group_min_separation_px(sidecar, g)
        if dist is not None and dist > fog_radius_px:
            out.append(g)
    return out


def _has_spawn_shaft_wind(sidecar: dict[str, Any], recvs: Sequence[dict[str, Any]]) -> bool:
    """Pure sidecar geometry: True iff an initially-OFF wind receiver sits directly below a spawn drop shaft."""
    spawn = sidecar.get("spawn") or {}
    spawn_pts = [
        (float(pt[0]), float(pt[1]))
        for pt in spawn.values()
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    for r in recvs:
        if str(r.get("type") or "") != "wind":
            continue
        props = r.get("props") or {}
        if int(props.get("initialState") or 0) != 0:
            continue
        rx, ry = float(r["x"]), float(r["y"])
        for sx, sy in spawn_pts:
            if abs(rx - sx) <= 128.0 and 0.0 < (ry - sy) <= 320.0:
                return True
    return False


def _receivers_outside_spawn_fog(
    sidecar: dict[str, Any],
    recvs: Sequence[dict[str, Any]],
    fog_radius_px: float,
) -> bool:
    """Pure sidecar geometry: True iff every receiver is strictly beyond `fog_radius_px` from both spawns."""
    spawn = sidecar.get("spawn") or {}
    spawn_pts = [
        (float(pt[0]), float(pt[1]))
        for role in ("fb", "wg")
        for pt in (spawn.get(role),)
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    if not spawn_pts or not recvs:
        return False
    return all(
        math.hypot(float(r["x"]) - sx, float(r["y"]) - sy) > fog_radius_px
        for r in recvs
        for sx, sy in spawn_pts
    )


@lru_cache(maxsize=1)
def mech2_groups() -> dict[str, Any]:
    """configs/mech2_groups.json: the versioned list of flip groups and of measured operators. Training levels only."""
    d = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    if d["rule"] != HIDING_RULE or HOLDOUT_SET & {int(lv) for part in ("flip_groups", "operators") for lv in d[part]}:
        raise ValueError(f"{GROUPS_FILE.name}: not the list of {HIDING_RULE}, or it names a holdout level")
    return d


def operator_of(level: int, group: int) -> str | None:
    """Who operates a group: the character with at least 80 % of its operations in the games of `view`, "both" if neither has,
    None if (almost) nobody touches it. Measured, not derived from the map; a holdout level has no such list."""
    d = mech2_groups()
    if str(int(level)) not in d["operators"]:
        raise ValueError(f"level {level} has no list of operators ({d['version']}): {HIDING_RULE} cannot be applied to it")
    fb, wg, _ = d["operators"][str(int(level))].get(str(int(group)), (0, 0, 0))
    if fb + wg < d["operator_least"]:
        return None
    return "fb" if fb >= d["operator_share"] * (fb + wg) else "wg" if wg >= d["operator_share"] * (fb + wg) else "both"


def hidden_by_rule(level: int, mechanism: str, target_groups: Sequence[int]) -> dict[str, dict[str, list[int]]]:
    """Rule `decider-is-blind-v1`: the character whose decision depends on the state of a group is not told it, the other one is.

    mech2 (and both)  The decision is whether to operate the group that may be turned round: its operator is not told where its gates
                      are, however near it is; it still sees its button. No single operator: nobody could tell, nothing is hidden.
    mech1             The decision is when the partner may go: of a group with one operator the other character is told nothing. Of a
                      group that both operate neither is told where the gates are.
    The same for theta = A and B. `{role: {"all": groups, "gates": groups}}`: of "all" nothing is told, of "gates" not what the group moves.
    """
    out: dict[str, dict[str, list[int]]] = {r: {"all": [], "gates": []} for r in ("fb", "wg")}
    other = {"fb": "wg", "wg": "fb"}
    if mechanism in ("mech2", "both"):
        for g in target_groups:
            who = operator_of(level, g)
            if who in other:
                out[who]["gates"].append(int(g))
    elif mechanism == "mech1":
        for g in sorted(int(x) for x in mech2_groups()["operators"].get(str(int(level)), ())):
            who = operator_of(level, g)
            if who in other:
                out[other[who]]["all"].append(g)
            elif who == "both":
                for r in out:
                    out[r]["gates"].append(g)
    return out


def select_mech2_flip_group(
    level: int,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    *,
    allow_holdout: bool = False,
) -> tuple[int, ...]:
    """The group that Mechanism II turns round, `(g*,)` or `()`: that of configs/mech2_groups.json where the level is listed, otherwise that
    of the sidecar (`sidecar_flip_group`)."""
    assert_not_holdout(level, allow_holdout=allow_holdout)
    listed = mech2_groups()["flip_groups"].get(str(int(level)))
    if listed is None or int(fog_radius_tiles) != MECH2_FOG_RADIUS_TILES:
        return sidecar_flip_group(level, fog_radius_tiles, allow_holdout=allow_holdout)
    return (int(listed),)


def sidecar_flip_group(
    level: int,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    *,
    allow_holdout: bool = False,
) -> tuple[int, ...]:
    """Pure sidecar selector for Mech II: choose ONE maximally fog-separated group `(g*,)` (or `()`).

    Filters controllable groups to strictly `min_dist(trig, recv) > fog_radius_px` (`192 px` at `R=6`),
    prioritizing:
      1. spawn-safe groups strictly above groups with an initially-OFF wind receiver directly below a
         spawn drop shaft (`|wind_x - spawn_x| <= 128px` and `0 < wind_y - spawn_y <= 320px`),
      2. receivers strictly outside `fog_radius_px` of both `spawn["fb"]` and `spawn["wg"]`
         (avoids `t = 0` spawn visibility whenever an alternative exists),
      3. `lever` trigger over `pusher` trigger (avoids momentary / ball-pressed traps),
      4. among `pusher`-only groups, multi-trigger symmetric hold groups (`len(trigs) >= 2`) over
         single-trigger pushers (avoids irreversible single-pusher ball-pit traps such as L19 `g=2`),
      5. largest `min_dist(trig, recv)` (deterministic tie-break: smaller group ID).
    """
    assert_not_holdout(level, allow_holdout=allow_holdout)
    candidates = fog_separated_groups(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout)
    if not candidates:
        return ()
    sidecar = _load_sidecar_optional(level)
    assert sidecar is not None
    fog_radius_px = float(int(fog_radius_tiles) * TILE_PX)
    by_id = {d["id"]: d for d in (sidecar.get("devices") or ()) if "id" in d}
    groups = sidecar.get("groups") or {}

    def _rank(g: int) -> tuple[int, int, int, int, float, int]:
        info = groups.get(str(g)) or {}
        trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
        recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
        spawn_safe = 0 if _has_spawn_shaft_wind(sidecar, recvs) else 1
        recv_outside_spawn_fog = 1 if _receivers_outside_spawn_fog(sidecar, recvs, fog_radius_px) else 0
        has_lever = 1 if any(str(t.get("type") or "") == "lever" for t in trigs) else 0
        multi_pusher = 1 if (not has_lever and len(trigs) >= 2) else 0
        dist = group_min_separation_px(sidecar, g) or 0.0
        return (spawn_safe, recv_outside_spawn_fog, has_lever, multi_pusher, dist, -g)

    best = max(candidates, key=_rank)
    return (int(best),)


def is_mech2_spatial_conflict(
    level: int,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    *,
    allow_holdout: bool = False,
) -> bool:
    """Pure sidecar classifier: True iff level has at least one fog-separated controllable group."""
    return bool(select_mech2_flip_group(level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout))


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
    mask_remote_partner_signals: bool = False
    # Mechanism II: spatial fog-of-war + initial phase flip conflict
    fog_enabled: bool = False
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES
    phase_theta: str = "A"
    flip_groups: tuple[int, ...] = ()
    group_phase_overrides: dict[str, int] = field(default_factory=dict)
    fog_dynamic_types: tuple[str, ...] = DEFAULT_FOG_DYNAMIC_TYPES
    # What each character is not told under a mask, however near it is (`hidden_by_rule`), and the rule that says so
    hiding_rule: str = PLAIN_FOG
    hidden: dict[str, dict[str, list[int]]] = field(default_factory=dict)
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
        if self.hiding_rule not in (HIDING_RULE, PLAIN_FOG) or (self.hidden and self.hiding_rule == PLAIN_FOG):
            raise ValueError(f"hidden groups need the rule {HIDING_RULE!r}, got {self.hiding_rule!r}")

    @property
    def fog_radius_px(self) -> float:
        return float(self.fog_radius_tiles * TILE_PX)

    @property
    def masks_remote_signals(self) -> bool:
        """True if remote partner door and dynamic devices beyond `fog_radius_px` are masked."""
        return bool(self.fog_enabled or self.mask_remote_partner_signals)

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
        if not self.masks_remote_signals:
            return True
        return math.hypot(float(ego_xy[0]) - float(device_xy[0]), float(ego_xy[1]) - float(device_xy[1])) <= self.fog_radius_px

    def hides(self, role: str, group: int | None, is_trigger: bool = False) -> bool:
        """Is `role` told nothing about this device of `group`, however near it is? As `hiddenFrom` in batch_rollout.js."""
        h = self.hidden.get(role) if self.hidden and self.masks_remote_signals and group is not None else None
        return bool(h) and (int(group) in h["all"] or (not is_trigger and int(group) in h["gates"]))

    def hidden_gates(self, role: str) -> frozenset[int]:
        """The groups whose gates `role` is not told about: it may not say anything that takes seeing them."""
        h = self.hidden.get(role) if self.hidden and self.masks_remote_signals else None
        return frozenset(h["all"]) | frozenset(h["gates"]) if h else frozenset()

    def forget(self, role: str, memory: dict[str, dict]) -> dict[str, dict]:
        """`memory` of what a character saw ({on, recv, turns, was}, keys str or int) without what it is not told: for games that start
        on the way with a memory made under other rules."""
        h = self.hidden.get(role) if self.hidden and self.masks_remote_signals else None
        if not h:
            return memory
        gone = {part: set(h["all"]) | (set(h["gates"]) if part == "recv" else set()) for part in memory}
        # `on` follows the gate once that has been seen, so it goes with it; `turns` and `was` say what the buttons did.
        gone["on"] = set(h["all"]) | {g for g in h["gates"] if g in memory["recv"] or str(g) in memory["recv"]}
        return {part: {g: v for g, v in d.items() if int(g) not in gone[part]} for part, d in memory.items()}

    def private_state_signature(self) -> tuple[Any, ...]:
        """Hashable tuple summarizing the hidden private state `theta` for axiom checks."""
        return (
            self.mechanism,
            int(self.private_delay_fb),
            int(self.private_delay_wg),
            self.delayed_role,
            self.detour_variant,
            bool(self.mask_remote_partner_signals),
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
            "mask_remote_partner_signals": bool(self.mask_remote_partner_signals),
            "fog_enabled": bool(self.fog_enabled),
            "fog_radius_tiles": int(self.fog_radius_tiles),
            "fog_radius_px": self.fog_radius_px,
            "phase_theta": self.phase_theta,
            "flip_groups": [int(g) for g in self.flip_groups],
            "group_phase_overrides": {str(k): int(v) for k, v in self.group_phase_overrides.items()},
            "fog_dynamic_types": list(self.fog_dynamic_types),
            "hiding_rule": self.hiding_rule,
            "hidden": {r: {k: list(v) for k, v in h.items()} for r, h in self.hidden.items()} or None,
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
            mask_remote_partner_signals=bool(d.get("mask_remote_partner_signals", False)),
            fog_enabled=bool(d.get("fog_enabled", False)),
            fog_radius_tiles=int(d.get("fog_radius_tiles", MECH2_FOG_RADIUS_TILES)),
            phase_theta=str(d.get("phase_theta", "A")),
            flip_groups=tuple(int(g) for g in (d.get("flip_groups") or ())),
            group_phase_overrides={str(k): int(v) for k, v in (d.get("group_phase_overrides") or {}).items()},
            fog_dynamic_types=tuple(d.get("fog_dynamic_types") or DEFAULT_FOG_DYNAMIC_TYPES),
            hiding_rule=str(d.get("hiding_rule") or PLAIN_FOG),
            hidden={r: {k: list(v) for k, v in h.items()} for r, h in (d.get("hidden") or {}).items()},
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
            "mask_remote_partner_signals": False,
            "fog_enabled": False,
            "fog_radius_tiles": MECH2_FOG_RADIUS_TILES,
            "fog_radius_px": float(MECH2_FOG_RADIUS_TILES * TILE_PX),
            "phase_theta": "A",
            "flip_groups": [],
            "group_phase_overrides": {},
            "fog_dynamic_types": list(DEFAULT_FOG_DYNAMIC_TYPES),
            "hiding_rule": PLAIN_FOG,
            "hidden": None,
        }
    return cfg.to_js_config()


def build_conflict_scenario(
    level: int,
    mechanism: str = "mech1",
    *,
    tau_priv: int | None = None,
    delayed_role: str | None = None,
    detour_variant: str | None = None,
    mask_remote_partner_signals: bool | None = None,
    theta: str | None = None,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    flip_groups: Sequence[int] | None = None,
    occlude_partner: bool = True,
    seed: int | None = None,
    allow_holdout: bool = False,
    hiding: str = HIDING_RULE,
) -> ConflictConfig:
    """Build a deterministic `ConflictConfig` for a given level and conflict mechanism.

    Args:
        level: Forest Temple level index in 1..32.
        mechanism: One of "none", "mech1", "mech2", "both".
        tau_priv: Mech I private freeze delay in steps (default sampled from {0, 40, 80}).
        delayed_role: Which role ("fb" or "wg") receives `tau_priv` (default inferred from sidecar or rng).
        detour_variant: Optional Mech I detour variant (None, "detour_left", "detour_right", "detour_gem").
        mask_remote_partner_signals: Mask remote other-door & dynamic devices beyond `fog_radius_px`
            (default True for "mech1"/"both" to close Axiom 1 global side-channel while keeping `phase_theta="A"`).
        theta: Mech II initial phase branch ("A" = nominal, "B" = flipped fog-region group phase).
        fog_radius_tiles: Fog/local visibility radius in 32px tiles (default 6 = 192px).
        flip_groups: Explicit group IDs eligible for phase flip under Mech II (default: pure-sidecar
            `select_mech2_flip_group(level, fog_radius_tiles=fog_radius_tiles)`).
        occlude_partner: Whether partner sprite is hidden from each agent's frames (default True).
        seed: Optional RNG seed for reproducible sampling of `tau_priv`, `delayed_role`, and `theta`.
        allow_holdout: Must be False everywhere except Stage 4 final evaluation.
        hiding: `decider-is-blind-v1`, or `plain-fog` for the fog alone. A masked game of a holdout level needs `plain-fog` said
            explicitly: there is no list of operators for it, and how students are tested there is not decided. The config carries the name.
    """
    assert_not_holdout(level, allow_holdout=allow_holdout)
    sr.guard(seed)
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

    eff_mask_remote = (
        bool(mask_remote_partner_signals)
        if mask_remote_partner_signals is not None
        else (mechanism in ("mech1", "both"))
    )

    if hiding not in (HIDING_RULE, PLAIN_FOG):
        raise ValueError(f"hiding must be {HIDING_RULE!r} or {PLAIN_FOG!r}, got {hiding!r}")
    if hiding == HIDING_RULE and int(level) in HOLDOUT_SET and mechanism != "none":
        raise ValueError(f"level {level} is a holdout level without a measured list of operators: {HIDING_RULE} cannot be applied. How it is "
                         f"tested is not decided; hiding={PLAIN_FOG!r} plays it with the fog alone and marks the scenario so")

    fog_enabled = mechanism in ("mech2", "both")
    eff_theta = "A"
    eff_flip_groups: tuple[int, ...] = ()
    group_overrides: dict[str, int] = {}
    target_groups: tuple[int, ...] = ()
    if fog_enabled:
        eff_theta = theta if theta is not None else rng.choice(MECH2_THETA_CHOICES)
        if eff_theta not in MECH2_THETA_CHOICES:
            raise ValueError(f"theta must be one of {MECH2_THETA_CHOICES}, got {eff_theta!r}")
        if flip_groups is not None:
            target_groups = tuple(sorted(set(int(g) for g in flip_groups)))
        else:
            target_groups = select_mech2_flip_group(
                level, fog_radius_tiles=fog_radius_tiles, allow_holdout=allow_holdout
            )
        if eff_theta == "B":
            eff_flip_groups = target_groups
            group_overrides = {str(g): 1 for g in target_groups}
        else:
            eff_flip_groups = ()
            group_overrides = {str(g): 0 for g in target_groups}

    hidden = hidden_by_rule(level, mechanism, target_groups) if hiding == HIDING_RULE and (fog_enabled or eff_mask_remote) else {}
    if not any(v for h in hidden.values() for v in h.values()):
        hidden = {}
    return ConflictConfig(
        level=int(level),
        mechanism=mechanism,
        occlude_partner=bool(occlude_partner),
        private_delay_fb=delay_fb,
        private_delay_wg=delay_wg,
        delayed_role=eff_delayed_role,
        detour_variant=eff_detour,
        mask_remote_partner_signals=eff_mask_remote,
        fog_enabled=fog_enabled,
        fog_radius_tiles=int(fog_radius_tiles),
        phase_theta=eff_theta,
        flip_groups=eff_flip_groups,
        group_phase_overrides=group_overrides,
        hiding_rule=hiding,
        hidden=hidden,
        seed=seed,
        allow_holdout=allow_holdout,
    )


def paired_conflict_configs(
    level: int,
    mechanism: str = "mech1",
    *,
    delayed_role: str | None = None,
    delays: tuple[int, int] = (0, 80),
    mask_remote_partner_signals: bool | None = None,
    fog_radius_tiles: int = MECH2_FOG_RADIUS_TILES,
    flip_groups: Sequence[int] | None = None,
    seed: int = 0,
    allow_holdout: bool = False,
    hiding: str = HIDING_RULE,
) -> tuple[ConflictConfig, ConflictConfig]:
    """Construct a matched conflict pair (theta_1, theta_2) for counterfactual / Delta J_oracle tests."""
    if mechanism == "mech1":
        c1 = build_conflict_scenario(
            level,
            "mech1",
            tau_priv=delays[0],
            delayed_role=delayed_role,
            mask_remote_partner_signals=mask_remote_partner_signals,
            fog_radius_tiles=fog_radius_tiles,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
        )
        c2 = build_conflict_scenario(
            level,
            "mech1",
            tau_priv=delays[1],
            delayed_role=c1.delayed_role,
            mask_remote_partner_signals=mask_remote_partner_signals,
            fog_radius_tiles=fog_radius_tiles,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
        )
        return c1, c2
    if mechanism == "mech2":
        c1 = build_conflict_scenario(
            level,
            "mech2",
            theta="A",
            mask_remote_partner_signals=mask_remote_partner_signals,
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
        )
        c2 = build_conflict_scenario(
            level,
            "mech2",
            theta="B",
            mask_remote_partner_signals=mask_remote_partner_signals,
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
        )
        return c1, c2
    if mechanism == "both":
        c1 = build_conflict_scenario(
            level,
            "both",
            tau_priv=delays[0],
            delayed_role=delayed_role,
            mask_remote_partner_signals=mask_remote_partner_signals,
            theta="A",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
        )
        c2 = build_conflict_scenario(
            level,
            "both",
            tau_priv=delays[1],
            delayed_role=c1.delayed_role,
            mask_remote_partner_signals=mask_remote_partner_signals,
            theta="B",
            fog_radius_tiles=fog_radius_tiles,
            flip_groups=flip_groups,
            seed=seed,
            allow_holdout=allow_holdout,
            hiding=hiding,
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


def _obs_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (bytes, bytearray)) and isinstance(b, (bytes, bytearray)):
        return bytes(a) == bytes(b)
    if hasattr(a, "shape") and hasattr(b, "shape") and hasattr(a, "tobytes") and hasattr(b, "tobytes"):
        return a.shape == b.shape and getattr(a, "dtype", None) == getattr(b, "dtype", None) and a.tobytes() == b.tobytes()
    return bool(a == b)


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
    """Check the four structural assumptions of ARCHITECTURE_V3.md §4.1. The caller supplies the optimal actions (3) and the
    returns (4); this function measures neither:

    1. identical_receiver_obs:        receiver visible history o_{<=t}^j is identical under theta_1 and theta_2,
                                      partner & remote signals are shielded, and Mech II flipped groups are fog-separated.
    2. distinct_sender_private_state: sender possesses distinct private states theta_1 != theta_2.
    3. divergent_optimal_actions:     optimal receiver actions differ: a*(theta_1) != a*(theta_2).
    4. no_low_cost_pooling:           oracle communication strictly beats Bayesian-strong no-comm
                                      (Delta J_oracle = J_oracle_comm - J_strong_no_comm > min_delta_j).
    """
    reasons: list[str] = []

    same_level = cfg_a.level == cfg_b.level
    if not same_level:
        reasons.append(f"level mismatch: {cfg_a.level} != {cfg_b.level}")

    same_setup = same_level and cfg_a.mechanism == cfg_b.mechanism and cfg_a.seed == cfg_b.seed

    # Axiom 1: identical receiver visible observation + structural shielding (zero side-channel leakage)
    shield_ok = same_setup and cfg_a.occlude_partner and cfg_b.occlude_partner
    if cfg_a.mechanism in ("mech1", "both"):
        shield_ok = shield_ok and cfg_a.masks_remote_signals and cfg_b.masks_remote_signals
    if cfg_a.mechanism in ("mech2", "both"):
        shield_ok = shield_ok and cfg_a.fog_enabled and cfg_b.fog_enabled
        flipped_union = set(cfg_a.flip_groups) | set(cfg_b.flip_groups)
        sidecar = _load_sidecar_optional(cfg_a.level) if same_level else None
        if sidecar is not None and flipped_union:
            fog_px = min(cfg_a.fog_radius_px, cfg_b.fog_radius_px)
            for g in flipped_union:
                dist = group_min_separation_px(sidecar, g)
                if dist is None or dist <= fog_px:
                    shield_ok = False
                    reasons.append(
                        f"axiom 1 failed: flipped group {g} separation {dist}px <= fog_radius {fog_px}px"
                    )
                    break

    ax1 = (
        shield_ok
        and receiver_obs_a is not None
        and receiver_obs_b is not None
        and _obs_equal(receiver_obs_a, receiver_obs_b)
    )
    if not ax1 and not any(r.startswith("axiom 1 failed:") for r in reasons):
        reasons.append("axiom 1 failed: receiver visible observations differ or partner/remote signals not shielded")

    # Axiom 2: distinct sender private state
    delay_a = (cfg_a.private_delay_fb, cfg_a.private_delay_wg)
    delay_b = (cfg_b.private_delay_fb, cfg_b.private_delay_wg)
    temporal = (
        cfg_a.mechanism in ("mech1", "both")
        and cfg_a.delayed_role == cfg_b.delayed_role
        and delay_a != delay_b
    )
    spatial = (
        cfg_a.mechanism in ("mech2", "both")
        and cfg_a.phase_theta != cfg_b.phase_theta
        and set(cfg_a.flip_groups) != set(cfg_b.flip_groups)
    )
    ax2 = same_setup and (temporal or spatial)
    if not ax2:
        reasons.append("axiom 2 failed: sender private states theta_1 and theta_2 are identical")

    # Axiom 3: divergent optimal receiver actions a*(theta_1) != a*(theta_2)
    ax3 = optimal_action_a is not None and optimal_action_b is not None and optimal_action_a != optimal_action_b
    if isinstance(optimal_action_a, (set, frozenset)) and isinstance(optimal_action_b, (set, frozenset)):
        ax3 = bool(optimal_action_a and optimal_action_b and optimal_action_a.isdisjoint(optimal_action_b))
    if not ax3:
        reasons.append("axiom 3 failed: optimal receiver actions do not diverge across private states")

    # Axiom 4: no low-cost pooling (Delta J_oracle > min_delta_j)
    delta_j: float | None = None
    if j_oracle_comm is not None and j_strong_no_comm is not None:
        delta_j = compute_delta_j_oracle(j_oracle_comm, j_strong_no_comm)
        ax4 = (
            not cfg_a.is_independent_control
            and 0.0 <= float(j_strong_no_comm) <= 1.0
            and 0.0 <= float(j_oracle_comm) <= 1.0
            and delta_j > float(min_delta_j)
        )
    else:
        ax4 = False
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
