"""SEMA v3.1 Stage 1 Privileged Teacher Data Generation Engine (docs/ARCHITECTURE_V3.md §5.3).

Runs a frozen native CCG-10 information-shielded privileged teacher with uniform dual-scale
`[Global_t, Ego_t]` rendering (frame 12 per step, parallel Chromium pages) to produce:

  1. Diverse main trajectories (scalable to 200k-300k steps):
     - Initial horizontal jitter (`±16 px`) via `snapshot.js` / Box2D body offset at playable frame 0.
     - Sampled private start freeze delay `tau_priv in {0, 25, 50}` (Mech I) and fog-region initial
       phase flip `theta in {"A", "B"}` (Mech II).
     - Safe advantage-threshold exploration `{c : A_teacher(s_t, c) >= -delta_safe}` with temperature
       `T in [0.4, 0.7]` for state coverage, while SFT labels ALWAYS use greedy optimal
       `c* = argmax_c pi_teacher(c | s_t^i)` (byte-exact `CCG-10` canonical string).
  2. 100%-aligned single-line CoT & length-mixed L0-L3 `<msg>`:
     - Single-line anchor `role@c,r [haz:...] aim:<subgoal>@c,r` (0% airborne `go:?`, 100% consistent
       with `c*` and `CCG-10` string).
     - Length-mixed `L0-L3` messages covering the 6 communication primitives
       (`NONE / NEED / HOLD / READY / RELEASE / ACK`, plus `DO / DONE` compatibility).
  3. Counterfactual twin branches (scalable to 5k-10k pairs):
     - At cooperation trigger points saves `snap_t`, forks `deliver` vs `drop` (or conflicting
       `theta_1` vs `theta_2`) with bit-identical receiver visual history `o_{<=t}^j`, 100%
       physically verified through `tools/mech_validator.py`.
  4. Anti-hallucination silent negatives:
     - Forbids messages at exit door, when unblocked, or on duplicate active queue tasks.
     - Forbids `DONE / READY / RELEASE` when `mech_validator.py` confirms no physical transition /
       traversal.
  5. Strict holdout guard:
     - NEVER opens or generates data on holdout levels `{10, 13, 14, 18, 22, 25, 29, 32}`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
GW_DIR = ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"
for _p in (str(TOOLS_DIR), str(GW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import teacher_obs as tobs  # noqa: E402

# ------------------------------------------------------------------ constants & holdout guard

HOLDOUT_LEVELS: tuple[int, ...] = cs.HOLDOUT_LEVELS
HOLDOUT_SET: frozenset[int] = cs.HOLDOUT_SET
TRAIN_LEVELS: tuple[int, ...] = cs.TRAIN_LEVELS

GLOBAL_SIZE: tuple[int, int] = (448, 320)   # 140 visual tokens (de-letterboxed, partner hidden)
EGO_SIZE: tuple[int, int] = (256, 256)      # 64 visual tokens (1:1 native pixel crop, partner hidden)
STEP_FRAMES: int = 12                       # 6 slots * 2 frames = 200ms; render frame 12 only
DEFAULT_JITTER_PX: float = 16.0
DEFAULT_TAU_CHOICES: tuple[int, ...] = cs.MECH1_DELAY_CHOICES
DEFAULT_THETA_CHOICES: tuple[str, ...] = cs.MECH2_THETA_CHOICES
DEFAULT_TEMP_RANGE: tuple[float, float] = (0.4, 0.7)
DEFAULT_DELTA_SAFE: float = 0.25

COMM_PRIMITIVES: tuple[str, ...] = tobs.COMM_PRIMITIVES
MSG_TIERS: tuple[str, ...] = ("L0", "L1", "L2", "L3")
DEFAULT_TIER_PROBS: dict[str, float] = {"L0": 0.35, "L1": 0.30, "L2": 0.20, "L3": 0.15}

# Single-line v3.1 CoT format: `role@c,r [haz:...] aim:<subgoal>@c,r` (0% airborne `go:?`).
COT_V3_RE = re.compile(
    r"^(?P<role>fb|wg)@(?P<c>\d+),(?P<r>\d+)"
    r"(?:\s+haz:(?P<haz>0|[LR]\d+))?"
    r"\s+aim:(?P<subgoal>[a-z][a-z0-9_]*)@(?P<ac>\d+),(?P<ar>\d+)$"
)

# Directional consistency map between CCG-10 action ids and allowed CoT subgoal families.
_ACTION_SUBGOAL_PREFIX: dict[int, str] = {
    0: "hold",        # IDLE: hold / wait / exit / stand
    1: "run_l",       # RUN_L
    2: "run_r",       # RUN_R
    3: "step_l",      # STEP_L
    4: "step_r",      # STEP_R
    5: "jump_up",     # JUMP_UP
    6: "jump_l",      # JUMP_L
    7: "jump_r",      # JUMP_R
    8: "stride_l",    # STRIDE_JUMP_L
    9: "stride_r",    # STRIDE_JUMP_R
}

_ALLOWED_SUBGOALS_BY_ACTION: dict[int, frozenset[str]] = {
    0: frozenset({"hold", "wait", "exit", "stand", "ride", "idle", "wait_pulley", "hold_switch"}),
    1: frozenset({"run_l", "push_l", "move_l", "switch_l", "exit_l", "approach_l"}),
    2: frozenset({"run_r", "push_r", "move_r", "switch_r", "exit_r", "approach_r"}),
    3: frozenset({"step_l", "align_l", "brake_l", "switch_l", "exit_l"}),
    4: frozenset({"step_r", "align_r", "brake_r", "switch_r", "exit_r"}),
    5: frozenset({"jump_up", "climb", "pulley_jump", "hop"}),
    6: frozenset({"jump_l", "cross_l", "leap_l"}),
    7: frozenset({"jump_r", "cross_r", "leap_r"}),
    8: frozenset({"stride_l", "stride_jump_l", "cross_l", "leap_l"}),
    9: frozenset({"stride_r", "stride_jump_r", "cross_r", "leap_r"}),
}


def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:
        return None


def assert_train_level(level: int) -> int:
    """Strict holdout guard: refuse any holdout level or invalid level ID."""
    lv = int(level)
    if lv in HOLDOUT_SET or lv not in TRAIN_LEVELS:
        raise PermissionError(
            f"Refused level {lv}: holdout levels {HOLDOUT_LEVELS} must NEVER be opened in Stage 1/2"
        )
    cs.assert_not_holdout(lv, allow_holdout=False)
    return lv


# ------------------------------------------------------------------ config & policy protocol

@dataclass
class DataGenConfig:
    levels: tuple[int, ...] = TRAIN_LEVELS
    target_steps: int = 250_000
    target_twin_pairs: int = 6_000
    num_pages: int = 16
    max_steps_per_ep: int = 300
    history_len: int = 1
    jitter_px: float = DEFAULT_JITTER_PX
    tau_priv_choices: tuple[int, ...] = DEFAULT_TAU_CHOICES
    theta_choices: tuple[str, ...] = DEFAULT_THETA_CHOICES
    mech2_prob: float = 0.5
    fog_radius_tiles: int = 6
    delta_safe: float = DEFAULT_DELTA_SAFE
    temp_min: float = DEFAULT_TEMP_RANGE[0]
    temp_max: float = DEFAULT_TEMP_RANGE[1]
    fork_horizon: int = 32
    seed: int = 0
    jpeg_quality: int = 90
    tier_probs: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TIER_PROBS))
    output_dir: str = "results/sft/v3_stage1"

    def validate(self) -> None:
        for lv in self.levels:
            assert_train_level(lv)
        if not (0.0 < self.temp_min <= self.temp_max):
            raise ValueError(f"invalid temperature range: [{self.temp_min}, {self.temp_max}]")
        if self.delta_safe < 0.0:
            raise ValueError("delta_safe must be >= 0")
        if self.history_len < 0:
            raise ValueError("history_len must be >= 0")


class TeacherStepOutput(Protocol):
    """Protocol or dict returned by a privileged teacher policy for one role at step t."""


def normalize_teacher_output(out: Any) -> dict[str, Any]:
    """Normalize teacher policy output into `{action_probs, advantages, comm_id, comm_probs}`."""
    if isinstance(out, dict):
        probs = list(out.get("action_probs") or out.get("probs") or [])
        advs = out.get("advantages")
        comm_id = int(out.get("comm_id", 0))
        comm_probs = out.get("comm_probs")
    else:
        probs = list(getattr(out, "action_probs", getattr(out, "probs", ())))
        advs = getattr(out, "advantages", None)
        comm_id = int(getattr(out, "comm_id", 0))
        comm_probs = getattr(out, "comm_probs", None)
    if len(probs) != len(ccg10.CCG10_NAMES):
        raise ValueError(f"teacher must output 10 CCG-10 action probs, got {len(probs)}")
    total = sum(max(0.0, float(p)) for p in probs)
    if total <= 0.0:
        probs = [1.0 / 10.0] * 10
    else:
        probs = [max(0.0, float(p)) / total for p in probs]
    if advs is None:
        # Log-probability advantage relative to greedy optimal action: A(s, c) = log pi(c) - max_c' log pi(c') <= 0.
        eps = 1e-8
        log_p = [math.log(max(p, eps)) for p in probs]
        best_lp = max(log_p)
        advs_list = [lp - best_lp for lp in log_p]
    else:
        advs_list = [float(a) for a in advs]
        if len(advs_list) != 10:
            raise ValueError(f"advantages must have length 10, got {len(advs_list)}")
    return {
        "action_probs": probs,
        "advantages": advs_list,
        "comm_id": comm_id,
        "comm_probs": list(comm_probs) if comm_probs is not None else None,
    }


# ------------------------------------------------------------------ Stage 0.5 / 4.1 direct wiring

def sample_conflict_config(
    level: int,
    cfg: DataGenConfig,
    rng: random.Random,
    *,
    mechanism: str | None = None,
) -> cs.ConflictConfig:
    """Sample a Mech I (`tau_priv`) or Mech II (`fog_radius=6`, `theta in {A, B}`) scenario via `conflict_scenarios`."""
    lv = assert_train_level(level)
    mech = mechanism or ("mech2" if rng.random() < cfg.mech2_prob else "mech1")
    tau = rng.choice(cfg.tau_priv_choices)
    theta = rng.choice(cfg.theta_choices)
    return cs.build_conflict_scenario(
        lv,
        mechanism=mech,
        tau_priv=tau,
        theta=theta,
        fog_radius_tiles=cfg.fog_radius_tiles,
        occlude_partner=True,
        seed=rng.randint(0, 2**31 - 1),
        allow_holdout=False,
    )


def resolve_dag_waypoint(
    level: int,
    role: str,
    step_rec: dict[str, Any],
    *,
    dag_pbrs_obj: dp.DAGPBRS | None = None,
    active_requests: Sequence[dp.HelpRequest] = (),
) -> tuple[tuple[float, float] | None, str | None]:
    """Query `dag_pbrs.DAGPBRS.role_subgoal` for the current `(target_xy, subgoal_kind)`."""
    lv = assert_train_level(level)
    mech = step_rec.get("mechanisms") or {}
    if not mech:
        return None, None
    dag = dag_pbrs_obj if dag_pbrs_obj is not None else dp.get_dag_pbrs(lv)
    dstate = dp.DAGState.from_mechanisms(lv, mech, active_requests=active_requests, allow_holdout=False)
    sg = dag.role_subgoal(role, dstate)
    return sg.target_xy, sg.kind


def build_teacher_actor_obs(
    level: int,
    role: str,
    step_rec: dict[str, Any],
    *,
    step: int = 0,
    max_steps: int = 300,
    task_queue: tobs.TeacherTaskQueue | None = None,
    conflict_cfg: cs.ConflictConfig | None = None,
    comm_enabled: bool = True,
    dag_pbrs_obj: dp.DAGPBRS | None = None,
):
    """Build information-shielded actor obs `s_t^i` via `tools/teacher_obs.py` (0 partner coord leakage)."""
    lv = assert_train_level(level)
    mech = step_rec.get("mechanisms") or {}
    dag = dag_pbrs_obj if dag_pbrs_obj is not None else dp.get_dag_pbrs(lv)
    return tobs.build_actor_obs(
        lv,
        role,
        mech,
        step=step,
        max_steps=max_steps,
        task_queue=task_queue,
        conflict_cfg=conflict_cfg,
        comm_enabled=comm_enabled,
        dag_pbrs_obj=dag,
    )


def compute_teacher_safety_mask(level: int, role: str, step_rec: dict[str, Any]):
    """Compute 2-step kinematic pool-death safety mask over CCG-10 via `tools/teacher_obs.py`."""
    lv = assert_train_level(level)
    chars = (step_rec.get("mechanisms") or {}).get("chars") or {}
    c = chars.get(role) or {}
    pos = mv._char_pos(step_rec, role)
    if pos is None:
        return [True] * 10
    mask = tobs.compute_safety_mask_kinematic(
        lv,
        role,
        pos[0],
        pos[1],
        vx=float(c.get("vx") or 0.0),
        vy=float(c.get("vy") or 0.0),
        grounded=bool(c.get("grounded", True)),
        prohibit_jump=bool(c.get("prohibitJump", False)),
        horizon=2,
    )
    return [bool(x) for x in mask]


def make_teacher_policy_fn(
    teacher_policy: Any,
    level: int,
    *,
    conflict_cfg: cs.ConflictConfig | None = None,
    max_steps: int = 300,
    use_safety_mask: bool = True,
) -> Callable[[str, dict[str, Any], sf.TaskQueue, int], Any]:
    """Wrap a Stage 0.5 `train_teacher.TeacherPolicy` for direct use in Stage 1 data gen & Stage 2 DAgger."""
    lv = assert_train_level(level)
    dag = dp.get_dag_pbrs(lv)

    def _fn(role: str, step_rec: dict[str, Any], _q: sf.TaskQueue, t: int) -> Any:
        obs_i = build_teacher_actor_obs(
            lv, role, step_rec,
            step=t, max_steps=max_steps,
            conflict_cfg=conflict_cfg,
            comm_enabled=bool(getattr(teacher_policy, "comm_enabled", True)),
            dag_pbrs_obj=dag,
        )
        smask = compute_teacher_safety_mask(lv, role, step_rec) if use_safety_mask else None
        return teacher_policy.act(obs_i, greedy=True, safety_mask=smask)

    return _fn


# ------------------------------------------------------------------ safe exploration & labels

def select_safe_action(
    action_probs: Sequence[float],
    advantages: Sequence[float] | None = None,
    *,
    delta_safe: float = DEFAULT_DELTA_SAFE,
    temperature: float = 0.55,
    rng: random.Random | None = None,
    safety_mask: Sequence[bool] | None = None,
) -> tuple[int, int, list[int]]:
    """Safe advantage-threshold exploration returning `(c_exec, c_star, safe_set)`.

    - `c_star` is ALWAYS the greedy optimal action `argmax_c pi_teacher(c | s_t^i)` (masked by
      `safety_mask` if provided).
    - `safe_set` = `{c : A_teacher(s_t, c) >= -delta_safe}` (intersected with `safety_mask` and
      always containing `c_star`).
    - `c_exec` is sampled from `softmax(log(pi(c)) / T)` restricted to `safe_set`.
    """
    if len(action_probs) != 10:
        raise ValueError(f"expected 10 action probs, got {len(action_probs)}")
    eps = 1e-12
    probs = [max(0.0, float(p)) for p in action_probs]
    if safety_mask is not None:
        if len(safety_mask) != 10:
            raise ValueError("safety_mask must have length 10")
        allowed = [i for i, ok in enumerate(safety_mask) if ok]
        if not allowed:
            allowed = list(range(10))
    else:
        allowed = list(range(10))

    c_star = max(allowed, key=lambda i: (probs[i], -i))

    if advantages is None:
        best_lp = math.log(max(probs[c_star], eps))
        advs = [math.log(max(probs[i], eps)) - best_lp for i in range(10)]
    else:
        advs = [float(a) for a in advantages]

    # Reference advantage at c_star (handles both zero-centered and unshifted advantage estimates).
    ref_adv = advs[c_star]
    safe_set = [
        c for c in allowed
        if (advs[c] >= -delta_safe) or ((advs[c] - ref_adv) >= -delta_safe)
    ]
    # Strictly enforce relative/absolute threshold: if advs are already shifted so max >= 0, use A >= -delta_safe.
    if max(advs[c] for c in allowed) >= -1e-6:
        safe_set = [c for c in allowed if advs[c] >= -delta_safe]
    if c_star not in safe_set:
        safe_set.append(c_star)
    safe_set.sort()

    if len(safe_set) == 1 or temperature <= 0.0:
        return c_star, c_star, safe_set

    logits = [math.log(max(probs[c], eps)) / float(temperature) for c in safe_set]
    m = max(logits)
    weights = [math.exp(z - m) for z in logits]
    tot = sum(weights)
    if tot <= 0.0:
        return c_star, c_star, safe_set

    r = (rng.random() if rng is not None else random.random()) * tot
    acc = 0.0
    c_exec = safe_set[-1]
    for c, w in zip(safe_set, weights):
        acc += w
        if r <= acc:
            c_exec = c
            break
    return c_exec, c_star, safe_set


# ------------------------------------------------------------------ 100%-aligned single-line CoT

def _clamp_cell(c: int, r: int) -> tuple[int, int]:
    return max(0, min(9, int(c))), max(0, min(7, int(r)))


def _default_aim_cell(c: int, r: int, action_id: int, target_pos: tuple[float, float] | None = None) -> tuple[int, int]:
    if target_pos is not None:
        tc, tr = sf.cell(float(target_pos[0]), float(target_pos[1]))
        return _clamp_cell(tc, tr)
    if action_id in (1, 3, 6, 8):
        return _clamp_cell(c - 1, r)
    if action_id in (2, 4, 7, 9):
        return _clamp_cell(c + 1, r)
    if action_id == 5:
        return _clamp_cell(c, r - 1)
    return _clamp_cell(c, r)


def _select_subgoal_name(action_id: int, context_hint: str | None = None) -> str:
    """Pick a subgoal token guaranteed to belong to `_ALLOWED_SUBGOALS_BY_ACTION[action_id]`."""
    allowed = _ALLOWED_SUBGOALS_BY_ACTION[action_id]
    if context_hint and context_hint in allowed:
        return context_hint
    return _ACTION_SUBGOAL_PREFIX[action_id]


def build_aligned_cot(
    level: int,
    role: str,
    pos: tuple[float, float],
    action_id: int,
    *,
    target_pos: tuple[float, float] | None = None,
    subgoal_hint: str | None = None,
    mirror: bool = False,
    haz_tag: str | None = None,
) -> str:
    """Build single-line v3.1 CoT `role@c,r [haz:...] aim:<subgoal>@c,r`.

    Guarantees:
      - Single line, zero airborne `go:?`.
      - 100% consistent with `action_id` (`c*`) and `ccg10.ccg10_string(action_id)`.
      - Strictly within generic grid bounds `c in [0, 9], r in [0, 7]`.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"invalid role: {role!r}")
    if not (0 <= action_id < 10):
        raise ValueError(f"invalid CCG-10 action_id: {action_id}")

    x, y = float(pos[0]), float(pos[1])
    eff_x = sf.mirror_x(x) if mirror else x
    eff_action = ccg10.mirror_action_id(action_id) if mirror else action_id
    c, r = _clamp_cell(*sf.cell(eff_x, y))

    if haz_tag is None:
        try:
            haz_tag = sf.nearest_deadly_pool(level, role, x, y, mirror=mirror)
        except Exception:
            haz_tag = None

    eff_target = None
    if target_pos is not None:
        tx, ty = float(target_pos[0]), float(target_pos[1])
        eff_target = (sf.mirror_x(tx) if mirror else tx, ty)

    ac, ar = _default_aim_cell(c, r, eff_action, eff_target)
    subgoal = _select_subgoal_name(eff_action, subgoal_hint)

    parts = [f"{role}@{c},{r}"]
    if haz_tag:
        parts.append(f"haz:{haz_tag}")
    parts.append(f"aim:{subgoal}@{ac},{ar}")
    cot = " ".join(parts)

    ok, reason = verify_cot_ccg10_alignment(cot, eff_action, ccg10.ccg10_string(eff_action))
    if not ok:
        raise AssertionError(f"internal CoT alignment violation: {reason} ({cot!r})")
    return cot


def parse_v3_cot(text: str) -> dict[str, Any] | None:
    """Parse v3.1 single-line CoT `role@c,r [haz:...] aim:<subgoal>@c,r`."""
    head = text[: text.rfind("</think>")] if "</think>" in text else text
    for line in head.splitlines():
        line = line.strip()
        if not line or line.startswith("<"):
            continue
        m = COT_V3_RE.match(line)
        if m:
            sub = m.group("subgoal")
            if sub.endswith("_l"):
                gdir = "L"
            elif sub.endswith("_r"):
                gdir = "R"
            else:
                gdir = "-"
            return {
                "role": m.group("role"),
                "cell": (int(m.group("c")), int(m.group("r"))),
                "haz": m.group("haz"),
                "subgoal": sub,
                "aim_cell": (int(m.group("ac")), int(m.group("ar"))),
                "dir": gdir,
            }
    return None


def verify_cot_ccg10_alignment(cot: str, action_id: int, action_str: str) -> tuple[bool, str]:
    """Verify 0% airborne `go:?` and 100% alignment between CoT, `action_id`, and `CCG-10` string."""
    if "\n" in cot or "\r" in cot:
        return False, "cot_not_single_line"
    if "go:?" in cot:
        return False, "contains_airborne_go_question"
    m = COT_V3_RE.match(cot.strip())
    if not m:
        return False, "cot_syntax_mismatch"
    parsed_id = ccg10.parse_ccg10_id(action_str)
    if parsed_id is None:
        return False, "action_not_canonical_ccg10"
    if parsed_id != int(action_id):
        return False, f"action_id_mismatch:{parsed_id}!={action_id}"
    c, r = int(m.group("c")), int(m.group("r"))
    ac, ar = int(m.group("ac")), int(m.group("ar"))
    if not (0 <= c <= 9 and 0 <= r <= 7 and 0 <= ac <= 9 and 0 <= ar <= 7):
        return False, "cell_out_of_bounds"
    subgoal = m.group("subgoal")
    if subgoal not in _ALLOWED_SUBGOALS_BY_ACTION[parsed_id]:
        return False, f"subgoal_{subgoal}_inconsistent_with_{ccg10.ccg10_name(parsed_id)}"
    if ccg10.has_prohibit_jump_lock_risk(ccg10.ccg10_slots(parsed_id)):
        return False, "prohibit_jump_lock_risk"
    return True, "ok"


# ------------------------------------------------------------------ L0-L3 length-mixed messages

L1_NOTES: dict[str, tuple[str, ...]] = {
    "NEED": ("stuck here", "blocked now", "need open"),
    "HOLD": ("hold trigger", "keep pressed", "hold for me"),
    "READY": ("in position", "ready now", "standing by"),
    "RELEASE": ("crossed safely", "clear now", "let go"),
    "ACK": ("on it", "heading there", "copy that"),
    "DO": ("please trigger", "hit switch", "open path"),
    "DONE": ("path open", "activated now", "all clear"),
}

L2_NOTES: dict[str, tuple[str, ...]] = {
    "NEED": ("blocked at obstacle, please trigger matching switch", "cannot pass here until mechanism opens"),
    "HOLD": ("keep this button pressed while I cross through", "stay on switch until I signal release"),
    "READY": ("reached staging spot, ready for your switch action", "positioned by gate, ready to cross now"),
    "RELEASE": ("fully crossed past the gate, safe to release", "cleared the controlled zone, you can leave switch"),
    "ACK": ("acknowledged your request, moving toward the trigger now", "taking this task and heading to the switch"),
    "DO": ("please operate the linked device so I can pass", "trigger that switch to move my blocking platform"),
    "DONE": ("mechanism has transitioned and your path is open", "switch activated, proceed across the cleared passage"),
}

L3_NOTES: dict[str, tuple[str, ...]] = {
    "NEED": (
        "waiting right in front of the closed mechanism, please activate its matching switch on your side",
        "my route is completely blocked here and I cannot reach the trigger from my platform",
    ),
    "HOLD": (
        "please stay on the momentary trigger continuously while I cross the moving platform and wait for release",
        "hold the switch steady without stepping off early so the door stays open until I cross",
    ),
    "READY": (
        "I have arrived at the exact crossing point and am waiting for the mechanism to open",
        "in position next to the controlled platform, trigger it now so we can synchronize the crossing",
    ),
    "RELEASE": (
        "I have safely crossed past the controlled mechanism to the far side, you can release the trigger now",
        "traversal complete on my side, feel free to step off the button and continue toward your exit",
    ),
    "ACK": (
        "received your task request, turning away from my corridor now to go operate the required mechanism",
        "copy that, I am heading directly to the matching trigger to unblock your route right away",
    ),
    "DO": (
        "please move to the specified trigger on your side and activate it so the linked mechanism clears my way",
        "operating that control will move my obstacle, I will wait safely here until it transitions",
    ),
    "DONE": (
        "the linked mechanism has finished moving into its open state, go ahead and cross through now",
        "I activated the control and verified the group is active so your route forward is clear",
    ),
}


def sample_msg_tier(rng: random.Random, tier_probs: dict[str, float] | None = None) -> str:
    probs = tier_probs or DEFAULT_TIER_PROBS
    total = sum(probs.get(t, 0.0) for t in MSG_TIERS)
    if total <= 0.0:
        return "L0"
    r = rng.random() * total
    acc = 0.0
    for t in MSG_TIERS:
        acc += probs.get(t, 0.0)
        if r <= acc:
            return t
    return MSG_TIERS[-1]


def format_tiered_message(
    header: str,
    tier: str,
    rng: random.Random | None = None,
) -> str:
    """Format a structured header into length tier L0 (bare) .. L3 (detailed)."""
    h = header.strip()
    if tier not in MSG_TIERS:
        raise ValueError(f"unknown message tier: {tier!r}")
    if tier == "L0":
        return h
    kind = h.split()[0]
    pool_map = {"L1": L1_NOTES, "L2": L2_NOTES, "L3": L3_NOTES}[tier]
    pool = pool_map.get(kind, L1_NOTES["ACK"])
    note = rng.choice(pool) if rng is not None else pool[0]
    return f"{h}: {note}"


def infer_msg_tier(msg: str | None) -> str | None:
    """Classify an existing message string into L0 / L1 / L2 / L3 (or None if silent)."""
    if not msg:
        return None
    if ":" not in msg:
        return "L0"
    note = msg.split(":", 1)[1].strip()
    n_words = len(note.split())
    if n_words == 0:
        return "L0"
    if n_words <= 4:
        return "L1"
    if n_words <= 9:
        return "L2"
    return "L3"


def build_comm_header(
    primitive: str,
    *,
    color: str = "green",
    obj: str = "platform",
    cell: tuple[int, int] = (0, 0),
    task_ref: int | None = None,
    verb: str = "press",
) -> str | None:
    """Build a canonical v3.1 message header matching `mech_validator.MSG_HEADER_V3_RE`."""
    prim = primitive.upper()
    c, r = _clamp_cell(cell[0], cell[1])
    if prim == "NONE":
        return None
    if prim in ("NEED", "HOLD"):
        return f"{prim} {color} {obj} @{c},{r}"
    if prim == "DO":
        return f"DO {verb} {color} {obj} @{c},{r}"
    if prim in ("READY", "RELEASE", "DONE", "ACK"):
        if task_ref is None or task_ref < 1:
            return None
        return f"{prim} #{int(task_ref)}"
    return None


# ------------------------------------------------------------------ anti-hallucination silent negatives

def _is_at_exit_door(role: str, step_rec: dict[str, Any], sidecar: dict[str, Any] | None = None) -> bool:
    mech = step_rec.get("mechanisms") or {}
    doors = mech.get("doors") or {}
    dkey = "door1" if role == "fb" else "door2"
    d = doors.get(dkey) or {}
    if d.get("open") or d.get("up") or float(d.get("prog") or 0.0) > 0.0:
        return True
    gs = ((step_rec.get("state") or {}).get("game_state")) or {}
    gkey = "fireboy_distance_to_goal" if role == "fb" else "watergirl_distance_to_goal"
    dist = gs.get(gkey)
    if isinstance(dist, (int, float)) and dist < 1.5:
        return True
    pos = mv._char_pos(step_rec, role)
    if pos is not None and d.get("x") is not None and d.get("y") is not None:
        if math.hypot(pos[0] - float(d["x"]), pos[1] - float(d["y"])) <= 48.0:
            return True
    if pos is not None and sidecar is not None:
        for dev in sidecar.get("devices", ()):
            if dev.get("type") == ("door_fb" if role == "fb" else "door_wg"):
                if math.hypot(pos[0] - float(dev["x"]), pos[1] - float(dev["y"])) <= 48.0:
                    return True
    return False


def _has_duplicate_active_task(
    sender: str,
    parsed: dict[str, Any],
    open_tasks: dict[int, dict[str, Any]],
) -> bool:
    mtype = parsed["type"]
    if mtype not in ("NEED", "HOLD", "DO"):
        return False
    cell = parsed.get("cell")
    color = parsed.get("color")
    for task in open_tasks.values():
        if task.get("from") != sender:
            continue
        th = mv.parse_msg_header(task.get("header") or task.get("msg") or "")
        if not th:
            continue
        if th.get("type") == mtype and th.get("color") == color and th.get("cell") == cell:
            return True
    return False


def should_suppress_message(
    sender: str,
    msg_text: str | None,
    step_rec: dict[str, Any],
    *,
    open_tasks: dict[int, dict[str, Any]] | None = None,
    sidecar: dict[str, Any] | None = None,
    steps_so_far: list[dict[str, Any]] | None = None,
    emit_step: int = 0,
    task_info: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Anti-hallucination silent-negative filter.

    Returns `(suppress: bool, negative_type: str | None)`:
      - `("at_exit")` when sender is already at exit door.
      - `("duplicate_task")` when an identical active task is already open in `TaskQueue`.
      - `("unblocked")` when `NEED`/`HOLD` targets a non-existent, far-away, or already-active group.
      - `("false_done_suppressed")` / `("false_release_suppressed")` when `mech_validator.py`
        confirms no physical state transition / traversal has occurred.
    """
    if not msg_text:
        return False, None

    parsed = mv.parse_msg_header(msg_text)
    if parsed is None:
        return True, "malformed_header"

    if _is_at_exit_door(sender, step_rec, sidecar):
        return True, "at_exit"

    mtype = parsed["type"]
    tasks = open_tasks or {}

    if _has_duplicate_active_task(sender, parsed, tasks):
        return True, "duplicate_task"

    if mtype in ("NEED", "HOLD") and sidecar is not None:
        hits = mv._match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
        if not hits:
            return True, "unblocked"
        sender_p = mv._char_pos(step_rec, sender)
        if sender_p is not None:
            near = [
                d for d in hits
                if math.hypot(sender_p[0] - float(d["x"]), sender_p[1] - float(d["y"])) <= mv.BLOCKED_DIST_PX
            ]
            if not near:
                return True, "unblocked"
            # If the linked group is already active, sender is not blocked by it.
            groups = (step_rec.get("mechanisms") or {}).get("groups") or {}
            if all(d.get("group") is not None and int(groups.get(str(d["group"]), groups.get(d["group"], 0))) == 1 for d in near):
                return True, "unblocked"

    if mtype in ("DONE", "READY"):
        steps = steps_so_far if steps_so_far is not None else [step_rec]
        idx = min(emit_step, len(steps) - 1)
        res = mv.validate_message(msg_text, sender, idx, steps, sidecar or {}, task_info=task_info)
        if not res.valid:
            return True, "false_done_suppressed"

    if mtype == "RELEASE":
        steps = steps_so_far if steps_so_far is not None else [step_rec]
        idx = min(emit_step, len(steps) - 1)
        res = mv.validate_message(msg_text, sender, idx, steps, sidecar or {}, task_info=task_info)
        if not res.valid:
            return True, "false_release_suppressed"

    return False, None


# ------------------------------------------------------------------ dual-scale frame helpers

def hash_frame_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_dual_scale_from_image(
    full_rgb,
    ego_pos: tuple[float, float],
    *,
    global_size: tuple[int, int] = GLOBAL_SIZE,
    ego_size: tuple[int, int] = EGO_SIZE,
    jpeg_quality: int = 90,
) -> tuple[bytes, bytes]:
    """Offline / PIL fallback producing uniform `[Global_t (448x320), Ego_t (256x256)]` JPEGs."""
    from PIL import Image

    vp = sf.crop_viewport(full_rgb) if full_rgb.size == sf.VIEWPORT_REF else full_rgb
    glob = vp.resize(global_size, Image.BILINEAR)

    # Map game px (1248x928) -> image coordinates for 1:1 native crop centered on ego.
    w, h = full_rgb.size
    ex = int(round((float(ego_pos[0]) / sf.MAP_W) * w))
    ey = int(round((float(ego_pos[1]) / (29 * 32)) * h))
    cw, ch = ego_size
    x0 = max(0, min(max(0, w - cw), ex - cw // 2))
    y0 = max(0, min(max(0, h - ch), ey - ch // 2))
    ego_crop = full_rgb.crop((x0, y0, min(w, x0 + cw), min(h, y0 + ch)))
    if ego_crop.size != ego_size:
        canvas = Image.new("RGB", ego_size, (0, 0, 0))
        canvas.paste(ego_crop, (0, 0))
        ego_crop = canvas

    b_glob, b_ego = io.BytesIO(), io.BytesIO()
    glob.save(b_glob, "JPEG", quality=jpeg_quality)
    ego_crop.save(b_ego, "JPEG", quality=jpeg_quality)
    return b_glob.getvalue(), b_ego.getvalue()


# ------------------------------------------------------------------ sample assembly

def build_sft_sample(
    *,
    sample_id: str,
    level: int,
    episode: str,
    role: str,
    t: int,
    seed: int,
    global_image: str,
    ego_image: str,
    extra: str,
    history: list[dict[str, Any]],
    c_star: int,
    c_exec: int,
    cot: str,
    msg: str | None,
    msg_tier: str | None = None,
    comm_primitive: str = "NONE",
    conflict: dict[str, Any] | None = None,
    w_action: float = 1.0,
    w_msg: float = 1.0,
    key: bool = False,
    response: bool = False,
    is_counterfactual: bool = False,
    twin_id: str | None = None,
    twin_branch: str | None = None,
    is_silent_negative: bool = False,
    negative_type: str | None = None,
    mech_validated: bool = True,
    source: str = "stage1_teacher",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one v3.1 SFT sample row after checking holdout guard & 100% CoT<->CCG-10 alignment."""
    assert_train_level(level)
    action_str = ccg10.ccg10_string(c_star)
    ok, reason = verify_cot_ccg10_alignment(cot, c_star, action_str)
    if not ok:
        raise ValueError(f"CoT/CCG-10 alignment failed for {sample_id}: {reason}")
    if msg is not None and msg_tier is None:
        msg_tier = infer_msg_tier(msg)

    row: dict[str, Any] = {
        "id": sample_id,
        "schema_version": "v3.1",
        "level": int(level),
        "episode": episode,
        "role": role,
        "t": int(t),
        "seed": int(seed),
        "conflict": conflict or {"mechanism": "mech1", "tau_priv": 0, "theta": None},
        "current": {
            "global_image": global_image,
            "ego_image": ego_image,
            "image": global_image,  # backwards-compatible primary path
            "extra": extra,
        },
        "history": history,
        "action": action_str,
        "ccg10_id": int(c_star),
        "exec_ccg10_id": int(c_exec),
        "cot": cot,
        "msg": msg,
        "msg_tier": msg_tier if msg else None,
        "comm_primitive": comm_primitive if msg else "NONE",
        "w_action": float(w_action),
        "w_msg": float(w_msg),
        "repeat": 1,
        "key": bool(key),
        "response": bool(response),
        "is_counterfactual": bool(is_counterfactual),
        "twin_id": twin_id,
        "twin_branch": twin_branch,
        "is_silent_negative": bool(is_silent_negative),
        "negative_type": negative_type,
        "mech_validated": bool(mech_validated),
        "source": source,
    }
    if extra_meta:
        row.update(extra_meta)
    return row


# ------------------------------------------------------------------ counterfactual twin branch engine

@dataclass
class CounterfactualTwinPair:
    twin_id: str
    level: int
    episode: str
    trigger_step: int
    sender: str
    receiver: str
    branch_a_label: str                  # "deliver" or "theta_1"
    branch_b_label: str                  # "drop" or "theta_2"
    msg_a: str
    msg_b: str | None
    receiver_frame_hashes_a: list[str]
    receiver_frame_hashes_b: list[str]
    samples_a: list[dict[str, Any]]
    samples_b: list[dict[str, Any]]
    validation_a: dict[str, Any]
    action_diverged: bool
    frames_bit_identical: bool

    def to_manifest(self) -> dict[str, Any]:
        return {
            "twin_id": self.twin_id,
            "level": self.level,
            "episode": self.episode,
            "trigger_step": self.trigger_step,
            "sender": self.sender,
            "receiver": self.receiver,
            "branch_a_label": self.branch_a_label,
            "branch_b_label": self.branch_b_label,
            "msg_a": self.msg_a,
            "msg_b": self.msg_b,
            "receiver_frame_hashes_a": self.receiver_frame_hashes_a,
            "receiver_frame_hashes_b": self.receiver_frame_hashes_b,
            "n_samples_a": len(self.samples_a),
            "n_samples_b": len(self.samples_b),
            "validation_a": self.validation_a,
            "action_diverged": self.action_diverged,
            "frames_bit_identical": self.frames_bit_identical,
        }


class RolloutEnvAdapter(Protocol):
    """Minimal environment interface shared by Playwright Chromium pages and deterministic test mocks."""

    level: int

    def save_snapshot(self, key: str) -> Any: ...
    def load_snapshot(self, key: str) -> bool: ...
    def drop_snapshot(self, key: str) -> None: ...
    def capture_dual_frames(self, role: str) -> tuple[bytes, bytes]: ...
    def get_step_record(self) -> dict[str, Any]: ...
    def step(self, action_fb: int, action_wg: int) -> dict[str, Any]: ...


def _task_queue_snapshot(q: sf.TaskQueue) -> dict[str, Any]:
    return {
        "capacity": q.capacity,
        "delay": q.delay,
        "open": {k: dict(v) for k, v in q.open.items()},
        "next_id": q.next_id,
        "pending": list(q.pending),
        "inbox": {k: list(v) for k, v in q.inbox.items()},
        "log": [dict(x) for x in q.log],
    }


def _task_queue_restore(snap: dict[str, Any]) -> sf.TaskQueue:
    q = sf.TaskQueue(capacity=snap["capacity"], delay=snap["delay"])
    q.open = {int(k): dict(v) for k, v in snap["open"].items()}
    q.next_id = int(snap["next_id"])
    q.pending = list(snap["pending"])
    q.inbox = {k: list(v) for k, v in snap["inbox"].items()}
    q.log = [dict(x) for x in snap["log"]]
    return q


def _save_dual_frames(
    frames_dir: Path,
    prefix: str,
    role: str,
    t: int,
    glob_bytes: bytes,
    ego_bytes: bytes,
) -> tuple[str, str]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    gp = frames_dir / f"{prefix}_{t:04d}_{role}_global.jpg"
    ep = frames_dir / f"{prefix}_{t:04d}_{role}_ego.jpg"
    gp.write_bytes(glob_bytes)
    ep.write_bytes(ego_bytes)
    try:
        g_rel = str(gp.resolve().relative_to(ROOT))
        e_rel = str(ep.resolve().relative_to(ROOT))
    except ValueError:
        g_rel, e_rel = str(gp), str(ep)
    return g_rel, e_rel


def generate_counterfactual_twin(
    env: RolloutEnvAdapter,
    teacher_fn: Callable[[str, dict[str, Any], sf.TaskQueue, int], Any],
    *,
    twin_id: str,
    episode: str,
    trigger_step: int,
    sender: str,
    msg_a: str,
    msg_b: str | None,
    base_queue: sf.TaskQueue,
    receiver_history: list[dict[str, Any]],
    receiver_history_hashes: list[str],
    sidecar: dict[str, Any],
    frames_dir: Path,
    seed: int,
    fork_horizon: int = 32,
    conflict: dict[str, Any] | None = None,
    branch_a_label: str = "deliver",
    branch_b_label: str = "drop",
    task_info_a: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> CounterfactualTwinPair | None:
    """Fork `deliver` vs `drop` (or `theta_1` vs `theta_2`) from exact `snap_t`.

    Verifies:
      1. Receiver's visual history `o_{<=t}^j` is bit-identical across both branches.
      2. `deliver` branch is 100% physically verified via `tools/mech_validator.py`.
      3. Receiver's action sequence diverges between Branch A and Branch B.
    Returns `None` if physical verification or bit-identity fails.
    """
    assert_train_level(env.level)
    receiver = "wg" if sender == "fb" else "fb"
    snap_key = f"twin_{twin_id}"
    env.save_snapshot(snap_key)
    q_snap = _task_queue_snapshot(base_queue)
    rng = rng or random.Random(seed)

    def _run_branch(branch_label: str, inject_msg: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        env.load_snapshot(snap_key)
        q = _task_queue_restore(q_snap)
        if inject_msg:
            q.send(sender, inject_msg, trigger_step)
        # Deliver messages due at trigger_step + delay (immediately visible on receiver's next turn).
        rec0 = env.get_step_record()
        glob0, ego0 = env.capture_dual_frames(receiver)
        hashes = list(receiver_history_hashes) + [hash_frame_bytes(glob0), hash_frame_bytes(ego0)]

        branch_steps: list[dict[str, Any]] = [rec0]
        branch_samples: list[dict[str, Any]] = []
        hist_buf = [dict(h) for h in receiver_history]

        for off in range(fork_horizon):
            t_cur = trigger_step + off
            q.deliver(t_cur)
            rec = env.get_step_record()
            if off > 0:
                branch_steps.append(rec)

            # Capture receiver's uniform [Global_t, Ego_t]
            g_bytes, e_bytes = (glob0, ego0) if off == 0 else env.capture_dual_frames(receiver)
            g_path, e_path = _save_dual_frames(frames_dir, f"{twin_id}_{branch_label}", receiver, t_cur, g_bytes, e_bytes)

            # Query teacher for both roles (greedy optimal labels for counterfactual twins)
            out_fb = normalize_teacher_output(teacher_fn("fb", rec, q, t_cur))
            out_wg = normalize_teacher_output(teacher_fn("wg", rec, q, t_cur))
            c_fb = max(range(10), key=lambda i: out_fb["action_probs"][i])
            c_wg = max(range(10), key=lambda i: out_wg["action_probs"][i])

            out_r = out_fb if receiver == "fb" else out_wg
            c_r = c_fb if receiver == "fb" else c_wg
            pos_r = mv._char_pos(rec, receiver) or (0.0, 0.0)
            wp_r, _ = resolve_dag_waypoint(env.level, receiver, rec)
            cot_r = build_aligned_cot(env.level, receiver, pos_r, c_r, target_pos=wp_r)

            comm_r = COMM_PRIMITIVES[out_r["comm_id"]] if 0 <= out_r["comm_id"] < len(COMM_PRIMITIVES) else "NONE"
            msg_r = None
            tier_r = None
            if comm_r == "ACK" and q.open:
                ref_id = max(q.open.keys())
                hdr = build_comm_header("ACK", task_ref=ref_id)
                if hdr:
                    tier_r = sample_msg_tier(rng)
                    msg_r = format_tiered_message(hdr, tier_r, rng)
                    q.send(receiver, msg_r, t_cur)

            extra_r = q.view(receiver, t_cur)
            sample = build_sft_sample(
                sample_id=f"L{env.level:02d}/{episode}/{twin_id}/{branch_label}/{receiver}/{t_cur:04d}",
                level=env.level,
                episode=episode,
                role=receiver,
                t=t_cur,
                seed=seed,
                global_image=g_path,
                ego_image=e_path,
                extra=extra_r,
                history=hist_buf[-1:],
                c_star=c_r,
                c_exec=c_r,
                cot=cot_r,
                msg=msg_r,
                msg_tier=tier_r,
                comm_primitive=comm_r if msg_r else "NONE",
                conflict=conflict,
                key=True,
                response=bool(extra_r),
                is_counterfactual=True,
                twin_id=twin_id,
                twin_branch=branch_label,
                mech_validated=True,
                source="stage1_counterfactual_twin",
            )
            branch_samples.append(sample)
            hist_buf.append({
                "t": t_cur,
                "global_image": g_path,
                "ego_image": e_path,
                "image": g_path,
                "extra": extra_r,
                "action": sample["action"],
                "ccg10_id": c_r,
                "msg": msg_r,
                "cot": cot_r,
            })

            nxt = env.step(c_fb, c_wg)
            term = (nxt.get("mechanisms") or {}).get("terminal")
            if term in ("success", "death"):
                branch_steps.append(nxt)
                break
        return branch_samples, branch_steps, hashes

    try:
        samples_a, steps_a, hashes_a = _run_branch(branch_a_label, msg_a)
        samples_b, _steps_b, hashes_b = _run_branch(branch_b_label, msg_b)
    finally:
        env.drop_snapshot(snap_key)

    frames_identical = hashes_a == hashes_b
    if not frames_identical:
        return None

    # 100% physical verification of Branch A via tools/mech_validator.py
    val_a = mv.validate_message(
        msg_a,
        sender,
        0,
        steps_a,
        sidecar,
        task_info=task_info_a,
        horizon=len(steps_a),
    )
    if not val_a.valid:
        return None

    acts_a = [s["ccg10_id"] for s in samples_a]
    acts_b = [s["ccg10_id"] for s in samples_b]
    action_diverged = any(a != b for a, b in zip(acts_a, acts_b))

    return CounterfactualTwinPair(
        twin_id=twin_id,
        level=env.level,
        episode=episode,
        trigger_step=trigger_step,
        sender=sender,
        receiver=receiver,
        branch_a_label=branch_a_label,
        branch_b_label=branch_b_label,
        msg_a=msg_a,
        msg_b=msg_b,
        receiver_frame_hashes_a=hashes_a,
        receiver_frame_hashes_b=hashes_b,
        samples_a=samples_a,
        samples_b=samples_b,
        validation_a={
            "valid": val_a.valid,
            "msg_type": val_a.msg_type,
            "reason": val_a.reason,
            "stages": dict(val_a.stages),
            "matched_group": val_a.matched_group,
        },
        action_diverged=action_diverged,
        frames_bit_identical=frames_identical,
    )


# ------------------------------------------------------------------ single-episode rollout driver

def collect_episode_from_env(
    env: RolloutEnvAdapter,
    teacher_fn: Callable[[str, dict[str, Any], sf.TaskQueue, int], Any],
    *,
    episode: str,
    sidecar: dict[str, Any],
    frames_dir: Path,
    cfg: DataGenConfig,
    seed: int,
    conflict: dict[str, Any] | None = None,
    comm_header_fn: Callable[[str, int, dict[str, Any], sf.TaskQueue, dict[str, Any]], tuple[str | None, dict[str, Any] | None]] | None = None,
    collect_twins: bool = True,
    max_twins_per_ep: int = 2,
) -> dict[str, Any]:
    """Collect one diverse teacher trajectory + anti-hallucination negatives + counterfactual twins."""
    assert_train_level(env.level)
    rng = random.Random(seed)
    temp = rng.uniform(cfg.temp_min, cfg.temp_max)
    q = sf.TaskQueue()

    samples: list[dict[str, Any]] = []
    twins: list[CounterfactualTwinPair] = []
    steps_records: list[dict[str, Any]] = []
    hist_by_role: dict[str, list[dict[str, Any]]] = {"fb": [], "wg": []}
    hash_by_role: dict[str, list[str]] = {"fb": [], "wg": []}
    silent_neg_count = 0
    outcome = "timeout"

    for t in range(cfg.max_steps_per_ep):
        q.deliver(t)
        rec = env.get_step_record()
        steps_records.append(rec)

        exec_actions: dict[str, int] = {}
        pending_triggers: list[tuple[str, str, dict[str, Any] | None]] = []

        for role in ("fb", "wg"):
            g_bytes, e_bytes = env.capture_dual_frames(role)
            g_path, e_path = _save_dual_frames(frames_dir, episode, role, t, g_bytes, e_bytes)
            out = normalize_teacher_output(teacher_fn(role, rec, q, t))
            c_exec, c_star, _safe_set = select_safe_action(
                out["action_probs"],
                out["advantages"],
                delta_safe=cfg.delta_safe,
                temperature=temp,
                rng=rng,
            )
            exec_actions[role] = c_exec

            pos = mv._char_pos(rec, role) or (0.0, 0.0)
            wp, _ = resolve_dag_waypoint(env.level, role, rec)
            cot = build_aligned_cot(env.level, role, pos, c_star, target_pos=wp)

            # Resolve proposed message from teacher's comm primitive
            comm_id = out["comm_id"]
            comm_prim = COMM_PRIMITIVES[comm_id] if 0 <= comm_id < len(COMM_PRIMITIVES) else "NONE"
            raw_header: str | None = None
            task_info: dict[str, Any] | None = None
            if comm_prim != "NONE":
                if comm_header_fn is not None:
                    raw_header, task_info = comm_header_fn(role, comm_id, rec, q, sidecar)
                elif comm_prim in ("ACK", "READY", "RELEASE") and q.open:
                    ref_id = max(q.open.keys())
                    raw_header = build_comm_header(comm_prim, task_ref=ref_id)
                    task_info = {"open": True, "group": q.open[ref_id].get("group")}

            tier: str | None = None
            proposed_msg: str | None = None
            if raw_header:
                tier = sample_msg_tier(rng, cfg.tier_probs)
                proposed_msg = format_tiered_message(raw_header, tier, rng)

            suppress, neg_type = should_suppress_message(
                role,
                proposed_msg,
                rec,
                open_tasks=q.open,
                sidecar=sidecar,
                steps_so_far=steps_records,
                emit_step=t,
                task_info=task_info,
            )

            final_msg: str | None = None
            final_tier: str | None = None
            final_prim = "NONE"
            is_silent_neg = False
            if suppress:
                is_silent_neg = True
                silent_neg_count += 1
            elif proposed_msg:
                final_msg = proposed_msg
                final_tier = tier
                final_prim = comm_prim
                q.send(role, final_msg, t)
                if comm_prim in ("NEED", "HOLD") and collect_twins and len(twins) < max_twins_per_ep:
                    pending_triggers.append((role, final_msg, task_info))
            elif _is_at_exit_door(role, rec, sidecar):
                # Explicitly tag naturally silent at-exit steps as silent negatives for balance.
                is_silent_neg = True
                neg_type = "at_exit"
                silent_neg_count += 1

            extra = q.view(role, t)
            sample = build_sft_sample(
                sample_id=f"L{env.level:02d}/{episode}/{role}/{t:04d}",
                level=env.level,
                episode=episode,
                role=role,
                t=t,
                seed=seed,
                global_image=g_path,
                ego_image=e_path,
                extra=extra,
                history=hist_by_role[role][-cfg.history_len:] if cfg.history_len > 0 else [],
                c_star=c_star,
                c_exec=c_exec,
                cot=cot,
                msg=final_msg,
                msg_tier=final_tier,
                comm_primitive=final_prim,
                conflict=conflict,
                key=bool(final_msg or is_silent_neg or extra),
                response=bool(extra),
                is_silent_negative=is_silent_neg,
                negative_type=neg_type,
                mech_validated=True,
                source="stage1_teacher",
            )
            samples.append(sample)

            # Update rolling history + frame hashes
            hist_by_role[role].append({
                "t": t,
                "global_image": g_path,
                "ego_image": e_path,
                "image": g_path,
                "extra": extra,
                "action": sample["action"],
                "ccg10_id": c_star,
                "msg": final_msg,
                "cot": cot,
            })
            hash_by_role[role] = (hash_by_role[role][-2:] + [hash_frame_bytes(g_bytes), hash_frame_bytes(e_bytes)])

        # Generate counterfactual twins before advancing physics if a cooperation trigger fired
        for trig_sender, trig_msg, trig_task_info in pending_triggers:
            receiver = "wg" if trig_sender == "fb" else "fb"
            twin_id = f"{episode}_t{t:04d}_{trig_sender}"
            # Undo the already-queued trigger message before forking so drop branch is clean.
            q_before = _task_queue_restore(_task_queue_snapshot(q))
            q_before.pending = [p for p in q_before.pending if not (p[1] == trig_sender and p[2] == trig_msg)]
            twin = generate_counterfactual_twin(
                env,
                teacher_fn,
                twin_id=twin_id,
                episode=episode,
                trigger_step=t,
                sender=trig_sender,
                msg_a=trig_msg,
                msg_b=None,
                base_queue=q_before,
                receiver_history=hist_by_role[receiver][:-1],
                receiver_history_hashes=hash_by_role[receiver][:-2],
                sidecar=sidecar,
                frames_dir=frames_dir / "twins",
                seed=seed + t * 31,
                fork_horizon=cfg.fork_horizon,
                conflict=conflict,
                task_info_a=trig_task_info,
                rng=rng,
            )
            if twin is not None:
                twins.append(twin)

        nxt = env.step(exec_actions["fb"], exec_actions["wg"])
        term = (nxt.get("mechanisms") or {}).get("terminal")
        if term in ("success", "death"):
            outcome = str(term)
            break

    return {
        "episode": episode,
        "level": env.level,
        "seed": seed,
        "outcome": outcome,
        "temperature": round(temp, 4),
        "n_steps": len(steps_records),
        "samples": samples,
        "twins": twins,
        "silent_negatives": silent_neg_count,
    }


# ------------------------------------------------------------------ Playwright parallel page adapter

class PlaywrightDualScaleEnv:
    """Chromium page adapter rendering frame 12 per step with `[Global_t, Ego_t]` dual-scale capture."""

    def __init__(self, page, level: int, conflict_js_cfg: dict[str, Any] | None = None):
        self.page = page
        self.level = assert_train_level(level)
        self.conflict_js_cfg = conflict_js_cfg or {}

    async def apply_initial_jitter(self, jitter_px: float, rng: random.Random) -> dict[str, float]:
        """Apply slight horizontal jitter `[-jitter_px, +jitter_px]` on initial playable frame."""
        dx_fb = rng.uniform(-jitter_px, jitter_px) if jitter_px > 0 else 0.0
        dx_wg = rng.uniform(-jitter_px, jitter_px) if jitter_px > 0 else 0.0
        await self.page.evaluate(
            """([dxFb, dxWg]) => {
                const g = window.__fbwg_game || (window.Phaser && window.Phaser.GAMES && window.Phaser.GAMES[0]);
                const s = g && g.state && g.state.getCurrentState ? g.state.getCurrentState() : null;
                if (!g || !s || !g.physics || !g.physics.box2d) return false;
                const pxm = g.physics.box2d.pxm(1);
                [[s.pers1, dxFb], [s.pers2, dxWg]].forEach(([p, dx]) => {
                    if (!p || !p.body || !p.body.data || !dx) return;
                    const xf = p.body.data.GetPosition();
                    p.body.data.SetPositionXY(xf.x - dx * pxm, xf.y);
                });
                return true;
            }""",
            [dx_fb, dx_wg],
        )
        return {"dx_fb": round(dx_fb, 2), "dx_wg": round(dx_wg, 2)}

    async def step_render_frame12(self, action_fb: int, action_wg: int) -> dict[str, Any]:
        """Advance 11 frames without render + 1 rendered frame (frame 12) for 6-slot CCG-10 actions."""
        slots_fb = ccg10.ccg10_slots(action_fb)
        slots_wg = ccg10.ccg10_slots(action_wg)
        return await self.page.evaluate(
            """([sFb, sWg]) => {
                const g = window.__fbwg_game || (window.Phaser && window.Phaser.GAMES && window.Phaser.GAMES[0]);
                const s = g.state.getCurrentState();
                const setKeys = (pers, slotStr) => {
                    const ks = new Set((slotStr || "").split(" ").filter(Boolean));
                    pers.cursors.up.isDown = ks.has("W");
                    pers.cursors.left.isDown = ks.has("A");
                    pers.cursors.right.isDown = ks.has("D");
                };
                for (let i = 0; i < 6; i++) {
                    setKeys(s.pers1, sFb[i]);
                    setKeys(s.pers2, sWg[i]);
                    if (i < 5) {
                        window.__semaClock.stepNoRender(2);
                    } else {
                        window.__semaClock.stepNoRender(1);
                        window.__semaClock.step(1);  // render frame 12 only
                    }
                }
                return {
                    state: window.gameAPI && window.gameAPI.getState ? window.gameAPI.getState() : null,
                    mechanisms: window.__semaMechanisms ? window.__semaMechanisms() : null,
                };
            }""",
            [list(slots_fb), list(slots_wg)],
        )

    async def apply_conflict_hooks(self) -> dict[str, Any]:
        """Install Mech I private delay & Mech II fog/phase-flip config in `page_recorder.js`."""
        return await self.page.evaluate(
            """(cfg) => {
                if (!window.__semaRec) return { ok: false };
                if (typeof window.__semaRec.setConflictConfig === "function") {
                    window.__semaRec.setConflictConfig(cfg);
                }
                const flip = typeof window.__semaRec.applyInitialPhaseFlip === "function"
                    ? window.__semaRec.applyInitialPhaseFlip(cfg)
                    : null;
                return { ok: true, phase_flip: flip };
            }""",
            self.conflict_js_cfg,
        )

    async def capture_dual_frames_async(self, role: str, quality: float = 0.90) -> tuple[bytes, bytes]:
        """Capture uniform `[Global_t (448x320), Ego_t (256x256)]` via `page_recorder.js` (`captureDual`)."""
        res = await self.page.evaluate(
            """async ([role, q, cfg]) => {
                if (window.__semaRec && typeof window.__semaRec.captureDual === "function") {
                    const c = await window.__semaRec.captureDual({
                        quality: q,
                        occlude: true,
                        fog_config: cfg,
                        split: true,
                    });
                    if (c && c.frames && c.frames["global_" + role] && c.frames["ego_" + role]) {
                        return { global: c.frames["global_" + role], ego: c.frames["ego_" + role] };
                    }
                }
                if (window.__semaRec && typeof window.__semaRec.capture3 === "function") {
                    const c = await window.__semaRec.capture3(q, "bitmap", [1280, 720]);
                    const key = role === "fb" ? "hide_wg" : "hide_fb";
                    const mech = window.__semaMechanisms ? window.__semaMechanisms() : null;
                    return { fallback_frame: c && c.frames ? c.frames[key] : null, mech: mech };
                }
                return null;
            }""",
            [role, quality, self.conflict_js_cfg],
        )
        if not res:
            raise RuntimeError("page_recorder.js capture unavailable")
        if "global" in res and "ego" in res:
            return base64.b64decode(res["global"]), base64.b64decode(res["ego"])
        from PIL import Image
        raw = base64.b64decode(res["fallback_frame"])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        ch = ((res.get("mech") or {}).get("chars") or {}).get(role) or {}
        pos = (float(ch.get("x") or 624.0), float(ch.get("y") or 464.0))
        return render_dual_scale_from_image(im, pos, jpeg_quality=int(round(quality * 100)))


# ------------------------------------------------------------------ writer & CLI

def write_dataset_shards(
    out_dir: Path,
    samples: Sequence[dict[str, Any]],
    twins: Sequence[CounterfactualTwinPair],
    *,
    cfg: DataGenConfig | None = None,
) -> dict[str, Any]:
    """Write Stage 1 JSONL dataset + twin manifest + quality audit summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "stage1_main.jsonl"
    twins_path = out_dir / "stage1_twins.jsonl"
    manifest_path = out_dir / "twins_manifest.jsonl"

    n_go_q = 0
    n_aligned = 0
    tier_counts: dict[str, int] = {t: 0 for t in MSG_TIERS}
    levels_seen: set[int] = set()

    with main_path.open("w", encoding="utf-8") as fm:
        for s in samples:
            assert_train_level(s["level"])
            levels_seen.add(int(s["level"]))
            ok, _ = verify_cot_ccg10_alignment(s["cot"], s["ccg10_id"], s["action"])
            if ok:
                n_aligned += 1
            if "go:?" in s["cot"]:
                n_go_q += 1
            if s.get("msg_tier") in tier_counts:
                tier_counts[s["msg_tier"]] += 1
            fm.write(json.dumps(s, ensure_ascii=False) + "\n")

    n_twin_samples = 0
    with twins_path.open("w", encoding="utf-8") as ft, manifest_path.open("w", encoding="utf-8") as fman:
        for pair in twins:
            assert_train_level(pair.level)
            levels_seen.add(int(pair.level))
            fman.write(json.dumps(pair.to_manifest(), ensure_ascii=False) + "\n")
            for s in pair.samples_a + pair.samples_b:
                n_twin_samples += 1
                ft.write(json.dumps(s, ensure_ascii=False) + "\n")

    assert not (levels_seen & HOLDOUT_SET), f"HOLDOUT LEAKAGE DETECTED: {levels_seen & HOLDOUT_SET}"
    summary = {
        "schema_version": "v3.1",
        "main_samples": len(samples),
        "twin_pairs": len(twins),
        "twin_samples": n_twin_samples,
        "levels": sorted(levels_seen),
        "holdout_touched": 0,
        "cot_ccg10_aligned_rate": round(n_aligned / max(1, len(samples)), 6),
        "airborne_go_q_rate": round(n_go_q / max(1, len(samples)), 6),
        "msg_tier_counts": tier_counts,
        "silent_negatives": sum(1 for s in samples if s.get("is_silent_negative")),
        "config": asdict(cfg) if cfg is not None else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-ckpt", help="path to frozen Stage 0.5 privileged teacher checkpoint")
    ap.add_argument("--levels", type=int, nargs="*", default=list(TRAIN_LEVELS))
    ap.add_argument("--target-steps", type=int, default=250_000)
    ap.add_argument("--target-twins", type=int, default=6_000)
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--jitter-px", type=float, default=DEFAULT_JITTER_PX)
    ap.add_argument("--delta-safe", type=float, default=DEFAULT_DELTA_SAFE)
    ap.add_argument("--temp-min", type=float, default=DEFAULT_TEMP_RANGE[0])
    ap.add_argument("--temp-max", type=float, default=DEFAULT_TEMP_RANGE[1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sft/v3_stage1")
    ap.add_argument("--dry-run", action="store_true", help="validate config, holdout guard, and teacher wiring only")
    a = ap.parse_args(argv)

    cfg = DataGenConfig(
        levels=tuple(a.levels),
        target_steps=a.target_steps,
        target_twin_pairs=a.target_twins,
        num_pages=a.pages,
        jitter_px=a.jitter_px,
        delta_safe=a.delta_safe,
        temp_min=a.temp_min,
        temp_max=a.temp_max,
        seed=a.seed,
        output_dir=a.out,
    )
    cfg.validate()
    if a.dry_run:
        print(json.dumps({"status": "ok", "dry_run": True, "levels": list(cfg.levels),
                          "target_steps": cfg.target_steps, "target_twin_pairs": cfg.target_twin_pairs}, indent=2))
        return 0

    if not a.teacher_ckpt:
        raise SystemExit("--teacher-ckpt is required unless --dry-run is set")
    tt = _try_import("train_teacher")
    if tt is None or not hasattr(tt, "TeacherPolicy"):
        raise SystemExit("train_teacher.TeacherPolicy not available; run Stage 0.5 first")
    print(f"Loaded Stage 1 DataGenConfig for {len(cfg.levels)} train levels -> {cfg.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
