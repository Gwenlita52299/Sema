"""SEMA v3.1 Augmented Markov Privileged Critic & Analytical CCG-10 Counterfactual Advantage.

Implements docs/ARCHITECTURE_V3.md Section 6.1 & 6.2:
  1. ~96-dim augmented Markov privileged state encoder:
       s_tilde_t = (s_t^phys, q_t^TaskQueue, h_t^recent_aim_msg, tau_t^rem, level_id)
     where tau_t^rem = (T_max - t) / T_max.
     Explicitly encodes open TaskQueue slots, recent per-role aim/message history, and normalized
     remaining episode time so the critic can accurately value multi-step deferred cooperation and
     end-of-episode urgency.
  2. Privileged Critic `CCGPrivilegedCritic`:
       - Scalar value head V_phi(s_tilde_t)
       - Joint Q-matrix head Q_phi(s_tilde_t) in R^{10 x 10} (axis -2 = fb CCG-10, axis -1 = wg CCG-10)
       - Dueling residual parameterization Q_phi(s, c_fb, c_wg) = V_phi(s) + A_joint(s, c_fb, c_wg) - mean(A_joint)
  3. Exact analytical per-agent counterfactual advantage over closed-form CCG-10 2-branch probabilities
     Pi_theta^act(c | h_t^i):
       A_act^i(t) = Q_phi(s_tilde_t, c_t^i, c_t^{-i})
                    - sum_{c_tilde} Pi_theta^act(c_tilde | h_t^i) * Q_phi(s_tilde_t, c_tilde, c_t^{-i})
  4. Critic training loss:
       TD/MC value regression + joint Q regression + Stage 2.5 offline counterfactual return calibration
       for Delta V_phi(s_tilde_{t+1}) = V_phi(s_tilde_{t+1}^deliver) - V_phi(s_tilde_{t+1}^drop).
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import mech_validator as mv  # noqa: E402

NUM_ACTIONS = len(ccg10.CCG10_NAMES)  # 10
MAX_OPEN_TASKS = 4
MAX_GROUPS = 8

# The canonical communication primitives (REPORT since strict-v3.3)
COMM_PRIMITIVES: tuple[str, ...] = ("NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK", "REPORT")
COMM_PRIMITIVE_TO_ID: dict[str, int] = {
    "NONE": 0,
    "NEED": 1,
    "DO": 1,        # legacy alias mapped to request primitive
    "HOLD": 2,
    "READY": 3,
    "DONE": 3,      # legacy completion alias mapped to READY/completion
    "RELEASE": 4,
    "ACK": 5,
    "REPORT": 6,
    "POS": 0,
}

SUBGOAL_TO_CODE: dict[str, float] = {
    "": 0.0,
    "idle": 0.0,
    "wait": 0.15,
    "exit": 0.30,
    "door": 0.30,
    "trigger": 0.45,
    "lever": 0.45,
    "button": 0.45,
    "hold": 0.60,
    "box": 0.75,
    "ride": 0.90,
    "platform": 0.90,
    "pulley": 0.90,
}

# Exact dimension breakdown (48 + 20 + 20 + 2 + 6 = 96)
PHYS_DIM = 48
TASK_QUEUE_DIM = MAX_OPEN_TASKS * 5   # 20
RECENT_HISTORY_DIM = 2 * 10           # 20 (10 for fb, 10 for wg)
TIME_DIM = 2
LEVEL_DIM = 6
AUGMENTED_STATE_DIM = PHYS_DIM + TASK_QUEUE_DIM + RECENT_HISTORY_DIM + TIME_DIM + LEVEL_DIM  # 96

MAP_W_PX = 1248.0
MAP_H_PX = 928.0
DIAG_PX = 1555.0
CELL_COLS = 10.0
CELL_ROWS = 8.0

_AIM_RE = re.compile(r"aim:(?P<subgoal>[a-z_]+)@(?P<c>\d+),(?P<r>\d+)")


# ------------------------------------------------------------------ state encoder (~96-dim s_tilde_t)

def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _extract_char_phys(step_state: dict[str, Any], role: str) -> list[float]:
    """Extract 10 normalized physics features for `role` ('fb' or 'wg')."""
    mech = step_state.get("mechanisms") or step_state.get("mech") or {}
    chars = mech.get("chars") or {}
    gs = ((step_state.get("state") or {}).get("game_state")) or step_state.get("game_state") or {}
    pos_map = step_state.get("pos") or {}

    c = chars.get(role) or {}
    gs_key = "player" if role == "fb" else "watergirl"
    g = gs.get(gs_key) or {}
    p = pos_map.get(role) or {}

    x = _safe_float(c.get("x", g.get("x", p.get("x", 0.0))))
    y = _safe_float(c.get("y", g.get("y", p.get("y", 0.0))))
    vx = _safe_float(c.get("vx", g.get("vx", 0.0)))
    vy = _safe_float(c.get("vy", g.get("vy", 0.0)))

    grounded = 1.0 if (c.get("grounded", g.get("grounded", False))) else 0.0
    prohibit_jump = 1.0 if (c.get("prohibitJump", g.get("prohibitJump", False))) else 0.0
    run_force = _safe_float(c.get("currentRunForce", c.get("runForce", g.get("runForce", 0.0))))
    alive_raw = c.get("alive", g.get("alive", p.get("alive", True)))
    dying_raw = (step_state.get("dying") or {}).get(role, c.get("dying", False))
    alive = 1.0 if (alive_raw and not dying_raw) else 0.0
    on_ice = 1.0 if (c.get("isOnIce", g.get("isOnIce", False))) else 0.0

    dist_key = "fireboy_distance_to_goal" if role == "fb" else "watergirl_distance_to_goal"
    dist_goal = _safe_float(step_state.get(dist_key, gs.get(dist_key, DIAG_PX)), DIAG_PX)

    return [
        max(0.0, min(1.0, x / MAP_W_PX)),
        max(0.0, min(1.0, y / MAP_H_PX)),
        max(-1.0, min(1.0, vx / 20.0)),
        max(-1.0, min(1.0, vy / 20.0)),
        grounded,
        prohibit_jump,
        max(-1.0, min(1.0, run_force / 50.0)),
        alive,
        on_ice,
        max(0.0, min(1.0, dist_goal / DIAG_PX)),
    ]


def _extract_door_prog(mech: dict[str, Any], door_key: str) -> tuple[float, float]:
    """Return `(door_prog in [0, 1], is_up in {0, 1})` using Stage 0 normalized door progress."""
    doors = mech.get("doors") or {}
    d = doors.get(door_key) or {}
    if "prog" in d and d["prog"] is not None:
        prog = max(0.0, min(1.0, _safe_float(d["prog"])))
    elif "door_prog" in d and d["door_prog"] is not None:
        prog = max(0.0, min(1.0, _safe_float(d["door_prog"])))
    elif d.get("up"):
        prog = 1.0
    elif d.get("open"):
        prog = 0.5
    else:
        prog = 0.0
    is_up = 1.0 if d.get("up") else 0.0
    return prog, is_up


def _parse_task_entry(entry: Any) -> list[float]:
    """Encode a single open TaskQueue entry into 5 floats:
    `[occupied, from_fb, primitive_code/6, cell_c/10, cell_r/8]`.
    """
    if not entry:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    if isinstance(entry, dict):
        sender = str(entry.get("from", entry.get("by", entry.get("sender", "")))).lower()
        from_fb = 1.0 if sender in ("fb", "fireboy") else 0.0
        text = str(entry.get("msg", entry.get("text", "")))
        mtype = str(entry.get("type", "")).upper()
        cell = entry.get("cell")
        if (not mtype or cell is None) and text:
            parsed = mv.parse_msg_header(text)
            if parsed is not None:
                mtype = mtype or str(parsed.get("type", "")).upper()
                if cell is None and "cell" in parsed:
                    cell = parsed["cell"]
        prim_id = COMM_PRIMITIVE_TO_ID.get(mtype, 0)
        if isinstance(cell, (list, tuple)) and len(cell) >= 2:
            c_norm = max(0.0, min(1.0, _safe_float(cell[0]) / CELL_COLS))
            r_norm = max(0.0, min(1.0, _safe_float(cell[1]) / CELL_ROWS))
        else:
            c_norm = max(0.0, min(1.0, _safe_float(entry.get("c", 0.0)) / CELL_COLS))
            r_norm = max(0.0, min(1.0, _safe_float(entry.get("r", 0.0)) / CELL_ROWS))
        return [1.0, from_fb, prim_id / 6.0, c_norm, r_norm]
    if isinstance(entry, str):
        parsed = mv.parse_msg_header(entry)
        if parsed is None:
            return [1.0, 0.0, 0.0, 0.0, 0.0]
        prim_id = COMM_PRIMITIVE_TO_ID.get(str(parsed.get("type", "")).upper(), 0)
        cell = parsed.get("cell", (0, 0))
        return [
            1.0,
            0.0,
            prim_id / 6.0,
            max(0.0, min(1.0, _safe_float(cell[0]) / CELL_COLS)),
            max(0.0, min(1.0, _safe_float(cell[1]) / CELL_ROWS)),
        ]
    return [0.0, 0.0, 0.0, 0.0, 0.0]


def heard_of(q: Any, role: str, t: int) -> dict[str, Any]:
    """What `_encode_recent_role_history` wants to know about the last REPORT that `role` heard, from a `sema_format.TaskQueue`."""
    h = q.heard[role]
    return {"heard": h, "steps_since_heard": t - h["step"] if h else 0}


def _encode_recent_role_history(info: dict[str, Any] | None) -> list[float]:
    """Encode 10 features of `h_t^recent_aim_msg` for one role."""
    if not info:
        return [0.0] * 10
    aim_c = _safe_float(info.get("aim_c", 0.0))
    aim_r = _safe_float(info.get("aim_r", 0.0))
    subgoal = str(info.get("aim_subgoal", "")).lower()

    aim_text = str(info.get("aim_text", info.get("cot", "")))
    if aim_text and not subgoal:
        m = _AIM_RE.search(aim_text)
        if m:
            subgoal = m.group("subgoal").lower()
            aim_c = float(m.group("c"))
            aim_r = float(m.group("r"))

    subgoal_code = SUBGOAL_TO_CODE.get(subgoal, 0.5 if subgoal else 0.0)
    last_msg = info.get("last_msg") or info.get("msg")
    sent_flag = 1.0 if (info.get("sent_msg") or last_msg) else 0.0

    mtype = str(info.get("last_msg_type", "")).upper()
    if not mtype and isinstance(last_msg, str) and last_msg.strip():
        parsed = mv.parse_msg_header(last_msg)
        if parsed:
            mtype = str(parsed.get("type", "")).upper()
    prim_norm = COMM_PRIMITIVE_TO_ID.get(mtype, 0) / 6.0

    steps_since = _safe_float(info.get("steps_since_msg", 100.0), 100.0)
    recency = math.exp(-max(0.0, steps_since) / 10.0) if (sent_flag > 0.0 or steps_since < 99.0) else 0.0
    msg_count_norm = min(1.0, _safe_float(info.get("msg_count", 0.0)) / 12.0)
    # The last REPORT this role has heard: + open, - closed, weaker with age, 0 none.
    heard, age = info.get("heard"), max(0.0, _safe_float(info.get("steps_since_heard", 0.0)))
    report = (1.0 if heard["open"] else -1.0) * (0.5 + 0.5 * math.exp(-age / 30.0)) if heard else 0.0
    holding = 1.0 if (info.get("holding", False) or mtype == "HOLD" or subgoal == "hold") else 0.0
    last_action = max(0, min(NUM_ACTIONS - 1, int(info.get("last_action_id", 0)))) / float(NUM_ACTIONS - 1)

    return [
        max(0.0, min(1.0, aim_c / CELL_COLS)),
        max(0.0, min(1.0, aim_r / CELL_ROWS)),
        subgoal_code,
        sent_flag,
        prim_norm,
        recency,
        msg_count_norm,
        report,
        holding,
        last_action,
    ]


def dag_info_from_pbrs(dag_pbrs_obj: Any, dag_state: Any) -> dict[str, float]:
    """Extract normalized DAG progress features from `tools/dag_pbrs.py` (`DAGPBRS`, `DAGState`)."""
    total_nodes = max(1, len(getattr(dag_pbrs_obj.skeleton, "nodes", ())))
    cleared = len(getattr(dag_state, "cleared_nodes", ()))
    phi = float(dag_pbrs_obj.potential(dag_state))
    fb_sg = dag_pbrs_obj.role_subgoal("fb", dag_state)
    wg_sg = dag_pbrs_obj.role_subgoal("wg", dag_state)
    max_d = max(1.0, float(getattr(dag_pbrs_obj.config, "max_dist_tiles", 120.0)))
    fb_d = float(dag_pbrs_obj.d_dag("fb", dag_state.fb_pos, fb_sg.target_xy, opened=dag_state.groups_open))
    wg_d = float(dag_pbrs_obj.d_dag("wg", dag_state.wg_pos, wg_sg.target_xy, opened=dag_state.groups_open))
    return {
        "cleared_frac": cleared / float(total_nodes),
        "phi_norm": max(-1.0, min(1.0, phi / 10.0)),
        "fb_dag_dist_norm": max(0.0, min(1.0, fb_d / max_d)),
        "wg_dag_dist_norm": max(0.0, min(1.0, wg_d / max_d)),
        "milestone_hit_frac": cleared / float(total_nodes),
    }


# What the 96 numbers mean. "doors-open": a mechanism group is 1 while its doors are open (`mech_validator.as_open`); before that it was
# the state of its lever, which is the opposite for a flipped group. "/reports": the codes of the messages
# go up to REPORT, and the history of a role holds the last REPORT it heard in place of a flag that nothing ever set. Weights of a critic say which they were trained with.
STATE_VERSION = "doors-open/reports"


def check_state_version(saved: str | None, where: str) -> None:
    if saved != STATE_VERSION:
        raise ValueError(f"{where}: the critic was trained on states of version {saved!r}, this code makes {STATE_VERSION!r}")


class AugmentedStateEncoder:
    """Deterministic 96-dim augmented Markov privileged state encoder:

      s_tilde_t = (s_t^phys [48], q_t^TaskQueue [20], h_t^recent_aim_msg [20], tau_t^rem [2], level_id [6])
    """

    dim: int = AUGMENTED_STATE_DIM

    def encode(
        self,
        step_state: dict[str, Any],
        *,
        t: int = 0,
        t_max: int = 300,
        level: int = 1,
        task_queue: Sequence[Any] | None = None,
        recent_aim_msg: dict[str, dict[str, Any]] | None = None,
        dag_info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Encode one timestep into a finite `float32` vector of shape `(96,)`."""
        fb_phys = _extract_char_phys(step_state, "fb")
        wg_phys = _extract_char_phys(step_state, "wg")

        # Relative geometry & doors (8 dims)
        dx = fb_phys[0] - wg_phys[0]
        dy = fb_phys[1] - wg_phys[1]
        rel_dist = min(1.0, math.hypot(dx * MAP_W_PX, dy * MAP_H_PX) / DIAG_PX)
        mech = step_state.get("mechanisms") or step_state.get("mech") or {}
        d1_prog, d1_up = _extract_door_prog(mech, "door1")
        d2_prog, d2_up = _extract_door_prog(mech, "door2")
        both_alive = 1.0 if (fb_phys[7] > 0.5 and wg_phys[7] > 0.5) else 0.0
        rel_door = [dx, dy, rel_dist, d1_prog, d2_prog, d1_up, d2_up, both_alive]

        # Mechanism groups & movable devices (12 dims)
        groups = mech.get("groups") or {}
        group_vec = [0.0] * MAX_GROUPS
        active_cnt = 0
        for g_idx in range(MAX_GROUPS):
            val = groups.get(str(g_idx), groups.get(g_idx, 0))
            st = 1.0 if _safe_float(val) > 0.0 else 0.0
            group_vec[g_idx] = st
            active_cnt += int(st > 0.5)
        devices = mech.get("devices") or []
        n_devs = max(1, len(devices))
        dev_active_frac = sum(1 for d in devices if d.get("state") or d.get("running")) / float(n_devs)
        box_moved = 1.0 if any(
            d.get("type") == "box" and abs(_safe_float(d.get("vx", 0.0))) > 0.1 for d in devices
        ) else 0.0
        pulley_moved = 1.0 if any(
            d.get("type") == "pulley" and d.get("moved", False) for d in devices
        ) else 0.0
        mech_vec = group_vec + [dev_active_frac, min(1.0, active_cnt / float(MAX_GROUPS)), box_moved, pulley_moved]

        # DAG progress features (8 dims)
        dag = dag_info or step_state.get("dag_info") or {}
        dag_vec = [
            max(0.0, min(1.0, _safe_float(dag.get("cleared_frac", 0.0)))),
            max(-1.0, min(1.0, _safe_float(dag.get("phi_norm", 0.0)))),
            max(0.0, min(1.0, _safe_float(dag.get("fb_dag_dist_norm", fb_phys[9])))),
            max(0.0, min(1.0, _safe_float(dag.get("wg_dag_dist_norm", wg_phys[9])))),
            max(0.0, min(1.0, _safe_float(dag.get("milestone_hit_frac", 0.0)))),
            1.0 if fb_phys[9] < 0.01 or d1_up > 0.5 else 0.0,
            1.0 if wg_phys[9] < 0.01 or d2_up > 0.5 else 0.0,
            max(0.0, min(1.0, _safe_float(dag.get("stall_norm", 0.0)))),
        ]

        phys = fb_phys + wg_phys + rel_door + mech_vec + dag_vec
        assert len(phys) == PHYS_DIM

        # TaskQueue encoding (20 dims = 4 slots * 5)
        queue = list(task_queue) if task_queue is not None else list(step_state.get("task_queue") or [])
        q_vec: list[float] = []
        for idx in range(MAX_OPEN_TASKS):
            q_vec.extend(_parse_task_entry(queue[idx] if idx < len(queue) else None))
        assert len(q_vec) == TASK_QUEUE_DIM

        # Recent aim & msg history (20 dims = 10 fb + 10 wg)
        hist = recent_aim_msg or step_state.get("recent_aim_msg") or {}
        h_vec = _encode_recent_role_history(hist.get("fb")) + _encode_recent_role_history(hist.get("wg"))
        assert len(h_vec) == RECENT_HISTORY_DIM

        # Normalized remaining time tau_t^rem = (T_max - t) / T_max (2 dims)
        denom = max(1.0, float(t_max))
        tau_rem = max(0.0, min(1.0, (denom - float(t)) / denom))
        urgency = math.exp(-5.0 * tau_rem)
        time_vec = [tau_rem, urgency]

        # Level ID encoding (6 dims: normalized scalar + 5 binary bits covering levels 1..32)
        lv = max(1, min(32, int(level)))
        lv_bits = [float(((lv - 1) >> b) & 1) for b in range(5)]
        level_vec = [(lv - 1) / 31.0] + lv_bits

        vec = np.asarray(phys + q_vec + h_vec + time_vec + level_vec, dtype=np.float32)
        assert vec.shape == (AUGMENTED_STATE_DIM,)
        return vec

    def encode_with_queue_override(
        self,
        step_state: dict[str, Any],
        task_queue_override: Sequence[Any],
        **kwargs: Any,
    ) -> np.ndarray:
        """Encode the same physical state with a counterfactual TaskQueue (for Delta V_phi control variate)."""
        return self.encode(step_state, task_queue=task_queue_override, **kwargs)

    def encode_batch(
        self,
        items: Sequence[dict[str, Any]],
        *,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Encode a sequence of kwargs dicts accepted by `encode(...)` into `(B, 96)` tensor."""
        if not items:
            return torch.zeros((0, self.dim), dtype=torch.float32, device=device)
        arr = np.stack([self.encode(**it) for it in items], axis=0)
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


# ------------------------------------------------------------------ Privileged Critic V_phi & Q_phi

class CCGPrivilegedCritic(nn.Module):
    """Augmented Markov Privileged Critic outputting both V_phi(s_tilde_t) and Q_phi(s_tilde_t) in R^{10x10}.

    Joint Q-matrix indexing:
      Q_phi(s_tilde_t)[..., c_fb, c_wg]  for c_fb, c_wg in {0..9} (CCG-10 canonical action IDs).
    """

    def __init__(
        self,
        state_dim: int = AUGMENTED_STATE_DIM,
        hidden_dim: int = 256,
        num_actions: int = NUM_ACTIONS,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_actions = int(num_actions)

        self.trunk = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(self.hidden_dim, 1)
        self.q_adv_head = nn.Linear(self.hidden_dim, self.num_actions * self.num_actions)

        # Small output init for stable early counterfactual advantages
        nn.init.orthogonal_(self.value_head.weight, gain=0.5)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.q_adv_head.weight, gain=0.1)
        nn.init.zeros_(self.q_adv_head.bias)

    def forward(self, s_tilde: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(v, q_mat)`:
          - `v`:     shape `(*batch,)` scalar value V_phi(s_tilde)
          - `q_mat`: shape `(*batch, 10, 10)` joint action value Q_phi(s_tilde, c_fb, c_wg)
        """
        h = self.trunk(s_tilde)
        v = self.value_head(h).squeeze(-1)
        raw_adv = self.q_adv_head(h).view(*h.shape[:-1], self.num_actions, self.num_actions)
        centered_adv = raw_adv - raw_adv.mean(dim=(-2, -1), keepdim=True)
        q_mat = v.unsqueeze(-1).unsqueeze(-1) + centered_adv
        return v, q_mat

    def value(self, s_tilde: torch.Tensor) -> torch.Tensor:
        """Convenience scalar V_phi(s_tilde)."""
        return self.forward(s_tilde)[0]

    def q_matrix(self, s_tilde: torch.Tensor) -> torch.Tensor:
        """Convenience joint Q-matrix Q_phi(s_tilde) in R^{10x10}."""
        return self.forward(s_tilde)[1]

    def queue_delta_v(self, s_tilde_deliver: torch.Tensor, s_tilde_drop: torch.Tensor) -> torch.Tensor:
        """Compute Critic queue-delta Delta V_phi(s_tilde_{t+1}) = V_phi(deliver) - V_phi(drop)
        used as the Stage 3 VoI control variate.
        """
        return self.value(s_tilde_deliver) - self.value(s_tilde_drop)


# ------------------------------------------------------------------ Analytical Counterfactual Advantage

def analytical_counterfactual_advantage(
    q_matrix: torch.Tensor,
    pi_act: torch.Tensor,
    c_self: torch.Tensor | int,
    c_partner: torch.Tensor | int,
    role: str = "fb",
) -> torch.Tensor:
    """Compute exact analytical per-agent counterfactual advantage over CCG-10:

      A_act^i(t) = Q_phi(s_tilde_t, c_t^i, c_t^{-i})
                   - sum_{c_tilde} Pi_theta^act(c_tilde | h_t^i) * Q_phi(s_tilde_t, c_tilde, c_t^{-i})

    Supports unbatched `(10, 10)` / `(10,)` or batched `(B, 10, 10)` / `(B, 10)` tensors.
    Guarantees E_{c_self ~ pi_act}[A_act^i] == 0 identically.
    """
    if role not in ("fb", "wg"):
        raise ValueError(f"role must be 'fb' or 'wg', got {role!r}")

    unbatched = q_matrix.ndim == 2
    q = q_matrix.unsqueeze(0) if unbatched else q_matrix
    pi = pi_act.unsqueeze(0) if pi_act.ndim == 1 else pi_act
    bsz = q.shape[0]
    dev = q.device

    c_s = torch.as_tensor(c_self, dtype=torch.long, device=dev).reshape(bsz)
    c_p = torch.as_tensor(c_partner, dtype=torch.long, device=dev).reshape(bsz)
    b_idx = torch.arange(bsz, device=dev)

    # Slice Q_phi(*, c_partner) over all 10 candidate actions of `role`
    if role == "fb":
        q_slice = q[b_idx, :, c_p]      # (B, 10)
    else:
        q_slice = q[b_idx, c_p, :]      # (B, 10)

    # Normalize pi safely in case of slight floating-point drift
    pi_norm = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q_taken = q_slice[b_idx, c_s]       # (B,)
    baseline = (pi_norm * q_slice).sum(dim=-1)  # (B,)
    adv = q_taken - baseline
    return adv.squeeze(0) if unbatched else adv


def closed_form_ccg10_probs_from_trie(
    trie: ccg10.CCG10TokenTrie,
    branch_logprobs_fn: Callable[[tuple[int, ...], tuple[int, ...]], Iterable[float]],
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Compute exact closed-form 10-way CCG-10 policy probabilities Pi_theta^act(c | h_t^i)
    via `tools/ccg10.py`'s 2-branch token trie.
    """
    probs = trie.action_probs(branch_logprobs_fn)
    t = torch.tensor(probs, dtype=torch.float32, device=device)
    return t / t.sum().clamp_min(1e-12)


def closed_form_ccg10_probs_from_logits(
    trie: ccg10.CCG10TokenTrie,
    prefix_logits_fn: Callable[[tuple[int, ...]], torch.Tensor],
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Evaluate exact closed-form CCG-10 probabilities from a callable returning vocab logits
    for each trie branch prefix (at most 1 + 3 = 4 branch points in total, or 1–2 along a path).
    """
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")

    def _branch_lps(prefix: tuple[int, ...], allowed_ids: tuple[int, ...]) -> list[float]:
        logits = prefix_logits_fn(prefix).float() / temp
        idx = torch.tensor(allowed_ids, dtype=torch.long, device=logits.device)
        lps = F.log_softmax(logits[idx], dim=-1)
        return [float(x) for x in lps.detach().cpu().tolist()]

    return closed_form_ccg10_probs_from_trie(trie, _branch_lps)


# ------------------------------------------------------------------ Critic targets & training loss

def compute_gae_returns(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    *,
    next_value: float = 0.0,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    """Compute Generalized Advantage Estimation (GAE) and lambda-returns for critic supervision."""
    n = len(rewards)
    if not (len(values) == n and len(dones) == n):
        raise ValueError("rewards, values, and dones must have identical length")
    advs = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        mask = 0.0 if dones[t] else 1.0
        v_next = float(next_value) if t == n - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * v_next * mask - float(values[t])
        gae = delta + gamma * lam * mask * gae
        advs[t] = gae
        returns[t] = gae + float(values[t])
    return advs, returns


@dataclass
class CriticLossConfig:
    value_coef: float = 1.0
    q_coef: float = 1.0
    cf_calib_coef: float = 1.0
    consistency_coef: float = 0.05      # gently ties V_phi to E[Q_phi] under policy
    huber_delta: float = 1.0
    use_huber: bool = True


@dataclass
class CounterfactualReturnBatch:
    """Paired Stage 2.5 offline fork calibration batch for V_phi(s_tilde)."""
    s_tilde_deliver: torch.Tensor       # (M, 96)
    s_tilde_drop: torch.Tensor          # (M, 96)
    delta_return_target: torch.Tensor   # (M,) observed G^deliver - G^drop or Delta J_inf


def _reg_loss(pred: torch.Tensor, target: torch.Tensor, cfg: CriticLossConfig) -> torch.Tensor:
    if cfg.use_huber:
        return F.huber_loss(pred, target, delta=cfg.huber_delta)
    return F.mse_loss(pred, target)


def compute_critic_loss(
    critic: CCGPrivilegedCritic,
    s_tilde: torch.Tensor,
    c_fb: torch.Tensor,
    c_wg: torch.Tensor,
    v_target: torch.Tensor,
    *,
    q_target: torch.Tensor | None = None,
    pi_fb: torch.Tensor | None = None,
    pi_wg: torch.Tensor | None = None,
    cf_batch: CounterfactualReturnBatch | None = None,
    cfg: CriticLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint Critic loss combining:
      1. TD/MC value regression: `V_phi(s_tilde) -> v_target`
      2. Joint Q regression: `Q_phi(s_tilde, c_fb, c_wg) -> q_target` (defaults to `v_target`)
      3. Optional policy-weighted V/Q consistency: `V_phi(s_tilde) ~ sum_{a,b} pi_fb(a) pi_wg(b) Q_phi(s,a,b)`
      4. Optional Stage 2.5 offline counterfactual return calibration:
         `V_phi(s_tilde_deliver) - V_phi(s_tilde_drop) -> delta_return_target`
    """
    c = cfg or CriticLossConfig()
    v_pred, q_mat = critic(s_tilde)
    bsz = s_tilde.shape[0]
    b_idx = torch.arange(bsz, device=s_tilde.device)
    q_taken = q_mat[b_idx, c_fb.long(), c_wg.long()]

    q_tgt = v_target if q_target is None else q_target
    loss_v = _reg_loss(v_pred, v_target.float(), c)
    loss_q = _reg_loss(q_taken, q_tgt.float(), c)

    total = c.value_coef * loss_v + c.q_coef * loss_q

    loss_cons = s_tilde.new_tensor(0.0)
    if pi_fb is not None and pi_wg is not None and c.consistency_coef > 0.0:
        joint_pi = pi_fb.unsqueeze(-1) * pi_wg.unsqueeze(-2)  # (B, 10, 10)
        v_from_q = (joint_pi * q_mat).sum(dim=(-2, -1))
        loss_cons = F.mse_loss(v_pred, v_from_q.detach())
        total = total + c.consistency_coef * loss_cons

    loss_cf = s_tilde.new_tensor(0.0)
    if cf_batch is not None and cf_batch.s_tilde_deliver.shape[0] > 0 and c.cf_calib_coef > 0.0:
        delta_v_pred = critic.queue_delta_v(cf_batch.s_tilde_deliver, cf_batch.s_tilde_drop)
        loss_cf = _reg_loss(delta_v_pred, cf_batch.delta_return_target.float(), c)
        total = total + c.cf_calib_coef * loss_cf

    metrics = {
        "critic_loss_total": float(total.detach().item()),
        "critic_loss_v": float(loss_v.detach().item()),
        "critic_loss_q": float(loss_q.detach().item()),
        "critic_loss_cons": float(loss_cons.detach().item()),
        "critic_loss_cf": float(loss_cf.detach().item()),
        "v_pred_mean": float(v_pred.detach().mean().item()) if bsz > 0 else 0.0,
        "q_taken_mean": float(q_taken.detach().mean().item()) if bsz > 0 else 0.0,
    }
    return total, metrics


def calibrate_critic_offline(
    critic: CCGPrivilegedCritic,
    s_tilde: torch.Tensor,
    c_fb: torch.Tensor,
    c_wg: torch.Tensor,
    returns: torch.Tensor,
    *,
    cf_batch: CounterfactualReturnBatch | None = None,
    steps: int = 80,
    lr: float = 1e-3,
    batch_size: int = 128,
    cfg: CriticLossConfig | None = None,
) -> dict[str, float]:
    """Offline Stage 2.5 calibration loop fitting V_phi & Q_phi to rollout & counterfactual returns."""
    optimizer = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    n = int(s_tilde.shape[0])
    critic.train()
    last_m: dict[str, float] = {}
    first_loss: float | None = None

    for step in range(max(1, int(steps))):
        optimizer.zero_grad(set_to_none=True)
        if n > batch_size:
            perm = torch.randperm(n, device=s_tilde.device)[:batch_size]
            s_b, fb_b, wg_b, r_b = s_tilde[perm], c_fb[perm], c_wg[perm], returns[perm]
        else:
            s_b, fb_b, wg_b, r_b = s_tilde, c_fb, c_wg, returns
        loss, last_m = compute_critic_loss(
            critic, s_b, fb_b, wg_b, r_b, cf_batch=cf_batch, cfg=cfg,
        )
        if first_loss is None:
            first_loss = last_m["critic_loss_total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
        optimizer.step()

    critic.eval()
    last_m["critic_loss_initial"] = float(first_loss or 0.0)
    last_m["calibration_steps"] = float(max(1, int(steps)))
    return last_m
