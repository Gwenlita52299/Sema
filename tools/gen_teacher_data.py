"""SEMA v3.1 Stage 1 Privileged Teacher Data Generation Engine (docs/ARCHITECTURE_V3.md §5.3).

Runs a frozen native CCG-10 information-shielded privileged teacher with uniform dual-scale
`[Global_t, Ego_t]` rendering (frame 12 per step, parallel Chromium pages) to produce:

  1. Diverse main trajectories (scalable to 200k-300k steps):
     - Initial horizontal jitter (`±16 px`) via `snapshot.js` / Box2D body offset at playable frame 0.
     - Sampled private start freeze delay `tau_priv in {0, 80}` (Mech I) and fog-region initial
       phase flip `theta in {"A", "B"}` (Mech II).
     - Safe advantage-threshold exploration `{c : A_teacher(s_t, c) >= -delta_safe}` with temperature
       `T in [0.4, 0.7]` for state coverage, while SFT labels ALWAYS use greedy optimal
       `c* = argmax_c pi_teacher(c | s_t^i)` (byte-exact `CCG-10` canonical string).
  2. 100%-aligned single-line CoT & length-mixed L0-L3 `<msg>`:
     - Single-line anchor `role@c,r [haz:...] aim:<subgoal>@c,r` (0% airborne `go:?`, 100% consistent
       with `c*` and `CCG-10` string).
     - Length-mixed `L0-L3` messages covering the 6 communication primitives
       (`NONE / NEED / HOLD / READY / RELEASE / ACK / REPORT`, plus `DO / DONE` compatibility).
  3. Counterfactual twin branches (scalable to 5k-10k pairs):
     - At cooperation trigger points saves `snap_t`, forks `deliver` vs `drop` (or conflicting
       `theta_1` vs `theta_2`) with bit-identical receiver visual history `o_{<=t}^j`, 100%
       physically verified through `tools/mech_validator.py`.
  4. No hallucinated messages as labels (`judge_message`):
     - Not at the exit door, when unblocked, or on duplicate active queue tasks.
     - No `DONE / READY / RELEASE` when `mech_validator.py` confirms no physical transition / traversal.
     - If the teacher says such a message all the same, the partner hears it, as in its training, and the row says so
       (`unlabelled_msg`): neither the message nor silence is a label there. A silent negative is a step in which nothing was said.
     - What the teacher says is drawn from its legal messages at the temperature it was selected with (`draw_message`), as in
       Stage 0.5; at temperature 0 it says its first choice. The label is the message that was said and passed the filter. The
       action label is still the teacher's best action. A row says how likely the teacher was to speak (`teacher_p_speak`), and a
       draw of silence makes no silent negative by itself.
  5. Strict holdout guard:
     - NEVER opens or generates data on holdout levels `{10, 13, 14, 18, 22, 25, 29, 32}`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
GW_DIR = ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"
for _p in (str(TOOLS_DIR), str(GW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import cot_aim  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import door_state as ds  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
import tape  # noqa: E402
import teacher_obs as tobs  # noqa: E402

# ------------------------------------------------------------------ constants & holdout guard

HOLDOUT_LEVELS: tuple[int, ...] = cs.HOLDOUT_LEVELS
HOLDOUT_SET: frozenset[int] = cs.HOLDOUT_SET
TRAIN_LEVELS: tuple[int, ...] = cs.TRAIN_LEVELS

GLOBAL_SIZE: tuple[int, int] = (448, 320)   # 140 visual tokens (de-letterboxed, partner hidden)
EGO_SIZE: tuple[int, int] = (256, 256)      # 64 visual tokens (1:1 native pixel crop, partner hidden)
STEP_FRAMES: int = 12                       # 6 slots * 2 frames = 200ms; render frame 12 only
DEFAULT_MAX_STEPS: int = 300             # step cap where no teacher says what it was trained with
DEFAULT_JITTER_PX: float = 16.0
DEFAULT_TAU_CHOICES: tuple[int, ...] = (0, 80)               # what the teachers are trained and measured with (stage05_train.MECH1_PAIR_DELAYS)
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
    max_steps_per_ep: int | None = None     # None: the horizon the level's teacher was trained with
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
    max_twin_share_per_level: float | None = None          # of target_twin_pairs; a level that has them gets no more twins
    max_twins_per_ep: int = 2               # the first messages of an episode that get twins; those with the same actions count too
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
    """Normalize teacher policy output into `{action_probs, advantages, comm_id, comm_probs, message_probs, message_temperature, waypoint, still}`.

    `comm_id` is the teacher's first choice among the legal messages. What it says is drawn from `message_probs` (`draw_message`);
    None: it always says its first choice. `waypoint` (`cot_aim.next_place`) is None where no way is known and for a stand-in that plays without looking: its CoT then
    aims where its action goes. `still` (`cot_aim.standing`): it is on the ground and does not move."""
    if isinstance(out, dict):
        probs = list(out.get("action_probs") or out.get("probs") or [])
        advs = out.get("advantages")
        comm_id = int(out.get("comm_id", 0))
        comm_probs = out.get("comm_probs")
        message_probs, message_temperature = out.get("message_probs"), out.get("message_temperature")
        waypoint, still = out.get("waypoint"), bool(out.get("still"))
    else:
        probs = list(getattr(out, "action_probs", getattr(out, "probs", ())))
        advs = getattr(out, "advantages", None)
        comm_id = int(getattr(out, "comm_id", 0))
        comm_probs = getattr(out, "comm_probs", None)
        message_probs, message_temperature = getattr(out, "message_probs", None), getattr(out, "message_temperature", None)
        waypoint, still = getattr(out, "waypoint", None), bool(getattr(out, "still", False))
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
        "message_probs": [float(p) for p in message_probs] if message_probs is not None else None,
        "message_temperature": message_temperature,
        "waypoint": waypoint,
        "still": still,
    }


# ------------------------------------------------------------------ what the teacher says

MESSAGE_RULE = "drawn at the selected temperature"           # in the settings of a run: data drawn otherwise does not mix with it


def message_probs(comm_logits: Sequence[float], temperature: float | None) -> list[float] | None:
    """The probabilities the teacher's messages are drawn from: its logits after the mask of legal messages, at the temperature it
    was selected with in Stage 0.5, as the training kernel draws them (`stage05_train.at_temperature` divides the weights by it).
    None at temperature 0 (or none given): then it says its first choice."""
    if not temperature:
        return None
    z = [float(x) / float(temperature) for x in comm_logits]
    top = max(z)
    p = [math.exp(x - top) for x in z]
    total = sum(p)
    return [x / total for x in p]


def step_rng(what: str, seed: int | str, t: int, role: str) -> random.Random:
    """The random numbers of one decision. They depend on nothing drawn before, so a replay, a fork and both branches of a twin
    draw the same at the same step: a difference between branches comes from what the teacher sees, not from the drawing."""
    return random.Random(f"{what}/{seed}/{t}/{role}")


def draw_message(out: dict[str, Any], seed: int | str, t: int, role: str) -> int:
    """The primitive the teacher says at this step. The one implementation for data generation, twins, DAgger and VoI.
    `out` is from `normalize_teacher_output`."""
    probs = out["message_probs"]
    if probs is None:
        return out["comm_id"]
    u, acc = step_rng("message", seed, t, role).random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i
    return max(i for i, p in enumerate(probs) if p > 0.0)  # rounding


def message_record(out: dict[str, Any], said: int, seed: int | str) -> dict[str, Any]:
    """What a sample keeps about the drawing. `teacher_p_speak`: how likely the teacher was to say anything at all here;
    `teacher_may_speak`: whether the protocol allowed it any message (None: not known, its messages are not drawn)."""
    probs = out["message_probs"]
    may = any(probs[1:]) if probs is not None else True if out["comm_id"] else None
    return {"message_seed": str(seed), "message_temperature": float(out["message_temperature"] or 0.0) if probs is not None else 0.0,
            "teacher_p_speak": round(1.0 - probs[0], 6) if probs is not None else float(out["comm_id"] != 0),
            "teacher_may_speak": may,
            "teacher_first_choice": COMM_PRIMITIVES[out["comm_id"]], "teacher_said": COMM_PRIMITIVES[said]}


def speech_stats(samples: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Counts (they can be added up) of how the labels speak against how the teacher speaks. No threshold is applied anywhere.

    Over the steps in which the teacher had a legal message (`may_speak`): `said` and `p_speak_sum`, the messages drawn and expected;
    `labelled`: said and a label; `unlabelled`: said and heard, but no label (the filter); `other`: said, but there was no text for it
    or the protocol refused it. Then said / may_speak is the teacher's rate and labelled / (may_speak - unlabelled) that of the labels.
    `drew_silence` / `drew_speech`: the draw went against the teacher's first choice. `mixed_*`: situations that the student's words
    describe alike (level, role, text input, reasoning) in which some samples are labelled with a message and some with silence."""
    n: dict[str, float] = dict.fromkeys(("samples", "may_speak", "said", "p_speak_sum", "labelled", "unlabelled", "other", "drew_silence",
                                         "drew_speech", "situations", "mixed_situations", "mixed_samples", "mixed_spoken"), 0)
    groups: dict[tuple, list[int]] = {}
    for s in samples:
        n["samples"] += 1
        if s.get("teacher_may_speak"):
            first, said = s["teacher_first_choice"] != "NONE", s["teacher_said"] != "NONE"
            n["may_speak"] += 1
            n["said"] += said
            n["p_speak_sum"] += s["teacher_p_speak"]
            n["labelled" if s["msg"] else "unlabelled" if s.get("unlabelled_msg") else "other"] += said
            n["drew_silence"] += first and not said
            n["drew_speech"] += said and not first
        if not s.get("unlabelled_msg"):
            groups.setdefault((s["level"], s["role"], s["current"]["extra"], s["cot"]), [0, 0])[bool(s.get("msg"))] += 1
    mixed = [g for g in groups.values() if g[0] and g[1]]
    n.update(p_speak_sum=round(n["p_speak_sum"], 3), situations=len(groups), mixed_situations=len(mixed),
             mixed_samples=sum(map(sum, mixed)), mixed_spoken=sum(g[1] for g in mixed))
    return n


# ------------------------------------------------------------------ Stage 0.5 / 4.1 direct wiring

# Data and its measurements stay below the scenarios that choose the levels (stage05_conflict_set.SET_SEED0 = 1_400_000_000, and
# OLD_SET_SEED0 = 1_300_000_000 of the choice before) and those of the final test (stage05_bench.TEST_SEED0 = 1_500_000_000). The last million is left out for seeds made from another one (`seed + t * 31`).
SCENARIO_SEEDS = 1_299_000_000


def draw_scenario_seed(rng: random.Random) -> int:
    """The seed of a scenario or an episode. All that play episodes for data or to measure it draw it here."""
    return rng.randrange(SCENARIO_SEEDS)


def sample_conflict_config(
    level: int,
    cfg: DataGenConfig,
    rng: random.Random,
    *,
    mechanism: str | None = None,
    theta: str | None = None,
) -> cs.ConflictConfig:
    """Sample a Mech I (`tau_priv`) or Mech II (`fog_radius=6`, `theta in {A, B}`) scenario via `conflict_scenarios`. `theta` is not drawn
    if it is given; everything else is then as with the other one, so that two episodes can be a pair."""
    lv = assert_train_level(level)
    mech = mechanism or ("mech2" if rng.random() < cfg.mech2_prob else "mech1")
    tau = rng.choice(cfg.tau_priv_choices)
    drawn = rng.choice(cfg.theta_choices)
    return cs.build_conflict_scenario(
        lv,
        mechanism=mech,
        tau_priv=tau,
        theta=theta or drawn,
        fog_radius_tiles=cfg.fog_radius_tiles,
        occlude_partner=True,
        seed=draw_scenario_seed(rng),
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
    """Query `dag_pbrs.DAGPBRS.role_subgoal` for the current `(target_xy, subgoal_kind)`.

    From the true state of all mechanisms, hidden ones too: never for a text a student learns (that is `cot_aim.next_place`)."""
    lv = assert_train_level(level)
    mech = step_rec.get("mechanisms") or {}
    if not mech:
        return None, None
    dag = dag_pbrs_obj if dag_pbrs_obj is not None else dp.get_dag_pbrs(lv)
    dstate = ds.dag_state(lv, step_rec, active_requests=active_requests, allow_holdout=False)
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
    group_memory: dict[str, dict[int, Any]] | None = None,
):
    """Build information-shielded actor obs `s_t^i` via `tools/teacher_obs.py` (0 partner coord leakage).

    `group_memory`: one dict per role and episode, first `{}` at step 0. Under a mask it is needed at every later step."""
    lv = assert_train_level(level)
    if step > 0 and not group_memory and conflict_cfg is not None and conflict_cfg.masks_remote_signals:
        raise ValueError(f"{role} at step {step} of an episode under a mask: what it saw before is missing (group_memory)")
    mech = mv.as_open(step_rec.get("mechanisms") or {})
    return tobs.build_actor_obs(
        lv,
        role,
        mech,
        step=step,
        max_steps=max_steps,
        task_queue=task_queue,
        conflict_cfg=conflict_cfg,
        comm_enabled=comm_enabled,
        group_memory=group_memory,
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
        vx=-float(c.get("vx") or 0.0),                     # mechanisms.js gives Box2D's velocity, which points the other way
        vy=-float(c.get("vy") or 0.0),
        grounded=bool(c.get("grounded", True)),
        prohibit_jump=bool(c.get("prohibitJump", False)),
        horizon=2,
    )
    return [bool(x) for x in mask]


class TeacherComm:
    """Connects the teacher's discrete primitives to the text messages of `sema_format.TaskQueue`, both ways.

    The teacher was trained on the queue inside batch_rollout.js, where a NEED/HOLD carries a mechanism group and the exact
    place of its button or lever. A text header has only colour, object and a 128 px cell, so `header` returns the rest in its second value,
    which goes with the message through the queue (`q.send(..., about=info)`); for messages the teacher did not write itself (the
    VLM's, in DAgger) it is looked up in the sidecar. What may be said, about what, comes from `strict_v3`.
    One instance per episode. It remembers nothing that matters: cooldowns and tasks are in the queue and go back with a snapshot.
    """

    COMM_ID = {"NEED": 1, "DO": 1, "HOLD": 2, "READY": 3, "RELEASE": 4, "DONE": 4, "ACK": 5, "REPORT": sv.REPORT}
    HEARD = ("enqueued", "ack", "ready", "release", "done")

    def __init__(self, level: int, sidecar: dict[str, Any], conflict_cfg: cs.ConflictConfig | None = None):
        import batch_rollout as br

        self.level = assert_train_level(level)
        self.sidecar = sidecar
        self.conflict_cfg = conflict_cfg
        self.rules = sv.level_of(self.level)
        self.dag_groups = [n["group"] for n in br.serialize_dag_nodes(self.level)]
        self.env: Any = None                               # the live game, if there is one: it knows the exact positions
        self.step: int | None = None                       # the step the teacher was last asked about

    def cooldowns(self, q: sf.TaskQueue) -> dict[str, int]:
        """`q.sent`, and the requests of somebody who does not know the group of what it asked for (the VLM)."""
        sent = dict(q.sent)
        said = [(ev["t"], ev["from"], ev["msg"]) for ev in q.log if "group" not in ev]
        said += [(at, who, msg) for at, who, msg, about in q.pending if not (about and "group" in about)]
        for at, who, msg in said:
            p = sf.parse_header(msg)
            if p and self.COMM_ID.get(p["type"]) in (sv.NEED, sv.HOLD):
                group = self._target(p)[0]
                key = f"{who}:{sv.PULLEY if group is None else group}"
                sent[key] = max(sent.get(key, at - q.delay), at - q.delay)
        return sent

    def legal(self, role: str, rec: dict[str, Any], q: sf.TaskQueue) -> sv.Legal:
        """What `role` may say now: strictV3Legal() of the kernel."""
        step = q.now if self.step is None else self.step
        if self.env is not None:
            bodies = self.env.bodies()
            pos, gates = bodies["chars"][role], sv.gates_at(self.rules, bodies["devices"], bodies["states"])
        else:                                              # recorder snapshots of tests: rounded, and the sprites'
            pos, gates = mv._char_pos(rec, role) or self.sidecar["spawn"][role], sv.gates_seen(self.rules, rec.get("mechanisms") or {})
        return sv.legal(self.rules, role, pos, gates, [(n, t["from"], t["acked"], t["ready"], t.get("zone")) for n, t in sorted(q.open.items())],
                        self.cooldowns(q), step, dag_groups=self.dag_groups, protocol=q.protocol,
                        said=q.said[role], **sv.rules_for(self.conflict_cfg, role, step))

    def header(
        self, role: str, comm_id: int, rec: dict[str, Any], q: sf.TaskQueue, _sidecar: dict[str, Any] | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """`comm_header_fn` of the collectors: primitive -> `(header, task_info)`, `(None, None)` if it may not be said now.

        `task_info` belongs into `q.send(..., about=task_info)`; for READY, ACK and RELEASE it is also what `mech_validator` needs.
        """
        may = self.legal(role, rec, q)
        if comm_id in (sv.READY, sv.RELEASE, sv.ACK) and may.allows(comm_id):
            return reference_header(q, role, COMM_PRIMITIVES[comm_id], self.sidecar)
        if comm_id == sv.REPORT and may.report is not None:
            return self.report_header(*may.report)
        ask = may.request(comm_id)
        if ask is None:
            return None, None
        pos = mv._char_pos(rec, role) or ask.xy
        # Ask for the thing that has to move, not for its button.
        dev = min((d for d in self.sidecar["devices"] if d.get("role") != "trigger" and d.get("group") == ask.group
                   and (ask.group is not None or d["type"] == "pulley")),
                  key=lambda d: math.hypot(float(d["x"]) - pos[0], float(d["y"]) - pos[1]))
        hdr = build_comm_header(COMM_PRIMITIVES[comm_id], color=se.group_color(ask.group), obj=str(dev["type"]),
                                cell=(int(float(dev["x"]) // 128), int(float(dev["y"]) // 128)))
        return hdr, {"group": ask.group, "xy": ask.xy, "key": ask.key, "sent_from": pos, "zone": ask.zone}

    def report_header(self, group: int, is_open: bool, at: tuple[float, float]) -> tuple[str, dict[str, Any]]:
        """A REPORT about the gate of `group` that is at `at` now. The text names the gate by its place on the map, as a request does."""
        n = min((i for i, (g, trig, xy) in enumerate(self.rules.devices) if g == group and not trig),
                key=lambda i: math.dist(self._now(i), at))
        dev = self.sidecar["devices"][n]
        hdr = build_comm_header("REPORT", color=se.group_color(group), obj=str(dev["type"]), is_open=is_open,
                                cell=(int(float(dev["x"]) // 128), int(float(dev["y"]) // 128)))
        return hdr, {"group": group}

    def _now(self, i: int) -> tuple[float, float]:
        return tuple(self.env.bodies()["devices"][i]) if self.env is not None else self.rules.devices[i][2]

    def queue(self, q: sf.TaskQueue) -> tobs.TeacherTaskQueue:
        """The queue as the teacher's observation encoder expects it."""
        tq = tobs.TeacherTaskQueue(capacity=q.capacity, delay=q.delay, next_id=q.next_id, protocol=q.protocol)
        for n, t in q.open.items():
            group, xy = self._target(t)
            tq.open_tasks[n] = tobs.QueueTask(
                task_id=n, sender=t["from"], comm_id=self.COMM_ID[t["kind"]], group=group, target_xy=xy,
                created_step=t["step"], acked=bool(t.get("acked")), ready=bool(t.get("ready")), zone=t.get("zone"))
        for ev in q.log:
            if ev["event"] in self.HEARD:
                receiver = "wg" if ev["from"] == "fb" else "fb"
                cid = self.COMM_ID[sf.parse_header(ev["msg"])["type"]]
                tq.last_received[receiver] = {"step": ev["t"], "sender": ev["from"], "comm_id": cid}
        tq.said = {r: dict(v) for r, v in q.said.items()}
        # A report about nothing on the map (the VLM's) says nothing in the teacher's language.
        known = {r: h if h and h["group"] in self.rules.groups else None for r, h in q.heard.items()}
        tq.heard = {r: h and {k: h[k] for k in ("group", "open", "step")} for r, h in known.items()}
        return tq

    def page_queue(self, q: sf.TaskQueue) -> dict[str, Any]:
        """The same queue in the form of makeTaskQueue() in batch_rollout.js (roles are 0 and 1 there)."""
        tq = self.queue(q)
        num = {"fb": 0, "wg": 1}
        last = [tq.last_received[r] for r in ("fb", "wg")]
        return {
            "nextId": tq.next_id, "pending": [], "messages": [],
            "open": [{"id": n, "sender": num[k.sender], "commId": k.comm_id, "group": k.group, "tx": k.target_xy[0],
                      "ty": k.target_xy[1], "acked": k.acked, "ready": k.ready} for n, k in sorted(tq.open_tasks.items())],
            "lastRecv": [None if m is None else {"commId": m["comm_id"], "step": m["step"]} for m in last],
            "heard": [tq.heard[r] for r in ("fb", "wg")],
        }

    def _target(self, task: dict[str, Any]) -> tuple[int | None, tuple[float, float]]:
        """Group and place of the button of a task, or of a parsed header."""
        if "xy" in task:
            return task["group"], task["xy"]
        cell = task.get("cell") or (0, 0)
        centre = (cell[0] * 128.0 + 64.0, cell[1] * 128.0 + 64.0)
        hits = mv._match_device(self.sidecar, cell, color=task.get("color"), obj_type=task.get("obj"))
        hits = [d for d in hits if d.get("group") is not None] or [d for d in hits if d["type"] == "pulley"]
        if not hits:
            return None, centre
        dev = min(hits, key=lambda d: math.hypot(float(d["x"]) - centre[0], float(d["y"]) - centre[1]))
        at = (float(dev["x"]), float(dev["y"]))
        return (None, at) if dev.get("group") is None else (int(dev["group"]), self.rules.trigger(int(dev["group"])) or at)


def reference_header(q: sf.TaskQueue, role: str, prim: str, sidecar: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    """`(header, task_info)` of READY, ACK or RELEASE for the task `role` means by it; `(None, None)` if there is none.

    `task_info` holds what `mech_validator` checks: the group for READY, and for RELEASE what the asker had to pass, as it was
    settled when the request was sent (`strict_v3.zone_of`)."""
    ref = q.task_for(role, prim)
    if ref is None:
        return None, None
    return build_comm_header(prim, task_ref=ref), mv.info_of_task(q.open[ref], sidecar)


def teacher_horizon(teacher_policy: Any, default: int) -> int:
    """Decision steps the teacher was trained to have. Its clock input is 1 - step / horizon, and horizons differ per level."""
    return int((getattr(teacher_policy, "metadata", None) or {}).get("horizon") or default)


class RecurrentMemory:
    """Hidden states of a recurrent teacher, per role, for one episode on one `live_env.LiveGameEnv`.

    They are kept in `env.carried`, which every snapshot of the environment saves and restores together with the game: a
    rewind, a fork or a replay goes on with the memory the teacher had in that state. An entry holds the memory before and
    after its step, so asking again about the same step (the branches of a twin start where the teacher has already been
    asked) does not count that step twice. A step that the teacher did not see is an error, never a zero state.
    """

    def __init__(self, policy: Any, env: Any):
        self.policy, self.env = policy, env

    def before(self, role: str, t: int) -> Any:
        last = self.env.carried.get(role)
        if last is None:
            if t:
                raise ValueError(f"{role}: the teacher has a memory and saw nothing before step {t}; call observe() at every step")
            return self.policy.init_hidden(1)
        if last["t"] not in (t, t - 1):
            raise ValueError(f"{role}: the teacher last saw step {last['t']}, not {t - 1}; call observe() at every step")
        return last["before" if last["t"] == t else "after"]

    def store(self, role: str, t: int, before: Any, after: Any) -> None:
        self.env.carried = {**self.env.carried, role: {"t": t, "before": before, "after": after}}


def make_teacher_policy_fn(
    teacher_policy: Any,
    level: int,
    *,
    conflict_cfg: cs.ConflictConfig | None = None,
    max_steps: int = 300,
    use_safety_mask: bool = True,
    comm: TeacherComm | None = None,
    env: Any = None,
) -> Callable[[str, dict[str, Any], sf.TaskQueue, int], Any]:
    """Wrap a Stage 0.5 `train_teacher.TeacherPolicy` for direct use in Stage 1 data gen & Stage 2 DAgger.

    Pass the episode's `TeacherComm` and its `header` as the collector's `comm_header_fn`; without it the teacher still
    sees the queue, with the targets of messages taken from the sidecar.

    With `env` (a `live_env.LiveGameEnv`) observation and safety mask come from the page, i.e. from the code the teacher
    was trained with. The Python versions used otherwise are approximations for tests without a browser.

    While somebody else plays (the VLM in DAgger), call `fn.observe(role, step_rec, q, t)` for both roles at every step:
    the teacher then looks without acting. What it saw in fog and, for a recurrent teacher, its hidden state are after that
    the same as if it had been fed the observations of this episode from the start, which is what a takeover needs.
    The clock runs over the horizon in the checkpoint; `max_steps` only counts for a teacher without one.
    """
    lv = assert_train_level(level)
    comm_enabled = bool(getattr(teacher_policy, "comm_enabled", True))
    max_steps = teacher_horizon(teacher_policy, max_steps)
    recurrent = getattr(teacher_policy, "recurrent", False)
    temperature = (getattr(teacher_policy, "metadata", None) or {}).get("temperature")

    def spoken(role: str, out: Any, obs: Any) -> Any:                 # the action stays the teacher's best one; only messages are drawn
        out.waypoint, out.still = cot_aim.next_place(lv, role, obs), cot_aim.standing(obs)
        out.message_probs = message_probs(out.comm_logits, temperature) if comm_enabled else None
        out.message_temperature = temperature
        return out

    if comm is None:
        comm = TeacherComm(lv, se.load_sidecar(lv), conflict_cfg)

    if env is not None:
        import batch_rollout as br

        comm.env = env
        dag_nodes = br.serialize_dag_nodes(lv)
        memory = RecurrentMemory(teacher_policy, env) if recurrent else None

        def _look(role: str, step_rec: dict[str, Any], q: sf.TaskQueue, t: int) -> tuple[Any, Any]:
            if step_rec is not env.get_step_record():
                raise ValueError("the live teacher can only be asked about the current state of the game")
            comm.step = t
            before = memory.before(role, t) if memory else None
            return env.teacher_obs(role, t, comm.page_queue(q), dag_nodes, max_steps), before

        def _live_fn(role: str, step_rec: dict[str, Any], q: sf.TaskQueue, t: int) -> Any:
            obs, before = _look(role, step_rec, q, t)
            out = spoken(role, teacher_policy.act(obs, greedy=True, safety_mask=env.safety_mask(role) if use_safety_mask else None,
                                            hidden=before, comm_mask=comm.legal(role, step_rec, q).mask if comm_enabled else None), obs)
            if memory:
                memory.store(role, t, before, out.hidden)
            return out

        def observe(role: str, step_rec: dict[str, Any], q: sf.TaskQueue, t: int) -> None:
            obs, before = _look(role, step_rec, q, t)
            if memory:
                memory.store(role, t, before, teacher_policy.act(obs, hidden=before).hidden)

        _live_fn.observe = observe
        return _live_fn

    if recurrent:
        raise ValueError(f"a {teacher_policy.mode} teacher has a memory, which is saved with the snapshots of a live environment: pass env")

    seen: dict[str, dict] = {"fb": {}, "wg": {}}

    def _fn(role: str, step_rec: dict[str, Any], q: sf.TaskQueue, t: int) -> Any:
        comm.step = t
        if t == 0:
            seen[role] = {}
        obs_i = build_teacher_actor_obs(
            lv, role, step_rec,
            step=t, max_steps=max_steps,
            task_queue=comm.queue(q) if comm_enabled else None,
            conflict_cfg=conflict_cfg,
            comm_enabled=comm_enabled,
            group_memory=seen[role],
        )
        smask = compute_teacher_safety_mask(lv, role, step_rec) if use_safety_mask else None
        return spoken(role, teacher_policy.act(obs_i, greedy=True, safety_mask=smask,
                                         comm_mask=comm.legal(role, step_rec, q).mask if comm_enabled else None), obs_i)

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


def aim_of(pos: tuple[float, float], action_id: int, target_pos: tuple[float, float] | None,
           still: bool = False) -> tuple[tuple[int, int], str]:
    """The cell that a CoT names, and how it was found (`cot_aim.aim_cell`): `aim_from` of a sample."""
    return cot_aim.aim_cell(_clamp_cell(*sf.cell(float(pos[0]), float(pos[1]))), action_id, target_pos, still)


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
    still: bool = False,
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

    (ac, ar), _ = aim_of((eff_x, y), eff_action, eff_target, still)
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
    if not cot_aim.fits((c, r), (ac, ar), parsed_id):
        return False, f"aim_{ac},{ar}_from_{c},{r}_inconsistent_with_{ccg10.ccg10_name(parsed_id)}"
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
    "REPORT": ("seen here", "right now", "as it stands"),
    "DO": ("please trigger", "hit switch", "open path"),
    "DONE": ("path open", "activated now", "all clear"),
}

L2_NOTES: dict[str, tuple[str, ...]] = {
    "NEED": ("blocked at obstacle, please trigger matching switch", "cannot pass here until mechanism opens"),
    "HOLD": ("keep this button pressed while I cross through", "stay on switch until I signal release"),
    "READY": ("reached staging spot, ready for your switch action", "positioned by gate, ready to cross now"),
    "RELEASE": ("fully crossed past the gate, safe to release", "cleared the controlled zone, you can leave switch"),
    "ACK": ("acknowledged your request, moving toward the trigger now", "taking this task and heading to the switch"),
    "REPORT": ("that is what I see from here", "I am close enough to see it now"),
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
    "REPORT": (
        "I am close to it and can see its state, so take this into account before you use a control",
        "you may not be able to see this from where you are, so here is how it stands at the moment",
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
    is_open: bool | None = None,
) -> str | None:
    """Build a canonical v3.1 message header matching `mech_validator.MSG_HEADER_V3_RE`."""
    prim = primitive.upper()
    c, r = _clamp_cell(cell[0], cell[1])
    if prim == "NONE":
        return None
    if prim in ("NEED", "HOLD"):
        return f"{prim} {color} {obj} @{c},{r}"
    if prim == "REPORT":
        return None if is_open is None else f"REPORT {color} {obj} @{c},{r} {'open' if is_open else 'closed'}"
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


@dataclass(frozen=True)
class MessageRules:
    """How the messages of a teacher are judged. The defaults are the rule; the other values are for measurements only."""
    deliver_refused: bool = True                           # False: as before, the partner does not hear it either
    remote_hold: bool = True                               # Mechanism I may ask for a HOLD from any distance (mech_validator.request_sites)


@dataclass(frozen=True)
class Verdict:
    msg: str | None = None                                 # what is said; None: nothing
    unlabelled: str | None = None                          # said, but no label for a student, for this reason
    silent: str | None = None                              # not said, for this reason: silence is right here
    look: str | None = None                                # a true REPORT: what the gate looks like (`report_look`)


PICTURE_OPPOSITE = "report_picture_opposite"


def report_look(head: dict[str, Any], sender: str, rec: dict[str, Any], sidecar: dict[str, Any], group: Any,
                gate_ways: Callable[[], dict[str, float | None]] | None) -> str:
    """Does the gate look like what a REPORT says? "opposite": it has more than half of its way still to go. A REPORT names the state of the
    switch, and the gate follows; the message is true and the partner hears it, but the picture teaches a student the contrary."""
    dev, _ = mv.reported_device(head, sender, rec, sidecar, group)
    way = None
    if gate_ways and dev:                                  # an id is kind@x,y of its place on the map, which may be rounded otherwise (level 31)
        ways = gate_ways()
        near = {k: math.dist([float(x) for x in k.split("@")[1].split(",")], (dev["x"], dev["y"]))
                for k in ways if k.startswith(dev["type"] + "@")}
        best = min(near, key=near.get, default=None)
        way = ways[best] if best is not None and near[best] <= 2 else None
    if way is None:
        return "unknown"
    return "opposite" if (way < 0.5 if head["open"] else way > 0.5) else "agrees"


def judge_message(
    sender: str,
    msg: str | None,
    step_rec: dict[str, Any],
    q: sf.TaskQueue,
    *,
    rules: MessageRules = MessageRules(),
    conflict: Any = None,
    gate_ways: Callable[[], dict[str, float | None]] | None = None,
    **context: Any,
) -> Verdict:
    """The one rule for the messages of a teacher, in the data generation, DAgger and the VoI measurement.

    The teachers were trained with every legal message reaching the partner. So one that a student must not learn is still
    delivered, with its task and its cooldown, and the step is marked: neither the message nor silence is a label there. Only
    what the protocol itself refuses is not said. `gate_ways`: `LiveGameEnv.gate_ways`, asked when a REPORT is said. `context`: the other arguments of `should_suppress_message`.
    """
    refused, why = should_suppress_message(sender, msg, step_rec, open_tasks=q.open, conflict=conflict if rules.remote_hold else None,
                                           **context)
    head = sf.parse_header(msg) if msg else None
    if not msg or not refused:
        if head is None or head["type"] != "REPORT":
            return Verdict(msg or None)
        look = report_look(head, sender, step_rec, context.get("sidecar") or {}, (context.get("task_info") or {}).get("group"), gate_ways)
        return Verdict(head["header"], unlabelled=PICTURE_OPPOSITE, look=look) if look == "opposite" else Verdict(msg, look=look)
    if not rules.deliver_refused or head is None or q.refuses(sender, head, mv._char_pos(step_rec, sender)):
        return Verdict(silent=why)
    # Without the note. The teacher chose the kind of the message alone; the note is from our templates, and here it is often untrue
    # ("waiting in front of the closed mechanism" at an open gate), while the partner and the speaker's own history would hold it.
    return Verdict(head["header"], unlabelled=why)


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
    conflict: Any = None,
) -> tuple[bool, str | None]:
    """Which messages of a teacher are no label for a student (`judge_message` says what happens to them).

    `conflict`: the scenario, which decides from where a HOLD may be asked for (`mech_validator.request_sites`).

    Returns `(suppress: bool, negative_type: str | None)`:
      - `("at_exit")` when sender is already at exit door.
      - `("own_request")` when `ACK` answers a request of the sender itself.
      - `("duplicate_task")` when an identical active task is already open in `TaskQueue`.
      - `("unblocked")` when `NEED`/`HOLD` targets a non-existent, far-away, or already-active group.
      - `("false_done_suppressed")` / `("false_release_suppressed")` when `mech_validator.py`
        confirms no physical state transition / traversal has occurred.
      - `("false_report_suppressed")` when what a REPORT says is not so, or its sender cannot see it.
    A true REPORT is a label at the exit as well: a request makes no sense there, but the partner may still need to know.
    """
    if not msg_text:
        return False, None

    parsed = mv.parse_msg_header(msg_text)
    if parsed is None:
        return True, "malformed_header"

    mtype = parsed["type"]
    if mtype == "REPORT":
        ok = mv.judge_report(parsed, sender, step_rec, sidecar or {}, conflict, group=(task_info or {}).get("group")).valid
        return not ok, None if ok else "false_report_suppressed"

    if _is_at_exit_door(sender, step_rec, sidecar):
        return True, "at_exit"

    tasks = open_tasks or {}

    if mtype == "ACK" and (tasks.get(parsed["ref"]) or {}).get("from") == sender:
        return True, "own_request"

    if _has_duplicate_active_task(sender, parsed, tasks):
        return True, "duplicate_task"

    if mtype in ("NEED", "HOLD") and sidecar is not None:
        hits = mv._match_device(sidecar, parsed["cell"], color=parsed["color"], obj_type=parsed["obj"])
        if not hits:
            return True, "unblocked"
        sender_p = mv._char_pos(step_rec, sender)
        if sender_p is not None:
            near = [d for d in mv.request_sites(mtype, hits, sender_p, step_rec, sidecar, conflict)
                    if not mv.unjudged_fan(sidecar, d.get("group"), conflict)]
            if not near:
                return True, "unblocked"
            # If the linked group is already active, sender is not blocked by it.
            if all(d.get("group") is not None and mv._group_state(step_rec, d["group"], conflict) == 1 for d in near):
                return True, "unblocked"

    if mtype in ("DONE", "READY"):
        steps = steps_so_far if steps_so_far is not None else [step_rec]
        idx = min(emit_step, len(steps) - 1)
        res = mv.validate_message(msg_text, sender, idx, steps, sidecar or {}, task_info=task_info, conflict=conflict)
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

def hash_frame_bytes(data: bytes | tape.Later) -> str:
    return data.mark() if isinstance(data, tape.Later) else hashlib.sha256(data).hexdigest()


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
    unlabelled_msg: str | None = None,
    unlabelled_reason: str | None = None,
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
    if unlabelled_msg and (msg or is_silent_negative):
        raise ValueError(f"{sample_id}: a step with an unlabelled message has neither a message nor silence as its label")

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
        # Said by the teacher and heard by the partner, but not a label. No label for silence either: train_sft masks it.
        "unlabelled_msg": unlabelled_msg,
        "unlabelled_reason": unlabelled_reason if unlabelled_msg else None,
        "mech_validated": bool(mech_validated),
        "source": source,
        "image_version": pc.IMAGES,
        "cot_version": pc.COT,
        "message_version": pc.MESSAGES,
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
    trigger_unlabelled: str | None = None                  # why `msg_a` is no label for its sender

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
            "trigger_unlabelled": self.trigger_unlabelled,
            "receiver_frame_hashes_a": self.receiver_frame_hashes_a,
            "receiver_frame_hashes_b": self.receiver_frame_hashes_b,
            "n_samples_a": len(self.samples_a),
            "n_samples_b": len(self.samples_b),
            "validation_a": self.validation_a,
            "action_diverged": self.action_diverged,
            "frames_bit_identical": self.frames_bit_identical,
        }


def twin_from_manifest(m: dict[str, Any], samples: Sequence[dict[str, Any]], hashes: Sequence[list[str]]) -> CounterfactualTwinPair:
    """The pair again from its line in a record, its rows, and the hashes of the pictures made since."""
    own = {f.name: m[f.name] for f in fields(CounterfactualTwinPair) if f.name in m}
    a, b = ([s for s in samples if s["twin_id"] == m["twin_id"] and s["twin_branch"] == m[k]] for k in ("branch_a_label", "branch_b_label"))
    if (len(a), len(b)) != (m["n_samples_a"], m["n_samples_b"]):
        raise ValueError(f"{m['twin_id']}: {len(a)} and {len(b)} rows, not {m['n_samples_a']} and {m['n_samples_b']}")
    return CounterfactualTwinPair(**{**own, "receiver_frame_hashes_a": hashes[0], "receiver_frame_hashes_b": hashes[1]}, samples_a=a, samples_b=b)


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
        "sent": dict(q.sent),
        "now": q.now,
        "level": q.level,
        "protocol": q.protocol,
        "expired": [dict(x) for x in q.expired],
        "said": {r: dict(v) for r, v in q.said.items()},
        "heard": {r: v and dict(v) for r, v in q.heard.items()},
    }


def _task_queue_restore(snap: dict[str, Any]) -> sf.TaskQueue:
    q = sf.TaskQueue(capacity=snap["capacity"], delay=snap["delay"])
    q.open = {int(k): dict(v) for k, v in snap["open"].items()}
    q.next_id = int(snap["next_id"])
    q.pending = list(snap["pending"])
    q.inbox = {k: list(v) for k, v in snap["inbox"].items()}
    q.log = [dict(x) for x in snap["log"]]
    q.sent, q.now, q.level, q.protocol = dict(snap["sent"]), snap["now"], snap["level"], snap["protocol"]
    q.expired = [dict(x) for x in snap["expired"]]
    q.said = {r: dict(v) for r, v in snap["said"].items()}
    q.heard = {r: v and dict(v) for r, v in snap["heard"].items()}
    return q


def is_news(q: sf.TaskQueue, receiver: str, msg: str, group: int | None) -> bool:
    """Does a REPORT tell `receiver` something else than the last one it heard?"""
    last, head = q.heard[receiver], sf.parse_header(msg)
    return head is not None and not (last and last["group"] == group and last["open"] == head["open"])


def untold(q: sf.TaskQueue, role: str, conflict: dict[str, Any] | None) -> bool | None:
    """Is a gate hidden from `role` about which nobody has told it yet? None if none is hidden. For the reader of the data: what the
    teacher does right at such a step it does without knowing, and no text of the sample says why."""
    hidden = mv.hidden_groups(conflict, role)
    return not (q.heard[role] and q.heard[role]["group"] in hidden) if hidden else None


def operated_untold(steps: Sequence[dict[str, Any]], q: sf.TaskQueue, conflict: dict[str, Any] | None) -> dict[str, Any] | None:
    """Mechanism II with a hidden group: when was the group that may be turned round first operated, and when had its operator first been
    told about it? Steps of the episode, or None. A right decision that comes before the message was habit or luck."""
    group = next(iter((conflict or {}).get("target_groups") or ()), None)
    who = next((r for r in ("fb", "wg") if group in mv.hidden_groups(conflict, r)), None)
    if who is None:
        return None
    on = [mv.trigger_state(r, group) for r in steps]
    return {"group": group, "operator": who, "theta": conflict.get("theta"),
            "operated_at": next((t for t in range(1, len(on)) if on[t] != on[t - 1]), None),
            "told_at": next((e["t"] for e in q.log if e.get("event") == "report" and e["from"] != who and e.get("group") == group), None)}


def _save_dual_frames(
    frames_dir: Path,
    prefix: str,
    role: str,
    t: int,
    glob_bytes: bytes | tape.Later,
    ego_bytes: bytes | tape.Later,
) -> tuple[str, str]:
    """Returns the two paths as the rows have them. Pictures to be drawn later are noted on the tape instead."""
    stem = f"{tape.name_of(frames_dir)}/{prefix}_{t:04d}_{role}"
    if isinstance(glob_bytes, tape.Later):
        tape.keep_picture(stem, glob_bytes)
    else:
        frames_dir.mkdir(parents=True, exist_ok=True)
        (frames_dir / f"{prefix}_{t:04d}_{role}_global.jpg").write_bytes(glob_bytes)
        (frames_dir / f"{prefix}_{t:04d}_{role}_ego.jpg").write_bytes(ego_bytes)
    return f"{stem}_global.jpg", f"{stem}_ego.jpg"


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
    message_seed: int | str | None = None,
    comm_header_fn: Callable[..., tuple[str | None, dict[str, Any] | None]] | None = None,
    rules: MessageRules = MessageRules(),
) -> CounterfactualTwinPair | None:
    """Fork `deliver` vs `drop` (or `theta_1` vs `theta_2`) from exact `snap_t`.

    Verifies:
      1. Receiver's visual history `o_{<=t}^j` is bit-identical across both branches.
      2. `deliver` branch is 100% physically verified via `tools/mech_validator.py`.
      3. Receiver's action sequence diverges between Branch A and Branch B.
    Returns `None` if physical verification or bit-identity fails.
    The receiver speaks in both branches as in the episode (`comm_header_fn`, without it only READY, ACK and RELEASE). The
    sender says nothing more, else it would ask again and `drop` would no longer mean that the request never arrives.
    What the receiver says is drawn, and worded, with the random numbers of the episode (`message_seed`), the same in both branches.
    """
    assert_train_level(env.level)
    receiver = "wg" if sender == "fb" else "fb"
    snap_key = f"twin_{twin_id}"
    env.save_snapshot(snap_key)
    q_snap = _task_queue_snapshot(base_queue)
    message_seed = seed if message_seed is None else message_seed

    def _run_branch(branch_label: str, inject_msg: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        env.load_snapshot(snap_key)
        q = _task_queue_restore(q_snap)
        if inject_msg:
            q.send(sender, inject_msg, trigger_step, about=task_info_a if inject_msg == msg_a else None,
                   at=mv._char_pos(env.get_step_record(), sender))
            q.pending.sort(key=lambda p: (p[0], p[1] != "fb"))       # in the order of the episode: Fireboy's first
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
            cot_r = build_aligned_cot(env.level, receiver, pos_r, c_r, target_pos=out_r["waypoint"], still=out_r["still"])

            said = draw_message(out_r, message_seed, t_cur, receiver)
            comm_r = COMM_PRIMITIVES[said]
            verdict, tier_r = Verdict(), None
            if comm_r != "NONE":
                hdr, info = (comm_header_fn(receiver, said, rec, q, sidecar) if comm_header_fn is not None
                             else reference_header(q, receiver, comm_r, sidecar))
                if hdr:
                    wording = step_rng("text", message_seed, t_cur, receiver)
                    tier_r = sample_msg_tier(wording)
                    verdict = judge_message(receiver, format_tiered_message(hdr, tier_r, wording), rec, q, rules=rules,
                                            conflict=conflict, sidecar=sidecar, task_info=info, gate_ways=getattr(env, "gate_ways", None))
                if verdict.msg:
                    q.send(receiver, verdict.msg, t_cur, about=info, at=pos_r)
            msg_r = None if verdict.unlabelled else verdict.msg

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
                unlabelled_msg=verdict.msg if verdict.unlabelled else None,
                unlabelled_reason=verdict.unlabelled,
                conflict=conflict,
                key=True,
                response=bool(extra_r),
                is_counterfactual=True,
                twin_id=twin_id,
                twin_branch=branch_label,
                mech_validated=True,
                source="stage1_counterfactual_twin",
                extra_meta={**message_record(out_r, said, message_seed), "untold": untold(q, receiver, conflict), "aim_from": aim_of(pos_r, c_r, out_r["waypoint"], out_r["still"])[1]},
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
                "msg": verdict.msg,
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
        env.load_snapshot(snap_key)                        # the episode goes on from the fork, not from the end of a branch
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
        conflict=conflict if rules.remote_hold else None,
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
    max_twins_per_ep: int | None = None,
    rules: MessageRules = MessageRules(),
) -> dict[str, Any]:
    """Collect one diverse teacher trajectory + anti-hallucination negatives + counterfactual twins."""
    if max_twins_per_ep is None:
        max_twins_per_ep = cfg.max_twins_per_ep
    assert_train_level(env.level)
    rng = random.Random(seed)
    temp = rng.uniform(cfg.temp_min, cfg.temp_max)
    q = sf.TaskQueue(level=env.level)

    samples: list[dict[str, Any]] = []
    twins: list[CounterfactualTwinPair] = []
    steps_records: list[dict[str, Any]] = []
    hist_by_role: dict[str, list[dict[str, Any]]] = {"fb": [], "wg": []}
    hash_by_role: dict[str, list[str]] = {"fb": [], "wg": []}
    silent_neg_count = unlabelled_count = 0
    looks: Counter[str] = Counter()                        # "group/look" of the true REPORTs
    outcome = "timeout"

    for t in range(cfg.max_steps_per_ep or DEFAULT_MAX_STEPS):
        q.deliver(t)
        rec = env.get_step_record()
        steps_records.append(rec)

        exec_actions: dict[str, int] = {}
        pending_triggers: list[tuple[str, str, dict[str, Any] | None, str | None]] = []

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
            cot = build_aligned_cot(env.level, role, pos, c_star, target_pos=out["waypoint"], still=out["still"])

            # Resolve proposed message from teacher's comm primitive
            comm_id = draw_message(out, seed, t, role)
            record = message_record(out, comm_id, seed)
            comm_prim = COMM_PRIMITIVES[comm_id]
            raw_header: str | None = None
            task_info: dict[str, Any] | None = None
            if comm_prim != "NONE":
                if comm_header_fn is not None:
                    raw_header, task_info = comm_header_fn(role, comm_id, rec, q, sidecar)
                elif comm_prim in ("ACK", "READY", "RELEASE"):
                    raw_header, task_info = reference_header(q, role, comm_prim, sidecar)

            tier: str | None = None
            proposed_msg: str | None = None
            if raw_header:
                wording = step_rng("text", seed, t, role)
                tier = sample_msg_tier(wording, cfg.tier_probs)
                proposed_msg = format_tiered_message(raw_header, tier, wording)

            verdict = judge_message(
                role,
                proposed_msg,
                rec,
                q,
                rules=rules,
                conflict=conflict,
                sidecar=sidecar,
                steps_so_far=steps_records,
                emit_step=t,
                task_info=task_info,
                gate_ways=getattr(env, "gate_ways", None),
            )
            if verdict.look:
                looks[f"{(task_info or {}).get('group')}/{verdict.look}"] += 1

            final_msg: str | None = None
            final_tier: str | None = None
            final_prim = "NONE"
            is_silent_neg, neg_type = False, verdict.silent
            if verdict.msg:
                q.send(role, verdict.msg, t, about=task_info, at=pos)
            if verdict.silent:
                is_silent_neg = True
                silent_neg_count += 1
            elif verdict.msg:
                if verdict.unlabelled:
                    unlabelled_count += 1
                else:
                    final_msg = verdict.msg
                    final_tier = tier
                    final_prim = comm_prim
                news = comm_prim == "REPORT" and is_news(q, "wg" if role == "fb" else "fb", verdict.msg, (task_info or {}).get("group"))
                # A REPORT whose gate still looks the other way is no label, but true and news: what the partner does then is worth a twin.
                if verdict.unlabelled in (None, PICTURE_OPPOSITE) and (comm_prim in ("NEED", "HOLD") or news) and collect_twins \
                        and len(twins) < max_twins_per_ep:
                    pending_triggers.append((role, verdict.msg, task_info, verdict.unlabelled))
            elif not record["teacher_may_speak"] and _is_at_exit_door(role, rec, sidecar):
                # Explicitly tag naturally silent at-exit steps as silent negatives for balance. Not where the teacher had a legal
                # message and silence was drawn: that is an ordinary step, without mark or extra weight.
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
                unlabelled_msg=verdict.msg if verdict.unlabelled else None,
                unlabelled_reason=verdict.unlabelled,
                mech_validated=True,
                source="stage1_teacher",
                extra_meta={**record, "untold": untold(q, role, conflict), "aim_from": aim_of(pos, c_star, out["waypoint"], out["still"])[1]},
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
                "msg": verdict.msg,
                "cot": cot,
            })
            hash_by_role[role] = (hash_by_role[role][-2:] + [hash_frame_bytes(g_bytes), hash_frame_bytes(e_bytes)])

        # Generate counterfactual twins before advancing physics if a cooperation trigger fired
        for trig_sender, trig_msg, trig_task_info, trig_unlabelled in pending_triggers:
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
                message_seed=seed,
                comm_header_fn=comm_header_fn,
                rules=rules,
            )
            if twin is not None:
                twin.trigger_unlabelled = trig_unlabelled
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
        "unlabelled_messages": unlabelled_count,
        "report_looks": dict(looks),
        "decision": operated_untold(steps_records, q, conflict),
    }


# ------------------------------------------------------------------ writer & CLI

def drop_unused_frames(frames_dir: Path, kept: Iterable[Any]) -> int:
    """Remove the pictures of every twin but `kept`: of those with the same actions, and of those that the validator refused. No row names
    them, and they were a fifth of all pictures."""
    names, n = {tw.twin_id for tw in kept}, 0
    for f in (frames_dir / "twins").glob("*.jpg"):
        if re.sub(r"_(deliver|drop)_\d+_(fb|wg)_(ego|global)$", "", f.stem) not in names:
            f.unlink()
            n += 1
    return n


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
        "unlabelled_messages": sum(1 for s in samples if s.get("unlabelled_msg")),
        "speech": speech_stats(samples),
        "image_version": pc.IMAGES,
        "cot_version": pc.COT,
        "message_version": pc.MESSAGES,
        "aim_from": cot_aim.reasons(samples),
        "config": asdict(cfg) if cfg is not None else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# (live environment, conflict scenario) -> (teacher_fn, comm_header_fn) for one episode
TeacherFactory = Callable[[Any, cs.ConflictConfig], tuple[Callable[..., Any], Callable[..., Any] | None]]


TEACHER_HELP = ("Stage 0.5 teachers with messages: the directory of a run (oracle_comm/ and oracle_comm_gru/ with level_NN.pt), "
                "which gives every level the better of the two, or one checkpoint")
PARTIAL_HELP = "with a directory: also take levels of which only one of the two teachers is finished"
TRIAL_HELP = ("SMOKE RUNS ONLY: also take the weights of the five-level trial of REPORT, whose metadata name the protocol of that trial. All "
              "that is made with them is marked not_for_training, which packing and training refuse")
TRIAL_PROTOCOLS = ("strict-v3.2+report-trial",)            # the messages of strict-v3.3 before they had that name; no scenario_rule yet
COMM_FAMILIES = ("oracle_comm", "oracle_comm_gru")         # Stage 0.5 teachers with messages, without and with a memory


def _choose_checkpoint(root: Path, level: int, allow_partial: bool) -> tuple[Path, dict[str, float]]:
    """The better of the two finished teachers with messages of a level, by the score of Stage 0.5's own model selection
    (win rate on its selection seeds; as in stage05_bench.better, a tie goes to the network without memory)."""
    scores: dict[str, float] = {}
    for fam in COMM_FAMILIES:
        ckpt = root / fam / f"level_{level:02d}.pt"
        if ckpt.exists() and ckpt.with_suffix(".done").exists():
            scores[fam] = float(json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))["best"])
    if not scores or (len(scores) < len(COMM_FAMILIES) and not allow_partial):
        raise SystemExit(f"level {level}: {sorted(scores) or 'none'} of {COMM_FAMILIES} finished in {root}"
                         + ("; --partial-teachers takes what is there" if scores else ""))
    return root / max(scores, key=scores.__getitem__) / f"level_{level:02d}.pt", scores


def load_teacher(ckpt: str | Path, *, device: str = "cpu", max_steps: int = 300, levels: Sequence[int] | None = None,
                 allow_partial: bool = False, trial: bool = False) -> TeacherFactory:
    """Stage 0.5 teachers with messages, with or without a memory, as a factory of per-episode teachers.

    `ckpt` is one checkpoint, or the directory of a Stage 0.5 run (`<family>/level_NN.pt`): then every one of `levels` gets the
    better of its two families. All are read and checked here, before a browser starts. A checkpoint that names its level is
    refused for any other. `make.manifest` says which weights each level uses; `make.horizon(level)` is its step limit.
    `trial`: smoke runs only, see TRIAL_HELP; everything else is checked as always.
    """
    import hashlib

    import stage05_train as s5
    import torch
    import train_teacher as tt

    torch.set_num_threads(1)                               # one thread per page is enough for a small network
    root = Path(ckpt)
    policies: dict[int | None, Any] = {}
    manifest: dict[str, dict[str, Any]] = {}

    def read(path: Path, level: int | None, scores: dict[str, float] | None) -> None:
        policy = tt.TeacherPolicy.from_checkpoint(path, device=device)
        meta = policy.metadata
        # no_comm_mlp is stored as an oracle_comm network whose metadata says that the channel was cut.
        if not policy.comm_enabled or not meta.get("comm", True):
            raise SystemExit(f"{path} is a teacher without messages ({meta.get('family', policy.mode)}); use oracle_comm or oracle_comm_gru")
        if policy.obs_dim != tobs.OBS_DIM_V3:
            raise SystemExit(f"{path} takes {policy.obs_dim} inputs, not the {tobs.OBS_DIM_V3} of the Stage 0.5 observation")
        old = trial and meta.get("protocol") in TRIAL_PROTOCOLS and meta.get("scenario_rule") is None
        if meta.get("protocol") != sv.PROTOCOL and not old:
            raise SystemExit(f"{path} was trained with the messages of {meta.get('protocol')}, not of {sv.PROTOCOL}: such weights are only "
                             "for replays in the kernel with that protocol, not for data")
        if meta.get("memory_rule") != s5.MEMORY_RULE:
            raise SystemExit(f"{path} was trained with the memory rule {meta.get('memory_rule')}, not {s5.MEMORY_RULE}: its waypoints were others")
        if meta.get("scenario_rule") != s5.SCENARIO_RULE and not old:
            raise SystemExit(f"{path} was trained with the scenarios of {meta.get('scenario_rule')}, not of {s5.SCENARIO_RULE}")
        if level is not None and int(meta.get("level", level)) != level:
            raise SystemExit(f"{path} was trained on level {meta['level']}, not on level {level}")
        policies[level] = policy
        manifest["all" if level is None else str(level)] = {
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16], "mode": policy.mode,
            "selection": scores, "temperature": meta.get("temperature"), "protocol": meta["protocol"], "memory_rule": meta["memory_rule"],
            "scenario_rule": meta.get("scenario_rule"), "horizon": teacher_horizon(policy, max_steps), **({"trial": True} if trial else {})}

    if root.is_dir():
        if not levels:
            raise ValueError("a directory of teachers needs the levels to read")
        for lv in levels:
            path, scores = _choose_checkpoint(root, assert_train_level(lv), allow_partial)
            read(path, lv, scores)
    else:
        read(root, None, None)
        own = policies[None].metadata.get("level")
        wrong = [lv for lv in levels or () if own is not None and lv != int(own)]
        if wrong:
            raise SystemExit(f"{root} was trained on level {own}, not on {wrong}; give the directory with the teachers of all levels")

    def policy_of(level: int) -> Any:
        p = policies.get(level, policies.get(None))
        if p is None:
            raise ValueError(f"no teacher was loaded for level {level}")
        if int(p.metadata.get("level", level)) != level:
            raise ValueError(f"the teacher of level {p.metadata['level']} cannot play level {level}")
        return p

    def make(env: Any, conflict: cs.ConflictConfig):
        comm = TeacherComm(env.level, se.load_sidecar(env.level), conflict)
        fn = make_teacher_policy_fn(policy_of(env.level), env.level, conflict_cfg=conflict, max_steps=max_steps, comm=comm, env=env)
        return fn, comm.header

    make.not_for_training = trial or any(p.metadata.get("not_for_training") for p in policies.values())
    make.manifest = manifest
    make.policy = policy_of
    make.horizon = lambda level: teacher_horizon(policy_of(level), max_steps)
    return make


def _smoke_teacher(env: Any, _conflict: cs.ConflictConfig):
    import live_env

    return live_env.ref_action_teacher(env.level), None


def _smoke_comm_teacher(env: Any, _conflict: cs.ConflictConfig):
    import live_env

    return live_env.ref_comm_teacher(env)


def mark_not_for_training(samples: Sequence[dict[str, Any]]) -> None:
    """Smoke-run rows. pack_sft.py keeps the mark and train_sft.py refuses it unless told that this is a smoke run."""
    for s in samples:
        s["not_for_training"] = True


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def twin_cap(cfg: DataGenConfig, rows: Iterable[dict[str, Any]], level: int) -> int:
    """How many twins the next episode of a level may get. Episodes that run at the same time do not know of each other's."""
    if cfg.max_twin_share_per_level is None:
        return cfg.max_twins_per_ep
    had = sum(r["twins"] for r in rows if r["kept"] and r["level"] == level)
    return max(0, min(cfg.max_twins_per_ep, math.floor(cfg.max_twin_share_per_level * cfg.target_twin_pairs + 1e-9) - had))


def generate_dataset(
    cfg: DataGenConfig,
    make_teacher: TeacherFactory,
    *,
    teacher: str,
    smoke: bool = False,
    keep_failed: bool = False,
    headless: bool = True,
    record_only: bool = False,
    extra_steps: bool = True,
) -> dict[str, Any]:
    """Play teacher episodes in the real game until the targets are met; writes the Stage 1 dataset to `cfg.output_dir`.

    Every kept episode is written to `episodes/<id>/` as soon as it ends, and the shards are joined at the end, so a run
    that stops half way continues when started again with the same settings (targets and page count may change).
    `record_only`: no pictures and no rows, but `records/<id>.json.xz`, from which `render_records.py` makes this very dataset (tape.py).
    Runs until both targets are met, but not beyond twice the step target if twins stay rare (`extra_steps` False: not beyond the step target). Levels take turns.
    """
    import batch_rollout as br
    import live_env

    cfg.validate()
    unusable = smoke or bool(getattr(make_teacher, "not_for_training", False))
    horizon = getattr(make_teacher, "horizon", None)
    out = ROOT / cfg.output_dir
    ep_dir, frames = out / "episodes", out / "frames"
    settings = {k: v for k, v in asdict(cfg).items() if k not in ("target_steps", "target_twin_pairs", "num_pages")}
    settings = json.loads(json.dumps({**settings, "teacher": teacher, "smoke": smoke, "keep_failed": keep_failed,
                                      "teachers": getattr(make_teacher, "manifest", None),
                                      "image_version": pc.IMAGES, "cot_version": pc.COT, "messages": MESSAGE_RULE, "message_version": pc.MESSAGES,
                                      "protocol": sv.PROTOCOL, "scenarios": f"{cs.HIDING_RULE}/{cs.mech2_groups()['version']}",
                                      **({"record_only": tape.VERSION} if record_only else {})}))
    outside = {lv: m["temperature"] for lv, m in (getattr(make_teacher, "manifest", None) or {}).items()
               if m["temperature"] is not None and not cfg.temp_min <= m["temperature"] <= cfg.temp_max}
    if outside:
        print(f"selected with another temperature than the {cfg.temp_min}-{cfg.temp_max} played here (level: temperature): {outside}", flush=True)
    ep_dir.mkdir(parents=True, exist_ok=True)
    run_file = out / "run.json"
    if run_file.exists():
        if json.loads(run_file.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{out} holds a run with other settings; choose another --out")
    else:
        run_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # Every episode that ended is one line here, kept or not; the line is written last.
    log = out / "episodes.jsonl"
    if log.exists() and (text := log.read_bytes()) and not text.endswith(b"\n"):
        log.write_bytes(text[:text.rfind(b"\n") + 1])      # killed while it wrote the last line: that episode is played again
    done = {r["episode"]: r for r in _read_jsonl(log)} if log.exists() else {}
    rows = list(done.values())

    def totals() -> tuple[int, int]:
        kept = [r for r in rows if r["kept"]]
        return sum(r["n_steps"] for r in kept), sum(r["twins"] for r in kept)

    def enough() -> bool:
        steps, twins = totals()
        return steps >= cfg.target_steps and (not extra_steps or twins >= cfg.target_twin_pairs or steps >= 2 * cfg.target_steps)

    def jobs():
        n = 0
        while True:
            lv = cfg.levels[n % len(cfg.levels)]
            ep = f"L{lv:02d}_s{cfg.seed}_{n:06d}"
            if ep not in done:
                yield {"episode": ep, "level": lv, "n": n}
            n += 1

    def play(i: int, job: dict[str, Any]) -> dict[str, Any]:
        lv, ep = job["level"], job["episode"]
        # Episodes of a level come in pairs that differ in nothing but theta, where there is one (order: every level once, then once more).
        lap, at = divmod(job["n"], len(cfg.levels))
        first, theta = (lap - lap % 2) * len(cfg.levels) + at, "AB"[lap % 2] if set(cfg.theta_choices) == {"A", "B"} else None
        rng = random.Random(f"{cfg.seed}/{first if theta else job['n']}")
        if smoke:                                          # the reference actions only work from the reference start
            conflict, jitter = cs.ConflictConfig(level=lv), (0.0, 0.0)
        else:
            conflict = sample_conflict_config(lv, cfg, rng, theta=theta)
            if theta and conflict.mechanism != "mech2" and lap % 2:      # Mechanism I has no theta: no pair, so another draw
                rng = random.Random(f"{cfg.seed}/{job['n']}/mech1")
                conflict = sample_conflict_config(lv, cfg, rng, mechanism="mech1")
            jitter = tuple(rng.uniform(-cfg.jitter_px, cfg.jitter_px) for _ in range(2))
        look = look_of(cfg.seed, first if theta and conflict.mechanism == "mech2" else job["n"])
        env = pool.open(i, lv, br.level_seed(lv), conflict=conflict, jitter_px=jitter, look=look)
        if record_only:
            env.draw = False
            env = tape.TapeEnv(env)
        teacher_fn, header_fn = make_teacher(env, conflict)
        cap = horizon(lv) if horizon else DEFAULT_MAX_STEPS
        ep_cfg = replace(cfg, max_twins_per_ep=twin_cap(cfg, rows, lv), max_steps_per_ep=min(cap, cfg.max_steps_per_ep or cap) if horizon else cfg.max_steps_per_ep)
        shutil.rmtree(frames / ep, ignore_errors=True)     # left by an interrupted run
        res = collect_episode_from_env(
            env, teacher_fn, episode=ep, sidecar=se.load_sidecar(lv), frames_dir=frames / ep, cfg=ep_cfg,
            seed=draw_scenario_seed(rng), conflict=conflict_meta(conflict), comm_header_fn=header_fn)
        kept = keep_failed or res["outcome"] == "success"
        twins = [tw for tw in res["twins"] if tw.action_diverged]
        if kept:
            if smoke:
                for s in res["samples"]:
                    s["source"] = "smoke_ref"
            if unusable:
                for rows_ in (res["samples"], *(b for tw in twins for b in (tw.samples_a, tw.samples_b))):
                    mark_not_for_training(rows_)
            if record_only:
                size = tape.write_record(
                    out / "records" / f"{ep}{tape.SUFFIX}", env, [*res["samples"], *(s for tw in twins for s in tw.samples_a + tw.samples_b)], frames / ep,
                    kind="stage1", episode=ep, browser=pool.version(i), weights=weights_of(make_teacher, lv),
                    start=tape.start_of(lv, br.level_seed(lv), conflict, jitter, look), main_rows=len(res["samples"]),
                    twins=[{**tw.to_manifest(), "receiver_frame_hashes_a": None, "receiver_frame_hashes_b": None} for tw in twins])
            else:
                write_dataset_shards(ep_dir / ep, res["samples"], twins, cfg=cfg)
                drop_unused_frames(frames / ep, twins)
        else:
            shutil.rmtree(frames / ep, ignore_errors=True)
        return {"episode": ep, "level": lv, "seed": res["seed"], "outcome": res["outcome"], "kept": kept, "n_steps": res["n_steps"],
                "twins": len(twins) if kept else 0, "twins_same_actions": len(res["twins"]) - len(twins),
                "twin_order": "".join("01"[tw.action_diverged] for tw in res["twins"]),      # in the order of the messages; 1: other actions
                "messages": sum(1 for s in res["samples"] if s["msg"]), "conflict": conflict_meta(conflict),
                "report_looks": res["report_looks"], "decision": res["decision"], "pair": f"L{lv:02d}_{first:06d}" if theta and conflict.mechanism == "mech2" else None,
                "jitter_px": [round(x, 2) for x in jitter], "look": look, **({"record_bytes": size} if record_only and kept else {})}

    t0 = time.time()

    def on_result(_job: dict[str, Any], row: dict[str, Any]) -> bool:
        rows.append(row)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        steps, twins = totals()
        print(f"[{time.time() - t0:6.0f}s] {row['episode']} {row['outcome']} {row['n_steps']} steps, {row['twins']} twins | "
              f"kept {steps}/{cfg.target_steps} steps, {twins}/{cfg.target_twin_pairs} twins", flush=True)
        if len(rows) >= max(50, 3 * len(cfg.levels)) and not steps:
            raise SystemExit(f"none of {len(rows)} episodes succeeded: is this teacher trained? (--keep-failed keeps them)")
        return enough()

    failed = 0
    if not enough():
        with live_env.LivePool(cfg.num_pages, headless=headless) as pool:
            failed = pool.run(jobs(), play, on_result)
    if record_only:
        return _record_summary(out, rows, cfg, failed_loads=failed, smoke=unusable, seconds=time.time() - t0)
    return _join_episodes(out, rows, cfg, failed_loads=failed, smoke=unusable)


def look_of(seed: int | str, n: int) -> int:
    """What the decorations of episode n look like at its start (`LivePool.open`)."""
    import live_env

    return random.Random(f"look/{seed}/{n}").randrange(live_env.LOOKS)


def weights_of(make_teacher: Any, level: int) -> str | None:
    """Hash of the weights that play a level; None without a teacher (reference replay)."""
    m = getattr(make_teacher, "manifest", None) or {}
    return (m.get(str(level)) or m.get("all") or {}).get("sha256")


def _record_summary(out: Path, rows: list[dict[str, Any]], cfg: DataGenConfig, *, failed_loads: int, smoke: bool, seconds: float) -> dict[str, Any]:
    kept = [r for r in rows if r["kept"]]
    steps, size = sum(r["n_steps"] for r in kept), sum(r["record_bytes"] for r in kept)
    summary = {
        "not_for_training": smoke, "pictures": "not drawn yet: tools/render_records.py", "episodes_played": len(rows), "episodes_kept": len(kept),
        "outcomes": dict(Counter(r["outcome"] for r in rows)), "failed_loads": failed_loads, "env_steps": steps,
        "twin_pairs": sum(r["twins"] for r in kept), "messages": sum(r["messages"] for r in kept), "levels": sorted({r["level"] for r in kept}),
        "holdout_touched": 0, "decisions": decision_stats(kept), "report_looks": report_looks(kept),
        "record_kb": round(size / 1024, 1), "record_kb_per_1000_steps": round(size / 1.024 / max(1, steps), 1), "seconds_of_this_run": round(seconds),
        "config": asdict(cfg)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def conflict_meta(c: cs.ConflictConfig) -> dict[str, Any]:
    """The `conflict` field of a sample."""
    return {"mechanism": c.mechanism, "tau_priv": max(c.private_delay_fb, c.private_delay_wg), "delayed_role": c.delayed_role,
            "theta": c.phase_theta if c.mechanism == "mech2" else None, "flip_groups": list(c.flip_groups),
            "target_groups": list(cs.select_mech2_flip_group(c.level)) if c.mechanism in ("mech2", "both") else [], "hiding_rule": c.hiding_rule, "hidden": c.to_js_config()["hidden"]}


def decision_stats(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Kept episodes of Mechanism II with a hidden group, per theta: did the operator act before it had been told? (`operated_untold`)"""
    out: dict[str, dict[str, int]] = {}
    for d in (r.get("decision") for r in rows):
        if d:
            n = out.setdefault(str(d["theta"]), dict.fromkeys(("episodes", "operated_told", "operated_untold", "left_told", "left_untold"), 0))
            n["episodes"] += 1
            at, told = d["operated_at"], d["told_at"]
            n[("left_" if at is None else "operated_") + ("untold" if told is None or (at is not None and told > at) else "told")] += 1
    return out


def report_looks(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Level and group -> how many true REPORTs agreed with the picture, were opposite to it (no labels), or could not be judged."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        for k, v in (r.get("report_looks") or {}).items():
            group, look = k.split("/")
            n = out.setdefault(f"L{r['level']:02d}/{group}", {"agrees": 0, "opposite": 0, "unknown": 0})
            n[look] += v
    for n in out.values():
        n["share_opposite"] = round(n["opposite"] / sum(n.values()), 3)
    return dict(sorted(out.items()))


def _join_episodes(out: Path, rows: list[dict[str, Any]], cfg: DataGenConfig, *, failed_loads: int, smoke: bool) -> dict[str, Any]:
    """Concatenate the shards of all kept episodes, in episode order, and add up their summaries."""
    kept = sorted((r for r in rows if r["kept"]), key=lambda r: r["episode"])
    parts = [out / "episodes" / r["episode"] for r in kept]
    for name in ("stage1_main.jsonl", "stage1_twins.jsonl", "twins_manifest.jsonl"):
        with (out / name).open("w", encoding="utf-8") as f:
            for p in parts:
                f.write((p / name).read_text(encoding="utf-8"))
    sums = [json.loads((p / "summary.json").read_text(encoding="utf-8")) for p in parts]
    n = sum(s["main_samples"] for s in sums)
    outcomes: dict[str, int] = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    summary = {
        "schema_version": "v3.1",
        "not_for_training": smoke,
        "episodes_played": len(rows),
        "episodes_kept": len(kept),
        "outcomes": outcomes,
        "failed_loads": failed_loads,
        "env_steps": sum(r["n_steps"] for r in kept),
        "target_steps": cfg.target_steps,
        "main_samples": n,
        "twin_pairs": sum(s["twin_pairs"] for s in sums),
        "target_twin_pairs": cfg.target_twin_pairs,
        "twins_dropped_same_actions": sum(r["twins_same_actions"] for r in rows),
        "twin_samples": sum(s["twin_samples"] for s in sums),
        "levels": sorted({lv for s in sums for lv in s["levels"]}),
        "holdout_touched": 0,
        "cot_ccg10_aligned_rate": round(sum(s["cot_ccg10_aligned_rate"] * s["main_samples"] for s in sums) / max(1, n), 6),
        "airborne_go_q_rate": round(sum(s["airborne_go_q_rate"] * s["main_samples"] for s in sums) / max(1, n), 6),
        "msg_tier_counts": {t: sum(s["msg_tier_counts"][t] for s in sums) for t in MSG_TIERS},
        "silent_negatives": sum(s["silent_negatives"] for s in sums),
        "unlabelled_messages": sum(s["unlabelled_messages"] for s in sums),
        "speech": speech_stats(json.loads(x) for x in (out / "stage1_main.jsonl").open(encoding="utf-8")),
        "decisions": decision_stats(kept),
        "report_looks": report_looks(kept),
        "image_version": pc.IMAGES,
        "cot_version": pc.COT,
        "message_version": pc.MESSAGES,
        "aim_from": {k: sum(s["aim_from"].get(k, 0) for s in sums) for k in sorted({k for s in sums for k in s["aim_from"]})},
        "config": asdict(cfg),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-ckpt", help=TEACHER_HELP)
    ap.add_argument("--partial-teachers", action="store_true", help=PARTIAL_HELP)
    ap.add_argument("--trial-teachers", action="store_true", help=TRIAL_HELP)
    ap.add_argument("--levels", type=int, nargs="*", default=list(TRAIN_LEVELS))
    ap.add_argument("--target-steps", type=int, default=250_000)
    ap.add_argument("--target-twins", type=int, default=6_000)
    ap.add_argument("--max-twins-per-episode", type=int, default=DataGenConfig.max_twins_per_ep,
                    help="with 2, 250,000 steps give about 1,600 twins (v3.3 smoke run), and the run goes on to twice the steps")
    ap.add_argument("--max-twin-share-per-level", type=float, help="no level gets more than this share of --target-twins, e.g. 0.15")
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--jitter-px", type=float, default=DEFAULT_JITTER_PX)
    ap.add_argument("--delta-safe", type=float, default=DEFAULT_DELTA_SAFE)
    ap.add_argument("--temp-min", type=float, default=DEFAULT_TEMP_RANGE[0])
    ap.add_argument("--temp-max", type=float, default=DEFAULT_TEMP_RANGE[1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sft/v3_stage1")
    ap.add_argument("--max-steps", type=int, help="step cap of an episode; by default, and at most, what the teacher was trained with")
    ap.add_argument("--device", default="cpu", help="device of the teacher network")
    ap.add_argument("--keep-failed", action="store_true", help="keep episodes that ended in death or at the step cap")
    ap.add_argument("--smoke-ref", action="store_true",
                    help="no teacher: replay the Stage 0 reference episodes to test the pipeline; NOT training data")
    ap.add_argument("--smoke-ref-comm", action="store_true",
                    help="as --smoke-ref, but the roles ask each other for help, so that there are messages and twins")
    ap.add_argument("--no-extra-steps", action="store_true",
                    help="stop at --target-steps even with too few twins; the same command with more steps goes on from there")
    ap.add_argument("--record-only", action="store_true",
                    help="draw nothing: keep what was played in <out>/records, small enough for git; tools/render_records.py makes the dataset from it")
    ap.add_argument("--dry-run", action="store_true", help="validate config, holdout guard, and teacher wiring only")
    a = ap.parse_args(argv)

    cfg = DataGenConfig(
        levels=tuple(a.levels),
        target_steps=a.target_steps,
        target_twin_pairs=a.target_twins,
        num_pages=a.pages,
        max_steps_per_ep=a.max_steps,
        jitter_px=a.jitter_px,
        delta_safe=a.delta_safe,
        temp_min=a.temp_min,
        temp_max=a.temp_max,
        max_twins_per_ep=a.max_twins_per_episode,
        max_twin_share_per_level=a.max_twin_share_per_level,
        seed=a.seed,
        output_dir=a.out,
    )
    cfg.validate()
    if a.dry_run:
        print(json.dumps({"status": "ok", "dry_run": True, "levels": list(cfg.levels),
                          "target_steps": cfg.target_steps, "target_twin_pairs": cfg.target_twin_pairs}, indent=2))
        return 0

    if a.smoke_ref or a.smoke_ref_comm:
        make_teacher = _smoke_comm_teacher if a.smoke_ref_comm else _smoke_teacher
    elif a.teacher_ckpt:
        make_teacher = load_teacher(a.teacher_ckpt, device=a.device, max_steps=cfg.max_steps_per_ep or DEFAULT_MAX_STEPS,
                                    levels=cfg.levels, allow_partial=a.partial_teachers, trial=a.trial_teachers)
    else:
        raise SystemExit("--teacher-ckpt is required (or --smoke-ref to test the pipeline without a teacher)")
    summary = generate_dataset(cfg, make_teacher, smoke=a.smoke_ref or a.smoke_ref_comm, keep_failed=a.keep_failed, record_only=a.record_only, extra_steps=not a.no_extra_steps,
                               teacher="reference replay with messages" if a.smoke_ref_comm else str(a.teacher_ckpt or "reference replay"))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
