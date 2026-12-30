"""TRIAL (diagnosis branch only): the 7th message REPORT, "group g is open / closed now", in the training code.

The rules are in batch_rollout.js (reportable, withReport; only with cfg.report); strict_v3.py and stage05_train.py stay as they are. This module has
  - the levels and groups of the trial, and the hiding rule for them (`TRIAL`, `rule_of`, `use_groups`);
  - `install()`, which must run BEFORE teacher_obs' users are imported and turns this process, and only it, to the trial's sizes:
    observation 393 = 384 with 9 numbers put in at 374, right behind the TaskQueue; 7 messages; critic state 80 = 64 + what each has heard;
  - `pad_blob` / `pad_state`: weights of before (`view`, `skill`, families without a channel) for these sizes, with zero columns.

What `install()` changes in stage05_train, all of it:
  sizes          OBS_DIM_V2 393, TASK_QUEUE_DIM 25 (so that everything that blanks what a character has heard blanks REPORT as well: the
                 signalling loss, the listening loss, the network without a channel), N_COMM 7, CRITIC_STATE_DIM 80
  input_scale    the scale of the waypoint moves along with it
  critic         gets, per character, the signed slots of the report heard last (no age), else no REPORT could ever show a value in the
                 counterfactual; the slice that is put back there reaches from the TaskQueue (54) to the end. In between are the
                 delays and theta, which are the same at both steps.
  listening      counts a report of the last 60 steps like an open request. One line of Learner.update, replaced in its source.
  protocol       is called strict-v3.2+report-trial in all records, and is refused by everything else.
"""
from __future__ import annotations

import inspect
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

REPORT, PROTOCOL = 6, "strict-v3.2+report-trial"
OLD_OBS, AT, SLOTS, DIM = 384, 374, 8, 9
OBS, N_COMM, OLD_CRITIC, CRITIC = OLD_OBS + DIM, 7, 64, 80
COOLDOWN = 10
HIDDEN, GRU_HIDDEN, N_ACT = 240, 128, 10
TRIAL = {15: 2, 17: 1, 21: 3, 27: 0, 31: 3}                # level -> the group that is turned round
RULES = ROOT / "experiments/stage05/diagnose_nocomm/retrain"


def rule_of(level: int) -> dict:
    """The hiding rule of the retraining, {mech: {role: {"all", "gates"}}}; mech2: for the group of the trial (as diag_hideable.rule_for)"""
    g, none = TRIAL[level], {"all": [], "gates": []}
    rule = json.loads((RULES / "rule.json").read_text())["levels"][str(level)]
    hid = json.loads((RULES / "operators.json").read_text())["levels"][str(level)]["hidden_from"]
    return {"mech1": rule["mech1"], "mech2": {r: dict(none, gates=[g] if g in hid[o] else []) for r, o in (("fb", "wg"), ("wg", "fb"))}}


def use_groups() -> None:
    """In this process the levels of the trial turn the group of TRIAL round."""
    import conflict_scenarios as cs
    old = cs.select_mech2_flip_group
    if not getattr(old, "trial", False):
        def pick(level, *a, **k):
            return (TRIAL[int(level)],) if int(level) in TRIAL else old(level, *a, **k)
        pick.trial = True
        cs.select_mech2_flip_group = pick


def choice(gates: Iterable[tuple[int, tuple[float, float], int]], pos: tuple[float, float], said: Mapping[int, tuple[int, int]], step: int,
           hidden: Iterable[int] = (), radius: float = 192.0) -> tuple[int, int] | None:
    """(group, open) that a REPORT would say now: the rule once more, for the test against the kernel. gates: (group, place, open);
    said: group -> (open, step) of one's last report. Distances here come from positions in full precision, in the kernel from the observation."""
    near: dict[int, tuple[float, int]] = {}
    for g, xy, is_open in gates:
        d = math.hypot(xy[0] - pos[0], xy[1] - pos[1])
        if g not in set(hidden) and d <= radius and (g not in near or d < near[g][0]):
            near[g] = (d, int(is_open))
    free = [(g in said and said[g][0] == o, d, g, o) for g, (d, o) in near.items() if not (g in said and said[g][0] == o and step - said[g][1] < COOLDOWN)]
    return min(free)[2:] if free else None


# ---------------------------------------------------------------- weights of before

def _sizes(n: int) -> str:
    mlp = OLD_OBS * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + (HIDDEN + 1) * 16
    g = GRU_HIDDEN
    gru = (OLD_OBS + 1) * HIDDEN + HIDDEN + HIDDEN * g + g + 2 * (g * 3 * g + 3 * g) + (g + 1) * N_ACT
    if n not in (mlp, gru):
        raise ValueError(f"{n} numbers are neither the MLP nor the GRU without a channel")
    return "mlp" if n == mlp else "gru"


def pad_blob(w: np.ndarray) -> np.ndarray:
    """Weights as the kernel takes them, for the observation of the trial: zero rows for the new numbers, a zero 17th output."""
    kind, n_in = _sizes(len(w)), OLD_OBS + (_sizes(len(w)) == "gru")
    first, rest = w[:n_in * HIDDEN].reshape(n_in, HIDDEN), w[n_in * HIDDEN:]
    out = [np.insert(first, [AT] * DIM, 0, axis=0).ravel()]
    if kind == "mlp":
        k = HIDDEN + HIDDEN * HIDDEN + HIDDEN
        last = rest[k:].reshape(HIDDEN + 1, 16)
        out += [rest[:k], np.concatenate([last, np.zeros((HIDDEN + 1, 1), w.dtype)], 1).ravel()]
    else:
        out.append(rest)
    return np.concatenate(out).astype(np.float32)


def pad_state(src: Path, dst: Path) -> None:
    """A .raw.pt of the MLP (`view`, `skill`) for Learner.load after install()"""
    import torch
    st = torch.load(src, map_location="cpu", weights_only=False)
    a, c = st["actor"], st["critic"]
    assert a["fc1.weight"].shape[1] == OLD_OBS and a["fc3.weight"].shape[0] == 16 and c["net.0.weight"].shape[1] == OLD_CRITIC
    f = a["fc1.weight"]
    a["fc1.weight"] = torch.cat([f[:, :AT], f.new_zeros(f.shape[0], DIM), f[:, AT:]], 1)
    a["fc3.weight"] = torch.cat([a["fc3.weight"], f.new_zeros(1, a["fc3.weight"].shape[1])], 0)
    a["fc3.bias"] = torch.cat([a["fc3.bias"], f.new_zeros(1)])
    c["net.0.weight"] = torch.cat([c["net.0.weight"], f.new_zeros(c["net.0.weight"].shape[0], CRITIC - OLD_CRITIC)], 1)
    st["report_trial_from"] = str(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(st, dst)


# ---------------------------------------------------------------- this process

LISTENS = "obs_has_inc = (obs_raw[..., 365] > 0.5).float()"


def install():
    """Returns stage05_train with the sizes and the message of the trial."""
    if "stage05_train" in sys.modules or "train_teacher" in sys.modules:
        raise RuntimeError("report_trial.install() must run before train_teacher and stage05_train are imported: their sizes are fixed then")
    import batch_rollout as br
    import teacher_obs as to
    to.COMM_PRIMITIVES = (*to.COMM_PRIMITIVES, "REPORT")
    to.N_COMM, to.OUT_DIM = N_COMM, N_ACT + N_COMM
    to.TASK_QUEUE_DIM += DIM
    to.OBS_DIM_V2 = to.ACTOR_OBS_DIM = OBS
    to.CRITIC_STATE_DIM = CRITIC
    br.OBS_DIM_V2, br.N_COMM, br.COMM_PRIMITIVES = OBS, N_COMM, to.COMM_PRIMITIVES
    import stage05_train as s5
    sv, config = s5.sv, s5.sv.kernel_config

    def kernel_config(level, protocol):
        if protocol not in (None, PROTOCOL):               # LevelEnv.play has the old name as its default
            raise ValueError(f"this process plays the REPORT trial only, not {protocol!r}")
        return {**config(level, None if protocol is None else sv.PROTOCOL), "report": True}
    sv.kernel_config = kernel_config
    s5.PROTOCOL_STRICT = PROTOCOL
    s5.CRITIC_TQ_SLICE = slice(54, CRITIC)
    scale, critic = s5.input_scale, s5.Shaping.critic

    def input_scale():
        k, c = scale()
        k[[AT, AT + 1]], k[[AT + DIM, AT + DIM + 1]] = 1, 10
        return k, c

    def critic_state(self, ep, tr, conflict, H):
        s = critic(self, ep, tr, conflict, H)
        for r in (0, 1):
            s[:, OLD_CRITIC + SLOTS * r:OLD_CRITIC + SLOTS * (r + 1)] = ep["obs"][:, r, AT:AT + SLOTS]
        return s
    s5.input_scale, s5.Shaping.critic = input_scale, critic_state
    src = inspect.cleandoc("\n" + inspect.getsource(s5.Learner.update))
    assert src.count(LISTENS) == 1
    ns: dict = {}
    exec(compile(src.replace(LISTENS, f"obs_has_inc = ((obs_raw[..., 365] > 0.5) | (obs_raw[..., {AT + SLOTS}] > 0)).float()"),
                 "stage05_train.Learner.update (REPORT trial)", "exec"), s5.__dict__, ns)
    s5.Learner.update = ns["update"]
    return s5
