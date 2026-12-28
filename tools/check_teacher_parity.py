"""Does the production path (Stage 1 data generation, DAgger) ask a teacher the way its training did?

    python tools/check_teacher_parity.py --teacher-ckpt <directory of a Stage 0.5 run, or a checkpoint> --levels 1 4 --out parity.json

One episode per scenario is played by the training kernel (batch_rollout.js) with the teacher's own weights, sampled at the
temperature it was selected with; the kernel records the observations, actions, messages and log-probabilities. Compared are

  replay  the recorded observations through `gen_teacher_data.make_teacher_policy_fn`: the probabilities of the action and the
          message the kernel chose. Only the network and the handling of the hidden state can differ;
  live    the whole path: a live_env game repeats the actions and sends the messages as text through the TaskQueue, and the
          policy looks at that game. The kernel then plays the same actions and the messages that were sent, and all
          probabilities have to agree with those on its observations;
  greedy  a kernel episode played greedily: the production path chooses the same action and message at every step.

All kernel episodes run under the strict-v3 message protocol, with the present settings of Mechanism I (private delay 0 or 80):
every message the kernel chose is legal there, so all are sent as text and every one must have a text form (`no_text_form`
counts the others and must be 0). `would_be_suppressed`: how many of them the data generation would leave out
(`gtd.should_suppress_message`).
The safety mask is off: the kernel has none. How often it would change the greedy action is reported.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402

REPLAY_TOL = 1e-5                           # largest difference of a probability on identical observations (float32, JS and torch)
OBS_TOL = 1e-4                              # of the observation from the queue on (358..383); before that nothing may differ
LIVE_TOL = 1e-3                             # what that may do to a probability
PROTOCOL = sv.PROTOCOL
JITTER = (7, -11)


class Recorded:
    """The recorded observations of an episode in place of a live game."""

    def __init__(self, level: int, obs: np.ndarray):
        self.level, self.obs, self.carried, self.t = level, obs, {}, 0
        self._rec: dict[str, Any] = {"state": {}, "mechanisms": {}}

    def get_step_record(self) -> dict[str, Any]:
        return self._rec

    def teacher_obs(self, role: str, step: int, _queue: Any, _nodes: Any, _max_steps: int = 0) -> list[float]:
        return self.obs[step, le.ROLES.index(role)].copy()


class RecordedComm(gtd.TeacherComm):
    """The messages that were legal in the recorded episode."""

    def __init__(self, level: int, sidecar: Any, conflict: cs.ConflictConfig, masks: np.ndarray):
        super().__init__(level, sidecar, conflict)
        self.masks = masks

    def legal(self, role: str, _rec: Any, _q: Any) -> sv.Legal:
        return sv.Legal(int(self.masks[self.step, le.ROLES.index(role)]))


def at_temperature(out: Any, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    def softmax(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64) / temperature
        e = np.exp(x - x.max())
        return e / e.sum()

    return softmax(out.action_logits), softmax(out.comm_logits)


def play_kernel(env: le.LiveGameEnv, policy: Any, conflict: cs.ConflictConfig, *, temperature: float, horizon: int, seed: int,
                steps: int | None) -> dict[str, Any]:
    from stage05_train import at_temperature as weights_at

    blob = base64.b64encode(weights_at(policy.actor, temperature).astype("<f4").tobytes()).decode()
    ep = env._call("([w, c]) => window.__semaBatchRollout(w, c)", [blob, {
        "episodes": [{"seed": seed, "conflict": conflict.to_js_config(), "jitter": list(JITTER)}], "maxSteps": horizon,
        "greedy": not temperature, **sv.kernel_config(env.level, PROTOCOL), "obs": True, "obsVersion": 2, "comm": True, "dagNodes": br.serialize_dag_nodes(env.level)}])["episodes"][0]
    d = br.decode(ep, obs_dim=br.OBS_DIM_V2)
    d["n"] = min(d["steps"], steps or d["steps"])
    return d


def compare(pool: le.LivePool, page: int, policy: Any, level: int, conflict: cs.ConflictConfig, *, seed: int = 1,
            steps: int | None = None) -> dict[str, Any]:
    """Largest differences over one sampled episode, disagreements over one greedy episode."""
    horizon = gtd.teacher_horizon(policy, gtd.DEFAULT_MAX_STEPS)
    chosen = policy.metadata.get("temperature")
    temp = float(chosen or 1.0)

    def kernel(t: float) -> dict[str, Any]:
        env = pool.open(page, level, br.level_seed(level))
        return play_kernel(env, policy, conflict, temperature=t, horizon=horizon, seed=seed, steps=steps)

    def fn_for(env: Any, comm: gtd.TeacherComm) -> Any:
        return gtd.make_teacher_policy_fn(policy, level, conflict_cfg=conflict, comm=comm, env=env, use_safety_mask=False)

    def diff(out: Any, d: dict[str, Any], t: int, i: int) -> tuple[float, float]:
        pa, pc = at_temperature(out, temp)
        return (abs(pa[d["actions"][t, i]] - math.exp(d["logp"][t, i])), abs(pc[d["commActions"][t, i]] - math.exp(d["commLogp"][t, i])))

    sampled, res = kernel(temp), {"level": level, "mode": policy.mode, "conflict": conflict.mechanism, "private_delay": max(conflict.private_delay_fb, conflict.private_delay_wg), "temperature": temp}
    n = sampled["n"]
    q0 = sf.TaskQueue()
    rec_env = Recorded(level, sampled["obs"])
    fn = fn_for(rec_env, RecordedComm(level, se.load_sidecar(level), conflict, sampled["commMask"]))
    d = [diff(fn(r, rec_env.get_step_record(), q0, t), sampled, t, i) for t in range(n) for i, r in enumerate(le.ROLES)]
    res["replay"] = {"steps": n, "action": float(max(x for x, _ in d)), "message": float(max(x for _, x in d))}

    env = pool.open(page, level, br.level_seed(level), conflict=conflict, jitter_px=JITTER)
    comm, q = gtd.TeacherComm(level, se.load_sidecar(level), conflict), sf.TaskQueue(level=level)
    looks, look = [], env.teacher_obs

    def teacher_obs(*args: Any) -> list[float]:
        looks.append(look(*args))
        return looks[-1]

    env.teacher_obs = teacher_obs
    fn, live, sent = fn_for(env, comm), [], np.zeros((n, 2), int)
    masked = mute = hidden = 0
    sidecar = se.load_sidecar(level)
    for t in range(n):
        q.deliver(t)
        rec, said = env.get_step_record(), []
        for i, r in enumerate(le.ROLES):
            out = fn(r, rec, q, t)
            live.append(np.concatenate(at_temperature(out, temp)))
            safe = env.safety_mask(r)
            masked += int(any(safe) and not safe[out.action_id])
            cid = int(sampled["commActions"][t, i])
            header, info = comm.header(r, cid, rec, q)
            if header:
                hidden += int(gtd.should_suppress_message(r, header, rec, open_tasks=q.open, sidecar=sidecar, task_info=info, conflict=conflict)[0])
                said.append((r, header, info))
                sent[t, i] = cid
            elif cid:
                mute += 1
        for r, header, info in said:
            q.send(r, header, t, about=info, at=env.bodies()["chars"][r])
        env.step(*(int(a) for a in sampled["actions"][t]))
    env = pool.open(page, level, br.level_seed(level))
    same = br.decode(env._call("c => window.__semaBatchRollout(null, c)", {
        "episodes": [{"seed": seed, "actions": sampled["actions"][:n].tolist(), "commActions": sent.tolist(),
                      "conflict": conflict.to_js_config(), "jitter": list(JITTER)}], "maxSteps": horizon, "obs": True, "obsVersion": 2,
        "comm": True, **sv.kernel_config(level, PROTOCOL), "dagNodes": br.serialize_dag_nodes(level)})["episodes"][0], obs_dim=br.OBS_DIM_V2)
    rec_env = Recorded(level, same["obs"])
    fn = fn_for(rec_env, RecordedComm(level, se.load_sidecar(level), conflict, same["commMask"]))
    want = [np.concatenate(at_temperature(fn(r, rec_env.get_step_record(), q0, t), temp)) for t in range(n) for r in le.ROLES]
    d = np.abs(np.array(live) - np.array(want))
    o = np.abs(np.float32(looks) - same["obs"][:n].reshape(2 * n, -1))
    res["live"] = {"steps": n, "action": float(d[:, :10].max()), "message": float(d[:, 10:].max()),
                   "observation": float(o[:, 358:].max()), "observation_outside_queue_and_dag": float(o[:, :358].max()),
                   "messages_sent": int((sent > 0).sum()), "no_text_form": mute, "would_be_suppressed": hidden,
                   "greedy_action_not_safe": round(masked / (2 * n), 4)}

    greedy = kernel(0.0)
    rec_env = Recorded(level, greedy["obs"])
    fn = fn_for(rec_env, RecordedComm(level, se.load_sidecar(level), conflict, greedy["commMask"]))
    bad = 0
    for t in range(greedy["n"]):
        for i, r in enumerate(le.ROLES):
            out = fn(r, rec_env.get_step_record(), q0, t)
            bad += int(out.action_id != greedy["actions"][t, i] or out.comm_id != greedy["commActions"][t, i])
    res["greedy"] = {"steps": greedy["n"], "different_choices": bad}
    res["ok"] = bool(max(res["replay"]["action"], res["replay"]["message"]) <= REPLAY_TOL
                     and max(res["live"]["action"], res["live"]["message"]) <= LIVE_TOL
                     and res["live"]["observation"] <= OBS_TOL and not res["live"]["observation_outside_queue_and_dag"] and not mute and not bad)
    return res


def scenarios(level: int) -> list[cs.ConflictConfig]:
    return [*(cs.build_conflict_scenario(level, "mech1", tau_priv=d, seed=3) for d in (0, 80)), cs.build_conflict_scenario(level, "mech2", theta="B", seed=3)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-ckpt", type=Path, required=True, help=gtd.TEACHER_HELP)
    ap.add_argument("--partial-teachers", action="store_true", help=gtd.PARTIAL_HELP)
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, help="compare only the first steps of an episode")
    ap.add_argument("--pages", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    make = gtd.load_teacher(a.teacher_ckpt, levels=a.levels, allow_partial=a.partial_teachers)
    rows: list[dict[str, Any]] = []

    def done(_job: Any, row: dict[str, Any]) -> bool:
        rows.append(row)
        print(json.dumps(row), flush=True)
        return False

    with le.LivePool(a.pages) as pool:
        failed = pool.run([(lv, c) for lv in a.levels for c in scenarios(lv)],
                          lambda i, j: compare(pool, i, make.policy(j[0]), j[0], j[1], steps=a.steps), done)
    ok = not failed and all(r["ok"] for r in rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"ok": ok, "protocol": PROTOCOL, "replay_tolerance": REPLAY_TOL, "live_tolerance": LIVE_TOL, "observation_tolerance": OBS_TOL, "episodes": rows}, indent=1),
                         encoding="utf-8")
    print("same as in training" if ok else "DIFFERENT FROM TRAINING")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
