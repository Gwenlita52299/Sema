"""Stage 2.5: fork real message events in the game, compare H in {8, 32, 64, tau_event}, fit the critic (section 6.2).

    python tools/voi_offline.py --teacher-ckpt <directory of a Stage 0.5 run> --levels 1 2 3 ... --episodes 480 --out results/voi/r2
    python tools/voi_offline.py --base-url http://127.0.0.1:8088/v1 --prompt-style v3 ...      # the SFT + DAgger model
    python tools/voi_offline.py --smoke-ref-comm --levels 5 --episodes 2 --k 2 --out results/x/voi         # pipeline test

One episode is played with messages to its end. Then some of its messages are taken (`choose_events`: the first of every kind, and then
the earliest): the game goes back to the step after, with the message in the queue (deliver) and without it (drop), and both are played
to the end of the level K times. Rare kinds are over-represented so; the summary also counts every message as often as its kind was said. Pair k uses the same
random numbers in both branches: they are a function of (xi_k, step, role), so they stay paired after the actions differ.
Rewards are the DAG-PBRS team rewards from the engine's mechanisms; Delta J_inf is the difference of the returns of the
whole branches. A branch cut off by the step limit is continued with the critic.

A quarter of the episodes of every level fits the critic, a quarter selects H*, and half gives the verdict (`split_episodes`):
judged on the events it was fitted to, a critic looks right about any of them. The verdict needs 200 scored messages with
Delta J != 0 from 12 training levels; below that it is "样本不足，未判定", neither passed nor failed.
Finished episodes are kept in <out>/episodes, so a run that stops half way continues.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import critic_ccg as cc  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import door_state as ds  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import mech_validator as mv  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import voi_estimator as ve  # noqa: E402

ROLES = ("fb", "wg")
# decide(role, record, queue, t, xi) -> (action id, message or None, CoT or None, `about` of TaskQueue.send or None).
# `about["unlabelled"]`: why a message that is said is no label for a student (`gtd.judge_message`); its value is not measured.
Decide = Callable[[str, dict[str, Any], sf.TaskQueue, int, int], tuple[int, str | None, str | None, dict[str, Any] | None]]


def teacher_decider(env: Any, teacher_fn: Callable[..., Any], header_fn: Callable[..., tuple] | None, noise: float,
                    *, draw: bool = True) -> Decide:
    """A Stage 0.5 teacher (or the stand-in), with a random action in `noise` of the steps so that the K pairs differ.
    Its messages are drawn as in the data (`gtd.draw_message`); both branches of a pair have the same xi, so the same random numbers.
    `draw=False`: it says its first choice (the teacher as a reference in the evaluation matrix)."""
    sidecar = se.load_sidecar(env.level)

    def decide(role: str, rec: dict[str, Any], q: sf.TaskQueue, t: int, xi: int):
        rng = random.Random(f"{xi}/{t}/{role}")
        out = gtd.normalize_teacher_output(teacher_fn(role, rec, q, t))
        a = max(range(10), key=lambda i: out["action_probs"][i])
        if rng.random() < noise:
            a = rng.randrange(10)
        cot = gtd.build_aligned_cot(env.level, role, mv._char_pos(rec, role) or (0.0, 0.0), a, target_pos=out["waypoint"], still=out["still"])
        said = gtd.draw_message(out, xi, t, role) if draw else out["comm_id"]
        header, info = header_fn(role, said, rec, q, sidecar) if header_fn and said else (None, None)
        if not header:
            return a, None, cot, None
        msg = gtd.format_tiered_message(header, gtd.sample_msg_tier(rng), rng)
        verdict = gtd.judge_message(role, msg, rec, q, conflict=env.conflict, sidecar=sidecar, task_info=info,
                                    gate_ways=getattr(env, "gate_ways", None))
        return a, verdict.msg, cot, {**(info or {}), "unlabelled": verdict.unlabelled} if verdict.unlabelled else info

    return decide


def vlm_decider(env: Any, policy: Callable[..., tuple], prompt_style: str) -> Decide:
    """The served model. A fork starts without a history turn, in both branches alike."""
    import live_env

    vlm = live_env.VLMPolicy(env, policy, seed=0, prompt_style=prompt_style)

    def decide(role: str, rec: dict[str, Any], q: sf.TaskQueue, t: int, xi: int):
        vlm.seed = xi
        a, msg = vlm(role, rec, q, t)
        return a, msg, vlm.last_cot.get(role), None

    return decide


class Track:
    """What the critic and the reward need to remember along one trajectory."""

    def __init__(self, env: Any, max_steps: int, terminal_potential: str = dp.DAGPBRSConfig.terminal_potential):
        self.level, self.max_steps = env.level, max_steps
        self.pbrs = ds.pbrs(env.level, env.get_step_record()["mechanisms"], dp.DAGPBRSConfig(terminal_potential=terminal_potential))
        self.enc, self.terminal_potential, self.phi_end = cc.AugmentedStateEncoder(), terminal_potential, 0.0
        self.start = {d["id"]: d for d in env.get_step_record()["mechanisms"].get("devices") or () if "id" in d}
        self.recent: dict[str, dict[str, Any]] = {r: {} for r in ROLES}
        self.dag = self._dag(env.get_step_record(), frozenset())

    def fork(self) -> "Track":
        t = object.__new__(Track)
        t.__dict__.update(self.__dict__, recent={r: dict(v) for r, v in self.recent.items()})
        return t

    def _dag(self, rec: dict[str, Any], cleared: frozenset) -> dp.DAGState:
        return ds.dag_state(self.level, rec, prev_cleared=cleared, start_devices=self.start)

    def acted(self, role: str, t: int, a: int, msg: str | None, cot: str | None) -> None:
        r = self.recent[role]
        r.update(cot=cot or "", last_action_id=a)
        if msg:
            r.update(last_msg=msg, msg_t=t, msg_count=r.get("msg_count", 0) + 1)

    def moved(self, rec: dict[str, Any], dead_end: bool = False) -> float:
        """The state after a step; returns the team reward of that step."""
        term = rec["mechanisms"].get("terminal")
        new = self._dag(rec, self.dag.cleared_nodes)
        r = self.pbrs.team_reward(self.dag, new, won=term == "success", died=term == "death", dead_end=dead_end)
        self.dag, self.phi_end = new, float(r["phi_end"])
        return float(r["r_team"])

    def encode(self, rec: dict[str, Any], q: sf.TaskQueue, t: int) -> np.ndarray:
        recent = {r: {**v, "steps_since_msg": t - v["msg_t"] if "msg_t" in v else 100.0, **cc.heard_of(q, r, t)} for r, v in self.recent.items()}
        return self.enc.encode({**rec, "mechanisms": mv.as_open(rec["mechanisms"])}, t=t, t_max=self.max_steps, level=self.level, recent_aim_msg=recent,
                               task_queue=[q.open[n] for n in sorted(q.open)],
                               dag_info=cc.dag_info_from_pbrs(self.pbrs, self.dag))


def play_branch(env: Any, decide: Decide, track: Track, q: sf.TaskQueue, t0: int, xi: int, group: str | None,
                max_steps: int) -> tuple[ve.BranchRollout, bool]:
    """From the current state (decision step t0) to the end. Also: did `group` get switched on?"""
    rewards: list[float] = []
    dones: list[bool] = []
    states: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    rec = env.get_step_record()
    g0 = mv._group_state(rec, group) if group is not None else None
    q.deliver(t0)
    start = track.encode(rec, q, t0)
    for t in range(t0, max_steps):
        acts = {}
        for role in ROLES:
            a, msg, cot, about = decide(role, rec, q, t, xi)
            acts[role] = a
            track.acted(role, t, a, msg, cot)
            if msg:
                q.send(role, msg, t, about=about, at=mv._char_pos(rec, role))
        rec = env.step(acts["fb"], acts["wg"])
        term = rec["mechanisms"].get("terminal")
        rewards.append(track.moved(rec))
        dones.append(term in ("success", "death"))
        q.deliver(t + 1)
        states.append(track.encode(rec, q, t + 1))
        meta.append({"done": dones[-1], "mechanisms": mv.group_record(rec)})
        if dones[-1]:
            break
    ret = 0.0
    for r in reversed(rewards):
        ret = r + ve.VoIConfig.gamma * ret
    tau = ve.find_event_truncation_step(meta, linked_group=group, initial_group_state=g0)
    on = group is not None and any(mv._group_state(m, group) == 1 != g0 for m in meta)
    return ve.BranchRollout(seed=xi, rewards=rewards, values=[0.0] * len(rewards), dones=dones, tau_event=tau,
                            s_tilde_start=start, s_tilde_steps=states, full_episode_return=ret,
                            terminal_phi=track.phi_end, terminal_potential=track.terminal_potential,
                            truncated=bool(rewards) and not dones[-1]), on


def linked_group(level: int, msg: str, q: sf.TaskQueue) -> str | None:
    """The mechanism group a message is about, through the task it refers to if need be."""
    p = mv.parse_msg_header(msg)
    if p and "ref" in p:
        task = q.open.get(p["ref"])
        if task and task.get("group") is not None:
            return str(task["group"])
        p = mv.parse_msg_header(task["header"]) if task else None
    if not p or "cell" not in p:
        return None
    hits = mv._match_device(se.load_sidecar(level), p["cell"], color=p.get("color"), obj_type=p.get("obj"))
    return next((str(d["group"]) for d in hits if d.get("group") is not None), None)


def choose_events(kinds: list[str], limit: int) -> list[int]:
    """Which of an episode's messages, given by kind in the order of time, are forked: the first of every kind that occurs, then the
    earliest others, `limit` in all. Fixed before any result was seen."""
    first = [i for i, k in enumerate(kinds) if k not in kinds[:i]][:limit]
    return sorted(first + [i for i in range(len(kinds)) if i not in first][:limit - len(first)])


def play_episode(env: Any, decide: Decide, *, episode: str, k: int, max_steps: int, seed: int,
                 max_events: int, terminal_potential: str = dp.DAGPBRSConfig.terminal_potential) -> tuple[list[ve.CalibrationEvent], dict[str, Any]]:
    q, track, events = sf.TaskQueue(level=env.level), Track(env, max_steps, terminal_potential), []
    ret, log = 0.0, []
    outcome, steps, fork_steps, t, unlabelled = "timeout", 0, 0, 0, 0
    kinds: list[str] = []                                  # of all messages that could be forked
    held: dict[int, tuple] = {}                            # those that still may be: number -> how to go back to them
    for t in range(max_steps):
        q.deliver(t)
        rec, acts, sent = env.get_step_record(), {}, []
        log.append({"t": t, "mech": rec["mechanisms"],
                    "pos": {r: dict(zip("xy", mv._char_pos(rec, r) or (None, None))) for r in ROLES}})
        for role in ROLES:
            a, msg, cot, about = decide(role, rec, q, t, seed)
            acts[role] = a
            track.acted(role, t, a, msg, cot)
            if msg:
                q.send(role, msg, t, about=about, at=mv._char_pos(rec, role))
                if (about or {}).get("unlabelled"):
                    unlabelled += 1
                else:
                    sent.append((role, msg))
            log[-1][role] = {"action": ccg10.ccg10_string(a), "msg": msg}
        rec = env.step(acts["fb"], acts["wg"])
        steps += 1
        ret += ve.VoIConfig.gamma ** t * track.moved(rec)
        term = rec["mechanisms"].get("terminal")
        if term in ("success", "death"):
            outcome = term
            break
        for role, msg in sent if t + 1 < max_steps else ():    # nothing follows the last step
            kinds.append(msg.partition(" ")[0])
            if len(kinds) - 1 in choose_events(kinds, max_events):
                key = f"voi_{t}_{role}"
                env.save_snapshot(key)
                held[len(kinds) - 1] = (t, role, msg, key, gtd._task_queue_snapshot(q), linked_group(env.level, msg, q), track.fork())
        chosen = choose_events(kinds, max_events)
        for i in [i for i in held if i not in chosen]:     # a new kind took its place
            env.drop_snapshot(held.pop(i)[3])
    forked = [kinds[i] for i in held]
    log_q, phi_end = list(q.log), track.phi_end
    for i, (t, role, msg, key, snap, group, track) in sorted(held.items()):
        weight = kinds.count(kinds[i]) / forked.count(kinds[i])
        pairs: dict[str, list[ve.BranchRollout]] = {"deliver": [], "drop": []}
        switched = {"deliver": 0, "drop": 0}
        for i in range(k):
            xi = gtd.draw_scenario_seed(random.Random(f"{seed}/{episode}/{t}/{role}/{i}"))
            for name in pairs:
                env.load_snapshot(key)
                q_b, track_b = gtd._task_queue_restore(snap), track.fork()
                if name == "drop":
                    q_b.pending = [p for p in q_b.pending if (p[1], p[2]) != (role, msg)]
                b, on = play_branch(env, decide, track_b, q_b, t + 1, xi, group, max_steps)
                pairs[name].append(b)
                switched[name] += on
                fork_steps += len(b.rewards)
        env.load_snapshot(key)
        env.drop_snapshot(key)
        dj = [a.full_episode_return - b.full_episode_return for a, b in zip(pairs["deliver"], pairs["drop"])]
        events.append(ve.CalibrationEvent(
            event_id=f"{episode}/{t:04d}/{role}", level=env.level, sender=role, emit_step=t, msg_text=msg,
            deliver_branches=pairs["deliver"], drop_branches=pairs["drop"], delta_j_inf=float(np.mean(dj)),
            mech_completed_gain=switched["deliver"] > switched["drop"], weight=weight))
    return events, {"episode": episode, "level": env.level, "seed": seed, "outcome": outcome, "steps": steps, "events": len(events),
                    "unlabelled_messages": unlabelled, "fork_steps": fork_steps, "return": ret, "steps_log": log, "queue_log": log_q,
                    "messages_by_kind": {k: kinds.count(k) for k in sorted(set(kinds))},
                    "gamma_phi_end": ve.VoIConfig.gamma ** steps * phi_end}


def without_logs(info: dict[str, Any]) -> dict[str, Any]:
    """The per-step logs stay in episodes/*.pt."""
    return {k: v for k, v in info.items() if k not in ("steps_log", "queue_log")}


def compare_terminal_potential(events: list[ve.CalibrationEvent], played: list[dict[str, Any]], setting: str,
                               critic: cc.CCGPrivilegedCritic) -> dict[str, Any]:
    """Returns, Delta J and VoI (H = 32, bootstrapped with `critic`) of the same trajectories under both settings of
    `DAGPBRSConfig.terminal_potential`. The critic was fitted under `setting`; only the rewards are converted."""
    def dj(e: ve.CalibrationEvent, s: str) -> float:
        a, b = ([ve.with_terminal_potential(x, s).full_episode_return for x in bs] for bs in (e.deliver_branches, e.drop_branches))
        return float(np.mean(np.subtract(a, b)))

    def voi(e: ve.CalibrationEvent, s: str) -> float:
        a, b = ([ve.with_terminal_potential(ve._rescore_branch_with_critic(x, critic), s) for x in bs]
                for bs in (e.deliver_branches, e.drop_branches))
        return ve.compute_paired_crn_voi(a, b, horizon=32)[0]

    sign = -1.0 if setting == "keep" else 1.0
    other = "zero" if setting == "keep" else "keep"
    return {
        "episodes": [{"episode": p["episode"], "outcome": p["outcome"], setting: round(p["return"], 4),
                      other: round(p["return"] + sign * p["gamma_phi_end"], 4)} for p in played if "return" in p],
        "messages": [{"event": e.event_id, "msg": e.msg_text,
                      **{f"delta_j_{s}": round(dj(e, s), 4) for s in dp.TERMINAL_POTENTIALS},
                      **{f"voi_h32_{s}": round(voi(e, s), 4) for s in dp.TERMINAL_POTENTIALS}} for e in events],
    }


SPLIT = ("fit", "score", "select", "score")


def split_episodes(events: list[ve.CalibrationEvent]) -> dict[str, list[ve.CalibrationEvent]]:
    """Whole episodes to fit the critic, select H* and score. Per level in turn, and every level begins at another place, so
    that levels with few episodes are spread over the three sets too."""
    levels = sorted({e.level for e in events})
    part: dict[str, str] = {}
    for rank, lv in enumerate(levels):
        for i, ep in enumerate(sorted({ve.episode_of(e) for e in events if e.level == lv})):
            part[ep] = SPLIT[(rank + i) % len(SPLIT)]
    return {name: [e for e in events if part[ve.episode_of(e)] == name] for name in ("fit", "select", "score")}


def calibrate(events: list[ve.CalibrationEvent], *, steps: int, seed: int) -> tuple[dict[str, Any], cc.CCGPrivilegedCritic]:
    torch.manual_seed(seed)
    critic = cc.CCGPrivilegedCritic()
    sets = split_episodes(events)
    res: dict[str, Any] = {
        "events": len(events), "episodes": len({ve.episode_of(e) for e in events}),
        "split": {k: {"episodes": len({ve.episode_of(e) for e in v}), "events": len(v)} for k, v in sets.items()},
        "verdict": ve.VERDICTS["insufficient"],
    }
    if sets["score"] and sets["select"] and sets["fit"]:
        gate = ve.run_offline_calibration_gate(sets["score"], select_events=sets["select"], fit_events=sets["fit"], critic=critic,
                                               calibrate_critic_steps=steps)
        res.update(critic={"fitted_on_events": len(sets["fit"]), **gate.critic_metrics}, gate=gate.to_dict(),
                   verdict=ve.VERDICTS[gate.status])
    else:                                                  # nothing left to select or to score on
        fit = sets["fit"] or events
        res.update(critic={"fitted_on_events": len(fit), **ve.fit_offline_critic(fit, critic, ve.VoIConfig(), steps)}, gate=None)
    return res, critic


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--teacher-ckpt", type=Path, help=gtd.TEACHER_HELP)
    who.add_argument("--base-url", help="server of the VLM")
    who.add_argument("--smoke-ref-comm", action="store_true", help="reference replay with messages; NOT for conclusions")
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--k", type=int, default=4, help="paired forks per message")
    ap.add_argument("--partial-teachers", action="store_true", help=gtd.PARTIAL_HELP)
    ap.add_argument("--trial-teachers", action="store_true", help=gtd.TRIAL_HELP)
    ap.add_argument("--max-steps", type=int, help="step cap of an episode; by default, and at most, what the teacher was trained with")
    ap.add_argument("--max-events", type=int, default=8, help="forked messages per episode")
    ap.add_argument("--noise", type=float, default=0.02, help="teachers only: share of random actions")
    ap.add_argument("--critic-steps", type=int, default=300)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-style", choices=("full", "compact", "v3"), default=pc.V31["prompt_style"], help="as in the SFT data")
    pc.add_unchecked_flag(ap)
    ap.add_argument("--terminal-potential", choices=dp.TERMINAL_POTENTIALS, default=dp.DAGPBRSConfig.terminal_potential,
                    help="Phi of a win or death; the summary compares both settings on the same trajectories")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for lv in a.levels:
        gtd.assert_train_level(lv)

    import batch_rollout as br
    import conflict_scenarios as cs
    import live_env

    unusable = a.smoke_ref_comm
    cap = lambda lv: a.max_steps or gtd.DEFAULT_MAX_STEPS  # noqa: E731
    if a.teacher_ckpt:
        make_teacher = gtd.load_teacher(a.teacher_ckpt, max_steps=a.max_steps or gtd.DEFAULT_MAX_STEPS, levels=a.levels,
                                        allow_partial=a.partial_teachers, trial=a.trial_teachers)
        cap = lambda lv: min(make_teacher.horizon(lv), a.max_steps or make_teacher.horizon(lv))  # noqa: E731
        unusable = make_teacher.not_for_training
    elif a.smoke_ref_comm:
        make_teacher = gtd._smoke_comm_teacher
    else:
        import eval_sema as es
        pc.check_server(a.base_url, pc.contract(a.prompt_style, True, 1, "dual"), unchecked=a.unchecked_prompt)
        policy = es.HttpPolicy(a.base_url, a.model, a.temperature, a.max_tokens, action_space="ccg10")

    ep_dir = a.out / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) for k, v in sorted(vars(a).items()) if k not in ("out", "episodes", "critic_steps")}
    if a.teacher_ckpt:
        settings["teachers"] = make_teacher.manifest
    settings.update(images=pc.IMAGES, cot=pc.COT, messages=gtd.MESSAGE_RULE, message_version=pc.MESSAGES, events_rule="first of every kind, then the earliest", critic_state=cc.STATE_VERSION)
    run_file = a.out / "run.json"
    if run_file.exists() and json.loads(run_file.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{a.out} holds a run with other settings; choose another --out")
    run_file.write_text(json.dumps(settings, indent=1), encoding="utf-8")

    names = [(n, f"L{a.levels[n % len(a.levels)]:02d}_v{a.seed}_{n:05d}") for n in range(a.episodes)]
    todo = [(n, name) for n, name in names if not (ep_dir / f"{name}.pt").exists()]
    if todo:
        with live_env.LivePool(1) as pool:
            for n, name in todo:
                lv = a.levels[n % len(a.levels)]
                conflict = cs.ConflictConfig(level=lv) if a.smoke_ref_comm else gtd.sample_conflict_config(
                    lv, gtd.DataGenConfig(), random.Random(f"voi/{a.seed}/{n}"))
                env = pool.open(0, lv, br.level_seed(lv), conflict=conflict)
                decide = vlm_decider(env, policy, a.prompt_style) if a.base_url else teacher_decider(
                    env, *make_teacher(env, conflict), a.noise)
                events, info = play_episode(env, decide, episode=name, k=a.k, max_steps=cap(lv),
                                            seed=gtd.draw_scenario_seed(random.Random(f"{a.seed}/{n}")), max_events=a.max_events,
                                            terminal_potential=a.terminal_potential)
                part = ep_dir / f"{name}.part"
                torch.save({"events": events, "info": info}, part)
                part.rename(ep_dir / f"{name}.pt")
                print(json.dumps(without_logs(info)), flush=True)

    done = [torch.load(ep_dir / f"{name}.pt", weights_only=False) for _, name in names]
    events = [e for d in done for e in d["events"]]
    res: dict[str, Any] = {"not_for_conclusions": unusable, "holdout_touched": 0, "episodes_played": [without_logs(d["info"]) for d in done]}
    if events:
        fit, critic = calibrate(events, steps=a.critic_steps, seed=a.seed)
        torch.save({"state_dict": critic.state_dict(), "state_version": cc.STATE_VERSION, "not_for_training": unusable, "terminal_potential": a.terminal_potential,
                    "fitted_episodes": sorted(getattr(critic, "fitted_episodes", ())),
                    "prompt_style": a.prompt_style if a.base_url else None},
                   a.out / "critic.pt")
        res["terminal_potential"] = compare_terminal_potential(events, res["episodes_played"], a.terminal_potential, critic)
        # Messages that change nothing (most ACKs) have Delta J = 0 and do not count for the sign accuracy.
        res["events_with_effect"] = sum(ve._has_effect(e) for e in events)
        res["events_without_effect"] = len(events) - res["events_with_effect"]
        if unusable:                                       # whatever its size: this teacher says nothing about messages
            fit["verdict"] = "试跑，不作结论"
            if fit["gate"]:
                fit["gate"].update(passed=None, status="insufficient", verdict=fit["verdict"])
                for h in (*fit["gate"]["per_horizon"].values(), *fit["gate"]["selection_per_horizon"].values()):
                    h["passes_gate"] = None
        res.update(fit, messages=[{
            "event": e.event_id, "msg": e.msg_text, "weight": round(e.weight, 3), "delta_j_inf": round(e.delta_j_inf, 4),
            "truncated_branches": sum(b.truncated for b in e.deliver_branches + e.drop_branches), "mech_gain": e.mech_completed_gain,
            "tau_event": [b.tau_event for b in e.deliver_branches + e.drop_branches]} for e in events])
    else:
        res.update(events=0, gate=None, verdict=ve.VERDICTS["insufficient"])
    (a.out / "voi_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if events else 1


if __name__ == "__main__":
    sys.exit(main())
