"""Stage 3 rollouts in the real game, with the one-sided drop forks of section 6.2.

One episode is played once: that is the deliver branch (K = 1). For every message that changes the queue the game is saved
right after the step in which it was sent. When the episode is over, its first tau = min(H*, tau_event) steps after the
message are known, and the same steps are played again from the saved state without the message (drop). Both branches ask
the policy with the same seeds, which are a function of (episode, step, role).

`Play` is everything an episode carries besides the game itself, so a fork is a copy of it. The prompts are made by
rl_grpo.step_to_prompt_chat, the same code that prepares the update: what was sampled and what is trained on have the same
context. The answers are kept as sampled; nothing is written into them for the policy (`close_think` is off).

Several episodes run at once, each in a thread with a page of its own, main steps and forks alike; batch_sampler.py answers
what they ask in batches. An episode does not depend on the others: its seed, its random numbers and its fork budget are its own.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

import batch_rollout as br
import batch_sampler
import ccg10
import conflict_scenarios as cs
import critic_ccg as cc
import eval_sema as es
import gen_teacher_data as gtd
import live_env
import mech_validator as mv
import rl_grpo as rg
import sema_format as sf
import sidecar_events as se
import voi_estimator as ve
import voi_offline as vo

ROLES = ("fb", "wg")
IDLE = ccg10.ccg10_string(0)


def open_image(image: Any, _height: int = 0) -> Any:
    """A picture of a turn: JPEG bytes while the episode runs, a file afterwards."""
    from PIL import Image

    with Image.open(io.BytesIO(image) if isinstance(image, bytes) else image) as im:
        return im.convert("RGB")


class LocalCCG10Policy:
    """`policy(step, seed) -> (text, {"token_ids", "logps", "pi_act", "stats"})` for a model in this process.

    One answer at a time, by generate_ccg10: the reference for batch_sampler.BatchedPolicy, which training uses. The gate must be
    the one the update masks with.
    """

    def __init__(self, model: Any, processor: Any, gate: ccg10.CCG10ActionGate, think_end_id: int, *, temperature: float,
                 max_tokens: int, bf16_autocast: bool):
        self.model, self.processor, self.gate, self.think_end_id = model, processor, gate, think_end_id
        self.temperature, self.max_tokens, self.autocast = float(temperature), int(max_tokens), bool(bf16_autocast)
        self.eos_ids = rg._tokenizer_eos_ids(processor.tokenizer)
        self.lock = threading.Lock()
        self.calls, self.seconds, self.tokens = 0, 0.0, 0

    def __call__(self, step: rg.StepRecord, seed: int) -> tuple[str, dict[str, Any]]:
        import torch

        t0 = time.perf_counter()
        inputs = rg.encode_prompt(step, self.processor, image_loader=open_image)
        device = next(self.model.parameters()).device
        record: dict[str, Any] = {}
        with self.lock, torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.autocast):
            ids, stats = ccg10.generate_ccg10(
                self.model, {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}, self.gate,
                self.think_end_id, self.eos_ids, temperature=self.temperature, max_new_tokens=self.max_tokens, seed=seed,
                record=record, inverse_cdf=True)
        self.calls, self.seconds, self.tokens = self.calls + 1, self.seconds + time.perf_counter() - t0, self.tokens + len(ids)
        text = "<think>" + self.processor.tokenizer.decode(ids, skip_special_tokens=False)
        return text, {"token_ids": ids, "logps": record["logps"], "pi_act": record["pi_act"], "stats": stats}


@dataclass
class Turn:
    """What one role did in one step."""
    action_id: int
    msg: str | None
    log: dict[str, Any]


@dataclass
class Play:
    """The state of an episode outside the game. `fork()` copies it."""
    track: vo.Track
    queue: sf.TaskQueue = field(default_factory=sf.TaskQueue)
    history: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {r: [] for r in ROLES})

    def fork(self) -> "Play":
        return Play(self.track.fork(), copy.deepcopy(self.queue), {r: [dict(h) for h in hs] for r, hs in self.history.items()})


@dataclass
class Sent:
    """A message, and all that is needed to play on without it."""
    t: int
    role: str
    msg: str
    key: str
    recent_before: dict[str, Any]
    task_info: dict[str, Any] | None
    group: str | None
    play: Play | None = None                               # after the step in which it was sent

    def without(self) -> Play:
        """As if it had not been sent: not in the queue, not in the sender's own history, not in the critic's state."""
        p = self.play.fork()
        p.queue.pending = [x for x in p.queue.pending if (x[1], x[2]) != (self.role, self.msg)]
        p.history[self.role][-1]["msg"] = None
        now = p.track.recent[self.role]
        for k in ("last_msg", "msg_t", "msg_count"):
            now.pop(k, None)
            if k in self.recent_before:
                now[k] = self.recent_before[k]
        return p


class Episode:
    """One group member: plays, forks, and returns `(episode dict of eval_sema.run_episode, critic data)`."""

    def __init__(self, env: live_env.LiveGameEnv, cfg: Any, policies: dict[str, Callable], *, seed: int, cap: int,
                 frames_dir: Path | None, partner_role: str | None):
        self.env, self.cfg, self.policies, self.seed, self.cap = env, cfg, policies, int(seed), int(cap)
        self.frames_dir, self.partner_role = frames_dir, partner_role
        self.errors: Counter = Counter()

    # ------------------------------------------------------------ one step

    def request(self, play: Play, role: str, t: int, frames: tuple[bytes, bytes]) -> rg.StepRecord:
        """What the policy that plays `role` is asked."""
        cfg = self.cfg
        return rg.StepRecord(
            episode_id="", level=self.env.level, role=role, t=t,
            history=play.history[role][-cfg.history:] if cfg.history else [],
            current_image=frames, current_extra=play.queue.view(role, t), target_text="", has_msg=False, comm_prompt=sf.comm_enabled(cfg.comm),
            hist_actions=cfg.hist_actions != "none", prompt_style=cfg.prompt_style)

    @staticmethod
    def turn(step: rg.StepRecord, text: str, gen: dict[str, Any]) -> tuple[Turn, dict[str, Any]]:
        """What an answer does, and the history turn it leaves."""
        frames, extra = step.current_image, step.current_extra
        aid = ccg10.parse_ccg10_id(text[text.rfind("</think>") + len("</think>"):]) if "</think>" in text else None
        msg = sf.extract_msg(text)
        if msg:
            msg = msg[: es.MSG_MAX_CHARS]
        cot = sf.extract_cot(text)
        # No legal action, because the reasoning ran into max_tokens or ended in EOS: the character stands still.
        action = ccg10.ccg10_string(0 if aid is None else aid)
        log = {"action": action, "msg": msg, "think_chars": len(text), "err": None, "text": text, "extra": extra,
               "no_action": aid is None, "token_ids": gen["token_ids"], "logps": gen["logps"], "pi_act": gen["pi_act"]}
        return Turn(0 if aid is None else aid, msg, log), {"image": frames, "extra": extra, "action": action, "msg": msg, "cot": cot}

    def both(self, play: Play, t: int, reference: Callable | None = None) -> tuple[dict[str, Turn], dict[str, Any]]:
        """Both roles decide from the state at the start of step t; then their messages are sent."""
        rec = self.env.get_step_record()
        frames = {r: self.env.capture_dual_frames(r) for r in ROLES}
        turns, hist = {}, {}
        if reference is None:                              # both are asked before anything one of them says is known
            steps = {r: self.request(play, r, t, frames[r]) for r in ROLES}
            answers = batch_sampler.ask_all([(self.policies[r], steps[r], es.request_seed(self.seed, t, r)) for r in ROLES])
            for r, (text, gen) in zip(ROLES, answers):
                turns[r], hist[r] = self.turn(steps[r], text, gen)
        else:
            for r in ROLES:
                a, _msg, cot = reference(r, rec, play.queue, t, self.seed)
                act = ccg10.ccg10_string(a)
                turns[r] = Turn(a, None, {"action": act, "msg": None, "think_chars": 0, "err": None, "extra": "",
                                          "text": sf.assistant_text(act, None, cot=cot)})
                hist[r] = {"image": frames[r], "extra": "", "action": act, "msg": None, "cot": cot}
        for r in ROLES:
            play.track.acted(r, t, turns[r].action_id, turns[r].msg, hist[r]["cot"])
            play.history[r].append(hist[r])
            if turns[r].msg:
                play.queue.send(r, turns[r].msg, t)
        return turns, frames

    # ------------------------------------------------------------ the episode

    def run(self, critic: cc.CCGPrivilegedCritic, voi: ve.OnlineVoIEstimator, encoder_device: Any) -> dict[str, Any]:
        env, cfg = self.env, self.cfg
        level, sidecar = env.level, se.load_sidecar(env.level)
        reference, start = None, 0
        if cfg.smoke_ref_prefix:
            plan = live_env._reference_requests(env)
            if not plan:
                raise ValueError(f"level {level}: the reference episode has no request to start from")
            start = plan[0]["ask"]
            reference = vo.teacher_decider(env, *live_env.ref_comm_teacher(env), 0.0)
        play = Play(vo.Track(env, start + self.cap, cfg.terminal_potential))
        self.shown = []                                    # the pictures of every step, to compare forks with
        recs: list[dict[str, Any]] = []
        log: list[dict[str, Any]] = []
        states: list[np.ndarray] = []
        rewards: list[float] = []
        sent: list[Sent] = []
        ended, t = None, 0
        # The step limit counts from the first step of the policy.
        while t < start + self.cap and ended is None:
            play.queue.deliver(t)
            rec = env.get_step_record()
            replay = t < start
            if not replay:
                states.append(play.track.encode(rec, play.queue, t))
            before = {r: dict(play.track.recent[r]) for r in ROLES}
            turns, frames = self.both(play, t, reference if replay else None)
            if cfg.verify_forks:
                self.shown.append(frames)
            row = {"t": t, **self._trace(rec), **{r: turns[r].log for r in ROLES}}
            if replay:
                row["replay"] = True
            elif self.partner_role:
                row["partner"] = self.partner_role
            for r in ROLES:
                if self.frames_dir is not None:
                    for name, data in zip(("global", "ego"), frames[r]):
                        (self.frames_dir / f"{t:04d}_{r}_{name}.jpg").write_bytes(data)
                if turns[r].log.get("no_action"):
                    self.errors["no_action"] += 1
            recs.append(rec)
            log.append(row)
            now = []
            for r in ROLES:
                if turns[r].msg:
                    task = play.queue.open.get((sf.parse_header(turns[r].msg) or {}).get("ref"))
                    info = mv.task_context(task["msg"], sidecar, mv._char_pos(recs[task["step"] - play.queue.delay], task["from"]),
                                           asker=task["from"]) if task else None
                    now.append(Sent(t, r, turns[r].msg, f"voi_{t}_{r}", before[r], info,
                                    vo.linked_group(level, turns[r].msg, play.queue)))
            rec = env.step(turns["fb"].action_id, turns["wg"].action_id)
            reward = play.track.moved(rec)
            if not replay:
                rewards.append(reward)
            term = rec["mechanisms"].get("terminal")
            ended = term if term in ("success", "death") else None
            if now:
                saved = play.fork()
                env.save_snapshot(f"voi_{t}")
                for s in now:
                    s.play = saved
                sent += now
            t += 1
        play.queue.deliver(t)
        states.append(play.track.encode(env.get_step_record(), play.queue, t))
        recs.append(env.get_step_record())
        end = play.track.phi_end

        voi.reset_episode()
        voi.record_main_steps(len(rewards))
        values = self._values(critic, states, encoder_device)
        meta = [{"done": ended is not None and i == len(recs) - 1, "mechanisms": {"groups": r["mechanisms"].get("groups") or {}}}
                for i, r in enumerate(recs)]
        messages = [self._value(s, start, recs, states, rewards, values, meta, ended, end, sidecar, critic, voi, log, encoder_device)
                    for s in sent]
        for key in {f"voi_{s.t}" for s in sent}:
            env.drop_snapshot(key)

        gamma = voi.cfg.gamma
        ret = sum(gamma ** i * r for i, r in enumerate(rewards))
        flip = gamma ** len(rewards) * end                 # the terminal potential, as part of the return
        other = {"keep": "zero", "zero": "keep"}[cfg.terminal_potential]
        heads = Counter((sf.parse_header(s.msg) or {"type": "BAD"})["type"] for s in sent)
        track = [{**r, "dying": {}} for r in recs]
        return {
            "level": level, "comm": cfg.comm, "condition": None, "vision_mode": "dual", "outcome": ended or "timeout",
            "conflict": env.conflict.to_dict() if env.conflict is not None else None,
            "steps": len(rewards), "cap": self.cap, "seed": self.seed, "partner_role": self.partner_role,
            "messages": dict(heads), "n_messages": len(sent), "open_tasks_end": len(play.queue.open),
            "header_error_rate": round(heads["BAD"] / len(sent), 3) if sent else None, "errors": dict(self.errors),
            "skills": es.skills_of(level, track), "prefix": {"steps": start, "reference": True} if start else None,
            "queue_log": play.queue.log, "final": self._trace(recs[-1]), "steps_log": log,
            "critic": {
                "start": start, "states": [s.tolist() for s in states], "rewards": rewards, "ended": ended is not None,
                "actions": [[ccg10.parse_ccg10_id(x[r]["action"]) for r in ROLES] for x in log[start:]],
                "messages": messages,
            },
            "returns": {cfg.terminal_potential: ret, other: ret + (flip if other == "keep" else -flip)},
        }

    @staticmethod
    def _trace(rec: dict[str, Any]) -> dict[str, Any]:
        return {"pos": {r: dict(zip("xy", mv._char_pos(rec, r) or (None, None))) for r in ROLES}, "mech": rec["mechanisms"]}

    @staticmethod
    def _values(critic: cc.CCGPrivilegedCritic, states: Sequence[np.ndarray], device: Any) -> list[float]:
        import torch

        with torch.no_grad():
            return critic.value(torch.from_numpy(np.stack(states)).to(device)).reshape(-1).cpu().tolist()

    # ------------------------------------------------------------ what a message was worth

    def _branch(self, play: Play, t0: int, tau: int, seed: int, group: str | None, critic: Any, device: Any
                , shown: list | None = None) -> tuple[ve.BranchRollout, list[dict[str, Any]]]:
        """`tau` steps from the current state of the game, at the start of step t0."""
        rewards, dones, states, meta, log = [], [], [], [], []
        rec = self.env.get_step_record()
        g0 = mv._group_state(rec, group) if group is not None else None
        play.queue.deliver(t0)
        first = play.track.encode(rec, play.queue, t0)
        for t in range(t0, t0 + tau):
            if t > t0:
                play.queue.deliver(t)
            turns, frames = self.both(play, t)
            if shown is not None:
                shown.append(frames)
            rec = self.env.step(turns["fb"].action_id, turns["wg"].action_id)
            rewards.append(play.track.moved(rec))
            term = rec["mechanisms"].get("terminal")
            dones.append(term in ("success", "death"))
            # The queue as the next step will find it, on a copy: the loop delivers itself.
            ahead = copy.deepcopy(play.queue)
            ahead.deliver(t + 1)
            states.append(play.track.encode(rec, ahead, t + 1))
            meta.append({"done": dones[-1], "mechanisms": {"groups": rec["mechanisms"].get("groups") or {}}})
            log.append({r: turns[r].log["token_ids"] for r in ROLES})
            if dones[-1]:
                break
        return ve.BranchRollout(
            seed=seed, rewards=rewards, values=self._values(critic, states, device), dones=dones, s_tilde_start=first,
            s_tilde_steps=states, tau_event=ve.find_event_truncation_step(meta, linked_group=group, initial_group_state=g0),
            terminal_phi=play.track.phi_end, terminal_potential=self.cfg.terminal_potential), log

    def _value(self, s: Sent, start: int, recs: list, states: list, rewards: list, values: list, meta: list, ended: str | None,
               end: float, sidecar: dict[str, Any], critic: Any, voi: ve.OnlineVoIEstimator, log: list, device: Any) -> dict[str, Any]:
        i, key = s.t + 1 - start, f"voi_{s.t}"             # index of the first step that can see the message
        g0 = mv._group_state(recs[s.t + 1], s.group) if s.group is not None else None
        n = len(rewards) - i
        main = ve.BranchRollout(
            seed=self.seed, rewards=rewards[i:], values=values[i + 1:], dones=[False] * (n - 1) + [ended is not None] if n else [],
            tau_event=ve.find_event_truncation_step(meta[s.t + 2:], linked_group=s.group, initial_group_state=g0),
            s_tilde_start=states[i], s_tilde_steps=states[i + 1:], terminal_phi=end, terminal_potential=self.cfg.terminal_potential,
            terminal_at_start=n == 0 and ended is not None)
        gone, kept = s.without(), s.play.fork()
        for p in (gone, kept):
            p.queue.deliver(s.t + 1)
        tasks = [[(k, v["header"], v["acked"], v["ready"]) for k, v in sorted(p.queue.open.items())] for p in (gone, kept)]
        dropped: list[ve.BranchRollout] = []
        check: dict[str, Any] = {}

        def drop(tau: int, seed: int) -> ve.BranchRollout:
            if self.cfg.verify_forks:
                # The same fork with the message has to be the episode over again: same start, same random numbers.
                self.env.load_snapshot(key)
                same_start = self.env.get_step_record() == recs[s.t + 1]
                shown: list[dict[str, Any]] = []
                again, ids = self._branch(s.play.fork(), s.t + 1, tau, seed, s.group, critic, device, shown)
                m = len(again.rewards)
                check.update(steps=m, same_start=same_start, same_pictures=shown == self.shown[s.t + 1:s.t + 1 + m], same_rewards=again.rewards == rewards[i:i + m],
                             same_critic_states=bool(np.array_equal([again.s_tilde_start, *again.s_tilde_steps], states[i:i + m + 1])),
                             same_tokens=ids == [{r: x[r]["token_ids"] for r in ROLES} for x in log[s.t + 1:s.t + 1 + m]])
            self.env.load_snapshot(key)
            b, ids = self._branch(s.without(), s.t + 1, tau, seed, s.group, critic, device)
            check["drop_differs_at"] = next((k for k, x in enumerate(ids) if x != {r: log[s.t + 1 + k][r]["token_ids"] for r in ROLES}), None)
            dropped.append(b)
            return b

        res = voi.estimate_online_voi(
            msg_text=s.msg, msg_tokens=0,                  # the update subtracts lambda_tok * tokens, it has the tokens
            sender=s.role, emit_step=s.t, steps=recs, sidecar=sidecar, main_deliver_branch=main, fork_drop_fn=drop, task_info=s.task_info, queue_before=tasks[0], queue_after=tasks[1], s_tilde_deliver=states[i],
            s_tilde_drop=gone.track.encode(recs[s.t + 1], gone.queue, s.t + 1))
        out = {"t": s.t, "role": s.role, "msg": s.msg, "group": s.group, "voi": res.voi, "raw_voi": res.raw_voi,
               "delta_v": res.delta_v_cv, "invalid": res.invalid, "reason": res.reason, "forked": res.fork_executed,
               "fork_steps": res.fork_steps, "tau_main": min(n, main.tau_event or 0, voi.cfg.h_star), "check": check}
        if dropped:
            out["raw_voi_by_terminal_potential"] = {
                x: ve.compute_paired_crn_voi([ve.with_terminal_potential(main, x)], [ve.with_terminal_potential(dropped[0], x)],
                                             horizon=voi.cfg.h_star, gamma=voi.cfg.gamma)[0] for x in ("keep", "zero")}
        return out


def conflict_of(cfg: Any, level: int, seed: int) -> cs.ConflictConfig:
    """The scenario of an episode; "both" takes turns."""
    mech = cfg.conflict_mechanism
    if mech == "both":
        mech = ("mech1", "mech2")[seed % 2]
    if mech == "none":
        return cs.ConflictConfig(level=level)
    return cs.build_conflict_scenario(level, mechanism=mech, seed=seed)


class NoEpisodes(RuntimeError):
    """Every episode of the iteration was lost."""


def collect_group(pool: live_env.LivePool, level: int, cfg: Any, learner: Callable, partner: Callable | None,
                  critic: cc.CCGPrivilegedCritic, voi: ve.OnlineVoIEstimator, iter_dir: Path, iter_idx: int,
                  device: Any = "cpu", report: dict[str, Any] | None = None) -> list[tuple[dict[str, Any], Path]]:
    """`cfg.group_size` episodes of one level, on all pages of the pool. A partner plays wg and fb in turns; None = self-play.

    A page that crashes or hangs costs its episode, not the iteration: the episode starts again from its seed on a new page, up
    to `cfg.rollout_retries` times. One that fails every time is lost. Both are written to <iter_dir>/page_failures.json and
    counted in `report`. Anything else that goes wrong (the model, this code) stops the run.
    """
    gtd.assert_train_level(level)
    iter_dir.mkdir(parents=True, exist_ok=True)
    cap = int(cfg.cap or se.load_sidecar(level).get("step_cap") or 300)
    done: dict[int, tuple[dict[str, Any], Path, ve.OnlineVoIEstimator]] = {}
    failures: list[dict[str, Any]] = []
    todo = deque((k, 0) for k in range(cfg.group_size))
    lock, fatal = threading.Lock(), []
    service = getattr(learner, "service", None)

    def play(page: int, k: int) -> tuple[dict[str, Any], Path, ve.OnlineVoIEstimator]:
        seed = es.episode_seed(cfg.seed + iter_idx * 100, level, k)
        frames = iter_dir / f"L{level:02d}_g{k:02d}_frames"
        shutil.rmtree(frames, ignore_errors=True)          # of a try before this one
        frames.mkdir(parents=True)
        role = None if partner is None else ROLES[(k + iter_idx + 1) % 2]
        est = voi.for_one_episode()
        env = pool.open(page, level, br.level_seed(level), conflict=conflict_of(cfg, level, seed))
        ep = Episode(env, cfg, {r: partner if r == role else learner for r in ROLES}, seed=seed, cap=cap, frames_dir=frames,
                     partner_role=role).run(critic, est, device)
        ep["episode"] = k
        (iter_dir / f"L{level:02d}_g{k:02d}.json").write_text(json.dumps(ep, ensure_ascii=False), encoding="utf-8")
        return ep, frames, est

    def work(page: int) -> None:
        while not fatal:
            with lock:
                if not todo:
                    return
                k, tries = todo.popleft()
            try:
                with service.page() if service is not None else contextlib.nullcontext():
                    done[k] = play(page, k)
            except live_env.PageError as exc:
                again = tries < cfg.rollout_retries
                with lock:
                    failures.append({"level": level, "episode": k, "try": tries + 1, "page": page, "error": str(exc)[:500], "lost": not again})
                    if again:
                        todo.append((k, tries + 1))
                print(f"[rollout] L{level:02d} episode {k}, try {tries + 1} on page {page}: {str(exc)[:200]}"
                      + ("" if again else " -- LOST"), flush=True)
                pool.discard(page)
            except BaseException as exc:  # noqa: BLE001 - raised again below, in the thread of the caller
                fatal.append(exc)

    with ThreadPoolExecutor(pool.n, thread_name_prefix="page") as threads:
        # All workers stay until the queue is empty and nobody can put an episode back into it.
        running = [threads.submit(work, i) for i in range(min(pool.n, cfg.group_size))]
        for f in running:
            f.result()
        while todo and not fatal:                          # put back by the last worker after the others had left
            threads.submit(work, 0).result()
    if failures:
        (iter_dir / "page_failures.json").write_text(json.dumps(failures, indent=1, ensure_ascii=False), encoding="utf-8")
    if report is not None:
        report.update(page_failures=len(failures), episodes_lost=sum(x["lost"] for x in failures), pages=pool.n)
    if fatal:
        raise fatal[0]
    if not done:
        raise NoEpisodes(f"level {level}: all {cfg.group_size} episodes were lost, see {iter_dir / 'page_failures.json'}")
    for k in sorted(done):
        voi.add(done[k][2])
    return [done[k][:2] for k in sorted(done)]
