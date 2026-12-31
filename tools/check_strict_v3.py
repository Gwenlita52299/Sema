"""Independent check of the `strict-v3.3` protocol on the real game. Training levels only; reads the kernel, changes nothing.

    python tools/check_strict_v3.py --only orphans leak obs text --out <file.json> [--teachers DIR] [--levels ...] [--pages 4]

orphans  The message log is rebuilt here from the primitives the policies CHOSE (`commActions`), with a model of the protocol
         written for this check, and compared entry by entry with the kernel's own log. Counted: chosen messages that refer to
         no open task when they are sent, and chosen messages that never reach the partner. (The audit in stage05_bench.py reads
         only the log of DELIVERED messages, so it cannot see the second kind.) The group of every NEED must be a gate in the
         sender's own observation. The model has its own idea of who has passed what, and of which tasks run out.
leak     Pairs of episodes with the same forced actions and messages of one character; the partner differs (frozen or not,
         other actions, theta, undelivered messages). As long as that character has observed the same, commMask must be the
         same. Differences of the observation are attributed to what the character can see.
obs      observeV2 (page) against build_actor_obs (Python) on the same states, field by field, bit by bit.
text     The primitives the kernel chose go through the production path (TeacherComm.header -> sema_format.TaskQueue) in a live
         game that repeats the same actions. Message logs, legal messages, expired tasks and observations must be identical, and
         mech_validator must accept every RELEASE of the kernel, else exit 1.
unchanged  Episodes of players without messages (view, no-comm families), and those of the old `strict-v3` and `strict-v3.2`, in the kernel of the
         commit --against and in the present one: must be the same to the last bit, else exit 1.
pictures Two episodes that differ only in what the partner does: as long as the teacher's observation is the same, so must be the
         student's picture, in Mech I and II.
drawn    Every device and the partner's door, taken out of the scene by hand: no picture may change for one that the teacher's
         observation leaves out.
"""
from __future__ import annotations

import argparse
import base64
import collections
import copy
import hashlib
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import action_grammar as ag  # noqa: E402
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

SEED0 = 6_000_000                                           # not used by any other script
REFS = json.loads(s5.REFS.read_text())
NAMES = to.COMM_PRIMITIVES


def scenarios(level: int, k: int, hiding: str = cs.HIDING_RULE) -> list[tuple[str, cs.ConflictConfig]]:
    """none, mech1 (each role delayed by 0 and 80) and mech2 (theta A and B)."""
    s = SEED0 + k
    out = [("none", cs.build_conflict_scenario(level, "none", seed=s))]
    out += [(f"mech1_tau{tau}_{r}", cs.build_conflict_scenario(level, "mech1", tau_priv=tau, delayed_role=r, seed=s, hiding=hiding))
            for r in le.ROLES for tau in (0, 80)]
    return out + [(f"mech2_{th}", cs.build_conflict_scenario(level, "mech2", theta=th, seed=s, hiding=hiding)) for th in "AB"]


def actor_blob(teachers: Path, level: int, fam: str) -> tuple[Any, float] | None:
    p = teachers / fam / f"level_{level:02d}.pt"
    if not p.exists():
        return None
    pol = tt.TeacherPolicy.from_checkpoint(p, device="cpu")
    if pol.obs_dim != br.OBS_DIM_V3:
        raise SystemExit(f"{p} reads {pol.obs_dim} numbers: from before {sv.PROTOCOL}")
    pol.actor.float()
    return pol, float(pol.metadata.get("temperature") or 0.5)


def b64(w: np.ndarray) -> str:
    return base64.b64encode(np.asarray(w).astype("<f4").tobytes()).decode()


def kernel(env: le.LiveGameEnv, weights: str | None, eps: list[dict], *, obs: bool = True, comm: bool = True, cut: bool = False,
           horizon: int | None = None) -> list[dict]:
    cfg = {"episodes": eps, "maxSteps": horizon or s5.horizon(env.level), "greedy": False, "obs": obs, "obsVersion": sv.OBS_VERSION, "comm": comm,
           **sv.kernel_config(env.level, sv.PROTOCOL), "cut": cut, "dagNodes": br.serialize_dag_nodes(env.level)}
    return [br.decode(e, obs_dim=br.OBS_DIM_V3) for e in env._call("([w, c]) => window.__semaBatchRollout(w, c)", [weights, cfg])["episodes"]]


# ------------------------------------------------------------------ orphans

def expected_log(d: dict[str, Any], sidecar: dict[str, Any]) -> tuple[list[tuple], list[tuple], np.ndarray, dict[str, int]]:
    """The protocol of ARCHITECTURE 5.2, from the chosen primitives and the speakers' own positions: one step of delay; one open
    request per sender; READY/ACK answer the partner's request, RELEASE closes the own one, once the speaker is 32 px beyond
    the gate it stood nearest to when it asked; answers arrive before releases before requests; 120 steps after its delivery
    a task is gone. A REPORT takes no part in this (`report_log`). Returns the messages, the expired tasks, who might release when, and what went wrong."""
    order = {3: 0, 5: 0, 4: 1, 1: 2, 2: 2}
    group = {m[4]: (None if m[3] < 0 else m[3]) for m in d["messages"] if m[2] in (1, 2)}      # which group: see the other checks
    chosen, places = d["commActions"], d["obs"][:, :, :2].astype(float) * (1248, 928)
    tasks: dict[int, tuple[int, int, np.ndarray]] = {}      # open task -> who asked, since when, from where
    may = np.zeros((len(chosen), 2), bool)
    n, log, over, flying, bad = 0, [], [], [], collections.Counter()

    def passed(task: int, now: np.ndarray) -> bool:
        gates = np.array([(x["x"], x["y"]) for x in sidecar["devices"] if (x["type"] == "pulley" if group[task] is None else
                                                                           x.get("group") == group[task] and x["role"] != "trigger")], float)
        asked = tasks[task][2]
        gate = gates[np.argmin(((gates - asked) ** 2).sum(1))]
        axis = int(abs(asked[0] - gate[0]) < abs(asked[1] - gate[1]))
        way = 1 if asked[axis] < gate[axis] else -1         # which way leads through
        return (now[axis] - gate[axis]) * way >= 32

    for t, row in enumerate(chosen):
        for s, c, ref, at in sorted(flying, key=lambda m: order[m[1]]):
            if c in (1, 2):
                if any(who == s for who, *_ in tasks.values()):
                    bad["request_lost"] += 1
                    continue
                n += 1
                tasks[n], ref = (s, t, at), n
            elif ref not in tasks:
                bad["reference_closed_on_arrival"] += 1
                continue
            elif c == 4:
                del tasks[ref]
            log.append((t, s, c, ref))
        for k in [k for k, (_, since, _) in tasks.items() if t - since == 120]:
            over.append((t, tasks.pop(k)[0], k))
        flying = []
        for s in (0, 1):
            own = next((k for k, (who, *_) in tasks.items() if who == s), None)
            may[t, s] = own is not None and passed(own, places[t, s])
            c = int(row[s])
            if c in (0, sv.REPORT):
                continue
            ref = None if c in (1, 2) else own if c == 4 else next((k for k, (who, *_) in tasks.items() if who != s), None)
            if c > 2 and ref is None:
                bad["orphan_when_sent"] += 1
            if c == 4 and not may[t, s]:
                bad["release_without_passage"] += 1
            flying.append((s, c, ref, places[t, s]))
    bad["sent_in_last_step"] = len(flying)
    return log, over, may, dict(bad)


def report_log(d: dict[str, Any]) -> list[tuple[int, int]]:
    """A REPORT that was said is heard in the next step, whatever else goes on: (step, sender)."""
    return [(t + 1, s) for t, row in enumerate(d["commActions"][:-1]) for s in (0, 1) if row[s] == sv.REPORT]


def check_orphans(env: le.LiveGameEnv, teachers: Path) -> dict[str, Any]:
    lv, rng = env.level, np.random.default_rng(SEED0 + env.level)
    H = s5.horizon(lv)
    players: list[tuple[str, str | None, bool]] = [("random_weights", b64(br.random_weights_v3(lv)), False)]
    for fam in ("oracle_comm", "oracle_comm_gru", "no_comm_mlp", "no_comm_gru"):
        got = actor_blob(teachers, lv, fam)
        if got:
            w = b64(s5.at_temperature(got[0].actor, got[1]))
            players.append((f"{fam}+random_messages", w, True))   # all primitives with equal weight; the kernel drops illegal ones
            if fam in s5.COMM:
                players.append((fam, w, False))
    out: dict[str, Any] = {}
    for name, w, forced in players:
        cases = scenarios(lv, 0) + scenarios(lv, 1)
        eps = []
        for k, (_, c) in enumerate(cases):
            e = {"seed": SEED0 + k, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, SEED0 + k)}
            if forced:
                e["commActions"] = rng.integers(0, br.N_COMM, (H, 2)).tolist()
            eps.append(e)
        for (label, c), d in zip(cases, kernel(env, w, eps)):
            r = out.setdefault(name, {}).setdefault(label.split("_")[0], collections.Counter())
            log, over, may, bad = expected_log(d, se.load_sidecar(lv))
            r["episodes"] += 1
            r["steps"] += d["steps"]
            r["chosen"] += int((d["commActions"] > 0).sum())
            r["delivered"] += len(d["messages"])
            r["log_differs"] += int([(m[0], m[1], m[2], m[4]) for m in d["messages"] if m[2] != sv.REPORT] != log)
            r["report_log_differs"] += int([(m[0], m[1]) for m in d["messages"] if m[2] == sv.REPORT] != report_log(d))
            r["expired"] += len(d["expired"])
            r["expired_differs"] += int([(x[0], x[1], x[4]) for x in d["expired"]] != over)
            r["release_mask_differs"] += int((((d["commMask"] >> 4) & 1).astype(bool) != may).sum())
            for key, v in bad.items():
                r[key] += v
            r["bench_orphans"] += to.audit_messages_orphan_rate(d["messages"])["orphans"]
            r["illegal_chosen"] += int((((d["commMask"].astype(int) >> d["commActions"]) & 1) == 0).sum())
            groups = {}
            for t, s, cid, g, tid, *is_open in d["messages"]:
                r[NAMES[cid]] += 1
                # The HOLD of Mechanism I asks for a button to be held and needs no gate in sight: allowed, counted on its own.
                unseen, mech1 = g in c.hidden_gates(le.ROLES[s]), c.mechanism == "mech1"
                r["about_a_hidden_group"] += int(unseen and (cid in (sv.NEED, sv.REPORT) or (cid == sv.HOLD and not mech1)))
                r["mech1_HOLD_of_a_hidden_group"] += int(unseen and cid == sv.HOLD and mech1)
                if cid == sv.REPORT:                        # heard as it was said, by the other one alone
                    r["report_not_in_observation"] += int(t < d["steps"] and sorted(np.abs(d["obs"][t, 1 - s, to.REPORT_AT:to.REPORT_AT + to.REPORT_SLOTS])) != [0.0] * (to.REPORT_SLOTS - 1) + [1.0])
                    continue
                r["group_changed"] += int(groups.setdefault(tid, g) != g)
                if cid == 1:                                # a gate with this group in what the sender saw when it asked
                    dev = d["obs"][t - 1, s, 218:358].reshape(20, 7)
                    seen = {int(round(x[6] * 8)) for x in dev if x[0] > 0 and int(round(x[0] * 8)) not in (1, 2)}
                    r["need_group_not_seen"] += int(g not in seen)
                frozen = d["obs"][t - 1, s, FIELDS["frozen_flag"][0]] > 0.5
                r["sent_while_frozen"] += int(frozen)
                r["READY_while_frozen"] += int(frozen and cid == 3)
    return {k: {m: dict(v) for m, v in r.items()} for k, r in out.items()}


# ------------------------------------------------------------------ leak

def wander(level: int, role: int, H: int, rng: np.random.Generator) -> list[int]:
    """The reference route with random detours, so that the character meets doors, levers and gates."""
    ref = [a[role] for a in REFS[str(level)]["actions"]]
    out: list[int] = []
    i = 0
    while len(out) < H:
        if i < len(ref) and rng.random() < 0.97:
            out.append(int(ref[i]))
            i += 1
        else:
            out += [int(rng.choice([0, 0, 1, 2, 5]))] * int(rng.integers(1, 5))
    return out[:H]


FIELDS = {"own_physics": (0, 12), "own_door": (12, 17), "other_door": (17, 20), "map": (20, 218), "devices": (218, 358),
          "queue": (358, 374), "report": (374, 383), "waypoint": (383, 391), "fog_flag": (391, 392), "frozen_flag": (392, 393)}


def field(i: int) -> str:
    return next(k for k, (a, b) in FIELDS.items() if a <= i < b)


def check_leak(env: le.LiveGameEnv, rounds: int = 6) -> dict[str, Any]:
    lv, H = env.level, s5.horizon(env.level)
    r: dict[str, Any] = collections.defaultdict(collections.Counter)
    ex: list[Any] = []
    for k in range(rounds):
        rng = np.random.default_rng([SEED0, lv, k])
        ego = k % 2
        me, other = le.ROLES[ego], le.ROLES[1 - ego]
        mine, his, his2 = wander(lv, ego, H, rng), wander(lv, 1 - ego, H, rng), wander(lv, 1 - ego, H, rng)
        say, noise = rng.integers(0, br.N_COMM, H), rng.integers(0, br.N_COMM, H)

        def ep(conf: cs.ConflictConfig, p: list[int], partner_says: Any) -> dict:
            a, c = np.zeros((H, 2), int), np.zeros((H, 2), int)
            a[:, ego], a[:, 1 - ego], c[:, ego], c[:, 1 - ego] = mine, p, say, partner_says
            return {"seed": 1, "conflict": conf.to_js_config(), "jitter": [0, 0], "actions": a.tolist(), "commActions": c.tolist()}

        m1 = lambda tau, who=other: cs.build_conflict_scenario(lv, "mech1", tau_priv=tau, delayed_role=who, seed=1)  # noqa: E731
        m2 = lambda th: cs.build_conflict_scenario(lv, "mech2", theta=th, seed=1)  # noqa: E731
        zero = np.zeros(H, int)
        pairs = {"mech1: partner's delay 0 / 80": (ep(m1(0), his, zero), ep(m1(80), his, zero), False),
                 "mech1, ego frozen: partner's actions": (ep(m1(80, me), his, zero), ep(m1(80, me), his2, zero), False),
                 "mech2: partner's actions": (ep(m2("A"), his, zero), ep(m2("A"), his2, zero), False),
                 "mech2: theta A / B": (ep(m2("A"), his, zero), ep(m2("B"), his, zero), False),
                 "mech1, cut: partner silent / talking": (ep(m1(80), his, zero), ep(m1(80), his, noise), True)}
        for name, (e0, e1, cut) in pairs.items():
            a, b = kernel(env, None, [e0, e1], cut=cut)
            c, n = r[name], min(a["steps"], b["steps"])
            c["pairs"] += 1
            oa, ob = a["obs"][:n, ego], b["obs"][:n, ego]
            other_moved = np.abs(a["states"][:n, 4 - 4 * ego] - b["states"][:n, 4 - 4 * ego]) > 1
            first = next((t for t in range(n) if not np.array_equal(oa[t], ob[t])), n)
            c["steps_same_observation"] += first
            c["of_these_partner_elsewhere"] += int(other_moved[:max(0, first - 1)].sum())
            c["frozen_steps_same_observation"] += int((oa[:first, FIELDS["frozen_flag"][0]] > 0.5).sum())
            leaks = int((a["commMask"][:first, ego] != b["commMask"][:first, ego]).sum())
            c["mask_differs_with_same_observation"] += leaks
            if leaks:
                ex.append([lv, name, k])
            if first < n:                                   # what changed first, and can the character see it?
                for i in np.flatnonzero(oa[first] != ob[first]):
                    c["first difference in " + field(int(i))] += 1
                    if 218 <= i < 358:
                        j = 218 + 7 * ((i - 218) // 7)
                        d = [math.hypot(o[j + 1] * 1248, o[j + 2] * 928) for o in (oa[first], ob[first]) if o[j] > 0]
                        c["device beyond 192 px"] += int(not d or min(d) > 192.01)
                    if 17 <= i < 20:
                        door = se.load_sidecar(lv)["exits"][other]
                        c["other door beyond 200 px"] += int(math.hypot(door[0] - oa[first][0] * 1248, door[1] - oa[first][1] * 928) > 200)
    return {"pairs": {k: dict(v) for k, v in r.items()}, "leaks": ex}


# ------------------------------------------------------------------ obs

def check_obs(pool: le.LivePool, page: int, level: int, limit: int = 100) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nodes, H = br.serialize_dag_nodes(level), s5.horizon(level)
    for label, conf in (("none", cs.build_conflict_scenario(level, "none", seed=1)),
                        ("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=80, seed=1)),
                        ("mech2_B", cs.build_conflict_scenario(level, "mech2", theta="B", seed=1))):
        env = pool.open(page, level, br.level_seed(level), conflict=conf, jitter_px=(0, 0))
        mem: dict[str, dict] = {"fb": {}, "wg": {}}
        mem2: dict[str, dict] = {"fb": {}, "wg": {}}
        rng = np.random.default_rng([SEED0, level])
        acts = [wander(level, i, limit, rng) for i in (0, 1)]
        c, worst = collections.Counter(), collections.defaultdict(float)
        for t in range(limit):
            rec, places = env.get_step_record(), env.device_places()
            if rec["mechanisms"]["terminal"]:
                break
            exact = copy.deepcopy(rec["mechanisms"])       # what the recorder leaves out or rounds
            for d, at in zip(exact["devices"], (places[d["i"]] for d in exact["devices"])):
                if at is not None:
                    d["x"], d["y"] = at
            for role, ch in exact["chars"].items():
                ch["x"], ch["y"] = env.bodies()["chars"][role]
            for role in le.ROLES:
                js = np.float32(env.teacher_obs(role, t, None, nodes, H))
                py = to.build_actor_obs(level, role, rec["mechanisms"], step=t, max_steps=H, conflict_cfg=conf, group_memory=mem[role])
                fed = to.build_actor_obs(level, role, exact, step=t, max_steps=H, conflict_cfg=conf, group_memory=mem2[role])
                sj, sp = js[218:358].reshape(20, 7), fed[218:358].reshape(20, 7)
                shown_js, shown_py = np.abs(sj).max(1) > 0, np.abs(sp).max(1) > 0
                c["positions supplied: devices shown by one side only"] += int((shown_js != shown_py).sum())
                c["positions supplied: other door shown by one side only"] += int((np.abs(js[17:20]).max() > 0) != (np.abs(fed[17:20]).max() > 0))
                for i, k in zip(*np.nonzero(np.abs(sj.astype(float) - sp) > 0.01)):
                    c[f"positions supplied: device slot value {k} differs by > 0.01"] += 1
                c["positions supplied: identical"] += int(np.array_equal(js, fed))
                gap = np.abs(js.astype(float) - fed)
                for name, (a, b) in FIELDS.items():
                    c[f"positions supplied: {name} differs by > 0.01"] += int((gap[a:b] > 0.01).any())
                c["observations"] += 1
                c["identical"] += int(np.array_equal(js, py))
                diff = np.abs(js.astype(float) - py)
                for name, (a, b) in FIELDS.items():
                    c[name + " differs"] += int((diff[a:b] > 0).any())
                    c[name + " differs by > 0.01"] += int((diff[a:b] > 0.01).any())
                    worst[name] = max(worst[name], float(diff[a:b].max()))
                sj, sp = js[218:358].reshape(20, 7), py[218:358].reshape(20, 7)
                c["devices shown by one side only"] += int(((np.abs(sj).max(1) > 0) != (np.abs(sp).max(1) > 0)).sum())
                c["other door shown by one side only"] += int((np.abs(js[17:20]).max() > 0) != (np.abs(py[17:20]).max() > 0))
            env.step(acts[0][t], acts[1][t])
        out[label] = {**{k: v for k, v in c.items() if v}, "identical": c["identical"], "largest": {k: round(v, 5) for k, v in worst.items()}}
    return out


# ------------------------------------------------------------------ text

def by_text(env: le.LiveGameEnv, conf: cs.ConflictConfig, d: dict[str, Any], H: int) -> tuple[dict[str, int], list[Any]]:
    """The actions and primitives of the kernel's episode `d`, once more through the production path in the game `env`:
    TeacherComm.header -> text -> sema_format.TaskQueue. Counts what is the same; also the first differences."""
    lv, nodes = env.level, br.serialize_dag_nodes(env.level)
    comm, q = gtd.TeacherComm(lv, se.load_sidecar(lv), conf), sf.TaskQueue(level=lv)
    comm.env = env
    env._call("() => { const c = window.__semaClock; c.step = c.stepNoRender; }")     # no pictures needed; the game is the same
    c: dict[str, int] = collections.Counter()
    diff: list[Any] = []
    kern = [(m[0], m[1], m[2], None if m[3] < 0 else m[3], bool(m[5]) if m[2] == sv.REPORT else m[4]) for m in d["messages"]]
    text, task = [], {}
    for t in range(d["steps"]):
        q.deliver(t)
        for n, k in q.open.items():
            task.setdefault(n, k)
        comm.step, rec, said = t, env.get_step_record(), []
        for s, role in enumerate(le.ROLES):
            seen = np.float32(env.teacher_obs(role, t, comm.page_queue(q), nodes, H))
            want = d["obs"][t, s]
            for name, part in (("observations", slice(None)), ("queue_as_observed", slice(358, 374))):
                c[name] += 1
                if not np.array_equal(seen[part], want[part]):
                    diff.append((name, t, role, np.flatnonzero(seen != want)[:8].tolist()))
            c["masks"] += 1
            mask, cid = comm.legal(role, rec, q).mask, int(d["commActions"][t, s])
            if mask != d["commMask"][t, s]:
                diff.append(("mask", t, role, mask, int(d["commMask"][t, s])))
            header, info = comm.header(role, cid, rec, q) if cid else (None, None)
            if (n := q.task_for(role, "RELEASE")) is not None:     # the validator, asked at every step of an open request
                ok = mv.validate_message(f"RELEASE #{n}", role, 0, [rec], comm.sidecar, task_info=mv.info_of_task(q.open[n], comm.sidecar)).valid
                c["release_judged"] += 1
                c["release_possible"] += mask >> sv.RELEASE & 1
                if ok != bool(mask >> sv.RELEASE & 1):      # it sees positions to 0.1 px: may only be the more generous one
                    c["release_by_rounding"] += 1
                    if not ok:
                        diff.append(("validator refuses RELEASE", t, role))
            if header:
                said.append((role, header, info))
                c["text_not_in_grammar"] += not ag.is_valid_sema_msg(header, active_task_ids=q.active_task_ids())
            elif cid:
                diff.append(("no text", t, role, NAMES[cid]))
        for role, header, info in said:
            q.send(role, header, t, about=info, at=env.bodies()["chars"][role])
        env.step(*(int(a) for a in d["actions"][t]))
    for e in q.log:
        if e["event"] == "report":
            text.append((e["t"], le.ROLES.index(e["from"]), sv.REPORT, e["group"], sf.parse_header(e["msg"])["open"]))
            continue
        group = task[e["n"]]["group"] if e.get("n") in task else None
        text.append((e["t"], le.ROLES.index(e["from"]), comm.COMM_ID[sf.parse_header(e["msg"])["type"]], group, e.get("n")))
        if e["event"] not in comm.HEARD:
            diff.append(("no effect", e))
    # The kernel's log has no coordinates; those of a request are what the partner sees of it in the step it arrives.
    for t, s, cid, group, n in kern:
        if cid in (sv.NEED, sv.HOLD) and n in task:
            x = d["obs"][t, 1 - s]
            pos = env_pos = d["states"][t - 1, [4, 5] if s == 0 else [0, 1]] if t else None
            c["request_places"] += 1
            at = comm.rules.trigger(task[n]["group"], tuple(map(float, env_pos))) or task[n]["xy"]
            if pos is None or max(abs(x[368] * 1248 + pos[0] - at[0]), abs(x[369] * 928 + pos[1] - at[1])) > 1e-3:
                diff.append(("place", t, s, group, at))
    gone = [(x["t"], le.ROLES.index(x["from"]), comm.COMM_ID[x["kind"]], x["group"], x["n"]) for x in q.expired]
    want_gone = [(x[0], x[1], x[2], None if x[3] < 0 else x[3], x[4]) for x in d["expired"]]
    c["expired"], c["released"] = len(gone), sum(m[2] == sv.RELEASE for m in kern)
    if gone != want_gone:
        diff.append(("expired", want_gone[:4], gone[:4]))
    if text != kern:
        diff.append(("log", [x for x in zip(kern, text) if x[0] != x[1]][:3], len(kern), len(text)))
    c.update(steps=d["steps"], kernel_messages=len(kern), text_messages=len(text), identical=sum(a == b for a, b in zip(kern, text)))
    return dict(c), diff


def compare_text(pool: le.LivePool, page: int, level: int, scenarios: list[tuple[str, cs.ConflictConfig]], *, seed: int,
                 weights: str | None = None, random_messages: bool = True, limit: int | None = None) -> list[dict[str, Any]]:
    """One episode of each scenario in the kernel (messages: random among all, of which it drops the illegal ones; or the
    teacher's own), then as text. `limit`: shorter episodes, whose clock runs out then."""
    H, jitter, eps, out = min(s5.horizon(level), limit or 10**9), s5._jitter_for(level, SEED0 + seed), [], []
    for _, conf in scenarios:
        rng = np.random.default_rng([SEED0, level, seed])
        ep: dict[str, Any] = {"seed": SEED0 + seed, "conflict": conf.to_js_config(), "jitter": jitter}
        if random_messages:
            ep["commActions"] = rng.integers(0, br.N_COMM, (H, 2)).tolist()
        if weights is None:
            ep["actions"] = np.stack([wander(level, i, H, rng) for i in (0, 1)], 1).tolist()
        eps.append(ep)
    for (label, conf), d in zip(scenarios, kernel(pool.open(page, level, br.level_seed(level)), weights, eps, horizon=H)):
        c, diff = by_text(pool.open(page, level, br.level_seed(level), conflict=conf, jitter_px=jitter), conf, d, H)
        out.append({"level": level, "scenario": label, **c, "different": len(diff), "first": diff[:5]})
    return out


TEXT_SCENARIOS = ("none", "mech1", "mech2")


def text_scenarios(level: int, seed: int) -> list[tuple[str, cs.ConflictConfig]]:
    """One of each kind; the delayed role and theta change with level and seed."""
    k = level + seed
    return [("none", cs.build_conflict_scenario(level, "none", seed=k)),
            ("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=(80, 80, 0)[k % 3], delayed_role=le.ROLES[k % 2], seed=k)),
            ("mech2", cs.build_conflict_scenario(level, "mech2", theta="BA"[k // 2 % 2], seed=k))]


def check_text(pool: le.LivePool, page: int, level: int, teachers: Path | None, seed: int = 0) -> list[dict[str, Any]]:
    """Random messages, and what the strict teachers say, in all three scenarios."""
    cases = text_scenarios(level, seed)
    out = [{"player": "random_messages", **r} for r in compare_text(pool, page, level, cases, seed=seed)]
    for fam in s5.COMM if teachers else ():
        got = actor_blob(teachers, level, fam)
        if got:
            w = b64(s5.at_temperature(got[0].actor, got[1]))
            out += [{"player": fam, **r} for r in compare_text(pool, page, level, cases, seed=seed, weights=w, random_messages=False)]
    return out


# ------------------------------------------------------------------ unchanged

def digest(eps: list[dict]) -> list[str]:
    """What a kernel returns, byte for byte, without the counts `turns` and `was` that the memory carries since own-sight-v3: a kernel
    from before has none. What the memory says about the doors (`on`, `recv`) counts."""
    eps = [{**e, "memory": [{k: v for k, v in m.items() if k not in ("turns", "was")} for m in e["memory"]]} if e.get("memory") else e for e in eps]
    return [hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()[:16] for e in eps]


def silent_and_old(env: le.LiveGameEnv, seeds: int = 2) -> dict[str, list[str]]:
    """Digests of whole kernel results (actions, probabilities, states, events, observations) of everything the new rules must not touch."""
    lv, H, w = env.level, s5.horizon(env.level), b64(br.random_weights_v2(env.level))
    eps, noise = [], np.random.default_rng([SEED0, lv])
    for k in range(seeds):
        for _, c in scenarios(lv, k, cs.PLAIN_FOG):
            eps.append({"seed": SEED0 + k, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, SEED0 + k),
                        "commActions": noise.integers(0, 6, (H, 2)).tolist()})
    cfg = {"episodes": eps, "maxSteps": H, "greedy": False, "obs": True, "obsVersion": 2, "travel": True, "dagNodes": br.serialize_dag_nodes(lv)}
    run = lambda **k: digest(env._call("([w, c]) => window.__semaBatchRollout(w, c)", [w, {**cfg, **k}])["episodes"])  # noqa: E731
    return {"view and no_comm in training": run(comm=False), "no_comm with the old protocol": run(comm=False, protocol=sv.OLD_PROTOCOL),
            "messages of the old protocol": run(comm=True, protocol=sv.OLD_PROTOCOL),
            "messages of strict-v3.2": run(comm=True, **sv.kernel_config(lv, sv.V32))}


def check_unchanged(env: le.LiveGameEnv, old_kernel: str) -> dict[str, Any]:
    now = silent_and_old(env)
    env._call("(src) => { (0, eval)(src); }", old_kernel)
    before = silent_and_old(env)
    return {k: {"episodes": len(v), "identical": sum(a == b for a, b in zip(v, before[k])), "digests": before[k]} for k, v in now.items()}


# ------------------------------------------------------------------ pictures

def picture_boxes(a: bytes, b: bytes) -> list[int]:
    """Where two pictures of the whole screen (448x320) differ, as a box in game pixels."""
    x, y = (np.asarray(Image.open(io.BytesIO(p)).convert("RGB"), int) for p in (a, b))
    rows, cols = np.nonzero(np.abs(x - y).max(2) > 24)
    if not len(rows):
        return []
    return [int(v) for v in (cols.min() * 1248 / 448, rows.min() * 928 / 320, cols.max() * 1248 / 448, rows.max() * 928 / 320)]


# Take device n (or with -1, -2 the door of fb, wg) out of the scene by hand, and put it back.
TAKE_OUT_JS = """([n, out]) => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState();
  if (!out) { (window.__out || []).forEach(([v, was]) => { v.visible = was; }); window.__out = null; return; }
  const parts = new Set(), add = (v) => { if (v && typeof v === "object" && typeof v.visible === "boolean" && v.worldTransform && v.parent) parts.add(v); };
  if (n < 0) add((n === -1 ? s.door1 : s.door2).sprite);
  else {
    const o = s.objects[n];
    for (const k of Object.keys(o)) if (k !== "parent") add(o[k]);
    if (o.joint) for (const b of [o.joint.m_bodyA, o.joint.m_bodyB]) if (b && b.m_type !== 0 && b.parent) add(b.parent.sprite);
  }
  window.__out = [...parts].map(v => [v, v.visible]); parts.forEach(v => { v.visible = false; }); }"""


def check_drawn(pool: le.LivePool, page: int, level: int, at: tuple[int, ...] = (0, 60)) -> list[dict[str, Any]]:
    """In one state: does taking a device (or the partner's door) out of the scene change the picture? It must not for one
    the kernel blanks in the observation. For the others it should: `not_in_picture` counts those that make no difference."""
    nodes, H, out = br.serialize_dag_nodes(level), s5.horizon(level), []
    for label, conf in (("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=0, seed=1)),
                        ("mech2", cs.build_conflict_scenario(level, "mech2", theta="A", seed=1))):
        env = pool.open(page, level, br.level_seed(level), conflict=conf)
        r: dict[str, Any] = {"level": level, "scenario": label, "hidden": 0, "shown": 0, "hidden_but_drawn": [], "not_in_picture": []}
        for t in range(max(at) + 1):
            if env.get_step_record()["mechanisms"]["terminal"]:
                break
            if t in at:
                names = [d["type"] for d in env.get_step_record()["mechanisms"]["devices"]]
                told, plain, before = {}, {}, {}
                doors = env._call("""() => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState();
                  return [s.door1, s.door2].map(d => [d.sprite.x, d.sprite.y]); }""")
                for role in le.ROLES:
                    told[role] = env.teacher_obs(role, t, None, nodes, H)
                    env.conflict, keep, seen = None, env.conflict, env._seen
                    plain[role] = env.teacher_obs(role, t, None, nodes, H)
                    env.conflict, env._seen = keep, seen           # what it sees without the mask is not to be remembered
                    before[role] = env.capture_dual_frames(role)
                for n in range(-2, len(names)):
                    env._call(TAKE_OUT_JS, [n, True])
                    env._frames = None
                    after = {role: env.capture_dual_frames(role) for role in le.ROLES}
                    env._call(TAKE_OUT_JS, [n, False])
                    env._frames = None
                    for i, role in enumerate(le.ROLES):
                        if n == -1 - i:
                            continue                        # its own door is never hidden
                        a, b = (17, 20) if n < 0 else (218 + 7 * n, 225 + 7 * n)
                        gone = any(plain[role][a:b]) and not any(told[role][a:b])
                        if n < 0:                           # a closed door is all zeros in the observation, seen or not
                            gone = math.dist(doors[-1 - n], env.bodies()["chars"][role]) > 192
                        drawn, what = before[role] != after[role], [t, role, "door" if n < 0 else names[n], n]
                        r["hidden" if gone else "shown"] += 1
                        if gone and drawn:
                            r["hidden_but_drawn"].append(what)
                        if not gone and not drawn:
                            r["not_in_picture"].append(what)
                r["restored"] = all(before[role] == env.capture_dual_frames(role) for role in le.ROLES)
            else:
                for role in le.ROLES:                      # for its memory of what it saw on the way
                    env.teacher_obs(role, t, None, nodes, H)
            env.step(*(REFS[str(level)]["actions"][t] if t < len(REFS[str(level)]["actions"]) else (0, 0)))
        out.append(r)
    return out


def check_pictures(pool: le.LivePool, page: int, level: int, steps: int = 72, every: int = 6) -> list[dict[str, Any]]:
    """What a student sees against what the teacher is told. One character plays the same actions twice; its partner plays the
    reference in one episode and stands still in the other. While both observations are bit-identical, so must be both pictures."""
    nodes, H, out = br.serialize_dag_nodes(level), s5.horizon(level), []
    ref = REFS[str(level)]["actions"]
    for i, ego in enumerate(le.ROLES):
        for label, conf in (("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=0, seed=1)),
                            ("mech2", cs.build_conflict_scenario(level, "mech2", theta="A", seed=1))):
            env = pool.open(page, level, br.level_seed(level), conflict=conf)
            # Both episodes start from one snapshot: after a new load, water and gems are in another phase of their animation.
            env.save_snapshot("pictures")
            looks: list[dict[int, tuple]] = []
            for idle in (False, True):
                env.load_snapshot("pictures")
                look: dict[int, tuple] = {}
                for t in range(min(steps, len(ref))):
                    if env.get_step_record()["mechanisms"]["terminal"]:
                        break
                    obs = np.float32(env.teacher_obs(ego, t, None, nodes, H))
                    if t % every == 0 and (not idle or t in looks[0] and np.array_equal(obs, looks[0][t][0])):
                        look[t] = obs, env.capture_dual_frames(ego)
                    a = list(ref[t])
                    a[1 - i] = 0 if idle else a[1 - i]
                    env.step(*a)
                looks.append(look)
            first, second = looks
            bad = [[t, *picture_boxes(first[t][1][0], second[t][1][0])] for t in second if first[t][1] != second[t][1]]
            out.append({"level": level, "ego": ego, "scenario": label, "looked": len(first), "same_observation": len(second),
                        "picture_differs": len(bad), "where": bad[:4]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["orphans", "leak", "obs", "text", "unchanged", "pictures", "drawn"], default=["orphans", "leak", "obs", "text"])
    ap.add_argument("--levels", type=int, nargs="+", default=list(se.TRAIN_LEVELS))
    ap.add_argument("--teachers", type=Path, default=ROOT / "experiments" / "stage05" / "teachers_v33", help="where there are none, random weights and random messages play alone")
    ap.add_argument("--strict-teachers", type=Path, help="teachers trained under strict-v3, for `text` (without: random messages only)")
    ap.add_argument("--against", default="d5de392", help="commit of the kernel for `unchanged`")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for lv in a.levels:
        cs.assert_not_holdout(lv)
    res: dict[str, Any] = {k: {} for k in a.only}
    t0 = time.time()
    old_kernel = subprocess.run(["git", "-C", str(ROOT), "show", f"{a.against}:tools/recorder/batch_rollout.js"], check=True,
                                capture_output=True, text=True).stdout if "unchanged" in a.only else ""

    def one(i: int, job: tuple[str, int]) -> dict:
        kind, lv = job
        if kind == "obs":
            return check_obs(pool, i, lv)
        if kind == "pictures":
            return check_pictures(pool, i, lv)
        if kind == "drawn":
            return check_drawn(pool, i, lv)
        if kind == "text":
            return check_text(pool, i, lv, a.strict_teachers)
        env = pool.open(i, lv, br.level_seed(lv))
        if kind == "unchanged":
            return check_unchanged(env, old_kernel)
        return check_orphans(env, a.teachers) if kind == "orphans" else check_leak(env)

    def done(job: tuple[str, int], row: dict) -> bool:
        res[job[0]][job[1]] = row
        print(job, "done", f"{time.time() - t0:.0f} s", flush=True)
        return False

    with le.LivePool(a.pages) as pool:
        failed = pool.run([(k, lv) for k in a.only for lv in a.levels], one, done)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seed0": SEED0, "failed": [str(f) for f in failed or ()], **res}, indent=1))
    rows = [r for level in res.get("text", {}).values() for r in level]
    for player in dict.fromkeys(r["player"] for r in rows):
        for label in TEXT_SCENARIOS:
            mine = [r for r in rows if (r["player"], r["scenario"]) == (player, label)]
            print(player, label, {k: sum(r.get(k, 0) for r in mine) for k in ("steps", "kernel_messages", "text_messages", "identical", "different", "released", "expired",
                                                         "release_judged", "release_possible", "release_by_rounding")})
    bad = sum(v["identical"] != v["episodes"] for level in res.get("unchanged", {}).values() for v in level.values())
    for level in res.get("orphans", {}).values():
        bad += sum(r.get(k, 0) for by in level.values() for r in by.values() for k in ("log_differs", "report_log_differs", "expired_differs", "release_mask_differs",
                                                                              "bench_orphans", "about_a_hidden_group", "report_not_in_observation"))
    rows_p = [r for level in res.get("pictures", {}).values() for r in level]
    for label in ("mech1", "mech2") if rows_p else ():
        total = collections.Counter()
        for r in rows_p:
            if r["scenario"] == label:
                total.update({k: r[k] for k in ("looked", "same_observation", "picture_differs")})
        bad += total["picture_differs"]
        print("pictures", label, dict(total))
    for label in ("mech1", "mech2") if "drawn" in res else ():
        rs = [r for level in res["drawn"].values() for r in level if r["scenario"] == label]
        print("drawn", label, {k: sum(r[k] for r in rs) for k in ("hidden", "shown")},
              {k: sum(len(r[k]) for r in rs) for k in ("hidden_but_drawn", "not_in_picture")})
        bad += sum(len(r["hidden_but_drawn"]) + (not r["restored"]) for r in rs)
    print("failed:", failed)
    return int(bool(failed or bad) or any(r["different"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
