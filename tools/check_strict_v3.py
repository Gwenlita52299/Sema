"""Independent check of the `strict-v3` protocol on the real game. Training levels only; reads the kernel, changes nothing.

    python tools/check_strict_v3.py --only orphans leak obs text --out <file.json> [--teachers DIR] [--levels ...] [--pages 4]

orphans  The message log is rebuilt here from the primitives the policies CHOSE (`commActions`), with a model of the protocol
         written for this check, and compared entry by entry with the kernel's own log. Counted: chosen messages that refer to
         no open task when they are sent, and chosen messages that never reach the partner. (The audit in stage05_bench.py reads
         only the log of DELIVERED messages, so it cannot see the second kind.) The group of every NEED must be a gate in the
         sender's own observation.
leak     Pairs of episodes with the same forced actions and messages of one character; the partner differs (frozen or not,
         other actions, theta, undelivered messages). As long as that character has observed the same, commMask must be the
         same. Differences of the observation are attributed to what the character can see.
obs      observeV2 (page) against build_actor_obs (Python) on the same states, field by field, bit by bit.
text     The primitives the kernel chose go through the production path (TeacherComm.header -> sema_format.TaskQueue) in a live
         game that repeats the same actions; the two message logs are compared.
"""
from __future__ import annotations

import argparse
import base64
import collections
import copy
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
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

SEED0 = 6_000_000                                           # not used by any other script
REFS = json.loads(s5.REFS.read_text())
NAMES = to.COMM_PRIMITIVES


def scenarios(level: int, k: int) -> list[tuple[str, cs.ConflictConfig]]:
    """none, mech1 (each role delayed by 0 and 80) and mech2 (theta A and B)."""
    s = SEED0 + k
    out = [("none", cs.build_conflict_scenario(level, "none", seed=s))]
    out += [(f"mech1_tau{tau}_{r}", cs.build_conflict_scenario(level, "mech1", tau_priv=tau, delayed_role=r, seed=s))
            for r in le.ROLES for tau in (0, 80)]
    return out + [(f"mech2_{th}", cs.build_conflict_scenario(level, "mech2", theta=th, seed=s)) for th in "AB"]


def actor_blob(teachers: Path, level: int, fam: str) -> tuple[Any, float] | None:
    p = teachers / fam / f"level_{level:02d}.pt"
    if not p.exists():
        return None
    pol = tt.TeacherPolicy.from_checkpoint(p, device="cpu")
    pol.actor.float()
    return pol, float(pol.metadata.get("temperature") or 0.5)


def b64(w: np.ndarray) -> str:
    return base64.b64encode(np.asarray(w).astype("<f4").tobytes()).decode()


def kernel(env: le.LiveGameEnv, weights: str | None, eps: list[dict], *, obs: bool = True, comm: bool = True, cut: bool = False) -> list[dict]:
    cfg = {"episodes": eps, "maxSteps": s5.horizon(env.level), "greedy": False, "obs": obs, "obsVersion": 2, "comm": comm,
           "protocol": "strict-v3", "cut": cut, "dagNodes": br.serialize_dag_nodes(env.level)}
    return [br.decode(e, obs_dim=br.OBS_DIM_V2) for e in env._call("([w, c]) => window.__semaBatchRollout(w, c)", [weights, cfg])["episodes"]]


# ------------------------------------------------------------------ orphans

def expected_log(chosen: np.ndarray) -> tuple[list[tuple], dict[str, int]]:
    """The protocol of ARCHITECTURE 5.2, from the chosen primitives alone: one step of delay; one open request per sender;
    READY/ACK answer the partner's request, RELEASE closes the own one; answers arrive before releases before requests."""
    order = {3: 0, 5: 0, 4: 1, 1: 2, 2: 2}
    tasks: dict[int, int] = {}                              # open task -> who asked
    n, log, flying, bad = 0, [], [], collections.Counter()
    for t, row in enumerate(chosen):
        for s, c, ref in sorted(flying, key=lambda m: order[m[1]]):
            if c in (1, 2):
                if s in tasks.values():
                    bad["request_lost"] += 1
                    continue
                n += 1
                tasks[n], ref = s, n
            elif tasks.get(ref) is None:
                bad["reference_closed_on_arrival"] += 1
                continue
            elif c == 4:
                del tasks[ref]
            log.append((t, s, c, ref))
        flying = []
        for s in (0, 1):
            c = int(row[s])
            if not c:
                continue
            ref = None if c in (1, 2) else next((k for k, who in tasks.items() if (who == s) == (c == 4)), 0)
            if ref == 0:
                bad["orphan_when_sent"] += 1
            flying.append((s, c, ref))
    bad["sent_in_last_step"] = len(flying)
    return log, dict(bad)


def check_orphans(env: le.LiveGameEnv, teachers: Path) -> dict[str, Any]:
    lv, rng = env.level, np.random.default_rng(SEED0 + env.level)
    H = s5.horizon(lv)
    players: list[tuple[str, str | None, bool]] = [("random_weights", b64(br.random_weights_v2(lv)), False)]
    for fam in ("oracle_comm", "oracle_comm_gru", "no_comm_mlp", "no_comm_gru"):
        got = actor_blob(teachers, lv, fam)
        if got:
            w = b64(s5.at_temperature(got[0].actor, got[1]))
            players.append((f"{fam}+random_messages", w, True))   # all six primitives with equal weight; the kernel drops illegal ones
            if fam in s5.COMM:
                players.append((fam, w, False))
    out: dict[str, Any] = {}
    for name, w, forced in players:
        cases = scenarios(lv, 0) + scenarios(lv, 1)
        eps = []
        for k, (_, c) in enumerate(cases):
            e = {"seed": SEED0 + k, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, SEED0 + k)}
            if forced:
                e["commActions"] = rng.integers(0, 6, (H, 2)).tolist()
            eps.append(e)
        for (label, c), d in zip(cases, kernel(env, w, eps)):
            r = out.setdefault(name, {}).setdefault(label.split("_")[0], collections.Counter())
            log, bad = expected_log(d["commActions"])
            r["episodes"] += 1
            r["steps"] += d["steps"]
            r["chosen"] += int((d["commActions"] > 0).sum())
            r["delivered"] += len(d["messages"])
            r["log_differs"] += int([(m[0], m[1], m[2], m[4]) for m in d["messages"]] != log)
            for key, v in bad.items():
                r[key] += v
            r["bench_orphans"] += to.audit_messages_orphan_rate(d["messages"])["orphans"]
            r["illegal_chosen"] += int((((d["commMask"].astype(int) >> d["commActions"]) & 1) == 0).sum())
            groups = {}
            for t, s, cid, g, tid in d["messages"]:
                r[NAMES[cid]] += 1
                r["group_changed"] += int(groups.setdefault(tid, g) != g)
                if cid == 1:                                # a gate with this group in what the sender saw when it asked
                    dev = d["obs"][t - 1, s, 218:358].reshape(20, 7)
                    seen = {int(round(x[6] * 8)) for x in dev if x[0] > 0 and int(round(x[0] * 8)) not in (1, 2)}
                    r["need_group_not_seen"] += int(g not in seen)
                frozen = d["obs"][t - 1, s, 383] > 0.5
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
          "queue": (358, 374), "waypoint": (374, 382), "fog_flag": (382, 383), "frozen_flag": (383, 384)}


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
        say, noise = rng.integers(0, 6, H), rng.integers(0, 6, H)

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
            c["frozen_steps_same_observation"] += int((oa[:first, 383] > 0.5).sum())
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
                        ("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=40, seed=1)),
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
            exact = copy.deepcopy(rec["mechanisms"])       # what the recorder leaves out or gives with the other sign
            for d, at in zip(exact["devices"], (places[d["i"]] for d in exact["devices"])):
                if at is not None:
                    d["x"], d["y"] = at
            for ch in exact["chars"].values():
                ch["vx"], ch["vy"] = -(ch["vx"] or 0), -(ch["vy"] or 0)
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

def check_text(pool: le.LivePool, page: int, level: int, teachers: Path, extra: Path | None) -> dict[str, Any]:
    """The kernel's strict-v3 log against the log of the text queue when the same primitives are said in the same states."""
    sidecar, out = se.load_sidecar(level), {}
    H = s5.horizon(level)
    players: list[tuple[str, Any, float, bool]] = []
    for label, root in (("archived", teachers), ("trained_here", extra)):
        for fam in ("oracle_comm", "oracle_comm_gru") if root else ():
            got = actor_blob(root, level, fam)
            if got:
                players.append((f"{label}/{fam}", got[0], got[1], False))
    if players:
        players.append(("random_messages", players[0][1], players[0][2], True))
    for name, pol, temp, forced in players:
        for label, conf in (("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=80, seed=3)),
                            ("mech2_B", cs.build_conflict_scenario(level, "mech2", theta="B", seed=3))):
            env = pool.open(page, level, br.level_seed(level))
            ep: dict[str, Any] = {"seed": 5, "conflict": conf.to_js_config(), "jitter": [0, 0]}
            if forced:
                ep["commActions"] = np.random.default_rng(level).integers(0, 6, (H, 2)).tolist()
            d = kernel(env, b64(s5.at_temperature(pol.actor, temp)), [ep])[0]
            c = collections.Counter(steps=d["steps"], kernel_messages=len(d["messages"]))
            # What the production path would say itself: the most likely primitive, without the kernel's mask.
            hid: dict[int, Any] = {0: None, 1: None}
            for t in range(d["steps"]):
                for s in (0, 1):
                    _, logits, hid[s] = pol._eval_logits(d["obs"][t, s], hid[s])
                    legal = to.comm_mask_to_bool(int(d["commMask"][t, s]))
                    free, held = int(np.argmax(logits)), int(np.argmax(np.where(legal, logits, -1e9)))
                    c["greedy_choice_illegal"] += int(not legal[free])
                    c["greedy_choice_differs"] += int(free != held)
            env = pool.open(page, level, br.level_seed(level), conflict=conf, jitter_px=(0, 0))
            for with_filter in (False, True):
                if with_filter:
                    env = pool.open(page, level, br.level_seed(level), conflict=conf, jitter_px=(0, 0))
                comm, q = gtd.TeacherComm(level, sidecar, conf), sf.TaskQueue()
                comm.env = env
                lost = collections.Counter()
                for t in range(d["steps"]):
                    q.deliver(t)
                    rec, said = env.get_step_record(), []
                    comm.step = t
                    for s, role in enumerate(le.ROLES):
                        cid = int(d["commActions"][t, s])
                        if not cid:
                            continue
                        header, info = comm.header(role, cid, rec, q)
                        if header and with_filter and gtd.should_suppress_message(role, header, rec, open_tasks=q.open, sidecar=sidecar,
                                                                                    steps_so_far=[rec], emit_step=0, task_info=info)[0]:
                            lost["filtered_" + NAMES[cid]] += 1
                        elif header:
                            said.append((role, header))
                        else:
                            lost["no_text_" + NAMES[cid]] += 1
                    for role, header in said:
                        q.send(role, header, t)
                    env.step(*(int(a) for a in d["actions"][t]))
                text, group_of = [], {}
                for e in q.log:
                    p = sf.parse_header(e["msg"])
                    cid = comm.COMM_ID[p["type"]]
                    if e["event"] == "enqueued":
                        group_of[e["n"]] = comm._target({**p, "from": e["from"]})[0]
                    text.append((e["t"], le.ROLES.index(e["from"]), cid, group_of.get(e.get("n")), e.get("n"), e["event"]))
                key = "after_filter" if with_filter else "text"
                kern = [(m[0], m[1], m[2], None if m[3] < 0 else m[3], m[4]) for m in d["messages"]]
                have = {(x[0], x[1], x[2]): x for x in text}
                c[key + "_messages"] = len(text)
                c[key + "_same_time_and_kind"] = sum(k[:3] in have for k in kern)
                c[key + "_same_group_too"] = sum(k[:3] in have and have[k[:3]][3] == k[3] for k in kern)
                c[key + "_identical"] = sum(k[:3] in have and have[k[:3]][3:5] == k[3:] for k in kern)
                c[key + "_reference_unknown"] = sum(x[5].endswith("_unknown") for x in text)
                c[key + "_rejected_full"] = sum(x[5] == "rejected" for x in text)
                for k, v in lost.items():
                    c[key + "_" + k] = v
            r = out.setdefault(name, {})
            r[label] = dict(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["orphans", "leak", "obs", "text"], default=["orphans", "leak", "obs", "text"])
    ap.add_argument("--levels", type=int, nargs="+", default=list(se.TRAIN_LEVELS))
    ap.add_argument("--teachers", type=Path, default=ROOT / "experiments" / "stage05" / "teachers_loose")
    ap.add_argument("--extra-teachers", type=Path, help="a second directory of teachers, for `text`")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for lv in a.levels:
        cs.assert_not_holdout(lv)
    res: dict[str, Any] = {k: {} for k in a.only}

    def one(i: int, job: tuple[str, int]) -> dict:
        kind, lv = job
        if kind == "obs":
            return check_obs(pool, i, lv)
        if kind == "text":
            return check_text(pool, i, lv, a.teachers, a.extra_teachers)
        env = pool.open(i, lv, br.level_seed(lv))
        return check_orphans(env, a.teachers) if kind == "orphans" else check_leak(env)

    def done(job: tuple[str, int], row: dict) -> bool:
        res[job[0]][job[1]] = row
        print(job, "done", flush=True)
        return False

    with le.LivePool(a.pages) as pool:
        failed = pool.run([(k, lv) for k in a.only for lv in a.levels], one, done)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seed0": SEED0, "failed": [str(f) for f in failed or ()], **res}, indent=1))
    print("failed:", failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
