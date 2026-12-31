"""Which messages do the Stage 0.5 teachers send, and do they survive on the way to Stage 1 and 2?

Every oracle plays one greedy episode per level from the start, without conflict or jitter:
  kernel      batch_rollout.js under the old strict-v3, where it was trained: messages by kind, and how many had no object (READY, ACK
              and RELEASE refer to an open request; under strict-v3 there must be none).
  silent      the same with the channel cut
  downstream  the game as gen_teacher_data, dagger_rewind and voi_offline play it (no safety mask, as in the kernel)

    python tools/measure_teacher_messages.py --rev ddbd74e --rev c53d81d --out experiments/train_prep/teacher_messages.json

--rev takes the checkpoints below experiments/stage05/teachers from that commit. Training levels only.

History: it measured the teachers of before strict-v3.2. The live game gives 393 numbers since strict-v3.3, which those networks (384) do not
read, so `downstream` works only in a checkout of before; `kernel` and `silent` still replay them. For teachers of now: check_strict_v3.py
and measure_message_funnel.py.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import sema_format as sf  # noqa: E402
import mech_validator as mv  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_teacher as tt  # noqa: E402

FAMILIES = ("oracle_comm", "oracle_comm_gru")
TEACHERS = "experiments/stage05/teachers"


def git(*a: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True).stdout


def kernel(env: le.LiveGameEnv, policy: tt.TeacherPolicy, limit: int, comm: bool) -> dict:
    w = base64.b64encode(np.asarray(policy.export_v8_weights(), "<f4").tobytes()).decode()
    ep = env._call("([w, c]) => window.__semaBatchRollout(w, c)", [w, {
        "episodes": [{"seed": 0}], "maxSteps": limit, "greedy": True, "protocol": "strict-v3", "obsVersion": 2, "comm": comm, "obs": False,
        "dagNodes": br.serialize_dag_nodes(env.level)}])["episodes"][0]
    return {"outcome": ep["outcome"], "steps": ep["steps"], "messages": ep.get("messages") or []}


def downstream(env: le.LiveGameEnv, policy: tt.TeacherPolicy, limit: int) -> dict:
    conflict, q = cs.ConflictConfig(level=env.level), sf.TaskQueue(level=env.level, protocol=sv.OLD_PROTOCOL)
    comm = gtd.TeacherComm(env.level, se.load_sidecar(env.level), conflict)
    fn = gtd.make_teacher_policy_fn(policy, env.level, conflict_cfg=conflict, comm=comm, env=env, max_steps=limit, use_safety_mask=False)
    wanted = sent = 0
    for t in range(limit):
        q.deliver(t)
        rec, acts = env.get_step_record(), []
        for r in le.ROLES:
            out = fn(r, rec, q, t)
            acts.append(out.action_id)
            if out.comm_id:
                wanted += 1
                header, info = comm.header(r, out.comm_id, rec, q)
                if header:
                    sent += 1
                    q.send(r, header, t, about=info, at=mv._char_pos(rec, r))
        end = env.step(*acts)["mechanisms"]["terminal"]
        if end:
            break
    return {"outcome": end or "timeout", "steps": t + 1, "primitives_chosen": wanted, "headers_sent": sent}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", action="append", required=True)
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for rev in a.rev:
            for f in git("ls-tree", "-r", "--name-only", rev, TEACHERS).decode().split():
                fam, name = f.split("/")[-2:]
                if fam in FAMILIES and name.endswith(".pt") and int(name[6:8]) in cs.TRAIN_LEVELS:
                    p = Path(tmp) / f"{rev}_{fam}_{name}"
                    p.write_bytes(git("show", f"{rev}:{f}"))
                    jobs.append((rev, fam, int(name[6:8]), p))

        def play(i: int, job: tuple) -> dict:
            rev, fam, lv, path = job
            policy = tt.TeacherPolicy.from_checkpoint(path, "cpu")
            limit = int(policy.metadata["horizon"])
            new = lambda: pool.open(i, lv, br.level_seed(lv))  # noqa: E731
            k, silent, d = kernel(new(), policy, limit, True), kernel(new(), policy, limit, False), downstream(new(), policy, limit)
            kinds = [gtd.COMM_PRIMITIVES[m[2]] for m in k["messages"]]
            return {"rev": rev, "family": fam, "level": lv, "limit": limit, "win_when_trained": policy.metadata.get("win"),
                    "kernel": {"outcome": k["outcome"], "steps": k["steps"], "messages": {x: kinds.count(x) for x in sorted(set(kinds))},
                               "without_object": sum(m[3] == -1 for m in k["messages"])},
                    "silent": {x: silent[x] for x in ("outcome", "steps")}, "downstream": d}

        with le.LivePool(a.pages) as pool:
            failed = pool.run(iter(jobs), play, lambda _job, r: rows.append(r) and None)
    rows.sort(key=lambda r: (a.rev.index(r["rev"]), r["family"], r["level"]))
    total = {"teachers": len(rows), "failed_loads": failed,
             "messages": sum(sum(r["kernel"]["messages"].values()) for r in rows),
             "without_object": sum(r["kernel"]["without_object"] for r in rows),
             "requests": sum(r["kernel"]["messages"].get(k, 0) for r in rows for k in ("NEED", "HOLD")),
             "wins": {k: sum(r[k]["outcome"] == "success" for r in rows) for k in ("kernel", "silent", "downstream")}}
    if a.out:
        a.out.write_text("{\"total\": " + json.dumps(total) + ",\n \"teachers\": [\n  " + ",\n  ".join(map(json.dumps, rows)) + "\n]}\n", encoding="utf-8")
    for r in rows:
        k, s, d = r["kernel"], r["silent"], r["downstream"]
        print(f"| {r['rev'][:7]} | `{r['family']}` | {r['level']} | {k['messages']} | {k['without_object']} | {k['outcome']} {k['steps']} | "
              f"{s['outcome']} {s['steps']} | {d['outcome']} {d['steps']} | {d['headers_sent']}/{d['primitives_chosen']} |")
    print(json.dumps(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
