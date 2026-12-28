"""How many of a strict-v3 teacher's messages become training data, and what stops the others?

    python tools/measure_message_funnel.py --teacher-ckpt <run directory> --partial-teachers --levels 1 5 --episodes 4 --out funnel.json

For every episode, played as `gen_teacher_data` plays it (conflict, jitter and temperature sampled the same way, frames in a
temporary directory):

  kernel    the same teacher in the training kernel, same conflict and start: messages of an episode sampled there
  chosen    messages the teacher chose on the production path
  no_text   of these, without a text form (must be 0: only legal ones can be chosen)
  dropped   no label by `should_suppress_message`, by kind and reason (heard by the partner all the same, unless --drop-refused)
  sent      labels in the training samples
  released  tasks for which the teacher chose RELEASE; `released_uncrossed`: without having crossed the first time it did. Counted
            once per task, so repeating a message that nobody hears does not add to it
  forks     requests at which twins were tried; `twin_*`: why there was none, or that both branches acted alike (left out too)
  twins     pairs in the data set (only of successful episodes: `kept`)
  aim_*     steps of the episode in which the teacher's best action moves sideways (`aim_moves`), and of these, how often the aim of
            the CoT lies in another column on the other side: the aim in the data (`aim_against`), and the one worked out from the
            true state of all mechanisms, as it was before (`aim_against_true_state`); `aim_other_cell`: steps where the two differ

`--drop-refused` is the old way (the partner does not hear what is no label), `--remote-hold` lets Mechanism I ask for a HOLD from
any distance. Nothing is written that could be trained on. Training levels only.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import random
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_rollout as br  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
from stage05_train import at_temperature  # noqa: E402

KINDS = gtd.COMM_PRIMITIVES
LEFT, RIGHT = (1, 3, 6, 8), (2, 4, 7, 9)                    # CCG-10 actions, as in gen_teacher_data._default_aim_cell


def detail(sender: str, msg: str, rec: dict[str, Any], *, sidecar: dict[str, Any], **_: Any) -> str:
    """Which of the three things `should_suppress_message` calls "unblocked"."""
    head = mv.parse_msg_header(msg)
    hits = mv._match_device(sidecar, head["cell"], color=head["color"], obj_type=head["obj"])
    if not hits:
        return "unblocked, no such device"
    at = mv._char_pos(rec, sender)
    far = all(np.hypot(at[0] - d["x"], at[1] - d["y"]) > mv.BLOCKED_DIST_PX for d in hits)
    return "unblocked, more than 192 px away" if far else "unblocked, group already active"


def play(pool: le.LivePool, page: int, make: Any, cfg: gtd.DataGenConfig, level: int, n: int, forks: int,
         rules: gtd.MessageRules) -> dict[str, Any]:
    rng = random.Random(f"{cfg.seed}/{level}/{n}")
    conflict = gtd.sample_conflict_config(level, cfg, rng, mechanism=("mech1", "mech2")[n % 2])
    jitter = tuple(rng.uniform(-cfg.jitter_px, cfg.jitter_px) for _ in range(2))
    cap, side, c = make.horizon(level), se.load_sidecar(level), collections.Counter()

    policy = make.policy(level)
    temperature = float(policy.metadata.get("temperature") or 0.0)
    w = base64.b64encode(at_temperature(policy.actor, temperature).astype("<f4").tobytes()).decode()
    ep = pool.open(page, level, br.level_seed(level))._call("([w, c]) => window.__semaBatchRollout(w, c)", [w, {
        "episodes": [{"seed": n, "conflict": conflict.to_js_config(), "jitter": list(jitter)}], "maxSteps": cap, "greedy": not temperature,
        "obs": False, "obsVersion": 2, "comm": True, **sv.kernel_config(level, sv.PROTOCOL), "dagNodes": br.serialize_dag_nodes(level)}])["episodes"][0]
    for m in ep["messages"]:
        c[f"kernel {KINDS[m[2]]}"] += 1
    c["kernel"] = len(ep["messages"])

    env = pool.open(page, level, br.level_seed(level), conflict=conflict, jitter_px=jitter)
    teacher_fn, header_fn = make(env, conflict)
    inside = [False]                                       # in a branch of a twin: not part of the episode

    def header(role: str, comm_id: int, rec: Any, q: Any, sidecar: Any) -> Any:
        out = header_fn(role, comm_id, rec, q, sidecar)
        if not inside[0]:
            c["chosen"] += 1
            c[f"chosen {KINDS[comm_id]}"] += 1
            c["no_text"] += not out[0]
        return out

    suppress, fork, validate = PATCH.real["should_suppress_message"], PATCH.real["generate_counterfactual_twin"], PATCH.validate
    why: list[str] = []
    released: set[tuple[str, int]] = set()

    def teacher(role: str, rec: Any, q: Any, t: int) -> Any:
        out = teacher_fn(role, rec, q, t)
        if not inside[0]:
            best = int(np.argmax(out.action_probs))
            move = -(best in LEFT) + (best in RIGHT)
            here = sf.cell(*mv._char_pos(rec, role))[0]
            seen, true = (sf.cell(*xy) for xy in (out.waypoint, gtd.resolve_dag_waypoint(level, role, rec)[0]))
            c["aim_steps"] += 1
            c["aim_other_cell"] += seen != true
            c["aim_moves"] += bool(move)
            c["aim_against"] += (seen[0] - here) * move < 0
            c["aim_against_true_state"] += (true[0] - here) * move < 0
        return out

    def count_suppressed(sender: str, msg: str | None, *a: Any, **k: Any) -> Any:
        out = suppress(sender, msg, *a, **k)
        if msg and not inside[0]:
            kind = msg.split()[0]
            task = (sender, mv.parse_msg_header(msg).get("ref"))
            if kind == "RELEASE" and task not in released:
                released.add(task)
                c["released"] += 1
                c["released_uncrossed"] += not validate(msg, sender, k["emit_step"], k["steps_so_far"], k["sidecar"], task_info=k["task_info"]).valid
            c["dropped" if out[0] else "sent"] += 1
            c[f"dropped {kind}: {detail(sender, msg, *a, **k) if out[1] == 'unblocked' else out[1]}" if out[0] else f"sent {kind}"] += 1
        return out

    def count_fork(*a: Any, **k: Any) -> Any:
        inside[0], c["forks"] = True, c["forks"] + 1
        why.clear()
        try:
            twin = fork(*a, **k)
        finally:
            inside[0] = False
        if twin is None:
            c[f"twin_{why[-1] if why else 'frames_differ'}"] += 1
        elif not twin.action_diverged:
            c["twin_same_actions"] += 1
        else:
            c["twins_diverged"] += 1
        return twin

    def note(*a: Any, **k: Any) -> Any:
        out = validate(*a, **k)
        if inside[0] and "horizon" in k:                   # the final check of a twin, not one of the filter
            why.append(out.reason)
        return out

    run = {"should_suppress_message": count_suppressed, "generate_counterfactual_twin": count_fork}
    with tempfile.TemporaryDirectory() as tmp:
        res = PATCH.run(run, note, lambda: gtd.collect_episode_from_env(
            env, teacher, episode=f"L{level}_{n}", sidecar=side, frames_dir=Path(tmp), cfg=replace(cfg, max_steps_per_ep=cap),
            seed=rng.randrange(2**31), conflict=gtd.conflict_meta(conflict), comm_header_fn=header, max_twins_per_ep=forks, rules=rules))
    c["unlabelled_heard"], c["silent_negatives"] = res["unlabelled_messages"], res["silent_negatives"]
    c.update({f"speech_{k}": v for k, v in gtd.speech_stats(res["samples"]).items()})
    kept = res["outcome"] == "success"
    return {"level": level, "conflict": gtd.conflict_meta(conflict), "kernel_outcome": ep["outcome"], "outcome": res["outcome"],
            "steps": res["n_steps"], "kept": kept, "twins": c["twins_diverged"] * kept, **c}


class _Patch:
    """Counting functions per thread: `LivePool.run` plays one episode per page and thread."""

    def __init__(self) -> None:
        import threading

        self.local = threading.local()
        self.real = {n: getattr(gtd, n) for n in ("should_suppress_message", "generate_counterfactual_twin")}
        self.validate = mv.validate_message

    def run(self, counting: dict[str, Any], note: Any, job: Any) -> Any:
        self.local.fns = {**counting, "validate_message": note}
        try:
            return job()
        finally:
            self.local.fns = {}

    def install(self) -> None:
        def via(name: str, real: Any) -> Any:
            return lambda *a, **k: getattr(self.local, "fns", {}).get(name, real)(*a, **k)

        for name, real in self.real.items():
            setattr(gtd, name, via(name, real))
        mv.validate_message = via("validate_message", self.validate)


PATCH = _Patch()


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    c: collections.Counter = collections.Counter()
    for r in rows:
        c.update({k: v for k, v in r.items() if isinstance(v, (int, float, np.integer)) and k != "level"})
    n = max(1, len(rows))
    return {"episodes": len(rows), "successful": sum(r["kept"] for r in rows), "per_episode": {
        k: round(c[k] / n, 3) for k in ("steps", "kernel", "chosen", "sent", "forks", "twins")}, "totals": {k: c[k] for k in sorted(c)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-ckpt", type=Path, required=True, help=gtd.TEACHER_HELP)
    ap.add_argument("--partial-teachers", action="store_true", help=gtd.PARTIAL_HELP)
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=4, help="per level, Mechanism I and II in turn")
    ap.add_argument("--forks", type=int, default=2, help="twins tried per episode (2 in the data generation)")
    ap.add_argument("--drop-refused", action="store_true")
    ap.add_argument("--no-remote-hold", action="store_true")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rules = gtd.MessageRules(deliver_refused=not a.drop_refused, remote_hold=not a.no_remote_hold)
    make = gtd.load_teacher(a.teacher_ckpt, levels=a.levels, allow_partial=a.partial_teachers)
    cfg, rows, t0 = gtd.DataGenConfig(levels=tuple(a.levels), seed=a.seed), [], time.time()

    def done(_job: Any, r: dict[str, Any]) -> bool:
        rows.append(r)
        print(f"[{time.time() - t0:4.0f}s] L{r['level']} {r['conflict']['mechanism']} {r['outcome']} {r['steps']} steps: kernel {r['kernel']}, "
              f"chosen {r.get('chosen', 0)}, sent {r.get('sent', 0)}, twins {r['twins']}", flush=True)
        return False

    PATCH.install()
    with le.LivePool(a.pages) as pool:
        failed = pool.run([(lv, n) for n in range(a.episodes) for lv in a.levels],
                          lambda i, j: play(pool, i, make, cfg, j[0], j[1], a.forks, rules), done)
    res = {"not_for_training": True, "rules": asdict(rules), "seed": a.seed, "failed": int(failed), "all": summary(rows),
           **{m: summary([r for r in rows if r["conflict"]["mechanism"] == m]) for m in ("mech1", "mech2")},
           **{f"mech2 {th}": summary([r for r in rows if r["conflict"]["theta"] == th]) for th in "AB"}, "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["all"], indent=1))
    return int(bool(failed) or bool(res["all"]["totals"].get("no_text")))


if __name__ == "__main__":
    sys.exit(main())
