"""The aim of the CoT (`cot_aim.py`): does it go with the action, how often is it a fallback, and does it give away what is hidden?

    python tools/check_aim.py teachers --teacher-ckpt DIR --levels 1 4 --episodes 10 --out result.json
        Episodes as the data generation plays them, both roles, no twins. Per level: how often the aim lies on the other side than the
        teacher's best action, for the far goal (as before 2026-12-28), for the way alone, and for what is written now; the
        share of steps in which it waits (presses against the way and does not move) and what the pictures of the student show of it; the
        share of fallbacks by reason; the share in which the aim is the character's own cell. --keep: all steps, to count again.
    python tools/check_aim.py pairs --out result.json
        Two episodes with the same actions of one character. Mechanism I: the partner sets off at once or 80 steps later; Mechanism II:
        theta A or B. While the teacher observations of that character are equal, the whole CoT must be equal.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import cot_aim  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402

SEEN = threading.local()
NEXT = cot_aim.next_place


def spy(level: int, role: str, obs: Any) -> Any:
    SEEN.obs = [float(v) for v in obs]
    return NEXT(level, role, obs)


def tell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The numbers for one level. rows: the steps of its episodes."""
    c, before = collections.Counter(), {}
    for r in rows:
        level, role, at, obs, action = r["level"], r["role"], r["at"], r["obs"], r["action"]
        side, place, still = cot_aim.SIDE[action], NEXT(level, role, obs), cot_aim.standing(obs)
        here, far = sf.cell_clamped(*at), sf.cell_clamped(*cot_aim.goal_seen(obs))
        against = lambda cell: (cell[0] - here[0]) * side < 0  # noqa: E731
        cell, how = cot_aim.aim_cell(here, action, place, still)
        c.update(steps=1, moves=side != 0, against_far_goal=against(far), against_way=bool(place) and against(sf.cell_clamped(*place)),
                 against_now=against(cell), own_cell_far_goal=far == here, own_cell=cell == here, label_idle=action == 0,
                 label_presses_and_stands=bool(side and still))
        if side and still:
            c["label_presses_and_stands, " + ("wall" if cot_aim.at_wall(level, role, at, action) else "something else")] += 1
        cot = gtd.build_aligned_cot(level, role, at, action, target_pos=place, still=still)
        c.update(verified=gtd.verify_cot_ccg10_alignment(cot, action, gtd.ccg10.ccg10_string(action))[0], go_question="go:?" in cot)
        who = (r["episode"], role)
        old = before.get(who)                              # the student has the pictures of this step and the one before, and what it did there
        if how == "waiting":
            c["waiting"] += 1
            moved = None if old is None or old["t"] != r["t"] - 1 else float(np.hypot(at[0] - old["at"][0], at[1] - old["at"][1]))
            c["waiting, pictures: " + ("no earlier one" if moved is None else "it did not move" if moved < 1 else "it moved by less than 8 px" if moved < 8 else "it moved 8 px or more")] += 1
            if moved is not None and moved < 1:
                c["waiting, pictures: it did not move although it " + ("pressed that way" if cot_aim.SIDE[old["did"]] == side else "did something else")] += 1
        elif how != "way":
            c["fallback"] += 1
            c[f"fallback, {how}" + (f": {cot_aim.why_against(level, role, at, action, obs)}" if how == "against the way" else "")] += 1
        if old is not None and old["how"] == "waiting" and old["t"] == r["t"] - 1 and abs(at[0] - old["at"][0]) >= 8:
            c["waiting, and moved 8 px or more in this step"] += 1
        c["waiting or fallback"] += how != "way"
        before[who] = {"t": r["t"], "at": at, "did": r["did"], "how": how}
    share = {k: round(v / max(1, c["moves" if k.startswith("against") else "waiting" if k.startswith("waiting,") else "steps"]), 4)
             for k, v in sorted(c.items())}
    return {"count": dict(sorted(c.items())), "share": share}


def teachers(a: argparse.Namespace) -> dict[str, Any]:
    cot_aim.next_place = spy
    make = gtd.load_teacher(a.teacher_ckpt, levels=a.levels, allow_partial=True)
    cfg, rows, played = gtd.DataGenConfig(levels=tuple(a.levels), seed=a.seed), [], []

    def job(pool: le.LivePool, page: int, j: tuple[int, int]) -> tuple[list[dict[str, Any]], str]:
        lv, n = j
        rng, got = random.Random(f"{a.seed}/{lv}/{n}"), []
        conflict = gtd.sample_conflict_config(lv, cfg, rng, mechanism=("mech1", "mech2")[n % 2])
        env = pool.open(page, lv, br.level_seed(lv), conflict=conflict)
        fn, header = make(env, conflict)

        def teacher(role: str, rec: Any, q: Any, t: int) -> Any:
            out = fn(role, rec, q, t)
            got.append({"level": lv, "episode": n, "role": role, "t": t, "at": mv._char_pos(rec, role), "obs": SEEN.obs,
                        "action": int(np.argmax(out.action_probs)), "mechanisms": rec["mechanisms"], "conflict": conflict})
            return out

        with tempfile.TemporaryDirectory() as tmp:
            r = gtd.collect_episode_from_env(env, teacher, episode=f"L{lv}_{n}", sidecar=se.load_sidecar(lv), frames_dir=Path(tmp),
                                             cfg=replace(cfg, max_steps_per_ep=make.horizon(lv)), seed=gtd.draw_scenario_seed(rng),
                                             conflict=gtd.conflict_meta(conflict), comm_header_fn=header, max_twins_per_ep=0)
        did = {(s["role"], s["t"]): s["exec_ccg10_id"] for s in r["samples"]}
        for g in got:
            g["did"] = did[g["role"], g["t"]]
        return got, r["outcome"]

    def done(j: tuple[int, int], r: tuple[list[dict[str, Any]], str]) -> bool:
        rows.extend(r[0])
        played.append({"level": j[0], "episode": j[1], "outcome": r[1], "steps": len(r[0])})
        print(played[-1], flush=True)
        return False

    with le.LivePool(a.pages) as pool:
        failed = pool.run([(lv, n) for n in range(a.episodes) for lv in a.levels], lambda p, j: job(pool, p, j), done)
    if a.keep:
        a.keep.write_bytes(pickle.dumps(rows))
    return {"failed": int(failed), "teachers": make.manifest,
            "levels": {str(lv): tell([r for r in rows if r["level"] == lv]) for lv in a.levels}, "episodes": played}


def pairs(a: argparse.Namespace) -> dict[str, Any]:
    refs, rows = json.loads(s5.REFS.read_text()), []

    def play(env: Any, i: int, lv: int, wait: bool, conflict: Any, steps: int) -> list[tuple[np.ndarray, str]]:
        env.conflict, role, out = conflict, le.ROLES[i], []
        ref, nodes, horizon = refs[str(lv)]["actions"], br.serialize_dag_nodes(lv), s5.horizon(lv)
        for t in range(min(steps, len(ref))):
            rec = env.get_step_record()
            if rec["mechanisms"]["terminal"]:
                break
            obs = env.teacher_obs(role, t, None, nodes, horizon)
            out.append((np.float32(obs), gtd.build_aligned_cot(lv, role, mv._char_pos(rec, role), ref[t][i], target_pos=NEXT(lv, role, obs),
                                                                    still=cot_aim.standing(obs))))
            act = list(ref[t])
            act[1 - i] = 0 if wait else act[1 - i]
            env.step(*act)
        return out

    def row(kind: str, lv: int, ego: str, x: list, y: list) -> dict[str, Any]:
        m = min(len(x), len(y))
        same = next((t for t in range(m) if not np.array_equal(x[t][0], y[t][0])), m)
        return {"kind": kind, "level": lv, "ego": ego, "same_observation": same, "cot_differs": sum(x[t][1] != y[t][1] for t in range(same)),
                "go_question": sum("go:?" in c for _, c in x + y)}

    def job(pool: le.LivePool, page: int, lv: int) -> list[dict[str, Any]]:
        out = []
        for i, ego in enumerate(le.ROLES):
            other, now = le.ROLES[1 - i], cs.build_conflict_scenario(lv, "mech1", tau_priv=0, seed=1)
            env = pool.open(page, lv, br.level_seed(lv), conflict=now)
            env.save_snapshot("start")
            x = play(env, i, lv, False, now, 80)
            env.load_snapshot("start")
            out.append(row("mech1", lv, ego, x, play(env, i, lv, True, replace(now, delayed_role=other, **{f"private_delay_{other}": 80}), 80)))
            if cs.select_mech2_flip_group(lv):
                xy = [play(pool.open(page, lv, br.level_seed(lv), conflict=c), i, lv, False, c, 400)
                      for c in (cs.build_conflict_scenario(lv, "mech2", theta=th, seed=1) for th in "AB")]
                out.append(row("mech2", lv, ego, *xy))
        return out

    with le.LivePool(a.pages) as pool:
        failed = pool.run(list(cs.TRAIN_LEVELS), lambda p, lv: job(pool, p, lv), lambda lv, r: rows.extend(r) or False)
    return {"failed": int(failed), **{k: {"pairs": len(r), "steps": sum(x["same_observation"] for x in r), "pairs_differ": sum(x["cot_differs"] > 0 for x in r),
                                          "steps_differ": sum(x["cot_differs"] for x in r), "go_question": sum(x["go_question"] for x in r)}
                                      for k in ("mech1", "mech2") for r in [[x for x in rows if x["kind"] == k]]}, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("teachers", "pairs"))
    ap.add_argument("--teacher-ckpt", type=Path, help=gtd.TEACHER_HELP)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--episodes", type=int, default=10, help="per level, Mechanism I and II in turn")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--keep", type=Path, help="write the steps of the episodes to this pickle")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "teachers" and not a.teacher_ckpt:
        ap.error("teachers needs --teacher-ckpt")
    res = {"not_for_training": True, **{"teachers": teachers, "pairs": pairs}[a.what](a)}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["levels"] if a.what == "teachers" else {k: res[k] for k in ("mech1", "mech2")}, indent=1))
    return res["failed"]


if __name__ == "__main__":
    sys.exit(main())
