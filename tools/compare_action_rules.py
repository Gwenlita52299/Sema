"""Which action should a teacher play in the data generation? Three rules on the same episodes. Changes no default, writes no data.

    python tools/compare_action_rules.py --run-dir DIR --levels 1 2 4 --episodes 32 --out result.json

The label is the teacher's best action under every rule; only the played action differs:
  temperature  drawn from all legal actions at the temperature of the teacher's own model selection (as its messages are)
  advantage    what the data generation does now: only actions within 0.25 of the best one, by log-probability where there is no advantage
  floor        as `temperature`, but without actions below FLOOR there (one number for all levels, fixed before the first run)

--episodes is per level, family, mechanism and rule. An episode has the same scenario, places at the start and random seeds under every rule.
Played as the data generation plays (`collect_episode_from_env`), without pictures and twins. `<out>.jsonl` gets every episode as it is
done, and the same command goes on from there. Reported per level, family, mechanism and rule:
  win, death, softlock (a dead end of tools/softlock.py was reached, however it ended), timeout; episodes per win; in how many of the
  same episodes only this rule won, or only `advantage`; played: share of steps with another action than the best one; waiting and
  fallback (cot_aim); cells / tiles: coarse cells per episode, and tiles of 32 px reached by all episodes and by the winning ones;
  labels: NEED and READY said, and the share of them that can be labels.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import softlock as sl  # noqa: E402

RULES = ("temperature", "advantage", "floor")
FLOOR = 0.05
MECHANISMS = ("mech1", "mech2")
SEED0 = 7_000_000                                          # diagnosis only: apart from selection (1_300_000_000) and the final test (1_500_000_000)
PLAYING = threading.local()                                # .rule and .temperature of the episode that this thread plays
NOW = gtd.select_safe_action


def allowed(rule: str, probs: Sequence[float], temperature: float) -> list[float]:
    """The probabilities that `temperature` and `floor` draw from. An action the page or the mask rules out has probability 0."""
    best = max(range(len(probs)), key=lambda i: probs[i])
    if temperature <= 0:
        return [float(i == best) for i in range(len(probs))]
    w = [(p / probs[best]) ** (1 / temperature) for p in probs]
    p = [x / sum(w) for x in w]
    if rule == "floor":
        p = [x if x >= FLOOR or i == best else 0.0 for i, x in enumerate(p)]
    return [x / sum(p) for x in p]


def select(probs: Sequence[float], advantages: Any = None, **kw: Any) -> tuple[int, int, list[int]]:
    """In place of `gen_teacher_data.select_safe_action`: another played action, the same label."""
    played, best, safe = NOW(probs, advantages, **kw)
    if getattr(PLAYING, "rule", "advantage") == "advantage":
        return played, best, safe
    p = allowed(PLAYING.rule, probs, PLAYING.temperature)
    return kw["rng"].choices(range(len(p)), p)[0], best, [i for i, x in enumerate(p) if x > 0]


def episode_seed(level: int, mechanism: str, n: int, seed: int) -> int:
    """The same for every family and rule. Never drawn: a number below 2**31 could lie among the seeds of the selection or of the test."""
    assert 0 <= n < 1000 and 0 <= seed < 10
    return SEED0 + 100_000 * seed + 2000 * level + 1000 * MECHANISMS.index(mechanism) + n


def play(pool: le.LivePool, page: int, make: Any, level: int, family: str, mechanism: str, rule: str, n: int, seed: int) -> dict[str, Any]:
    cfg = gtd.DataGenConfig(levels=(level,), seed=seed, max_steps_per_ep=make.horizon(level))
    rng, own = random.Random(f"{seed}/{level}/{mechanism}/{n}"), episode_seed(level, mechanism, n, seed)
    conflict = cs.build_conflict_scenario(level, mechanism=mechanism, tau_priv=rng.choice(cfg.tau_priv_choices), theta=rng.choice(cfg.theta_choices),
                                          fog_radius_tiles=cfg.fog_radius_tiles, occlude_partner=True, seed=own)      # as sample_conflict_config
    env = pool.open(page, level, br.level_seed(level), conflict=conflict,
                    jitter_px=tuple(rng.uniform(-cfg.jitter_px, cfg.jitter_px) for _ in range(2)))
    env.capture_dual_frames = lambda role: (b"", b"")
    fn, header = make(env, conflict)
    watch, dead_end, cells, tiles = sl.SoftlockWatch.for_level(level), [], set(), set()

    def teacher(role: str, rec: dict[str, Any], q: Any, t: int) -> Any:
        if role == "fb" and watch.update(t, rec.get("state"), rec["mechanisms"]):
            dead_end.append(t)
        x, y = mv._char_pos(rec, role)
        cells.add((role, *sf.cell_clamped(x, y)))
        tiles.add((role, int(x // 32), int(y // 32)))
        return fn(role, rec, q, t)

    PLAYING.rule, PLAYING.temperature = rule, float(make.policy(level).metadata.get("temperature") or 0.0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = gtd.collect_episode_from_env(env, teacher, episode=f"L{level}_{n}", sidecar=se.load_sidecar(level), frames_dir=Path(tmp),
                                             cfg=replace(cfg), seed=own, conflict=gtd.conflict_meta(conflict),
                                             comm_header_fn=header, max_twins_per_ep=0)
    finally:
        PLAYING.rule = "advantage"
        del env.capture_dual_frames
    s = r["samples"]
    aim = gtd.cot_aim.reasons(s)
    return {"level": level, "family": family, "mechanism": mechanism, "rule": rule, "n": n, "outcome": r["outcome"], "steps": len(s),
            "softlock": bool(dead_end), "other_action": sum(x["exec_ccg10_id"] != x["ccg10_id"] for x in s), "waiting": aim.get("waiting", 0),
            "fallback": aim.get("no way", 0) + aim.get("against the way", 0), "cells": len(cells), "tiles": sorted(tiles),
            **{f"{k} {what}": sum(x["teacher_said"] == k and (what == "said" or bool(x["msg"])) for x in s)
               for k in ("NEED", "READY") for what in ("said", "labelled")}}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return [round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)]


def tell(rows: list[dict[str, Any]], now: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: the episodes of one rule. now: those of `advantage`, which are compared one by one."""
    n, c = len(rows), collections.Counter()
    for r in rows:
        c.update({k: v for k, v in r.items() if isinstance(v, (int, bool)) and k not in ("level", "n")})
    key = lambda r: (r["level"], r["family"], r["mechanism"], r["n"])  # noqa: E731
    won = {key(r): r["outcome"] == "success" for r in rows}
    ref = {key(r): r["outcome"] == "success" for r in now}
    wins, both = sum(won.values()), won.keys() & ref.keys()
    # tiles only make sense within one level; over several levels they are added up
    reach = lambda rs: len({(r["level"], *t) for r in rs for t in map(tuple, r["tiles"])})  # noqa: E731
    share = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"episodes": n, "win": share(wins, n), "win_95": wilson(wins, n), "death": share(sum(r["outcome"] == "death" for r in rows), n),
            "timeout": share(sum(r["outcome"] == "timeout" for r in rows), n), "softlock": share(c["softlock"], n),
            "episodes_per_win": round(n / wins, 2) if wins else None,
            "only_this_rule_won": sum(won[k] and not ref[k] for k in both), "only_advantage_won": sum(ref[k] and not won[k] for k in both),
            "played_other_than_best": share(c["other_action"], c["steps"]), "waiting": share(c["waiting"], c["steps"]),
            "fallback": share(c["fallback"], c["steps"]), "cells_per_episode": round(c["cells"] / n, 2), "tiles_all": reach(rows),
            "tiles_of_wins": reach([r for r in rows if r["outcome"] == "success"]),
            **{f"{k}_said": c[f"{k} said"] for k in ("NEED", "READY")},
            **{f"{k}_can_be_label": share(c[f"{k} labelled"], c[f"{k} said"]) for k in ("NEED", "READY")}}


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def three(rs: list[dict[str, Any]]) -> dict[str, Any]:
        by = {rule: [r for r in rs if r["rule"] == rule] for rule in RULES}
        return {rule: tell(got, by["advantage"]) for rule, got in by.items() if got}

    groups = sorted({(r["level"], r["family"], r["mechanism"]) for r in rows})
    return {"all": three(rows), **{f"L{lv} {fam} {m}": three([r for r in rows if (r["level"], r["family"], r["mechanism"]) == (lv, fam, m)])
                                   for lv, fam, m in groups}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="Stage 0.5 run with <family>/level_NN.pt")
    ap.add_argument("--families", nargs="+", default=list(gtd.COMM_FAMILIES), choices=gtd.COMM_FAMILIES)
    ap.add_argument("--levels", type=int, nargs="+", help="both mechanisms, as far as the level has the second")
    ap.add_argument("--mechanisms", nargs="+", default=list(MECHANISMS), choices=MECHANISMS)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    levels = [gtd.assert_train_level(lv) for lv in a.levels or ap.error("--levels")]
    makes = {(f, lv): gtd.load_teacher(a.run_dir / f / f"level_{lv:02d}.pt", levels=[lv]) for f in a.families for lv in levels}
    head = {"not_for_training": True, "floor": FLOOR, "seed": a.seed,
            "teachers": {f"{f} L{lv}": next(iter(m.manifest.values())) for (f, lv), m in makes.items()}}
    log = a.out.with_suffix(".jsonl")
    lines = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    if lines and any(lines[0]["head"].get(k) != head[k] for k in ("floor", "seed")):
        raise SystemExit(f"{log} is from other settings")
    old = lines[0]["head"]["teachers"] if lines else {}
    if any(old[k]["sha256"] != t["sha256"] for k, t in head["teachers"].items() if k in old):
        raise SystemExit(f"{log} is from other weights")
    rows, t0 = lines[1:], time.time()
    name = lambda r: (r["level"], r["family"], r["mechanism"], r["rule"], r["n"])  # noqa: E731
    seen = {name(r) for r in rows}
    jobs = [j for n in range(a.episodes) for lv in levels for m in a.mechanisms if m == "mech1" or cs.select_mech2_flip_group(lv)
            for f in a.families for rule in RULES if (j := (lv, f, m, rule, n)) not in seen]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        if not lines:
            fh.write(json.dumps({"head": head}) + "\n")

        def done(j: tuple, r: dict[str, Any]) -> bool:
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"[{time.time() - t0:5.0f}s] {len(rows)} {j} {r['outcome']} {r['steps'] // 2} steps", flush=True)
            return False

        gtd.select_safe_action = select
        try:
            with le.LivePool(a.pages) as pool:
                failed = pool.run(jobs, lambda i, j: play(pool, i, makes[j[1], j[0]], *j, a.seed), done) if jobs else 0
        finally:
            gtd.select_safe_action = NOW
    res = {**head, "failed": int(failed), "groups": report(rows)}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["groups"]["all"], indent=1))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
