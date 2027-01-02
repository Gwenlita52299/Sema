"""SEMA v3.1 Stage 0.5: publication-grade benchmark & Delta J_oracle table (docs/ARCHITECTURE_V3.md §4.1, §7).

  .venv/bin/python tools/stage05_bench.py --teachers checkpoints/stage05_v3 --out experiments/stage05 [--jobs 4]

Guarantees:
  - Paired held-out evaluation seeds (`TEST_SEED0`, >= 32 matched pairs/level for Mech I `(0, 80)` and
    Mech II `(A, B)`), identical episodes across all 4 families.
  - Strict `protocol = "strict-v3.3"` enforcement, exact zero-delivery `cut = True` counterfactual, and zero-orphan
    message audit (`orphan_rate == 0.0`).
  - Acceptance on Mechanism II alone, on the levels frozen beforehand (`real_conflict_result`). Mechanism I has no threshold since
    2026-12-31: its numbers stay in the tables as a description and enter no result.
  - Dual Mech I reporting:
      * Primary: Active-Budget Win Rate `J_mech1 = I[win & (T - tau) <= B_L]` with frozen `B_L = ceil(T_nom + 25)`
      * Secondary (transparent): raw fixed-`H_L` win rate, mean excess wait steps `E[(T - tau) - T_nom]`, and
        Forest Temple continuous speed score `J_speed`.
  - Tiered transparent reporting:
      * Structural Conflict Subsets (16 Mech I `pusher`/`pulley` levels; 19 Mech II fog-separated levels > 192px)
      * Latch-only Mech I (4 levels) & No-fog-group Mech II (L5) reported explicitly
      * All 20 Cooperative Levels
      * 4 Silent Control Levels (3, 6, 12, 26)
  - Verifies equal training budgets/seeds across all 4 families and computes paired hierarchical bootstrap 95% CIs.
  - Outputs both `oracle_delta.json` and `oracle_delta.md`.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import seed_rounds as sr  # noqa: E402
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

# The final test seeds, used once, after all weights are fixed. 2_000_000 was looked at in three pilots. Already used elsewhere:
# [0, 1M) training scenarios, 1M screening, 1.01M confirmation, 1.6M stage05_solvable, 2M pilots and history, 3M B_L design,
# 4M/5M/8.3M solvability witnesses, [1, 2**30) action sampling in training. This is above all of them and below 2**31 (JS int32).
# 1_500_000_000 was played on 2027-01-02, result FAIL, and is spent (seed_rounds.py). This is the second test, of the same rules and thresholds.
TEST_SEED0 = sr.TEST2
TEST_PAIRS = 128                                           # of the final test: pairs per level and mechanism, and games without interference
TEST_APPROVAL = s5.ROOT / "experiments" / "stage05" / "final_test2_approved.json"   # {"seed0", "pairs", "approved"}: written when the user says so
OPENED = s5.ROOT / "experiments" / "stage05" / "test2_seeds_opened.json"
FINAL_TAG = "_2"                                           # of the files of this test: episodes_2.json, oracle_delta_2.json/.md; those without it are the first one
DEV_SEED0 = 1_020_000                                      # --dev: trial runs on selection seeds, never reported as a result
N_EPISODES: dict[str, int] = {"none": 32, "mech1": 64, "mech2": 64}   # 32 matched pairs for mech1 & mech2
MECHS = tuple(N_EPISODES)
CORE = tuple(range(1, 9))
NO_COMM = tuple(f for f in s5.FAMILIES if f not in s5.COMM)


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / max(1, n), 1 + z * z / max(1, n)
    h = z * np.sqrt(p * (1 - p) / max(1, n) + z * z / (4 * max(1, n) * max(1, n)))
    return float((p + z * z / (2 * max(1, n)) - h) / d), float((p + z * z / (2 * max(1, n)) + h) / d)


def audit_messages(messages: list[Any]) -> dict[str, Any]:
    """Verify strict `#n` grounding on a single episode's message log (`[step, sender, cid, group, taskId]`).

    Returns `{"total_msgs": int, "orphan_msgs": int, "orphan_rate": float}`.
    """
    res = to.audit_messages_orphan_rate(messages)
    return {"total_msgs": int(res["total"]), "orphan_msgs": int(res["orphans"]), "orphan_rate": float(res["orphan_rate"])}


def audit_episode_list(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    total, orphans = 0, 0
    for ep in episodes:
        a = audit_messages(ep.get("messages") or [])
        total += a["total_msgs"]
        orphans += a["orphan_msgs"]
    return {"total_msgs": total, "orphan_msgs": orphans, "orphan_rate": float(orphans / total) if total else 0.0}


def _load_frozen_budget(level: int, teachers: Path, design_dir: Path | None = None) -> tuple[int, float]:
    """Load frozen `(active_budget, t_nom_view)` from design JSON or checkpoint metadata (fallback: ref + 25).

    Reads family `.pt` checkpoint metadata BEFORE `.json` sidecars so calibrated `t_nom_view + 25` values
    from trained checkpoints are never shadowed by stale uncalibrated `.json` files, and asserts that all
    present families share the identical frozen `active_budget`.
    """
    if design_dir is not None:
        dp_file = design_dir / f"level_{level:02d}.json"
        if dp_file.exists():
            d = json.loads(dp_file.read_text())
            if "active_budget" in d:
                return int(d["active_budget"]), float(d.get("t_nom_view", d.get("t_nom", s5.default_active_budget(level)[1])))

    # 1. Prefer calibrated `.pt` checkpoint metadata across the 4 families (verifying consistency) and `view`.
    fam_budgets: dict[str, tuple[int, float]] = {}
    for fam in (*s5.FAMILIES, s5.VIEW):
        pt = teachers / fam / f"level_{level:02d}.pt"
        if not pt.exists():
            continue
        pol = tt.TeacherPolicy.from_checkpoint(pt, device="cpu")
        if "active_budget" in pol.metadata:
            b = int(pol.metadata["active_budget"])
            tn = float(pol.metadata.get("t_nom_view", pol.metadata.get("t_nom", s5.default_active_budget(level)[1])))
            fam_budgets[fam] = (b, tn)
    four = {f: fam_budgets[f] for f in s5.FAMILIES if f in fam_budgets}
    if four:
        vals = {b for b, _ in four.values()}
        if len(vals) > 1:
            raise ValueError(f"Level {level}: inconsistent active_budget across family checkpoints: {four}")
        return next(iter(four.values()))
    if s5.VIEW in fam_budgets:
        return fam_budgets[s5.VIEW]

    # 2. Fallback to `.json` metadata if no `.pt` carried `active_budget`.
    for fam in (*s5.FAMILIES, s5.VIEW):
        jp = teachers / fam / f"level_{level:02d}.json"
        if jp.exists():
            d = json.loads(jp.read_text())
            if "active_budget" in d:
                return int(d["active_budget"]), float(d.get("t_nom_view", d.get("t_nom", s5.default_active_budget(level)[1])))
    return s5.default_active_budget(level)


async def run_level(
    level: int,
    teachers: Path,
    *,
    n_episodes: dict[str, int] | None = None,
    design_dir: Path | None = None,
    seed0: int = TEST_SEED0,
) -> dict[str, Any]:
    cs.assert_not_holdout(level)
    counts = dict(N_EPISODES if n_episodes is None else n_episodes)
    active_budget, t_nom = _load_frozen_budget(level, teachers, design_dir)
    env = s5.LevelEnv(level, points=1)
    out: dict[str, Any] = {
        "level": level,
        "seed0": int(seed0),
        "horizon": s5.horizon(level),
        "active_budget": int(active_budget),
        "t_nom": float(t_nom),
        "mech1_structural": s5.is_mech1_temporal_conflict(level),
        "mech2_flip_groups": list(s5.select_mech2_flip_group(level)),
        "mech2_structural": s5.is_mech2_spatial_conflict(level),
        "families": {},
    }
    async with env:
        for fam in s5.FAMILIES:
            path = teachers / fam / f"level_{level:02d}.pt"
            if not path.exists():
                continue
            pol = tt.TeacherPolicy.from_checkpoint(path, device="cpu")
            s5.require_current(pol.metadata, fam, level)
            comm = fam in s5.COMM
            temp = float(pol.metadata.get("temperature", 0.0))
            sel = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {"best": 0.0, "history": []}
            steps_trained = int(sel["history"][-1]["steps"]) if sel.get("history") else int(pol.metadata.get("steps", 0))
            eps = await s5.evaluate(
                env,
                pol.actor,
                comm,
                counts,
                seed0,
                temp,
                protocol=s5.PROTOCOL_STRICT if comm else None,
                cut=False,
                active_budget=active_budget,
                t_nom=t_nom,
            )
            orphan_by_mech = {m: audit_episode_list(eps[m]) for m in counts}
            out["families"][fam] = {
                "selection": float(sel.get("best", 0.0)),
                "selection_win": sel.get("selection_win", pol.metadata.get("selection_win", pol.metadata.get("win"))),
                "steps": steps_trained,
                "grad_steps": sel.get("grad_steps"),
                "selection_rule": pol.metadata.get("selection_rule"),
                **{k: pol.metadata.get(k) for k in TRAINING_OPTIONS},
                "selected_steps": int(pol.metadata.get("steps", 0)),
                "max_steps": int(sel.get("max_steps", pol.metadata.get("max_steps", 0))),
                "seed": int(sel.get("seed", pol.metadata.get("seed", 0))),
                "protocol": pol.metadata.get("protocol", s5.PROTOCOL_STRICT if comm else None),
                "active_budget": int(pol.metadata.get("active_budget", active_budget)),
                "t_nom_view": float(pol.metadata.get("t_nom_view", pol.metadata.get("t_nom", t_nom))),
                "temperature": temp,
                "orphans": orphan_by_mech,
                "episodes": eps,
            }
            if comm:
                cut_eps = await s5.evaluate(
                    env,
                    pol.actor,
                    True,
                    counts,
                    seed0,
                    temp,
                    protocol=s5.PROTOCOL_STRICT,
                    cut=True,
                    active_budget=active_budget,
                    t_nom=t_nom,
                )
                out["families"][fam + " cut"] = {"episodes": cut_eps}
    return out


def episode_metric(level: dict[str, Any], family: str, mech: str, key: str = "primary") -> np.ndarray:
    """Extract per-episode metric array for `(family, mech)`.

    `key == "primary"`: `active_win` for `mech1` (`win & (T - tau) <= B_L`), `win` for `none`/`mech2`.
    `key == "raw"`: raw fixed-horizon `win`.
    `key == "speed"`: Forest Temple continuous speed score `J_speed`.
    """
    eps = level["families"][family]["episodes"][mech]
    if key == "raw":
        return np.array([bool(e["win"]) for e in eps], dtype=float)
    if key == "speed":
        if all("speed" in e for e in eps):
            return np.array([float(e["speed"]) for e in eps], dtype=float)
        t_nom = float(level.get("t_nom", s5.default_active_budget(level["level"])[1]))
        H = int(level.get("horizon", s5.horizon(level["level"])))
        return np.array([
            s5.forest_temple_speed_score(e.get("outcome", "success" if e["win"] else "timeout"),
                                         int(e["steps"]), int(e.get("tau", max(e.get("tau_fb", 0), e.get("tau_wg", 0)))),
                                         t_nom, H)
            for e in eps
        ], dtype=float)
    if mech == "mech1":
        budget = int(level.get("active_budget", s5.default_active_budget(level["level"])[0]))
        vals = []
        for e in eps:
            if "active_win" in e:
                vals.append(bool(e["active_win"]))
            else:
                tau = int(e.get("tau", max(e.get("tau_fb", 0), e.get("tau_wg", 0))))
                vals.append(bool(e["win"]) and (int(e["steps"]) - tau) <= budget)
        return np.array(vals, dtype=float)
    return np.array([bool(e["win"]) for e in eps], dtype=float)


def wins(level: dict[str, Any], family: str, mech: str) -> np.ndarray:
    return episode_metric(level, family, mech, key="primary")


def mean_excess_wait(level: dict[str, Any], family: str, mech: str) -> float | None:
    eps = level["families"][family]["episodes"][mech]
    t_nom = float(level.get("t_nom", s5.default_active_budget(level["level"])[1]))
    vals = []
    for e in eps:
        if not e.get("win"):
            continue
        if e.get("excess_wait") is not None:
            vals.append(float(e["excess_wait"]))
        else:
            tau = int(e.get("tau", max(e.get("tau_fb", 0), e.get("tau_wg", 0))))
            vals.append(float(int(e["steps"]) - tau) - t_nom)
    return float(np.mean(vals)) if vals else None


def selection_key(fam_rec: dict[str, Any], level: int | None = None, nominal_floor: float = s5.NOMINAL_FLOOR) -> tuple[int, float]:
    """The rule of model selection (`s5.family_selection_score`) for the choice between the two families of a side."""
    sel_win = fam_rec.get("selection_win")
    sc = (s5.family_selection_score(sel_win, level, nominal_floor=nominal_floor)
          if isinstance(sel_win, dict) and "none" in sel_win else float(fam_rec.get("selection", 0.0)))
    return (1, sc - 1.0) if sc >= 1.0 else (0, sc)


def better(level: dict[str, Any], of: tuple[str, ...], nominal_floor: float = s5.NOMINAL_FLOOR) -> str:
    """The stronger family of a side, from selection seeds only; a tie goes to the first of `of` present."""
    present = [f for f in of if f in level["families"]]
    return max(present, key=lambda f: selection_key(level["families"][f], level.get("level"), nominal_floor=nominal_floor))


def bootstrap(diffs: list[np.ndarray], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng, out = np.random.default_rng(seed), []
    n_lv = len(diffs)
    for _ in range(n):
        idx = rng.integers(0, n_lv, n_lv)
        out.append(float(np.mean([rng.choice(diffs[i], len(diffs[i])).mean() for i in idx])))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return (float(lo), float(hi))


TRAINING_OPTIONS = ("mix", "distill", "b_practice", "backplay")      # of a run, in the metadata of its weights


def verify_family_fairness(levels: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify equal training budgets, seeds, active budgets, and protocol across all 4 families."""
    issues: list[str] = []
    for L in levels:
        lv = L["level"]
        fams = {f: L["families"][f] for f in s5.FAMILIES if f in L["families"]}
        if len(fams) < len(s5.FAMILIES):
            issues.append(f"L{lv}: missing families {sorted(set(s5.FAMILIES) - set(fams))}")
            continue
        seeds = {f: fams[f].get("seed") for f in fams if fams[f].get("seed") is not None}
        if len(set(seeds.values())) > 1:
            issues.append(f"L{lv}: unequal training seeds {seeds}")
        budgets = {f: fams[f].get("max_steps") for f in fams if fams[f].get("max_steps")}
        if len(set(budgets.values())) > 1:
            issues.append(f"L{lv}: unequal max_steps budgets {budgets}")
        done = [int(fams[f].get("steps") or 0) for f in fams]
        if max(done) > 1.05 * min(done):
            issues.append(f"L{lv}: unequal trained steps {dict(zip(fams, done))}")
        rules = {fams[f].get("selection_rule") for f in fams}
        if len(rules) > 1:
            issues.append(f"L{lv}: unequal selection rules {rules}")
        for key in TRAINING_OPTIONS:
            got = {f: fams[f].get(key) for f in fams}
            if any(v != got[s5.FAMILIES[0]] for v in got.values()):
                issues.append(f"L{lv}: unequal {key} {got}")
        act_b = {f: fams[f].get("active_budget") for f in fams if fams[f].get("active_budget")}
        if len(set(act_b.values())) > 1:
            issues.append(f"L{lv}: unequal active_budget {act_b}")
        tn_v = {f: fams[f].get("t_nom_view") for f in fams if fams[f].get("t_nom_view") is not None}
        if len(set(tn_v.values())) > 1:
            issues.append(f"L{lv}: unequal t_nom_view {tn_v}")
        for cf in s5.COMM:
            proto = fams[cf].get("protocol")
            if proto is not None and proto != s5.PROTOCOL_STRICT:
                issues.append(f"L{lv}: {cf} protocol={proto!r} != {s5.PROTOCOL_STRICT!r}")
    # Not a condition: PPO stops the passes over a batch at KL > 0.03, one rule for all, so the counts are measured, not set
    grads = {f: sum(((L["families"].get(f) or {}).get("grad_steps") or {}).get("ppo", 0) for L in levels) for f in s5.FAMILIES}
    return {"fair": len(issues) == 0, "issues": issues, "ppo_grad_steps": grads}


def check_trained_alike(teachers: Path, levels: list[int]) -> None:
    """The four families of every level with the same options, read from the weights. Before seeds that are played once are opened."""
    for lv in levels:
        got = {f: s5.tt.TeacherPolicy.from_checkpoint(teachers / f / f"level_{lv:02d}.pt", device="cpu").metadata for f in s5.FAMILIES}
        for key in (*TRAINING_OPTIONS, "seed", "max_steps"):
            if any(m.get(key) != got[s5.FAMILIES[0]].get(key) for m in got.values()):
                raise RuntimeError(f"level {lv}: the families were trained with unequal {key}: { {f: m.get(key) for f, m in got.items()} }")


def open_once(record: Path, same: dict[str, Any], resume: bool = False, root: Path = s5.ROOT) -> dict[str, Any]:
    """Write down that seeds which are played once are opened, before the first game.

    With a record there, only a run that was cut short may go on (`resume`): same commit (nothing but the record itself
    differs from it) and everything in `same` as before. Games are seeded, so such a run repeats the same games.
    """
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()

    rel, now = str(record.resolve().relative_to(root.resolve())), datetime.now(timezone.utc).isoformat(timespec="seconds")
    if record.exists():
        d = json.loads(record.read_text())
        if not resume:
            raise RuntimeError(f"they were opened at {d['opened']} ({rel}); --resume continues a run that was cut short")
        if d.get("played"):
            raise RuntimeError("all games are played; --report makes the report from them")
        if d.get("finished"):
            raise RuntimeError(f"the run opened at {d['opened']} is finished")
        other = [k for k, v in same.items() if d.get(k) != v]
        if other or git("diff", "--name-only", d["commit"], "--", ".", f":(exclude){rel}"):
            raise RuntimeError(f"code or {', '.join(same)} differ from commit {d['commit']}, with which they were opened")
        d["resumed"].append(now)
    else:
        if resume:
            raise RuntimeError("nothing to resume")
        if git("log", "--oneline", "--", rel):
            raise RuntimeError(f"{rel} was committed before and is gone")
        if git("status", "--porcelain"):
            raise RuntimeError("the repository has uncommitted changes")
        d = {"opened": now, "commit": git("rev-parse", "HEAD"), **same, "resumed": [], "finished": None}
    record.write_text(json.dumps(d, indent=1) + "\n")
    return d


def write_whole(path: Path, text: str) -> str:
    """Write the file at once or not at all; its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)
    return hashlib.sha256(text.encode()).hexdigest()


def check_test_approved(path: Path = TEST_APPROVAL, root: Path = s5.ROOT) -> None:
    """The final test needs a go-ahead of its own, in a committed file; that of the choice of levels does not count."""
    import stage05_conflict_set as cset  # it imports this module
    if not path.exists():
        raise RuntimeError(f"locked: no {path.name}, the final test has not been approved")
    cset.committed(path, root)
    d = json.loads(path.read_text())
    if (d.get("seed0"), d.get("pairs")) != (TEST_SEED0, TEST_PAIRS) or not d.get("approved"):
        raise RuntimeError(f"locked: {path.name} is not an approval of {TEST_PAIRS} pairs from {TEST_SEED0}")


def games_played(conflict_set: Path, episodes: Path, record: Path = OPENED, root: Path = s5.ROOT) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The record of the final test and its games, for a report made anew. Raises unless they are the games that were played, on this frozen
    set. The code may have changed since: which commit made the report is added to the record."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    d, text = json.loads(record.read_text()), episodes.read_text()
    if not d.get("played"):
        raise RuntimeError("the games are not all played; --resume continues a run that was cut short")
    if hashlib.sha256(text.encode()).hexdigest() != d["episodes_sha256"]:
        raise RuntimeError(f"{episodes.name} does not hold the games that were played")
    if set_hashes(conflict_set) != {k: d[k] for k in ("conflict_set_sha256", "channel_sha256")}:
        raise RuntimeError("the frozen set is not the one the seeds were opened with")
    if git("status", "--porcelain", "--untracked-files=no", "--", "tools", "configs"):
        raise RuntimeError("the code has uncommitted changes")
    d.setdefault("reports", []).append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD")})
    return d, json.loads(text)


def set_hashes(conflict_set: Path) -> dict[str, str]:
    channel = conflict_set.with_name(conflict_set.stem + "_channel.json")
    return {"conflict_set_sha256": hashlib.sha256(conflict_set.read_bytes()).hexdigest(), "channel_sha256": hashlib.sha256(channel.read_bytes()).hexdigest()}


def open_test_seeds(conflict_set: Path, resume: bool = False, record: Path = OPENED, root: Path = s5.ROOT) -> dict[str, Any]:
    """Open the final test seeds, once. The frozen set names the weights, so the same set means the same weights; the families that stand for the channel are in the file next to it."""
    same = {**set_hashes(conflict_set), "seed0": TEST_SEED0, "pairs": TEST_PAIRS}
    return open_once(record, same, resume, root)


NO_COMM_FLOOR = 0.5              # a family without a channel is taken to win half the games of a pair, whatever it really wins
DELTA_MIN = 0.25


def level_gain(comm: np.ndarray, no_comm: np.ndarray, floor: float) -> float:
    """What the channel gives on one level, from the wins per pair: the baseline is never below `floor`."""
    return float(comm.mean() - max(no_comm.mean(), floor))


def bootstrap_gain(pairs: list[tuple[np.ndarray, np.ndarray]], floor: float, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean `level_gain`: levels are drawn first, then the seed pairs within a level, the same for both families."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        gains = []
        for i in rng.integers(0, len(pairs), len(pairs)):
            c, b = pairs[i]
            k = rng.integers(0, len(c), len(c))
            gains.append(level_gain(c[k], b[k], floor))
        out.append(np.mean(gains))
    return tuple(float(x) for x in np.percentile(out, [2.5, 97.5]))


QUALIFIED = 0.9                  # of the undisturbed games; a teacher below is not used to produce data (retrain_v33/PLAN.md §4)


def unfit_teachers(level: dict[str, Any]) -> dict[str, float]:
    """The families whose teacher of this level wins less than QUALIFIED of the undisturbed games, with their win rates."""
    wins = {f: float(np.mean([e["win"] for e in x["episodes"]["none"]])) for f, x in level["families"].items()
            if f in s5.FAMILIES and x["episodes"].get("none")}     # not the replays with the messages cut
    return {f: w for f, w in wins.items() if w < QUALIFIED}


def real_conflict_result(levels: list[dict[str, Any]], conflict_set: dict[str, Any], mech: str = "mech2") -> dict[str, Any]:
    """Acceptance on the levels frozen in conflict_set.json, with the two families fixed there (tools/stage05_conflict_set.py).

    Per level: stronger family with a channel - max(stronger family without one, 50%). PASS needs at least `min_levels` levels, a mean of 25
    points or more and a paired hierarchical bootstrap interval above 0. Too few levels is INSUFFICIENT_SCENARIOS, never a pass. No level
    is taken out for its result. `plain` is the computation used before 2026-12-31, without the floor: reported next to it, decides nothing.
    `qualified` is the same over the levels on which both judged teachers win at least 90% of the undisturbed games; it decides nothing either.
    """
    by_id = {int(L["level"]): L for L in levels}
    ids = [int(lv) for lv in conflict_set["chosen"][mech]]
    out: dict[str, Any] = {"levels": ids, "min_levels": conflict_set["min_levels"], "floor": NO_COMM_FLOOR, "per_level": {}}
    pairs, fit = [], {}
    for lv in ids:
        orc = conflict_set["channel_family"][mech][str(lv)]["family"]
        nc = conflict_set["levels"][mech][str(lv)]["strong_no_comm"]
        c, b = (episode_metric(by_id[lv], f, mech).reshape(-1, 2).mean(axis=1) for f in (orc, nc))
        pairs.append((c, b))
        fit[lv] = not {orc, nc} & set(unfit_teachers(by_id[lv]))
        out["per_level"][lv] = {"qualified": fit[lv], "oracle": orc, "strong_no_comm": nc, "comm_wins": float(c.mean()), "no_comm_wins": float(b.mean()),
                                "delta": level_gain(c, b, NO_COMM_FLOOR), "plain_delta": level_gain(c, b, 0.0)}
    enough = len(ids) >= int(conflict_set["min_levels"])
    some = [p for lv, p in zip(ids, pairs) if fit[lv]]
    out["qualified"] = {"levels": [lv for lv in ids if fit[lv]], **({"delta": float(np.mean([level_gain(c, b, NO_COMM_FLOOR) for c, b in some])),
                                                                     "ci95": list(bootstrap_gain(some, NO_COMM_FLOOR))} if some else {})}
    verdict = lambda d, ci: "INSUFFICIENT_SCENARIOS" if not enough else "PASS" if d >= DELTA_MIN and ci[0] > 0.0 else "FAIL"  # noqa: E731
    if ids:
        for key, floor in (("", NO_COMM_FLOOR), ("plain", 0.0)):
            d, ci = float(np.mean([level_gain(c, b, floor) for c, b in pairs])), list(bootstrap_gain(pairs, floor))
            out.update({"plain": {"delta": d, "ci95": ci, "result": verdict(d, ci)}} if key else {"delta": d, "ci95": ci, "result": verdict(d, ci)})
    else:
        out["result"] = "INSUFFICIENT_SCENARIOS"
    return out


def branch_steps(level: dict[str, Any], family: str) -> dict[str, float | None]:
    """Mean length of the games won on theta = A and theta = B, and what B takes longer on pairs won on both."""
    eps = level["families"][family]["episodes"]["mech2"]
    a, b = eps[::2], eps[1::2]
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"A": mean([e["steps"] for e in a if e["win"]]), "B": mean([e["steps"] for e in b if e["win"]]),
            "B_minus_A": mean([y["steps"] - x["steps"] for x, y in zip(a, b) if x["win"] and y["win"]])}


def summarise(
    levels: list[dict[str, Any]], solved_at: float = 0.9, *, paired: bool = True, conflict_set: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ids = [int(level["level"]) for level in levels]
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(dp.TRAIN_LEVELS):
        raise ValueError("expected unique training levels (holdout levels strictly forbidden)")
    complete = set(ids) == set(dp.TRAIN_LEVELS)

    rows: list[dict[str, Any]] = []
    total_msgs_all, total_orphans_all = 0, 0
    for L in levels:
        lv = int(L["level"])
        nc, orc = better(L, NO_COMM), better(L, s5.COMM)
        is_ctrl = cs.is_independent_control(lv)
        m1_struct = bool(L.get("mech1_structural", s5.is_mech1_temporal_conflict(lv)))
        m2_struct = bool(L.get("mech2_structural", s5.is_mech2_spatial_conflict(lv)))
        row: dict[str, Any] = {
            "level": lv,
            "control": is_ctrl,
            "mech1_structural": m1_struct,
            "mech2_structural": m2_struct,
            "active_budget": int(L.get("active_budget", s5.default_active_budget(lv)[0])),
            "t_nom": float(L.get("t_nom", s5.default_active_budget(lv)[1])),
            "strong_no_comm": nc,
            "oracle": orc,
        }
        row["budget_too_short"] = m1_struct and s5.budget_too_short(row["active_budget"], row["t_nom"])      # 时限不足
        for m in MECHS:
            # Fixed per mechanism beforehand on seeds of their own, where there is a frozen set; else the model selection's choice
            frozen = (conflict_set or {}).get("levels", {}).get(m, {}).get(str(lv))
            nc = frozen["strong_no_comm"] if frozen else row["strong_no_comm"]
            orc = conflict_set["channel_family"][m][str(lv)]["family"] if frozen else row["oracle"]
            j = {f: float(wins(L, f, m).mean()) for f in s5.FAMILIES if f in L["families"]}
            cut_j = float(wins(L, orc + " cut", m).mean()) if (orc + " cut") in L["families"] else 0.0
            orc_eps = L["families"][orc]["episodes"][m]
            audit = audit_episode_list(orc_eps)
            total_msgs_all += audit["total_msgs"]
            total_orphans_all += audit["orphan_msgs"]
            entry: dict[str, Any] = {
                **j,
                "oracle_family": orc,
                "strong_family": nc,
                "best_oracle": j[orc],
                "cut": cut_j,
                "strong": j[nc],
                "delta": j[orc] - j[nc],
                # Sensitivity only: against the no-comm family that is better on this very scenario, whatever was selected
                "delta_vs_best_no_comm": j[orc] - max(j[f] for f in NO_COMM if f in j),
                "repeat_rate": s5.message_stats(orc_eps)["repeat_rate"],
                "msgs": float(np.mean([e.get("msgs", len(e.get("messages") or [])) for e in orc_eps])),
                "orphan_msgs": audit["orphan_msgs"],
                "orphan_rate": audit["orphan_rate"],
            }
            if m == "mech1":
                raw_o = float(episode_metric(L, orc, m, "raw").mean())
                raw_nc = float(episode_metric(L, nc, m, "raw").mean())
                raw_cut = float(episode_metric(L, orc + " cut", m, "raw").mean()) if (orc + " cut") in L["families"] else 0.0
                spd_o = float(episode_metric(L, orc, m, "speed").mean())
                spd_nc = float(episode_metric(L, nc, m, "speed").mean())
                entry.update({
                    "raw_oracle": raw_o,
                    "raw_strong": raw_nc,
                    "raw_cut": raw_cut,
                    "raw_delta": raw_o - raw_nc,
                    "excess_wait_oracle": mean_excess_wait(L, orc, m),
                    "excess_wait_strong": mean_excess_wait(L, nc, m),
                    "speed_oracle": spd_o,
                    "speed_strong": spd_nc,
                    "speed_delta": spd_o - spd_nc,
                })
            if m == "mech2":
                entry["steps_won"] = {"oracle": branch_steps(L, orc), "strong_no_comm": branch_steps(L, nc)}
            row[m] = entry
        rows.append(row)

    def _agg(m: str, sel: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        d = [wins(L, r[m]["oracle_family"], m) - wins(L, r[m]["strong_family"], m) for r, L in sel]
        if paired and m != "none":
            d = [diff[: 2 * (len(diff) // 2)].reshape(-1, 2).mean(axis=1) if len(diff) >= 2 else diff for diff in d]
        o_msgs = sum(r[m]["orphan_msgs"] for r, _ in sel)
        t_msgs = sum(int(round(r[m]["msgs"] * len(L["families"][r[m]["oracle_family"]]["episodes"][m]))) for r, L in sel)
        out_s: dict[str, Any] = {
            "levels": len(sel),
            "oracle": float(np.mean([r[m]["best_oracle"] for r, _ in sel])),
            "strong_no_comm": float(np.mean([r[m]["strong"] for r, _ in sel])),
            "delta": float(np.mean([x.mean() for x in d])),
            "ci95": bootstrap(d),
            "cut": float(np.mean([r[m]["cut"] for r, _ in sel])),
            "delta_vs_best_no_comm": float(np.mean([r[m]["delta_vs_best_no_comm"] for r, _ in sel])),
            "msgs": float(np.mean([r[m]["msgs"] for r, _ in sel])),
            "repeat_rate": float(np.mean([r[m]["repeat_rate"] for r, _ in sel])),
            "orphan_msgs": int(o_msgs),
            "orphan_rate": float(o_msgs / t_msgs) if t_msgs else 0.0,
        }
        if m == "mech1":
            ew_o = [r[m]["excess_wait_oracle"] for r, _ in sel if r[m]["excess_wait_oracle"] is not None]
            ew_nc = [r[m]["excess_wait_strong"] for r, _ in sel if r[m]["excess_wait_strong"] is not None]
            out_s.update({
                "raw_oracle": float(np.mean([r[m]["raw_oracle"] for r, _ in sel])),
                "raw_strong_no_comm": float(np.mean([r[m]["raw_strong"] for r, _ in sel])),
                "raw_delta": float(np.mean([r[m]["raw_delta"] for r, _ in sel])),
                "excess_wait_oracle": float(np.mean(ew_o)) if ew_o else None,
                "excess_wait_strong": float(np.mean(ew_nc)) if ew_nc else None,
                "speed_oracle": float(np.mean([r[m]["speed_oracle"] for r, _ in sel])),
                "speed_strong_no_comm": float(np.mean([r[m]["speed_strong"] for r, _ in sel])),
                "speed_delta": float(np.mean([r[m]["speed_delta"] for r, _ in sel])),
            })
        return out_s

    summary: dict[str, Any] = {}
    subset_defs: dict[str, list[tuple[str, Any]]] = {
        "none": [
            ("cooperative", lambda r: not r["control"]),
            ("controls", lambda r: r["control"]),
        ],
        "mech1": [
            ("structural_conflict", lambda r: (not r["control"]) and r["mech1_structural"]),
            ("latch_only", lambda r: (not r["control"]) and (not r["mech1_structural"])),
            ("cooperative", lambda r: not r["control"]),
            ("controls", lambda r: r["control"]),
        ],
        "mech2": [
            ("structural_conflict", lambda r: (not r["control"]) and r["mech2_structural"]),
            ("no_fog_group", lambda r: (not r["control"]) and (not r["mech2_structural"])),
            ("cooperative", lambda r: not r["control"]),
            ("controls", lambda r: r["control"]),
        ],
    }
    for m in MECHS:
        for name, pick in subset_defs[m]:
            sel = [(r, L) for r, L in zip(rows, levels) if pick(r)]
            if sel:
                summary[f"{m} | {name}"] = _agg(m, sel)

    fairness = verify_family_fairness(levels)
    orphan_audit = {
        "total_msgs": int(total_msgs_all),
        "orphan_msgs": int(total_orphans_all),
        "orphan_rate": float(total_orphans_all / total_msgs_all) if total_msgs_all else 0.0,
    }
    solved = [r["level"] for r in rows if r["none"]["best_oracle"] >= solved_at]
    ctrl_msgs = max(
        summary.get("none | controls", {}).get("msgs", 0.0),
        summary.get("mech1 | controls", {}).get("msgs", 0.0),
        summary.get("mech2 | controls", {}).get("msgs", 0.0),
    )

    real = {"mech2": real_conflict_result(levels, conflict_set)} if conflict_set else None
    if real:                                               # rule of 2026-12-31, see ARCHITECTURE_V3.md §4.1
        delta_gates = {f"Delta J over max(no-comm, 50%) on the frozen real-conflict levels, {m} (>= {r['min_levels']} levels, >= +25%, CI above 0)": complete and r["result"] == "PASS"
                       for m, r in real.items()}
    else:                                                  # a trial without a frozen list accepts nothing
        delta_gates = {"Delta J over max(no-comm, 50%) on the frozen real-conflict levels, mech2 (no frozen list)": False}
    gates = {
        "teacher wins >= 90% on every training level (nominal)": len(solved) == len(dp.TRAIN_LEVELS),
        "teacher mean win rate >= 90% (nominal)": float(np.mean([r["none"]["best_oracle"] for r in rows])) >= 0.9
        and len(rows) == len(dp.TRAIN_LEVELS),
        "levels 1-8 all won": all(lv in solved for lv in CORE),
        **delta_gates,
        "Zero orphan messages (strict-v3.3 orphan_rate == 0.0)": orphan_audit["orphan_msgs"] == 0,
        "Equal family training budgets & seeds": fairness["fair"],
        "Silent controls low chatter (<= 0.5 msgs/ep)": complete and ctrl_msgs <= 0.5,
    }
    return {
        "real_conflict": real,
        "not_for_production": {int(L["level"]): x for L in levels for x in (unfit_teachers(L),) if x},
        "rows": rows,
        "summary": summary,
        "solved_nominal": solved,
        "orphan_audit": orphan_audit,
        "fairness": fairness,
        "gates": gates,
    }


def markdown(rep: dict[str, Any]) -> str:
    o = [
        "# Stage 0.5: Teachers and Delta J_oracle (`strict-v3.3`)",
        *(left_out_text(rep["left_out"], rep["real_conflict"]["mech2"]) if rep.get("left_out") else ()),
        "",
        "- Mech I is a description since 2026-12-31: no threshold, no result. Its metric: Active-Budget Win Rate `J_mech1 = I[win & (T - tau) <= B_L]` (`tau in {0, 80}`, fixed `H_L`).",
        "- Primary Mech II metric: Paired Win Rate on one fog-separated group `g*` (`configs/mech2_groups.json`), whose operator does not see its gates.",
        "- `strong no-comm`: per-level winner of `{no_comm_gru, no_comm_mlp}` on disjoint selection seeds; `cut`: zero-delivery counterfactual.",
        "",
        "## Gates (`ARCHITECTURE_V3 §7`)",
        "",
        "| gate | result |",
        "|---|---|",
    ]
    o += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in rep["gates"].items()]

    if rep.get("opened"):
        w = rep["opened"]
        o += ["", f"Final test seeds opened once, {w['opened']}, commit `{w['commit'][:7]}`, {w['pairs']} pairs per level and mechanism; "
              f"cut short and continued: {', '.join(w['resumed']) or 'no'}."
              + "".join(f" Report made again from the same games on {r['at']}, commit `{r['commit'][:7]}`." for r in w.get("reports", []))]
    if rep.get("first_test"):
        o += both_tests(rep["first_test"], rep["real_conflict"], rep["opened"])
    if rep.get("real_conflict"):
        o += ["", "Levels chosen beforehand as real conflicts (`conflict_set_2.json`). Delta J = stronger family with a channel - max(stronger family "
              "without one, 50%). The number of levels (6 -> 4) and this baseline were changed on 2026-12-31 (UTC), after a pilot on five levels had "
              "been seen and before the final test seeds were opened. `plain` is the computation used before, without the 50%; it decides nothing.",
              "", "| mechanism | levels | delta J | 95% CI | result | plain delta J | 95% CI | would be |", "|---|---|--:|---|---|--:|---|---|"]
        for m, r in rep["real_conflict"].items():
            cell = lambda x: f"{x['delta']:+.3f} | [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] | {x['result']}"  # noqa: E731
            o.append(f"| {m} | {len(r['levels'])}: {r['levels']} | " + (f"{cell(r)} | {cell(r['plain'])}" if r["levels"] else f"- | - | {r['result']} | - | - | -") + " |")
            if rep.get("first_test"):
                o += level_by_level(r, rep["first_test"])
            o += ["", "| level | with channel | without | delta J | plain |", "|--:|---|---|--:|--:|"]
            o += [f"| {lv} | {x['oracle']} {x['comm_wins']:.3f} | {x['strong_no_comm']} {x['no_comm_wins']:.3f} | {x['delta']:+.3f} | {x['plain_delta']:+.3f} |"
                  for lv, x in r["per_level"].items()]
            q = r["qualified"]
            o += ["", f"Only levels on which both teachers win >= 90% of the undisturbed games, decides nothing: {len(q['levels'])} {q['levels']}"
                  + (f", delta J {q['delta']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]" if q["levels"] else "") + "."]
        o += ["", "Not to be used to produce data (undisturbed games won < 90%): "
              + ("; ".join(f"L{lv} " + ", ".join(f"{f} {w:.3f}" for f, w in x.items()) for lv, x in rep["not_for_production"].items()) or "none") + "."]

    oa = rep["orphan_audit"]
    fair = rep["fairness"]
    o += [
        "",
        f"- **Protocol Orphan Audit**: `{oa['orphan_msgs']} / {oa['total_msgs']}` (`orphan_rate = {oa['orphan_rate']:.4%}`)",
        f"- **4-Family Fairness Audit**: `{'PASS' if fair['fair'] else 'FAIL'}`" + ("" if fair["fair"] else f" ({'; '.join(fair['issues'][:5])})"),
        f"- **PPO gradient steps, all levels** (same env steps and KL stop rule; not forced equal): `{fair.get('ppo_grad_steps')}`",
        "",
        "## Tiered Summary (Paired Bootstrap 95% CIs)",
        "",
        "| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |",
        "|---|--:|--:|--:|--:|---|--:|--:|--:|",
    ]
    for k, s in rep["summary"].items():
        o.append(
            f"| {k.replace(' | ', ' · ')} | {s['levels']} | {s['oracle']:.3f} | {s['strong_no_comm']:.3f} | "
            f"{s['delta']:+.3f} | [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] | {s['cut']:.3f} | "
            f"{s['msgs']:.2f} | {100 * s['orphan_rate']:.1f}% |"
        )

    m1_keys = [k for k in rep["summary"] if k.startswith("mech1 | ")]
    if m1_keys:
        o += [
            "",
            "## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)",
            "",
            "| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |",
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for k in m1_keys:
            s = rep["summary"][k]
            ew_o = f"{s['excess_wait_oracle']:+.1f}" if s.get("excess_wait_oracle") is not None else "n/a"
            ew_nc = f"{s['excess_wait_strong']:+.1f}" if s.get("excess_wait_strong") is not None else "n/a"
            o.append(
                f"| {k.replace(' | ', ' · ')} | {s['levels']} | {s['oracle']:.3f} | {s['strong_no_comm']:.3f} | {s['delta']:+.3f} | "
                f"{s['raw_oracle']:.3f} | {s['raw_strong_no_comm']:.3f} | {ew_o} | {ew_nc} | "
                f"{s['speed_oracle']:.3f} | {s['speed_strong_no_comm']:.3f} |"
            )

    o += [
        "",
        "## Per-Level Breakdown",
        "",
        "Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds). `时限不足`: B_L < P90 of `view`.",
        "",
        "| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech1, fixed H | ΔJ mech2 | msgs (m1/m2) |",
        "|--:|---|--:|---|---|---|--:|--:|--:|--:|",
    ]
    for r in rep["rows"]:
        tags = []
        if r["control"]:
            tags.append("ctrl")
        else:
            tags.append("m1" if r["mech1_structural"] else "latch")
            tags.append("m2" if r["mech2_structural"] else "no-fog")
        if r["budget_too_short"]:
            tags.append("时限不足")
        cell = lambda m: " / ".join(  # noqa: E731
            [
                f"{r[m][f]:.2f}{'*' if f in (r[m]['oracle_family'], r[m]['strong_family']) else ''}"
                if f in r[m] else "—"
                for f in ("oracle_comm", "oracle_comm_gru", "no_comm_mlp", "no_comm_gru")
            ]
            + [f"{r[m]['cut']:.2f}"]
        )
        o.append(
            f"| {r['level']} | {','.join(tags)} | {r['active_budget']} | {cell('none')} | {cell('mech1')} | {cell('mech2')} | "
            f"{r['mech1']['delta']:+.2f} | {r['mech1']['raw_delta']:+.2f} | {r['mech2']['delta']:+.2f} | {r['mech1']['msgs']:.1f}/{r['mech2']['msgs']:.1f} |"
        )
    return "\n".join(o) + "\n"


async def run_all(
    levels: list[int],
    teachers: Path,
    jobs: int,
    *,
    n_episodes: dict[str, int] | None = None,
    design_dir: Path | None = None,
    seed0: int = TEST_SEED0,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(jobs)

    async def one(lv: int) -> dict[str, Any]:
        async with sem:
            return await run_level(lv, teachers, n_episodes=n_episodes, design_dir=design_dir, seed0=seed0)

    return list(await asyncio.gather(*[one(lv) for lv in levels]))


def first_test(root: Path = s5.ROOT) -> dict[str, Any]:
    """What the first final test gave, from its own report, to stand next to the second."""
    d = sr.read_first(sr.FIRST_REPORT, root)
    return {"opened": d["opened"]["opened"], "commit": d["opened"]["commit"], "seed0": d["seed0"], "gates": d["gates"], "mech2": d["real_conflict"]["mech2"]}


def both_tests(first: dict[str, Any], now: dict[str, Any], opened: dict[str, Any]) -> list[str]:
    """The two final tests side by side. The second does not replace the first."""
    a, b = first["mech2"], now["mech2"]
    cell = lambda r: f"{r['result']}, {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" if r["levels"] else r["result"]  # noqa: E731
    at = lambda r, lv: {int(k): v for k, v in r["per_level"].items()}.get(lv)  # noqa: E731
    gain = lambda x: f"{x['delta']:+.3f} ({x['oracle']} {x['comm_wins']:.3f}, {x['strong_no_comm']} {x['no_comm_wins']:.3f})" if x else "not in the list"  # noqa: E731
    return ["", "## Both final tests", "",
            f"The first one (seeds from {first['seed0']}, opened {first['opened']}) ended with {a['result']} and stays on record. The user then approved one more, on new "
            f"seeds (from {opened['seed0']}), by the same rules and thresholds. In between the four families of level {', '.join(map(str, sr.REJUDGED))} were trained anew, all in the "
            "same way, because the first test had shown that none of them had learned it; only that level was judged again for the list. The second test was therefore "
            "made with knowledge of the first result, and the chance that one of two tests passes is larger than that of a single one.",
            "", "| | first | second |", "|---|---|---|", f"| delta J, mech2 | {cell(a)} | {cell(b)} |",
            *(f"| level {lv} | {gain(at(a, lv))} | {gain(at(b, lv))} |" for lv in sorted({*map(int, a["levels"]), *map(int, b["levels"])}))]


def level_by_level(r: dict[str, Any], first: dict[str, Any]) -> list[str]:
    """What stands right behind the result of the second test, whatever it is (fixed on 2027-01-02, before any new result of level 15 was seen)."""
    name = lambda lvs: "、".join(f"L{lv}" for lv in lvs)  # noqa: E731
    gain = {int(lv): x["delta"] for lv, x in r["per_level"].items()}
    others = [lv for lv in r["levels"] if lv not in sr.REJUDGED]
    known = [f"L{lv} {x['delta']:+.3f}" for lv, x in ((int(k), v) for k, v in first["mech2"]["per_level"].items()) if lv in others]
    out = ["", f"**逐关 ΔJ（判定 {r['result']}）：**" + "；".join(f"L{lv} {gain[lv]:+.3f}（{'> 0' if gain[lv] > 0 else '不大于 0'}）" for lv in r["levels"]) + "。"]
    flat = [lv for lv in sr.REJUDGED if lv in gain and gain[lv] <= 0]
    if flat:
        out += ["", f"**{f'通过来自另外 {len(others)} 关（{name(others)}），' if r['result'] == 'PASS' else ''}{name(flat)} 没有显示通信有用。**"]
    return out + ["", f"重测之前已经知道另外几关第一次正式测试的 ΔJ（{'，'.join(known)}）；{name(sr.REJUDGED)} 是看过第一次结果之后单独重训的。"]


def left_out(levels: list[dict[str, Any]], conflict_set: dict[str, Any]) -> dict[str, Any] | None:
    """What has to be said when a level that was trained anew is not in the list (fixed on 2027-01-02, before any new result of it was seen):
    how its four families did, and what the result would have been with it. Describes only. None if all of them are in the list."""
    ids = [int(lv) for lv in conflict_set["chosen"]["mech2"]]
    gone = [lv for lv in sr.REJUDGED if lv not in ids]
    if not gone:
        return None
    by_id = {int(L["level"]): L for L in levels}
    wins = {lv: {f: {th: float(episode_metric(by_id[lv], f, "mech2")[k::2].mean()) for k, th in enumerate("AB")} for f in s5.FAMILIES} for lv in gone}
    return {"levels": gone, "why_not": {lv: conflict_set["levels"]["mech2"][str(lv)]["why_not"] for lv in gone}, "wins": wins,
            "with_them": real_conflict_result(levels, {**conflict_set, "chosen": {"mech2": sorted(ids + gone)}})}


def left_out_text(gone: dict[str, Any], real: dict[str, Any]) -> list[str]:
    names, n, w = ", ".join(f"L{lv}" for lv in gone["levels"]), len(real["levels"]), gone["with_them"]
    how = {"PASS": "通过", "FAIL": "不通过"}.get(real["result"], "场景不足")
    return ["", f"**名单只剩 {n} 关，{how}不含 {names}，不能说明通信在 {names} 有用。** {names} 的四家重训后按规则重判落选（"
            + "；".join(f"L{lv}：{'，'.join(why)}" for lv, why in gone["why_not"].items()) + "）。"
            f"第一次不通过的原因是 {names}，所以这次的结果也不能说成“问题已修好所以通过”。",
            "", f"以下只描述，不参与判定。{names} 在这次正式种子上的机制 II 胜率（θ=A / θ=B）和 ΔJ：", "",
            "| 关 | " + " | ".join(s5.FAMILIES) + " | ΔJ（基准 max(不通信, 50%)） |", "|--:|" + "---|" * len(s5.FAMILIES) + "--:|",
            *(f"| {lv} | " + " | ".join(f"{x[f]['A']:.3f} / {x[f]['B']:.3f}" for f in s5.FAMILIES) + f" | {w['per_level'][lv]['delta']:+.3f} |" for lv, x in gone["wins"].items()),
            "", f"如果把 {names} 也算进去：{w['result']}，ΔJ {w['delta']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}]，{len(w['levels'])} 关。"]


def write_report(out: Path, levels: list[dict[str, Any]], chosen: dict[str, Any] | None, seed0: int, opened: dict[str, Any] | None) -> int:
    """Everything that follows from the games. `opened` is the record of the final test, None in a trial."""
    rep = dict(summarise(levels, paired=True, conflict_set=chosen), seed0=seed0)
    if opened:
        opened["finished"] = opened.get("finished") or datetime.now(timezone.utc).isoformat(timespec="seconds")
        rep["opened"] = opened
        rep["first_test"], rep["left_out"] = first_test(), left_out(levels, chosen)
    text, tag = markdown(rep), FINAL_TAG if opened else ""
    write_whole(out / f"oracle_delta{tag}.json", json.dumps(rep, indent=1))
    write_whole(out / f"oracle_delta{tag}.md", text)
    if opened:
        write_whole(OPENED, json.dumps(opened, indent=1) + "\n")
    print(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", type=Path, default=s5.ROOT / "checkpoints" / "stage05_v3")
    ap.add_argument("--design", type=Path, default=None, help="optional directory of per-level design/budget JSONs")
    ap.add_argument("--out", type=Path, default=s5.ROOT / "experiments" / "stage05")
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS))
    ap.add_argument("--pairs", type=int, default=None,
                    help=f"matched pairs per level for mech1 and mech2, and games without interference; fixed at {TEST_PAIRS} except with --dev (32)")
    ap.add_argument("--resume", action="store_true", help="go on with a run on the final test seeds that was cut short")
    ap.add_argument("--report", action="store_true", help="play nothing: make the report again from the games of this final test in --out/episodes_2.json")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--conflict-set", type=Path, default=s5.ROOT / "experiments" / "stage05" / "conflict_set_2.json")
    ap.add_argument("--dev", action="store_true", help="trial run on selection seeds instead of the final test seeds; needs an --out of its own")
    a = ap.parse_args()
    if not a.dev and a.pairs not in (None, TEST_PAIRS):
        ap.error(f"the final test plays {TEST_PAIRS} pairs per level and mechanism")
    if a.report and (a.dev or a.resume):
        ap.error("--report is for the finished games of the final test")
    if not a.dev and a.design is not None:
        ap.error("the final test takes its budgets from the weights files")
    a.pairs = (32 if a.dev else TEST_PAIRS) if a.pairs is None else a.pairs
    tag = "" if a.dev else FINAL_TAG
    seed0, table, games = DEV_SEED0 if a.dev else TEST_SEED0, a.out / f"oracle_delta{tag}.json", a.out / f"episodes{tag}.json"
    try:
        sr.refuse_first([table, games], s5.ROOT)
    except RuntimeError as e:
        ap.error(str(e))
    if not a.dev and not a.report and table.exists() and json.loads(table.read_text()).get("seed0") == TEST_SEED0:
        ap.error(f"{table} already holds a run on the final test seeds; keep it and write a justified repeat to another --out")

    for lv in a.levels:
        cs.assert_not_holdout(lv)
    import stage05_conflict_set as cset  # it imports this module
    if a.dev:
        both = [a.conflict_set, cset.channel_file(a.conflict_set)]
        chosen = {**json.loads(both[0].read_text()), "channel_family": json.loads(both[1].read_text())["channel_family"]} if all(f.exists() for f in both) else None
    else:
        if set(a.levels) != set(dp.TRAIN_LEVELS):
            ap.error("the final test seeds are opened once, for all levels together")
        try:
            sr.first_kept(s5.ROOT)
            chosen = cset.check_frozen(a.conflict_set, a.teachers)
            if a.report:
                opened, levels = games_played(a.conflict_set, games)
            else:
                check_test_approved()
                check_trained_alike(a.teachers, a.levels)
                opened = open_test_seeds(a.conflict_set, a.resume)
        except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            ap.error(f"no report: {e}" if a.report else f"the final test seeds stay closed: {e}")
    if a.report:
        return write_report(a.out, levels, chosen, seed0, opened)
    n_eps = {"none": max(32, a.pairs), "mech1": 2 * a.pairs, "mech2": 2 * a.pairs}
    have = [lv for lv in a.levels if all((a.teachers / f / f"level_{lv:02d}.pt").exists() for f in s5.FAMILIES)]
    missing = sorted(set(a.levels) - set(have))
    if missing:
        print(f"WARNING: levels without all four teachers are left out: {missing}")
    if not have:
        print("ERROR: no levels with all four trained families found.", file=sys.stderr)
        return 1
    with contextlib.nullcontext() if a.dev else sr.opened(TEST_SEED0, TEST_PAIRS):
        levels = asyncio.run(run_all(have, a.teachers, a.jobs, n_episodes=n_eps, design_dir=a.design, seed0=seed0))
    text = json.dumps(levels, separators=(",", ":"))       # hours of games: kept before anything is computed from them
    digest = write_whole(games, text)
    if not a.dev:
        opened.update(played=datetime.now(timezone.utc).isoformat(timespec="seconds"), episodes_sha256=digest)
        write_whole(OPENED, json.dumps(opened, indent=1) + "\n")
    return write_report(a.out, json.loads(text), chosen, seed0, None if a.dev else opened)


if __name__ == "__main__":
    sys.exit(main())
