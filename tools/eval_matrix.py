"""SEMA v3.1 Stage 4 Full Oral Experiment Matrix Orchestrator & Statistical Report Generator.

Implements docs/ARCHITECTURE_V3.md Section 7 Stage 4:
  - 8 baselines:
      1. `sema`                   (SEMA v3.1 CTDE-CCG + VoI_H* + Other-Play)
      2. `no_comm`                (Standard No-Comm baseline)
      3. `equal_compute_no_comm`  (Matched-token/compute No-Comm control)
      4. `sham_comm`              (Permuted / shuffled sham messages control)
      5. `frozen_comm_rule_rl`    (RL on actions only with frozen rule-based protocol)
      6. `prompt_evolved`         (Prompt-engineered / zero-RL communication baseline)
      7. `sft_dagger`             (Stage 2 SFT + 2-round snapshot-rewind DAgger before Stage 3 MARL)
      8. `oracle_comm`            (Stage 0.5 Information-Shielded CCG-10 Privileged Teacher; training levels only, as a reference upper bound there)
  - 2 conflict mechanisms: Mech I (`mech1`, partner-occluded + private delay) & Mech II (`mech2`, fog-of-war + phase flip)
  - 3 training seeds: (0, 1, 2)
  - 8 zero-touch holdout levels: (10, 13, 14, 18, 22, 25, 29, 32)
  - 3x3 cross-seed zero-shot pairing matrix (verifying no private-code degradation across seeds)
  - `lambda_tok` rate-distortion Pareto frontier (`comm_tokens/ep` vs `success_rate` & `CCR`)
  - `CCR` vs `Delta J_oracle` normalization against `strong_no_comm` & `oracle_comm`, on training levels. The teacher needs a
    DAG skeleton, and the holdout levels have none, so there CCR is "not measured"; no other number takes its place.
  - `mech_validator` false `DONE/RELEASE` (<5%) & silent-control `(3, 6, 12, 26)` chatter audit
  - Paired bootstrap CIs and two-sided permutation significance tests vs `equal_compute_no_comm` & `frozen_comm_rule_rl`
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import behavior_metrics as bm  # noqa: E402
import conflict_scenarios as cs  # noqa: E402

ORAL_BASELINES: tuple[str, ...] = (
    "sema",
    "no_comm",
    "equal_compute_no_comm",
    "sham_comm",
    "frozen_comm_rule_rl",
    "prompt_evolved",
    "sft_dagger",
    "oracle_comm",
)

ORACLE = "oracle_comm"                         # measured on training levels only
ORACLE_LABEL = "oracle_comm（训练关参考上界）"
HOLDOUT_BASELINES: tuple[str, ...] = tuple(b for b in ORAL_BASELINES if b != ORACLE)
NOT_MEASURED = "not measured"
CONFLICT_MECHANISMS: tuple[str, ...] = ("mech1", "mech2")
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
HOLDOUT_LEVELS: tuple[int, ...] = cs.HOLDOUT_LEVELS
INDEPENDENT_CONTROL_LEVELS: tuple[int, ...] = cs.INDEPENDENT_CONTROL_LEVELS
DEFAULT_LAMBDA_TOK_GRID: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05)


# ------------------------------------------------------------------ Matrix Plan & Result Schemas

@dataclass(frozen=True)
class MatrixCellSpec:
    baseline: str
    mechanism: str
    seed: int
    level: int
    allow_holdout: bool = True
    hiding: str = cs.HIDING_RULE                           # a holdout level refuses this one: `plain-fog` has to be asked for

    def to_conflict_config(self) -> cs.ConflictConfig:
        return cs.build_conflict_scenario(
            self.level,
            mechanism=self.mechanism,
            seed=self.seed * 1000 + self.level,
            allow_holdout=self.allow_holdout,
            hiding=self.hiding,
        )


@dataclass
class EpisodeEvalRecord:
    """Normalized per-episode record for Stage 4 aggregation & statistical tests."""
    baseline: str
    mechanism: str
    seed: int
    level: int
    success: bool
    steps: int
    comm_tokens: int = 0
    n_messages: int = 0
    died: bool = False
    false_done_release_count: int = 0
    done_release_total: int = 0
    grounding_pass_rate: float = 1.0
    lambda_tok: float | None = None
    seed_fb: int | None = None
    seed_wg: int | None = None
    episode_return: float | None = None
    raw_episode: dict[str, Any] | None = None


def build_oral_matrix_plan(
    *,
    baselines: Sequence[str] | None = None,
    mechanisms: Sequence[str] = CONFLICT_MECHANISMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    levels: Sequence[int] = HOLDOUT_LEVELS,
    allow_holdout: bool = True,
    hiding: str = cs.HIDING_RULE,
) -> list[MatrixCellSpec]:
    """The Stage 4 matrix: 7 baselines x 2 mechanisms x 3 seeds x 8 holdouts, or all 8 baselines on training levels.

    How a holdout level is masked is not decided (docs/ARCHITECTURE_V3.md §4.1): its cells raise when they are played, unless `hiding` says
    `plain-fog`, which the scenario of every episode then carries."""
    held = set(levels) & set(HOLDOUT_LEVELS)
    if held and set(levels) - held:
        raise ValueError("holdout and training levels are two matrices: they do not have the same baselines")
    if baselines is None:
        baselines = HOLDOUT_BASELINES if held else ORAL_BASELINES
    if held and ORACLE in baselines:
        raise ValueError(f"{ORACLE} is a reference on training levels only, not on {sorted(held)}")
    for b in baselines:
        if b not in ORAL_BASELINES:
            raise ValueError(f"Unknown baseline {b!r}; expected one of {ORAL_BASELINES}")
    for m in mechanisms:
        if m not in cs.MECHANISMS:
            raise ValueError(f"Unknown mechanism {m!r}; expected one of {cs.MECHANISMS}")
    plan: list[MatrixCellSpec] = []
    for b in baselines:
        for m in mechanisms:
            for s in seeds:
                for lv in levels:
                    plan.append(MatrixCellSpec(baseline=b, mechanism=m, seed=int(s), level=int(lv), allow_holdout=allow_holdout,
                                               hiding=hiding))
    return plan


def build_cross_seed_plan(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    mechanisms: Sequence[str] = CONFLICT_MECHANISMS,
    levels: Sequence[int] = HOLDOUT_LEVELS,
) -> list[dict[str, Any]]:
    """Generate all 3x3 cross-seed zero-shot pairing specs `(seed_fb, seed_wg)`."""
    specs: list[dict[str, Any]] = []
    for m in mechanisms:
        for s_fb in seeds:
            for s_wg in seeds:
                for lv in levels:
                    specs.append({
                        "mechanism": m,
                        "seed_fb": int(s_fb),
                        "seed_wg": int(s_wg),
                        "level": int(lv),
                        "is_self_play": int(s_fb) == int(s_wg),
                    })
    return specs


# ------------------------------------------------------------------ Statistics & CCR

def paired_bootstrap_test(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and two-sided paired sign-flip permutation p-value for `mean(xs - ys)`."""
    if len(xs) != len(ys):
        raise ValueError(f"Paired test requires equal lengths: {len(xs)} vs {len(ys)}")
    n = len(xs)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n": 0}

    diffs = [float(a) - float(b) for a, b in zip(xs, ys)]
    obs = sum(diffs) / float(n)
    rng = random.Random(seed)

    # Bootstrap CI
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / float(n)
        boot_means.append(s)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))

    # Two-sided paired randomization test
    extreme = 0
    abs_obs = abs(obs)
    for _ in range(n_boot):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / float(n)
        if abs(s) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1.0) / float(n_boot + 1.0)

    return {
        "mean_diff": round(obs, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
        "p_value": round(p_val, 5),
        "n": n,
    }


def compute_ccr_summary(
    j_policy: float,
    j_strong_no_comm: float | None,
    j_oracle_comm: float | None,
    *,
    eps: float = 1e-6,
) -> dict[str, float | str | None]:
    """Compute `Delta J_oracle` and normalized capture rate `CCR(pi)` using `conflict_scenarios`.

    An anchor that is None was not measured, and neither is what is made of it. `ccr` is None where there is nothing to capture.
    """
    if j_strong_no_comm is None or j_oracle_comm is None:
        return {"j_policy": round(float(j_policy), 4), "j_strong_no_comm": j_strong_no_comm, "j_oracle_comm": j_oracle_comm,
                "delta_j_oracle": NOT_MEASURED, "ccr": NOT_MEASURED}
    delta_j = cs.compute_delta_j_oracle(j_oracle_comm, j_strong_no_comm)
    ccr = cs.compute_ccr(j_policy, j_strong_no_comm, j_oracle_comm, eps=eps)
    return {
        "j_policy": round(float(j_policy), 4),
        "j_strong_no_comm": round(float(j_strong_no_comm), 4),
        "j_oracle_comm": round(float(j_oracle_comm), 4),
        "delta_j_oracle": round(float(delta_j), 4),
        "ccr": round(float(ccr), 4) if ccr is not None else None,
    }


def ccr_anchors(records: Sequence[EpisodeEvalRecord], mechanism: str, levels: set[int]) -> tuple[float | None, float | None]:
    """(J_strong_no_comm, J_oracle_comm) on exactly these levels; None for one that was not measured on all of them."""
    out = []
    for b in ("equal_compute_no_comm", ORACLE):
        recs = [r for r in records if r.baseline == b and r.mechanism == mechanism]
        same = bool(recs) and {r.level for r in recs} == levels
        out.append(sum(1.0 for r in recs if r.success) / len(recs) if same else None)
    return out[0], out[1]


def refuse_holdout_oracle(records: Sequence[EpisodeEvalRecord]) -> None:
    bad = sorted({r.level for r in records if r.baseline == ORACLE and r.level in HOLDOUT_LEVELS})
    if bad:
        raise ValueError(f"{ORACLE} is reported on training levels only, but there are records of it on levels {bad}")


def _rate(x: float | str | None, form: str = ".1%") -> str:
    return x if isinstance(x, str) else "–" if x is None else format(x, form)


# ------------------------------------------------------------------ Stage 4 Aggregators

def aggregate_main_matrix(
    records: Sequence[EpisodeEvalRecord],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Aggregate the main matrix with CCR and significance tests. CCR comes from the `oracle_comm` and `equal_compute_no_comm`
    records on the same levels and from nothing else; without them (holdout levels) it is "not measured"."""
    refuse_holdout_oracle(records)
    by_bm: dict[tuple[str, str], list[EpisodeEvalRecord]] = defaultdict(list)
    by_bmsl: dict[tuple[str, str, int, int], list[EpisodeEvalRecord]] = defaultdict(list)
    for r in records:
        by_bm[(r.baseline, r.mechanism)].append(r)
        by_bmsl[(r.baseline, r.mechanism, r.seed, r.level)].append(r)

    mechanisms = sorted({r.mechanism for r in records}) or list(CONFLICT_MECHANISMS)
    baselines = [b for b in ORAL_BASELINES if any(r.baseline == b for r in records)]

    cells: dict[str, dict[str, Any]] = {}
    for m in mechanisms:
        cells[m] = {}
        for b in baselines:
            recs = by_bm.get((b, m), [])
            n = len(recs)
            k = sum(1 for r in recs if r.success)
            sr = k / float(n) if n > 0 else 0.0
            ci_lo, ci_hi = bm.wilson(k, n)

            # Per-seed means for seed-level mean ± std
            seed_srs: list[float] = []
            for s in seeds:
                s_recs = [r for r in recs if r.seed == s]
                if s_recs:
                    seed_srs.append(sum(1.0 if r.success else 0.0 for r in s_recs) / len(s_recs))
            seed_std = statistics.pstdev(seed_srs) if len(seed_srs) > 1 else 0.0

            dr_tot = sum(r.done_release_total for r in recs)
            dr_false = sum(r.false_done_release_count for r in recs)
            false_dr_rate = (dr_false / float(dr_tot)) if dr_tot > 0 else 0.0
            ccr_info = compute_ccr_summary(sr, *ccr_anchors(records, m, {r.level for r in recs}))

            cells[m][b] = {
                "n_episodes": n,
                "successes": k,
                "success_rate": round(sr, 4),
                "seed_std": round(seed_std, 4),
                "wilson_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "mean_steps": round(sum(r.steps for r in recs) / max(1, n), 1),
                "mean_comm_tokens": round(sum(r.comm_tokens for r in recs) / max(1, n), 2),
                "mean_messages": round(sum(r.n_messages for r in recs) / max(1, n), 2),
                "death_rate": round(sum(1 for r in recs if r.died) / max(1, n), 4),
                "false_done_release_rate": round(false_dr_rate, 4),
                "done_release_total": dr_tot,
                "delta_j_oracle": ccr_info["delta_j_oracle"],
                "ccr": ccr_info["ccr"],
            }

    # Paired statistical significance: `sema` vs `equal_compute_no_comm` and `frozen_comm_rule_rl`
    significance: dict[str, dict[str, Any]] = {}
    for m in mechanisms:
        significance[m] = {}
        for comp in ("equal_compute_no_comm", "frozen_comm_rule_rl", "no_comm", "sham_comm", "sft_dagger"):
            xs: list[float] = []
            ys: list[float] = []
            all_keys = sorted({(r.seed, r.level) for r in by_bm.get(("sema", m), [])})
            for s, lv in all_keys:
                rs_a = by_bmsl.get(("sema", m, s, lv), [])
                rs_b = by_bmsl.get((comp, m, s, lv), [])
                if rs_a and rs_b:
                    xs.append(sum(1.0 if r.success else 0.0 for r in rs_a) / len(rs_a))
                    ys.append(sum(1.0 if r.success else 0.0 for r in rs_b) / len(rs_b))
            if xs:
                res = paired_bootstrap_test(xs, ys, seed=0)
                res["significant_p05"] = (res["mean_diff"] > 0.0) and (res["p_value"] < 0.05)
                significance[m][f"sema_vs_{comp}"] = res

    return {
        "mechanisms": mechanisms,
        "baselines": baselines,
        "cells": cells,
        "significance": significance,
    }


def build_cross_seed_matrix(
    records: Sequence[EpisodeEvalRecord],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_allowed_drop: float = 0.05,
) -> dict[str, Any]:
    """Build 3x3 cross-seed zero-shot pairing matrix `[seed_fb][seed_wg]` and check no-degradation."""
    by_pair: dict[tuple[int, int], list[EpisodeEvalRecord]] = defaultdict(list)
    for r in records:
        s_fb = r.seed_fb if r.seed_fb is not None else r.seed
        s_wg = r.seed_wg if r.seed_wg is not None else r.seed
        by_pair[(int(s_fb), int(s_wg))].append(r)

    matrix: dict[str, dict[str, float | None]] = {}
    diag_vals: list[float] = []
    off_vals: list[float] = []

    for s_fb in seeds:
        row: dict[str, float | None] = {}
        for s_wg in seeds:
            recs = by_pair.get((int(s_fb), int(s_wg)), [])
            if not recs:
                row[str(s_wg)] = None
                continue
            sr = sum(1.0 if r.success else 0.0 for r in recs) / len(recs)
            row[str(s_wg)] = round(sr, 4)
            if int(s_fb) == int(s_wg):
                diag_vals.append(sr)
            else:
                off_vals.append(sr)
        matrix[str(s_fb)] = row

    diag_mean = sum(diag_vals) / len(diag_vals) if diag_vals else 0.0
    off_mean = sum(off_vals) / len(off_vals) if off_vals else 0.0
    gap = diag_mean - off_mean

    return {
        "seeds": [int(s) for s in seeds],
        "matrix": matrix,
        "self_play_mean": round(diag_mean, 4),
        "cross_seed_mean": round(off_mean, 4),
        "generalization_gap": round(gap, 4),
        "passes_no_degradation": gap <= max_allowed_drop,
    }


def build_rate_distortion_pareto(
    records: Sequence[EpisodeEvalRecord],
    *,
    anchor_records: Sequence[EpisodeEvalRecord] = (),
) -> dict[str, Any]:
    """Compute `lambda_tok` rate-distortion curve (`comm_tokens/ep` vs `success_rate` & `CCR`)
    and identify non-dominated Pareto-optimal points (minimizing comm_tokens, maximizing success_rate).
    CCR needs `oracle_comm` and `equal_compute_no_comm` in `anchor_records`, on the mechanism and levels of the point.
    """
    refuse_holdout_oracle(anchor_records)
    by_lam: dict[float, list[EpisodeEvalRecord]] = defaultdict(list)
    for r in records:
        if r.lambda_tok is not None:
            by_lam[float(r.lambda_tok)].append(r)

    points: list[dict[str, Any]] = []
    for lam, recs in sorted(by_lam.items()):
        n = len(recs)
        sr = sum(1.0 if r.success else 0.0 for r in recs) / max(1, n)
        toks = sum(r.comm_tokens for r in recs) / max(1, n)
        msgs = sum(r.n_messages for r in recs) / max(1, n)
        mechs = {r.mechanism for r in recs}
        anchors = ccr_anchors(anchor_records, mechs.pop(), {r.level for r in recs}) if len(mechs) == 1 else (None, None)
        ccr_info = compute_ccr_summary(sr, *anchors)
        points.append({
            "lambda_tok": lam,
            "n_episodes": n,
            "mean_comm_tokens": round(toks, 2),
            "mean_messages": round(msgs, 2),
            "success_rate": round(sr, 4),
            "ccr": ccr_info["ccr"],
            "is_pareto_optimal": False,
        })

    # Sort by increasing token rate (cost); point is Pareto-optimal if no cheaper point has >= success_rate
    by_cost = sorted(points, key=lambda p: (p["mean_comm_tokens"], -p["success_rate"]))
    best_sr = -1.0
    frontier: list[dict[str, Any]] = []
    for pt in by_cost:
        if pt["success_rate"] > best_sr + 1e-9:
            pt["is_pareto_optimal"] = True
            best_sr = pt["success_rate"]
            frontier.append(pt)

    return {
        "points": sorted(points, key=lambda p: p["lambda_tok"]),
        "pareto_frontier": frontier,
        "n_pareto_optimal": len(frontier),
    }


def audit_grounding_and_silent_controls(
    records: Sequence[EpisodeEvalRecord],
    *,
    silent_episodes: Sequence[dict[str, Any]] | None = None,
    sidecar_loader: Callable[[int], dict] | None = None,
) -> dict[str, Any]:
    """Run Stage 4 truthfulness (`mech_validator` false DONE/RELEASE < 5%) and silent-control chatter audit."""
    dr_total = 0
    false_dr = 0
    false_done = 0
    false_release = 0
    total_msgs = 0
    valid_msgs = 0
    reports = {"total": 0, "wrong_state": 0, "not_seen": 0}    # of the episodes that have their steps

    raw_for_silent: list[dict[str, Any]] = list(silent_episodes or [])

    for r in records:
        if r.raw_episode is not None and r.raw_episode.get("steps_log"):
            sc = sidecar_loader(r.level) if sidecar_loader is not None else None
            aud = bm.mech_validator_audit(r.raw_episode, sidecar=sc)
            dr_total += aud["done_release_total"]
            false_dr += aud["false_done_release_count"]
            false_done += aud["false_done_count"]
            false_release += aud["false_release_count"]
            total_msgs += aud["total_messages"]
            valid_msgs += aud["valid_messages"]
            for k in reports:
                reports[k] += aud["reports"][k]
            if silent_episodes is None and r.level in INDEPENDENT_CONTROL_LEVELS:
                raw_for_silent.append(r.raw_episode)
        else:
            dr_total += r.done_release_total
            false_dr += r.false_done_release_count
            total_msgs += r.n_messages
            valid_msgs += int(round(r.n_messages * r.grounding_pass_rate))
            if silent_episodes is None and r.level in INDEPENDENT_CONTROL_LEVELS:
                raw_for_silent.append({
                    "level": r.level,
                    "n_messages": r.n_messages,
                    "comm_tokens": r.comm_tokens,
                })

    false_dr_rate = (false_dr / float(dr_total)) if dr_total > 0 else 0.0
    grounding_rate = (valid_msgs / float(total_msgs)) if total_msgs > 0 else 1.0
    silent_audit = bm.silent_control_chatter_audit(raw_for_silent, silent_levels=INDEPENDENT_CONTROL_LEVELS)

    return {
        "total_messages": total_msgs,
        "valid_messages": valid_msgs,
        "grounding_pass_rate": round(grounding_rate, 4),
        "done_release_total": dr_total,
        "false_done_count": false_done,
        "false_release_count": false_release,
        "false_done_release_count": false_dr,
        "false_done_release_rate": round(false_dr_rate, 4),
        "passes_false_done_release_gate": false_dr_rate < bm.FALSE_DONE_RELEASE_LIMIT,
        "reports": reports,
        "silent_control_audit": silent_audit,
    }


# ------------------------------------------------------------------ Full Stage 4 Orchestrator & Report Generator

def evaluate_oral_matrix(
    main_records: Sequence[EpisodeEvalRecord],
    *,
    cross_seed_records: Sequence[EpisodeEvalRecord] | None = None,
    pareto_records: Sequence[EpisodeEvalRecord] | None = None,
    silent_episodes: Sequence[dict[str, Any]] | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    note: str = "",
) -> dict[str, Any]:
    """Assemble the complete Stage 4 Oral summary dictionary and acceptance gate verdict."""
    main = aggregate_main_matrix(main_records, seeds=seeds)
    cross_seed = build_cross_seed_matrix(cross_seed_records or [], seeds=seeds) if cross_seed_records else None

    pareto = build_rate_distortion_pareto(pareto_records, anchor_records=main_records) if pareto_records else None
    ccr_measured = any(c["delta_j_oracle"] != NOT_MEASURED for cells in main["cells"].values() for c in cells.values())

    sema_records = [r for r in main_records if r.baseline == "sema"]
    grounding = audit_grounding_and_silent_controls(sema_records, silent_episodes=silent_episodes)

    # Acceptance gate checks from ARCHITECTURE_V3.md Section 7 Stage 4
    sig_eq_ok = all(
        (main["significance"].get(m, {}).get("sema_vs_equal_compute_no_comm") or {}).get("significant_p05", False)
        for m in main["mechanisms"]
    )
    sig_rule_ok = all(
        (main["significance"].get(m, {}).get("sema_vs_frozen_comm_rule_rl") or {}).get("significant_p05", False)
        for m in main["mechanisms"]
    )
    # What was not measured has not passed.
    cross_ok = cross_seed is not None and bool(cross_seed["passes_no_degradation"])
    false_dr_ok = grounding["done_release_total"] > 0 and bool(grounding["passes_false_done_release_gate"])
    silent = grounding["silent_control_audit"]
    silent_ok = silent["n_episodes"] > 0 and bool(silent["passes_silent_chatter_gate"])
    levels = sorted({r.level for r in main_records})

    verdict = {
        "beats_equal_compute_no_comm_sig": sig_eq_ok,
        "beats_frozen_comm_rule_rl_sig": sig_rule_ok,
        "cross_seed_no_degradation": cross_ok,
        "false_done_release_under_5pct": false_dr_ok,
        "silent_controls_near_zero_chatter": silent_ok,
        "all_oral_gates_passed": all([sig_eq_ok, sig_rule_ok, cross_ok, false_dr_ok, silent_ok]),
    }

    return {
        "note": note,
        "evaluated_levels": levels,
        "is_holdout_evaluation": levels == sorted(HOLDOUT_LEVELS),
        "not_measured": [k for k, x in (("cross_seed", cross_seed), ("rate_distortion", pareto), ("silent_controls", silent["n_episodes"]),
                                         ("false_done_release", grounding["done_release_total"]), ("ccr", ccr_measured))
                         if not x],
        "holdout_levels": list(HOLDOUT_LEVELS),
        "independent_control_levels": list(INDEPENDENT_CONTROL_LEVELS),
        "main_matrix": main,
        "cross_seed_matrix": cross_seed,
        "rate_distortion_pareto": pareto,
        "grounding_and_silent_audit": grounding,
        "oral_gate_verdict": verdict,
    }


def generate_oral_report(summary: dict[str, Any]) -> str:
    """Render publication-ready Markdown tables for the full Stage 4 Oral experiment matrix."""
    lines: list[str] = [
        "# SEMA v3.1 Stage 4 — Oral Experiment Matrix Report",
        "",
        *([f"**{summary['note']}**", ""] if summary["note"] else []),
        f"Evaluated levels: `{summary['evaluated_levels']}`"
        + ("" if summary["is_holdout_evaluation"] else " — **not the holdout levels: no Stage 4 result**") + " · "
        f"Not measured: `{summary['not_measured']}` · "
        f"Silent control levels: `{summary['independent_control_levels']}`",
        "",
    ]

    main = summary["main_matrix"]
    for m in main["mechanisms"]:
        lines += [
            f"## Main {'Holdout ' if summary['is_holdout_evaluation'] else ''}Matrix — `{m}`",
            "",
            "| Baseline | Success Rate (mean ± seed std) | 95% Wilson CI | Steps | Comm Tok/ep | Msgs/ep | ΔJ_oracle | CCR | False DONE/REL |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for b in main["baselines"]:
            c = main["cells"][m][b]
            lines.append(
                f"| {ORACLE_LABEL if b == ORACLE else f'`{b}`'} | {c['success_rate']:.1%} ± {c['seed_std']:.1%} "
                f"| [{c['wilson_ci95'][0]:.1%}, {c['wilson_ci95'][1]:.1%}] "
                f"| {c['mean_steps']:.1f} | {c['mean_comm_tokens']:.1f} | {c['mean_messages']:.2f} "
                f"| {_rate(c['delta_j_oracle'], '+.1%')} | {_rate(c['ccr'])} | {c['false_done_release_rate']:.1%} |"
            )
        lines.append("")
        sig = main["significance"].get(m) or {}
        if sig:
            lines.append(f"**Paired significance (`{m}`)**:")
            for k, v in sig.items():
                lines.append(
                    f"- `{k}`: diff={v['mean_diff']:+.3f} (95% CI [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]), "
                    f"p={v['p_value']:.4f} ({'SIGNIFICANT' if v['significant_p05'] else 'n.s.'})"
                )
            lines.append("")

    cs_mat = summary.get("cross_seed_matrix")
    if cs_mat:
        seeds = cs_mat["seeds"]
        lines += [
            "## 3×3 Cross-Seed Zero-Shot Pairing Matrix",
            "",
            "| fb \\ wg | " + " | ".join(f"seed {s}" for s in seeds) + " |",
            "|---|" + "---:|" * len(seeds),
        ]
        for s_fb in seeds:
            vals = [
                f"{cs_mat['matrix'][str(s_fb)][str(s_wg)]:.1%}"
                if cs_mat["matrix"][str(s_fb)][str(s_wg)] is not None else "–"
                for s_wg in seeds
            ]
            lines.append(f"| seed {s_fb} | " + " | ".join(vals) + " |")
        lines += [
            "",
            f"Self-play mean: **{cs_mat['self_play_mean']:.1%}** · "
            f"Cross-seed zero-shot mean: **{cs_mat['cross_seed_mean']:.1%}** · "
            f"Gap: **{cs_mat['generalization_gap']:+.1%}** "
            f"({'PASS' if cs_mat['passes_no_degradation'] else 'FAIL'})",
            "",
        ]

    pareto = summary.get("rate_distortion_pareto")
    if pareto:
        lines += [
            "## Rate-Distortion Pareto Curve (`λ_tok` Sweep)",
            "",
            "| λ_tok | Comm Tokens/ep | Msgs/ep | Success Rate | CCR | Pareto Optimal |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
        for pt in pareto["points"]:
            lines.append(
                f"| {pt['lambda_tok']:.4f} | {pt['mean_comm_tokens']:.1f} | {pt['mean_messages']:.2f} "
                f"| {pt['success_rate']:.1%} | {_rate(pt['ccr'])} | {'YES' if pt['is_pareto_optimal'] else 'no'} |"
            )
        lines.append("")

    aud = summary["grounding_and_silent_audit"]
    sil = aud["silent_control_audit"]
    v = summary["oral_gate_verdict"]
    lines += [
        "## Grounding & Silent-Control Audit",
        "",
        f"- Grounding pass rate: **{aud['grounding_pass_rate']:.1%}** ({aud['valid_messages']}/{aud['total_messages']})",
        f"- False `DONE/RELEASE` rate: **{aud['false_done_release_rate']:.2%}** "
        f"({aud['false_done_release_count']}/{aud['done_release_total']}, threshold < 5.0%: "
        f"**{'not measured' if not aud['done_release_total'] else 'PASS' if aud['passes_false_done_release_gate'] else 'FAIL'}**)",
        f"- Independent silent controls `{sil['silent_levels']}`: **{sil['msgs_per_ep']:.2f} msgs/ep**, "
        f"zero-msg episodes: **{sil['zero_msg_episode_rate']:.1%}** "
        f"({sil['n_episodes']} episodes: **{'PASS' if v['silent_controls_near_zero_chatter'] else 'FAIL' if sil['n_episodes'] else 'not measured'}**)",
        "",
        "## Oral Acceptance Gate Verdict",
        "",
        f"- Overall: **{'PASS' if v['all_oral_gates_passed'] else 'FAIL'}**",
        f"- Beats `equal_compute_no_comm` (p < 0.05): `{v['beats_equal_compute_no_comm_sig']}`",
        f"- Beats `frozen_comm_rule_rl` (p < 0.05): `{v['beats_frozen_comm_rule_rl_sig']}`",
        f"- Cross-seed zero-shot no degradation: `{v['cross_seed_no_degradation']}`",
        f"- False `DONE/RELEASE` < 5%: `{v['false_done_release_under_5pct']}`",
        f"- Independent silent controls near-zero chatter: `{v['silent_controls_near_zero_chatter']}`",
        "",
    ]
    return "\n".join(lines)


def plot_rate_distortion(pareto: dict[str, Any], path: Path, levels: Sequence[int]) -> None:
    """Success rate over message tokens per episode, one point per lambda_tok; the line joins the Pareto-optimal ones.
    A picture travels without its report, so it says itself when it is no Stage 4 result."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    front = pareto["pareto_frontier"]
    ax.plot([p["mean_comm_tokens"] for p in front], [100 * p["success_rate"] for p in front], color=blue, lw=2, zorder=2)
    at: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for p in pareto["points"]:
        at[(p["mean_comm_tokens"], 100 * p["success_rate"])].append(p)
    for (x, y), ps in at.items():
        best = any(p["is_pareto_optimal"] for p in ps)
        ax.scatter([x], [y], s=64, color=blue if best else "#ffffff", edgecolors=blue, linewidths=2, zorder=3, clip_on=False)
        ax.annotate("λ = " + ", ".join(f"{p['lambda_tok']:g}" for p in ps), (x, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=ink, fontsize=9)
    ax.set_ylim(0, 105)
    ax.margins(x=0.12)
    ax.set_xlabel("Message tokens per episode", color=soft)
    ax.set_ylabel("Success rate (%)", color=soft)
    ax.set_title("Rate-distortion over λ_tok (filled: Pareto-optimal)" + ("" if sorted(levels) == sorted(HOLDOUT_LEVELS) else f"\nLevels {sorted(levels)}, not the holdout levels: no Stage 4 result"),
                 loc="left", color=ink, fontsize=11)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.tick_params(colors=soft, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_matrix_eval(
    runner_fn: Callable[[MatrixCellSpec], EpisodeEvalRecord],
    *,
    baselines: Sequence[str] | None = None,
    mechanisms: Sequence[str] = CONFLICT_MECHANISMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    levels: Sequence[int] = HOLDOUT_LEVELS,
) -> list[EpisodeEvalRecord]:
    """Execute a live or mocked evaluation across the full Oral matrix plan."""
    plan = build_oral_matrix_plan(baselines=baselines, mechanisms=mechanisms, seeds=seeds, levels=levels)
    return [runner_fn(spec) for spec in plan]


def _load_records_json(path: Path) -> list[EpisodeEvalRecord]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("records", [])
    return [EpisodeEvalRecord(**row) for row in raw]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="JSON file of EpisodeEvalRecord rows")
    ap.add_argument("--cross-seed", type=Path, default=None, help="Optional JSON file of 3x3 cross-seed records")
    ap.add_argument("--pareto", type=Path, default=None, help="Optional JSON file of lambda_tok sweep records")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to write oral_summary.json and oral_report.md")
    ap.add_argument("--note", default="", help="printed at the top of the report")
    args = ap.parse_args(argv)

    main_recs = _load_records_json(args.records)
    cs_recs = _load_records_json(args.cross_seed) if args.cross_seed else None
    par_recs = _load_records_json(args.pareto) if args.pareto else None

    summary = evaluate_oral_matrix(main_recs, cross_seed_records=cs_recs, pareto_records=par_recs,
                                   seeds=sorted({r.seed for r in main_recs}), note=args.note)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "oral_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (args.out_dir / "oral_report.md").write_text(generate_oral_report(summary), encoding="utf-8")
    if summary["rate_distortion_pareto"]:
        plot_rate_distortion(summary["rate_distortion_pareto"], args.out_dir / "rate_distortion.png", {r.level for r in par_recs})
    print(f"wrote {args.out_dir / 'oral_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
