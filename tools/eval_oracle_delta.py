"""SEMA v3.1 Stage 0.5 `Delta J_oracle` Conflict Benchmark & Normalized Capture Rate (`CCR`) Evaluator.

Implements `docs/ARCHITECTURE_V3.md` §4.1 & §7:
  - Evaluates `J_oracle_comm(L)`, `J_strong_no_comm(L)`, and theoretical communication headroom:
        Delta J_oracle(L) = J_oracle_comm(L) - J_strong_no_comm(L)
  - Computes normalized capture rate for any candidate policy `pi`:
        CCR(pi, L) = (J(pi, L) - J_strong_no_comm(L)) / Delta J_oracle(L)
  - Covers:
      * Mechanism I  (`mech1`): partner occlusion + private start freeze delay `tau_priv in {0, 25, 50}`
      * Mechanism II (`mech2`): fog-of-war radius `R = 6` tiles + fog-region phase flip `theta in {"A", "B"}`
      * Independent silent controls `(3, 6, 12, 26)`: negative controls where `Delta J_oracle ~ 0`
        auditing zero-chatter restraint (`msgs_per_ep`).
  - Outputs structured JSON + Markdown tables.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

TOOLS_PATH = Path(__file__).resolve().parent
if str(TOOLS_PATH) not in sys.path:
    sys.path.insert(0, str(TOOLS_PATH))

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFLICT_LEVELS: tuple[int, ...] = (1, 2, 4, 5, 7, 8)
DEFAULT_SILENT_CONTROLS: tuple[int, ...] = cs.INDEPENDENT_CONTROL_LEVELS  # (3, 6, 12, 26)
CONFLICT_DELTA_THRESHOLD: float = 0.25  # ARCHITECTURE_V3 §7: Delta J_oracle >= +25% on conflict scenarios


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of one evaluated episode under a specific policy, level, and conflict mechanism."""

    level: int
    mechanism: str  # "none" | "mech1" | "mech2" | "both"
    policy_name: str  # "oracle_comm" | "strong_no_comm" | <candidate policy name>
    seed: int
    success: bool
    team_return: float
    steps: int
    messages_sent: int = 0
    tau_priv: int = 0
    phase_theta: str = "A"

    @property
    def score_win(self) -> float:
        return 1.0 if self.success else 0.0


@dataclass
class LevelDeltaSummary:
    """Aggregated `Delta J_oracle` and `CCR` metrics for one `(level, mechanism)` cell."""

    level: int
    mechanism: str
    is_independent_control: bool
    n_episodes_oracle: int
    n_episodes_no_comm: int
    j_oracle_comm: float
    j_strong_no_comm: float
    delta_j_oracle: float
    oracle_win_rate: float
    no_comm_win_rate: float
    oracle_return: float
    no_comm_return: float
    oracle_msgs_per_ep: float
    no_comm_msgs_per_ep: float
    candidate_scores: dict[str, float] = field(default_factory=dict)
    candidate_ccr: dict[str, float | None] = field(default_factory=dict)
    candidate_msgs_per_ep: dict[str, float] = field(default_factory=dict)


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def aggregate_oracle_delta(
    episodes: Sequence[EpisodeOutcome],
    *,
    metric: str = "win_rate",
    conflict_threshold: float = CONFLICT_DELTA_THRESHOLD,
    silent_delta_tol: float = 0.10,
) -> dict[str, Any]:
    """Aggregate per-episode outcomes into per-(level, mechanism) and summary `Delta J_oracle` / `CCR` tables.

    Args:
        episodes: Sequence of `EpisodeOutcome` records.
        metric: Primary scalar objective `J`: `"win_rate"` (default, in `[0, 1]`) or `"return"`.
        conflict_threshold: Minimum expected `Delta J_oracle` on cooperative conflict scenarios (default `0.25`).
        silent_delta_tol: Maximum expected `|Delta J_oracle|` on independent silent controls `(3, 6, 12, 26)`.
    """
    if metric not in ("win_rate", "return"):
        raise ValueError(f"metric must be 'win_rate' or 'return', got {metric!r}")

    def _obj(ep: EpisodeOutcome) -> float:
        return ep.score_win if metric == "win_rate" else float(ep.team_return)

    grouped: dict[tuple[int, str], dict[str, list[EpisodeOutcome]]] = {}
    for ep in episodes:
        key = (int(ep.level), str(ep.mechanism))
        grouped.setdefault(key, {}).setdefault(ep.policy_name, []).append(ep)

    rows: list[LevelDeltaSummary] = []
    all_candidates: set[str] = set()
    for (lv, mech), by_pol in sorted(grouped.items()):
        or_eps = by_pol.get("oracle_comm", [])
        nc_eps = by_pol.get("strong_no_comm", [])
        if not or_eps or not nc_eps:
            raise ValueError(f"level {lv} {mech}: Delta J_oracle needs episodes of both oracle_comm and strong_no_comm "
                             f"(got {len(or_eps)} and {len(nc_eps)}); a policy that was not run is not a policy that scores 0")
        j_or = _mean([_obj(e) for e in or_eps])
        j_nc = _mean([_obj(e) for e in nc_eps])
        delta_j = cs.compute_delta_j_oracle(j_or, j_nc)

        cand_scores: dict[str, float] = {}
        cand_ccr: dict[str, float | None] = {}
        cand_msgs: dict[str, float] = {}
        is_ctrl = cs.is_independent_control(lv)
        for pname, peps in sorted(by_pol.items()):
            if pname in ("oracle_comm", "strong_no_comm"):
                continue
            all_candidates.add(pname)
            j_pi = _mean([_obj(e) for e in peps])
            cand_scores[pname] = j_pi
            cand_msgs[pname] = _mean([float(e.messages_sent) for e in peps])
            # Silent controls have near-zero Delta J_oracle; CCR is undefined there
            cand_ccr[pname] = None if is_ctrl else cs.compute_ccr(j_pi, j_nc, j_or)

        rows.append(
            LevelDeltaSummary(
                level=lv,
                mechanism=mech,
                is_independent_control=is_ctrl,
                n_episodes_oracle=len(or_eps),
                n_episodes_no_comm=len(nc_eps),
                j_oracle_comm=j_or,
                j_strong_no_comm=j_nc,
                delta_j_oracle=delta_j,
                oracle_win_rate=_mean([e.score_win for e in or_eps]),
                no_comm_win_rate=_mean([e.score_win for e in nc_eps]),
                oracle_return=_mean([e.team_return for e in or_eps]),
                no_comm_return=_mean([e.team_return for e in nc_eps]),
                oracle_msgs_per_ep=_mean([float(e.messages_sent) for e in or_eps]),
                no_comm_msgs_per_ep=_mean([float(e.messages_sent) for e in nc_eps]),
                candidate_scores=cand_scores,
                candidate_ccr=cand_ccr,
                candidate_msgs_per_ep=cand_msgs,
            )
        )

    # Mechanism-level summaries (excluding silent controls from conflict headroom)
    by_mech: dict[str, dict[str, Any]] = {}
    for mech_key in sorted({r.mechanism for r in rows}):
        coop_rows = [r for r in rows if r.mechanism == mech_key and not r.is_independent_control]
        ctrl_rows = [r for r in rows if r.mechanism == mech_key and r.is_independent_control]
        j_or_m = _mean([r.j_oracle_comm for r in coop_rows])
        j_nc_m = _mean([r.j_strong_no_comm for r in coop_rows])
        delta_m = cs.compute_delta_j_oracle(j_or_m, j_nc_m) if coop_rows else 0.0
        cand_summary: dict[str, dict[str, float | None]] = {}
        for pname in sorted(all_candidates):
            p_rows = [r for r in coop_rows if pname in r.candidate_scores]
            j_pi_m = _mean([r.candidate_scores[pname] for r in p_rows])
            cand_summary[pname] = {
                "j_policy": j_pi_m,
                "ccr": cs.compute_ccr(j_pi_m, j_nc_m, j_or_m) if p_rows else None,
                "msgs_per_ep": _mean([r.candidate_msgs_per_ep[pname] for r in p_rows]),
            }
        by_mech[mech_key] = {
            "n_coop_levels": len(coop_rows),
            "n_control_levels": len(ctrl_rows),
            "j_oracle_comm": j_or_m,
            "j_strong_no_comm": j_nc_m,
            "delta_j_oracle": delta_m,
            "meets_conflict_threshold": bool(coop_rows and delta_m >= conflict_threshold),
            "oracle_msgs_per_ep": _mean([r.oracle_msgs_per_ep for r in coop_rows]),
            "no_comm_msgs_per_ep": _mean([r.no_comm_msgs_per_ep for r in coop_rows]),
            "candidates": cand_summary,
        }

    # Silent controls summary across all mechanisms
    silent_rows = [r for r in rows if r.is_independent_control]
    silent_summary = {
        "levels": sorted({r.level for r in silent_rows}),
        "j_oracle_comm": _mean([r.j_oracle_comm for r in silent_rows]),
        "j_strong_no_comm": _mean([r.j_strong_no_comm for r in silent_rows]),
        "mean_abs_delta_j": _mean([abs(r.delta_j_oracle) for r in silent_rows]),
        "oracle_msgs_per_ep": _mean([r.oracle_msgs_per_ep for r in silent_rows]),
        "no_comm_msgs_per_ep": _mean([r.no_comm_msgs_per_ep for r in silent_rows]),
        "near_zero_delta": all(abs(r.delta_j_oracle) <= silent_delta_tol for r in silent_rows) if silent_rows else True,
        "candidates_msgs_per_ep": {
            pname: _mean([r.candidate_msgs_per_ep[pname] for r in silent_rows if pname in r.candidate_msgs_per_ep])
            for pname in sorted(all_candidates)
        },
    }

    coop_conflict_rows = [
        r for r in rows if not r.is_independent_control and r.mechanism in ("mech1", "mech2", "both")
    ]
    overall_conflict_delta = _mean([r.delta_j_oracle for r in coop_conflict_rows])
    no_comm_zero_msgs = all(r.no_comm_msgs_per_ep == 0.0 for r in rows)

    return {
        "metric": metric,
        "conflict_threshold": float(conflict_threshold),
        "candidates": sorted(all_candidates),
        "by_mechanism": by_mech,
        "silent_controls": silent_summary,
        "levels": [asdict(r) for r in rows],
        "verdict": {
            "overall_conflict_delta_j": overall_conflict_delta,
            "conflict_headroom_pass": bool(coop_conflict_rows and overall_conflict_delta >= conflict_threshold),
            "silent_controls_pass": bool(silent_summary["near_zero_delta"]),
            "strong_no_comm_silent": bool(no_comm_zero_msgs),
        },
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format an `aggregate_oracle_delta` report into crisp Markdown tables."""
    lines = [
        f"# Stage 0.5 `Delta J_oracle` Conflict Benchmark (`metric={report['metric']}`)",
        "",
        "## Summary by Mechanism (Cooperative Levels)",
        "",
        "| Mechanism | Levels | `J_oracle_comm` | `J_strong_no_comm` | `Delta J_oracle` | `>= +{:.0f}%` | Oracle msgs/ep | No-Comm msgs/ep |".format(
            report["conflict_threshold"] * 100
        ),
        "|---|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for mech, s in report["by_mechanism"].items():
        if s["n_coop_levels"] == 0:
            continue
        ok = "PASS" if s["meets_conflict_threshold"] else "FAIL"
        lines.append(
            f"| `{mech}` | {s['n_coop_levels']} | {s['j_oracle_comm']:.3f} | {s['j_strong_no_comm']:.3f} | "
            f"{s['delta_j_oracle']:+.3f} | {ok} | {s['oracle_msgs_per_ep']:.2f} | {s['no_comm_msgs_per_ep']:.2f} |"
        )

    cands = report.get("candidates") or []
    lines += ["", "## Per-Level Breakdown", ""]
    cand_hdr = "".join(f" `{c}` `J` | `{c}` `CCR` |" for c in cands)
    cand_sep = "".join("---:|---:|" for _ in cands)
    lines.append(
        f"| Level | Type | Mech | `J_oracle` | `J_no_comm` | `Delta J_oracle` | Oracle msgs |{cand_hdr}"
    )
    lines.append(f"|---:|---|---|---:|---:|---:|---:|{cand_sep}")
    for r in report["levels"]:
        kind = "silent-ctrl" if r["is_independent_control"] else "coop"
        cand_cells = ""
        for c in cands:
            jv = r["candidate_scores"].get(c)
            cv = r["candidate_ccr"].get(c)
            j_str = f"{jv:.3f}" if jv is not None else "—"
            c_str = f"{cv:.3f}" if cv is not None else "n/a"
            cand_cells += f" {j_str} | {c_str} |"
        lines.append(
            f"| L{r['level']:02d} | {kind} | `{r['mechanism']}` | {r['j_oracle_comm']:.3f} | "
            f"{r['j_strong_no_comm']:.3f} | {r['delta_j_oracle']:+.3f} | {r['oracle_msgs_per_ep']:.2f} |{cand_cells}"
        )

    sc = report["silent_controls"]
    lines += [
        "",
        "## Independent Silent Controls `(3, 6, 12, 26)` Audit",
        "",
        f"- Levels evaluated: `{sc['levels']}`",
        f"- Mean `|Delta J_oracle|`: `{sc['mean_abs_delta_j']:.4f}` (near-zero pass: `{sc['near_zero_delta']}`)",
        f"- Chatter (`msgs/ep`): oracle=`{sc['oracle_msgs_per_ep']:.2f}`, strong_no_comm=`{sc['no_comm_msgs_per_ep']:.2f}`",
    ]
    if sc.get("candidates_msgs_per_ep"):
        parts = ", ".join(f"{k}={v:.2f}" for k, v in sc["candidates_msgs_per_ep"].items())
        lines.append(f"- Candidate silent-control chatter (`msgs/ep`): {parts}")

    v = report["verdict"]
    lines += [
        "",
        "## Verdict",
        "",
        f"- Overall conflict `Delta J_oracle`: `{v['overall_conflict_delta_j']:+.3f}` (`conflict_headroom_pass={v['conflict_headroom_pass']}`)",
        f"- Silent controls near-zero delta: `{v['silent_controls_pass']}`",
        f"- `strong_no_comm` strictly zero messages: `{v['strong_no_comm_silent']}`",
        "",
    ]
    return "\n".join(lines)


def write_oracle_delta_report(
    report: dict[str, Any],
    out_dir: str | Path,
    stem: str = "oracle_delta",
) -> tuple[Path, Path]:
    """Write structured JSON + Markdown tables to `out_dir`."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    json_path = d / f"{stem}.json"
    md_path = d / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


# ------------------------------------------------------------------ Runners

def evaluate_with_runner(
    levels: Sequence[int],
    mechanisms: Sequence[str],
    *,
    runner: Callable[[int, str, str, cs.ConflictConfig, int], EpisodeOutcome],
    seeds: Sequence[int] = (0, 1, 2),
    candidate_names: Sequence[str] = (),
    metric: str = "win_rate",
    allow_holdout: bool = False,
) -> dict[str, Any]:
    """Run paired evaluation over `(levels x mechanisms x seeds)` with identical `ConflictConfig`s.

    `runner(level, mechanism, policy_name, conflict_cfg, seed) -> EpisodeOutcome` is called
    with the EXACT same `conflict_cfg` and `seed` for `oracle_comm`, `strong_no_comm`, and
    every candidate policy so comparisons are variance-reduced and paired.
    """
    policy_names = ["oracle_comm", "strong_no_comm", *candidate_names]
    outcomes: list[EpisodeOutcome] = []
    for lv in levels:
        cs.assert_not_holdout(lv, allow_holdout=allow_holdout)
        for mech in mechanisms:
            for s_idx, seed in enumerate(seeds):
                if mech == "mech1":
                    tau = cs.MECH1_DELAY_CHOICES[s_idx % len(cs.MECH1_DELAY_CHOICES)]
                    cc = cs.build_conflict_scenario(lv, mechanism="mech1", tau_priv=tau, seed=seed, allow_holdout=allow_holdout)
                elif mech == "mech2":
                    th = cs.MECH2_THETA_CHOICES[s_idx % len(cs.MECH2_THETA_CHOICES)]
                    cc = cs.build_conflict_scenario(lv, mechanism="mech2", theta=th, seed=seed, allow_holdout=allow_holdout)
                else:
                    cc = cs.build_conflict_scenario(lv, mechanism=mech, seed=seed, allow_holdout=allow_holdout)
                for pname in policy_names:
                    outcomes.append(runner(int(lv), str(mech), pname, cc, int(seed)))
    return aggregate_oracle_delta(outcomes, metric=metric)


async def evaluate_oracle_v8_browser(
    pool: br.RolloutPool,
    policy: tt.TeacherPolicy,
    levels: Sequence[int],
    mechanisms: Sequence[str] = ("mech1", "mech2"),
    *,
    seeds: Sequence[int] = (0, 1, 2),
    max_steps: int = 300,
    greedy: bool = True,
    allow_holdout: bool = False,
) -> list[EpisodeOutcome]:
    """Fast in-page V8 evaluation of either teacher (`policy.mode`) across levels & conflict mechanisms."""
    weights = policy.export_v8_weights()
    obs_ver = 2 if policy.obs_dim == to.OBS_DIM_V2 else 1
    outcomes: list[EpisodeOutcome] = []
    for lv in levels:
        cs.assert_not_holdout(lv, allow_holdout=allow_holdout)
        await pool.load(0, lv, allow_holdout=allow_holdout)
        dag_nodes = br.serialize_dag_nodes(lv) if lv in dp.TRAIN_LEVELS else None
        for mech in mechanisms:
            eps_cfg = []
            cc_list: list[cs.ConflictConfig] = []
            for s_idx, seed in enumerate(seeds):
                if mech == "mech1":
                    tau = cs.MECH1_DELAY_CHOICES[s_idx % len(cs.MECH1_DELAY_CHOICES)]
                    cc = cs.build_conflict_scenario(lv, mechanism="mech1", tau_priv=tau, seed=seed, allow_holdout=allow_holdout)
                elif mech == "mech2":
                    th = cs.MECH2_THETA_CHOICES[s_idx % len(cs.MECH2_THETA_CHOICES)]
                    cc = cs.build_conflict_scenario(lv, mechanism="mech2", theta=th, seed=seed, allow_holdout=allow_holdout)
                else:
                    cc = cs.build_conflict_scenario(lv, mechanism=mech, seed=seed, allow_holdout=allow_holdout)
                cc_list.append(cc)
                eps_cfg.append({"seed": int(seed), "conflict": cc.to_js_config()})
            res = await pool.run_page(
                0,
                weights,
                {
                    "episodes": eps_cfg,
                    "maxSteps": int(max_steps),
                    "greedy": bool(greedy),
                    "obs": False,
                    "obsVersion": obs_ver,
                    "comm": policy.comm_enabled,
                    "dagNodes": dag_nodes,
                },
            )
            for ep, cc, seed in zip(res["episodes"], cc_list, seeds):
                outcomes.append(
                    EpisodeOutcome(
                        level=int(lv),
                        mechanism=str(mech),
                        policy_name=policy.mode,
                        seed=int(seed),
                        success=(ep["outcome"] == "success"),
                        team_return=10.0 if ep["outcome"] == "success" else (-5.0 if ep["outcome"] == "death" else 0.0),
                        steps=int(ep["steps"]),
                        messages_sent=len(ep.get("messages") or ()),
                        tau_priv=max(cc.private_delay_fb, cc.private_delay_wg),
                        phase_theta=cc.phase_theta,
                    )
                )
    return outcomes


# ------------------------------------------------------------------ CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle-ckpt", type=Path, required=True, help="Path to oracle_comm teacher checkpoint (.pt)")
    ap.add_argument("--no-comm-ckpt", type=Path, required=True, help="Path to strong_no_comm teacher checkpoint (.pt)")
    ap.add_argument("--levels", type=int, nargs="+", default=list(DEFAULT_CONFLICT_LEVELS) + list(DEFAULT_SILENT_CONTROLS))
    ap.add_argument("--mechanisms", nargs="+", default=["mech1", "mech2"], choices=cs.MECHANISMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--metric", choices=("win_rate", "return"), default="win_rate")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "stage05")
    ap.add_argument("--allow-holdout", action="store_true")
    args = ap.parse_args(argv)

    policies = [tt.TeacherPolicy.from_checkpoint(p, device="cpu") for p in (args.oracle_ckpt, args.no_comm_ckpt)]
    if [p.mode for p in policies] != ["oracle_comm", "strong_no_comm"]:
        ap.error(f"expected an oracle_comm and a strong_no_comm checkpoint, got {[p.mode for p in policies]}")

    async def _run() -> list[EpisodeOutcome]:
        async with br.RolloutPool(pages=1) as pool:
            return [o for p in policies for o in await evaluate_oracle_v8_browser(
                pool,
                p,
                args.levels,
                args.mechanisms,
                seeds=args.seeds,
                max_steps=args.max_steps,
                allow_holdout=args.allow_holdout,
            )]

    outcomes = asyncio.run(_run())
    report = aggregate_oracle_delta(outcomes, metric=args.metric)
    jp, mp = write_oracle_delta_report(report, args.out_dir)
    print(f"Wrote {jp} and {mp}")
    print(render_markdown_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
