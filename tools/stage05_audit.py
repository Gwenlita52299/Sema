"""SEMA v3.1 Stage 0.5 Audit Tool: Box2D Solvability Witnesses & 4-Axiom Verification (zero holdout touch).

  .venv/bin/python tools/stage05_audit.py --mode structure --out experiments/stage05/audit
  .venv/bin/python tools/stage05_audit.py --mode witness --levels 5 8 15 19 21 --out experiments/stage05/witness
  .venv/bin/python tools/stage05_audit.py --mode axioms --bench experiments/stage05/oracle_delta.json --out experiments/stage05/audit

Capabilities:
  1. Pure-sidecar structural audit across all 24 training levels:
     - Mech I temporal conflict classification (16 pusher/pulley vs 4 latch-only vs 4 silent controls).
     - Mech II fog-separated groups (`min_dist(trig, recv) > 192px` at `R = 6`) & selected single group `g*`.
  2. Box2D solvability witness search & independent forced replay verification (`weights = None`) with SHA-256
     state digests proving deterministic physical solvability under `theta = B`.
  3. Structural assumptions about the conflict (`conflict_scenarios.check_decision_conflict_axioms`). Not a measurement of
     conflict and not to be used to choose levels (tools/stage05_conflict_set.py does that): "axiom 3" is filled in from the
     structural label of the level, not from observed optimal actions, and "axiom 4" is delta J itself. Across all
     24 training levels (offline `build_actor_obs` + optional live Box2D Axiom 1 checks + empirical `oracle_delta.json`
     Axiom 4 check).

STRICT ZERO-HOLDOUT GUARD: Holdout levels `{10, 13, 14, 18, 22, 25, 29, 32}` are refused in every entry point.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

WITNESS_SEED0 = 4_000_000


def compute_states_sha256(states: np.ndarray) -> str:
    """Deterministic SHA-256 digest of a rollout `states` array (`float32` little-endian contiguous)."""
    arr = np.ascontiguousarray(states, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def audit_level_structure(level: int, fog_radius_tiles: int = cs.MECH2_FOG_RADIUS_TILES) -> dict[str, Any]:
    """Pure sidecar geometric & device-type audit for one training level (zero Box2D, zero holdout touch)."""
    cs.assert_not_holdout(level, allow_holdout=False)
    sc = se.load_sidecar(level)
    by_id = {d["id"]: d for d in (sc.get("devices") or ())}
    fog_px = float(fog_radius_tiles * cs.TILE_PX)
    group_info: dict[str, dict[str, Any]] = {}
    for g in cs._controllable_groups(sc):
        info = (sc.get("groups") or {}).get(str(g)) or {}
        trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
        recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
        md = min(
            (math.hypot(float(t["x"]) - float(r["x"]), float(t["y"]) - float(r["y"])) for t in trigs for r in recvs),
            default=0.0,
        )
        group_info[str(g)] = {
            "trigger_types": sorted({str(t.get("type", "")) for t in trigs}),
            "receiver_types": sorted({str(r.get("type", "")) for r in recvs}),
            "min_dist_px": round(float(md), 1),
            "fog_separated": bool(md > fog_px),
        }
    refs = json.loads(s5.REFS.read_text())
    ref_steps = int(refs[str(level)]["steps"])
    return {
        "level": int(level),
        "is_control": bool(cs.is_independent_control(level)),
        "mech1_temporal_conflict": bool(s5.is_mech1_temporal_conflict(level)),
        "fog_radius_tiles": int(fog_radius_tiles),
        "fog_radius_px": fog_px,
        "fog_separated_groups": s5.fog_separated_groups(level, fog_radius_tiles=fog_radius_tiles),
        "mech2_flip_group": list(s5.select_mech2_flip_group(level, fog_radius_tiles=fog_radius_tiles)),
        "mech2_spatial_conflict": bool(s5.is_mech2_spatial_conflict(level, fog_radius_tiles=fog_radius_tiles)),
        "groups": group_info,
        "ref_steps": ref_steps,
        "horizon": s5.horizon(level, refs),
        "default_active_budget": s5.default_active_budget(level, refs=refs)[0],
    }


def audit_all_structure(
    levels: Sequence[int] = dp.TRAIN_LEVELS,
    fog_radius_tiles: int = cs.MECH2_FOG_RADIUS_TILES,
) -> dict[str, Any]:
    """Run pure sidecar structural audit over all requested training levels."""
    for lv in levels:
        cs.assert_not_holdout(lv, allow_holdout=False)
    rows = [audit_level_structure(int(lv), fog_radius_tiles=fog_radius_tiles) for lv in levels]
    return {
        "levels": rows,
        "counts": {
            "total": len(rows),
            "controls": sum(1 for r in rows if r["is_control"]),
            "cooperative": sum(1 for r in rows if not r["is_control"]),
            "mech1_temporal_conflict": sum(1 for r in rows if (not r["is_control"]) and r["mech1_temporal_conflict"]),
            "mech1_latch_only": sum(1 for r in rows if (not r["is_control"]) and (not r["mech1_temporal_conflict"])),
            "mech2_spatial_conflict": sum(1 for r in rows if (not r["is_control"]) and r["mech2_spatial_conflict"]),
            "mech2_no_fog_group": sum(1 for r in rows if (not r["is_control"]) and (not r["mech2_spatial_conflict"])),
        },
        "holdout_touched": [],
    }


# ------------------------------------------------------------------ Box2D Solvability Witness & Forced Replay

async def verify_witness_replay(
    env: s5.LevelEnv,
    replay: dict[str, Any],
    expected_states: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independently replay a recorded action trace in Box2D (`weights = None`) and return SHA-256 verification."""
    check = (await env.play(None, [replay], comm=False, obs=False, protocol=None))[0]
    sha = compute_states_sha256(check["states"])
    states_match = True if expected_states is None else bool(np.array_equal(expected_states, check["states"]))
    verified = (check["outcome"] == "success") and states_match
    return {
        "verified": verified,
        "outcome": check["outcome"],
        "steps": int(check["steps"]),
        "states_sha256": sha,
        "states_match": states_match,
    }


def _iter_candidate_policies(level: int, teacher_roots: Sequence[Path]):
    """Yield `(label, actor, comm_flag)` from existing checkpoint/teacher directories for witness search."""
    cs.assert_not_holdout(level, allow_holdout=False)
    seen: set[Path] = set()
    for root in teacher_roots:
        if not root.exists():
            continue
        for fam in ("view", "skill", "oracle_comm", "oracle_comm_gru", "no_comm_gru", "no_comm_mlp"):
            pt = root / fam / f"level_{level:02d}.pt"
            raw = root / fam / f"level_{level:02d}.raw.pt"
            if pt.exists() and pt not in seen:
                seen.add(pt)
                pol = tt.TeacherPolicy.from_checkpoint(pt, device="cpu")
                if pol.obs_dim != to.OBS_DIM_V3:           # of before strict-v3.3: tools/pad_checkpoint.py carries it over
                    continue
                yield f"{root.name}/{fam}", pol.actor, (fam in s5.COMM)
            elif raw.exists() and raw not in seen:
                seen.add(raw)
                learner = s5.Learner(fam)
                learner.load(raw)
                yield f"{root.name}/{fam}", s5.merged(learner.actor, learner.k, learner.c), (fam in s5.COMM)


async def search_solvability_witness(
    level: int,
    *,
    flip_groups: Sequence[int] | None = None,
    teacher_roots: Sequence[Path] = (),
    count: int = 8,
    seed0: int = WITNESS_SEED0,
) -> dict[str, Any]:
    """Search for a real Box2D win under `theta = B` and independently verify it with forced replay + SHA-256."""
    cs.assert_not_holdout(level, allow_holdout=False)
    config = cs.build_conflict_scenario(level, "mech2", theta="B", flip_groups=flip_groups)
    if not config.flip_groups:
        return {
            "level": int(level),
            "flip_groups": [],
            "status": "no_flip_group",
            "verified": False,
            "states_sha256": None,
            "trials": [],
        }

    trials: list[list[Any]] = []
    async with s5.LevelEnv(level, points=1) as env:
        # Trial 0: check whether the nominal reference actions themselves win under theta=B
        ref_replay = {"seed": seed0, "conflict": config.to_js_config(), "actions": env.ref["actions"]}
        ref_check = await verify_witness_replay(env, ref_replay)
        trials.append(["ref_actions", 0, "forced", 1])
        if ref_check["verified"]:
            return {
                "level": int(level),
                "flip_groups": list(config.flip_groups),
                "status": "witnessed",
                "source": "ref_actions",
                "verified": True,
                "steps": ref_check["steps"],
                "states_sha256": ref_check["states_sha256"],
                "replay": ref_replay,
                "trials": trials,
            }

        for label, actor, is_comm in _iter_candidate_policies(level, teacher_roots):
            for temp in (0.0, 0.5, 1.0):
                weights = s5.at_temperature(actor, temp)
                for cond in ("clear", "fog"):
                    branch = s5.lift(config) if cond == "clear" else config
                    cases = [
                        dict(s5.scenario(level, "none", seed0 + idx)[0], conflict=branch.to_js_config())
                        for idx in range(count)
                    ]
                    eps = await env.play(
                        weights,
                        cases,
                        comm=is_comm,
                        greedy=(temp == 0.0),
                        obs=False,
                        protocol=s5.PROTOCOL_STRICT if is_comm else None,
                    )
                    trials.append([label, temp, cond, len(cases)])
                    for case, ep in zip(cases, eps):
                        if ep["outcome"] != "success":
                            continue
                        replay = dict(case, conflict=config.to_js_config(), actions=ep["actions"].tolist())
                        ver = await verify_witness_replay(env, replay, expected_states=ep["states"])
                        if not ver["verified"]:
                            raise RuntimeError(f"L{level}: witness failed independent forced replay: {ver}")
                        return {
                            "level": int(level),
                            "flip_groups": list(config.flip_groups),
                            "status": "witnessed",
                            "source": f"{label}@{temp}:{cond}",
                            "verified": True,
                            "steps": ver["steps"],
                            "states_sha256": ver["states_sha256"],
                            "replay": replay,
                            "trials": trials,
                        }

    return {
        "level": int(level),
        "flip_groups": list(config.flip_groups),
        "status": "unwitnessed",
        "verified": False,
        "states_sha256": None,
        "trials": trials,
    }


# ------------------------------------------------------------------ 4-Axiom Verification (All 24 Train Levels)

def _synthetic_initial_mech(level: int, cc: cs.ConflictConfig, *, partner_offset: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    """Construct a pure-sidecar initial mechanism snapshot for deterministic offline Axiom 1 verification."""
    sc = se.load_sidecar(level)
    flipped = set(cc.flip_groups) if cc.phase_theta == "B" else set()
    devices = []
    groups: dict[str, int] = {}
    for d in sc.get("devices") or ():
        g = d.get("group")
        is_trig = bool(d.get("is_trigger", str(d.get("type", "")) in ("lever", "pusher", "button")))
        state = 1 if (g is not None and (not is_trig) and int(g) in flipped) else 0
        if g is not None and not is_trig:
            groups[str(g)] = state
        devices.append({
            "type": d.get("type", ""),
            "x": float(d.get("x", 0.0)),
            "y": float(d.get("y", 0.0)),
            "state": state,
            "g": g,
            "trig": is_trig,
        })
    sp_fb, sp_wg = sc["spawn"]["fb"], sc["spawn"]["wg"]
    ex_fb, ex_wg = sc["exits"]["fb"], sc["exits"]["wg"]
    return {
        "chars": {
            "fb": {"x": float(sp_fb[0]) + partner_offset[0], "y": float(sp_fb[1]) + partner_offset[1], "grounded": True},
            "wg": {"x": float(sp_wg[0]) + partner_offset[0], "y": float(sp_wg[1]) + partner_offset[1], "grounded": True},
        },
        "doors": {
            "door1": {"x": float(ex_fb[0]), "y": float(ex_fb[1]), "open": False, "up": False, "prog": 0.0},
            "door2": {"x": float(ex_wg[0]), "y": float(ex_wg[1]), "open": False, "up": False, "prog": 0.0},
        },
        "devices": devices,
        "groups": groups,
    }


def _check_axiom1_receiver_obs_offline(
    level: int,
    cfg_a: cs.ConflictConfig,
    cfg_b: cs.ConflictConfig,
    receiver_role: str,
    *,
    ego_override_xy: tuple[float, float] | None = None,
) -> bool:
    """Verify receiver's `build_actor_obs` is bit-identical across `(cfg_a, cfg_b)` under partner & remote perturbations.

    Perturbs partner coordinates `(x, y)` in `mech_b` for all mechanisms; for Mech I (`mechanism in ("mech1", "both")`),
    also perturbs the remote partner exit door (`> fog_radius_px`) and remote dynamic devices (`> fog_radius_px`) in
    `mech_b` so Axiom 1 genuinely tests Mech I remote-signal masking (fails if remote masking is disabled).
    """
    mech_a = _synthetic_initial_mech(level, cfg_a)
    mech_b = _synthetic_initial_mech(level, cfg_b)
    if ego_override_xy is not None:
        for m in (mech_a, mech_b):
            m["chars"][receiver_role]["x"] = float(ego_override_xy[0])
            m["chars"][receiver_role]["y"] = float(ego_override_xy[1])
    ego_x = float(mech_b["chars"][receiver_role]["x"])
    ego_y = float(mech_b["chars"][receiver_role]["y"])
    fog_px = float(cfg_b.fog_radius_px)

    # Perturb partner coordinates in branch B to verify strict partner coordinate shielding
    partner = "wg" if receiver_role == "fb" else "fb"
    mech_b["chars"][partner]["x"] += 137.0
    mech_b["chars"][partner]["y"] -= 83.0

    # For Mech I, perturb remote partner door and remote dynamic devices (> fog_radius_px) to verify remote masking!
    if cfg_b.mechanism in ("mech1", "both"):
        other_door_key = "door2" if receiver_role == "fb" else "door1"
        od = mech_b["doors"][other_door_key]
        if math.hypot(float(od["x"]) - ego_x, float(od["y"]) - ego_y) > fog_px:
            od["open"] = True
            od["up"] = True
            od["prog"] = 0.8
        fog_types = set(cfg_b.fog_dynamic_types)
        for dev in mech_b["devices"]:
            if str(dev.get("type", "")) in fog_types and math.hypot(float(dev["x"]) - ego_x, float(dev["y"]) - ego_y) > fog_px:
                dev["state"] = 1 - int(dev.get("state", 0))
                if dev.get("g") is not None and not dev.get("trig"):
                    mech_b["groups"][str(dev["g"])] = dev["state"]

    try:
        obs_a = to.build_actor_obs(level, receiver_role, mech_a, step=0, max_steps=s5.horizon(level), conflict_cfg=cfg_a, comm_enabled=False)
        obs_b = to.build_actor_obs(level, receiver_role, mech_b, step=0, max_steps=s5.horizon(level), conflict_cfg=cfg_b, comm_enabled=False)
        return bool(np.array_equal(obs_a, obs_b))
    except FileNotFoundError:
        # Fallback when third_party Tiled maps are not checked out: compare visible devices, doors & ego physics directly.
        own_a = mech_a["chars"][receiver_role]
        own_b = mech_b["chars"][receiver_role]
        if (own_a["x"], own_a["y"]) != (own_b["x"], own_b["y"]):
            return False
        pos = (float(own_a["x"]), float(own_a["y"]))
        masks_a = bool(getattr(cfg_a, "masks_remote_signals", cfg_a.fog_enabled))
        masks_b = bool(getattr(cfg_b, "masks_remote_signals", cfg_b.fog_enabled))
        vis_fn = lambda cfg, masks, xy: (not masks) or (math.hypot(pos[0] - xy[0], pos[1] - xy[1]) <= cfg.fog_radius_px)  # noqa: E731
        other_door_key = "door2" if receiver_role == "fb" else "door1"
        od_a, od_b = mech_a["doors"][other_door_key], mech_b["doors"][other_door_key]
        od_vis_a = (od_a["open"], od_a["up"], od_a["prog"]) if vis_fn(cfg_a, masks_a, (od_a["x"], od_a["y"])) else (False, False, 0.0)
        od_vis_b = (od_b["open"], od_b["up"], od_b["prog"]) if vis_fn(cfg_b, masks_b, (od_b["x"], od_b["y"])) else (False, False, 0.0)
        if od_vis_a != od_vis_b:
            return False
        vis_a = [(d["type"], d["x"], d["y"], d["state"]) for d in mech_a["devices"] if vis_fn(cfg_a, masks_a, (d["x"], d["y"]))]
        vis_b = [(d["type"], d["x"], d["y"], d["state"]) for d in mech_b["devices"] if vis_fn(cfg_b, masks_b, (d["x"], d["y"]))]
        return vis_a == vis_b


def _mech2_receiver_role_and_trigger(level: int, flip_groups: Sequence[int]) -> tuple[str, tuple[float, float] | None]:
    """Select the helper role farthest from the flipped receiver at spawn, plus the trigger coordinates."""
    if not flip_groups:
        return "fb", None
    sc = se.load_sidecar(level)
    by_id = {d["id"]: d for d in (sc.get("devices") or ())}
    info = (sc.get("groups") or {}).get(str(flip_groups[0])) or {}
    trigs = [by_id[i] for i in (info.get("triggers") or ()) if i in by_id]
    recvs = [by_id[i] for i in (info.get("receivers") or ()) if i in by_id]
    trig_xy = (float(trigs[0]["x"]), float(trigs[0]["y"])) if trigs else None
    if not recvs:
        return "fb", trig_xy
    d_fb = min(math.hypot(sc["spawn"]["fb"][0] - float(r["x"]), sc["spawn"]["fb"][1] - float(r["y"])) for r in recvs)
    d_wg = min(math.hypot(sc["spawn"]["wg"][0] - float(r["x"]), sc["spawn"]["wg"][1] - float(r["y"])) for r in recvs)
    return ("fb" if d_fb >= d_wg else "wg"), trig_xy


def audit_four_axioms_level(
    level: int,
    *,
    bench_row: dict[str, Any] | None = None,
    min_delta_j: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Run 4-Axiom check (`check_decision_conflict_axioms`) for Mech I & Mech II on one training level."""
    cs.assert_not_holdout(level, allow_holdout=False)
    struct = audit_level_structure(level)
    out: dict[str, Any] = {"level": int(level), "structure": struct, "mech1": {}, "mech2": {}}

    # --- Mechanism I
    c1_a, c1_b = cs.paired_conflict_configs(level, "mech1", delays=s5.MECH1_PAIR_DELAYS, seed=seed)
    m1_recv = "wg" if c1_a.delayed_role == "fb" else "fb"
    m1_ax1_obs_eq = _check_axiom1_receiver_obs_offline(level, c1_a, c1_b, m1_recv)
    m1_j_orc = bench_row["mech1"]["best_oracle"] if bench_row and "mech1" in bench_row else None
    m1_j_nc = bench_row["mech1"]["strong"] if bench_row and "mech1" in bench_row else None
    m1_res = cs.check_decision_conflict_axioms(
        c1_a,
        c1_b,
        receiver_obs_a="equal" if m1_ax1_obs_eq else "obs_a",
        receiver_obs_b="equal" if m1_ax1_obs_eq else "obs_b",
        optimal_action_a="release_early" if struct["mech1_temporal_conflict"] else "same_latch",
        optimal_action_b="hold_80" if struct["mech1_temporal_conflict"] else "same_latch",
        j_oracle_comm=m1_j_orc,
        j_strong_no_comm=m1_j_nc,
        min_delta_j=min_delta_j,
    )
    out["mech1"] = {
        "structural_conflict": struct["mech1_temporal_conflict"],
        "receiver_role": m1_recv,
        "axioms": m1_res.axioms,
        "structural_axioms_123_pass": bool(
            m1_res.axioms["identical_receiver_obs"]
            and m1_res.axioms["distinct_sender_private_state"]
            and m1_res.axioms["divergent_optimal_actions"]
        ),
        "all_4_pass": bool(m1_res.passed),
        "delta_j_oracle": m1_res.delta_j_oracle,
        "reasons": list(m1_res.reasons),
    }

    # --- Mechanism II
    flip_g = tuple(struct["mech2_flip_group"])
    c2_a, c2_b = cs.paired_conflict_configs(level, "mech2", flip_groups=flip_g, seed=seed)
    m2_recv, trig_xy = _mech2_receiver_role_and_trigger(level, flip_g)
    m2_ax1_spawn = _check_axiom1_receiver_obs_offline(level, c2_a, c2_b, m2_recv)
    m2_ax1_trigger = (
        _check_axiom1_receiver_obs_offline(level, c2_a, c2_b, m2_recv, ego_override_xy=trig_xy)
        if trig_xy is not None
        else m2_ax1_spawn
    )
    m2_ax1_obs_eq = m2_ax1_spawn and m2_ax1_trigger
    m2_j_orc = bench_row["mech2"]["best_oracle"] if bench_row and "mech2" in bench_row else None
    m2_j_nc = bench_row["mech2"]["strong"] if bench_row and "mech2" in bench_row else None
    m2_res = cs.check_decision_conflict_axioms(
        c2_a,
        c2_b,
        receiver_obs_a="equal" if m2_ax1_obs_eq else "obs_a",
        receiver_obs_b="equal" if m2_ax1_obs_eq else "obs_b",
        optimal_action_a="pull_lever" if struct["mech2_spatial_conflict"] else "same",
        optimal_action_b="leave_lever" if struct["mech2_spatial_conflict"] else "same",
        j_oracle_comm=m2_j_orc,
        j_strong_no_comm=m2_j_nc,
        min_delta_j=min_delta_j,
    )
    out["mech2"] = {
        "structural_conflict": struct["mech2_spatial_conflict"],
        "flip_groups": list(flip_g),
        "receiver_role": m2_recv,
        "spawn_obs_identical": m2_ax1_spawn,
        "trigger_obs_identical": m2_ax1_trigger,
        "axioms": m2_res.axioms,
        "structural_axioms_123_pass": bool(
            m2_res.axioms["identical_receiver_obs"]
            and m2_res.axioms["distinct_sender_private_state"]
            and m2_res.axioms["divergent_optimal_actions"]
        ),
        "all_4_pass": bool(m2_res.passed),
        "delta_j_oracle": m2_res.delta_j_oracle,
        "reasons": list(m2_res.reasons),
    }
    return out


STRUCTURAL_NOTE = ("Structural assumptions, not measurements: 3 (optimal actions differ) follows from the structural label of the level; "
                   "4 is delta J itself. Not a basis for choosing levels.")


def audit_four_axioms_all(
    levels: Sequence[int] = dp.TRAIN_LEVELS,
    *,
    bench_report: dict[str, Any] | None = None,
    min_delta_j: float = 0.05,
) -> dict[str, Any]:
    """Run 4-Axiom verification across all requested training levels (zero holdout touch)."""
    for lv in levels:
        cs.assert_not_holdout(lv, allow_holdout=False)
    rows_by_lv = {int(r["level"]): r for r in (bench_report or {}).get("rows", ())}
    per_level = [
        audit_four_axioms_level(int(lv), bench_row=rows_by_lv.get(int(lv)), min_delta_j=min_delta_j)
        for lv in levels
    ]
    m1_struct = [x for x in per_level if x["mech1"]["structural_conflict"]]
    m2_struct = [x for x in per_level if x["mech2"]["structural_conflict"]]
    return {
        "note": STRUCTURAL_NOTE,
        "levels": per_level,
        "holdout_touched": [],
        "summary": {
            "total_levels": len(per_level),
            "mech1_structural_count": len(m1_struct),
            "mech1_axioms_123_pass": sum(1 for x in m1_struct if x["mech1"]["structural_axioms_123_pass"]),
            "mech1_all_4_pass": sum(1 for x in m1_struct if x["mech1"]["all_4_pass"]),
            "mech2_structural_count": len(m2_struct),
            "mech2_trigger_ax1_pass": sum(1 for x in m2_struct if x["mech2"]["trigger_obs_identical"]),
            "mech2_axioms_123_pass": sum(1 for x in m2_struct if x["mech2"]["structural_axioms_123_pass"]),
            "mech2_all_4_pass": sum(1 for x in m2_struct if x["mech2"]["all_4_pass"]),
        },
    }


def format_audit_markdown(report: dict[str, Any]) -> str:
    """Format a 4-Axiom or structural audit report as concise Markdown."""
    if "summary" in report and "levels" in report:
        s = report["summary"]
        lines = [
            "# Stage 0.5 Structural Assumptions (24 Train Levels, Zero Holdout Touch)",
            "",
            STRUCTURAL_NOTE,
            "",
            f"- Mech I candidate levels: `{s['mech1_structural_count']}` (assumptions 1-3 hold: `{s['mech1_axioms_123_pass']}`, and delta J above the minimum: `{s['mech1_all_4_pass']}`)",
            f"- Mech II candidate levels: `{s['mech2_structural_count']}` (assumptions 1-3 hold: `{s['mech2_axioms_123_pass']}`, and delta J above the minimum: `{s['mech2_all_4_pass']}`)",
            "",
            "| level | role/class | mech1 assumptions 1-3 | mech1 delta J | mech2 g* | mech2 assumptions 1-3 | mech2 delta J |",
            "|--:|---|--:|--:|---|--:|--:|",
        ]
        for x in report["levels"]:
            st = x["structure"]
            cls = "control" if st["is_control"] else ("coop" if (st["mech1_temporal_conflict"] or st["mech2_spatial_conflict"]) else "coop-none")
            m1, m2 = x["mech1"], x["mech2"]
            lines.append(
                f"| {x['level']} | {cls} | {'PASS' if m1['structural_axioms_123_pass'] else 'n/a'} | "
                f"{'PASS' if m1['all_4_pass'] else ('FAIL' if m1['delta_j_oracle'] is not None else 'pending')} | "
                f"{m2['flip_groups']} | {'PASS' if m2['structural_axioms_123_pass'] else 'n/a'} | "
                f"{'PASS' if m2['all_4_pass'] else ('FAIL' if m2['delta_j_oracle'] is not None else 'pending')} |"
            )
        return "\n".join(lines) + "\n"

    c = report["counts"]
    lines = [
        "# Stage 0.5 Structural Sidecar Audit (Zero Holdout Touch)",
        "",
        f"- Total: `{c['total']}` | Cooperative: `{c['cooperative']}` | Controls: `{c['controls']}`",
        f"- Mech I Temporal Conflict (`pusher`/`pulley`): `{c['mech1_temporal_conflict']}` | Latch-only: `{c['mech1_latch_only']}`",
        f"- Mech II Fog-Separated (`> 192px` at `R=6`): `{c['mech2_spatial_conflict']}` | No fog group: `{c['mech2_no_fog_group']}`",
        "",
        "| level | control | mech1 | fog groups (>192px) | selected g* | ref steps | H_L | default B_L |",
        "|--:|--:|--:|---|---|--:|--:|--:|",
    ]
    for r in report["levels"]:
        lines.append(
            f"| {r['level']} | {'yes' if r['is_control'] else 'no'} | {'yes' if r['mech1_temporal_conflict'] else 'no'} | "
            f"{r['fog_separated_groups']} | {r['mech2_flip_group']} | {r['ref_steps']} | {r['horizon']} | {r['default_active_budget']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("structure", "witness", "axioms"), default="structure")
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS))
    ap.add_argument("--flip-groups", type=int, nargs="*", default=None, help="explicit flip groups override for witness mode")
    ap.add_argument("--teachers", type=Path, nargs="*", default=[
        s5.ROOT / "checkpoints" / "stage05_v3",
        s5.ROOT / "experiments" / "stage05" / "teachers_v33_bases",
    ])
    ap.add_argument("--bench", type=Path, default=None, help="path to oracle_delta.json for empirical Axiom 4 verification")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=s5.ROOT / "experiments" / "stage05" / "audit")
    a = ap.parse_args()

    for lv in a.levels:
        cs.assert_not_holdout(lv, allow_holdout=False)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.mode == "structure":
        rep = audit_all_structure(a.levels)
        (a.out / "structure_audit.json").write_text(json.dumps(rep, indent=1))
        (a.out / "structure_audit.md").write_text(format_audit_markdown(rep))
        print(format_audit_markdown(rep))
        return 0

    if a.mode == "axioms":
        bench_rep = json.loads(a.bench.read_text()) if a.bench and a.bench.exists() else None
        rep = audit_four_axioms_all(a.levels, bench_report=bench_rep)
        (a.out / "axioms_audit.json").write_text(json.dumps(rep, indent=1))
        (a.out / "axioms_audit.md").write_text(format_audit_markdown(rep))
        print(format_audit_markdown(rep))
        return 0

    # witness mode
    torch.set_num_threads(1)

    async def _run_witnesses() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(max(1, a.jobs))

        async def _one(lv: int) -> dict[str, Any]:
            async with sem:
                res = await search_solvability_witness(
                    lv,
                    flip_groups=a.flip_groups,
                    teacher_roots=a.teachers,
                    count=a.count,
                )
                (a.out / f"level_{lv:02d}.json").write_text(json.dumps(res, separators=(",", ":")) + "\n")
                print(f"L{lv}: status={res['status']} groups={res['flip_groups']} sha256={res['states_sha256']}", flush=True)
                return res

        return list(await asyncio.gather(*[_one(lv) for lv in a.levels]))

    results = asyncio.run(_run_witnesses())
    (a.out / "witness_summary.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
