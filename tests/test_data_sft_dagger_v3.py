"""Comprehensive tests for SEMA v3.1 Stage 1 & Stage 2 (`data-sft`).

Covers:
  1. `tools/gen_teacher_data.py`:
     - Strict holdout guard (refuses all 8 holdout levels `{10, 13, 14, 18, 22, 25, 29, 32}`).
     - Safe advantage-threshold exploration (`{c : A_teacher(s_t, c) >= -delta_safe}`, `T in [0.4, 0.7]`)
       while SFT label is ALWAYS greedy optimal `c* = argmax_c pi_teacher(c | s_t^i)`.
     - 100%-aligned single-line CoT (`role@c,r [haz:...] aim:<subgoal>@c,r`), 0% airborne `go:?`,
       and 100% consistency with `c*` and canonical `CCG-10` strings.
     - Length-mixed `L0-L3` message formatting & tier inference across 6 primitives.
     - Anti-hallucination silent negatives (at exit door, unblocked, duplicate active queue task,
       false `DONE`/`READY` without group transition, false `RELEASE` without traversal).
     - Counterfactual twin branches (`deliver` vs `drop` from exact `snap_t`) with bit-identical
       receiver visual history `o_{<=t}^j` and 100% `mech_validator.py` physical verification.
     - Direct wiring to `conflict_scenarios.py`, `dag_pbrs.py`, and `teacher_obs.py`.
  2. `tools/pack_sft.py` & `tools/train_sft.py`:
     - Multi-turn trajectory packing (`M=16` steps/chunk, KV-cache/prefix-cache aligned, `history=1`
       -> 4 images per active step window, uniform `[Global_t (448x320), Ego_t (256x256)]`).
     - Paired baseline modes (`sema`, `no_comm`, `equal_compute_no_comm`).
     - Native `CCG-10` 2-branch token trie labeller (`Labeller(action_space="ccg10")`), `L0-L3`
       `<msg>` loss weighting, silent-negative weighting, and single-pass loss over the windows of a chunk.
  3. `tools/dagger_rewind.py`:
     - 20-step `snapshot.js` ring buffer synced with `TaskQueue` & history.
     - All 4 failure triggers (`pool_death`, `softlock`, `dag_corridor_deviation`, `stall_no_help > 25`).
     - Rewind `snap_{t-12}` + 30-step native `CCG-10` teacher takeover + `mech_validator.py` check.
     - 2-round shard merging into SFT dataset with deduplication & holdout guard.
  4. `tools/sft_eval.py` & `tools/counterfactual.py`:
     - Closed-form `CCG-10` 2-branch action probabilities (`ccg10_action_probs_from_fn`).
     - Same-snapshot dual-scale `[Global_t, Ego_t]` counterfactual `Delta P` evaluation, bit-identity
       enforcement, Stage 2 `+50%` gate check, and `mech_validator.py` grounding audit.
"""

from __future__ import annotations

import copy
import io
import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import counterfactual as cf  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import dagger_rewind as dr  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import mech_validator as mv  # noqa: E402
import pack_sft as ps  # noqa: E402
import sema_format as sf  # noqa: E402
import sft_eval as se_eval  # noqa: E402
import sidecar_events as se  # noqa: E402
import teacher_obs as tobs  # noqa: E402
import train_sft as ts  # noqa: E402


# ------------------------------------------------------------------ deterministic fixtures & mock env

def _make_jpeg(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _make_level5_sidecar() -> dict[str, Any]:
    return se.load_sidecar(5)


class MockSnapshotEnv:
    """Deterministic in-memory simulator implementing both `RolloutEnvAdapter` and `RingSnapshotEnv`."""

    def __init__(self, level: int = 5):
        self.level = level
        self.t = 0
        self.fb_pos = [420.0, 660.0]   # near group 3 trigger / platform
        self.wg_pos = [820.0, 860.0]   # near group 3 / group 2 side
        self.groups = {"0": 0, "2": 0, "3": 0}
        self.fb_dying = False
        self.wg_dying = False
        self.ended = False
        self.door1_prog = 0.0
        self.door2_prog = 0.0
        self.death_at_x_lt: float | None = None
        self.activate_group2_when_wg_moves_left: bool = True
        self._named: dict[str, dict[str, Any]] = {}
        self._ring: list[dict[str, Any]] = []

    def _state_copy(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "fb_pos": list(self.fb_pos),
            "wg_pos": list(self.wg_pos),
            "groups": dict(self.groups),
            "fb_dying": self.fb_dying,
            "wg_dying": self.wg_dying,
            "ended": self.ended,
            "door1_prog": self.door1_prog,
            "door2_prog": self.door2_prog,
        }

    def _apply_copy(self, st: dict[str, Any]) -> None:
        self.t = st["t"]
        self.fb_pos = list(st["fb_pos"])
        self.wg_pos = list(st["wg_pos"])
        self.groups = dict(st["groups"])
        self.fb_dying = st["fb_dying"]
        self.wg_dying = st["wg_dying"]
        self.ended = st["ended"]
        self.door1_prog = st["door1_prog"]
        self.door2_prog = st["door2_prog"]

    def save_snapshot(self, key: str) -> dict[str, Any]:
        self._named[key] = self._state_copy()
        return {"key": key, "t": self.t}

    def load_snapshot(self, key: str) -> bool:
        if key not in self._named:
            return False
        self._apply_copy(self._named[key])
        return True

    def drop_snapshot(self, key: str) -> None:
        self._named.pop(key, None)

    def push_ring(self, max_len: int = 20) -> int:
        self._ring.append(self._state_copy())
        while len(self._ring) > max_len:
            self._ring.pop(0)
        return len(self._ring)

    def restore_ring(self, steps_ago: int) -> bool:
        idx = len(self._ring) - 1 - int(steps_ago)
        if idx < 0 or idx >= len(self._ring):
            return False
        self._apply_copy(self._ring[idx])
        return True

    def clear_ring(self) -> None:
        self._ring.clear()

    def capture_dual_frames(self, role: str) -> tuple[bytes, bytes]:
        # Deterministic pixels depending ONLY on visible role's own pos + groups (partner occluded!)
        pos = self.fb_pos if role == "fb" else self.wg_pos
        c0 = int(pos[0]) % 200
        c1 = int(pos[1]) % 200
        c2 = 50 + 40 * sum(self.groups.values())
        return _make_jpeg(gtd.GLOBAL_SIZE, (c0, c1, c2)), _make_jpeg(gtd.EGO_SIZE, (c2, c0, c1))

    def get_step_record(self) -> dict[str, Any]:
        term = "death" if (self.fb_dying or self.wg_dying) else ("success" if self.ended else None)
        return {
            "state": {
                "game_state": {
                    "player": {"x": self.fb_pos[0], "y": self.fb_pos[1], "alive": not self.fb_dying},
                    "watergirl": {"x": self.wg_pos[0], "y": self.wg_pos[1], "alive": not self.wg_dying},
                    "fireboy_distance_to_goal": 0.5 if self.door1_prog > 0 else 20.0,
                    "watergirl_distance_to_goal": 0.5 if self.door2_prog > 0 else 20.0,
                }
            },
            "mechanisms": {
                "v": 2,
                "ended": self.ended,
                "terminal": term,
                "groups": dict(self.groups),
                "devices": [],
                "doors": {
                    "door1": {"open": self.door1_prog > 0, "up": self.door1_prog >= 1.0, "prog": self.door1_prog, "x": 948.0, "y": 548.0},
                    "door2": {"open": self.door2_prog > 0, "up": self.door2_prog >= 1.0, "prog": self.door2_prog, "x": 304.0, "y": 548.0},
                },
                "chars": {
                    "fb": {"x": self.fb_pos[0], "y": self.fb_pos[1], "vx": 0.0, "vy": 0.0, "grounded": True,
                           "prohibitJump": False, "dying": self.fb_dying, "dead": self.fb_dying},
                    "wg": {"x": self.wg_pos[0], "y": self.wg_pos[1], "vx": 0.0, "vy": 0.0, "grounded": True,
                           "prohibitJump": False, "dying": self.wg_dying, "dead": self.wg_dying},
                },
            },
        }

    def step(self, action_fb: int, action_wg: int) -> dict[str, Any]:
        delta_x = {0: 0.0, 1: -32.0, 2: 32.0, 3: -16.0, 4: 16.0, 5: 0.0, 6: -32.0, 7: 32.0, 8: -24.0, 9: 24.0}
        self.fb_pos[0] = max(32.0, min(1216.0, self.fb_pos[0] + delta_x[action_fb]))
        self.wg_pos[0] = max(32.0, min(1216.0, self.wg_pos[0] + delta_x[action_wg]))
        if self.death_at_x_lt is not None and self.fb_pos[0] < self.death_at_x_lt:
            self.fb_dying = True
        # Level 5 group 2 trigger (lever/pusher) lives near (812, 472) in sidecar; check proximity
        sc = _make_level5_sidecar()
        trigs_g2 = [d for d in sc["devices"] if str(d.get("group")) == "2" and d.get("role") == "trigger"]
        if self.activate_group2_when_wg_moves_left and trigs_g2:
            tx, ty = float(trigs_g2[0]["x"]), float(trigs_g2[0]["y"])
            if abs(self.wg_pos[0] - tx) <= 64.0 and abs(self.wg_pos[1] - ty) <= 64.0:
                self.groups["2"] = 1
        self.t += 1
        return self.get_step_record()


class FakeCCG10Tokenizer:
    """Fast deterministic tokenizer with 1-token `</think>`, `\\n\\n`, `<|im_end|>`, and clean CCG-10 tokenization."""

    def __init__(self):
        self.pad_token_id = 0
        # Build token table with exact multi-char markers + single-char ASCII fallback
        vocab = [
            "<pad>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n\n",
            "<|action_start|>", "<|action_end|>", "<msg>", "</msg>", " ;", " W", " A", " D",
            "0", " ", ";", "\n",
        ]
        for ch in [chr(i) for i in range(32, 127)]:
            if ch not in vocab:
                vocab.append(ch)
        self._id_to_str = list(vocab)
        self._str_to_id = {s: i for i, s in enumerate(self._id_to_str)}
        # Greedy longest-match token list
        self._ordered = sorted(self._str_to_id.keys(), key=len, reverse=True)

    def __len__(self) -> int:
        return len(self._id_to_str)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok in self._ordered:
                if tok and text.startswith(tok, i):
                    ids.append(self._str_to_id[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(self._str_to_id[" "])
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id_to_str[i] for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._str_to_id.get(tok, -1)


class FakeProcessor:
    """Minimal HF-like processor rendering chat messages with dual images to tensors."""

    def __init__(self):
        self.tokenizer = FakeCCG10Tokenizer()

    def apply_chat_template(self, msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False):
        chunks = []
        n_imgs = 0
        for m in msgs:
            role = m["role"]
            c = m["content"]
            if isinstance(c, list):
                txt_parts = []
                for p in c:
                    if p["type"] == "image":
                        n_imgs += 1
                        txt_parts.append("<IMG>")
                    else:
                        txt_parts.append(p["text"])
                body = "".join(txt_parts)
            else:
                body = str(c)
            chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        ids = self.tokenizer.encode("".join(chunks), add_special_tokens=False)
        t_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": t_ids,
            "attention_mask": torch.ones_like(t_ids),
            "image_grid_thw": torch.tensor([[1, 20, 28]] * max(1, n_imgs), dtype=torch.long),
        }


# ------------------------------------------------------------------ 1. Stage 1 data generator tests

def test_strict_holdout_guard_all_modules():
    for lv in (10, 13, 14, 18, 22, 25, 29, 32):
        with pytest.raises(PermissionError):
            gtd.assert_train_level(lv)
        with pytest.raises(PermissionError):
            gtd.DataGenConfig(levels=(lv,)).validate()
        with pytest.raises(PermissionError):
            dr.DaggerConfig(levels=(lv,)).validate()
        with pytest.raises(PermissionError):
            ps.pack_trajectories([{
                "id": f"L{lv}/e/fb/0", "level": lv, "episode": "e", "role": "fb", "t": 0,
                "current": {"global_image": "a.jpg", "ego_image": "b.jpg", "extra": ""},
                "action": ccg10.ccg10_string(0), "ccg10_id": 0, "cot": "fb@1,1 aim:hold@1,1",
            }])
    assert len(gtd.TRAIN_LEVELS) == 24
    assert not (set(gtd.TRAIN_LEVELS) & set(gtd.HOLDOUT_LEVELS))


def test_safe_advantage_exploration_and_greedy_label():
    # Action 2 is optimal (A=0), action 4 is safe (A=-0.15 >= -0.25), action 7 is unsafe (A=-1.5 < -0.25)
    probs = [0.01, 0.01, 0.60, 0.01, 0.30, 0.01, 0.01, 0.03, 0.01, 0.01]
    advs = [-2.0, -2.0, 0.0, -2.0, -0.15, -2.0, -2.0, -1.5, -2.0, -2.0]
    rng = random.Random(42)
    exec_seen = set()
    for _ in range(100):
        c_exec, c_star, safe_set = gtd.select_safe_action(probs, advs, delta_safe=0.25, temperature=0.6, rng=rng)
        assert c_star == 2                           # SFT label is ALWAYS greedy optimal c*
        assert safe_set == [2, 4]                    # only actions with A >= -delta_safe
        assert c_exec in (2, 4)                      # unsafe actions NEVER executed
        exec_seen.add(c_exec)
    assert exec_seen == {2, 4}                       # explores within safe set


def test_cot_100pct_alignment_zero_go_question_and_mirror():
    for aid in range(10):
        for role in ("fb", "wg"):
            for mirror in (False, True):
                cot = gtd.build_aligned_cot(5, role, (420.0, 660.0), aid, target_pos=(600.0, 660.0), mirror=mirror)
                assert "\n" not in cot
                assert "go:?" not in cot
                eff_aid = ccg10.mirror_action_id(aid) if mirror else aid
                ok, reason = gtd.verify_cot_ccg10_alignment(cot, eff_aid, ccg10.ccg10_string(eff_aid))
                assert ok, f"failed for aid={aid}, mirror={mirror}: {reason}"
                parsed = gtd.parse_v3_cot(cot)
                assert parsed is not None and parsed["role"] == role
                # Ensure vision-env's sema_format parser also parses it cleanly!
                sf_parsed = sf.parse_spatial_cot(cot)
                assert sf_parsed is not None and sf_parsed["role"] == role


def test_l0_to_l3_message_tiers_and_primitives():
    rng = random.Random(7)
    hdr = gtd.build_comm_header("HOLD", color="green", obj="platform", cell=(5, 4))
    assert hdr == "HOLD green platform @5,4"
    msgs = {tier: gtd.format_tiered_message(hdr, tier, rng) for tier in gtd.MSG_TIERS}
    assert msgs["L0"] == hdr
    assert gtd.infer_msg_tier(msgs["L0"]) == "L0"
    assert gtd.infer_msg_tier(msgs["L1"]) == "L1"
    assert gtd.infer_msg_tier(msgs["L2"]) == "L2"
    assert gtd.infer_msg_tier(msgs["L3"]) == "L3"
    assert len(msgs["L0"]) < len(msgs["L1"]) < len(msgs["L2"]) < len(msgs["L3"])
    # Every tiered message parses cleanly with both mech_validator and sema_format
    for tier, m in msgs.items():
        assert mv.parse_msg_header(m) is not None, f"mech_validator failed on {tier}: {m}"
        assert sf.parse_header(m) is not None, f"sema_format failed on {tier}: {m}"


def test_anti_hallucination_silent_negatives():
    sc = _make_level5_sidecar()
    env = MockSnapshotEnv(5)

    # 1. At exit door -> MUST suppress
    env.door1_prog = 0.25
    sup, neg = gtd.should_suppress_message("fb", "NEED green platform @5,4", env.get_step_record(), sidecar=sc)
    assert sup and neg == "at_exit"
    env.door1_prog = 0.0

    # 2. Unblocked (too far from platform@672,624) -> MUST suppress
    env.fb_pos = [100.0, 850.0]
    sup, neg = gtd.should_suppress_message("fb", "NEED green platform @5,4", env.get_step_record(), sidecar=sc)
    assert sup and neg == "unblocked"

    # 3. Duplicate active task -> MUST suppress
    env.fb_pos = [640.0, 624.0]
    open_tasks = {1: {"from": "fb", "header": "NEED green platform @5,4", "msg": "NEED green platform @5,4"}}
    sup, neg = gtd.should_suppress_message("fb", "NEED green platform @5,4", env.get_step_record(), open_tasks=open_tasks, sidecar=sc)
    assert sup and neg == "duplicate_task"

    # 4. No mech_validator state transition -> forbid DONE / READY
    rec = env.get_step_record()
    sup, neg = gtd.should_suppress_message(
        "wg", "DONE #1", rec, sidecar=sc, steps_so_far=[rec], emit_step=0, task_info={"group": "2"}
    )
    assert sup and neg == "false_done_suppressed"

    # 5. No traversal -> forbid RELEASE
    sup, neg = gtd.should_suppress_message(
        "fb", "RELEASE #1", rec, sidecar=sc, steps_so_far=[rec], emit_step=0,
        task_info={"group": "2", "zone": {"x": 700.0, "y": 624.0, "side_before": "left"}},
    )
    assert sup and neg == "false_release_suppressed"


def test_stage05_and_conflict_wiring(tmp_path):
    import train_teacher as tt

    cfg = gtd.DataGenConfig(levels=(5,), max_steps_per_ep=4)
    ccfg = gtd.sample_conflict_config(5, cfg, random.Random(1), mechanism="mech1")
    assert isinstance(ccfg, cs.ConflictConfig) and ccfg.level == 5 and ccfg.occlude_partner
    env = MockSnapshotEnv(5)
    rec = env.get_step_record()
    wp, kind = gtd.resolve_dag_waypoint(5, "fb", rec)
    assert wp is not None and len(wp) == 2 and kind is not None
    obs = gtd.build_teacher_actor_obs(5, "fb", rec, step=0, conflict_cfg=ccfg)
    assert obs.shape == (tobs.ACTOR_OBS_DIM,)
    mask = gtd.compute_teacher_safety_mask(5, "fb", rec)
    assert len(mask) == 10 and any(mask)

    # End-to-end rollout wired to a live Stage 0.5 TeacherPolicy (OracleCommMLPActor)
    actor = tt.OracleCommMLPActor(obs_dim=tobs.ACTOR_OBS_DIM, hidden_dim=tobs.HIDDEN_DIM)
    tpol = tt.TeacherPolicy(actor=actor, mode="oracle_comm", device="cpu")
    tfn = gtd.make_teacher_policy_fn(tpol, 5, conflict_cfg=ccfg, max_steps=10)
    ep_res = gtd.collect_episode_from_env(
        env, tfn, episode="ep_live_teacher", sidecar=_make_level5_sidecar(),
        frames_dir=tmp_path / "live_frames", cfg=cfg, seed=42, conflict=ccfg.to_dict(),
        collect_twins=False,
    )
    assert ep_res["n_steps"] == 4
    assert len(ep_res["samples"]) == 8
    for s in ep_res["samples"]:
        ok, reason = gtd.verify_cot_ccg10_alignment(s["cot"], s["ccg10_id"], s["action"])
        assert ok, reason
        assert "go:?" not in s["cot"]


def test_counterfactual_twin_branch_bit_identical_and_mech_validated(tmp_path):
    sc = _make_level5_sidecar()
    # Place FB right next to group 2 platform@672,624 (cell 5,4); place WG 64px to the right of group 2 trigger
    trig_g2 = next(d for d in sc["devices"] if str(d.get("group")) == "2" and d.get("role") == "trigger")
    env = MockSnapshotEnv(5)
    env.fb_pos = [640.0, 624.0]
    env.wg_pos = [float(trig_g2["x"]) + 96.0, float(trig_g2["y"])]

    def teacher_fn(role: str, rec: dict, q: sf.TaskQueue, t: int):
        probs = [0.01] * 10
        comm_id = 0
        if role == "wg":
            if q.open:
                # Deliver branch: WG walks LEFT (1=RUN_L) onto trigger and sends ACK
                probs[1] = 0.91
                comm_id = 5  # ACK
            else:
                # Drop branch: WG walks RIGHT (2=RUN_R) ignoring trigger
                probs[2] = 0.91
        else:
            probs[0] = 0.91  # FB waits
        return {"action_probs": probs, "comm_id": comm_id}

    base_q = sf.TaskQueue()
    twin = gtd.generate_counterfactual_twin(
        env,
        teacher_fn,
        twin_id="twin_001",
        episode="ep_0001",
        trigger_step=10,
        sender="fb",
        msg_a="NEED green platform @5,4: stuck here",
        msg_b=None,
        base_queue=base_q,
        receiver_history=[],
        receiver_history_hashes=[],
        sidecar=sc,
        frames_dir=tmp_path / "twins",
        seed=123,
        fork_horizon=8,
    )
    assert twin is not None
    assert twin.frames_bit_identical is True
    assert twin.receiver_frame_hashes_a == twin.receiver_frame_hashes_b
    assert twin.validation_a["valid"] is True
    assert twin.validation_a["stages"]["mechanism_transition"] is True
    assert twin.validation_a["stages"]["actor_attribution"] is True
    assert twin.action_diverged is True

    # Write shards & verify audit summary
    summary = gtd.write_dataset_shards(tmp_path / "out", twin.samples_a + twin.samples_b, [twin])
    assert summary["holdout_touched"] == 0
    assert summary["cot_ccg10_aligned_rate"] == 1.0
    assert summary["airborne_go_q_rate"] == 0.0
    assert summary["twin_pairs"] == 1


# ------------------------------------------------------------------ 2. Trajectory packing & SFT tests

def _make_dual_episode_rows(tmp_path: Path, n_steps: int = 20, level: int = 5) -> list[dict[str, Any]]:
    fdir = tmp_path / "frames"
    fdir.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    hist: list[dict[str, Any]] = []
    for t in range(n_steps):
        gp = fdir / f"{t:04d}_fb_global.jpg"
        ep = fdir / f"{t:04d}_fb_ego.jpg"
        gp.write_bytes(_make_jpeg(gtd.GLOBAL_SIZE, (t * 10 % 255, 20, 30)))
        ep.write_bytes(_make_jpeg(gtd.EGO_SIZE, (30, t * 10 % 255, 40)))
        aid = t % 10
        cot = gtd.build_aligned_cot(level, "fb", (400.0, 600.0), aid)
        msg = "NEED green platform @5,4: stuck here" if t == 5 else None
        extra = "Open tasks:\n#1 NEED green platform @5,4 (from Watergirl)" if t == 6 else ""
        r = gtd.build_sft_sample(
            sample_id=f"L{level:02d}/ep1/fb/{t:04d}",
            level=level,
            episode="ep1",
            role="fb",
            t=t,
            seed=100,
            global_image=str(gp),
            ego_image=str(ep),
            extra=extra,
            history=hist[-1:],
            c_star=aid,
            c_exec=aid,
            cot=cot,
            msg=msg,
            msg_tier="L1" if msg else None,
            comm_primitive="NEED" if msg else "NONE",
            is_silent_negative=(t == 10),
            negative_type="at_exit" if t == 10 else None,
        )
        rows.append(r)
        hist.append({
            "t": t, "global_image": str(gp), "ego_image": str(ep), "image": str(gp),
            "extra": extra, "action": r["action"], "ccg10_id": aid, "msg": msg, "cot": cot,
        })
    return rows


def test_multi_turn_trajectory_packing_and_paired_modes(tmp_path):
    rows = _make_dual_episode_rows(tmp_path, n_steps=20, level=5)

    # M=16 packing -> 2 chunks (16 steps + 4 steps), history=1 -> 4 images per active window
    sema_chunks = ps.pack_trajectories(rows, chunk_size=16, history_window=1, mode="sema")
    assert len(sema_chunks) == 2
    assert sema_chunks[0]["chunk_size"] == 16
    assert sema_chunks[1]["chunk_size"] == 4
    assert sema_chunks[0]["dual_scale"] is True
    assert sema_chunks[0]["images_per_turn"] == 2
    assert sema_chunks[0]["active_window_images"] == 4
    # Chunk 1 has step 15 as its prefix_step so step 16 has history=1 (4 images!)
    assert len(sema_chunks[1]["prefix_steps"]) == 1
    assert sema_chunks[1]["prefix_steps"][0]["t"] == 15

    # Paired baseline modes: no_comm & equal_compute_no_comm
    nocomm_chunks = ps.pack_trajectories(rows, chunk_size=16, history_window=1, mode="no_comm")
    eq_chunks = ps.pack_trajectories(rows, chunk_size=16, history_window=1, mode="equal_compute_no_comm")
    for ch in nocomm_chunks + eq_chunks:
        assert ch["comm_prompt"] is False
        for st in ch["steps"]:
            assert st["msg"] is None
            assert st["extra"] == ""
    # equal_compute_no_comm adds non-communicative compute padding when sema had a message (t=5)
    assert ps.EQUAL_COMPUTE_PAD in eq_chunks[0]["steps"][5]["cot"]
    assert ps.EQUAL_COMPUTE_PAD not in nocomm_chunks[0]["steps"][5]["cot"]


def test_train_sft_ccg10_labeller_packed_dataset_and_loss(tmp_path):
    rows = _make_dual_episode_rows(tmp_path, n_steps=4, level=5)
    chunks = ps.pack_trajectories(rows, chunk_size=4, history_window=1, mode="sema")
    proc = FakeProcessor()
    lab = ts.Labeller(
        proc.tokenizer,
        action_mask=True,
        action_space="ccg10",
        msg_tier_weights={"L0": 1.0, "L1": 1.5, "L2": 1.2, "L3": 0.8},
        silent_neg_weight=1.3,
    )
    assert lab.ccg10_gate is not None
    assert lab.ccg10_gate.trie.max_branches_per_action() == 2

    ds = ts.PackedTrajectoryDataset(chunks, proc, lab, dual_scale=True)
    item = ds[0]
    assert int(item["num_turns"]) == 4
    assert item["packed_positions"].shape == item["target_ids"].shape
    assert item["mask_ids"].shape[0] == item["target_ids"].shape[0]
    # One window per step, each with the turn before it: 1 + 2 + 2 + 2 turns (the episode starts here) of 2 images
    assert item["input_ids"].shape[0] == 4 and sorted(set(item["packed_rows"].tolist())) == [0, 1, 2, 3]
    assert int(item["image_grid_thw"].shape[0]) == 14

    # Dummy LM forward + single-pass loss over all windows
    vocab_size = len(proc.tokenizer)

    class DummyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, 16)
            self.head = torch.nn.Linear(16, vocab_size)

        def forward(self, input_ids, logits_to_keep=None, **kw):
            h = self.emb(input_ids)
            if logits_to_keep is not None:
                h = h[:, logits_to_keep if isinstance(logits_to_keep, torch.Tensor) else slice(-logits_to_keep, None), :]
            logits = self.head(h)
            return type("Out", (), {"logits": logits})()

    model = DummyLM()
    loss_bs1 = ts.batch_loss(model, item, loss_norm="active")
    assert torch.isfinite(loss_bs1) and loss_bs1.item() > 0.0
    loss_bs1.backward()

    # Batch size 2 via collate
    batch2 = ts.make_collate(0)([item, copy.deepcopy(item)])
    loss_bs2 = ts.batch_loss(model, batch2, loss_norm="all")
    assert torch.isfinite(loss_bs2) and loss_bs2.item() > 0.0
    assert loss_bs2.item() == pytest.approx(ts.batch_loss(model, item, loss_norm="all").item(), rel=1e-6)     # two of the same


# ------------------------------------------------------------------ 3. Stage 2 DAgger snapshot-rewind tests

def test_dagger_failure_detector_all_4_triggers():
    sc = _make_level5_sidecar()
    det = dr.FailureDetector(5, sidecar=sc, corridor_threshold_px=200.0, corridor_persist=3, stall_steps=25)
    env = MockSnapshotEnv(5)

    # 1. Pool death
    env.fb_dying = True
    t1 = det.update(5, env.get_step_record())
    assert t1 is not None and t1.trigger_type == "pool_death"
    env.fb_dying = False
    det.reset()

    # 2. Softlock (sidecar rule on level 5: fb_below_ledge_after_blue -> fb in [0, 640, 720, 928] & group 3 == 1)
    if sc.get("softlocks"):
        rule = sc["softlocks"][0]
        x0, y0, x1, y1 = rule["region"]
        if rule["role"] == "fb":
            env.fb_pos = [(x0 + x1) / 2, (y0 + y1) / 2]
        else:
            env.wg_pos = [(x0 + x1) / 2, (y0 + y1) / 2]
        for g, v in (rule.get("groups") or {}).items():
            env.groups[str(g)] = int(v)
        fired = None
        for step_i in range(int(rule.get("persist", 1)) + 2):
            fired = det.update(step_i, env.get_step_record())
            if fired is not None:
                break
        assert fired is not None and fired.trigger_type == "softlock"
        det.reset()

    # 3. DAG corridor deviation > threshold
    det_corr = dr.FailureDetector(
        5, sidecar=sc, corridor_threshold_px=100.0, corridor_persist=3,
        dag_dist_fn=lambda lv, role, rec: 350.0 if role == "fb" else 10.0,
    )
    fired = None
    for step_i in range(5):
        fired = det_corr.update(step_i, env.get_step_record())
        if fired is not None:
            break
    assert fired is not None and fired.trigger_type == "dag_corridor_deviation"

    # 4. Stall > 25 steps without help request
    env2 = MockSnapshotEnv(5)
    det_stall = dr.FailureDetector(
        5, sidecar=sc, stall_steps=25, dag_dist_fn=lambda lv, role, rec: 10.0,
    )
    fired = None
    for step_i in range(30):
        fired = det_stall.update(step_i, env2.get_step_record(), emitted_msgs={"fb": None, "wg": None})
        if fired is not None:
            break
    assert fired is not None and fired.trigger_type == "stall_no_help" and step_i == 26


def test_dagger_rewind_takeover_and_shard_merge(tmp_path):
    sc = _make_level5_sidecar()
    env = MockSnapshotEnv(5)
    env.fb_pos = [600.0, 660.0]
    env.death_at_x_lt = 120.0   # VLM walks left into death trap

    def bad_vlm(role, rec, q, t):
        return (1, None) if role == "fb" else (0, None)  # FB runs left -> dies around t=15

    def safe_teacher(role, rec, q, t):
        """FB stops at the lever (424, 660) and pulls it: alive at the time of the death, and one mechanism step further."""
        x = rec["mechanisms"]["chars"]["fb"]["x"]
        if role == "fb" and abs(x - 424.0) <= 24.0:
            env.groups["3"] = 1
        probs = [0.01] * 10
        probs[1 if role == "fb" and x > 440.0 else 0] = 0.91
        return {"action_probs": probs, "comm_id": 0}

    cfg = dr.DaggerConfig(
        round_idx=1,
        levels=(5,),
        ring_capacity=20,
        rewind_steps=12,
        recovery_steps=28,
        max_vlm_steps=40,
        max_rewinds_per_ep=1,
    )
    res = dr.run_dagger_episode(
        env, bad_vlm, safe_teacher,
        episode="ep_dag1", sidecar=sc, frames_dir=tmp_path / "frames",
        cfg=cfg, seed=7, dag_dist_fn=lambda lv, r, rec: 10.0,
    )
    assert res["vlm_outcome"] == "pool_death"
    assert res["num_triggers"] == 1
    seg = res["segments"][0]
    assert seg.rewind_steps_actual == 12
    assert (seg.teacher_outcome, seg.reject_reasons) == ("recovered", [])
    assert seg.checks["new_nodes"] == ["group3_on"] and seg.checks["trigger_detail"]["steps_past_death"] > 0
    assert seg.teacher_steps == 28
    assert len(res["recovery_samples"]) == 28 * 2  # both roles recorded with dual-scale + aligned CoT

    # Write base + recovery shard & merge
    base_rows = _make_dual_episode_rows(tmp_path, n_steps=4, level=5)
    base_j = tmp_path / "base.jsonl"
    rec_j = tmp_path / "dagger_r1.jsonl"
    merged_j = tmp_path / "merged.jsonl"
    base_j.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n")
    rec_j.write_text("\n".join(json.dumps(r) for r in res["recovery_samples"]) + "\n")

    summary = dr.merge_recovery_shards(base_j, [rec_j], merged_j)
    assert summary["base_samples"] == 4
    assert summary["recovery_samples"] == 56
    assert summary["total_samples"] == 60
    assert summary["holdout_touched"] == 0


def _idle_vlm(role, rec, q, t):
    return 0, None


def _right_teacher(role, rec, q, t):
    return {"action_probs": [0.91 if a == 2 else 0.01 for a in range(10)], "comm_id": 0}


def test_dagger_goes_on_from_the_teachers_state(tmp_path):
    """A second failure right after a takeover must not rewind into the branch that was given up."""
    seen_open, far = [], [0.0]
    env = MockSnapshotEnv(5)

    def teacher(role, rec, q, t):
        """Back in the corridor, and a mechanism step in each takeover."""
        far[0] = 0.0
        env.groups["0" if t < 28 else "2"] = 1
        return _right_teacher(role, rec, q, t)

    def vlm(role, rec, q, t):
        far[0] = 999.0                                                  # off the corridor all the time: fails every 5 steps
        seen_open.append((t, len(q.open)))
        return 0, "NEED red platform @3,3" if (t, role) == (0, "fb") else None

    cfg = dr.DaggerConfig(levels=(5,), recovery_steps=28, max_vlm_steps=80, max_rewinds_per_ep=2)
    res = dr.run_dagger_episode(
        env, vlm, teacher, episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path,
        cfg=cfg, seed=7, dag_dist_fn=lambda lv, r, rec: far[0],
        conflict=cs.ConflictConfig(level=5, mechanism="mech1", private_delay_fb=25, delayed_role="fb"))
    first, second = res["segments"]
    assert (first.trigger.t, first.rewind_to_t, first.teacher_steps) == (5, 0, 28)
    assert (second.trigger.t, second.rewind_to_t) == (33, 28)
    assert (first.checks["new_nodes"], second.checks["new_nodes"]) == (["group0_on"], ["group2_on"])
    ids = [s["id"] for s in res["recovery_samples"]]
    assert len(set(ids)) == len(ids) == 2 * 2 * 28
    assert {s["conflict"]["tau_priv"] for s in res["recovery_samples"]} == {25}
    assert dict(seen_open)[4] == 1 and dict(seen_open)[28] == 0      # the queue goes back with the game


def test_dagger_success_of_the_teacher_is_not_the_vlms(tmp_path):
    env = MockSnapshotEnv(5)
    step = env.step

    def step_to_success(a_fb, a_wg):
        rec = step(a_fb, a_wg)
        if env.t >= 10:
            rec = {**rec, "mechanisms": {**rec["mechanisms"], "terminal": "success"}}
        return rec

    env.step = step_to_success
    res = dr.run_dagger_episode(
        env, _idle_vlm, _right_teacher, episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path,
        cfg=dr.DaggerConfig(levels=(5,)), seed=7, dag_dist_fn=lambda lv, r, rec: 999.0)
    assert res["segments"][0].teacher_outcome == "success"
    assert res["segments"][0].reject_reasons == [] and len(res["recovery_samples"]) == 2 * 10
    assert (res["vlm_outcome"], env.t) == ("dag_corridor_deviation", 10)


# What counts as a recovery (user decision): nobody died, the trigger is gone, and the pair is further than at the snapshot.

def _rec(fb=(420.0, 660.0), wg=(820.0, 860.0), groups=None, **fb_flags):
    env = MockSnapshotEnv(5)
    env.fb_pos, env.wg_pos = list(fb), list(wg)
    env.groups.update(groups or {})
    rec = env.get_step_record()
    rec["mechanisms"]["chars"]["fb"].update(fb_flags)
    return rec


def _resolved(kind, states, *, t=5, role="fb", first_t=0, detail=None, **kw):
    return dr.trigger_resolved(dr.FailureTrigger(kind, t, role, detail or {}), states, first_t, cfg=dr.DaggerConfig(levels=(5,)),
                               level=5, sidecar=_make_level5_sidecar(), **kw)[0]


def test_trigger_resolved_after_a_pool_death():
    air, ground = _rec(grounded=False), _rec()
    assert _resolved("pool_death", [air] * 5 + [ground])
    assert not _resolved("pool_death", [ground] * 5)                    # stopped before the moment of the death
    assert not _resolved("pool_death", [ground] * 5 + [air] * 3)        # beyond it, but still in the air: may fall in yet
    assert _resolved("pool_death", [ground] * 5 + [air, ground, air])
    assert not _resolved("pool_death", [ground] * 7 + [_rec(dying=True)])


def test_trigger_resolved_after_a_softlock():
    trapped = _rec(fb=(300.0, 850.0), groups={"3": 1})
    assert not _resolved("softlock", [trapped])
    assert _resolved("softlock", [trapped, _rec(groups={"3": 1})]) and _resolved("softlock", [_rec(fb=(300.0, 850.0))])


def test_trigger_resolved_back_in_the_corridor():
    dist = lambda lv, r, rec: rec["mechanisms"]["chars"][r]["x"]  # noqa: E731 - the threshold is 256
    assert _resolved("dag_corridor_deviation", [_rec(fb=(400.0, 0.0)), _rec(fb=(256.0, 0.0))], dag_dist_fn=dist)
    assert not _resolved("dag_corridor_deviation", [_rec(fb=(100.0, 0.0)), _rec(fb=(257.0, 0.0))], dag_dist_fn=dist)


def test_trigger_resolved_out_of_a_stall():
    at = {"pos": [420.0, 660.0]}
    away, back = _rec(fb=(444.0, 660.0)), _rec(fb=(440.0, 660.0))
    assert _resolved("stall_no_help", [back, away], detail=at)
    assert not _resolved("stall_no_help", [away, back], detail=at)      # it moved, and is back where it was stuck
    assert not _resolved("stall_no_help", [_rec(wg=(100.0, 860.0))], detail=at)      # the other one moved


def test_progress_since_the_snapshot():
    start = _rec(fb=(200.0, 860.0))
    p = dr.SnapshotProgress(5, start, frozenset(), {})
    for x in (201.0, 199.0, 200.0, 201.0, 200.0):                       # on the spot
        p.update(_rec(fb=(x, 860.0)))
    assert p.new_nodes == [] and abs(p.gain(5)) < 1.0
    # A lever counts, also if it goes back; one that was done before the snapshot does not.
    p.update(_rec(fb=(200.0, 860.0), groups={"3": 1}))
    p.update(start)
    assert p.new_nodes == ["group3_on"]
    q = dr.SnapshotProgress(5, start, frozenset({"group3_on"}), {})
    q.update(_rec(fb=(200.0, 860.0), groups={"3": 1}))
    assert q.new_nodes == []
    # Nearer to the lever at (424, 660): the gain is the worst of the last states, so one state is not enough.
    near = _rec(fb=(420.0, 660.0))
    r = dr.SnapshotProgress(5, start, frozenset(), {})
    r.update(near)
    r.update(start)
    assert r.gain(1) == pytest.approx(0.0) and r.gain(2) == pytest.approx(0.0)
    r.update(near), r.update(near)
    assert r.gain(2) > 6.0 and r.gain(3) == pytest.approx(0.0)
    # Both count: what one gains the other must not lose.
    w = dr.SnapshotProgress(5, _rec(fb=(200.0, 860.0), wg=(130.0, 860.0)), frozenset(), {})
    w.update(_rec(fb=(420.0, 660.0), wg=(820.0, 860.0)))
    assert w.gain(1) < 0


@pytest.mark.parametrize("teacher_action, reasons", [(0, ["trigger_not_resolved", "no_progress"]), (4, ["no_progress"])])
def test_alive_without_progress_is_no_recovery(tmp_path, teacher_action, reasons):
    """The VLM stands still and so does the teacher, or it walks off to nowhere: both survive, neither is a recovery."""
    env = MockSnapshotEnv(5)
    env.activate_group2_when_wg_moves_left = False

    def teacher(role, rec, q, t):
        return {"action_probs": [0.91 if a == (teacher_action if role == "fb" else 0) else 0.01 for a in range(10)], "comm_id": 0}

    res = dr.run_dagger_episode(
        env, _idle_vlm, teacher, episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path,
        cfg=dr.DaggerConfig(levels=(5,), max_rewinds_per_ep=1, max_vlm_steps=60), seed=7, dag_dist_fn=lambda lv, r, rec: 0.0)
    seg = res["segments"][0]
    assert (seg.trigger.trigger_type, seg.teacher_outcome, seg.reject_reasons) == ("stall_no_help", "rejected", reasons)
    assert seg.samples == [] == res["recovery_samples"] and seg.teacher_steps == 30


@pytest.mark.parametrize("how", ["death", "softlock"])
def test_a_takeover_that_ends_badly_is_counted_as_such(tmp_path, how):
    env = MockSnapshotEnv(5)
    if how == "death":
        env.death_at_x_lt = 300.0
    else:                                                               # below the ledge with the blue lever pulled
        env.fb_pos = [700.0, 850.0]
        env.groups["3"] = 1

    def teacher(role, rec, q, t):
        return {"action_probs": [0.91 if a == (1 if role == "fb" else 0) else 0.01 for a in range(10)], "comm_id": 0}

    res = dr.run_dagger_episode(
        env, _idle_vlm, teacher, episode="ep", sidecar=_make_level5_sidecar(), frames_dir=tmp_path,
        cfg=dr.DaggerConfig(levels=(5,)), seed=7, dag_dist_fn=lambda lv, r, rec: 0.0)
    assert len(res["segments"]) == 1                                    # the level is over
    seg = res["segments"][0]
    assert (seg.teacher_outcome, seg.reject_reasons, seg.samples) == (how, [how], [])


def test_dagger_private_freeze_is_not_a_stall():
    det = dr.FailureDetector(5, sidecar=_make_level5_sidecar(), dag_dist_fn=lambda lv, r, rec: 0.0, private_delay={"fb": 50, "wg": 50})
    rec = MockSnapshotEnv(5).get_step_record()
    fired = [t for t in range(1, 90) if det.update(t, rec) is not None]
    assert fired[0] == 50 + dr.DEFAULT_STALL_STEPS + 1


def test_teacher_messages_reach_the_teachers_queue():
    """Primitive -> text -> what the partner's observation is built from, with group and exact position kept."""
    sc = se.load_sidecar(5)
    comm = gtd.TeacherComm(5, sc)
    lever = next(d for d in sc["devices"] if d["id"] == "lever@424,320")
    rec = {"mechanisms": {"chars": {"fb": {"x": 430.0, "y": 330.0}, "wg": {"x": 900.0, "y": 800.0}},
                          "devices": [{"g": d.get("group"), "x": d["x"], "y": d["y"]} for d in sc["devices"]]}}
    q = sf.TaskQueue()
    header, info = comm.header("fb", 1, rec, q)
    assert header.startswith("NEED ") and header.endswith("platform @4,3")
    assert info == {"group": lever["group"]}
    assert comm.header("fb", 5, rec, q) == (None, None)               # nothing of the partner's to acknowledge
    q.send("fb", header + ": please", 3)
    q.deliver(4)
    got = comm.queue(q).summary_for("wg", 6)
    assert (got["last_comm_id"], got["last_age"], got["incoming_group"]) == (1, 2, lever["group"])
    assert got["incoming_target_xy"] == (lever["x"], lever["y"])
    assert comm.header("wg", 5, rec, q)[0] == "ACK #1" and comm.header("fb", 4, rec, q)[0] == "RELEASE #1"
    # A message it did not write (the VLM's): looked up in the sidecar.
    other = gtd.TeacherComm(5, sc).queue(q).summary_for("wg", 6)
    assert other["incoming_group"] == lever["group"]
    page = comm.page_queue(q)
    assert page["open"][0]["sender"] == 0 and page["lastRecv"] == [None, {"commId": 1, "step": 4}]


# ------------------------------------------------------------------ 4. SFT eval & counterfactual Delta P tests

def test_sft_eval_closed_form_ccg10_and_grounding():
    tok = FakeCCG10Tokenizer()
    gate, _ = ccg10.build_gate(tok, separator="required")
    trie = gate.trie

    # Force branch logits so action 7 (JUMP_R: ' W' -> ' D') has highest closed-form probability
    tid_w = tok.encode(" W")[0]
    tid_d = tok.encode(" D")[0]

    def branch_logits(prefix, allowed):
        return [5.0 if (tid in (tid_w, tid_d)) else 0.0 for tid in allowed]

    probs = se_eval.ccg10_action_probs_from_fn(trie, branch_logits)
    assert len(probs) == 10
    assert abs(sum(probs) - 1.0) < 1e-6
    assert max(range(10), key=lambda i: probs[i]) == 7
    m = se_eval.ccg10_metrics_from_probs(probs, target_action_id=7)
    assert m["ccg10_acc"] == 1.0
    assert m["prohibit_jump_lock_risk"] == 0.0

    # Grounding audit via mech_validator
    sc = _make_level5_sidecar()
    env = MockSnapshotEnv(5)
    rec0 = env.get_step_record()
    audit = se_eval.audit_predictions_grounding(
        [
            {
                "level": 5, "role": "fb",
                "pred_action": ccg10.ccg10_string(7),
                "pred_cot": gtd.build_aligned_cot(5, "fb", (420.0, 660.0), 7),
                "pred_msg": "DONE #1",
                "steps": [rec0], "emit_step": 0, "task_info": {"group": "2"},
            }
        ],
        sidecars={5: sc},
    )
    assert audit["ccg10_valid_rate"] == 1.0
    assert audit["cot_ccg10_aligned_rate"] == 1.0
    assert audit["airborne_go_q_rate"] == 0.0
    assert audit["false_done_release_rate"] == 1.0   # caught false DONE when group 2 is inactive!


def test_counterfactual_dual_scale_delta_p_and_grounding(tmp_path):
    sc = _make_level5_sidecar()
    gp0 = tmp_path / "00_g.jpg"
    ep0 = tmp_path / "00_e.jpg"
    gp1 = tmp_path / "01_g.jpg"
    ep1 = tmp_path / "01_e.jpg"
    for p, sz, col in ((gp0, gtd.GLOBAL_SIZE, (10, 20, 30)), (ep0, gtd.EGO_SIZE, (40, 50, 60)),
                       (gp1, gtd.GLOBAL_SIZE, (70, 80, 90)), (ep1, gtd.EGO_SIZE, (100, 110, 120))):
        p.write_bytes(_make_jpeg(sz, col))

    hist = [{"t": 0, "global_image": str(gp0), "ego_image": str(ep0), "extra": "", "action": ccg10.ccg10_string(0), "msg": None}]
    s_del = {
        "level": 5, "role": "wg", "ccg10_id": 1,
        "history": hist,
        "current": {"global_image": str(gp1), "ego_image": str(ep1), "extra": "Open tasks:\n#1 NEED green platform @5,4 (from Fireboy)"},
    }
    s_drp = {
        "level": 5, "role": "wg", "ccg10_id": 2,
        "history": hist,
        "current": {"global_image": str(gp1), "ego_image": str(ep1), "extra": ""},
    }

    # Build steps where WG activates group 2 so mech_validator passes grounding
    trig_g2 = next(d for d in sc["devices"] if str(d.get("group")) == "2" and d.get("role") == "trigger")
    st0 = {"mechanisms": {"groups": {"2": 0}, "chars": {"fb": {"x": 640.0, "y": 624.0}, "wg": {"x": float(trig_g2["x"]) + 60.0, "y": float(trig_g2["y"])}}}}
    st1 = {"mechanisms": {"groups": {"2": 1}, "chars": {"fb": {"x": 640.0, "y": 624.0}, "wg": {"x": float(trig_g2["x"]), "y": float(trig_g2["y"])}}}}

    def mock_probs_fn(messages, sample):
        # Model strongly responds to Open tasks in user turn: action 1 (RUN_L) under deliver vs action 2 (RUN_R) under drop
        has_task = any("Open tasks:" in str(p.get("text", "")) for m in messages if m["role"] == "user" for p in m["content"])
        p = [0.01] * 10
        p[1 if has_task else 2] = 0.91
        return p

    res = cf.evaluate_twin_pairs(
        [{
            "twin_id": "t1",
            "sample_deliver": s_del,
            "sample_drop": s_drp,
            "target_actions": [1],
            "trigger_msg": "NEED green platform @5,4",
            "sender": "fb",
            "emit_step": 0,
            "steps": [st0, st1],
        }],
        mock_probs_fn,
        sidecars={5: sc},
        history_len=1,
    )
    assert res["bit_identical_rate"] == 1.0
    assert res["pairs"][0]["num_images_per_branch"] == 4   # history=1 -> 4 images [Global_{t-1}, Ego_{t-1}, Global_t, Ego_t]
    assert res["mean_delta_p"] >= 0.85
    assert res["stage2_gate_pass"] is True
    assert res["grounding_pass_rate"] == 1.0
