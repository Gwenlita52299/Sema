"""Comprehensive unit & V8 browser integration tests for SEMA v3.1 Stage 0.5 (`teacher-engine`).

Covers:
  - `tools/dag_pbrs.py`: 24-train-level skeleton loading, strict holdout guard, normalized door_prog,
    zero cycle-farming potential gain, and altruism compatibility.
  - `tools/teacher_obs.py`: BIT-IDENTICAL information shielding under partner coordinate perturbation,
    Mech II fog-of-war radius masking, 64-dim centralized Critic state, TeacherTaskQueue, and 2-step safety mask.
  - `tools/train_teacher.py`: CTDE-MAPPO updates for `oracle_comm` (3-layer ~154K MLP) and `strong_no_comm`
    (GRU + zero-comm), `Float32Array` export/load, `TeacherPolicy` checkpoints & safe exploration.
  - `tools/eval_oracle_delta.py`: `Delta J_oracle`, `CCR`, Mech I / II, silent controls `(3, 6, 12, 26)`,
    and JSON + Markdown report generation.
  - `tools/recorder/batch_rollout.js` & `tools/batch_rollout.py`: exact PyTorch-vs-V8 WASM numerical parity
    (v1 & v2), in-page TaskQueue, Mech I freeze delay, Mech II fog + phase flip, and browser safety mask.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import batch_rollout as br  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import eval_oracle_delta as eod  # noqa: E402
import mech_validator as mv  # noqa: E402
import sidecar_events as se  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402


def _make_sample_mech(
    fb_xy=(120.0, 860.0),
    wg_xy=(100.0, 730.0),
    *,
    fb_vel=(1.5, 0.0),
    wg_vel=(-0.5, 0.0),
    wg_flags=None,
    groups=None,
    devices=None,
    door1_prog=0.0,
    door2_prog=0.0,
) -> dict:
    wg_extra = dict(wg_flags or {})
    return {
        "chars": {
            "fb": {
                "x": fb_xy[0],
                "y": fb_xy[1],
                "vx": fb_vel[0],
                "vy": fb_vel[1],
                "grounded": True,
                "prohibitJump": False,
                "currentRunForce": 50.0,
                "isOnLiquid": False,
                "isOnIce": False,
                "facing": "right",
                "dying": False,
                "dead": False,
            },
            "wg": {
                "x": wg_xy[0],
                "y": wg_xy[1],
                "vx": wg_vel[0],
                "vy": wg_vel[1],
                "grounded": wg_extra.get("grounded", True),
                "prohibitJump": wg_extra.get("prohibitJump", False),
                "currentRunForce": wg_extra.get("currentRunForce", 0.0),
                "isOnLiquid": wg_extra.get("isOnLiquid", False),
                "isOnIce": wg_extra.get("isOnIce", False),
                "facing": wg_extra.get("facing", "left"),
                "dying": wg_extra.get("dying", False),
                "dead": wg_extra.get("dead", False),
            },
        },
        "doors": {
            "door1": {"open": door1_prog > 0, "up": door1_prog >= 1.0, "prog": door1_prog, "x": 1056.0, "y": 160.0},
            "door2": {"open": door2_prog > 0, "up": door2_prog >= 1.0, "prog": door2_prog, "x": 1168.0, "y": 160.0},
        },
        "groups": dict(groups or {"4": 0, "5": 0}),
        "devices": list(
            devices
            if devices is not None
            else [
                {"id": "lever@304,640", "type": "lever", "x": 304.0, "y": 640.0, "state": 0, "g": 4},
                {"id": "pusher@992,352", "type": "pusher", "x": 992.0, "y": 352.0, "state": 1, "g": 5},
            ]
        ),
    }


# ------------------------------------------------------------------ 1. DAG-PBRS Tests

class TestDAGPBRS(unittest.TestCase):
    def test_24_train_skeletons_and_strict_holdout_guard(self):
        sks = dp.load_all_train_skeletons()
        self.assertEqual(len(sks), 24)
        self.assertEqual(tuple(sorted(sks.keys())), dp.TRAIN_LEVELS)
        for h in dp.HOLDOUT_LEVELS:
            with self.assertRaises(PermissionError):
                dp.load_skeleton(h)
            with self.assertRaises(PermissionError):
                dp.DAGPBRS(h)

    def test_zero_cycle_farming_gain(self):
        for lv in (1, 4, 5, 6):
            pbrs = dp.get_dag_pbrs(lv)
            sc = pbrs.sidecar
            fb0 = tuple(float(v) for v in sc["spawn"]["fb"])
            wg0 = tuple(float(v) for v in sc["spawn"]["wg"])
            s0 = dp.DAGState(fb_pos=fb0, wg_pos=wg0)
            s1 = dp.DAGState(fb_pos=(fb0[0] + 64.0, fb0[1]), wg_pos=wg0)
            s2 = dp.DAGState(fb_pos=(fb0[0] + 128.0, fb0[1]), wg_pos=(wg0[0] + 64.0, wg0[1]))
            s3 = dp.DAGState(fb_pos=(fb0[0] + 64.0, fb0[1]), wg_pos=(wg0[0] + 32.0, wg0[1]))
            res = pbrs.verify_zero_cycle_gain([s0, s1, s2, s3, s0])
            self.assertTrue(res["zero_undiscounted_gain"], f"L{lv}: {res}")
            self.assertTrue(res["nonpositive_discounted_net"], f"L{lv}: {res}")
            self.assertLess(res["discounted_net_cycle_reward"], 0.0)

    def test_altruism_compatibility_frontier_and_task_request(self):
        # Level 4: once pulley is used, wg's frontier DAG node is group5_on (pusher for fb)
        pbrs4 = dp.get_dag_pbrs(4)
        cleared = frozenset({"pulley@80,890_used"})
        s_far = dp.DAGState(fb_pos=(96.0, 864.0), wg_pos=(750.0, 412.0), cleared_nodes=cleared)
        s_near = dp.DAGState(fb_pos=(96.0, 864.0), wg_pos=(1030.0, 412.0), cleared_nodes=cleared)
        sg = pbrs4.role_subgoal("wg", s_far)
        self.assertTrue(sg.is_altruistic)
        self.assertEqual(sg.group, 5)
        self.assertTrue(pbrs4.verify_altruism(s_far, s_near))

        # Level 1: explicit TaskQueue HOLD request on group 5 draws wg toward pusher@352,480
        pbrs1 = dp.get_dag_pbrs(1)
        req = dp.HelpRequest(helper_role="wg", group=5, target_xy=(352.0, 480.0), is_hold=True)
        a_far = dp.DAGState(fb_pos=(900.0, 444.0), wg_pos=(120.0, 444.0), active_requests=(req,))
        a_near = dp.DAGState(fb_pos=(900.0, 444.0), wg_pos=(340.0, 444.0), active_requests=(req,))
        self.assertTrue(pbrs1.verify_altruism(a_far, a_near))

    def test_door_prog_symmetry_and_team_reward(self):
        pbrs = dp.get_dag_pbrs(6)
        s_base = dp.DAGState(fb_pos=(100.0, 800.0), wg_pos=(100.0, 700.0), door1_prog=0.0, door2_prog=0.0)
        s_d1 = dp.DAGState(fb_pos=(100.0, 800.0), wg_pos=(100.0, 700.0), door1_prog=0.5, door2_prog=0.0)
        s_d2 = dp.DAGState(fb_pos=(100.0, 800.0), wg_pos=(100.0, 700.0), door1_prog=0.0, door2_prog=0.5)
        # Equal normalized door progress produces identical potential gain (zero Atlas offset bias)
        self.assertAlmostEqual(pbrs.potential(s_d1) - pbrs.potential(s_base), pbrs.config.w_door * 0.5, places=6)
        self.assertAlmostEqual(pbrs.potential(s_d2) - pbrs.potential(s_base), pbrs.config.w_door * 0.5, places=6)

        # Phi = 0 where the episode ends (the default): the last step takes back all of Phi(s_t), gamma * 0 - Phi(s_t), and what
        # the end state itself is worth (s_d1 or s_base) does not enter.
        phi = pbrs.potential(s_base)
        self.assertGreater(abs(phi), 1.0)
        for end in (s_base, s_d1):
            rew_win = pbrs.team_reward(s_base, end, won=True, died=False)
            rew_die = pbrs.team_reward(s_base, end, won=False, died=True)
            self.assertAlmostEqual(rew_win["r_team"], pbrs.config.r_win - phi - pbrs.config.c_step, places=9)
            self.assertAlmostEqual(rew_die["r_team"], -pbrs.config.c_death - phi - pbrs.config.c_step, places=9)

        # "keep": the last step is shaped like any other, so win and death stay within half a point of their rewards.
        keep = dp.get_dag_pbrs(6, dp.DAGPBRSConfig(terminal_potential="keep"))
        self.assertGreater(keep.team_reward(s_base, s_d1, won=True, died=False)["r_team"], keep.config.r_win - 0.5)
        self.assertLess(keep.team_reward(s_base, s_base, won=False, died=True)["r_team"], -keep.config.c_death + 0.5)

    def test_shaping_of_a_finished_episode_does_not_depend_on_how_it_went(self):
        """Policy invariance: the discounted shaping sums to -Phi(s_0), whatever was cleared and however long it took."""
        pbrs = dp.get_dag_pbrs(5)
        sp = pbrs.sidecar["spawn"]
        start = dp.DAGState(fb_pos=tuple(sp["fb"]), wg_pos=tuple(sp["wg"]))
        far = dp.DAGState(fb_pos=start.fb_pos, wg_pos=start.wg_pos, cleared_nodes=frozenset(pbrs.skeleton.nodes_by_id))
        self.assertGreater(pbrs.potential(far), pbrs.config.c_death)
        for end in ("won", "died"):
            for last in (start, far):
                for n in (1, 5, 50):
                    path = [start] + [last] * n
                    total = sum(pbrs.config.gamma ** t * pbrs.team_reward(path[t], path[t + 1], **{end: t == n - 1})["r_shape"]
                                for t in range(n))
                    self.assertAlmostEqual(total, -pbrs.potential(start), places=6)
        # The step limit is not an end of the level.
        self.assertGreater(pbrs.team_reward(far, far)["phi_tp1"], 0.0)

        # "keep" is the counter-example: the end state stays in the return.
        keep = dp.get_dag_pbrs(5, dp.DAGPBRSConfig(terminal_potential="keep"))
        total = keep.team_reward(start, far, died=True)["r_shape"]
        self.assertAlmostEqual(total + keep.potential(start), keep.config.gamma * keep.potential(far), places=6)


# ------------------------------------------------------------------ 2. Information-Shielded Obs & Safety Mask

class TestTeacherObs(unittest.TestCase):
    def test_bit_identical_partner_coordinate_shielding(self):
        """Perturbing occluded partner's private coordinates & flags MUST produce bit-identical s_t^i."""
        base_mech = _make_sample_mech(fb_xy=(160.0, 860.0), wg_xy=(120.0, 730.0))
        tq = to.TeacherTaskQueue()
        tq.send_primitive("wg", to.COMM_ID_BY_NAME["HOLD"], step=2, group=5, target_xy=(352.0, 480.0))
        tq.deliver(3)

        for mech_mode in ("none", "mech1", "mech2"):
            cc_a = cs.build_conflict_scenario(1, mechanism=mech_mode, tau_priv=0, theta="A", seed=1)
            cc_b = cs.build_conflict_scenario(
                1,
                mechanism=mech_mode,
                tau_priv=50,
                delayed_role="wg",  # partner's private delay changes; fb must NOT see it!
                theta="A",
                seed=2,
            )
            obs_fb_base = to.build_actor_obs(1, "fb", base_mech, step=5, task_queue=tq, conflict_cfg=cc_a)
            self.assertEqual(obs_fb_base.shape, (to.OBS_DIM_V3,))
            self.assertEqual(obs_fb_base.dtype, np.float32)

            for px, py, vx, vy, pj in (
                (999.0, 120.0, -9.5, 14.0, True),
                (50.0, 50.0, 8.2, -11.0, False),
                (1180.0, 880.0, 0.0, 0.0, True),
            ):
                pert_mech = _make_sample_mech(
                    fb_xy=(160.0, 860.0),
                    wg_xy=(px, py),
                    wg_vel=(vx, vy),
                    wg_flags={"grounded": False, "prohibitJump": pj, "currentRunForce": 50.0, "facing": "right", "isOnIce": True},
                )
                obs_fb_pert = to.build_actor_obs(1, "fb", pert_mech, step=5, task_queue=tq, conflict_cfg=cc_b)
                self.assertTrue(
                    np.array_equal(obs_fb_base, obs_fb_pert),
                    f"Partner perturbation leaked into fb obs under mechanism={mech_mode}!",
                )

        # Symmetrically verify Watergirl obs is bit-identical under Fireboy perturbations
        obs_wg_a = to.build_actor_obs(1, "wg", _make_sample_mech(fb_xy=(100.0, 860.0), wg_xy=(220.0, 730.0)), step=4)
        obs_wg_b = to.build_actor_obs(1, "wg", _make_sample_mech(fb_xy=(1100.0, 200.0), wg_xy=(220.0, 730.0), fb_vel=(-7.0, 9.0)), step=4)
        self.assertTrue(np.array_equal(obs_wg_a, obs_wg_b))

    def test_mech2_fog_radius_masks_remote_devices(self):
        near_dev = {"id": "lever@200,860", "type": "lever", "x": 200.0, "y": 860.0, "state": 1, "g": 4}
        far_dev = {"id": "pusher@992,352", "type": "pusher", "x": 992.0, "y": 352.0, "state": 1, "g": 5}
        mech = _make_sample_mech(fb_xy=(160.0, 860.0), devices=[near_dev, far_dev], door2_prog=0.8)

        cc_clear = cs.build_conflict_scenario(1, mechanism="none", seed=0)
        cc_fog = cs.build_conflict_scenario(1, mechanism="mech2", fog_radius_tiles=6, theta="A", seed=0)

        obs_clear = to.build_actor_obs(1, "fb", mech, step=5, conflict_cfg=cc_clear)
        obs_fog = to.build_actor_obs(1, "fb", mech, step=5, conflict_cfg=cc_fog)

        # Device 0 (near, dist=40px <= 192px) visible in both
        self.assertTrue(np.allclose(obs_clear[218:225], obs_fog[218:225]))
        # Device 1 (far, dist > 900px > 192px) visible in clear, strictly zeroed in fog
        self.assertGreater(float(np.abs(obs_clear[225:232]).sum()), 0.0)
        self.assertEqual(float(np.abs(obs_fog[225:232]).sum()), 0.0)
        # With a memory: what was seen stays known when the fog hides it, what was never seen stays unknown
        memory: dict = {}
        see = lambda xy, on, mem: to._visible_groups_from_mech(  # noqa: E731
            {"devices": [{"g": 4, "x": 300.0, "y": 640.0, "state": on, "trig": True}]}, xy, cc_fog, mem)
        self.assertEqual(see((900.0, 100.0), 1, memory), frozenset())
        self.assertEqual(see((310.0, 640.0), 1, memory), frozenset({4}))
        self.assertEqual(see((900.0, 100.0), 1, memory), frozenset({4}))
        self.assertEqual(see((900.0, 100.0), 1, None), frozenset())
        self.assertEqual(see((310.0, 640.0), 0, memory), frozenset())
        # Remote other door also masked in fog
        self.assertGreater(obs_clear[19], 0.0)
        self.assertEqual(obs_fog[19], 0.0)
        self.assertEqual(obs_fog[391], 1.0)

    def _seer(self):
        """One lever (group 4) far from its door. Returns see(xy, lever, door) -> is the group on, for one character."""
        cc, memory = cs.build_conflict_scenario(1, mechanism="mech2", fog_radius_tiles=6, theta="A", seed=0), {}  # its first call is the start of the level
        return lambda xy, lever, door: 4 in to._visible_groups_from_mech({"devices": [
            {"g": 4, "x": 1000.0, "y": 640.0, "state": lever, "trig": True}, {"g": 4, "x": 100.0, "y": 640.0, "state": door}]}, xy, cc, memory, start=not memory)

    def test_a_lever_seen_to_turn_turns_the_remembered_door(self):
        """The remembered door used to win over the lever in view: whoever pulled a lever was sent back to the same lever."""
        at_door, at_lever, away = (110.0, 640.0), (1010.0, 640.0), (550.0, 100.0)
        for theta in (0, 1):                               # 1: the door is open while the lever is off
            see = self._seer()
            for xy, lever in ((at_door, 0), (away, 0), (at_lever, 0), (at_lever, 1), (away, 1), (at_lever, 1), (at_lever, 0), (away, 0), (at_door, 0)):
                self.assertEqual(see(xy, lever, lever ^ theta), bool(lever ^ theta), (theta, xy, lever))

    def test_a_lever_turned_unseen(self):
        at_door, at_lever, away = (110.0, 640.0), (1010.0, 640.0), (550.0, 100.0)
        for theta in (0, 1):
            see = self._seer()                             # the partner turns it; the change shows when the lever is seen again
            for xy, lever in ((at_door, 0), (at_lever, 0), (away, 0)):
                see(xy, lever, lever ^ theta)
            self.assertEqual(see(away, 1, 1 ^ theta), bool(theta), "nothing in view, nothing learnt")
            self.assertEqual(see(at_lever, 1, 1 ^ theta), bool(1 ^ theta))
            see = self._seer()                             # the door was seen after the turn: the lever adds nothing
            for xy, lever in ((at_door, 0), (at_lever, 0), (away, 1), (at_door, 1), (away, 1), (at_lever, 1)):
                got = see(xy, lever, lever ^ theta)
            self.assertEqual(got, bool(1 ^ theta))
            see = self._seer()                             # the door was never seen: the lever is all there is, theta stays unknown
            self.assertTrue(see(at_lever, 1, 1 ^ theta))

    def test_what_cannot_be_told_stays_as_remembered(self):
        cc = cs.build_conflict_scenario(1, mechanism="mech2", fog_radius_tiles=6, theta="A", seed=0)
        at_door, mine, away = (110.0, 640.0), (1010.0, 640.0), (550.0, 100.0)

        def play(sights, others=(), start=False):          # (place, my trigger, a second one far off, door); start: the first is the start of the level
            memory: dict = {}
            for xy, one, two, door in sights:
                out = to._visible_groups_from_mech({"devices": [
                    {"g": 4, "x": 1000.0, "y": 640.0, "state": one, "trig": True}, *({"g": 4, "x": x, "y": 100.0, "state": two, "trig": True} for x in others),
                    {"g": 4, "x": 100.0, "y": 640.0, "state": door}]}, xy, cc, memory, start=start and not memory)
            return 4 in out

        # Two buttons: the partner stands on the other one, so mine changes nothing (levels 1, 15, 19)
        self.assertTrue(play([(at_door, 0, 1, 1), (mine, 0, 1, 1), (mine, 1, 1, 1)], others=[550.0]))
        self.assertTrue(play([(at_door, 0, 1, 1), (mine, 1, 1, 1), (mine, 0, 1, 1)], others=[550.0]))
        # A lever that the partner had pulled unseen before I first saw it, then turned back (level 16)
        self.assertFalse(play([(at_door, 0, 0, 0), (away, 1, 0, 1), (mine, 1, 0, 1), (mine, 0, 0, 0)], start=True))
        self.assertTrue(play([(at_door, 0, 0, 0), (away, 1, 0, 1), (mine, 1, 0, 1), (mine, 0, 0, 0), (mine, 1, 0, 1)], start=True))
        # A lever in the position in which I had seen its door, then turned (level 17): the door turns, and again at every later turn
        seen = [(away, 0, 0, 0), (mine, 1, 0, 1), (at_door, 1, 0, 1), (mine, 1, 0, 1)]
        self.assertFalse(play(seen + [(mine, 0, 0, 0)], start=True))
        self.assertTrue(play(seen + [(mine, 0, 0, 0), (mine, 1, 0, 1)], start=True))
        # The same turned round (theta = B)
        seen = [(away, 0, 0, 1), (mine, 1, 0, 0), (at_door, 1, 0, 0), (mine, 1, 0, 0)]
        self.assertTrue(play(seen + [(mine, 0, 0, 1)], start=True))
        self.assertFalse(play(seen + [(mine, 0, 0, 1), (mine, 1, 0, 0)], start=True))

    def test_a_lever_that_starts_on(self):
        """Levels 9, 21 and 28: the door is open at the start because its lever is on; that tells the way round once the lever is seen."""
        self.assertEqual({lv: sorted(g for g, on in to.trigger_starts(lv).items() if on) for lv in dp.TRAIN_LEVELS if any(to.trigger_starts(lv).values())},
                         {9: [4], 21: [3, 4], 28: [1, 4]})
        for theta in (False, True):
            memory = {"on": {}, "recv": {4: not theta}}    # (now, doors, start)
            for now, doors, start in (({}, {4: not theta}, True), ({4: True}, {}, False), ({4: False}, {}, False)):
                to._saw_triggers(memory, now, doors, {4: True}, start)
                self.assertEqual(memory["recv"][4], now.get(4, True) != theta)

    def test_memory_depends_only_on_what_was_in_view(self):
        """Two games that differ only out of view give the same memory, whatever the character saw before."""
        rng, cc = np.random.default_rng(0), cs.build_conflict_scenario(1, mechanism="mech2", fog_radius_tiles=6, theta="A", seed=0)
        spots = [(100.0 + 450 * (k % 3), 100.0 + 350 * (k // 3)) for k in range(6)]
        devices = [{"g": int(g), "x": x, "y": y, "trig": bool(t)} for (x, y), g, t in zip(spots, (0, 0, 0, 1, 1, 1), (1, 1, 0, 1, 0, 0))]
        for _ in range(200):
            memories, compared = ({}, {}), 0
            for _ in range(30):
                xy, state, other = spots[rng.integers(6)], rng.integers(0, 2, 6), rng.integers(0, 2, 6)
                for m, st in zip(memories, (state, other)):
                    devs = [dict(d, state=int(state[i] if cc.is_device_visible(xy, (d["x"], d["y"])) else st[i])) for i, d in enumerate(devices)]
                    to._visible_groups_from_mech({"devices": devs}, xy, cc, m)
                compared += int((state != other).any())
                self.assertEqual(*memories)
            self.assertGreater(compared, 0)

    def test_mech1_masks_remote_partner_door_and_devices_while_unflipped(self):
        """Mech I masks remote other-door (17..19) & remote dynamic devices (>192px) while keeping theta='A' and obs[382]=0."""
        near_dev = {"id": "lever@200,860", "type": "lever", "x": 200.0, "y": 860.0, "state": 1, "g": 4, "trig": True}
        far_dev_a = {"id": "pusher@992,352", "type": "pusher", "x": 992.0, "y": 352.0, "state": 0, "g": 5, "trig": True}
        far_dev_b = {"id": "pusher@992,352", "type": "pusher", "x": 992.0, "y": 352.0, "state": 1, "g": 5, "trig": True}
        mech_a = _make_sample_mech(fb_xy=(160.0, 860.0), devices=[near_dev, far_dev_a], door2_prog=0.0)
        mech_b = _make_sample_mech(fb_xy=(160.0, 860.0), devices=[near_dev, far_dev_b], door2_prog=0.9)

        cc_m1 = cs.build_conflict_scenario(1, mechanism="mech1", tau_priv=80, delayed_role="wg", seed=0)
        self.assertFalse(cc_m1.fog_enabled)
        self.assertTrue(cc_m1.mask_remote_partner_signals)
        self.assertEqual(cc_m1.phase_theta, "A")

        obs_a = to.build_actor_obs(1, "fb", mech_a, step=10, conflict_cfg=cc_m1)
        obs_b = to.build_actor_obs(1, "fb", mech_b, step=10, conflict_cfg=cc_m1)
        # Bit-identical despite partner's remote door opening and remote pusher flipping!
        self.assertTrue(np.array_equal(obs_a, obs_b))
        self.assertEqual(obs_a[17], 0.0)
        self.assertEqual(obs_a[18], 0.0)
        self.assertEqual(obs_a[19], 0.0)
        self.assertGreater(float(np.abs(obs_a[218:225]).sum()), 0.0)  # near device visible
        self.assertEqual(float(np.abs(obs_a[225:232]).sum()), 0.0)    # far device masked
        self.assertEqual(obs_a[391], 0.0)                             # fog_enabled is False

    def test_incoming_task_never_hijacks_waypoint_and_resolves_trigger_coords(self):
        """Receiving NEED/HOLD must NOT overwrite obs[383..390] and obs[368..369] must point to group's static TRIGGER."""
        mech = _make_sample_mech(fb_xy=(160.0, 860.0), wg_xy=(120.0, 730.0))
        obs_no_msg = to.build_actor_obs(1, "fb", mech, step=5, task_queue=to.TeacherTaskQueue())

        tq = to.TeacherTaskQueue()
        # Deliberately pass a bogus gate coordinate (1100, 100); build_actor_obs MUST resolve group 4 to static lever (304, 640)
        tq.send_primitive("wg", to.COMM_ID_BY_NAME["NEED"], step=4, group=4, target_xy=(1100.0, 100.0))
        tq.deliver(5)
        obs_with_msg = to.build_actor_obs(1, "fb", mech, step=5, task_queue=tq)

        # DAG waypoint dims 374..381 MUST remain bit-identical (zero waypoint hijacking!)
        self.assertTrue(np.array_equal(obs_no_msg[383:391], obs_with_msg[383:391]))
        # TaskQueue dims 365..369 encode incoming task targeting static lever (304.0, 640.0) of L1 group 4
        self.assertEqual(obs_with_msg[365], 1.0)
        self.assertAlmostEqual(float(obs_with_msg[368]), (304.0 - 160.0) / to.MAP_PX_W, places=5)
        self.assertAlmostEqual(float(obs_with_msg[369]), (640.0 - 860.0) / to.MAP_PX_H, places=5)

        # Multi-trigger group (L1 g=5: pushers at (992, 352) and (352, 480)): picks nearest static trigger to ego
        tq5 = to.TeacherTaskQueue()
        tq5.send_primitive("wg", to.COMM_ID_BY_NAME["HOLD"], step=4, group=5, target_xy=(0.0, 0.0))
        tq5.deliver(5)
        obs_left = to.build_actor_obs(1, "fb", _make_sample_mech(fb_xy=(200.0, 500.0)), step=5, task_queue=tq5)
        obs_right = to.build_actor_obs(1, "fb", _make_sample_mech(fb_xy=(950.0, 360.0)), step=5, task_queue=tq5)
        self.assertAlmostEqual(float(obs_left[368]), (352.0 - 200.0) / to.MAP_PX_W, places=5)
        self.assertAlmostEqual(float(obs_right[368]), (992.0 - 950.0) / to.MAP_PX_W, places=5)

    def test_strict_v3_comm_mask_and_orphan_auditor(self):
        """Pure-Python strict-v3 comm mask covers NEED (state 0 & 1), HOLD (local & Mech I frozen), ACK/READY/RELEASE, and silent controls."""
        # Silent control L3 -> ONLY NONE (bit 0) is ever legal
        tq_ctrl = to.TeacherTaskQueue()
        m_ctrl, _ = to.compute_strict_v3_comm_mask(
            3, "fb", _make_sample_mech(devices=[]), step=0, task_queue=tq_ctrl,
            conflict_cfg=cs.build_conflict_scenario(3, "mech1", tau_priv=80, delayed_role="fb", seed=0),
        )
        self.assertEqual(m_ctrl, 1)

        # L1 group 4 receiver (platform) at (128, 576): NEED legal for BOTH state=0 and state=1!
        sc1 = se.load_sidecar(1)
        g4_recv_id = sc1["groups"]["4"]["receivers"][0]
        g4_recv = next(d for d in sc1["devices"] if d["id"] == g4_recv_id)
        for recv_state in (0, 1):
            mech_r = _make_sample_mech(
                fb_xy=(float(g4_recv["x"]) + 32.0, float(g4_recv["y"])),
                devices=[{"id": g4_recv_id, "type": g4_recv["type"], "x": g4_recv["x"], "y": g4_recv["y"], "g": 4, "trig": False, "state": recv_state}],
            )
            m, info = to.compute_strict_v3_comm_mask(1, "fb", mech_r, step=15, task_queue=to.TeacherTaskQueue())
            bits = to.comm_mask_to_bool(m)
            self.assertTrue(bits[0] and bits[1], f"NEED must be legal when receiver state={recv_state}")
            self.assertEqual(info["need"]["group"], 4)
            self.assertEqual(info["need"]["target_xy"], (304.0, 640.0))  # static lever coords!
            # Cooldown blocks NEED for 10 steps
            m_cool, _ = to.compute_strict_v3_comm_mask(
                1, "fb", mech_r, step=20, task_queue=to.TeacherTaskQueue(), cooldown_sent={"fb:4": 15}
            )
            self.assertFalse(bool(to.comm_mask_to_bool(m_cool)[1]))

        # Mech I frozen delayed agent: NEED blocked while frozen, HOLD proactively legal!
        cc_m1 = cs.build_conflict_scenario(1, "mech1", tau_priv=80, delayed_role="fb", seed=0)
        m_frz, info_frz = to.compute_strict_v3_comm_mask(
            1, "fb", _make_sample_mech(fb_xy=(float(g4_recv["x"]), float(g4_recv["y"])), devices=[]),
            step=2, task_queue=to.TeacherTaskQueue(), conflict_cfg=cc_m1,
        )
        bits_frz = to.comm_mask_to_bool(m_frz)
        self.assertTrue(bits_frz[0])
        self.assertFalse(bits_frz[1])  # NEED blocked while frozen
        self.assertTrue(bits_frz[2])   # HOLD legal in Mech I even while frozen!
        self.assertEqual(info_frz["hold"]["group"], 5)

        # Partner private_delay MUST NEVER leak into ego's commMask (even when mechanism="none")
        cc_none_0 = cs.ConflictConfig(level=1, mechanism="none", private_delay_fb=0, private_delay_wg=0)
        cc_none_partner80 = cs.ConflictConfig(level=1, mechanism="none", private_delay_fb=0, private_delay_wg=80)
        m_fb_0, _ = to.compute_strict_v3_comm_mask(
            1, "fb", _make_sample_mech(devices=[]), step=0, task_queue=to.TeacherTaskQueue(), conflict_cfg=cc_none_0
        )
        m_fb_p80, _ = to.compute_strict_v3_comm_mask(
            1, "fb", _make_sample_mech(devices=[]), step=0, task_queue=to.TeacherTaskQueue(), conflict_cfg=cc_none_partner80
        )
        self.assertEqual(m_fb_0, m_fb_p80)
        self.assertFalse(bool(to.comm_mask_to_bool(m_fb_p80)[2]))

        # Pulley-only level L5 in Mech I: HOLD proactively legal on pulley
        m_p5, info_p5 = to.compute_strict_v3_comm_mask(
            5, "fb", _make_sample_mech(devices=[]), step=0, task_queue=to.TeacherTaskQueue(),
            conflict_cfg=cs.build_conflict_scenario(5, "mech1", tau_priv=80, delayed_role="fb", seed=0),
        )
        self.assertTrue(bool(to.comm_mask_to_bool(m_p5)[2]))
        self.assertIsNone(info_p5["hold"]["group"])

        # Task lifecycle bits: ACK/READY for receiver, RELEASE for sender
        tq_life = to.TeacherTaskQueue()
        gone = _make_sample_mech(devices=[])
        at = gone["chars"]["fb"]
        zone = {"x": at["x"] - 32.0, "y": at["y"], "side_before": "left"}                  # it stands just beyond this gate
        tq_life.send_primitive("fb", 2, step=1, group=5, target_xy=(352.0, 480.0), zone=zone)
        tq_life.deliver(2)
        early, _ = to.compute_strict_v3_comm_mask(1, "fb", {"chars": {**gone["chars"], "fb": {**at, "x": at["x"] - 1.0}}}, step=2, task_queue=tq_life)
        self.assertFalse(bool(to.comm_mask_to_bool(early)[4]))     # no RELEASE before it has passed
        m_sender, _ = to.compute_strict_v3_comm_mask(1, "fb", _make_sample_mech(devices=[]), step=2, task_queue=tq_life)
        m_helper, _ = to.compute_strict_v3_comm_mask(1, "wg", _make_sample_mech(devices=[]), step=2, task_queue=tq_life)
        self.assertTrue(bool(to.comm_mask_to_bool(m_sender)[4]))   # RELEASE legal for owner
        self.assertFalse(bool(to.comm_mask_to_bool(m_sender)[1]))  # no second NEED while outgoing open
        self.assertTrue(bool(to.comm_mask_to_bool(m_helper)[3]) and bool(to.comm_mask_to_bool(m_helper)[5]))  # READY & ACK legal

        # Masked logits zero out illegal primitives
        masked_lg = to.apply_comm_mask_logits(np.zeros(6, dtype=np.float32), m_sender)
        self.assertEqual(float(masked_lg[0]), 0.0)
        self.assertEqual(float(masked_lg[4]), 0.0)
        self.assertLess(float(masked_lg[5]), -1e8)

        # Orphan auditor: clean lifecycle = 0% orphan; broken logs (including None taskId) caught safely
        clean = [[2, 0, 2, 5, 1], [3, 1, 5, 5, 1], [5, 1, 3, 5, 1], [8, 0, 4, 5, 1]]
        self.assertEqual(to.audit_messages_orphan_rate(clean)["orphan_rate"], 0.0)
        bad = [[2, 1, 5, 5, 1], [3, 0, 4, 5, 1], [5, 1, 5, -1, None]]
        self.assertEqual(to.audit_messages_orphan_rate(bad)["orphans"], 3)

    def test_task_queue_lifecycle_and_sema_msg_compat(self):
        tq = to.TeacherTaskQueue()
        sc = se.load_sidecar(1)
        tq.send_primitive("fb", to.COMM_ID_BY_NAME["HOLD"], step=10, group=5, target_xy=(352.0, 480.0))
        self.assertEqual(len(tq.deliver(10)), 0)  # 1-step delivery delay
        delivered = tq.deliver(11)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0]["event"], "enqueued")

        s_wg = tq.summary_for("wg", 11)
        self.assertTrue(s_wg["has_incoming"])
        self.assertTrue(s_wg["incoming_is_hold"])
        self.assertEqual(s_wg["incoming_group"], 5)

        tq.send_primitive("wg", to.COMM_ID_BY_NAME["ACK"], step=11)
        tq.deliver(12)
        self.assertTrue(tq.summary_for("fb", 12)["outgoing_acked"])

        tq.send_primitive("fb", to.COMM_ID_BY_NAME["RELEASE"], step=15)
        tq.deliver(16)
        self.assertEqual(len(tq.open_tasks), 0)

        # Rendered message headers parse cleanly via mech_validator
        for cid in range(1, to.N_COMM):
            txt = tq.to_sema_msg_text(cid, group=5, target_xy=(352.0, 480.0), ref_id=1, sidecar=sc)
            self.assertIsNotNone(txt)
            parsed = mv.parse_msg_header(txt)
            self.assertIsNotNone(parsed, f"Failed to parse {txt!r}")

    def test_critic_state_64_dim_and_kinematic_safety_mask(self):
        mech_a = _make_sample_mech(fb_xy=(120.0, 860.0), wg_xy=(120.0, 730.0))
        mech_b = _make_sample_mech(fb_xy=(120.0, 860.0), wg_xy=(900.0, 200.0))
        c_a = to.build_critic_state(1, mech_a, step=5)
        c_b = to.build_critic_state(1, mech_b, step=5)
        self.assertEqual(c_a.shape, (to.CRITIC_STATE_DIM,))
        # Centralized Critic DOES see partner position changes
        self.assertFalse(np.array_equal(c_a, c_b))

        # Level 1 has a blue water pool on the bottom row (kills Fireboy); place fb right at left edge of water pool
        pools = [p for p in to.sm.pools(1) if "fb" in p["deadly_to"]]
        self.assertTrue(pools)
        p0 = pools[0]
        mask = to.compute_safety_mask_kinematic(1, "fb", x=p0["x0"] - 12.0, y=p0["y"] - 35.0, grounded=True)
        self.assertEqual(mask.shape, (10,))
        self.assertEqual(mask[2], 0.0, "RUN_R directly into deadly water pool should be masked out")
        self.assertEqual(mask[0], 1.0, "IDLE safely before pool should remain allowed")


# ------------------------------------------------------------------ 3. CTDE-MAPPO Trainer & TeacherPolicy

class TestTrainTeacher(unittest.TestCase):
    def test_oracle_mlp_weight_export_roundtrip_and_param_count(self):
        actor = tt.OracleCommMLPActor(obs_dim=to.OBS_DIM_V2, hidden_dim=to.HIDDEN_DIM)
        self.assertEqual(actor.num_parameters(), br.N_WEIGHTS_V2)
        blob = actor.export_v8_weights()
        self.assertEqual(blob.dtype, np.float32)
        self.assertEqual(blob.shape, (br.N_WEIGHTS_V2,))

        # Reload into fresh actor and verify exact forward equality
        actor2 = tt.OracleCommMLPActor(obs_dim=to.OBS_DIM_V2, hidden_dim=to.HIDDEN_DIM)
        actor2.load_v8_weights(blob)
        x = torch.randn(4, to.OBS_DIM_V2)
        with torch.no_grad():
            y1 = actor.forward_raw(x)
            y2 = actor2.forward_raw(x)
        torch.testing.assert_close(y1, y2, atol=1e-6, rtol=1e-6)

    def test_strong_no_comm_strictly_ignores_messages(self):
        actor = tt.StrongNoCommGRUActor(obs_dim=to.OBS_DIM_V2)
        actor.eval()
        x1 = torch.randn(2, to.OBS_DIM_V2)
        x2 = x1.clone()
        x2[:, to.OBS_DIM_V1 : to.OBS_DIM_V1 + to.TASK_QUEUE_DIM] = 99.0  # flood TaskQueue dims
        with torch.no_grad():
            a1, c1, _ = actor(x1)
            a2, c2, _ = actor(x2)
        torch.testing.assert_close(a1, a2, atol=0.0, rtol=0.0)
        self.assertTrue((c1.argmax(dim=-1) == 0).all())
        self.assertTrue((c2.argmax(dim=-1) == 0).all())

    def test_ctde_mappo_updates_both_modes_and_checkpoint_roundtrip(self):
        for mode in ("oracle_comm", "strong_no_comm"):
            trainer = tt.CTDEMAPPOTrainer(tt.MAPPOConfig(mode=mode, ppo_epochs=2, minibatch_size=16, device="cpu"))
            batch = tt.collect_synthetic_rollout_batch(trainer, level=1, num_episodes=2, horizon=12, seed=7)
            stats = trainer.update(batch)
            self.assertTrue(np.isfinite(stats["policy_loss"]))
            self.assertTrue(np.isfinite(stats["value_loss"]))
            if mode == "strong_no_comm":
                self.assertEqual(stats["comm_loss"], 0.0)

            pol = trainer.policy(metadata={"test": mode})
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f"{mode}.pt"
                pol.save_checkpoint(ckpt)
                if mode == "oracle_comm":
                    self.assertTrue(ckpt.with_suffix(".v8.bin").exists())
                loaded = tt.TeacherPolicy.from_checkpoint(ckpt, device="cpu")
                obs = np.random.default_rng(0).normal(size=to.OBS_DIM_V3).astype(np.float32)
                d1 = pol.act(obs, greedy=True)
                d2 = loaded.act(obs, greedy=True)
                self.assertEqual(d1.action_id, d2.action_id)
                self.assertEqual(d1.action_str, ccg10.ccg10_string(d1.action_id))
                self.assertEqual(d1.comm_id, d2.comm_id)
                if mode == "strong_no_comm":
                    self.assertEqual(d2.comm_id, 0)
                    self.assertEqual(d2.comm_name, "NONE")

                # Safe exploration subset always includes greedy optimal action c*
                sampled, c_star, dec = loaded.sample_safe_exploration(obs, delta_safe=0.5, temperature=0.5)
                self.assertEqual(c_star, dec.action_id)
                self.assertIn(sampled, loaded.safe_action_subset(obs, delta_safe=0.5))


# ------------------------------------------------------------------ 4. Delta J_oracle Benchmark Tests

class TestEvalOracleDelta(unittest.TestCase):
    def test_delta_j_oracle_ccr_and_silent_controls_report(self):
        levels = [1, 4, 5, 3, 6, 12, 26]

        def mock_runner(lv: int, mech: str, policy_name: str, cc: cs.ConflictConfig, seed: int) -> eod.EpisodeOutcome:
            if cs.is_independent_control(lv):
                # Silent controls: both oracle and no_comm win equally, zero chatter
                return eod.EpisodeOutcome(lv, mech, policy_name, seed, success=True, team_return=9.5, steps=80, messages_sent=0)
            if policy_name == "oracle_comm":
                return eod.EpisodeOutcome(lv, mech, policy_name, seed, success=True, team_return=9.0, steps=120, messages_sent=3)
            if policy_name == "strong_no_comm":
                win = (seed % 3 == 0)  # ~33% win rate -> Delta J_oracle = +0.667 >= 0.25
                return eod.EpisodeOutcome(lv, mech, policy_name, seed, success=win, team_return=2.0 if win else -2.0, steps=200, messages_sent=0)
            # Candidate policy captures 50% of headroom (2/3 wins -> CCR = 0.5)
            win = (seed % 3 != 2)
            return eod.EpisodeOutcome(lv, mech, policy_name, seed, success=win, team_return=5.5 if win else -1.0, steps=150, messages_sent=2)

        report = eod.evaluate_with_runner(
            levels,
            mechanisms=("mech1", "mech2"),
            runner=mock_runner,
            seeds=(0, 1, 2),
            candidate_names=("sema_v3",),
        )
        self.assertTrue(report["verdict"]["conflict_headroom_pass"])
        self.assertTrue(report["verdict"]["silent_controls_pass"])
        self.assertTrue(report["verdict"]["strong_no_comm_silent"])
        self.assertAlmostEqual(report["by_mechanism"]["mech1"]["delta_j_oracle"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(report["by_mechanism"]["mech1"]["candidates"]["sema_v3"]["ccr"], 0.5, places=5)
        self.assertEqual(report["silent_controls"]["levels"], [3, 6, 12, 26])
        self.assertEqual(report["silent_controls"]["mean_abs_delta_j"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            jp, mp = eod.write_oracle_delta_report(report, td)
            self.assertTrue(jp.exists() and mp.exists())
            parsed = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(parsed["verdict"], report["verdict"])
            md = mp.read_text(encoding="utf-8")
            self.assertIn("Delta J_oracle", md)
            self.assertIn("CCR", md)
            self.assertIn("Independent Silent Controls", md)


# ------------------------------------------------------------------ 5. V8 Browser Integration Tests

try:
    import playwright  # noqa: F401
    BROWSER_READY = br.GW.exists()
except ImportError:
    BROWSER_READY = False


@unittest.skipUnless(BROWSER_READY, "needs playwright and third_party/GameScaling")
class TestV8TeacherIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = asyncio.new_event_loop()
        cls.pool = br.RolloutPool(1)
        cls.loop.run_until_complete(cls.pool.__aenter__())
        cls.loop.run_until_complete(cls.pool.load(0, 1))

    @classmethod
    def tearDownClass(cls):
        cls.loop.run_until_complete(cls.pool.__aexit__(None, None, None))
        cls.loop.close()

    def go(self, coro):
        return self.loop.run_until_complete(coro)

    def test_pytorch_mlp_exact_match_v8_wasm_v1_and_v2(self):
        """PyTorch OracleCommMLPActor forward pass matches V8 WASM __semaBatchRollout.forward() numerically."""
        page = self.pool.pages[0]
        rng = np.random.default_rng(42)
        for obs_dim in (br.OBS_DIM, br.OBS_DIM_V2, br.OBS_DIM_V3):
            with self.subTest(obs_dim=obs_dim):
                torch.manual_seed(obs_dim)
                actor = tt.OracleCommMLPActor(obs_dim=obs_dim, hidden_dim=br.HIDDEN)
                actor.eval()
                blob = actor.export_v8_weights()
                x_np = rng.normal(size=obs_dim).astype(np.float32)
                with torch.no_grad():
                    y_pt = actor.forward_raw(torch.from_numpy(x_np)).numpy()
                b64 = base64.b64encode(blob.tobytes()).decode()
                y_v8 = np.array(
                    self.go(page.evaluate("([w, x]) => __semaBatchRollout.forward(w, new Float32Array(x))", [b64, x_np.tolist()])),
                    dtype=np.float32,
                )
                # The kernel gives 32 numbers, those behind the outputs of the network are the padding of its SIMD rows.
                np.testing.assert_allclose(y_v8[:len(y_pt)], y_pt, rtol=1e-4, atol=1e-4)
                self.assertFalse(y_v8[len(y_pt):].any())

    def test_wasm_batch2_bit_exact_vs_two_batch1_and_pytorch(self):
        """WASM batch=2 `forward2(w, x0, x1)` MUST be bit-for-bit identical to two batch=1 calls (and match PyTorch)."""
        page = self.pool.pages[0]
        rng = np.random.default_rng(123)
        for obs_dim in (br.OBS_DIM, br.OBS_DIM_V2, br.OBS_DIM_V3):
            with self.subTest(obs_dim=obs_dim):
                torch.manual_seed(obs_dim + 7)
                actor = tt.OracleCommMLPActor(obs_dim=obs_dim, hidden_dim=br.HIDDEN)
                actor.eval()
                blob = actor.export_v8_weights()
                b64 = base64.b64encode(blob.tobytes()).decode()

                # Exercise all 4 zero/nonzero combinations plus signed -0.0
                x0 = rng.normal(size=obs_dim).astype(np.float32)
                x1 = rng.normal(size=obs_dim).astype(np.float32)
                x0[0::4] = 0.0
                x1[0::4] = 0.0
                x0[1::4] = -0.0
                x1[2::4] = 0.0

                y0_b1, y1_b1, y_b2 = self.go(
                    page.evaluate(
                        """([w, x0, x1]) => {
                          const B = __semaBatchRollout;
                          const a = B.forward(w, new Float32Array(x0));
                          const b = B.forward(w, new Float32Array(x1));
                          const c = B.forward2(w, new Float32Array(x0), new Float32Array(x1));
                          return [a, b, c];
                        }""",
                        [b64, x0.tolist(), x1.tolist()],
                    )
                )
                a1 = np.array(y0_b1, dtype=np.float32)
                b1 = np.array(y1_b1, dtype=np.float32)
                a2 = np.array(y_b2[0], dtype=np.float32)
                b2 = np.array(y_b2[1], dtype=np.float32)

                # Strict bit-for-bit equality (0 differing bits!)
                self.assertTrue(np.array_equal(a2.view(np.uint32), a1.view(np.uint32)), f"y0 bit mismatch: {a2} vs {a1}")
                self.assertTrue(np.array_equal(b2.view(np.uint32), b1.view(np.uint32)), f"y1 bit mismatch: {b2} vs {b1}")

                # Also verify numerical agreement with PyTorch
                with torch.no_grad():
                    pt0 = actor.forward_raw(torch.from_numpy(x0)).numpy()
                    pt1 = actor.forward_raw(torch.from_numpy(x1)).numpy()
                np.testing.assert_allclose(a2[:len(pt0)], pt0, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(b2[:len(pt1)], pt1, rtol=1e-4, atol=1e-4)

    def test_v8_observe_v2_information_shielding_and_mech_hooks(self):
        """In-page observeV2 shields partner coords, enforces Mech I freeze, Mech II fog + phase flip, and TaskQueue."""
        page = self.pool.pages[0]
        # 1. Bit-identical partner coordinate shielding in live Box2D engine
        a, b = self.go(
            page.evaluate(
                """() => {
                  const N = __semaSnapshot, B = __semaBatchRollout;
                  const g = window.__fbwg_game || (window.Phaser && window.Phaser.GAMES && window.Phaser.GAMES[0]);
                  const s = g.state.getCurrentState();
                  N.save("shield_t");
                  const a = B.observeV2(0, { step: 5, maxSteps: 300 });
                  const q = s.pers2.body.data;
                  q.m_xf.p.x -= 8; q.m_xf.p.y -= 4; q.m_linearVelocity.x = 6; s.pers2.prohibitJump = true;
                  const b = B.observeV2(0, { step: 5, maxSteps: 300 });
                  N.load("shield_t"); N.drop("shield_t");
                  return [a, b];
                }"""
            )
        )
        self.assertEqual(len(a), br.OBS_DIM_V2)
        self.assertEqual(a, b)

        # 2. V2 closed-loop rollout with TaskQueue + Mech I freeze delay
        actor = tt.OracleCommMLPActor(obs_dim=br.OBS_DIM_V2)
        with torch.no_grad():
            # Deterministic actor outputting RUN_R (2) and NEED (1)
            actor.fc3.weight.zero_()
            actor.fc3.bias.zero_()
            actor.fc3.bias[2] = 5.0
            actor.fc3.bias[10 + 1] = 5.0
        w = actor.export_v8_weights()
        cc_m1 = cs.build_conflict_scenario(1, mechanism="mech1", tau_priv=5, delayed_role="fb", seed=0)
        res = self.go(
            self.pool.run_page(
                0,
                w,
                {
                    "episodes": [{"seed": 1, "conflict": cc_m1.to_js_config()}],
                    "maxSteps": 10,
                    "greedy": True,
                    "obs": True,
                    "obsVersion": 2,
                    "comm": True,
                    "dagNodes": br.serialize_dag_nodes(1),
                },
            )
        )
        self.assertEqual(res["obsVersion"], 2)
        ep = br.decode(res["episodes"][0], obs_dim=br.OBS_DIM_V2)
        self.assertEqual(ep["obs"].shape, (ep["steps"], 2, br.OBS_DIM_V2))
        self.assertEqual(ep["commActions"].shape, (ep["steps"], 2))
        # Mech I: fb frozen for steps 0..4 -> obs[t, 0, 383] == 1, wg NEVER sees fb's freeze (obs[t, 1, 383] == 0)
        self.assertTrue((ep["obs"][:5, 0, 383] == 1.0).all())
        self.assertTrue((ep["obs"][5:, 0, 383] == 0.0).all())
        self.assertTrue((ep["obs"][:, 1, 383] == 0.0).all())
        # fb stays horizontally frozen during steps 0..4, then moves right
        self.assertLess(abs(float(ep["states"][4, 0] - ep["states"][0, 0])), 2.0)
        self.assertGreater(float(ep["states"][-1, 0] - ep["states"][4, 0]), 50.0)
        # TaskQueue delivered NEED messages in-page
        self.assertGreater(len(ep["messages"]), 0)
        self.assertEqual(ep["obs"][2, 1, 365], 1.0)  # wg has open incoming task from fb

        # 3. Mech II fog-of-war + phase flip cleanly restores base snapshot
        cc_m2 = cs.build_conflict_scenario(1, mechanism="mech2", theta="B", fog_radius_tiles=6, seed=0)
        res2 = self.go(
            self.pool.run_page(
                0,
                w,
                {
                    "episodes": [{"seed": 2, "conflict": cc_m2.to_js_config()}],
                    "maxSteps": 5,
                    "greedy": True,
                    "obs": True,
                    "obsVersion": 2,
                    "comm": False,
                },
            )
        )
        ep2 = br.decode(res2["episodes"][0], obs_dim=br.OBS_DIM_V2)
        self.assertTrue((ep2["obs"][:, :, 382] == 1.0).all())  # fog flag set
        self.assertTrue((ep2["commActions"] == 0).all())  # comm=False forces NONE
        self.assertEqual(float(np.abs(ep2["obs"][:, :, 358:374]).sum()), 0.0)  # TaskQueue zeroed

    def test_v8_strict_v3_protocol_zero_orphans_parity_and_cut(self):
        """V8 strict-v3: 0% orphan rate, exact masked commLogp vs PyTorch, waypoint non-hijack, Mech I remote mask, cut=True."""
        page = self.pool.pages[0]
        # 1. Verify JS observeV2 vs Python build_actor_obs parity under Mech I remote masking & incoming task non-hijack
        mech_snap, js_obs_plain, js_obs_inc = self.go(
            page.evaluate(
                """(conf) => {
                  const B = __semaBatchRollout, M = window.__semaMechanisms();
                  const g = window.__fbwg_game || (window.Phaser && window.Phaser.GAMES && window.Phaser.GAMES[0]);
                  const s = g.state.getCurrentState(), b1 = s.pers1.body.data;
                  // Use exact unrounded Box2D coords (mechanisms.js rounds display coords to 0.1px)
                  M.chars.fb.x = -b1.m_xf.p.x * 32; M.chars.fb.y = -b1.m_xf.p.y * 32;
                  M.chars.fb.vx = b1.m_linearVelocity.x; M.chars.fb.vy = b1.m_linearVelocity.y;      // the recorder's sign
                  const a = B.observeV2(0, { step: 5, maxSteps: 300, conflict: conf, comm: true });
                  const q = {
                    open: [{ id: 1, sender: 1, commId: 1, group: 4, tx: 1100, ty: 100, acked: false, ready: false }],
                    lastRecv: [{ commId: 1, step: 4, group: 4, tx: 1100, ty: 100 }, null],
                  };
                  const b = B.observeV2(0, { step: 5, maxSteps: 300, queue: q, conflict: conf, comm: true });
                  return [M, a, b];
                }""",
                cs.build_conflict_scenario(1, "mech1", tau_priv=80, delayed_role="wg", seed=0).to_js_config(),
            )
        )
        js_plain = np.array(js_obs_plain, dtype=np.float32)
        js_inc = np.array(js_obs_inc, dtype=np.float32)
        cc_m1 = cs.build_conflict_scenario(1, "mech1", tau_priv=80, delayed_role="wg", seed=0)
        tq = to.TeacherTaskQueue()
        tq.send_primitive("wg", 1, step=3, group=4, target_xy=(1100.0, 100.0))
        tq.deliver(4)
        py_inc = to.build_actor_obs(1, "fb", mech_snap, step=5, max_steps=300, task_queue=tq, conflict_cfg=cc_m1)
        # Bit-exact parity on physics + doors + terrain + masked remote devices (0..357), TaskQueue (358..373), flags (382..383 in version 2 of the page, 391..392 in Python)
        np.testing.assert_allclose(js_inc[:358], py_inc[:358], atol=1e-6)
        np.testing.assert_allclose(js_inc[358:374], py_inc[358:374], atol=1e-6)
        np.testing.assert_allclose(js_inc[382:384], py_inc[391:393], atol=1e-6)
        # Waypoint dims 374..381 MUST NOT be hijacked by incoming task!
        self.assertTrue(np.array_equal(js_plain[374:382], js_inc[374:382]))
        # Incoming target coords in obs[368..369] resolved to L1 g=4 static lever (304, 640), NOT (1100, 100)
        self.assertAlmostEqual(float(js_inc[368]), (304.0 - float(mech_snap["chars"]["fb"]["x"])) / to.MAP_PX_W, places=4)
        self.assertAlmostEqual(float(js_inc[369]), (640.0 - float(mech_snap["chars"]["fb"]["y"])) / to.MAP_PX_H, places=4)

        # 2. Stochastic strict-v3 rollout: exact masked commLogp vs PyTorch, 0 illegal commActions, 0% orphan rate!
        torch.manual_seed(17)
        actor = tt.OracleCommMLPActor(obs_dim=br.OBS_DIM_V3)
        actor.eval()
        w = actor.export_v8_weights()
        cc_m1_fb = cs.build_conflict_scenario(1, "mech1", tau_priv=40, delayed_role="fb", seed=1)
        cc_m2_b = cs.build_conflict_scenario(1, "mech2", theta="B", seed=1)
        cfg_strict = {
            "episodes": [
                {"seed": 11, "conflict": cc_m1_fb.to_js_config()},
                {"seed": 12, "conflict": cc_m2_b.to_js_config()},
            ],
            "maxSteps": 45,
            "greedy": False,
            "obs": True,
            "obsVersion": 3,
            "comm": True,
            **sv.kernel_config(1, sv.PROTOCOL),
            "dagNodes": br.serialize_dag_nodes(1),
        }
        res_s = self.go(self.pool.run_page(0, w, cfg_strict))
        for ep_raw in res_s["episodes"]:
            ep = br.decode(ep_raw, obs_dim=br.OBS_DIM_V3)
            self.assertIn("commMask", ep)
            self.assertEqual(ep["commMask"].shape, (ep["steps"], 2))
            self.assertTrue(((ep["commMask"] & 1) == 1).all())
            # Every sampled commAction must have its legal bit set
            chosen_bits = (ep["commMask"] >> ep["commActions"]) & 1
            self.assertTrue((chosen_bits == 1).all(), "strict-v3 sampled an illegal comm primitive!")
            # Zero orphan rate
            audit = to.audit_messages_orphan_rate(ep["messages"])
            self.assertEqual(audit["orphan_rate"], 0.0, f"Orphan messages found: {audit}")
            # Exact PyTorch masked log_softmax parity on commLogp
            with torch.no_grad():
                _, c_logits, _ = actor(torch.from_numpy(ep["obs"].copy()).reshape(-1, br.OBS_DIM_V3))
            c_logits = c_logits.reshape(ep["steps"], 2, to.N_COMM)
            legal_bool = torch.from_numpy(to.comm_mask_to_bool(ep["commMask"]))
            masked = c_logits.masked_fill(~legal_bool, -1e9)
            pt_lp = torch.log_softmax(masked, dim=-1).gather(-1, torch.from_numpy(ep["commActions"].astype(np.int64))[..., None])[..., 0].numpy()
            np.testing.assert_allclose(ep["commLogp"], pt_lp, atol=1e-4)

        # Mech I episode: frozen fb MUST have HOLD (bit 2) legal at step 0, NEED (bit 1) illegal
        ep_m1 = br.decode(res_s["episodes"][0], obs_dim=br.OBS_DIM_V3)
        self.assertTrue(bool((ep_m1["commMask"][0, 0] >> 2) & 1))
        self.assertFalse(bool((ep_m1["commMask"][0, 0] >> 1) & 1))

        # 3. cfg.cut=True counterfactual: commActions/commMask logged, ZERO messages delivered, TaskQueue zeroed
        res_cut = self.go(self.pool.run_page(0, w, dict(cfg_strict, cut=True)))
        ep_cut = br.decode(res_cut["episodes"][0], obs_dim=br.OBS_DIM_V3)
        self.assertEqual(len(ep_cut["messages"]), 0)
        self.assertEqual(float(np.abs(ep_cut["obs"][:, :, 358:383]).sum()), 0.0)
        self.assertTrue((ep_cut["commMask"][0, 0] == ep_m1["commMask"][0, 0]))
        self.assertGreater(int((ep_cut["commActions"] > 0).sum()), 0)

        # 4. Partner private_delay MUST NOT leak into receiver's JS commMask even when mechanism="none"
        cc_n0 = cs.ConflictConfig(level=1, mechanism="none", private_delay_fb=0, private_delay_wg=0).to_js_config()
        cc_np80 = cs.ConflictConfig(level=1, mechanism="none", private_delay_fb=0, private_delay_wg=80).to_js_config()
        res_leak = self.go(self.pool.run_page(0, w, {
            "episodes": [{"seed": 21, "conflict": cc_n0}, {"seed": 21, "conflict": cc_np80}],
            "maxSteps": 3, "greedy": True, "obs": False, "obsVersion": 3, "comm": True,
            **sv.kernel_config(1, sv.PROTOCOL), "dagNodes": br.serialize_dag_nodes(1),
        }))
        m_a = br.decode(res_leak["episodes"][0], obs_dim=br.OBS_DIM_V3)["commMask"][0, 0]
        m_b = br.decode(res_leak["episodes"][1], obs_dim=br.OBS_DIM_V3)["commMask"][0, 0]
        self.assertEqual(int(m_a), int(m_b))
        self.assertFalse(bool((int(m_b) >> 2) & 1))

    def test_browser_2step_safety_mask_preserves_snapshot(self):
        page = self.pool.pages[0]
        before = self.go(page.evaluate("() => __semaSnapshot.physics()"))
        mask = self.go(to.compute_safety_mask_browser(page, "fb", partner_action=0, horizon=2))
        after = self.go(page.evaluate("() => __semaSnapshot.physics()"))
        self.assertEqual(mask.shape, (10,))
        self.assertGreater(float(mask.sum()), 0.0)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
