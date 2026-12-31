"""Stage 0.5 kernel & reward checks: in-page GRU, per-episode snapshot starts, Mech II phase flip, winning runs pay."""
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import torch
    import batch_rollout as br
    import strict_v3 as sv
    import conflict_scenarios as cs
    import stage05_train as s5
    import teacher_obs as to
    READY = (br.GW / "games" / "benchmark" / "12_fireboy-and-watergirl" / "index.html").exists()
except ImportError:
    READY = False

GATES_JS = """(conf) => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState(), out = [];
  const look = () => out.push(s.objects.map(o => [o.options.type, String((o.options.properties || {}).group), +o.state || 0,
    o.joint && o.joint.GetJointTranslation ? o.joint.GetJointTranslation() : 0, o.signal != null]));
  look();
  window.__semaBatchRollout(null, {episodes: [{seed: 0, conflict: conf, actions: Array(25).fill([0, 0])}], obsVersion: 2, comm: false,
    onFrame: (t, f) => { if (t === 24 && f === 11) look(); }});
  look(); return out; }"""


@unittest.skipUnless(READY, "needs third_party games, torch and a browser")
class Stage05Kernel(unittest.TestCase):
    def run_env(self, level, fn):
        async def go():
            env = s5.LevelEnv(level, points=6)
            async with env:
                return await fn(env)
        return asyncio.run(go())

    def test_gru_forward_equals_torch_over_whole_episodes(self):
        async def fn(env):
            L = s5.Learner("no_comm_gru", seed=3)
            eps = await env.play(L.actor.export_v8_weights(), [s5.scenario(5, m, 7)[0] for m in ("mech1", "mech2")], comm=False)
            for ep in eps:                                 # two episodes: the hidden state starts at zero in each
                self.assertGreater(ep["steps"], 50)
                self.assertFalse(ep["obs"][:, :, 358:383].any(), "message channel must be empty")
                with torch.no_grad():
                    logits = L.actor(torch.from_numpy(ep["obs"].copy()).transpose(0, 1))[0]
                lp = torch.log_softmax(logits, -1).gather(-1, torch.from_numpy(ep["actions"].astype(np.int64)).T[..., None])[..., 0].T
                self.assertLess(float((lp - torch.from_numpy(ep["logp"].copy())).abs().max()), 1e-4)
        self.run_env(5, fn)

    def test_exploration_mixture_reports_its_own_probability(self):
        async def fn(env):
            L = s5.Learner("no_comm_mlp", seed=3)
            ep = (await env.play(L.weights(), [{"seed": 5, "explore": [40, 0.5], "maxLen": 60}], comm=False))[0]
            with torch.no_grad():
                p = torch.softmax(L.policy().actor(torch.from_numpy(ep["obs"].copy()))[0], -1)
            p = p.gather(-1, torch.from_numpy(ep["actions"].astype(np.int64))[..., None])[..., 0].numpy()
            p[:40] = 0.5 * p[:40] + 0.05
            self.assertLess(float(np.abs(np.log(p) - ep["logp"]).max()), 1e-4)
        self.run_env(5, fn)

    def test_what_was_seen_before_the_fog_hid_it_is_remembered(self):
        """Level 4: the lever is pulled around step 85 and then left behind. The stage fraction (dim 386) must not fall back to
        "nothing done", and may not know more than the episode without fog."""
        async def fn(env):
            fog = s5.scenario(4, "fog", 0)[1].to_js_config()
            clear, foggy = await env.play(None, [{"seed": 0, "actions": env.ref["actions"]},
                                                 {"seed": 0, "actions": env.ref["actions"], "conflict": fog}], comm=False)
            self.assertTrue(np.array_equal(clear["states"], foggy["states"]))
            self.assertGreater(clear["obs"][-1, 0, 386], 0)
            for role in (0, 1):
                seen = foggy["obs"][:, role, 386]
                self.assertEqual(seen[0], 0)
            fb = foggy["obs"][:, 0, 386]
            first = int(np.flatnonzero(fb > 0)[0])
            self.assertTrue((fb[first:] > 0).all())
        self.run_env(4, fn)

    def test_a_lever_pulled_out_of_sight_of_its_platform_is_done(self):
        """Level 15: Fireboy passes the platforms of group 51 and then pulls their lever, more than 6 tiles away from them. Its
        waypoint must move on in the step in which the lever turns, as without the mask. (theta = B: test_teacher_v3.py, and below for the kernel.)"""
        async def fn(env):
            lever = next(i for i, d in enumerate(env.devices) if d["g"] == 51 and d["trig"])
            fog = s5.scenario(15, "fog", 0)[1]
            for cc in (fog, s5.scenario(15, "mech1", 0)[1]):
                acts = env.ref["actions"][:60]
                masked, clear = await env.play(None, [{"seed": 0, "actions": acts, "conflict": c.to_js_config()} for c in (cc, s5.lift(cc))],
                                               comm=False, protocol=None)
                self.assertTrue(np.array_equal(masked["states"], clear["states"]))
                turns = [t for t, _f, i, _v in masked["events"] if i == lever]
                self.assertTrue(turns, "the reference run pulls the lever early")
                t = turns[0] + 1
                self.assertGreater(np.hypot(*(masked["states"][t, :2] - (624, 848))), 192)
                own = lambda ep: ep["obs"][t:t + 4, 0, 383:386]  # noqa: E731
                np.testing.assert_allclose(own(masked), own(clear), atol=1e-6)
                self.assertGreater(float(np.abs(clear["obs"][t, 0, 383] - clear["obs"][t - 2, 0, 383])), 0.1)
        self.run_env(15, fn)

    def test_memory_of_the_kernel_equals_the_python_one(self):
        """sawTriggers() and teacher_obs._saw_triggers() on the same random sights."""
        async def fn(env):
            rng = np.random.default_rng(1)
            for _ in range(20):
                sights, py, want, initial = [], {"on": {}, "recv": {}}, [], {g: bool(rng.integers(2)) for g in range(3)}
                for step in range(60):
                    now, doors = ({int(g): int(rng.integers(2)) for g in rng.permutation(3)[:rng.integers(3)]} for _ in range(2))
                    sights.append([*({str(g): v for g, v in d.items()} for d in (now, doors)), step == 0])
                    py["recv"].update(doors)
                    to._saw_triggers(py, now, doors, initial, step == 0)
                    want.append([{str(g): int(v) if k == "recv" else list(v) for g, v in py[k].items()} for k in ("recv", "turns", "was")])
                got = await env.pool.pages[0].evaluate("""([initial, sights]) => { const m = {on: {}, recv: {}}; return sights.map(([now, doors, start]) => {
                    Object.assign(m.recv, doors); window.__semaBatchRollout.sawTriggers(m, now, doors, initial, start);
                    return JSON.parse(JSON.stringify([m.recv, m.turns, m.was])); }); }""", [{str(g): int(v) for g, v in initial.items()}, sights])
                self.assertEqual(got, want)
        self.run_env(3, fn)

    def test_strict_v3_protocol_mech1_freeze_and_silent_control(self):
        """Level 4 (Mech I, tau=80 on fb): frozen fb cannot emit NEED, can emit proactive HOLD, 0% orphans.
        Level 3 (silent control): strict-v3 commMask is NONE-only and emits 0 messages."""
        async def fn(env):
            learner = s5.Learner("oracle_comm", seed=2)
            cc = cs.build_conflict_scenario(4, "mech1", tau_priv=80, delayed_role="fb", seed=0)
            res = await env.pool.run_page(0, learner.weights(), {
                "episodes": [{"seed": 0, "conflict": cc.to_js_config(), "maxLen": 90}],
                "maxSteps": env.H, "obsVersion": 3, "obs": True, "comm": True,
                **sv.kernel_config(4, sv.PROTOCOL), "dagNodes": br.serialize_dag_nodes(4),
            })
            ep = br.decode(res["episodes"][0], obs_dim=br.OBS_DIM_V3)
            self.assertTrue(((ep["commMask"][:80, 0] & (1 << 1)) == 0).all())   # NEED illegal while frozen
            self.assertTrue(bool(ep["commMask"][0, 0] & (1 << 2)))              # proactive HOLD legal in Mech I
            self.assertEqual(to.audit_messages_orphan_rate(ep["messages"])["orphan_rate"], 0.0)
        self.run_env(4, fn)

        async def quiet(env):
            learner = s5.Learner("oracle_comm", seed=2)
            cc = cs.build_conflict_scenario(3, "mech1", tau_priv=80, delayed_role="fb", seed=0)
            res = await env.pool.run_page(0, learner.weights(), {
                "episodes": [{"seed": 0, "conflict": cc.to_js_config(), "maxLen": 60}],
                "maxSteps": env.H, "obsVersion": 3, "obs": True, "comm": True,
                **sv.kernel_config(3, sv.PROTOCOL), "dagNodes": br.serialize_dag_nodes(3),
            })
            ep = br.decode(res["episodes"][0], obs_dim=br.OBS_DIM_V3)
            self.assertTrue((ep["commMask"] == 1).all())
            self.assertTrue((ep["commActions"] == 0).all())
            self.assertEqual(len(ep["messages"]), 0)
        self.run_env(3, quiet)

    def test_the_route_does_not_go_on_without_the_lever(self):
        """Level 9: Fireboy's way passes the lever that stops the wind around step 58."""
        async def fn(env):
            t_lever = env.shape.sync[0][0]
            ep = (await env.play(None, [{"seed": 0, "actions": env.ref["actions"]}], comm=False))[0]
            self.assertGreater(env.shape.trace(ep)["route"], len(env.shape.route) - 8)
            ep["events"], ep["dev0"] = [], ep["dev0"]                # the same way, but the lever never moves
            self.assertLessEqual(env.shape.trace(ep)["route"], t_lever)
        self.run_env(9, fn)

    def test_a_gate_that_must_stay_open_holds_up_the_route(self):
        async def fn(env):
            ref = (await env.play(None, [{"seed": 0, "actions": env.ref["actions"]}], comm=False))[0]
            loose = env.shape.trace(ref, None, None)
            env.shape.strict = 2
            strict = env.shape.trace(ref, None, None)
            # The reference run never loses one; some progress only counts a few steps later, when the partner is through.
            self.assertAlmostEqual(float(strict["r"].sum()), float(loose["r"].sum()), places=2)
            self.assertEqual(strict["route"], loose["route"])
            t = next(a for a, _, g in env.shape.holds if g == 1) + 20               # group 1 is pushed once and stays open
            shut = [(s, f, i, 0 if env.shape.group[i] == 1 else v) for s, f, i, v in ref["events"]]
            without = env.shape.trace(dict(ref, events=shut), None, None)
            self.assertLess(without["route"], t)
            self.assertEqual(env.shape.lost(frozenset({3}), t), 1)
        self.run_env(30, fn)

    def test_practice_in_fog_starts_with_what_was_seen_on_the_way(self):
        """Level 4: the first observation of a practice episode is the one that the way from the beginning has there."""
        async def fn(env):
            _, cc = s5.scenario(4, "fog", 0)
            acts, fog = env.ref["actions"], cc.to_js_config()
            way = (await env.play(None, [{"seed": 0, "actions": acts, "conflict": fog}], comm=False))[0]
            ks = range(0, len(env.starts), 5)
            eps = await env.play(None, [{"seed": 0, "from": env.starts[k]["key"], "t0": env.starts[k]["t0"], "conflict": fog,
                                         "known": env.known(k, cc), "actions": acts[env.starts[k]["t0"]:][:1]} for k in ks], comm=False)
            for k, e in zip(ks, eps):
                np.testing.assert_allclose(e["obs"][0], way["obs"][env.starts[k]["t0"]], atol=1e-3)
        self.run_env(4, fn)

    def test_the_recurrent_oracle_plays_the_same_in_the_page(self):
        """Actions and messages of oracle_comm_gru under strict-v3: masked log-probabilities of the kernel against PyTorch,
        messages arriving with 0% orphans."""
        async def fn(env):
            learner = s5.Learner("oracle_comm_gru")
            cc = cs.build_conflict_scenario(1, "mech1", tau_priv=40, delayed_role="fb", seed=3)
            res = await env.pool.run_page(0, learner.weights(), {
                "episodes": [{"seed": 3, "conflict": cc.to_js_config(), "maxLen": 60}],
                "maxSteps": env.H, "obsVersion": 3, "obs": True, "comm": True,
                **sv.kernel_config(1, sv.PROTOCOL), "dagNodes": br.serialize_dag_nodes(1),
            })
            ep = br.decode(res["episodes"][0], obs_dim=br.OBS_DIM_V3)
            actor = s5.merged(learner.actor, learner.k, learner.c)
            with torch.no_grad():
                la, lc, _ = actor(torch.from_numpy(ep["obs"].copy()).transpose(0, 1))
            want_a = torch.log_softmax(la, -1).transpose(0, 1).gather(-1, torch.from_numpy(ep["actions"].astype(np.int64))[..., None])[..., 0]
            np.testing.assert_allclose(ep["logp"], want_a.numpy(), atol=2e-3)
            legal_c = torch.from_numpy(to.comm_mask_to_bool(ep["commMask"])).transpose(0, 1)
            lc_masked = lc.masked_fill(~legal_c, -1e9)
            want_c = torch.log_softmax(lc_masked, -1).transpose(0, 1).gather(-1, torch.from_numpy(ep["commActions"].astype(np.int64))[..., None])[..., 0]
            np.testing.assert_allclose(ep["commLogp"], want_c.numpy(), atol=2e-3)
            self.assertGreater(len(ep["messages"]), 0)
            self.assertEqual(to.audit_messages_orphan_rate(ep["messages"])["orphan_rate"], 0.0)
            self.assertGreater(float(np.abs(ep["obs"][:, :, 358:374]).sum()), 0)
        self.run_env(1, fn)

    def test_inverted_gates_can_open_a_direct_way(self):
        """Level 11: closed gates keep Fireboy from his door, inverted ones let both walk there. Only `direct`
        accepts a gate that is open too early, and with it standing still earns nothing."""
        async def fn(env):
            sh, sp = env.shape, env.shape.spawn
            flip = frozenset(s5.cs.build_conflict_scenario(11, "mech2", theta="B", flip_groups=(2, 3), seed=0).flip_groups)
            way = lambda on: [sh.to_door(r, sp[4 * c], sp[4 * c + 1], on) for c, r in enumerate(("fb", "wg"))]  # noqa: E731
            self.assertIsNone(way(frozenset())[0])
            self.assertTrue(all(d is not None and d < 60 for d in way(flip)))
            for direct in (False, True):
                sh.direct = direct
                self.assertEqual({sh.right(g, flip, 0) for g in flip}, {direct})
            cc = s5.lift(s5.cs.build_conflict_scenario(11, "mech2", theta="B", flip_groups=(2, 3), seed=0))
            ep = (await env.play(None, [{"seed": 0, "conflict": cc.to_js_config(), "actions": [[0, 0]] * 20}], comm=False))[0]
            self.assertLess(abs(float(sh.trace(ep, None, cc)["r"].sum())), 0.5)           # sh.direct is still set
        self.run_env(11, fn)

    def test_the_run_is_the_same_without_the_fog(self):
        """What the imitation in distill() rests on: the actions of a run in fog, replayed without it, lead to the same states."""
        async def fn(env):
            e, cc = s5.scenario(4, "mech2", 5)
            learner = s5.Learner("oracle_comm")
            a = (await env.play(learner.weights(), [dict(e, maxLen=80)], comm=True))[0]
            b = (await env.play(None, [dict(e, conflict=s5.lift(cc).to_js_config(), actions=a["actions"].tolist())], comm=False))[0]
            np.testing.assert_array_equal(a["states"], b["states"])
            self.assertGreater(float(np.abs(a["obs"][:, :, 218:358] - b["obs"][:, :, 218:358]).max()), 0)
        self.run_env(4, fn)

    def test_a_pause_keeps_one_character_still(self):
        async def fn(env):
            w = s5.Learner("no_comm_mlp").weights()
            ep, left = await env.play(w, [{"seed": 1, "pause": [1, 5, 20]}, {"seed": 1, "pause": [1, 5, 4, 1]}], comm=False)
            self.assertTrue((left["actions"][5:9, 1] == 1).all())
            with torch.no_grad():
                lp = torch.log_softmax(s5.Learner("no_comm_mlp").policy().actor(torch.from_numpy(left["obs"][:, 1].copy()))[0], -1)
            self.assertLess(float(np.abs(lp[5:9, 1].numpy() - left["logp"][5:9, 1]).max()), 1e-4)
            self.assertTrue((ep["actions"][5:25, 1] == 0).all())
            self.assertTrue((ep["actions"][5:25, 0] != 0).any())
            self.assertTrue(((ep["logp"][5:25, 1] < 0) & (ep["logp"][5:25, 1] > -6)).all())
        self.run_env(6, fn)

    def test_an_episode_going_nowhere_is_stopped_early(self):
        async def fn(env):
            idle, ref = await env.play(None, [{"seed": 0, "stall": 20, "actions": [[0, 0]] * 100},
                                              {"seed": 0, "stall": 40, "actions": env.ref["actions"]}], comm=False)
            self.assertEqual(idle["outcome"], "timeout")
            self.assertLess(idle["steps"], 30)
            self.assertEqual((ref["outcome"], ref["steps"]), ("success", env.ref["steps"]))
        self.run_env(5, fn)

    def test_scaled_training_input_is_folded_into_the_exported_network(self):
        x = torch.rand(5, 393)
        for fam in s5.FAMILIES:
            L = s5.Learner(fam, seed=1)
            pol = L.policy()
            with torch.no_grad():
                a, b = L.actor((x - L.c) * L.k)[0], pol.actor(x)[0]
                self.assertLess(float((a - b).abs().max()), 1e-4)
                s = torch.rand(4, 80)
                self.assertLess(float((L.V(s).sum(1) * L.var ** 0.5 + 2 * L.mean - pol.critic(s)).abs().max()), 1e-5)

    def test_starts_along_the_reference_and_reward_of_winning(self):
        async def fn(env):
            n = env.ref["steps"]
            for st in env.starts:
                ep = (await env.play(None, [{"seed": 0, "from": st["key"], "t0": st["t0"],
                                             "actions": env.ref["actions"][st["t0"]:]}], comm=False))[0]
                self.assertEqual((ep["outcome"], ep["steps"]), ("success", n - st["t0"]))
                self.assertAlmostEqual(float(ep["obs"][0, 0, 11]), 1 - st["t0"] / env.H, places=5)
            full = (await env.play(None, [{"seed": 0, "actions": env.ref["actions"]}], comm=False))[0]
            idle = (await env.play(None, [{"seed": 0, "actions": [[0, 0]] * 200}], comm=False))[0]
            value = lambda ep: float(np.sum(env.shape.trace(ep)["r"].sum(1) * env.gamma ** np.arange(ep["steps"])))  # noqa: E731
            self.assertGreater(value(full), value(idle) + 3)
        self.run_env(7, fn)                                # the old reward gave this winning run -4.4

    def test_phase_flip_moves_the_gate_and_leaves_the_trigger(self):
        async def fn(env):
            page = env.pool.pages[0]
            # Level 5 has no fog-separated groups at R=6 (all levers <= 189.4px); explicit flip_groups=(0,) tests physics
            self.assertEqual(cs.build_conflict_scenario(5, "mech2", theta="B").flip_groups, ())
            flipped = cs.build_conflict_scenario(5, "mech2", theta="B", flip_groups=(0,)).to_js_config()
            nominal = cs.build_conflict_scenario(5, "mech2", theta="A", flip_groups=(0,)).to_js_config()
            before, after, restored = await page.evaluate(GATES_JS, flipped)
            groups = [str(g) for g in flipped["flip_groups"]]
            self.assertTrue(groups)
            moved = 0
            for b, a, r in zip(before, after, restored):
                self.assertEqual(b, r, "the call must return to its start state")
                if a[1] not in groups:
                    continue
                if a[4]:
                    self.assertEqual(a[2], b[2], "a lever or button must look untouched")
                else:
                    self.assertEqual((b[2], a[2]), (0, 1))
                    moved += abs(a[3] - b[3]) > 0.5
            self.assertGreater(moved, 0)
            _, a2, _ = await page.evaluate(GATES_JS, nominal)
            self.assertEqual([x[2] for x in a2], [x[2] for x in before])
        self.run_env(5, fn)

    def test_a_door_sinking_in_the_winning_frame_is_still_a_win(self):
        """The engine sets `ended` when both doors are up; the kernel used to ask for both doors up afterwards as well, missed
        such wins and ran into the next screen of the game."""
        js = """(acts) => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState();
          const r = window.__semaBatchRollout(null, {episodes: [{seed: 0, actions: acts}], maxSteps: 600, obsVersion: 2, comm: false,
            onFrame: () => { if (s.ended) s.door1.isUp = false; }}).episodes[0];
          return [r.outcome, r.steps]; }"""

        async def fn(env):
            self.assertEqual(await env.pool.pages[0].evaluate(js, env.ref["actions"]), ["success", env.ref["steps"]])
        self.run_env(12, fn)


@unittest.skipUnless(READY, "needs the browser kernel")
class TestMemoryOnTheWay(unittest.TestCase):
    def test_a_start_on_the_way_carries_the_memory(self):
        async def run():
            async with s5.LevelEnv(11) as env:
                fog = s5.scenario(11, "fog", 0)[1]
                acts, js, kw = env.ref["actions"], fog.to_js_config(), {"comm": False, "protocol": None}
                whole = (await env.play(None, [{"seed": 0, "actions": acts, "conflict": js}], **kw))[0]["memory"]
                part = lambda k: {"seed": 0, "from": env.starts[k]["key"], "t0": env.starts[k]["t0"], "conflict": js,  # noqa: E731
                                  "actions": acts[env.starts[k]["t0"]:]}
                ks = range(0, len(env.starts), 5)
                for e in await env.play(None, [dict(part(k), known=env.known(k, fog)) for k in ks], **kw):
                    self.assertEqual(e["memory"], whole)
                with self.assertRaisesRegex(Exception, "known.memory"):     # not taken for the start of the level
                    await env.play(None, [part(0)], **kw)
        asyncio.run(run())


class TestOldWaypointWeights(unittest.TestCase):
    def test_families_of_the_old_kernel_are_refused(self):
        for fam in s5.FAMILIES:
            for meta in ({}, {"memory_rule": None}, {"memory_rule": "own-sight-v1"}, {"memory_rule": "own-sight-v2"}, {"memory_rule": "own-sight-v3"}):
                with self.assertRaises(ValueError):
                    s5.require_current({"scenario_rule": s5.SCENARIO_RULE, **meta}, fam, 15)
            with self.assertRaises(ValueError):             # the masks of before the operator was kept blind
                s5.require_current({"memory_rule": s5.MEMORY_RULE}, fam, 15)
            s5.require_current({"memory_rule": s5.MEMORY_RULE, "scenario_rule": s5.SCENARIO_RULE}, fam, 15)
        for fam in ("skill", s5.VIEW):                      # they saw no mask
            s5.require_current({}, fam, 15)


if __name__ == "__main__":
    unittest.main()
