"""The real-game environment of Stage 1 data generation and Stage 2 DAgger (tools/live_env.py), on the real game.

Needs Chromium and third_party/ (skipped otherwise). About two minutes on a machine without a GPU.
"""
import base64
import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import live_env as le  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402

try:
    import playwright  # noqa: F401
    MISSING = None if (le.GW / "games" / "benchmark").exists() else "third_party games not installed"
except ImportError:
    MISSING = "playwright not installed"
try:
    import torch  # noqa: F401
    NO_TORCH = None
except ImportError:
    NO_TORCH = "torch not installed"

REFS = json.loads(le.REF_ACTIONS.read_text(encoding="utf-8"))
PHYSICS = "() => JSON.stringify([window.__semaSnapshot.physics(), window.__semaRng.getState()])"
BODIES = """() => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState();
  return [s.pers1, s.pers2].flatMap(p => { const b = p.body.data;
    return [-b.m_xf.p.x * 32, -b.m_xf.p.y * 32, -b.m_linearVelocity.x, -b.m_linearVelocity.y]; }); }"""

POOL = None


def setUpModule():
    global POOL
    if MISSING is None:
        POOL = le.LivePool(1).__enter__()


def tearDownModule():
    if POOL is not None:
        POOL.__exit__(None, None, None)


def both_views(env):
    env._frames = None                                     # draw again instead of using what was kept
    return [env.capture_dual_frames(r) for r in le.ROLES]


def old_views(env):
    """The two pictures with a hidden partner of the old three-picture capture: what Fireboy sees, what Watergirl sees."""
    f = env._call("() => window.__semaRec.capture3(0.9, 'bitmap', null)")["frames"]
    return [f["hide_wg"], f["hide_fb"]]


def fresh_record(env):
    env._rec = None
    return env.get_step_record()


GEMS = """() => { const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState(), l = s.game.layers.underGround;
  const gems = c => c.filter(o => o.children && o.children.some(k => String(k._frame && k._frame.name).startsWith("diamond_"))).length;
  return { drawn: gems(l.children), taken: s.__semaGems.taken.map(t => t.by), bob: s.__semaGems.taken.map(t => t.twin.children[0].y) }; }"""


@unittest.skipIf(MISSING, MISSING)
class PartnerGems(unittest.TestCase):
    """The gems the partner took stay in the student's picture; the game goes on as if nobody had looked."""
    LEVEL, STEPS = 3, 60

    def play(self, env, stop=None, still=None):
        for t in range(env.steps_done, stop or self.STEPS):
            env.step(*(0 if r == still else a for r, a in zip(le.ROLES, REFS[str(self.LEVEL)]["actions"][t])))

    def test_each_student_sees_what_its_partner_took(self):
        env = POOL.open(0, self.LEVEL, 1)
        env.save_snapshot("start")
        start, first = env._call(GEMS), both_views(env)
        self.play(env)
        end, views, old = env._call(GEMS), both_views(env), old_views(env)
        self.assertEqual(set(end["taken"]), set(le.ROLES))
        self.assertEqual((start["taken"], end["drawn"]), ([], start["drawn"] - len(end["taken"])))   # the scene itself is the game's
        self.assertEqual(env._call(GEMS), end)             # drawing leaves nothing behind
        self.assertEqual(both_views(env), views)
        for i, role in enumerate(le.ROLES):
            keep = "r => { const g = Phaser.GAMES[0].state.getCurrentState().__semaGems; g.all = g.taken; g.taken = g.taken.filter(t => t.by !== r); }"
            env._call(keep, le.ROLES[1 - i])               # forget the partner's gems: only now is there a difference
            self.assertNotEqual(both_views(env)[i], views[i], role)
            self.assertNotEqual(old_views(env)[i], old[i], role)
            env._call("() => { const g = Phaser.GAMES[0].state.getCurrentState().__semaGems; g.taken = g.all; delete g.all; }")
            env._call(keep, role)                          # forget its own: it does not see those anyway
            self.assertEqual(both_views(env)[i], views[i], role)
            self.assertEqual(old_views(env)[i], old[i], role)
            env._call("() => { const g = Phaser.GAMES[0].state.getCurrentState().__semaGems; g.taken = g.all; delete g.all; }")
        env.load_snapshot("start")                         # back before the first gem, and once more
        self.assertEqual(env._call(GEMS), start)
        self.assertEqual(both_views(env), first)
        self.play(env)
        self.assertEqual(env._call(GEMS), end)
        self.assertEqual(both_views(env), views)

    def test_the_game_does_not_notice(self):
        got = []
        for watched in (True, False):
            env = POOL.open(0, self.LEVEL, 1)
            if not watched:                                # the gems of the game itself again
                env._call("() => { const s = Phaser.GAMES[0].state.getCurrentState(); s.game.layers.underGround.children.forEach(o => { "
                          "if (o.__semaGrabbed) o.grabbed = o.__semaGrabbed; }); }")
            self.play(env)
            self.assertEqual(bool(env._call(GEMS)["taken"]), watched)
            got.append(env._call(PHYSICS))
        self.assertEqual(*got)

    def test_a_student_cannot_tell_whether_its_partner_took_one(self):
        """A pair of tools/check_gem_leak.py: the partner plays or stands still, Mechanism I hides the rest. While the teacher
        observations are the same, the pictures are the same bytes."""
        import check_gem_leak as cg

        level, i, steps = 12, 0, 12
        now = cs.build_conflict_scenario(level, "mech1", tau_priv=0, seed=1)
        env = POOL.open(0, level, 1, conflict=now)
        env.save_snapshot("start")
        a = cg.play(env, i, level, False, now, steps)
        self.assertIn("wg", env._call(GEMS)["taken"])
        env.load_snapshot("start")
        b = cg.play(env, i, level, True, replace(now, delayed_role="wg", private_delay_wg=cg.DELAY), steps)
        self.assertTrue(any(x["gems"] != y["gems"] for x, y in zip(a, b)))
        for t, (x, y) in enumerate(zip(a, b)):
            self.assertEqual(x["obs"].tolist(), y["obs"].tolist())
            self.assertTrue(x["frames"] == y["frames"], t)


HINTS = """() => { const s = Phaser.GAMES[0].state.getCurrentState(), l = s.root.children.filter(c => c.name === "tutorial");
  return { shown: (s.tutorialTexts || []).map(t => !!t.shown), layers: l.map(c => [c.visible, c.children.length]) }; }"""


@unittest.skipIf(MISSING, MISSING)
class NoHints(unittest.TestCase):
    """The texts of level 1 fade in for either character. No student sees them, and the game goes on as if nobody had looked."""

    def play(self, look, steps=30):
        env = POOL.open(0, 1, 1)
        for t in range(steps):
            if look:
                both_views(env), old_views(env)
            env.step(*REFS["1"]["actions"][t])
        return env

    def test_the_texts_are_never_drawn_whatever_they_do(self):
        env = self.play(False)
        hints, views, old = env._call(HINTS), both_views(env), old_views(env)
        self.assertTrue(any(hints["shown"]) and hints["layers"] and all(v and n for v, n in hints["layers"]), hints)
        self.assertEqual(env._call(HINTS), hints)          # drawing leaves nothing behind
        layer = 'Phaser.GAMES[0].state.getCurrentState().root.children.filter(c => c.name === "tutorial")'
        env._call(f"() => {layer}.forEach(c => c.children.forEach(o => {{ o.__was = o.visible; o.visible = false; }}))")
        self.assertEqual((both_views(env), old_views(env)), (views, old))
        env._call(f"() => {layer}.forEach(c => c.children.forEach(o => {{ o.visible = o.__was; }}))")
        env._call(f"() => {layer}.forEach(c => {{ c.name = 'something else'; }})")      # only now are they in the picture
        shown, shown_old = both_views(env), old_views(env)
        for i, role in enumerate(le.ROLES):
            self.assertNotEqual(shown[i], views[i], role)
            self.assertNotEqual(shown_old[i], old[i], role)

    def test_the_game_does_not_notice(self):
        self.assertEqual(*(self.play(look)._call(PHYSICS) for look in (True, False)))


class Guards(unittest.TestCase):
    def test_holdout_levels_are_refused(self):
        pool = le.LivePool(1)                              # no browser: refused before anything is loaded
        for lv in (10, 13, 14, 18, 22, 25, 29, 32):
            with self.assertRaises(ValueError):
                pool.open(0, lv, 1)

    def test_ref_teacher_is_one_hot(self):
        out = le.ref_action_teacher(6)("wg", {}, sf.TaskQueue(), 0)
        self.assertEqual(out["action_probs"].index(1.0), REFS["6"]["actions"][0][1])


@unittest.skipIf(MISSING, MISSING)
class Episode(unittest.TestCase):
    def same(self, a, b):
        self.assertTrue(a == b)                            # assertEqual takes minutes to describe a difference this long

    def test_restore_gives_back_everything_and_the_reference_still_succeeds(self):
        for lv in (12, 1):                                 # level 1 has the texts that a restore draws differently
            with self.subTest(level=lv):
                acts = REFS[str(lv)]["actions"]
                env = POOL.open(0, lv, 1000 + lv)
                k = 20
                for a in acts[:k]:
                    env.step(*a)
                before = env._call(PHYSICS)
                frames, rec = both_views(env), fresh_record(env)
                self.same(env._call(PHYSICS), before)      # looking changes nothing
                self.assertNotEqual(frames[0], frames[1])
                env.save_snapshot("x")
                astray = [(7, 3), (7, 3), (2, 2)] + acts[k : k + 12]
                for a in astray:
                    env.step(*a)
                after = env._call(PHYSICS), both_views(env)
                self.assertNotEqual(after[0], before)
                env.load_snapshot("x")
                self.same(env._call(PHYSICS), before)
                self.same(both_views(env), frames)
                self.same(fresh_record(env), rec)
                self.assertEqual(env.steps_done, k)
                for a in astray:
                    env.step(*a)
                self.same(env._call(PHYSICS), after[0])
                self.same(both_views(env), after[1])
                env.load_snapshot("x")
                env.drop_snapshot("x")
                with self.assertRaises(KeyError):
                    env.load_snapshot("x")
                for n, a in enumerate(acts[k:], k + 1):
                    rec = env.step(*a)
                    if rec["mechanisms"]["terminal"]:
                        break
                self.assertEqual((rec["mechanisms"]["terminal"], n), ("success", len(acts)))
                self.assertIs(env.step(2, 2), rec, "nothing moves after the end")

    def test_ring_takes_the_private_delay_back_too(self):
        conflict = cs.build_conflict_scenario(5, mechanism="mech1", tau_priv=25, delayed_role="fb", seed=0)
        env = POOL.open(0, 5, 1005, conflict=conflict)
        x0 = env._call(BODIES)[0]
        states = []
        for _ in range(28):
            env.push_ring(20)
            states.append(env._call(PHYSICS))
            env.step(2, 0)                                 # Fireboy wants to go right; he may from step 25 on
        self.assertGreater(env._call(BODIES)[0], x0 + 20)
        self.assertFalse(env.restore_ring(20), "only 20 states are kept")
        self.assertTrue(env.restore_ring(12))
        self.assertEqual((env.steps_done, env.restores), (15, 1))
        self.same(env._call(PHYSICS), states[15])
        for _ in range(9):
            env.step(2, 0)
        self.assertAlmostEqual(env._call(BODIES)[0], x0, delta=1.0)
        env.step(2, 0), env.step(2, 0)
        self.assertGreater(env._call(BODIES)[0], x0 + 5)
        env.clear_ring()
        self.assertFalse(env.restore_ring(0))


@unittest.skipIf(MISSING or NO_TORCH, MISSING or NO_TORCH)
class SameAsTraining(unittest.TestCase):
    """The game and the teacher's input are the same as in batch_rollout.js, where the teacher is trained."""

    def test_jitter_freeze_flip_fog_and_queue(self):
        import batch_rollout as br
        import gen_teacher_data as gtd
        import numpy as np

        lv, jitter, n = 5, (7.25, -11.5), 45
        acts = REFS[str(lv)]["actions"][:n]
        dag = br.serialize_dag_nodes(lv)
        for kw in ({"mechanism": "mech1", "tau_priv": 25}, {"mechanism": "mech2", "theta": "B"}):
            with self.subTest(**kw):
                conflict = cs.build_conflict_scenario(lv, seed=3, **kw)
                env = POOL.open(0, lv, 1000 + lv, conflict=conflict, jitter_px=jitter)
                comm, q = gtd.TeacherComm(lv, se.load_sidecar(lv), conflict), sf.TaskQueue(level=lv)
                comm.env = env
                sent, seen, bodies = [[0, 0] for _ in range(n)], [], []
                for t, a in enumerate(acts):
                    q.deliver(t)
                    rec = env.get_step_record()
                    seen.append([env.teacher_obs(r, t, comm.page_queue(q), dag) for r in le.ROLES])
                    # Every primitive with something to refer to: a request, its answers, its end; then the other way round.
                    ask = 2 if kw["mechanism"] == "mech1" else 1       # a HOLD needs a button or a pulley, a NEED a gate in view
                    want = {3: ("fb", ask), 6: ("wg", 5), 12: ("wg", 3), 18: ("fb", 4), 24: ("wg", ask), 28: ("fb", 5), 33: ("wg", 4)}         # (4 only if it has passed the gate)
                    if t in want:
                        role, cid = want[t]
                        comm.step = t
                        header, info = comm.header(role, cid, rec, q)
                        if header:
                            q.send(role, header, t, about=info, at=env.bodies()["chars"][role])
                            sent[t][le.ROLES.index(role)] = cid
                    env.step(*a)
                    bodies.append(env._call(BODIES))
                self.assertGreaterEqual(sum(map(sum, sent)), 10)
                env = POOL.open(0, lv, 1000 + lv)
                ep = env._call("c => window.__semaBatchRollout(null, c)", {
                    "episodes": [{"seed": 0, "actions": acts, "commActions": sent, "jitter": jitter, "conflict": conflict.to_js_config()}],
                    "maxSteps": 300, "obsVersion": 3, "comm": True, "obs": True, "dagNodes": dag, **sv.kernel_config(lv, sv.PROTOCOL)})["episodes"][0]
                f32 = lambda b: np.frombuffer(base64.b64decode(b), "<f4").reshape(n, -1)  # noqa: E731
                np.testing.assert_array_equal(np.float32(bodies), f32(ep["states"])[:, :8])
                mine, theirs = np.float32(seen).reshape(2 * n, -1), f32(ep["obs"]).reshape(2 * n, -1)
                np.testing.assert_array_equal(mine[:, :358], theirs[:, :358])
                np.testing.assert_array_equal(mine[:, 358:], theirs[:, 358:])

    def test_a_request_tells_the_place_of_the_button_on_the_map(self):
        """What the partner is told is the static place of the group's button, exactly as in the strict-v3 kernel, neither the
        gate's nor the moving body's (that was the old protocol's). And the group is the one of the nearest gate."""
        import numpy as np
        import batch_rollout as br
        import gen_teacher_data as gtd

        found = 0
        for lv in (5, 20):
            conflict = cs.build_conflict_scenario(lv, "mech2", theta="A", seed=3)
            env, comm = POOL.open(0, lv, 1000 + lv, conflict=conflict), gtd.TeacherComm(lv, se.load_sidecar(lv), conflict)
            comm.env, acts, ask = env, REFS[str(lv)]["actions"][:120], None
            for t, a in enumerate(acts):
                comm.step = t
                ask = next(((t, i, may.need) for i, r in enumerate(le.ROLES)
                            if (may := comm.legal(r, env.get_step_record(), sf.TaskQueue())).need), None)
                if ask:
                    break
                env.step(*a)
            if ask is None:
                continue
            found += 1
            t, who, need = ask
            env = POOL.open(0, lv, 1000 + lv)
            ep = br.decode(env._call("c => window.__semaBatchRollout(null, c)", {
                "episodes": [{"seed": 0, "actions": acts, "conflict": conflict.to_js_config(),
                              "commActions": [[int((k, i) == (t, who)) for i in range(2)] for k in range(len(acts))]}],
                "maxSteps": 300, "obsVersion": 3, "comm": True, "obs": True, **sv.kernel_config(lv, sv.PROTOCOL),
                "dagNodes": br.serialize_dag_nodes(lv)})["episodes"][0], obs_dim=br.OBS_DIM_V3)
            self.assertEqual(ep["messages"][0][:4], [t + 1, who, 1, need.group])
            x, y = np.asarray(ep["states"])[t, [4, 5] if who == 0 else [0, 1]]                   # the partner, when it hears it
            theirs = ep["obs"][t + 1][1 - who][368] * 1248 + x, ep["obs"][t + 1][1 - who][369] * 928 + y
            np.testing.assert_allclose(comm.rules.trigger(need.group, (x, y)), theirs, atol=1e-3)
        self.assertGreater(found, 0)

    def test_restore_takes_back_what_the_fog_hid(self):
        import batch_rollout as br
        import gen_teacher_data as gtd

        lv = 5
        conflict = cs.build_conflict_scenario(lv, seed=3, mechanism="mech2", theta="B")
        env = POOL.open(0, lv, 1000 + lv, conflict=conflict)
        dag, q = br.serialize_dag_nodes(lv), gtd.TeacherComm(lv, se.load_sidecar(lv), conflict).page_queue(sf.TaskQueue())
        look = lambda t: [env.teacher_obs(r, t, q, dag) for r in le.ROLES]  # noqa: E731
        first, seen = look(0), env._seen
        self.assertTrue(any(m["on"] or m["recv"] for m in seen.values()))
        env.save_snapshot("m")
        for t, a in enumerate(REFS[str(lv)]["actions"][:40], 1):
            env.step(*a)
            look(t)
        self.assertNotEqual(env._seen, seen)
        env.load_snapshot("m")
        self.assertEqual(env._seen, seen)
        self.assertEqual(look(0), first)
        self.assertEqual(set(env._seen["fb"]), {"on", "recv", "turns", "was"})
        # Joined on the way without what was seen before: refused under a mask, and nothing to refuse without one.
        env._seen = {}
        with self.assertRaisesRegex(ValueError, "under a mask"):
            look(1)
        env.conflict = None
        look(1)

    def test_teacher_with_a_memory_goes_back_with_the_game(self):
        """oracle_comm_gru: watched while somebody else plays, rewound, asked twice, and never asked out of turn."""
        import gen_teacher_data as gtd
        import torch
        import train_teacher as tt

        lv = 5
        torch.manual_seed(0)
        policy = tt.TeacherPolicy(tt.OracleCommGRUActor(), mode="oracle_comm_gru",
                                  metadata={"horizon": 450, "protocol": sv.PROTOCOL, "memory_rule": s5.MEMORY_RULE, "scenario_rule": s5.SCENARIO_RULE})
        with tempfile.TemporaryDirectory() as tmp:         # through the loader that DAgger, data generation and VoI use
            make = gtd.load_teacher(policy.save_checkpoint(Path(tmp) / "level_05.pt"), levels=(5,))
            policy.metadata["level"] = 5
            policy.save_checkpoint(Path(tmp) / "level_05.pt")
            with self.assertRaisesRegex(SystemExit, "trained on level 5"):
                gtd.load_teacher(Path(tmp) / "level_05.pt", levels=(6,))
        env = POOL.open(0, lv, 1000 + lv)
        fn, _ = make(env, cs.ConflictConfig(level=lv))
        q, acts, seen = sf.TaskQueue(), REFS[str(lv)]["actions"], []
        look = env.teacher_obs
        env.teacher_obs = lambda *a: seen.append(look(*a)) or seen[-1]
        out = {}
        for t in range(14):
            env.push_ring(20)
            for r in le.ROLES:
                if t < 10:
                    fn.observe(r, env.get_step_record(), q, t)
                else:
                    out[t, r] = fn(r, env.get_step_record(), q, t)
            env.step(*acts[t])
        self.assertAlmostEqual(seen[2 * 9][11], 1 - 9 / 450, places=5)       # the time left, by the limit of its training
        # The network run over all observations at once gives what the steps gave.
        obs = torch.tensor(seen, dtype=torch.float32).reshape(14, 2, -1).transpose(0, 1)
        with torch.no_grad():
            _, comm, _ = policy.actor(obs)
        for t in range(10, 14):
            for i, r in enumerate(le.ROLES):
                got = torch.from_numpy(out[t, r].comm_logits)
                self.assertTrue(got[0] > -1e8)
                torch.testing.assert_close(got[got > -1e8], comm[i, t][got > -1e8], atol=1e-5, rtol=0)      # the others are illegal
        end = env.carried
        self.assertTrue(env.restore_ring(3))               # to the state of step 10, before the teacher looked at it
        for t in range(10, 14):
            for _ in range(2):                             # asked twice about a step: the same answer
                for r in le.ROLES:
                    again = fn(r, env.get_step_record(), q, t)
                    self.assertTrue((again.comm_logits == out[t, r].comm_logits).all())
            env.step(*acts[t])
        for r in le.ROLES:
            self.assertTrue(torch.equal(env.carried[r]["after"], end[r]["after"]))
        env.step(0, 0)
        with self.assertRaisesRegex(ValueError, "observe"):
            fn("fb", env.get_step_record(), q, 15)
        with self.assertRaisesRegex(ValueError, "."):
            gtd.make_teacher_policy_fn(policy, lv)

    def test_message_twin(self):
        """Level 20: Watergirl needs a platform; Fireboy moves it only if he gets the message."""
        import gen_teacher_data as gtd

        lv, t0 = 20, 25
        ref = le.ref_action_teacher(lv)

        def teacher(role, rec, q, t):
            waits = role == "fb" and t > t0 and not q.open
            out = {"action_probs": [1.0] + [0.0] * 9, "comm_id": 0} if waits else ref(role, rec, q, t)
            return {**out, "comm_id": int(role == "wg" and t == t0)}

        env = POOL.open(0, lv, 1000 + lv)
        sidecar = se.load_sidecar(lv)
        with tempfile.TemporaryDirectory() as tmp:
            res = gtd.collect_episode_from_env(
                env, teacher, episode="e", sidecar=sidecar, frames_dir=Path(tmp), seed=1,
                cfg=gtd.DataGenConfig(levels=(lv,), max_steps_per_ep=t0 + 2),
                comm_header_fn=gtd.TeacherComm(lv, sidecar).header)
        self.assertEqual(len(res["twins"]), 1)
        twin = res["twins"][0]
        self.assertTrue(twin.frames_bit_identical and twin.action_diverged and twin.validation_a["valid"])
        self.assertEqual(env.steps_done, t0 + 2, "the episode goes on from where the twin was forked")


@unittest.skipIf(MISSING or NO_TORCH, MISSING or NO_TORCH)
class EntryPoints(unittest.TestCase):
    def test_generate_dataset_and_continue(self):
        import gen_teacher_data as gtd

        with tempfile.TemporaryDirectory() as tmp:
            args = ["--smoke-ref", "--levels", "12", "--pages", "1", "--target-twins", "0", "--out", tmp]
            self.assertEqual(gtd.main([*args, "--target-steps", "1"]), 0)
            self.assertEqual(gtd.main([*args, "--target-steps", "44"]), 0)
            with self.assertRaises(SystemExit):
                gtd.main([*args, "--target-steps", "44", "--seed", "1"])
            s = json.loads((Path(tmp) / "summary.json").read_text())
            rows = [json.loads(x) for x in (Path(tmp) / "stage1_main.jsonl").read_text().splitlines()]
            self.assertEqual((s["episodes_kept"], s["env_steps"], s["main_samples"]), (2, 86, 172))
            self.assertEqual((s["outcomes"], len(rows), len({r["id"] for r in rows})), ({"success": 2}, 172, 172))
            self.assertTrue(all(r["not_for_training"] and Path(r["current"]["ego_image"]).exists() for r in rows))

    def test_dagger_from_a_served_model(self):
        """The command line, with a checkpoint of an untrained teacher and a server that always answers LEFT."""
        import batch_rollout as br
        import ccg10
        import dagger_rewind as dr
        import train_teacher as tt

        asked = []

        class Server(BaseHTTPRequestHandler):
            def do_GET(self):                              # /v1/models: which prompt the model was trained with
                body = json.dumps({"data": [{"id": "m", "sema_prompt": pc.V31}]}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                asked.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                text = "<think>\n\n</think>\n\n" + ccg10.ccg10_string(1)
                body = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "teacher.pt"
                policy = tt.TeacherPolicy.from_v8_blob(br.random_weights_v3(0))
                policy.metadata.update(protocol=sv.PROTOCOL, memory_rule=s5.MEMORY_RULE, scenario_rule=s5.SCENARIO_RULE)
                policy.save_checkpoint(ckpt, export_blob=False)
                out = Path(tmp) / "out"
                args = ["--teacher-ckpt", str(ckpt), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--levels", "6",
                        "--pages", "1", "--max-episodes", "1", "--target-steps", "1", "--seed", "1", "--out", str(out)]
                self.assertEqual(dr.main(args), 0)
                s = json.loads((out / "summary.json").read_text())
                rows = [json.loads(x) for x in (out / "dagger_r1.jsonl").read_text().splitlines()]
                with self.assertRaises(SystemExit):
                    dr.main(args)
        finally:
            srv.shutdown()
            srv.server_close()
        # An untrained teacher takes over, but need not get anywhere: samples come from accepted takeovers only.
        self.assertGreater(s["takeovers"], 0)
        self.assertEqual(s["accepted"] + sum(s["rejected"].values()), s["takeovers"])
        self.assertEqual(s["recovery_steps"] > 0, s["accepted"] > 0)
        self.assertEqual((s["samples"], len(rows)), (2 * s["recovery_steps"],) * 2)
        self.assertEqual({r["source"] for r in rows}, {"stage2_dagger_r1"} if rows else set())
        images = [sum(p["type"] == "image_url" for m in b["messages"] if isinstance(m["content"], list) for p in m["content"])
                  for b in asked]
        self.assertEqual((images[0], images[2], asked[0]["action_space"]), (2, 4, "ccg10"))

    def test_dagger_keeps_a_recovery(self):
        """Level 20: the "VLM" stands still, the teacher is the reference; it gets on, and its steps become samples."""
        import dagger_rewind as dr

        with tempfile.TemporaryDirectory() as tmp:
            # Stalls early enough to go back to step 0, where the reference fits.
            cfg = dr.DaggerConfig(levels=(20,), max_rewinds_per_ep=1, max_vlm_steps=40, stall_steps=10, output_dir=tmp)
            s = dr.collect_recoveries(cfg, lambda env, _c: (le.ref_action_teacher(20), None),
                                      lambda _env, _seed: lambda role, rec, q, t: (0, None), pages=1, max_episodes=1)
            rows = [json.loads(x) for x in (Path(tmp) / "dagger_r1.jsonl").read_text().splitlines()]
            log = json.loads((Path(tmp) / "episodes.jsonl").read_text())
        self.assertEqual((s["takeovers"], s["accepted"], s["teacher_outcomes"]), (1, 1, {"recovered": 1}), log)
        self.assertEqual((s["samples"], len(rows), s["recovery_steps"], s["rejected"]), (60, 60, 30, {}))
        self.assertEqual({r["source"] for r in rows}, {"stage2_dagger_r1"})


@unittest.skipIf(MISSING, MISSING)
class Pool(unittest.TestCase):
    def test_a_bad_episode_is_skipped_and_many_stop_the_run(self):
        got = []
        with le.LivePool(1) as pool:
            def play(i, job):
                if job == "bad":
                    raise RuntimeError("lost")
                return pool.open(i, 12, 1012).get_step_record()["mechanisms"]["terminal"]

            self.assertEqual(pool.run([12, "bad", 12], play, lambda j, r: got.append((j, r))), 1)
            self.assertEqual(got, [(12, None), (12, None)])
            with self.assertRaises(RuntimeError):
                pool.run(["bad"] * 9, play, lambda j, r: None)


if __name__ == "__main__":
    unittest.main()
