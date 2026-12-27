"""The real-game environment of Stage 1 data generation and Stage 2 DAgger (tools/live_env.py), on the real game.

Needs Chromium and third_party/ (skipped otherwise). About two minutes on a machine without a GPU.
"""
import base64
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import live_env as le  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402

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


def fresh_record(env):
    env._rec = None
    return env.get_step_record()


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
                comm, q = gtd.TeacherComm(lv, se.load_sidecar(lv), conflict), sf.TaskQueue()
                sent, seen, bodies = [[0, 0] for _ in range(n)], [], []
                for t, a in enumerate(acts):
                    q.deliver(t)
                    rec = env.get_step_record()
                    seen.append([env.teacher_obs(r, t, comm.page_queue(q), dag) for r in le.ROLES])
                    # Every primitive with something to refer to: a request, its answers, its end; then the other way round.
                    want = {3: ("fb", 2), 6: ("wg", 5), 12: ("wg", 3), 18: ("fb", 4), 24: ("wg", 1), 28: ("fb", 5), 33: ("wg", 4)}
                    if t in want:
                        role, cid = want[t]
                        header, _info = comm.header(role, cid, rec, q)
                        if header:
                            q.send(role, header, t)
                            sent[t][le.ROLES.index(role)] = cid
                    env.step(*a)
                    bodies.append(env._call(BODIES))
                self.assertGreaterEqual(sum(map(sum, sent)), 10)
                env = POOL.open(0, lv, 1000 + lv)
                ep = env._call("c => window.__semaBatchRollout(null, c)", {
                    "episodes": [{"seed": 0, "actions": acts, "commActions": sent, "jitter": jitter, "conflict": conflict.to_js_config()}],
                    "maxSteps": 300, "obsVersion": 2, "comm": True, "obs": True, "dagNodes": dag})["episodes"][0]
                f32 = lambda b: np.frombuffer(base64.b64decode(b), "<f4").reshape(n, -1)  # noqa: E731
                np.testing.assert_array_equal(np.float32(bodies), f32(ep["states"])[:, :8])
                mine, theirs = np.float32(seen).reshape(2 * n, -1), f32(ep["obs"]).reshape(2 * n, -1)
                np.testing.assert_array_equal(mine[:, :358], theirs[:, :358])
                # Message targets come from mechanisms.js, which rounds to 0.1 px.
                np.testing.assert_allclose(mine[:, 358:], theirs[:, 358:], atol=1e-4)

    def test_a_request_is_about_the_same_device_as_in_training(self):
        """nearestGroupTarget(): group of every NEED sent along the reference, in the page and by TeacherComm."""
        import batch_rollout as br
        import gen_teacher_data as gtd

        for lv in (5, 20):
            for kw in ({"mechanism": "none"}, {"mechanism": "mech2", "theta": "A"}):
                with self.subTest(level=lv, **kw):
                    acts, conflict = REFS[str(lv)]["actions"][:100], cs.build_conflict_scenario(lv, seed=3, **kw)
                    env, comm = POOL.open(0, lv, 1000 + lv, conflict=conflict), gtd.TeacherComm(lv, se.load_sidecar(lv), conflict)
                    mine, sent = [], [[int(t % 12 == 0), int(t % 12 == 6)] for t in range(len(acts))]
                    for t, a in enumerate(acts):
                        for i, r in enumerate(le.ROLES):
                            if sent[t][i]:
                                near = comm._nearest_group(r, env.get_step_record())
                                mine.append([t + 1, i, near[0] if near else -1])
                        env.step(*a)
                    env = POOL.open(0, lv, 1000 + lv)
                    ep = env._call("c => window.__semaBatchRollout(null, c)", {
                        "episodes": [{"seed": 0, "actions": acts, "commActions": sent, "conflict": conflict.to_js_config()}],
                        "maxSteps": 300, "obsVersion": 2, "comm": True, "dagNodes": br.serialize_dag_nodes(lv)})["episodes"][0]
                    theirs = [[t, who, g] for t, who, _cid, g in ep["messages"]]
                    self.assertGreater(len(theirs), 8)
                    self.assertEqual(theirs, [m for m in mine if m[0] < len(acts)][: len(theirs)])

    def test_a_request_for_a_button_is_about_the_place_of_its_body(self):
        """The recorder has no position for buttons. What the partner is told is the body's, as in training, not the map's."""
        import numpy as np
        import batch_rollout as br
        import gen_teacher_data as gtd

        found = 0
        for lv in (5, 20):
            conflict = cs.build_conflict_scenario(lv, "mech2", theta="A", seed=3)
            env, comm = POOL.open(0, lv, 1000 + lv, conflict=conflict), gtd.TeacherComm(lv, se.load_sidecar(lv), conflict)
            comm.env, acts, ask = env, REFS[str(lv)]["actions"][:120], None
            for t, a in enumerate(acts):
                rec = env.get_step_record()
                others = {(d["x"], d["y"]) for d in rec["mechanisms"]["devices"] if d.get("x") is not None}
                ask = next(((t, i, near[1]) for i, r in enumerate(le.ROLES) if (near := comm._nearest_group(r, rec)) and near[1] not in others), None)
                if ask:
                    break
                env.step(*a)
            if ask is None:
                continue
            found += 1
            t, who, place = ask
            env = POOL.open(0, lv, 1000 + lv)
            ep = br.decode(env._call("c => window.__semaBatchRollout(null, c)", {
                "episodes": [{"seed": 0, "actions": acts, "conflict": conflict.to_js_config(),
                              "commActions": [[int((k, i) == (t, who)) for i in range(2)] for k in range(len(acts))]}],
                "maxSteps": 300, "obsVersion": 2, "comm": True, "obs": True, "dagNodes": br.serialize_dag_nodes(lv)})["episodes"][0], obs_dim=br.OBS_DIM_V2)
            told = next(k for k in range(t, len(acts)) if ep["obs"][k][1 - who][365])
            x, y = np.asarray(ep["states"])[told - 1, [4, 5] if who == 0 else [0, 1]]           # the partner, when it hears it
            theirs = ep["obs"][told][1 - who][368] * 1248 + x, ep["obs"][told][1 - who][369] * 928 + y
            np.testing.assert_allclose(place, theirs, atol=0.05)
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

    def test_teacher_with_a_memory_goes_back_with_the_game(self):
        """oracle_comm_gru: watched while somebody else plays, rewound, asked twice, and never asked out of turn."""
        import gen_teacher_data as gtd
        import torch
        import train_teacher as tt

        lv = 5
        torch.manual_seed(0)
        policy = tt.TeacherPolicy(tt.OracleCommGRUActor(), mode="oracle_comm_gru",
                                  metadata={"horizon": 450})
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
                torch.testing.assert_close(torch.from_numpy(out[t, r].comm_logits), comm[i, t], atol=1e-5, rtol=0)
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
                tt.TeacherPolicy.from_v8_blob(br.random_weights_v2(0)).save_checkpoint(ckpt, export_blob=False)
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
