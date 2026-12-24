"""Stage 0 on the real engine (headless Chromium, training levels only): snapshots, the shortened frames of the batch
rollout, its network and observation, and the end of an episode. tools/verify_stage0.py is the full acceptance run."""
import asyncio
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import playwright  # noqa: F401
    import batch_rollout as br
    import verify_stage0 as v
    READY = br.GW.exists()
except ImportError:
    READY = False


@unittest.skipUnless(READY, "needs playwright and third_party/GameScaling")
class Stage0Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = asyncio.new_event_loop()
        cls.pool = br.RolloutPool(1)
        cls.loop.run_until_complete(cls.pool.__aenter__())
        cls.bench = v.Bench(cls.pool, Counter())
        cls.refs = json.loads(v.REFS.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.loop.run_until_complete(cls.pool.__aexit__(None, None, None))
        cls.loop.close()

    def go(self, coro):
        return self.loop.run_until_complete(coro)

    def page(self, level):
        return self.go(self.bench.load(0, level))

    def assertSame(self, a, b):
        c = v.compare(a, b)
        self.assertTrue(c["same"], c["first"])
        self.assertEqual(c["max_px"], 0.0)

    def test_level4_box_on_pulley_then_restore(self):
        """The foot sensor kept a contact that Box2D had destroyed and reused: Watergirl could not move any more."""
        c = self.go(v.check_level4(self.bench))
        self.assertLess(abs(c["box_on_pulley"][0] - 894), 3)                 # the detour did put the box on the pulley
        self.assertGreater(c["box_on_pulley"][1], 200)
        self.assertGreater(c["box_reference"][0], 1180)                      # and without it the box reaches the wall
        self.assertTrue(c["same"], c["first"])

    def test_restore_after_death_and_after_a_win(self):
        page = self.page(6)
        ref = self.refs["6"]["actions"]
        js = """([ref, t, off]) => { const P = __semaProbe, N = __semaSnapshot; P.play(ref.slice(0, t)); N.save("a");
          const a = new P.Recorder(), b = new P.Recorder(); const x = P.play(ref.slice(t), a);
          N.load("a"); let end = null; for (const o of off) { end = P.play(o).outcome; if (end) break; N.load("a"); }
          N.load("a"); const left = N.compare(N.get("a")); const y = P.play(ref.slice(t), b);
          return {x, y, end, left, a: a.done(), b: b.done()}; }"""
        rng = np.random.default_rng(1)
        off = [v.pair_up(v.biased(rng, 80), v.biased(rng, 80)) for _ in range(20)]
        r = self.go(page.evaluate(js, [ref, len(ref) - 30, off]))
        self.assertEqual(r["x"]["outcome"], "success")                       # restored once after this win
        self.assertEqual(r["end"], "death")                                  # and once after a death
        self.assertEqual(r["x"], r["y"])
        self.assertEqual(r["left"], [])
        self.assertSame(r["a"], r["b"])

    def test_short_frames_equal_normal_frames(self):
        for level in (4, 24, 20):                                            # pulley + box; roman; balls + wind
            with self.subTest(level=level):
                page = self.page(level)
                rng = np.random.default_rng(level)
                runs = [self.refs[str(level)]["actions"], v.pair_up(v.biased(rng, 60), v.biased(rng, 60))]
                for r in self.go(page.evaluate(v.FAST_JS, runs)):
                    self.assertEqual(r["normal"], r["fast"])
                    self.assertSame(r["a"], r["b"])

    def test_skipped_impact_tests_are_never_touching(self):
        """neverTouch() and cannotTouch() may only say yes where the engine's own answer is not "touching"."""
        js = """steps => { const B = box2d, toi = B.b2TimeOfImpact, T = B.b2TOIOutputState.e_touching, n = {yes: 0, faces: 0, wrong: 0, touching: 0};
          const world = __semaProbe.level().game.physics.box2d.world, is = (p, f) => p.m_vertices === f.m_shape.m_vertices || p.m_vertices[0] === f.m_shape.m_p;
          const find = i => { for (let c = world.m_contactManager.m_contactList; c; c = c.m_next) if (is(i.proxyA, c.m_fixtureA) && is(i.proxyB, c.m_fixtureB)) return c; };
          const f = (o, i) => { const no = __semaBatchRollout.neverTouch(i), c = find(i), no2 = c && __semaBatchRollout.cannotTouch(c); toi(o, i);
            n.touching += o.state === T; n.yes += no; n.faces += !!no2; if (no || no2) n.wrong += o.state === T; };
          for (const k in toi) f[k] = toi[k];
          B.b2TimeOfImpact = f; try { __semaProbe.play(steps); } finally { B.b2TimeOfImpact = toi; } return n; }"""
        n = self.go(self.page(24).evaluate(js, self.refs["24"]["actions"]))
        self.assertEqual(n["wrong"], 0)
        self.assertGreater(n["yes"], 1000)
        self.assertGreater(n["faces"], n["yes"])
        self.assertGreater(n["touching"], 0)

    def test_network_and_observation(self):
        page = self.page(4)
        w = br.random_weights(3)
        x = np.random.default_rng(0).normal(size=br.OBS_DIM).astype(np.float32)
        y = self.go(page.evaluate("([w, x]) => __semaBatchRollout.forward(w, new Float32Array(x))",
                                  [br.base64.b64encode(w.tobytes()).decode(), x.tolist()]))
        parts, at = [], 0
        for n_in, n_out in ((br.OBS_DIM, br.HIDDEN), (br.HIDDEN, br.HIDDEN), (br.HIDDEN, br.OUT)):
            parts.append((w[at:at + n_in * n_out].reshape(n_in, n_out), w[at + n_in * n_out:at + n_in * n_out + n_out]))
            at += n_in * n_out + n_out
        h = np.maximum(np.maximum(x @ parts[0][0] + parts[0][1], 0) @ parts[1][0] + parts[1][1], 0)
        np.testing.assert_allclose(y, h @ parts[2][0] + parts[2][1], rtol=1e-3, atol=1e-4)
        # the partner may be anywhere: a character's own observation does not change
        a, b, own = self.go(page.evaluate("""() => { const B = __semaBatchRollout, q = __semaProbe.level().pers2.body.data;
          const a = B.observe(0), o = B.observe(1); q.m_xf.p.x -= 5; q.m_xf.p.y -= 3; q.m_linearVelocity.x = 4; __semaProbe.level().pers2.prohibitJump = true;
          return [a, B.observe(0), B.observe(1).some((v, i) => v !== o[i])]; }"""))
        self.assertEqual(a, b)
        self.assertTrue(own)

    def test_rollout_is_reproducible_and_stops_at_the_end(self):
        self.page(6)
        w = br.random_weights(5)
        cfg = {"episodes": [{"seed": 1}, {"seed": 2}], "maxSteps": 80, "obs": True}
        a, b = (self.go(self.pool.run_page(0, w, cfg)) for _ in range(2))
        self.assertEqual(a["episodes"], b["episodes"])
        self.assertNotEqual(a["episodes"][0]["actions"], a["episodes"][1]["actions"])
        ep = br.decode(a["episodes"][0])
        self.assertEqual(ep["obs"].shape, (ep["steps"], 2, br.OBS_DIM))
        self.assertTrue((ep["logp"] < 0).all())
        ref = self.refs["6"]["actions"]
        win = self.go(self.pool.run_page(0, None, {"episodes": [{"seed": 0, "actions": ref + [[0, 0]] * 8}]}))["episodes"][0]
        self.assertEqual((win["outcome"], win["steps"]), ("success", len(ref)))

    def test_evaluator_stops_in_the_last_step(self):
        """A win in the very last step of the cap is a success, and the policy is not asked again."""
        from concurrent.futures import ThreadPoolExecutor

        import eval_sema as es
        ref = self.refs["12"]["actions"]
        args = es.parse_args(["--model", "x", "--clock", "fixed", "--comm", "none", "--action-space", "ccg10",
                              "--softlock", "off", "--cap", str(len(ref))])
        pol = {"fb": v.Scripted([a[0] for a in ref]), "wg": v.Scripted([a[1] for a in ref])}
        page = self.page(12)
        with ThreadPoolExecutor(2) as threads:
            ep = self.go(es.run_episode(self.pool.managers[0], page.url, 12, args, pol, False, threads))
        self.assertEqual((ep["outcome"], ep["steps"]), ("success", len(ref)))
        self.assertEqual([p.calls for p in pol.values()], [len(ref)] * 2)

    def test_many_restores_of_one_snapshot(self):
        """From the 6th restore on, snapshot.js looks for differences with generated code (all 24 training levels)."""
        js = """(ref) => { const N = __semaSnapshot, B = __semaBatchRollout, hashes = []; const dv = new DataView(new ArrayBuffer(8)); let h;
          const onFrame = (step, f) => { if (step === 0 && f === 0) hashes.push(h = [2166136261, 0]);
            for (const x of N.physics().values) { dv.setFloat64(0, +x);
              h[0] = Math.imul(h[0] ^ dv.getInt32(0), 16777619); h[0] = Math.imul(h[0] ^ dv.getInt32(4), 16777619); } h[1]++; };
          const win = {seed: 0, actions: ref}, other = i => ({seed: i}), eps = [win]; for (let i = 1; i < 9; i++) eps.push(other(i)); eps.push(win);
          const r = B(null, {episodes: eps, onFrame, maxSteps: 500}); const start = N.capture(); let left = [];
          for (let i = 0; i < 9; i++) { B(null, {episodes: [other(50 + i)], keepEnd: true}); N.restore(start); left = left.concat(N.compare(start)); }
          return {first: hashes[0], last: hashes[9], outcomes: [r.episodes[0].outcome, r.episodes[9].outcome], left, generated: !!start.plan}; }"""
        for level in v.se.TRAIN_LEVELS:
            with self.subTest(level=level):
                r = self.go(self.page(level).evaluate(js, self.refs[str(level)]["actions"]))
                self.assertTrue(r["generated"])
                self.assertEqual(r["outcomes"], ["success", "success"])
                self.assertEqual(r["first"], r["last"])                      # every number of every frame
                self.assertEqual(r["left"], [])

    def test_a_load_navigates_once(self):
        """gameAPI.init used to reload the page by itself after every load, which could interrupt the next page.goto."""
        async def navigations():
            seen = []
            async with br.RolloutPool(1) as pool:
                pool.on_request = lambda q: q.is_navigation_request() and seen.append(q.url)
                for level in (12, 6):                                        # the first load of a browser, then a reload
                    await pool.load(0, level)
                return seen, pool.pages[0].url
        seen, url = self.go(navigations())
        self.assertEqual([u.split("?")[1] for u in seen], [f"level={lv}&sema_seed={br.level_seed(lv)}&sema_clock=fixed" for lv in (12, 6)])
        self.assertEqual(url, seen[-1])

    def test_holdout_levels_are_refused(self):
        for level in v.se.HOLDOUT:
            with self.assertRaises(PermissionError):
                self.go(self.pool.load(0, level))


@unittest.skipUnless(READY, "needs playwright and third_party/GameScaling")
class Stage0Plan(unittest.TestCase):
    def test_groups_cover_all_training_levels(self):
        refs = json.loads(v.REFS.read_text())
        plan = [v.plan_group(i, refs) for i in range(v.GROUPS)]
        self.assertEqual(sorted({g["level"] for g in plan}), list(v.se.TRAIN_LEVELS))
        self.assertGreater(sum(bool(g["astray"]) for g in plan), 100)
        self.assertTrue(all(g["prefix"] and g["suffix"] for g in plan))

    def test_a_single_wrong_bit_is_found(self):
        def rec(x):
            return {"frames": 2, "names": [[0, ["body1.px", "fb.dying"]]], "data": br.base64.b64encode(np.array(x, "<f8").tobytes()).decode()}
        a = rec([1.0, 0.0, 2.0, 0.0])
        self.assertTrue(v.compare(a, a)["same"])
        self.assertFalse(v.compare(a, rec([1.0, 0.0, np.nextafter(2.0, 3), 0.0]))["same"])
        self.assertEqual(v.compare(a, rec([1.0, 0.0, 2.5, 0.0]))["max_px"], 0.5)
        self.assertEqual(v.device_events(rec([1.0, 0.0, 2.0, 1.0])), [[1, "fb.dying", 1.0]])


if __name__ == "__main__":
    unittest.main()
