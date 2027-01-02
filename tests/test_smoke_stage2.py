"""What the Stage 2 / 2.5 smoke run (scripts/smoke_stage2.sh) found: marks on smoke data, the context of history turns,
bf16 rounding, twins in the packed data, and the tools of the run itself.

No model and no download. `TestRealGame` needs Chromium and third_party/ (skipped otherwise).
"""
import http.server
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import eval_sema as es  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import pack_sft as ps  # noqa: E402
import sema_format as sf  # noqa: E402
import sft_eval  # noqa: E402
import smoke_stage2 as sm  # noqa: E402
import smoke_step  # noqa: E402
import train_sft as ts  # noqa: E402
import voi_estimator as ve  # noqa: E402
import voi_offline as vo  # noqa: E402

COT = "self@3,5 aim:lever@4,5"


def rows(tmp: Path, n: int = 6, level: int = 5, branch: str = "main") -> list[dict]:
    g, e = tmp / "g.jpg", tmp / "e.jpg"
    if not g.exists():
        Image.new("RGB", ts.GLOBAL_SIZE).save(g)
        Image.new("RGB", ts.EGO_SIZE).save(e)
    return [{"sample_id": f"{branch}_{t}", "episode": f"ep_{branch}", "role": "fb", "level": level, "t": t,
             "ccg10_id": 0, "action": sf_action(0), "msg": "NEED lever@4,5" if t == 2 else None, "cot": f"{COT} s{t}",
             "global_image": str(g), "ego_image": str(e), "current": {"global_image": str(g), "ego_image": str(e)},
             "history": []} for t in range(n)]


def sf_action(aid: int) -> str:
    import ccg10

    return ccg10.ccg10_string(aid)


def write(p: Path, items: list[dict]) -> Path:
    p.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    return p


class TempCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)


class TestTraining(TempCase):
    def test_bf16_weights_lose_small_updates(self):
        """Why the weights are float32: near 0.01, an AdamW step of 1e-5 is less than half a bf16 spacing."""
        w = torch.full((1000,), 0.01)
        self.assertTrue(torch.equal(w.bfloat16() - 1e-5, w.bfloat16()))
        self.assertFalse(torch.equal(w - 1e-5, w))
        self.assertEqual(ts.DEFAULTS["dtype"], "float32")
        self.assertTrue(ts.DEFAULTS["bf16_autocast"])

    def test_smoke_data_is_refused(self):
        r = rows(self.tmp)
        cfg = {**ts.DEFAULTS, "heldout_per_level": 0}
        p = write(self.tmp / "p.jsonl", ps.pack_trajectories(r, chunk_size=4))
        self.assertEqual(sum(len(c["steps"]) for c in ts.read_rows(p, cfg)[0]), 6)
        r[3]["not_for_training"] = True
        p = write(self.tmp / "p.jsonl", ps.pack_trajectories(r, chunk_size=4))
        with self.assertRaisesRegex(SystemExit, "not_for_training"):
            ts.read_rows(p, cfg)
        self.assertTrue(ts.read_rows(p, {**cfg, "allow_smoke_data": True})[0])

    def test_mode_must_match_the_packed_data(self):
        p = write(self.tmp / "p.jsonl", ps.pack_trajectories(rows(self.tmp), chunk_size=4, mode="no_comm"))
        with self.assertRaisesRegex(SystemExit, "no_comm"):
            ts.read_samples(p, {**ts.DEFAULTS, "baseline_mode": "sema"})
        self.assertTrue(ts.read_samples(p, {**ts.DEFAULTS, "baseline_mode": "no_comm"}))

    def test_holdout_levels_are_refused(self):
        with self.assertRaises(PermissionError):
            ps.pack_trajectories(rows(self.tmp, level=10), chunk_size=4)

    def test_reload_difference_sees_a_change(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(3))

        a, same, other = Net(), Net(), Net()
        with torch.no_grad():
            other.w[1] += 0.25
        fwd = lambda m, item: m.w * item["x"]  # noqa: E731
        for again, want in ((same, 0.0), (other, 0.5)):
            with mock.patch("transformers.AutoModelForImageTextToText.from_pretrained", return_value=again), \
                    mock.patch.object(ts, "model_forward", fwd):
                self.assertEqual(ts.reload_difference(a, self.tmp, {"x": torch.full((3,), 2.0)}), want)


class TestContext(TempCase):
    def test_extract_cot(self):
        for msg in (None, "NEED lever@4,5"):
            text = sf.assistant_text("A", msg, COT)
            self.assertEqual(sf.extract_cot(text), COT)
            self.assertEqual(sf.assistant_text("A", msg, sf.extract_cot(text)), text)
        self.assertIsNone(sf.extract_cot(sf.assistant_text("A", None, None)))
        self.assertIsNone(sf.extract_cot("no reasoning"))

    def test_history_is_served_as_it_was_trained(self):
        """Same text in the window of a chunk, in the server request and in a single-step sample; the CoT of the past included."""
        r = rows(self.tmp)
        chunk = ps.pack_trajectories(r, chunk_size=4, prompt_style="v3")[0]
        msgs = ts.chunk_windows(chunk)[3][0]               # step s3 sees s2 and nothing before it
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "assistant"])
        a = chunk["steps"][2]
        url = (a["global_image"], a["ego_image"])
        served = es.build_messages("fb", 5, [{"url": url, "extra": "", "action": a["action"], "msg": a["msg"],
                                              "cot": sf.extract_cot(sf.assistant_text(a["action"], a["msg"], a["cot"]))}],
                                   url, "", prompt_style="v3")
        single = ts.chat({**r[3], "prompt_style": "v3", "history": [
            {k: a[k] for k in ("global_image", "ego_image", "action", "msg", "cot")}]}, 0)
        trained = next(m for m in msgs if m["role"] == "assistant" and "s2" in m["content"])
        self.assertIn(COT, trained["content"])
        self.assertIn("NEED", trained["content"])
        self.assertEqual(served[2]["content"], trained["content"])
        self.assertEqual(single[2]["content"], trained["content"])
        self.assertEqual(served[0]["content"], msgs[0]["content"])
        self.assertEqual(single[0]["content"], msgs[0]["content"])

    def test_twins_are_packed_with_mark_and_prompt(self):
        r = rows(self.tmp)
        r[0]["not_for_training"] = True
        write(self.tmp / "stage1_main.jsonl", r)
        write(self.tmp / "stage1_twins.jsonl", rows(self.tmp, branch="drop"))
        self.assertFalse(ps.main([str(self.tmp), "--pack-chunks", "--allow-smoke-data", "--chunk-size", "4", "--prompt-style", "v3", "--no-tar"]))
        out = next(self.tmp.glob("packed*.jsonl"))
        chunks = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertEqual({c["episode"] for c in chunks}, {"ep_main", "ep_drop"})
        self.assertEqual({c["prompt_style"] for c in chunks}, {"v3"})
        self.assertTrue(all(c["not_for_training"] == (c["episode"] == "ep_main") for c in chunks))

    def test_scoring_a_model_refuses_holdout_levels(self):
        with self.assertRaises(ValueError):
            sft_eval.split_rows(rows(self.tmp, level=10), [10], 0, enforce_no_holdout_levels=True)


class TestVoI(unittest.TestCase):
    @staticmethod
    def event(ep: int, i: int, gain: float) -> ve.CalibrationEvent:
        rng = np.random.default_rng(100 * ep + i)

        def branch(xi, extra):
            n = 40
            r = [0.0] * (n - 1) + [extra]
            s = [rng.normal(size=96).astype(np.float32) for _ in range(n + 1)]
            return ve.BranchRollout(seed=xi, rewards=r, values=[0.0] * n, dones=[False] * (n - 1) + [True], tau_event=5,
                                    s_tilde_start=s[0], s_tilde_steps=s[1:], full_episode_return=extra)

        return ve.CalibrationEvent(event_id=f"ep{ep}/{i:04d}/fb", level=5, sender="fb", emit_step=i, msg_text="NEED",
                                   deliver_branches=[branch(k, gain) for k in range(2)],
                                   drop_branches=[branch(k, 0.0) for k in range(2)], delta_j_inf=gain, mech_completed_gain=True)

    def test_critic_is_scored_on_other_episodes(self):
        events = [self.event(ep, i, 1.0) for ep in range(4) for i in range(2)]
        res, critic = vo.calibrate(events, steps=5, seed=0)
        self.assertEqual(res["critic"]["fitted_on_events"], 2)
        self.assertEqual(set(res["gate"]["per_horizon"]), {"8", "32", "64", "tau_event"})
        self.assertEqual(res["gate"]["episodes"], {"fit": 1, "select": 1, "score": 2})
        self.assertEqual(critic.fitted_episodes, {"ep0"})
        self.assertEqual((res["gate"]["status"], res["gate"]["passed"], res["verdict"]), ("insufficient", None, "样本不足，未判定"))

    def test_one_episode_gives_no_verdict(self):
        res, _ = vo.calibrate([self.event(0, i, 1.0) for i in range(3)], steps=5, seed=0)
        self.assertIsNone(res["gate"])
        self.assertEqual(res["verdict"], "样本不足，未判定")


class TestSmokeStep(TempCase):
    def run_step(self, name: str, code: str, *extra: str) -> int:
        return smoke_step.main(["--run", str(self.tmp), "--name", name, *extra, "--", sys.executable, "-c", code])

    def count(self, f: str) -> int:
        p = self.tmp / f
        return len(p.read_text()) if p.exists() else 0

    def test_skip_retry_and_dependencies(self):
        add = lambda f: f"open({str(self.tmp / f)!r}, 'a').write('x')"  # noqa: E731
        for _ in range(2):
            self.assertEqual(self.run_step("a", add("a")), 0)
            self.assertEqual(self.run_step("b", add("b"), "--after", "a"), 0)
        self.assertEqual((self.count("a"), self.count("b")), (1, 1))
        self.assertEqual(self.run_step("a", add("a") + ";1"), 0)                       # another command
        self.assertEqual(self.run_step("b", add("b"), "--after", "a"), 0)              # its input is newer
        self.assertEqual((self.count("a"), self.count("b")), (2, 2))
        for _ in range(2):
            self.assertEqual(self.run_step("c", add("c") + ";raise SystemExit(3)"), 3)  # a failure runs again
        self.assertEqual(self.count("c"), 2)
        rec = json.loads((self.tmp / "steps" / "c.json").read_text())
        self.assertEqual(rec["exit"], 3)

    def test_server_lives_as_long_as_the_step(self):
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler) as s:
            port = s.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        serve = f"{sys.executable} -m http.server {port} --bind 127.0.0.1 --directory {self.tmp}"
        self.assertEqual(self.run_step("s", f"import urllib.request as u; u.urlopen({url!r})", "--serve", serve, "--health", url), 0)
        with self.assertRaises(OSError):
            urllib.request.urlopen(url, timeout=2)

    def test_termination_stops_server_and_command(self):
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler) as s:
            port = s.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        started, survived = self.tmp / "started", self.tmp / "survived"
        code = f"import time; open({str(started)!r}, 'w'); time.sleep(4); open({str(survived)!r}, 'w')"
        p = subprocess.Popen([sys.executable, str(ROOT / "tools" / "smoke_step.py"), "--run", str(self.tmp), "--name", "s",
                              "--serve", f"{sys.executable} -m http.server {port} --bind 127.0.0.1 --directory {self.tmp}",
                              "--health", url, "--", sys.executable, "-c", code])
        while not started.exists():
            self.assertIsNone(p.poll())
            time.sleep(0.05)
        p.terminate()
        self.assertEqual(p.wait(15), 143)
        with self.assertRaises(OSError):
            urllib.request.urlopen(url, timeout=2)
        time.sleep(4.5)
        self.assertFalse(survived.exists())
        self.assertFalse((self.tmp / "steps" / "s.json").exists())

    def test_refuses_a_server_that_is_not_its_own(self):
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler) as s:
            threading.Thread(target=s.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{s.server_address[1]}/"
            with self.assertRaisesRegex(SystemExit, "already answers"):
                smoke_step.start_server("true", url, self.tmp / "l")
            s.shutdown()

    def test_settings_of_a_run_are_fixed(self):
        sm.setup(self.tmp, "m", "mps", "tiny", False)
        c = json.loads((self.tmp / "configs" / "overfit.json").read_text())
        self.assertEqual((c["dtype"], c["bf16_autocast"], c["device"]), ("float32", False, "mps"))
        sm.setup(self.tmp, "m", "mps", "tiny", False)
        with self.assertRaisesRegex(SystemExit, "other settings"):
            sm.setup(self.tmp, "m", "cpu", "tiny", False)


try:
    import playwright  # noqa: F401
    MISSING = None if (le.GW / "games" / "benchmark").exists() else "third_party games not installed"
except ImportError:
    MISSING = "playwright not installed"


@unittest.skipIf(MISSING, MISSING)
class TestRealGame(TempCase):
    def test_reference_teacher_with_messages(self):
        """Level 5 as recorded with the messages; without them the operator waits, so the fork goes differently."""
        with le.LivePool(1) as pool:
            env = pool.open(0, 5, 1005)
            fn, _ = le.ref_comm_teacher(env)
            self.assertEqual(env.steps_done, 0)            # planning came back to the start
            r = le._reference_requests(env)[0]
            rec, q = env.get_step_record(), sf.TaskQueue()
            need, ack = gtd.COMM_PRIMITIVES.index("NEED"), gtd.COMM_PRIMITIVES.index("ACK")
            self.assertEqual(fn(r["asker"], rec, q, r["ask"])["comm_id"], need)
            waiting = fn(r["operator"], rec, q, r["ask"] + 1)
            self.assertEqual((waiting["action_probs"][0], waiting["comm_id"]), (1.0, 0))
            q.send(r["asker"], r["header"], r["ask"])
            q.deliver(r["ask"] + 1)
            self.assertEqual(fn(r["operator"], rec, q, r["ask"] + 1)["comm_id"], ack)
            runs = {}
            for told in (True, False):
                env.load_snapshot("start") if runs else env.save_snapshot("start")
                q = sf.TaskQueue()
                for t in range(r["on"] + 1):
                    q.deliver(t)
                    acts = {}
                    for role in le.ROLES:
                        out = fn(role, env.get_step_record(), q, t)
                        acts[role] = int(np.argmax(out["action_probs"]))
                        if out["comm_id"] == need and told:
                            q.send(role, r["header"], t)
                    rec = env.step(acts["fb"], acts["wg"])
                runs[told] = mv._group_state(rec, str(r["group"]))
            self.assertEqual(runs, {True: 1, False: 0})


if __name__ == "__main__":
    unittest.main()
