"""Seam: drained page records -> assembled steps.jsonl rows and the episode outcome (pure parts of the recorder)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from record_demo import assemble_steps, episode_outcome, free_port  # noqa: E402


def step(i, t, terminal=None):
    st = {"terminal": terminal or {"isTerminal": False, "outcome": None}}
    return {"step": i, "t": t, "state": st}


class AssembleSteps(unittest.TestCase):
    def test_each_step_acts_until_the_next_capture_and_no_key_time_is_lost(self):
        steps = [step(0, 1000.0), step(1, 1210.0), step(2, 1400.0)]
        ev = [{"t": 1190, "type": "down", "code": "KeyW"}, {"t": 1230, "type": "up", "code": "KeyW"}]
        out = assemble_steps(steps, ev, t_stop=1500.0, interval_ms=200)
        self.assertEqual([s["t_next"] for s in out], [1210.0, 1400.0, 1500.0])
        self.assertEqual(out[0]["slots"][-1], ["KeyW"])  # held at the end of step 0 ...
        self.assertEqual(out[1]["slots"][0], ["KeyW"])   # ... and at the start of step 1
        self.assertEqual(out[1]["slots"][1:], [[]] * 5)

    def test_last_step_window_is_capped_at_one_interval(self):
        out = assemble_steps([step(0, 1000.0)], [], t_stop=5000.0, interval_ms=200)
        self.assertEqual(out[0]["t_next"], 1200.0)


class Outcome(unittest.TestCase):
    def test_success_when_level_reports_success(self):
        steps = [step(0, 0), step(1, 200, {"isTerminal": True, "outcome": "success"})]
        self.assertEqual(episode_outcome(steps, [], aborted=False)["outcome"], "success")

    def test_death_names_the_first_character_killed(self):
        steps = [step(0, 0), step(1, 200, {"isTerminal": True, "outcome": "fail"})]
        ev = [{"t": 150, "type": "kill", "who": "fb"}]
        res = episode_outcome(steps, ev, aborted=False)
        self.assertEqual(res["outcome"], "death")
        self.assertEqual(res["death"], {"who": "fireboy", "t": 150, "both": False})

    def test_death_is_reported_even_if_the_player_aborts_during_the_death_animation(self):
        ev = [{"t": 150, "type": "kill", "who": "wg"}]
        self.assertEqual(episode_outcome([step(0, 0)], ev, aborted=True)["outcome"], "death")

    def test_abort_without_terminal_or_death(self):
        self.assertEqual(episode_outcome([step(0, 0)], [], aborted=True)["outcome"], "abort")


class FreePort(unittest.TestCase):
    def test_programs_started_together_are_not_all_given_the_same_port(self):
        ports = [free_port() for _ in range(20)]
        self.assertTrue(all(8101 <= p < 8200 for p in ports))
        self.assertGreater(len(set(ports)), 5)


if __name__ == "__main__":
    unittest.main()
