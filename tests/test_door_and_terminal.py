from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema  # noqa: E402


class TestDoorAndTerminal(unittest.TestCase):
    def test_immediate_win_truncation_on_dual_door_up(self):
        state = {"game_state": {"fireboy_distance_to_goal": 50.0, "watergirl_distance_to_goal": 50.0},
                 "terminal": {"isTerminal": False}}
        # Only one door up -> still playing
        mech_one = {"ended": False, "doors": {"door1": {"up": True, "prog": 1.0}, "door2": {"up": False, "prog": 0.4}}}
        self.assertIsNone(eval_sema.outcome_of(state, None, mech_one))

        # Both doors up and engine ended -> immediate success (cuts 8 zombie cutscene steps)
        mech_win = {"ended": True, "terminal": "success",
                    "doors": {"door1": {"up": True, "prog": 1.0}, "door2": {"up": True, "prog": 1.0}}}
        self.assertEqual(eval_sema.outcome_of(state, None, mech_win), "success")

        # Fallback via ended + door1.up + door2.up even without terminal field
        mech_win2 = {"ended": True, "doors": {"door1": {"up": True}, "door2": {"up": True}}}
        self.assertEqual(eval_sema.outcome_of(state, None, mech_win2), "success")

    def test_immediate_death_truncation(self):
        state = {"game_state": {}, "terminal": {"isTerminal": False}}
        mech_dead = {"ended": False, "terminal": "death"}
        self.assertEqual(eval_sema.outcome_of(state, None, mech_dead), "death")


if __name__ == "__main__":
    unittest.main()
