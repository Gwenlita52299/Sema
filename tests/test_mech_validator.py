from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mech_validator as mv  # noqa: E402


class TestMechValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.sidecar = {
            "devices": [
                {"id": "platform@320,320", "type": "platform", "group": 1, "x": 320.0, "y": 320.0},
                {"id": "pusher@192,320", "type": "pusher", "group": 1, "role": "trigger", "x": 192.0, "y": 320.0},
            ]
        }

    def _step(self, fb_xy, wg_xy, g1=0):
        return {
            "mechanisms": {
                "groups": {"1": g1},
                "chars": {
                    "fb": {"x": fb_xy[0], "y": fb_xy[1]},
                    "wg": {"x": wg_xy[0], "y": wg_xy[1]},
                },
            }
        }

    def test_valid_need_and_hold(self):
        # Sender fb blocked near red platform (group 1 -> color 'red', cell 2,2)
        steps = [
            self._step((300, 320), (500, 320), g1=0),
            self._step((300, 320), (350, 320), g1=0),
            self._step((300, 320), (200, 320), g1=1),  # wg reaches trigger & activates group 1
        ]
        res = mv.validate_message("NEED red platform @2,2", "fb", 0, steps, self.sidecar)
        self.assertTrue(res.valid, res.reason)
        self.assertTrue(res.stages["target_exists_and_blocked"])
        self.assertTrue(res.stages["actor_attribution"])
        self.assertTrue(res.stages["mechanism_transition"])

    def test_rejects_hallucinated_target(self):
        steps = [self._step((300, 320), (200, 320), g1=0)]
        res = mv.validate_message("NEED blue platform @8,6", "fb", 0, steps, self.sidecar)
        self.assertFalse(res.valid)
        self.assertEqual(res.reason, "target_not_found")

    def test_rejects_never_activated(self):
        steps = [
            self._step((300, 320), (500, 320), g1=0),
            self._step((300, 320), (500, 320), g1=0),
        ]
        res = mv.validate_message("NEED red platform @2,2", "fb", 0, steps, self.sidecar)
        self.assertFalse(res.valid)
        self.assertEqual(res.reason, "mechanism_never_activated")

    def test_done_and_release_checks(self):
        steps_off = [self._step((300, 320), (200, 320), g1=0)]
        steps_on = [self._step((420, 320), (200, 320), g1=1)]
        self.assertFalse(
            mv.validate_message("DONE #1", "wg", 0, steps_off, self.sidecar, task_info={"group": 1}).valid
        )
        self.assertTrue(
            mv.validate_message("DONE #1", "wg", 0, steps_on, self.sidecar, task_info={"group": 1}).valid
        )
        zone = {"x": 320.0, "y": 320.0, "side_before": "left"}
        self.assertFalse(
            mv.validate_message("RELEASE #1", "fb", 0, steps_off, self.sidecar, task_info={"group": 1, "zone": zone}).valid
        )
        self.assertTrue(
            mv.validate_message("RELEASE #1", "fb", 0, steps_on, self.sidecar, task_info={"group": 1, "zone": zone}).valid
        )


if __name__ == "__main__":
    unittest.main()
