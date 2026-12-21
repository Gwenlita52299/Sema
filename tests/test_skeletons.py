from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sidecar_events as se  # noqa: E402


class TestSkeletons(unittest.TestCase):
    def test_24_train_skeletons_and_zero_holdout(self):
        sk_dir = ROOT / "configs" / "skeletons"
        files = sorted(sk_dir.glob("level_*.json"))
        levels = [int(p.stem.split("_")[1]) for p in files]
        self.assertEqual(tuple(levels), se.TRAIN_LEVELS)
        self.assertTrue(set(levels).isdisjoint(se.HOLDOUT))
        for p in files:
            d = json.loads(p.read_text())
            self.assertEqual(d["split"], "train")
            self.assertEqual(d["raw_keystrokes_retained"], 0)
            node_ids = {n["id"] for n in d["nodes"]}
            for edge in d["dag_edges"]:
                self.assertIn(edge["from"], node_ids)
                self.assertIn(edge["to"], node_ids)
                self.assertNotEqual(edge["from"], edge["to"])


if __name__ == "__main__":
    unittest.main()
