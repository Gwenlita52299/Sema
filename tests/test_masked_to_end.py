"""--masked-to-end: more of the practice under the mask of mechanism II goes on to the end. Off by default."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stage05_train as s5  # noqa: E402


def test_only_pieces_under_the_mask_go_on_more_often() -> None:
    u = np.random.default_rng(0).random(20_000)
    share = lambda *a: float(np.mean([s5.piece_length(x, 300, *a) != s5.SHORT for x in u]))  # noqa: E731
    for off in ((False,), (True,), (True, None), (False, 0.7)):
        assert [s5.piece_length(x, 300, *off) for x in u[:500]] == [s5.SHORT if x < 0.8 else 420 for x in u[:500]]
    assert abs(share(True, 0.7) - 0.7) < 0.01 and abs(share(False, 0.7) - 0.2) < 0.01
