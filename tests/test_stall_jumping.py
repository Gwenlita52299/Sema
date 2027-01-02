"""DAgger: a student that only jumps on the spot is as stuck as one that stands; one that gets somewhere is not."""
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import dagger_rewind as dr  # noqa: E402
from test_data_sft_dagger_v3 import _make_level5_sidecar  # noqa: E402

ARC = [0, 60, 110, 130, 110, 60]                           # pixels above the ground, as the game's own jump


def fires(path, messages=None):
    """The step at which the detector stops an episode in which Fireboy is at path(t) = (x, y, on the ground)."""
    det = dr.FailureDetector(5, sidecar=_make_level5_sidecar(), stall_steps=25, dag_dist_fn=lambda *_: 10.0)
    for t in range(1, 80):
        x, y, ground = path(t)
        chars = {"fb": {"x": x, "y": y, "grounded": ground}, "wg": {"x": 100.0 + 30 * t, "y": 800.0, "grounded": True}}
        hit = det.update(t, {"state": {}, "mechanisms": {"groups": {}, "devices": [], "chars": chars}}, {"fb": (messages or {}).get(t), "wg": None})
        if hit:
            assert (hit.trigger_type, hit.role) == ("stall_no_help", "fb")
            return t
    return None


@pytest.mark.parametrize("path, stuck", [
    (lambda t: (600.0, 700.0, True), True),                                      # stands
    (lambda t: (600.0, 700.0 - ARC[t % 6], t % 6 == 0), True),                   # jumps on the spot
    (lambda t: (600.0 + 8 * t, 700.0 - ARC[t % 6], t % 6 == 0), False),          # jumps along
    (lambda t: (600.0, 700.0 - 20 * t, False), False),                           # is carried up by a fan
])
def test_who_is_stuck(path, stuck):
    at = fires(path)
    assert at is None if not stuck else 26 <= at <= 32      # it starts in the air: the count begins when it has landed


def test_a_request_counts_and_a_report_does_not():
    jumps = lambda t: (600.0, 700.0 - ARC[t % 6], t % 6 == 0)  # noqa: E731
    assert fires(jumps, {8: "NEED green platform @5,4"}) is None
    assert fires(jumps, {8: "REPORT green platform @5,4 open"}) is not None
