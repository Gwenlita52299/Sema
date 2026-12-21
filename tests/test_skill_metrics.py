import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import skill_metrics as S  # noqa: E402


def _step(fb, wg, dying=None):
    return {"state": {"game_state": {"player": {"x": fb[0], "y": fb[1]}, "watergirl": {"x": wg[0], "y": wg[1]}}},
            "dying": dying or {"fb": False, "wg": False}, "mechanisms": None}


def test_pools_level7_lava_next_to_watergirl_spawn():
    p = S.pools(7)
    assert {"liquid": "lava", "deadly_to": ("wg",), "y": 128, "x0": 544, "x1": 704} in p
    assert any(q["liquid"] == "goo" and q["deadly_to"] == ("fb", "wg") for q in p)


def test_safe_crossing_death_and_harmless_pool():
    far = (100, 900)
    # Watergirl jumps over the level-7 lava (544-704 @ y128) from the left to the right side
    jump = [_step(far, (x, y)) for x, y in [(512, 96), (530, 96), (580, 20), (640, 0), (690, 30), (730, 96)]]
    h = S.hazard_metrics(7, jump)
    assert h["wg"]["crossings"] == 1 and h["wg"]["deaths"] == 0 and h["wg"]["approaches"] == 1
    # she walks into it instead and starts dying over the pool
    die = [_step(far, (512, 96)), _step(far, (560, 100)),
           _step(far, (578, 105), {"fb": False, "wg": True}), _step(far, (578, 105), {"fb": False, "wg": True})]
    h = S.hazard_metrics(7, die)
    assert h["wg"]["deaths"] == 1 and h["wg"]["death_pool"] == "lava@544-704,128" and h["wg"]["crossings"] == 0
    # lava is harmless for Fireboy: the same walk is not counted for him
    walk = [_step((x, 96), far) for x in (512, 600, 700, 760)]
    assert S.hazard_metrics(7, walk)["fb"]["crossings"] == 0 and S.hazard_metrics(7, walk)["fb"]["approaches"] == 0
