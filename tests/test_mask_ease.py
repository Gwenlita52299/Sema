"""--mask-ease: easier masks at the beginning of training, the mechanism's own afterwards. Off by default."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402


def pair(mech: str) -> list:
    return [cc for _, cc in s5.paired_scenario(15, mech, 7, delayed_role="fb")]


def test_full_mask_is_the_mechanism_itself() -> None:
    rng = np.random.default_rng(0)
    for mech in ("mech1", "mech2"):
        ccs = pair(mech)
        assert [c.to_js_config() for c in s5.ease_mask(ccs, rng, 0.0, 1.0)] == [c.to_js_config() for c in ccs]
    assert rng.bit_generator.state == np.random.default_rng(0).bit_generator.state    # and nothing is drawn


def test_only_what_is_seen_changes_and_both_games_of_a_pair_alike() -> None:
    rng, radii, hidden = np.random.default_rng(1), [], []
    for k in range(400):
        mech, g = ("mech1", "mech2")[k % 2], 0.5
        before, after = pair(mech) if k < 2 else before_of[mech], None
        if k < 2:
            before_of = {**(before_of if k else {}), mech: before}
        after = s5.ease_mask(before, rng, g, 1 - g)
        for a, b in zip(before, after):
            x, y = a.to_js_config(), b.to_js_config()
            assert {n for n in x if x[n] != y[n]} <= {"fog_radius_tiles", "fog_radius_px", "hidden", "hiding_rule"}
            assert y["fog_radius_px"] == cs.TILE_PX * y["fog_radius_tiles"]
        x, y = (c.to_js_config() for c in after)
        assert (x["fog_radius_tiles"], x["hidden"]) == (y["fog_radius_tiles"], y["hidden"])
        radii.append(x["fog_radius_tiles"]), hidden.append(x["hidden"] is not None)
    lo = cs.MECH2_FOG_RADIUS_TILES
    assert min(radii) >= lo and lo + 18 <= max(radii) <= lo + 0.5 * (s5.MASK_EASE_RADIUS - lo) + 1
    assert 0.4 < np.mean(hidden) < 0.6
