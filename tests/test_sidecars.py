import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import make_sidecars as ms  # noqa: E402
import sidecar_events as se  # noqa: E402


def test_object_centre_matches_probed_ids():
    # level 5 (probe): rectangle platform, tile lever, polyline pulley
    assert ms.object_centre({"x": 608, "y": 608, "width": 128, "height": 32}) == (672, 624)
    assert ms.object_centre({"gid": 25, "x": 392, "y": 352, "width": 64, "height": 64, "rotation": 0}) == (424, 320)
    assert ms.object_centre({"x": 144, "y": 832, "polyline": [{"x": 0, "y": 0}]}) == (144, 832)
    # level 27 (probe): fan rotated -90 about its bottom-left corner -> wind@80,752
    x, y = ms.object_centre({"gid": 25, "x": 128, "y": 784, "width": 64, "height": 96, "rotation": -90})
    assert (round(x), round(y)) == (80, 752)


def test_open_target_sign_and_rotation():
    assert ms.open_target({"dx": 4, "dy": 0}) == {"open_dx": -128.0, "open_dy": -0.0}   # probe: moved -128 px in x
    assert ms.open_target({"dx": 0, "dy": -3, "dtheta": 90}) == {"open_dtheta": -90.0}


def _step(groups, devs, fb_d=500.0, wg_d=500.0):
    return {"mechanisms": {"groups": groups, "devices": devs},
            "state": {"game_state": {"fireboy_distance_to_goal": fb_d, "watergirl_distance_to_goal": wg_d}}}


def test_first_steps_on_open_exit():
    sc = {"devices": [{"id": "lever@0,0", "type": "lever", "role": "trigger", "x": 0, "y": 0, "group": 1},
                      {"id": "platform@100,0", "type": "platform", "role": "receiver", "x": 100, "y": 0, "group": 1,
                       "open_dx": -128.0, "open_dy": 0.0}],
          "events": [{"id": "group1_on", "kind": "group_on", "detect": {"groups": {"1": 1}}},
                     {"id": "group1_open", "kind": "group_open",
                      "detect": {"receivers_moved": ["platform@100,0"], "fraction": 0.9}},
                     {"id": "exit_fb", "kind": "exit", "who": "fb"}]}
    plat = lambda x: {"id": "platform@100,0", "type": "platform", "x": x, "y": 0}  # noqa: E731
    steps = [_step({"1": 0}, [plat(100)]), _step({"1": 1}, [plat(90)]), _step({"1": 1}, [plat(-10)]),
             _step({"1": 1}, [plat(-28)], fb_d=0.5)]
    assert se.first_steps(sc, steps) == {"group1_on": 1, "group1_open": 3, "exit_fb": 3}


def test_first_steps_exits_on_deviceless_level():
    sc6 = se.load_sidecar(6)
    assert sc6["devices"] == []
    # Single-role exit on a deviceless level (and mechanisms=None) must still be detected without skipping the step
    steps = [
        _step({}, [], fb_d=200.0, wg_d=300.0),
        _step({}, [], fb_d=0.0, wg_d=150.0),
        {"mechanisms": None, "state": {"game_state": {"fireboy_distance_to_goal": 0.0, "watergirl_distance_to_goal": 0.0}}},
    ]
    assert se.first_steps(sc6, steps) == {"exit_fb": 1, "exit_wg": 2}

    # Partial completion (only one role reaches exit) still credits that role's exit milestone
    assert se.first_steps(sc6, steps[:2]) == {"exit_fb": 1, "exit_wg": None}
