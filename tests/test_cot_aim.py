"""The aim of the CoT is the cell the character gets into next, and never on the other side than its action."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import cot_aim as ca  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import route_plan as rp  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402


def seen(at, goal):
    """An observation with a character and its goal."""
    obs = np.zeros(384, np.float32)
    obs[:2] = at[0] / ca.MAP_W, at[1] / ca.MAP_H
    obs[374:376] = (goal[0] - at[0]) / ca.MAP_W, (goal[1] - at[1]) / ca.MAP_H
    return obs.tolist()


def test_which_cells_go_with_an_action():
    here = (4, 4)
    ok = {a: {(c - 4, r - 4) for c, r in itertools.product(range(10), range(8)) if ca.fits(here, (c, r), a)} for a in range(10)}
    around = set(itertools.product((-1, 0, 1), repeat=2))
    assert ok[0] == around                                 # standing: where the way goes on
    assert ok[5] == {d for d in around if d[1] <= 0}       # straight up: not below
    for a in (1, 3, 6, 8):
        assert ok[a] == {d for d in around if d[0] <= 0}
    for a in (2, 4, 7, 9):
        assert ok[a] == {d for d in around if d[0] >= 0}
    for a in range(10):
        text = ccg10.ccg10_string(a)
        for c, r in itertools.product(range(10), range(8)):                                    # the one check of data, DAgger, SFT, evaluation
            cot = f"fb@4,4 aim:{gtd._ACTION_SUBGOAL_PREFIX[a]}@{c},{r}"
            assert gtd.verify_cot_ccg10_alignment(cot, a, text)[0] == ca.fits(here, (c, r), a)


def test_a_fallback_goes_where_the_action_goes_and_is_counted():
    left, right = (300.0, 500.0), (700.0, 500.0)
    assert ca.aim_cell((4, 3), 1, left) == ((3, 3), "against the way")                         # two cells away is no next cell
    assert ca.aim_cell((3, 3), 1, left) == ((2, 3), "way")
    assert ca.aim_cell((4, 3), 1, right) == ((3, 3), "against the way") and ca.aim_cell((4, 3), 2, right) == ((5, 3), "way")
    assert ca.aim_cell((4, 3), 2, None) == ((5, 3), "no way") and ca.aim_cell((4, 3), 0, None) == ((4, 3), "no way")
    assert ca.aim_cell((4, 3), 5, None) == ((4, 2), "no way")
    for c, r, a, still in itertools.product(range(10), range(8), range(10), (False, True)):    # also in the corners of the map
        for place in (None, left, right):
            assert ca.fits((c, r), ca.aim_cell((c, r), a, place, still)[0], a)
    assert ca.reasons([{"aim_from": "way"}, {"aim_from": "no way"}, {"aim_from": "way"}, {}]) == {"no way": 1, "way": 2}


def test_who_presses_and_does_not_move_says_so():
    left, right = (450.0, 500.0), (700.0, 500.0)           # from (4, 3): cells (3, 3) and (5, 3)
    assert ca.aim_cell((4, 3), 1, right, True) == ((4, 3), "waiting")
    assert ca.aim_cell((4, 3), 1, left, True) == ((3, 3), "way")                               # the action goes along the way: the way
    assert ca.aim_cell((4, 3), 1, right, False) == ((3, 3), "against the way")
    assert ca.aim_cell((4, 3), 1, None, True) == ((3, 3), "no way") and ca.aim_cell((4, 3), 0, right, True) == ((5, 3), "way")
    cot = gtd.build_aligned_cot(4, "fb", (560.0, 400.0), 1, target_pos=right, still=True)
    assert cot.endswith("@4,3") and gtd.verify_cot_ccg10_alignment(cot, 1, ccg10.ccg10_string(1)) == (True, "ok")
    obs = seen((560.0, 400.0), right)
    assert not ca.standing(obs)                            # in the air, for a moment without speed
    obs[4] = 1.0
    assert ca.standing(obs)
    obs[2] = -0.02
    assert not ca.standing(obs)


@pytest.mark.parametrize("level", cs.TRAIN_LEVELS)
def test_the_way_leads_to_the_next_cell_from_everywhere(level):
    far = 0
    for role in ("fb", "wg"):
        L, goal = rp.graph(level, role, None)[0], se.load_sidecar(level)["exits"][role]
        for c, r in sorted(rp.graph(level, role, None)[1])[::3]:
            at = ((c + 0.5) * 32, (r + 1) * 32 - rp.FEET)
            p = ca.next_place(level, role, seen(at, goal))
            if p is None:
                continue
            here, cell = sf.cell_clamped(*at), sf.cell_clamped(*p)
            assert max(abs(cell[0] - here[0]), abs(cell[1] - here[1])) <= 1
            far += cell != here
            assert ca.next_place(level, role, seen(at, goal)) == p
    assert far


def test_ways_that_the_walking_graph_does_not_have():
    exits, shaft = se.load_sidecar(4)["exits"], (77.0, 770.0)                                  # level 4: the pulley in the shaft on the left
    on_top = (4.5 * 32, 10 * 32 - rp.FEET)
    p = ca.next_place(4, "fb", seen(on_top, shaft))        # off the ledge, onto the platform
    assert p and sf.cell_clamped(*p)[0] == 0
    past = (25.5 * 32, 12 * 32 - rp.FEET)                  # after the ride nobody gets back there: the way is that to the exit
    assert ca.next_place(4, "fb", seen(past, shaft)) == ca.next_place(4, "fb", seen(past, exits["fb"])) is not None


def test_every_text_passes_the_check():
    for level in (1, 4):
        for a in range(10):
            for at in ((100.0, 850.0), (640.0, 300.0), (1200.0, 100.0)):
                cot = gtd.build_aligned_cot(level, "fb", at, a, target_pos=ca.next_place(level, "fb", seen(at, (77.0, 770.0))))
                assert "?" not in cot and gtd.verify_cot_ccg10_alignment(cot, a, ccg10.ccg10_string(a)) == (True, "ok")
