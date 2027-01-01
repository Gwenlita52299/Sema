"""tools/check_stage1_data.py finds each kind of bad row, and leaves good ones alone. (The part that plays episodes again needs the browser.)"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_stage1_data as c1  # noqa: E402

B = {"mechanism": "mech2", "hidden": {"fb": {"all": [], "gates": []}, "wg": {"all": [0], "gates": []}}}
ONE = {"mechanism": "mech1", "hidden": {"fb": {"all": [], "gates": []}, "wg": {"all": [3], "gates": []}}}


def row(role="fb", cot="fb@5,5 aim:run_r@6,5", action=2, msg=None, conflict=B, **kw):
    r = {"id": "L27/x/fb/0001", "episode": "x", "t": 1, "level": 27, "role": role, "cot": cot, "ccg10_id": action, "msg": msg,
         "unlabelled_msg": None, "conflict": conflict, "current": {"extra": ""}}
    return {**copy.deepcopy(r), **kw}


def bad(*rows) -> set[str]:
    ck = c1.Checks()
    c1.check_rows(list(rows), ck)
    return set(ck.bad)


RIGHT = next(iter(sorted(c1.RIGHT)))


def test_good_rows_pass():
    assert not bad(row(action=RIGHT), row(action=RIGHT, msg="REPORT white platform @5,6 closed: seen here"),
                   row("wg", "wg@5,5 aim:run_r@6,5", RIGHT, "REPORT blue platform @3,6 open"))


@pytest.mark.parametrize("r,why", [
    (row(action=RIGHT, cot="fb@5,5 go:?"), "no go:?"),
    (row(action=RIGHT, cot="fb@5,5 aim:run_r@4,5"), "aim is not on the other side than the action"),
    (row(action=RIGHT, cot="fb@5,5 aim:run_l@5,5"), "name of the aim has the side of the action"),
    (row(action=RIGHT, cot="wg@5,5 aim:run_r@6,5"), "CoT speaks of its own character"),
    (row(action=RIGHT, msg="REPORT white platform @5,6 open: half transparent in the rock"), "no text speaks of how a gate is drawn"),
    (row(action=RIGHT, msg="REPORT white platform @5,6 open: because you told me"), "no text gives a report as the reason"),
    (row("wg", "wg@5,5 aim:run_r@6,5", RIGHT, "REPORT white platform @5,6 open"), "nobody speaks of a gate hidden from it"),
    (row("wg", "wg@5,5 aim:run_r@6,5", RIGHT, "NEED blue platform @3,6", ONE), "nobody speaks of a gate hidden from it"),
])
def test_bad_rows_are_found(r, why):
    assert why in bad(r)


def test_a_hold_of_mechanism_one_needs_no_gate_in_sight():
    assert not bad(row("wg", "wg@5,5 aim:run_r@6,5", RIGHT, "HOLD blue platform @3,6", ONE))


def test_a_report_that_nobody_said_is_found():
    heard = {"extra": "Last report from Fireboy, 3 turns ago: white platform @5,6 open"}
    say, hear = row(action=RIGHT, msg="REPORT white platform @5,6 open"), row("wg", "wg@5,5 aim:run_r@6,5", RIGHT, t=4, current=heard)
    for rows, ok in (([say, hear], True), ([hear], False)):
        ck = c1.Checks()
        c1.check_queue_text(rows, ck)
        assert ck.n["a report in the text was said before"] == 1 and (not ck.bad) is ok


def test_pictures_of_twins_that_are_not_kept_are_removed(tmp_path):

    import gen_teacher_data as gtd
    (tmp_path / "twins").mkdir()
    names = [f"x_t0001_{r}_{b}_0002_fb_ego.jpg" for r in ("fb", "wg") for b in ("deliver", "drop")]
    for n in names:
        (tmp_path / "twins" / n).touch()
    (tmp_path / "x_0001_fb_ego.jpg").touch()
    assert gtd.drop_unused_frames(tmp_path, [SimpleNamespace(twin_id="x_t0001_fb")]) == 2
    assert sorted(f.name for f in tmp_path.rglob("*.jpg")) == ["x_0001_fb_ego.jpg", *names[:2]]


def test_the_number_of_twins_of_an_episode_can_be_set(tmp_path, monkeypatch):
    import gen_teacher_data as gtd
    import test_unlabelled_messages as tu

    asked = []
    monkeypatch.setattr(gtd, "generate_counterfactual_twin", lambda *a, **kw: asked.append(kw["trigger_step"]) or SimpleNamespace())
    monkeypatch.setattr(gtd, "judge_message", lambda role, msg, *a, **kw: gtd.Verdict(msg))
    for limit in (0, 2, 3):
        asked.clear()
        cfg = gtd.DataGenConfig(levels=(5,), max_steps_per_ep=4, max_twins_per_ep=limit)
        gtd.collect_episode_from_env(tu._env(), tu._teacher({t: 1 for t in range(4)}), episode="ep", sidecar=tu._make_level5_sidecar(),
                                     frames_dir=tmp_path / str(limit), cfg=cfg, seed=1, conflict={"mechanism": "mech1"}, comm_header_fn=tu._header)
        assert len(asked) == limit
