"""A REPORT names the state of the switch. Where the gate still looks the other way it is delivered, but is no label for a student."""
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import gen_teacher_data as gtd  # noqa: E402
import prompt_contract as pc  # noqa: E402
import sema_format as sf  # noqa: E402
import strict_v3 as sv  # noqa: E402

GATE = {"id": "platform@400,300", "type": "platform", "role": "receiver", "x": 400.0, "y": 300.0, "group": 2}
SIDECAR = {"level": 5, "devices": [GATE, {"id": "lever@900,300", "type": "lever", "role": "trigger", "x": 900.0, "y": 300.0, "group": 2}]}


def say(state, way, live_id="platform@400,300", text=None):
    rec = {"state": {}, "mechanisms": {"groups": {"2": {"state": state}}, "devices": [{"id": "platform@400,300", "type": "platform", "state": state,
                                                                                    "x": 400.0, "y": 300.0}],
                                       "chars": {"fb": {"x": 420.0, "y": 340.0}, "wg": {"x": 1000.0, "y": 340.0}}}}
    color = gtd.se.group_color(2)
    msg = text or f"REPORT {color} platform @{int(400 // sv_cell())},{int(300 // sv_cell())} {'open' if state else 'closed'}: I am close enough to see it"
    return gtd.judge_message("fb", msg, rec, sf.TaskQueue(level=5), sidecar=SIDECAR, task_info={"group": 2},
                             gate_ways=None if way == "none" else lambda: {live_id: way, "lever@900,300": None}), msg


def sv_cell() -> float:
    import check_stage1_data as ck
    return ck.CELL


@pytest.mark.parametrize("state, way, look", [(1, 0.0, "opposite"), (1, 0.49, "opposite"), (1, 0.5, "agrees"), (1, 1.0, "agrees"),
                                              (0, 1.0, "opposite"), (0, 0.51, "opposite"), (0, 0.5, "agrees"), (0, 0.0, "agrees"),
                                              (1, None, "unknown"), (1, "none", "unknown")])
def test_the_rule(state, way, look):
    v, msg = say(state, way)
    assert v.look == look and v.silent is None
    if look == "opposite":
        assert (v.msg, v.unlabelled) == (msg.split(":")[0], gtd.PICTURE_OPPOSITE)      # heard, without a note, and no label
    else:
        assert (v.msg, v.unlabelled) == (msg, None)


def test_a_place_rounded_otherwise_is_the_same_gate_and_a_neighbour_is_not():
    assert say(1, 0.0, "platform@401,300")[0].look == "opposite" and say(1, 0.0, "platform@432,300")[0].look == "unknown"


def test_a_false_report_stays_what_it_was():
    v, _ = say(1, 1.0, text=say(0, 0.0)[1])
    assert v.look is None and v.unlabelled == "false_report_suppressed"


def test_the_prompt_says_it_and_older_models_are_refused():
    assert "what it is switched to now" in sf.V3_COMMUNICATION and "may still be moving" in sf.V3_COMMUNICATION
    with pytest.raises(pc.PromptMismatch, match="messages"):
        pc.compare({**pc.V31, "messages": sv.PROTOCOL}, pc.V31, "a model of before")


def test_counts_by_level_and_group():
    rows = [{"level": 17, "report_looks": {"1/agrees": 8, "0/opposite": 1}}, {"level": 17, "report_looks": {"1/opposite": 2}}, {"level": 27}]
    assert gtd.report_looks(rows) == {"L17/0": {"agrees": 0, "opposite": 1, "unknown": 0, "share_opposite": 1.0},
                                      "L17/1": {"agrees": 8, "opposite": 2, "unknown": 0, "share_opposite": 0.2}}


def test_no_level_gets_more_than_its_share_of_the_twins():
    cfg = gtd.DataGenConfig(target_twin_pairs=100, max_twins_per_ep=8, max_twin_share_per_level=0.15)
    rows = [{"level": 17, "twins": 8, "kept": True}, {"level": 17, "twins": 5, "kept": False}, {"level": 21, "twins": 15, "kept": True}]
    assert [gtd.twin_cap(cfg, rows, lv) for lv in (17, 21, 27)] == [7, 0, 8]
    assert gtd.twin_cap(gtd.DataGenConfig(), rows, 21) == 2      # the default is as before
