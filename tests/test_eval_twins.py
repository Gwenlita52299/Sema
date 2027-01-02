"""tools/eval_twins.py: the question of a twin is the first step where the teacher acts differently, on the same pictures."""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import counterfactual as cf  # noqa: E402
import eval_twins as et  # noqa: E402

MAN = {"twin_id": "x", "branch_a_label": "deliver", "branch_b_label": "drop", "msg_a": "REPORT white platform @5,6 open"}


@pytest.fixture
def frames(tmp_path):
    from PIL import Image
    out = {}
    for name, shade in (("same", 10), ("other", 200)):
        buf = io.BytesIO()
        Image.new("RGB", (448, 320), (shade,) * 3).save(buf, "JPEG")
        out[name] = tmp_path / f"{name}.jpg"
        out[name].write_bytes(buf.getvalue())
    return out


def branch(label, actions, frame, others=()):
    """Steps 5, 6, ...: `others` are the steps with another picture."""
    def look(t):
        f = str(frame["other" if t in others else "same"])
        return {"global_image": f, "ego_image": f, "image": f, "extra": "" if t == 5 or label == "drop" else "Last report"}
    return [{"id": f"L27/x/x/{label}/wg/{t:04d}", "twin_id": "x", "level": 27, "role": "wg", "t": t, "ccg10_id": a, "current": look(t),
             "history": [{**look(t - 1), "action": "<|action_start|><|action_end|>", "msg": None, "cot": "wg@5,5 aim:hold@5,5"}] if t > 5 else []}
            for t, a in enumerate(actions, 5)]


def test_the_question_is_the_first_step_with_another_action(frames):
    pairs, left = et.pairs_of(branch("deliver", [0, 0, 2], frames) + branch("drop", [0, 0, 1], frames), [MAN])
    assert not left and [(p["sample_deliver"]["t"], p["sample_drop"]["t"], p["kind"]) for p in pairs] == [(7, 7, "REPORT")]
    marked, _ = et.pairs_of(branch("deliver", [0, 2], frames) + branch("drop", [0, 1], frames), [{**MAN, "trigger_unlabelled": "report_picture_opposite"}])
    assert marked[0]["kind"] == "REPORT (no label)"
    right = cf.evaluate_twin_pairs(pairs, lambda _m, row: [float(i == row["ccg10_id"]) for i in range(10)])
    blind = cf.evaluate_twin_pairs(pairs, lambda _m, row: [0.1] * 10)
    assert right["mean_delta_p"] == 1.0 and right["stage2_gate_pass"] and blind["mean_delta_p"] == 0.0 and not blind["stage2_gate_pass"]


def test_twins_that_cannot_be_asked_are_counted(frames):
    for other, why in ((branch("drop", [0, 0, 1], frames, others=(6,)), "pictures"), (branch("drop", [0, 0, 2], frames), "same actions")):
        pairs, left = et.pairs_of(branch("deliver", [0, 0, 2], frames) + other, [MAN])
        assert not pairs and len(left) == 1 and why in next(iter(left))


def test_no_holdout_level(frames):
    rows = [dict(r, level=10) for r in branch("deliver", [0], frames)]
    with pytest.raises(Exception, match="(?i)holdout"):
        et.pairs_of(rows, [])
