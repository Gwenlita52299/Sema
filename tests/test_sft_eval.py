import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sft_eval as se  # noqa: E402

IDLE = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"
RIGHT = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D <|action_end|>"
JUMP_RIGHT = "<|action_start|>0 0 0 ; W D ; D ;  ;  ;  ; <|action_end|>"


def row(level, ep, step, action, history=(), mirror=False, **flags):
    return {"id": f"L{level}/{ep}/fb/{step}" + ("/m" if mirror else ""), "level": level, "episode": ep,
            "history": [{"action": a} for a in history], "action": action, "msg": None, **flags}


def test_intent():
    assert se.intent(IDLE) == ("-", False)
    assert se.intent(RIGHT) == ("D", False)
    assert se.intent(JUMP_RIGHT) == ("D", True)
    assert se.intent_of(se.groups(JUMP_RIGHT)[:1]) == ("D", True)
    assert se.intent("garbage") == ("-", False) and se.groups("garbage") == []


def test_split_holds_out_latest_episode_with_mirror():
    rows = [row(1, "a", 0, IDLE), row(1, "b", 0, IDLE), row(1, "b", 0, IDLE, mirror=True),
            row(2, "c", 0, IDLE), row(9, "d", 0, IDLE)]
    tr, ho = se.split_rows(rows, [1, 2], 1)
    assert {r["episode"] for r in ho} == {"b"} and len(ho) == 2
    assert {r["episode"] for r in tr} == {"a", "c"}            # level 2 has one episode: never held out


def test_slices_and_pick():
    r_start = row(1, "a", 0, IDLE, start=True)
    r_change = row(1, "a", 1, RIGHT, history=[IDLE], transition=True)
    r_steady = row(1, "a", 2, RIGHT, history=[RIGHT])
    assert se.slices_of(r_start) == ["start"]
    assert se.slices_of(r_change) == ["transition", "change"]
    assert se.slices_of(r_steady) == ["steady"]
    picked = se.pick_eval([r_start, r_change, r_steady] * 3, per_slice=1)
    assert len(picked) == 3
