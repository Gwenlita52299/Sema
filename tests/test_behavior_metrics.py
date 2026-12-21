"""tools/behavior_metrics.py on synthetic episodes (no browser, no model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import behavior_metrics as B  # noqa: E402

IDLE = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"
RIGHT = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
JUMP_R = "<|action_start|>0 0 0 ; W D ; D ; D ; D ; D ; D<|action_end|>"


def _ep(level, wg_path, wg_acts, fb=(100, 900), outcome="timeout", queue=None, switch=None, msgs=None, prefix=0):
    log = []
    for t, (p, a) in enumerate(zip(wg_path, wg_acts)):
        log.append({"t": t, "pos": {"fb": {"x": fb[0], "y": fb[1]}, "wg": {"x": p[0], "y": p[1]}},
                    "dying": {"fb": False, "wg": False},
                    "wg": {"action": a, "msg": (msgs or {}).get(t), "think_chars": 70},
                    "fb": {"action": IDLE, "msg": None, "think_chars": 70}})
    return {"level": level, "outcome": outcome, "death": None, "steps": len(log), "steps_log": log,
            "queue_log": queue or [], "errors": {}, "latency_mean_s": 1.0,
            "skills": {"switch_events": [{"id": "e", "step": s, "by": "wg"} for s in (switch or [])]},
            "prefix": {"steps": prefix} if prefix else None}


def test_keys_and_headers():
    assert B.keys_of(IDLE) == set()
    assert B.keys_of(JUMP_R) == {"W", "D"}
    assert B.keys_of("garbage") is None
    assert B.header_key("NEED blue platform @4,6: stuck") == "NEED blue platform @4,6"
    assert B.header_key("hello") is None


def test_start_direction_idle_and_stall():
    # 12 dead steps, then Watergirl walks left 3 steps, then stands 50 steps on the same spot
    path = [(500, 96)] * 12 + [(480, 96), (460, 96), (440, 96)] + [(440, 96)] * 50
    acts = [IDLE] * 12 + [RIGHT.replace("D", "A")] * 3 + [IDLE] * 50
    m = B.episode_metrics(B.from_eval(_ep(7, path, acts)))
    wg = m["roles"]["wg"]
    assert wg["start_dir"] == "L" and wg["start_dir_from"] == "pos"
    assert wg["first_move_step"] == 12 and wg["first_key_step"] == 12
    assert wg["longest_stall"] >= 50
    assert abs(wg["idle_rate"] - 50 / 53) < 1e-3
    ref = {"7": {"roles": {"wg": {"start_dir": "R", "start_dir_share": 1.0, "longest_stall_max": 20,
                                  "idle_rate": 0.1}}}}
    flags = B.flags_of(m, ref)
    assert any("wg starts L" in f for f in flags)
    assert any("wg stalls" in f for f in flags)
    assert any("wg idle" in f for f in flags)


def test_reversals_count_real_motion_only():
    xs = [0, 10, 20, 21, 10, 0, 2, 10, 20]       # right, (tiny), left, (tiny), right
    assert B.reversals(xs) == 2


def test_prefix_steps_are_not_the_policys():
    path = [(500, 96)] * 40
    acts = [RIGHT] * 20 + [IDLE] * 20
    m = B.episode_metrics(B.from_eval(_ep(7, path, acts, prefix=20)))
    assert m["roles"]["wg"]["idle_rate"] == 1.0
    assert m["roles"]["wg"]["first_key_step"] is None


def test_done_support_needs_a_mechanism_event_in_between():
    q = [{"t": 5, "from": "fb", "event": "enqueued", "n": 1}, {"t": 20, "from": "wg", "event": "done", "n": 1},
         {"t": 30, "from": "fb", "event": "enqueued", "n": 2}, {"t": 40, "from": "wg", "event": "done", "n": 2}]
    path, acts = [(500, 96)] * 50, [IDLE] * 50
    m = B.episode_metrics(B.from_eval(_ep(7, path, acts, queue=q, switch=[12])))
    assert m["messages"]["done"] == 2 and m["messages"]["done_supported"] == 1


def test_repeated_headers():
    path, acts = [(500, 96)] * 10, [IDLE] * 10
    msgs = {1: "POS 8,3: here", 3: "POS 8,3: still here", 5: "POS 8,3: here", 7: "NEED red door @1,1"}
    m = B.episode_metrics(B.from_eval(_ep(7, path, acts, msgs=msgs)))
    assert m["messages"]["per_role"]["wg"]["n"] == 4
    assert abs(m["messages"]["per_role"]["wg"]["repeat_rate"] - 2 / 3) < 1e-3


def test_wilson_is_wide_for_small_n():
    lo, hi = B.wilson(1, 2)
    assert lo < 0.1 and hi > 0.9
    lo, hi = B.wilson(0, 8)
    assert lo == 0.0 and 0.3 < hi < 0.4


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
