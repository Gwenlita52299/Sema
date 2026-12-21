"""tools/softlock.py: dead-end rules from the sidecars, and the eval summary column."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import softlock as sl  # noqa: E402


def _st(fb, wg=(832, 860)):
    return {"game_state": {"player": {"x": fb[0], "y": fb[1]}, "watergirl": {"x": wg[0], "y": wg[1]}}}


ON, OFF = {"groups": {"0": 0, "2": 0, "3": 1}}, {"groups": {"0": 0, "2": 0, "3": 0}}


def test_level5_rule_exists_and_fires_after_persist():
    rules = sl.rules_for(5)
    assert [r["id"] for r in rules] == ["fb_below_ledge_after_blue"]
    w = sl.SoftlockWatch(rules)
    assert w.update(0, _st((431, 668)), ON) is None                     # on the ledge after the pull: fine
    fired = None
    for t in range(1, 30):
        fired = w.update(t, _st((300, 860)), ON)                        # back on the floor, left of the pillar
        if fired:
            break
    assert fired["id"] == "fb_below_ledge_after_blue" and fired["t_enter"] == 1 and fired["t_fire"] == 10
    assert w.update(99, _st((431, 668)), ON) == fired                   # sticky once fired


def test_level5_rule_does_not_fire_when_not_a_dead_end():
    rules = sl.rules_for(5)
    for t, (pos, mech) in enumerate([((416, 860), OFF)] * 30):          # floor, lever not pulled: start of the level
        assert sl.SoftlockWatch(rules).update(t, _st(pos), mech) is None
    w = sl.SoftlockWatch(rules)
    seq = [((300, 860), ON)] * 9 + [((431, 668), ON)] + [((300, 860), ON)] * 9   # breaks the run before persist
    assert all(w.update(t, _st(p), m) is None for t, (p, m) in enumerate(seq))
    assert sl.SoftlockWatch(rules).update(0, _st((300, 860)), None) is None      # mechanisms unknown: never fires
    w = sl.SoftlockWatch(rules)
    assert all(w.update(t, _st((700, 860)), ON) is None for t in range(30))      # right of the pillar: not this rule
    assert sl.rules_for(1) == [] or all("region" in r for r in sl.rules_for(1))


def test_scan_and_levels_without_rules():
    steps = [{"state": _st((300, 860)), "mechanisms": ON}] * 12
    assert sl.scan(5, steps)["t_fire"] == 9
    assert sl.scan(5, steps, rules=[]) is None


def test_summary_counts_softlocks():
    import eval_sema as ev
    eps = [{"level": 5, "outcome": "softlock", "steps": 40, "messages": {}, "n_messages": 0,
            "softlock": {"id": "x"}},
           {"level": 5, "outcome": "timeout", "steps": 400, "messages": {}, "n_messages": 0, "softlock": {"id": "x"}},
           {"level": 5, "outcome": "timeout", "steps": 400, "messages": {}, "n_messages": 0, "softlock": None}]
    p = ev.summarize(eps)["per_level"][5]
    assert (p["softlocks"], p["softlock_tagged"], p["timeouts"], p["deaths"]) == (1, 1, 2, 0)
    import argparse
    md = ev.summary_md(ev.summarize(eps), argparse.Namespace(out="x", comm="msg", view="occluded", temperature=1.0))
    assert "| softlocks |" in md and "| 1 (+1 tagged) |" in md
    assert ev.parse_args([]).softlock == "stop"
