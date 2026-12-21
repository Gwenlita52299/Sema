"""Softlock (dead-end) detection: states from which the level can no longer be won.

Rules live in the level's sidecar under "softlocks" (configs/sidecars/level_NN.json), e.g. level 5:

    {"id": "fb_below_ledge_after_blue", "role": "fb", "region": [0, 720, 640, 928],
     "groups": {"3": 1}, "persist": 10, "why": "..."}

A rule fires when `role`'s position (game px, object centre) is inside `region` [x0, y0, x1, y1) while every group
in `groups` has that state in window.__semaMechanisms().groups, for `persist` consecutive steps (persist filters
out one-frame glitches; a real dead end does not end by itself). Rules must be conservative: a rule that fires in a
winnable state ends a good episode, so every rule is checked against the level's demos first (see `check_demos`).

    python tools/softlock.py --demos 5          # does any rule fire in the level-5 demos? (must print 0 hits)
    python tools/softlock.py --episode <eval episode json with --trace>    # when would the rules have fired?
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sidecar_events import load_sidecar  # noqa: E402

ROLE_KEY = {"fb": "player", "wg": "watergirl"}


def rules_for(level: int) -> list[dict]:
    try:
        return list(load_sidecar(level).get("softlocks") or [])
    except FileNotFoundError:
        return []


def _pos(state: dict | None, role: str) -> tuple[float, float] | None:
    c = ((state or {}).get("game_state") or {}).get(ROLE_KEY[role]) or {}
    return (c["x"], c["y"]) if "x" in c and "y" in c else None


def holds(rule: dict, state: dict | None, groups: dict | None) -> bool:
    """The rule's condition at one step. Unknown mechanism state (groups None) never holds."""
    p = _pos(state, rule["role"])
    if p is None:
        return False
    x0, y0, x1, y1 = rule["region"]
    if not (x0 <= p[0] < x1 and y0 <= p[1] < y1):
        return False
    want = rule.get("groups") or {}
    if want and groups is None:
        return False
    return all(int((groups or {}).get(str(g), -1)) == int(v) for g, v in want.items())


class SoftlockWatch:
    """Feed one step at a time; returns the firing record once, then keeps returning it."""

    def __init__(self, rules: list[dict]):
        self.rules = rules
        self.run = {r["id"]: 0 for r in rules}
        self.since = {r["id"]: None for r in rules}
        self.fired: dict | None = None

    @classmethod
    def for_level(cls, level: int) -> "SoftlockWatch":
        return cls(rules_for(level))

    def update(self, t: int, state: dict | None, mech: dict | None) -> dict | None:
        if self.fired:
            return self.fired
        groups = (mech or {}).get("groups")
        for r in self.rules:
            if holds(r, state, groups):
                self.run[r["id"]] += 1
                if self.since[r["id"]] is None:
                    self.since[r["id"]] = t
            else:
                self.run[r["id"]], self.since[r["id"]] = 0, None
            if self.run[r["id"]] >= int(r.get("persist", 1)):
                p = _pos(state, r["role"])
                self.fired = {"id": r["id"], "role": r["role"], "t_enter": self.since[r["id"]], "t_fire": t,
                              "pos": [round(p[0], 1), round(p[1], 1)] if p else None, "why": r.get("why")}
                return self.fired
        return None


def scan(level: int, steps: list[dict], rules: list[dict] | None = None) -> dict | None:
    """Run the rules over recorded steps [{state, mechanisms}] (eval track or demo steps)."""
    w = SoftlockWatch(rules if rules is not None else rules_for(level))
    for t, s in enumerate(steps):
        f = w.update(t, s.get("state"), s.get("mechanisms"))
        if f:
            return f
    return None


def check_demos(level: int) -> list[tuple[str, str, dict | None]]:
    """(episode, outcome, firing) for every demo of the level. Demos recorded before live mechanisms get their group
    states from the backfilled first-on steps (levers stay on once pulled in these levels)."""
    import skill_metrics as sm
    out = []
    for ep in sorted((ROOT / "results/demos" / f"level_{level:02d}").glob("*/steps.jsonl")):
        ep = ep.parent
        lv, steps = sm.load_demo_steps(ep)
        if len(steps) < 5:
            continue
        outcome = json.loads((ep / "check.json").read_text()).get("outcome") if (ep / "check.json").exists() else "?"
        if not any(s.get("mechanisms") for s in steps):
            _, m = sm.demo_metrics(ep)
            on = {e["id"].split("_")[0].replace("group", ""): e["step"] for e in m["switches"]["events"]
                  if e["kind"] == "group_on"}
            steps = [dict(s, mechanisms={"groups": {g: int(k is not None and t >= k) for g, k in on.items()}})
                     for t, s in enumerate(steps)]
        out.append((ep.name, outcome, scan(level, steps)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=int, help="level: run its softlock rules over its demos")
    ap.add_argument("--episode", type=Path, help="eval episode json recorded with --trace basic|frames")
    a = ap.parse_args(argv)
    if a.demos is not None:
        res = check_demos(a.demos)
        for name, outcome, f in res:
            print(f"{name}  {outcome:<8} {'FIRES ' + json.dumps(f) if f else '-'}")
        hits = sum(f is not None for *_, f in res)
        print(f"{hits} of {len(res)} demos hit a softlock rule"
              + ("  <-- a rule fires in a demo: check it is not a winnable state" if hits else ""))
    if a.episode:
        ep = json.loads(a.episode.read_text())
        steps = [{"state": {"game_state": {ROLE_KEY[r]: p for r, p in (s.get("pos") or {}).items()}},
                  "mechanisms": s.get("mech")} for s in ep["steps_log"]]
        print(json.dumps(scan(ep["level"], steps), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
