"""Rule `decider-is-blind-v1` for every training level, from operators.json alone -> rule.json, and the table of the plan.

  .venv/bin/python tools/diag_make_rule.py

Operator of a group: the character with >= 80 % of its operations in the games `view` wins (tools/diag_operators.py); else nobody.
One sentence for both mechanisms: the character whose decision depends on the state of the group is not told it, the other one is.
  mech1  the decision is when the partner may go: of every group with an operator the OTHER character is told nothing (button, gates).
  mech2  the decision is whether to operate the inverted group: its OPERATOR is not told where its gates are (it still sees its button).
         A group that both operate (>= 5 operations, nobody with 80 %): neither is told where its gates are, both see its buttons, so
         that only who sees a button pressed knows. (Added after the replay with the present weights, before any training: L31.)
  mech2  an inverted group that both operate stays as it is: hidden from both, nobody could tell the other one.
Groups that no character operates (fewer than 5 operations): nothing changes. Nothing else about a level enters, no result of any team.
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_nocomm"
ops = json.loads((D / "retrain/operators.json").read_text())
rule = {}
for lv, r in ops["levels"].items():
    other = r["hidden_from"]                                 # groups with an operator, listed under the character that is not it
    empty = lambda: {k: {"all": [], "gates": []} for k in ("fb", "wg")}  # noqa: E731
    m1, m2 = empty(), empty()
    shared = [int(g) for g, (fb, wg, _) in r["operations_fb_wg_nobody"].items() if fb + wg >= 5 and int(g) not in other["fb"] + other["wg"]]
    for who in m1:
        m1[who]["gates"] = shared
    for who, op in (("fb", "wg"), ("wg", "fb")):
        m1[who]["all"] = sorted(other[who])
        m2[op]["gates"] = sorted(set(other[who]) & set(r["flip_group"]))
    rule[lv] = {"mech1": m1, "mech2": m2}
(D / "retrain/rule.json").write_text(json.dumps({"rule": "decider-is-blind-v1", "levels": rule}, indent=1) + "\n")
for lv, r in rule.items():
    print(lv, r)
