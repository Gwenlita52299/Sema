"""Trains the families without a channel under a hiding rule (diagnosis branch only). stage05_train.py is used as it is.

  .venv/bin/python tools/diag_train.py --rule RULE.json --level 5 --family no_comm_gru --seed 1 --out DIR [--steps 8e5]

The only change: every game played under a mask also gets conflict.diag, which hides from each character what RULE.json says for the
level and the mechanism; and the memory with which a game starts on the way holds nothing of the groups hidden from that character.
Games without a mask (`none`, everything `view` plays) are untouched. Same steps, reward, B_L, start from `view` and choice of the
checkpoint as in the formal training (scripts/stage05_families_retrain.sh). RULE.json: {"levels": {level: {mech: {"fb": {...}, "wg":
{...}}}}} with {"all": [groups], "gates": [groups]} per character: of "all" nothing is told, of "gates" only what they move is hidden.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402

ROLES = ("fb", "wg")
VIEWS = ROOT / "experiments/stage05/teachers_v31/view"
FAMILIES = ("no_comm_mlp", "no_comm_gru")


def mechanism(js: dict) -> str | None:
    """Which mask a game is played under, from what the kernel itself looks at."""
    return "mech2" if js.get("fog_enabled") else "mech1" if js.get("mask_remote_partner_signals") else None


def show_of(devices: list[dict], hidden: dict) -> list[dict]:
    """conflict.diag.show for one mechanism"""
    return [{str(i): "hide" for i, d in enumerate(devices)
             if d["g"] is not None and (d["g"] in hidden[r]["all"] or (d["g"] in hidden[r]["gates"] and not d["trig"]))} for r in ROLES]


def with_rule(ep: dict, devices: list[dict], rule: dict) -> dict:
    """The same game under the rule. rule = {mech: {role: {"all": [...], "gates": [...]}}}"""
    js = ep.get("conflict")
    mech = mechanism(js) if js else None
    if mech is None or "diag" in js:
        return ep
    show = show_of(devices, rule[mech])
    if not (show[0] or show[1]):
        return ep
    out = dict(ep, conflict=dict(js, diag={"show": show, "poses": {}}))
    if (ep.get("known") or {}).get("memory"):
        mem = copy.deepcopy(ep["known"]["memory"])
        for r, m in zip(ROLES, mem):
            gone = {str(g) for g in rule[mech][r]["all"]}
            for part in m.values():
                for g in [g for g in part if str(g) in gone]:
                    del part[g]
            for g in [g for g in m["recv"] if int(g) in rule[mech][r]["gates"]]:
                del m["recv"][g]
                m["on"].pop(g, None)                         # `on` follows the gate once that has been seen
        out["known"] = dict(ep["known"], memory=mem)
    return out


def install(rule: dict) -> None:
    """LevelEnv.play from now on applies the rule of its level."""
    play = s5.LevelEnv.play

    async def ruled(self, weights, episodes, **kw):
        return await play(self, weights, [with_rule(e, self.devices, rule[str(self.level)]) for e in episodes], **kw)
    s5.LevelEnv.play = ruled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=float, default=8e5)
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cs.assert_not_holdout(a.level)
    assert "teachers_v31" not in str(a.out.resolve())
    install(json.loads(a.rule.read_text())["levels"])
    out = a.out / f"s{a.seed}"
    done = out / a.family / f"level_{a.level:02d}.done"
    if done.exists():
        return
    res = asyncio.run(s5.train(a.level, a.family, out, max_steps=a.steps, seed=a.seed, batch=4000, rounds=a.rounds,
                               init=VIEWS / f"level_{a.level:02d}.raw.pt", log=lambda s: print(s, flush=True)))
    done.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
