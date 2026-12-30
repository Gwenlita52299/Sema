"""Judges the runs of retrain/PLAN.md (sections 3 and 4): 128 pairs per unit on seeds used for nothing else.

  .venv/bin/python tools/diag_retrain_eval.py [--units mech1:5 ...] [--out DIR] [--only-formal]

Played by every retrained family (two training seeds), by `view`, and for comparison by the formal weights (training seed 0) with and
without the rule; and all of them without any interference on the same seeds (128 games, the rule does nothing there). No family with a
channel is loaded. --last: the weights at the end of training (`.last.pt`, at the temperature of the last screening) instead of the chosen
ones, only `view` beside them; takes no part in any verdict. Stored per game: branch, outcome, steps, and how a game won was won:
  wait    mech1, tau 0: the character that is not held back stays within 96 px for >= 60 steps before anything it can see changes
  body    what tells the blind character the branch first is where it is itself, not a device; within 96 px of something hidden from it.
          pushing = it pressed a key in at least 5 of the 10 steps before
  guess   mech2: told by its body, and > 25 steps slower than `view` on the same start (counted besides `body`)
  device  a device in its view differs first
  never   nothing differs for it until the end of the shorter game: the same presses win in both
  other   the rest
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_nocomm as dn
import diag_train as dt
import stage05_train as s5

D = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_nocomm/retrain"
SEED0, PAIRS, CHUNK = 1_299_502_000, 128, 16
UNITS = ("mech1:5", "mech1:15", "mech1:31", "mech2:9", "mech2:15", "mech2:16", "mech2:31")


def weights(path: Path):
    pol = s5.tt.TeacherPolicy.from_checkpoint(path, device="cpu")
    t = float(pol.metadata.get("temperature", 0.0))
    return s5.at_temperature(pol.actor, t), not t


def last_weights(path: Path):
    """The actor of X.last.pt in the shell of X.pt, at the temperature that the last screening chose"""
    pol = s5.tt.TeacherPolicy.from_checkpoint(path, device="cpu")
    learner = s5.Learner(path.parent.name)       # .last.pt holds the weights for scaled inputs: folded in below
    learner.load(path.with_suffix(".last.pt"))
    pol.actor = learner.policy().actor
    t = float(json.loads(path.with_suffix(".json").read_text())["history"][-1]["temp"])
    return s5.at_temperature(pol.actor, t), not t


async def games(env, w, confs, rule) -> list[dict]:
    eps = [{"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(env.level, c.seed)} for c in confs]
    if rule:
        eps = [dt.with_rule(e, env.devices, rule) for e in eps]
        assert all("diag" in e["conflict"] for e in eps)
    out = []
    for i in range(0, len(eps), CHUNK):
        out += await env.play(w[0], eps[i:i + CHUNK], comm=False, greedy=w[1], obs=True, protocol=None)
    return out


def how(env, mech, e, x, c, rule, view_steps) -> dict:
    """How the blind character learned the branch, from the game and the other game of its pair."""
    if mech == "mech1":
        r = 1 if c.delayed_role == "fb" else 0
    else:
        r = 0 if rule[mech]["fb"]["gates"] else 1
    n = min(e["steps"], x["steps"])
    A, B = dn.absolute(e["obs"][:n, r]), dn.absolute(x["obs"][:n, r])
    own = np.abs(e["obs"][:n, r, :10] - x["obs"][:n, r, :10]).max(1) > 1e-4
    dev = (np.abs(A - B)[..., :5] > (.01, 2 / 1248, 2 / 928, .01, .01)).any((1, 2)) | (np.abs(e["obs"][:n, r, 14:20] - x["obs"][:n, r, 14:20]) > .01).any(1)
    tb, td = dn.first(own), dn.first(dev)
    hid = dt.show_of(env.devices, rule[mech])[r]
    P = e["states"][:, [4 * r, 4 * r + 1]]
    out = {"role": "fb" if r == 0 else "wg", "t_body": tb, "t_device": td, "slower": None if view_steps is None else int(e["steps"] - view_steps)}
    if mech == "mech1" and max(c.private_delay_fb, c.private_delay_wg) == 0:
        full = dn.absolute(e["obs"][:, r])
        kept = (full[1:, :, 0] > 0) & (full[:-1, :, 0] > 0)
        ch = dn.first((kept & (np.abs(np.diff(full[..., 3], axis=0)) > .5)).any(1))
        end, best, i = len(P) if ch is None else ch, 0, 0
        while i < end:
            far = np.flatnonzero(np.hypot(*(P[i:end] - P[i]).T) > dn.NEAR)
            best, i = max(best, int(far[0]) if len(far) else end - i), i + max(1, (int(far[0]) if len(far) else end - i))
        out["stood"] = best
    if tb is None and td is None:
        k = "never"
    elif td is not None and (tb is None or td <= tb):
        k = "device"
    else:
        near = min((float(np.hypot(P[max(tb - 1, 0), 0] - env.devices[int(i)]["x"], P[max(tb - 1, 0), 1] - env.devices[int(i)]["y"])) for i in hid), default=9e9)
        out["near_hidden"] = round(near)
        out["pushing"] = bool((e["actions"][max(0, tb - 10):tb, r] != 0).sum() >= 5)
        k = "body" if near <= 96 else "other"
    if out.get("stood", 0) >= 60:
        k = "wait"
    out["how"] = k
    out["guess"] = bool(mech == "mech2" and k in ("body", "other") and view_steps is not None and e["steps"] - view_steps > 25)
    return out


async def unit(name: str, rules: dict, out: Path, formal_only: bool, pairs: int, last: bool = False) -> None:
    mech, lv = name.split(":")
    lv, f = int(lv), out / f"{mech}_{int(lv):02d}.json"
    if f.exists():
        return
    rule = rules[str(lv)]
    async with s5.LevelEnv(lv, points=1) as env:
        sets = [c for _, c in s5.eval_set(lv, mech, 2 * pairs, SEED0)]
        assert min(c.seed for c in sets) == SEED0 and max(c.seed for c in sets) < SEED0 + pairs
        budget, _ = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        tau = lambda c: max(c.private_delay_fb, c.private_delay_wg)  # noqa: E731
        won = lambda e, c: e["outcome"] == "success" if mech == "mech2" else s5.active_budget_win(e["outcome"], e["steps"], tau(c), budget)  # noqa: E731
        V = await games(env, weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt"), [s5.lift(c) for c in sets], None)
        branch = [c.phase_theta if mech == "mech2" else tau(c) for c in sets]
        d = {"level": lv, "mech": mech, "seed0": SEED0, "pairs": pairs, "budget": budget, "horizon": env.H,
             "players": {"view": [[b, e["outcome"], e["steps"], won(e, c)] for b, e, c in zip(branch, V, sets)]}, "how": {}, "none": {}}
        calm = [c for _, c in s5.eval_set(lv, "none", pairs, SEED0)]

        async def undisturbed(who, w):
            d["none"][who] = [[e["outcome"], e["steps"]] for e in await games(env, w, calm, None)]
        await undisturbed("view", weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt"))
        todo = {}
        for fam in dt.FAMILIES:
            p = dn.TEACHERS / fam / f"level_{lv:02d}.pt"
            if last:
                todo.update({f"{fam} s{s} last": (D / f"weights/s{s}/{fam}/level_{lv:02d}.pt", rule) for s in (1, 2)})
                continue
            todo[f"{fam} s0 old"], todo[f"{fam} s0 rule"] = (p, None), (p, rule)
            if not formal_only:
                for s in (1, 2):
                    todo[f"{fam} s{s} rule"] = (D / f"weights/s{s}/{fam}/level_{lv:02d}.pt", rule)
        for who, (p, ru) in todo.items():
            load = last_weights if last else weights
            E = await games(env, load(p), sets, ru)
            if ru:
                await undisturbed(who, load(p))
            d["players"][who] = [[b, e["outcome"], e["steps"], won(e, c)] for b, e, c in zip(branch, E, sets)]
            if ru:
                d["how"][who] = [how(env, mech, e, E[k ^ 1], c, rule, V[k]["steps"] if won(V[k], c) else None) if won(e, c) else None
                                 for k, (e, c) in enumerate(zip(E, sets))]
        f.write_text(json.dumps(d))
        print(name, "done", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--out", type=Path, default=D / "eval")
    ap.add_argument("--only-formal", action="store_true", help="trial of this tool: no retrained weights")
    ap.add_argument("--pairs", type=int, default=PAIRS)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--last", action="store_true")
    a = ap.parse_args()
    globals()["SEED0"] = a.seed0
    a.out.mkdir(parents=True, exist_ok=True)
    rules, sem = json.loads((D / "rule.json").read_text())["levels"], asyncio.Semaphore(4)

    async def one(u):
        async with sem:
            await unit(u, rules, a.out, a.only_formal, a.pairs, a.last)
    await asyncio.gather(*map(one, a.units))


if __name__ == "__main__":
    asyncio.run(main())
