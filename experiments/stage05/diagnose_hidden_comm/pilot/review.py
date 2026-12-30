"""Independent check of the trial version of REPORT (PLAN.md, section 6), before any training. Nothing of rt.choice or its test is used.

  python review.py rules     per level: what is reported against what the speaker itself is shown, no leak across a pair, nothing else moves
  python review.py replay    the families without a channel on L15, L21, L31, game by game as recorded downstream (128 pairs each)
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import scratch as sc  # noqa: E402  (puts tools/ on the path)
import report_check as rc  # noqa: E402
import report_trial as rt  # noqa: E402

s5, dn, de, sv = sc.s5, sc.dn, sc.de, sc.s5.sv
SEED0, PAIRS, R = 9_650_000, 8, rt.REPORT
REST = np.delete(np.arange(rt.OBS), np.r_[rc.NEW])


async def rules(level: int) -> dict:
    out = {"level": level}
    async with s5.LevelEnv(level, points=1) as env:
        rule, dev, rng = rt.rule_of(level), env.devices, np.random.default_rng(level)
        gate = [i for i, d in enumerate(dev) if d["g"] is not None and not d["trig"]]
        for mech in ("mech2", "mech1", "none"):
            confs = [c for _, c in s5.eval_set(level, mech, PAIRS * (1 + (mech != "none")), SEED0)]
            view = await de.games(env, de.weights(dn.TEACHERS / s5.VIEW / f"level_{level:02d}.pt"), [s5.lift(c) for c in confs], None)
            step = 2 if mech != "none" else 1
            acts, says = [], []
            for k in range(0, len(confs), step):
                a = view[k + (k // 2) % step]["actions"].astype(int)
                a = np.where(rng.random(a.shape) < .03, rng.integers(0, 10, a.shape), a)
                m = np.where(rng.random(a.shape) < .5, R, rng.integers(0, 7, a.shape))
                acts += [a] * step
                says += [m] * step
            play = lambda M, **kw: rc.raw(env, None, [dict(e, actions=a.tolist(), commActions=m.tolist()) for e, a, m in zip(rc.episodes(env, confs, rule), acts, M)],  # noqa: E731
                                          comm=True, protocol=sv.PROTOCOL, **kw)
            dec = lambda E: [s5.br.decode(e) for e in E]  # noqa: E731
            full, none, off = dec(await play(says, report=True)), dec(await play([np.where(m == R, 0, m) for m in says], report=True)), dec(await play([np.where(m == R, 0, m) for m in says]))
            n = dict(reports=0, wrong=0, unseen=0, hidden=0, frozen=0, moved=0, off=0, legal_differs=0, said_differs=0, compared=0)
            for c, e, q, o in zip(confs, full, none, off):
                obs, T = e["obs"], e["steps"]
                own = [dn.absolute(obs[:, r]) for r in (0, 1)]              # the gates as the speaker is shown them, masks, delays and rule included
                rows = [{g: [i for i in gate if dev[i]["g"] == g] for g in {dev[i]["g"] for i in gate}} for _ in (0, 1)]
                hid = [set(rule[mech][x]["all"]) | set(rule[mech][x]["gates"]) if mech != "none" else set() for x in ("fb", "wg")]
                for m in e["messages"]:
                    if m[2] != R:
                        continue
                    t, r, g, state = m[0] - 1, m[1], m[3], m[5]
                    seen = [own[r][t, i, 3] > .5 for i in rows[r][g] if np.abs(obs[t, r, 218 + 7 * i:225 + 7 * i]).sum() > 0]
                    n["reports"] += 1
                    n["unseen"] += not seen
                    n["wrong"] += bool(seen) and any(bool(x) != bool(state) for x in seen)
                    n["hidden"] += g in hid[r]
                    n["frozen"] += c.is_role_frozen(("fb", "wg")[r], t)
                # REPORTs said and heard change no other number, no other message, no other right to speak
                same = (np.array_equal(obs[..., REST], q["obs"][..., REST]) and np.array_equal(e["states"], q["states"]) and
                        [m for m in e["messages"] if m[2] != R] == q["messages"] and np.array_equal(e["commMask"] & 63, q["commMask"] & 63))
                n["moved"] += not same
                # switch on, nothing reported = switch off, wherever nobody could say a word about a hidden gate
                if not any(hid):
                    n["off"] += not (np.array_equal(q["obs"][..., REST], o["obs"]) and q["messages"] == o["messages"] and np.array_equal(q["commMask"] & 63, o["commMask"]))
            if step == 2:
                for a, b in zip(full[::2], full[1::2]):
                    T = min(a["steps"], b["steps"])
                    for r in (0, 1):
                        d = np.abs(a["obs"][:T, r] - b["obs"][:T, r]).max(1) > 1e-6
                        t = int(np.argmax(d)) if d.any() else T
                        n["compared"] += t
                        n["legal_differs"] += int((a["commMask"][:t, r] != b["commMask"][:t, r]).sum())
                        n["said_differs"] += [m for m in a["messages"] if m[1] == r and m[0] <= t] != [m for m in b["messages"] if m[1] == r and m[0] <= t]
            out[mech] = n
    return out


async def replay(levels=(15, 21, 31)) -> dict:
    out = {}
    for lv in levels:
        async with s5.LevelEnv(lv, points=1) as env:
            for fam in sc.NOCOMM:
                for s in (1, 2):
                    out[f"L{lv} {fam} s{s}"] = sc.same_as_recorded(await sc.play_one(env, lv, fam, s), lv, fam, s)
                    print(lv, fam, s, out[f"L{lv} {fam} s{s}"], flush=True)
    return out


async def main() -> None:
    f = HERE / f"review_{sys.argv[1]}.json"
    if sys.argv[1] == "rules":
        rt.use_groups()
        res = [await rules(lv) for lv in rt.TRIAL]
        for r in res:
            print(json.dumps(r))
    else:
        sc.dt.install(sc.RULES)                               # the rule of the retraining, with the new kernel
        res = await replay([int(x) for x in sys.argv[2:]] or (15, 21, 31))
        f = f.with_stem("_".join([f.stem, *sys.argv[2:]]))
    f.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
