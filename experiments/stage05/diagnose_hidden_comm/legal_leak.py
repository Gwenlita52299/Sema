"""Does what may be said tell a character the state that the rule hides from it? Pinned kernel against kernel.patch. Replay only.

The same presses are played in both games of a pair (mech2: theta A and B; mech1: tau 0 and 80). Up to the first step at which anything in
the blind character's own observation differs, it counts the steps at which NEED or HOLD is allowed in one game and not in the other.
"""
import asyncio
import json
import sys

import numpy as np

import trial as t

s5, SEED0, N = t.s5, 9_260_000, 32


async def main() -> None:
    rule, js, res = json.loads((t.RETRAIN / "rule.json").read_text())["levels"], t.patched_kernel(), {}
    async with asyncio.TaskGroup() as g:
        async def one(lv):
            async with s5.LevelEnv(lv, points=1) as env:
                pol = s5.tt.TeacherPolicy.from_checkpoint(t.T / "no_comm_gru" / f"level_{lv:02d}.pt", device="cpu")
                w, greedy = s5.at_temperature(pol.actor, float(pol.metadata["temperature"])), not float(pol.metadata["temperature"])
                for m in t.UNITS[lv]:
                    sets = [t.dt.with_rule(e, env.devices, rule[str(lv)]) for e, _ in s5.eval_set(lv, m, 2 * N, SEED0)]
                    base = await env.play(w, sets, comm=False, greedy=greedy, obs=False, protocol=None)
                    # the game of the other branch gets the presses of this one
                    eps = [dict(sets[k ^ o], actions=base[k]["actions"].tolist()) for k in range(len(sets)) for o in (0, 1)]
                    for name in ("pinned", "patched"):
                        if name == "patched":
                            await env.pool.pages[0].evaluate(js)
                        E = []
                        for i in range(0, len(eps), 16):
                            E += await env.play(None, eps[i:i + 16], comm=True, protocol=s5.PROTOCOL_STRICT)
                        n = bad = games = 0
                        for a, b, k in zip(E[::2], E[1::2], range(len(sets))):
                            blind = [r for r in (0, 1) if sets[k]["conflict"]["diag"]["show"][r]]
                            hit = 0
                            for r in blind:
                                T = min(a["steps"], b["steps"])
                                same = (np.abs(a["obs"][:T, r] - b["obs"][:T, r]) < 1e-6).all(1)
                                stop = int(np.argmin(same)) if not same.all() else T          # up to the first thing it can notice
                                d = ((a["commMask"][:stop, r] ^ b["commMask"][:stop, r]) & 0b110) != 0
                                n, bad, hit = n + stop, bad + int(d.sum()), hit or bool(d.any())
                            games += hit
                        res[f"L{lv} {m} {name}"] = {"steps": n, "differ": bad, "games": games, "of": len(sets)}
                        print(f"L{lv} {m} {name}", res[f"L{lv} {m} {name}"], flush=True)
        for lv in t.UNITS:
            g.create_task(one(lv))
    (t.HERE / "legal_leak.json").write_text(json.dumps(res, indent=1) + "\n")

if __name__ == "__main__":
    asyncio.run(main())
