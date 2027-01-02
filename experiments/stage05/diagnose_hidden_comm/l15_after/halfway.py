"""Level 15, frozen teachers: from starts on the reference route (theta = A), does a teacher finish, with everything shown and under each mask?
  python halfway.py TEACHERS FAMILY[,..] OUT.json       8 starts x 16 games x 4 conditions; each game goes on to the end (horizon 700)
Also, as in training, pieces of 48 steps: how far along the route they come (1 = as far as the reference)."""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "tools"))
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

LV, SEED0 = 15, 1_299_541_000


async def family(fam, T):
    pol = tt.TeacherPolicy.from_checkpoint(T / fam / f"level_{LV:02d}.pt", device="cpu")
    temp = float(pol.metadata["temperature"])
    w, comm, out = s5.at_temperature(pol.actor, temp), fam in s5.COMM, {}
    async with s5.LevelEnv(LV) as env:
        ks = np.linspace(0, len(env.starts) - 1, 8).round().astype(int)
        for name, mk in (("none", None), ("mech2 A", lambda s: cs.build_conflict_scenario(LV, "mech2", theta="A", seed=s)), ("mech1", lambda s: cs.build_conflict_scenario(LV, "mech1", tau_priv=0, delayed_role="fb", seed=s))):
            for piece in (False, True):
                rows = []
                for k in ks:
                    st, eps, ccs = env.starts[k], [], []
                    for i in range(16):
                        cc = mk(SEED0 + i) if mk else None
                        e = {"seed": SEED0 + i, "from": st["key"], "t0": st["t0"], "known": env.known(k, cc), **({"conflict": cc.to_js_config()} if cc else {}), **({"maxLen": s5.SHORT} if piece else {})}
                        eps.append(e), ccs.append(cc)
                    E = await env.play(w, eps, comm=comm, greedy=not temp, protocol=s5.PROTOCOL_STRICT if comm else None)
                    left = env.ref["steps"] - st["t0"]
                    gain = [(env.shape.trace(e, st, cc)["route"] - st["t0"]) / max(1, min(s5.SHORT, left)) for e, cc in zip(E, ccs)]
                    rows.append([int(st["t0"]), float(np.mean([e["outcome"] == "success" for e in E])), float(np.mean(np.clip(gain, 0, 1)))])
                out[name + (" piece" if piece else "")] = rows
    return out


async def main():
    F = sys.argv[2].split(",")
    got = dict(zip(F, await asyncio.gather(*[family(f, Path(sys.argv[1])) for f in F])))
    Path(sys.argv[3]).write_text(json.dumps(got))
    for f, g in got.items():
        print(f, "starts", [r[0] for r in g["none"]])
        for c, rows in g.items():
            print("  ", c, [round(r[2 if "piece" in c else 1], 2) for r in rows])


asyncio.run(main())
