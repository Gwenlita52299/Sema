"""Level 15: games of one seed on A and B share the dice, so they are one game until somebody is told something else. What differs first? (l15_b/PLAN.md)

  diag_l15_first.py SEED OUT.json"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import diag_l15_b as b

PART = ((0, 12, "own body"), (12, 20, "doors"), (20, 218, "map"), (218, 358, "device"), (358, 374, "message"), (374, 383, "report"), (383, 393, "waypoint"))


def what(d: np.ndarray, devices) -> list[str]:
    out = set()
    for k in np.flatnonzero(d):
        name = next(n for lo, hi, n in PART if lo <= k < hi)
        i = (int(k) - 218) // 7
        out.add(f"device {devices[i]['g']}{' trigger' if devices[i]['trig'] else ' gate'}" if name == "device" else name)
    return sorted(out)


async def main() -> None:
    import diag_l15 as d1
    import play as pp
    kernel = pp.kernel
    pp.kernel = lambda: b.patch(kernel())
    pp.install()
    s5, rt = pp.s5, pp.rt
    s, d1.SEED0 = sys.argv[1], b.SEED0
    q = pp.tt.TeacherPolicy.from_checkpoint(b.E15 / f"diagnose_nocomm/l15_long/weights/s{s}/oracle_comm_gru/level_15.pt", device="cpu")
    t = float(q.metadata["temperature"])
    out = {}
    async with s5.LevelEnv(15, points=1) as env:
        C = d1.confs(s5, 15, 64)
        for cut in (False, True):                          # True: nothing arrives
            G = {}
            for th in "AB":
                eps = [{"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(15, c.seed)} for c in C[th]]
                G[th] = await d1.play(env, s5.at_temperature(q.actor, t), eps, comm=True, protocol=s5.PROTOCOL_STRICT, greedy=not t, cut=cut)
            rows = []
            for x, y in zip(G["A"], G["B"]):
                n = min(x["steps"], y["steps"])
                df = np.abs(x["obs"][:n] - y["obs"][:n]) > 1e-6
                r = {"pull": [next((int(e[0]) for e in z["events"] if env.devices[e[2]]["g"] == 2 and env.devices[e[2]]["trig"]), None) for z in (x, y)],
                     "win": [z["outcome"] == "success" for z in (x, y)]}
                for k, who in enumerate("FW"):
                    at = np.flatnonzero(df[:, k].any(1))
                    act = np.flatnonzero(x["actions"][:n, k] != y["actions"][:n, k])
                    r[who] = {"obs": int(at[0]) if len(at) else None, "what": what(df[at[0], k], env.devices) if len(at) else [], "act": int(act[0]) if len(act) else None,
                              "xy": x["states"][at[0], 4 * k:4 * k + 2].round().tolist() if len(at) else None}
                    com = np.flatnonzero((np.abs(x["obs"][:n, k, 358:383] - y["obs"][:n, k, 358:383]) > 1e-6).any(1))
                    r[who]["heard"] = int(com[0]) if len(com) else None
                rows.append(r)
            out["muted" if cut else "normal"] = rows
            m = lambda v: None if not [z for z in v if z is not None] else round(float(np.median([z for z in v if z is not None])))  # noqa: E731
            print(s, "muted" if cut else "normal", "pulled A/B %", [round(100 * np.mean([r["pull"][j] is not None for r in rows])) for j in (0, 1)], "win", [round(100 * np.mean([r["win"][j] for r in rows])) for j in (0, 1)])
            for who in "FW":
                print("  ", who, "first other input, step", m([r[who]["obs"] for r in rows]), Counter(" + ".join(r[who]["what"]) for r in rows).most_common(4), "place", m([r[who]["xy"][0] for r in rows if r[who]["xy"]]), m([r[who]["xy"][1] for r in rows if r[who]["xy"]]),
                      "| first other word heard", m([r[who]["heard"] for r in rows]), "| first other action", m([r[who]["act"] for r in rows]))
    Path(sys.argv[2]).write_text(json.dumps(out))


if __name__ == "__main__":
    asyncio.run(main())
