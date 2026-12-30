"""L15 (and L8): why does a policy that wins the conflict games never finish without interference? Replay only.

theta = A of mech2 is the same game as "no interference"; only what the characters are told differs. So the same start is played with
  full   no interference: everything on the map is shown
  fog    mech2, theta A: moving things beyond 6 tiles are not shown, the fog flag (feature 382) is on
  mask   the same things not shown, the flag off
  flag   everything shown, the flag on
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import stage05_train as s5  # noqa: E402

SEED0, N = 9_200_000, 32
DIAG = Path(sys.argv[1])                                     # checkout of claude/stage05-diagnose-comm: its trial/ weights
T = ROOT / "experiments/stage05/teachers_v31"
B = DIAG / "experiments/stage05/diagnose_comm/trial"
WHO = {"N s1": (15, B / "N/s1/no_comm_gru"), "N s2": (15, B / "N/s2/no_comm_gru"), "C s1": (15, B / "C/s1/oracle_comm_gru"),
       "C s2": (15, B / "C/s2/oracle_comm_gru"), "D s1": (15, B / "D/s1/oracle_comm_gru"), "D s2": (15, B / "D/s2/oracle_comm_gru"),
       "L no_comm s1": (15, B / "L/s1/no_comm_gru"), "L no_comm s2": (15, B / "L/s2/no_comm_gru"), "L comm s1": (15, B / "L/s1/oracle_comm_gru"),
       "formal no_comm L15": (15, T / "no_comm_gru"), "formal comm L15": (15, T / "oracle_comm_gru"),
       "formal no_comm L8": (8, T / "no_comm_gru"), "formal comm L8": (8, T / "oracle_comm_gru"), "formal comm L1": (1, T / "oracle_comm_gru")}


def conf(lv, seed, cond):
    js = cs.build_conflict_scenario(lv, "mech2", theta="A", seed=seed).to_js_config()
    if cond == "full":
        return cs.build_conflict_scenario(lv, "none", seed=seed).to_js_config()
    if cond == "mask":
        js.update(fog_enabled=False, mask_remote_partner_signals=True)
    if cond == "flag":
        js["fog_radius_px"] = 1e5
    return js


def end_of(env, e) -> dict:
    S = e["states"]
    st = {i: d for i, d in enumerate(env.devices)}
    on = {}
    for _, _, i, v in e["events"]:
        on[i] = v
    last = 0
    for r in (0, 4):
        P = S[:, [r, r + 1]]
        far = np.flatnonzero(np.hypot(*(P - P[-1]).T) > 96)
        last = max(last, int(far[-1]) + 1 if len(far) else 0)
    return {"outcome": e["outcome"], "steps": e["steps"], "fb": S[-1, :2].round().tolist(), "wg": S[-1, 4:6].round().tolist(), "doors": S[-1, 8:10].round(2).tolist(),
            "still_since": last, "changed": sorted({(st[i]["g"], bool(st[i]["trig"]), int(v)) for i, v in on.items()}, key=str)}


async def main() -> None:
    res, sem = {}, asyncio.Semaphore(4)

    async def level(lv, who):
        async with sem, s5.LevelEnv(lv, points=1) as env:
            res.setdefault(f"devices L{lv}", [{"i": i, "g": d["g"], "type": d["type"], "trig": d["trig"], "x": round(d["x"]), "y": round(d["y"])} for i, d in enumerate(env.devices)])
            for w in who:
                pol = s5.tt.TeacherPolicy.from_checkpoint(WHO[w][1] / f"level_{lv:02d}.pt", device="cpu")
                t, comm = float(pol.metadata["temperature"]), "oracle" in str(WHO[w][1])
                for cond in ("full", "fog", "mask", "flag"):
                    eps = [{"seed": SEED0 + k, "conflict": conf(lv, SEED0 + k, cond), "jitter": s5._jitter_for(lv, SEED0 + k)} for k in range(N)]
                    E = []
                    for k in range(0, N, 16):
                        E += await env.play(s5.at_temperature(pol.actor, t), eps[k:k + 16], comm=comm, greedy=not t, obs=False,
                                            protocol=s5.PROTOCOL_STRICT if comm else None)
                    res[f"{w} | {cond}"] = [end_of(env, e) for e in E]
                print(w, {c: Counter(x["outcome"] for x in res[f"{w} | {c}"]) for c in ("full", "fog", "mask", "flag")}, flush=True)
    by = [(15, [w]) for w in WHO if WHO[w][0] == 15] + [(lv, [w for w in WHO if WHO[w][0] == lv]) for lv in (8, 1)]
    await asyncio.gather(*[level(*x) for x in by])
    (HERE / "l15_none.json").write_text(json.dumps(res) + "\n")

if __name__ == "__main__":
    asyncio.run(main())
