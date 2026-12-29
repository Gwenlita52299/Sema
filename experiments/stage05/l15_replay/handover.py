"""L15, no_comm_mlp, masked, no delay: which hidden fact keeps Watergirl on the button of gate 1? Diagnostic seeds only.

  python experiments/stage05/l15_replay/handover.py > handover.json

1. resume: each stuck game is played on from 20 steps after Fireboy got up to the button of gate 5, once with the mask lifted for both.
2. one step: at her steps on the button after that, the same state is seen with the mask, without it, and with the mask but one group of inputs
   put back. The MLP has no memory, so this gives the exact change of what she would do.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)
import stage05_train as s5  # noqa: E402

LEVEL, SEED0, N, WG = 15, 1_031_000, 32, 1


async def main() -> None:
    pol = s5.tt.TeacherPolicy.from_checkpoint(ROOT / f"experiments/stage05/teachers_v31/no_comm_mlp/level_{LEVEL:02d}.pt", device="cpu")
    temp = float(pol.metadata.get("temperature", 0))
    w = s5.at_temperature(pol.actor, temp)
    out = {"temperature": temp, "resume": [], "one_step": {}}
    probs = lambda o: torch.softmax(pol.actor(torch.as_tensor(o, dtype=torch.float32))[0][..., :10] / (temp or 1.0), -1).detach().numpy()  # noqa: E731
    async with s5.LevelEnv(LEVEL) as env:
        page = env.pool.pages[0]
        confs = [c for _, c in s5.eval_set(LEVEL, "mech1", 2 * N, SEED0)][::2]
        jit = [s5._jitter_for(LEVEL, c.seed) for c in confs]
        games = []
        for i in range(0, N, 16):
            games += await env.play(w, [dict(seed=c.seed, conflict=c.to_js_config(), jitter=j) for c, j in zip(confs[i:i + 16], jit[i:i + 16])],
                                    comm=False, greedy=not temp, protocol=None)
        parts = {f"{d['type']} {d['g']} @{int(d['x'])},{int(d['y'])}": list(range(218 + 7 * i, 225 + 7 * i)) for i, d in enumerate(env.devices)}
        parts |= {"other door": [17, 18, 19], "waypoint and stage": list(range(374, 382))}
        for g in sorted({d["g"] for d in env.devices}):
            parts[f"all of group {g}"] = [k for i, d in enumerate(env.devices) if d["g"] == g for k in range(218 + 7 * i, 225 + 7 * i)]
        tv, stay, n_steps, changed, fit = {}, {}, 0, {}, []
        for e, c, j in zip(games, confs, jit):
            p = np.asarray(e["states"])[:e["steps"]]
            up = np.flatnonzero((np.abs(p[:, 0] - 928) < 90) & (p[:, 1] < 140))
            on1 = (np.abs(p[:, 4] - 960) < 48) & (np.abs(p[:, 5] - 476) < 24)
            if e["outcome"] == "success" or not len(up) or not on1[-1]:
                continue
            t0, acts = int(up[0]) + 20, np.asarray(e["actions"])
            lifted = s5.lift(c).to_js_config()
            key = f"hand_{c.seed}"
            await page.evaluate(s5.SAVE_CONFLICT_JS, [dict(seed=0, conflict=c.to_js_config(), jitter=j, actions=acts[:t0].tolist()), env.H, key])
            again = (await env.play(w, [{"seed": c.seed, "conflict": lifted, "from": key, "t0": t0}], comm=False, greedy=not temp, protocol=None))[0]
            row = {"seed": c.seed, "resumed_at": t0, "outcome": again["outcome"], "steps_more": int(again["steps"]), "fb": p[t0, :2].round().tolist()}
            true = (await env.play(None, [dict(seed=c.seed, conflict=lifted, jitter=j, actions=acts.tolist())], comm=False, protocol=None))[0]
            row["same_states"] = bool(np.allclose(np.asarray(true["states"])[:e["steps"]], p, atol=1e-3))
            out["resume"].append(row)
            ts = np.flatnonzero(on1[:-1]) + 1                       # observations taken while she stands there
            ts = ts[ts > t0]
            if not len(ts) or not row["same_states"]:
                continue
            m, u = np.asarray(e["obs"])[ts, WG], np.asarray(true["obs"])[ts, WG]
            pm, pu = probs(m), probs(u)
            n_steps += len(ts)
            taken = np.asarray(e["actions"])[ts].reshape(len(ts), -1)[:, WG].astype(int)
            fit.append(pm[np.arange(len(ts)), taken])              # the offline forward pass must explain the actions played
            for name, dims in {**parts, "everything": list(range(m.shape[1]))}.items():
                x = m.copy()
                x[:, dims] = u[:, dims]
                q = probs(x)
                tv[name] = tv.get(name, 0) + 0.5 * np.abs(q - pm).sum()
                changed[name] = changed.get(name, 0) + int((np.abs(x - m) > 1e-6).any(1).sum())
                stay.setdefault(name, []).append(q.sum(0))
            stay.setdefault("masked", []).append(pm.sum(0))
        out["one_step"] = {"steps": n_steps, "mean_probability_of_action_played": float(np.concatenate(fit).mean()), "mean_change": {k: round(v / n_steps, 3) for k, v in sorted(tv.items(), key=lambda kv: -kv[1])},
                           "steps_where_it_differs": changed, "mean_action_probabilities": {k: (np.sum(v, 0) / n_steps).round(3).tolist() for k, v in stay.items()}}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


asyncio.run(main())
