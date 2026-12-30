"""TRIAL: does the REPORT switch leave everything else alone, and can the other character report in time? (experiments/.../report_trial)

  .venv/bin/python tools/report_check.py --out DIR [--levels 15 17 21 27 31]     one file per level
  .venv/bin/python tools/report_check.py --report DIR

same    Off: the kernel of KERNEL_BEFORE and the present one return the same answer, every field, for `view`, `skill`, the families without a
        channel (under the hiding rule) and a random network with a channel. On: the silent ones with zero columns (report_trial.pad_blob) return the
        same answer, but for the 9 new numbers of the observation, which are all 0.
timing  Games of `view` with the trial's group. Its key presses are played again under the masks and the rule, and the character that is not
        blind says REPORT whenever it may (kernel's own legality and choice). For each pair whose games differ in operations: dec = first operation
        without a counterpart; a report about the group is in time if it is heard at t <= dec (at t + 9 <= dec: 10 steps under way).
        needed = the game with the extra operation; other = the other one. In time for the pair = in at least one of the two.
No weights of a trained family with a channel are read.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np

import diag_message as dm
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import report_trial as rt
import stage05_train as s5

KERNEL_BEFORE = "bca582fd526328daa5fdbc6fa7cb14e6eadc90f6"
SEED_SAME, SEED_TIME, PAIRS = 1_299_513_000, 1_299_514_000, 64
NEW = slice(rt.AT, rt.AT + rt.DIM)


def kernel(commit: str) -> str:
    return subprocess.run(["git", "-C", str(dt.ROOT), "show", f"{commit}:tools/recorder/batch_rollout.js"], capture_output=True, text=True, check=True).stdout


def config(env, episodes, *, comm=False, greedy=False, report=False, protocol=None) -> dict:
    return {"episodes": episodes, "maxSteps": env.H, "greedy": greedy, "obs": True, "obsVersion": 2, "comm": comm, "dagNodes": env.dag,
            "travel": True, **s5.sv.kernel_config(env.level, protocol), **({"report": True} if report else {})}


async def raw(env, w, eps, **kw) -> list[dict]:
    out = []
    for i in range(0, len(eps), 8):
        out += (await env.pool.run_page(0, w, config(env, eps[i:i + 8], **kw)))["episodes"]
    return out


def episodes(env, confs, rule=None, lifted=False) -> list[dict]:
    eps = [{"seed": c.seed, "conflict": (s5.lift(c) if lifted else c).to_js_config(), "jitter": s5._jitter_for(env.level, c.seed)} for c in confs]
    return [dt.with_rule(e, env.devices, rule) for e in eps] if rule else eps


def silent_weights(lv: int) -> dict[str, tuple]:
    """name -> (weights, greedy, plays without masks). With the retrained ones of the levels whose results are to be kept."""
    out = {"view": (*de.weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt"), True)}
    skill = s5.Learner(s5.SKILL)
    skill.load(dt.ROOT / f"experiments/stage05/teachers/skill/level_{lv:02d}.raw.pt")
    out["skill"] = (skill.weights(), False, True)
    for f in dt.FAMILIES:
        for s in (1, 2):
            p = de.D / f"weights/s{s}/{f}/level_{lv:02d}.pt"
            if p.exists():
                out[f"{f}_s{s}"] = (*de.weights(p), False)
        if f"{f}_s1" not in out:
            out[f"{f}_formal"] = (*de.weights(dn.TEACHERS / f / f"level_{lv:02d}.pt"), False)
    return out


async def same(env, pairs=8) -> dict:
    lv, page, rule = env.level, env.pool.pages[0], rt.rule_of(env.level)
    confs = [c for m in ("none", "mech1", "mech2") for _, c in s5.eval_set(lv, m, pairs * (1 + (m != "none")), SEED_SAME)]
    W, new, on, old, bad = silent_weights(lv), {}, {}, {}, []
    noise = s5.br.random_weights_v2(lv, .3)
    talk = dict(comm=True, protocol=s5.sv.PROTOCOL)
    plan = {k: (w, episodes(env, confs, rule, lifted), dict(greedy=g)) for k, (w, g, lifted) in W.items()}
    plan["random_with_channel"] = (noise, episodes(env, confs, rule), talk)
    for k, (w, eps, kw) in plan.items():
        new[k] = await raw(env, w, eps, **kw)
        if k in W:
            on[k] = await raw(env, rt.pad_blob(w), eps, report=True, **kw)
    present = (dt.ROOT / "tools/recorder/batch_rollout.js").read_text()
    await page.evaluate(kernel(KERNEL_BEFORE))
    for k, (w, eps, kw) in plan.items():
        old[k] = await raw(env, w, eps, **kw)
    await page.evaluate(present)
    res = {}
    for k in plan:
        off_same = sum(a == b for a, b in zip(new[k], old[k]))
        res[k] = {"games": len(old[k]), "steps": sum(e["steps"] for e in old[k]), "off_same": off_same}
        if k in W:
            n = 0
            for a, b in zip(on[k], old[k]):
                oa, ob = (s5.br.decode(e)["obs"] for e in (a, b))
                n += ({x: v for x, v in a.items() if x != "obs"} == {x: v for x, v in b.items() if x != "obs"}
                      and np.array_equal(np.delete(oa, np.r_[NEW], 2), ob) and not oa[..., NEW].any())
            res[k]["on_same"] = n
        bad += [k] if off_same < len(old[k]) or res[k].get("on_same", len(old[k])) < len(old[k]) else []
    res["messages_of_random"] = sum(len(e["messages"]) for e in old["random_with_channel"])
    return {"kernel_before": KERNEL_BEFORE, "runs": res, "different": bad}


async def timing(env) -> dict:
    lv, g, rule = env.level, rt.TRIAL[env.level], rt.rule_of(env.level)
    blind = 0 if rule["mech2"]["fb"]["gates"] else 1
    S = [c for _, c in s5.eval_set(lv, "mech2", 2 * PAIRS, SEED_TIME)]
    assert {c.flip_groups for c in S} == {(), (g,)}
    V = await de.games(env, de.weights(dn.TEACHERS / s5.VIEW / f"level_{lv:02d}.pt"), [s5.lift(c) for c in S], None)
    say = [[6, 0], [0, 6]][1 - blind]
    eps = [dict(e, actions=v["actions"].tolist(), commActions=[say] * v["steps"]) for e, v in zip(episodes(env, S, rule), V)]
    R = await raw(env, None, eps, comm=True, report=True, protocol=s5.sv.PROTOCOL)
    assert [(r["outcome"], r["steps"]) for r in R] == [(v["outcome"], v["steps"]) for v in V]
    ops, rows = [dm.ops_of(env, v, g, blind) for v in V], []
    for k in range(0, len(S), 2):
        if any(V[k + i]["outcome"] != "success" for i in (0, 1)):
            continue
        lone = [[t for t in ops[k + i] if not any(abs(t - u) <= 10 for u in ops[k + 1 - i])] for i in (0, 1)]
        if not (lone[0] or lone[1]):
            continue
        i = 0 if not lone[1] or (lone[0] and lone[0][0] <= lone[1][0]) else 1
        dec = lone[i][0]
        heard = [next(([m[0], m[5]] for m in R[k + j]["messages"] if m[2] == rt.REPORT and m[3] == g), None) for j in (i, 1 - i)]
        rows.append({"seed": S[k].seed, "needed": S[k + i].phase_theta, "dec": dec, "heard_needed": heard[0], "heard_other": heard[1],
                     "reports": [sum(m[2] == rt.REPORT for m in R[k + j]["messages"]) for j in (i, 1 - i)]})
    return {"seed0": SEED_TIME, "pairs": PAIRS, "group": g, "teller": ("fb", "wg")[1 - blind], "rows": rows}


def in_time(rows: list[dict], late: int) -> dict:
    ok = lambda r, k: r[k] is not None and r[k][0] + late <= r["dec"]  # noqa: E731
    f = lambda t: float(np.mean([bool(t(r)) for r in rows])) if rows else None  # noqa: E731
    return {"needed": f(lambda r: ok(r, "heard_needed")), "other": f(lambda r: ok(r, "heard_other")),
            "pair": f(lambda r: ok(r, "heard_needed") or ok(r, "heard_other"))}


def report(d: Path) -> None:
    F = [json.loads(f.read_text()) for f in sorted(d.glob("level_*.json"))]
    print("| 关 | 权重 | 局数 | 步数 | 关掉 = 原内核 | 打开并补零 = 原内核 |\n|--:|---|--:|--:|--:|--:|")
    for j in F:
        for k, r in j["same"]["runs"].items():
            if isinstance(r, dict):
                print(f"| {j['level']} | {k} | {r['games']} | {r['steps']} | {r['off_same']} | {r.get('on_same', '—')} |")
    q = lambda v: " / ".join(f"{x:.0f}" for x in np.percentile(v, [10, 50, 90])) if v else "—"  # noqa: E731
    print("\n| 关 / 组 | 说话人 | 可比的对 | 要多拨的那局 | 决定步 P10/中/P90 | 听到（要多拨的局） | 听到（另一局） | 赶得及：要多拨 / 另一局 | **一对至少一局** | 延迟 10 步：要多拨 / 另一局 | **一对至少一局** |")
    print("|---|---|--:|---|---|---|---|---|--:|---|--:|")
    for j in F:
        t, a = j["timing"], j["timing"]["rows"]
        x, y = in_time(a, 0), in_time(a, 9)
        n = {b: sum(r["needed"] == b for r in a) for b in "AB"}
        print(f"| {j['level']} / {t['group']} | {'火娃' if t['teller'] == 'fb' else '水娃'} | {len(a)} | A {n['A']} B {n['B']} | {q([r['dec'] for r in a])} | "
              f"{q([r['heard_needed'][0] for r in a if r['heard_needed']])} | {q([r['heard_other'][0] for r in a if r['heard_other']])} | "
              f"{x['needed']:.0%} / {x['other']:.0%} | {x['pair']:.0%} | {y['needed']:.0%} / {y['other']:.0%} | {y['pair']:.0%} |")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(rt.TRIAL))
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    rt.use_groups()
    a.out.mkdir(parents=True, exist_ok=True)

    async def one(lv):
        async with s5.LevelEnv(lv, points=1) as env:
            res = {"level": lv, "same": await same(env), "timing": await timing(env)}
        (a.out / f"level_{lv:02d}.json").write_text(json.dumps(res))
        print(lv, "different:", res["same"]["different"], flush=True)
    await asyncio.gather(*map(one, a.levels))


if __name__ == "__main__":
    asyncio.run(main())
