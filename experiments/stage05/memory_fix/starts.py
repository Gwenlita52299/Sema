"""Do episodes that start on the way carry the memory, and does a level start as in configs/trigger_starts.json? All 24 levels.

  python starts.py --out starts.json

carried: the reference run under fog from every snapshot, with `known`, ends with the memory of the whole run, for theta = A (the snapshots
are of that game). fresh: dev0 of games played one after another on the same page: both branches of both mechanisms and the fog of training.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import stage05_train as s5  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
KW = {"comm": False, "protocol": None}


async def main() -> None:
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for level in s5.dp.TRAIN_LEVELS:
        if str(level) in res:
            continue
        async with s5.LevelEnv(level) as env:
            fog = s5.scenario(level, "fog", 0)[1]
            js, acts, table = fog.to_js_config(), env.ref["actions"], {r["device"]: r["on"] for r in s5.br.trigger_starts()[level]}
            whole = (await env.play(None, [{"seed": 0, "actions": acts, "conflict": js}], **KW))[0]["memory"]
            cfgs = [{"seed": 0, "from": st["key"], "t0": st["t0"], "actions": acts[st["t0"]:], "conflict": js, "known": env.known(k, fog)}
                    for k, st in enumerate(env.starts)]
            ends = [e for i in range(0, len(cfgs), 8) for e in await env.play(None, cfgs[i:i + 8], **KW)]
            games = [dict(e, conflict=c.to_js_config(), maxLen=12) for m in s5.selection_scenarios(level) if m != "none" for e, c in s5.eval_set(level, m, 8, 1_033_000)]
            games += [dict(e, maxLen=12) for e, _ in (s5.scenario(level, "fog", k) for k in range(4))]
            fresh = await env.play(None, [dict(g, actions=acts[:12]) for g in games], **KW)
        res[str(level)] = {"snapshots": len(ends), "carried_wrong": sum(e["memory"] != whole for e in ends), "fresh": len(fresh),
                           "start_differs": sum(any(bool(e["dev0"][i]) != bool(on) for i, on in table.items()) for e in fresh)}
        print(level, res[str(level)], flush=True)
        a.out.write_text(json.dumps(res, indent=1))


asyncio.run(main())
