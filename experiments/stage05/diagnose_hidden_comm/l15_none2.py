"""Second step of l15_none.py: is it the device rows or the way point derived from them, which group? Replay only.

rows / way  the kernel is patched in the page (never on disk): of what `mask` hides, `rows` shows the device rows, `way` lets the way point see all.
show g      as `mask`, but group g is always shown (show door: the partner's door).
hide g      no interference, but group g is told to neither character (conflict.diag of the hiding rule).
"""
import asyncio
import json
import sys

import l15_none as a

s5 = a.s5
KERNEL = (a.ROOT / "tools/recorder/batch_rollout.js").read_text()
for old, new in (("    if (maskRemote) {\n      var other = lv.doors[1 - role];", "    if (maskRemote && !conflict.show_rows) {\n      var other = lv.doors[1 - role];"),
                 ("> fogR) { x[17] = 0; x[18] = 0; x[19] = 0; }", "> fogR && conflict.show_one !== \"door\") { x[17] = 0; x[18] = 0; x[19] = 0; }"),
                 ("if ((!fogTypes || fogTypes[d.typeName]) &&", "if ((!fogTypes || fogTypes[d.typeName]) && conflict.show_one !== d.groupInt &&"),
                 ("        if (maskRemote && Math.hypot(dvx - px, dvy - py) > fogR) continue;", "        if (maskRemote && !conflict.show_way && Math.hypot(dvx - px, dvy - py) > fogR) continue;"),
                 ("      if (memory && maskRemote) sawTriggers(", "      if (memory && maskRemote && !conflict.show_way) sawTriggers(")):
    assert KERNEL.count(old) == 1, old
    KERNEL = KERNEL.replace(old, new)
MAIN = ("N s1", "L no_comm s1", "L no_comm s2", "D s1", "C s1", "formal no_comm L8")


async def main() -> None:
    res, sem = {}, asyncio.Semaphore(4)

    async def one(w):
        lv, path = a.WHO[w]
        async with sem, s5.LevelEnv(lv, points=1) as env:
            await env.pool.pages[0].evaluate(KERNEL)
            res.setdefault(f"dag L{lv}", env.dag)
            pol = s5.tt.TeacherPolicy.from_checkpoint(path / f"level_{lv:02d}.pt", device="cpu")
            t, comm = float(pol.metadata["temperature"]), "oracle" in str(path)
            groups = sorted({d["g"] for d in env.devices if d["g"] is not None})
            for cond in ["full", "mask", "rows", "way"] + ["show door"] + [f"show {g}" for g in groups] + [f"hide {g}" for g in groups]:
                eps = []
                for k in range(a.N):
                    js = a.conf(lv, a.SEED0 + k, "full" if cond[0] in "fh" else "mask")
                    if cond in ("rows", "way"):
                        js["show_" + cond] = True
                    if cond.startswith("show "):
                        js["show_one"] = "door" if cond[5:] == "door" else int(cond[5:])
                    if cond[0] == "h":
                        js["diag"] = {"show": [{str(i): "hide" for i, d in enumerate(env.devices) if d["g"] == int(cond[5:])}] * 2, "poses": {}}
                    eps.append({"seed": a.SEED0 + k, "conflict": js, "jitter": s5._jitter_for(lv, a.SEED0 + k)})
                E = []
                for k in range(0, a.N, 16):
                    E += await env.play(s5.at_temperature(pol.actor, t), eps[k:k + 16], comm=comm, greedy=not t, obs=False, protocol=s5.PROTOCOL_STRICT if comm else None)
                res[f"{w} | {cond}"] = [a.end_of(env, e) for e in E]
                print(w, cond, sum(e["outcome"] == "success" for e in E), flush=True)
            print(w, {c.split(" | ")[1]: sum(x["outcome"] == "success" for x in v) for c, v in res.items() if c.startswith(w + " |")}, flush=True)
    await asyncio.gather(*map(one, MAIN))
    (a.HERE / "l15_none2.json").write_text(json.dumps(res) + "\n")

if __name__ == "__main__":
    asyncio.run(main())
