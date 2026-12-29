"""The memory of the kernel against everything a character could conclude from its own sight, step by step.

  python beliefs.py --kernel <repo with memory.log> --plays <dir with play_NN.pkl> --out beliefs.json

The kernel must keep a log (memory.log = [[device, state, ...] in view, remembered doors after the step] for every step; a copy of the
kernel, never the one that trains). For each group all hidden states are carried along that agree with every sight so far: which way
round the door is (fixed for a game) and every trigger; a trigger out of view may have changed at any step.

  one door state left      -> the memory must equal it                                       (sure, sure_wrong)
  both left                -> the memory stays as it was (kept) or turns over on the evidence (turned; `_true` = as in the game)

Every character knows which triggers are pressed when the level starts. Here that is what the kernel recorded at the start of this very
game (dev0), not the table that the memory uses; start_differs counts the triggers for which the two differ.
Standard, fixed before the seeds of the final check were opened: sure_wrong = python_differs = start_differs = rule_broken = 0; turned but
not true <= 5 % over all and <= 5 % on every level with 20 or more such steps. Reported besides: the share of games in which a character
remembers a door out of view the wrong way for 20 steps on end since its memory turned over (long_turned), or for any reason (long_any).
Also: teacher_obs._saw_triggers(), given the sights and nothing else, must reproduce the memory (python_differs), so nothing out of
view gets in. And the rule of the engine, door = any trigger pressed, turned round under theta = B (rule_broken).
"""
import argparse
import asyncio
import itertools
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", type=Path, required=True)
ap.add_argument("--plays", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.plays, a.out = a.plays.resolve(), a.out.resolve()
sys.path.insert(0, str(a.kernel.resolve() / "tools"))
os.chdir(a.kernel)
import stage05_train as s5  # noqa: E402
import teacher_obs as to  # noqa: E402


def check(env, g: dict, ep: dict, n: Counter) -> None:
    groups = defaultdict(lambda: ([], []))
    for i, d in enumerate(env.devices):
        if d["g"] is not None:
            groups[int(d["g"])][0 if d["trig"] else 1].append(i)
    kind = {q: ("one trigger" if len(t) == 1 else "several triggers") if t and r else "no pair" for q, (t, r) in groups.items()}
    flips = {int(q) for q in g["cfg"]["conflict"].get("flip_groups", ())} if g["theta"] == "B" else set()
    dev, by = list(ep["dev0"]), defaultdict(list)
    for t, _f, i, v in ep["events"]:
        by[t].append((i, v))
    truth = []
    for t in range(g["steps"]):                            # the observation of step t is taken before the events of step t
        truth.append(list(dev))
        for q, (tr, rc) in groups.items():
            if tr and rc:
                n["rule_checked"] += 1
                n["rule_broken"] += any((any(dev[i] for i in tr) != (q in flips)) != bool(dev[r]) for r in rc)
        for i, v in by[t]:
            dev[i] = v
    long, table = Counter(), {r["device"]: r["on"] for r in s5.br.trigger_starts()[env.level]}
    for role in (0, 1):
        log = ep["memory"][role]["log"]
        assert len(log) == g["steps"], (len(log), g["steps"])
        py, before = {"on": {}, "recv": {}}, {}
        worlds = {q: {(w, *s) for w in (0, 1) for s in itertools.product((0, 1), repeat=len(tr))} for q, (tr, rc) in groups.items() if tr and rc}
        run, begun = Counter(), {}                         # steps on end with a wrong memory; whether it began with a turn of the memory
        for t, (sight, after) in enumerate(log):
            seen = dict(zip(sight[::2], sight[1::2]))
            assert all(bool(truth[t][i]) == bool(v) for i, v in seen.items()), "the log is not what was there"
            after = {int(q): int(v) for q, v in after.items()}
            doors = {q: seen[i] for q, (tr, rc) in groups.items() for i in rc if i in seen}
            now = {q: int(any(seen.get(i) for i in tr)) for q, (tr, _) in groups.items() if any(i in seen for i in tr)
                   and (any(seen.get(i) for i in tr) or all(i in seen for i in tr))}
            py["recv"].update(doors)
            to._saw_triggers(py, now, doors, to.trigger_starts(env.level), t == 0)
            n["python_differs"] += {q: int(v) for q, v in py["recv"].items()} != after
            for q, (tr, rc) in groups.items():
                if q not in worlds:
                    continue
                free = [[int(bool(truth[0][i]))] if t == 0 else [seen[i]] if i in seen else (0, 1) for i in tr]
                n["start_differs"] += t == 0 and role == 0 and sum(bool(truth[0][i]) != bool(table[i]) for i in tr)
                ways = {w[0] for w in worlds[q]} if all(i not in seen for i in rc) else None
                worlds[q] = {(w, *s) for w in {x[0] for x in worlds[q]} for s in itertools.product(*free)
                             if ways is not None or (int(any(s)) ^ w) == doors[q]}
                can = {int(any(s)) ^ w for w, *s in worlds[q]}
                assert can, "no hidden state agrees with what was seen"
                if q in doors:
                    n["door in view"] += 1
                    n["in_view_wrong"] += after[q] != doors[q]
                    run[q] = 0
                elif q in after:
                    k, true = kind[q], int(bool(truth[t][rc[0]]))
                    if len(can) == 1:
                        n[k, "sure"] += 1
                        n[k, "sure_wrong"] += after[q] not in can
                    else:
                        what = "kept" if after[q] == before.get(q) else "turned"
                        n[k, what] += 1
                        n[k, what + "_true"] += after[q] == true
                    if after[q] == true:
                        run[q] = 0
                    else:
                        if run[q] == 0:
                            begun[q] = after[q] != before.get(q)
                        run[q] += 1
                        if run[q] >= 20:
                            long["long_any"] = 1
                            long["long_turned"] = max(long["long_turned"], int(begun[q]))
            before = after
    n.update(long)


async def main() -> None:
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for level in s5.dp.TRAIN_LEVELS:
        if str(level) in res:                              # after an interruption
            continue
        n: Counter = Counter()
        async with s5.LevelEnv(level) as env:
            path = a.plays / f"play_{level:02d}.pkl"
            games = pickle.loads(path.read_bytes()) if path.exists() else []
            for k in range(0, len(games), 8):
                eps = await env.play(None, [dict(g["cfg"], actions=g["actions"]) for g in games[k:k + 8]], comm=False, protocol=None)
                for g, ep in zip(games[k:k + 8], eps):
                    check(env, g, ep, n)
            if not games:                                  # no mechanism on this level: only the rule of the engine
                e = s5.scenario(level, "fog", 0)[0]
                ep = (await env.play(None, [dict(e, actions=env.ref["actions"])], comm=False, protocol=None))[0]
                check(env, {"cfg": e, "theta": "A", "steps": ep["steps"]}, ep, n)
        res[str(level)] = {"games": len(games), "pulleys": len(env.shape.pulleys), **{k if isinstance(k, str) else " / ".join(k): int(v) for k, v in sorted(n.items(), key=str)}}
        print(level, res[str(level)], flush=True)
        a.out.write_text(json.dumps(res, indent=1))


asyncio.run(main())
