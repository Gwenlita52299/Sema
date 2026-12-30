"""The trial of plan2.md: under the hiding rule, can the families with a channel, trained from `view` as in the formal training, learn theta = B?

  python scratch.py check                        before training (plan2.md, section 5)
  python scratch.py run LEVEL FAMILY SEED        one run
  python scratch.py all LEVEL:FAMILY:SEED ...    these runs, 4 at a time; finished ones are skipped
  python scratch.py play                         the games on the seeds of diag_retrain_eval, after all runs
  python scratch.py probe                        section 4: is anything said, does the listener use it
"""
import asyncio
import gzip
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trial as tr  # noqa: E402  (puts tools/ on the path)
import diag_message as dm  # noqa: E402
import diag_nocomm as dn  # noqa: E402
import diag_retrain_eval as de  # noqa: E402
import diag_train as dt  # noqa: E402

s5, tt = tr.s5, tr.tt
OUT, COMM, NOCOMM = HERE / "scratch", ("oracle_comm", "oracle_comm_gru"), dt.FAMILIES
LEVELS, SEEDS, SEED0, PAIRS, PROBE_SEED0, PROBE_PAIRS = (21, 31, 9), (1, 2), de.SEED0, de.PAIRS, 9_400_000, 64
RULES = json.loads((tr.RETRAIN / "rule.json").read_text())["levels"]
CONDS = ("normal", "muted", "shuffled", "speech_same", "speech_other")


def stem(level: int, family: str, seed: int, out: Path = OUT) -> Path:
    return (out if family in COMM else tr.RETRAIN / "weights") / f"s{seed}" / family / f"level_{level:02d}"


# ---------------------------------------------------------------- training
async def train(level: int, family: str, seed: int, out: Path, steps: float = 8e5, rounds: int = 18) -> dict:
    """s5.train as diag_train.py calls it. The weights after distillation and at every screening are kept beside it."""
    assert "teachers_v31" not in str(out.resolve())
    kept, distill, evaluate = [], s5.distill, s5.evaluate

    async def distill_and_keep(ln, *a, **kw):
        await distill(ln, *a, **kw)
        kept.append({k: v.clone() for k, v in ln.actor.state_dict().items()})

    async def evaluate_and_keep(env, actor, comm, n, seed0, temperature, **kw):
        if seed0 == s5.EVAL_SEED0 and temperature == s5.TEMPERATURES[0]:
            kept.append({k: v.clone() for k, v in actor.state_dict().items()})       # merged: reads raw observations
        return await evaluate(env, actor, comm, n, seed0, temperature, **kw)
    s5.distill, s5.evaluate = distill_and_keep, evaluate_and_keep
    try:
        res = await s5.train(level, family, out / f"s{seed}", max_steps=steps, seed=seed, batch=4000, rounds=rounds,
                             init=dt.VIEWS / f"level_{level:02d}.raw.pt", log=lambda s: print(s, flush=True))
    finally:
        s5.distill, s5.evaluate = distill, evaluate
    torch.save(kept, out / f"s{seed}" / family / f"level_{level:02d}.steps.pt")
    return res


async def run(level: int, family: str, seed: int) -> None:
    assert level in LEVELS and family in COMM and seed in SEEDS
    res = await train(level, family, seed, OUT)
    stem(level, family, seed).with_suffix(".done").write_text(json.dumps(res))


def run_all(names: list[str]) -> int:
    jobs = [(int(a), b, int(c)) for a, b, c in (n.split(":") for n in names)]
    todo, going, bad = [j for j in jobs if not stem(*j).with_suffix(".done").exists()], [], []
    print(time.strftime("%H:%M:%S"), len(todo), "runs to do", flush=True)
    while todo or going:
        while todo and len(going) < 4:
            j = todo.pop(0)
            stem(*j).parent.mkdir(parents=True, exist_ok=True)
            going.append((subprocess.Popen([sys.executable, __file__, "run", *map(str, j)], stdout=stem(*j).with_suffix(".log").open("w"), stderr=subprocess.STDOUT), j))
            print(time.strftime("%H:%M:%S"), "start", j, flush=True)
        time.sleep(5)
        for p, j in list(going):
            if p.poll() is not None:
                going.remove((p, j))
                bad += [j] if p.returncode else []
                print(time.strftime("%H:%M:%S"), "end", j, "exit", p.returncode, flush=True)
    print(time.strftime("%H:%M:%S"), "ended, failed:", bad, flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------- games
def chosen(p: Path):
    pol = tt.TeacherPolicy.from_checkpoint(p.with_suffix(".pt"), device="cpu")
    return pol.actor, float(pol.metadata["temperature"])


def with_speech(eps: list[dict], said: dict, other: bool, H: int, pairs: int = PAIRS) -> list[dict]:
    """Every game gets all that was said in the game of the next seed: of the same branch, or of the other one. Movement stays free."""
    out = []
    for e in eps:
        say = said[SEED0 + (e["seed"] - SEED0 + 1) % pairs, tr.branch(e["conflict"]) ^ int(other)]
        out.append(dict(e, commActions=np.vstack([say, np.zeros((H - len(say), 2), np.uint8)]).tolist()))
    return out


async def play_one(env, level: int, family: str, seed: int, pairs: int = PAIRS, stem_: Path | None = None) -> list[dict]:
    comm, st, lines = family in COMM, stem_ or stem(level, family, seed), []
    budget, t_nom = tr.sb._load_frozen_budget(level, tr.T)
    real_play, real_page, players = env.play, env.pool.run_page, {"chosen": chosen(st), "last": tr.end_weights(family, st, level)}
    for m in ("mech2", "none"):
        seen, said = [], {}
        for which, cond in [("chosen", c) for c in (CONDS if comm else CONDS[:1])] + [("last", "normal")]:
            if m == "none" and cond not in ("normal", "muted"):
                continue

            async def play(w, eps, **kw):
                if cond.startswith("speech"):
                    eps = with_speech(eps, said, cond == "speech_other", env.H, pairs)
                E = await real_play(w, eps, **kw)
                if (which, cond) == ("chosen", "normal") and comm:
                    said.update({(x["seed"], tr.branch(x["conflict"])): e["commActions"] for x, e in zip(eps, E)})
                return E
            pool = tr.pools(seen) if cond == "shuffled" else None

            async def page(i, w, cfg):
                return await real_page(i, w, dict(cfg, shuffle=pool) if pool else cfg)
            env.play, env.pool.run_page = play, page
            try:
                actor, temp = players[which]
                res = (await s5.evaluate(env, actor, comm, {m: pairs if m == "none" else 2 * pairs}, SEED0, temp, cut=cond == "muted", active_budget=budget,
                                         t_nom=t_nom, protocol=s5.PROTOCOL_STRICT if comm else None))[m]
            finally:
                env.play, env.pool.run_page = real_play, real_page
            if (which, cond) == ("chosen", "normal"):
                seen = res
            lines += [{"level": level, "family": family, "train_seed": seed, "weights": which, "cond": cond, "temp": temp, "mech": m, "seed": r["seed"],
                       "theta": r["theta"], "win": bool(r["win"]), "outcome": r["outcome"], "steps": r["steps"], "msgs": r["msgs"]} for r in res]
    return lines


def recorded(level: int, family: str, seed: int):
    f = tr.RETRAIN / f"{'eval_l21' if level == 21 else 'eval'}/mech2_{level:02d}.json"
    if not f.exists():
        return None
    return [(b, o, n) for b, o, n, _ in json.loads(f.read_text())["players"][f"{family} s{seed} rule"]]


async def everywhere(work, families) -> list:
    sem = asyncio.Semaphore(4)

    async def one(lv, fam, s):
        async with sem, s5.LevelEnv(lv, points=1) as env:
            r = await work(env, lv, fam, s)
            print("done", lv, fam, s, flush=True)
            return r
    return await asyncio.gather(*[one(lv, f, s) for lv in LEVELS for f in families for s in SEEDS])


def same_as_recorded(rows: list[dict], level: int, family: str, seed: int) -> bool | None:
    rec = recorded(level, family, seed)
    return None if rec is None else [(r["theta"], r["outcome"], r["steps"]) for r in rows if (r["mech"], r["weights"], r["cond"]) == ("mech2", "chosen", "normal")] == rec


async def play_all() -> None:
    lines = []
    for part in await everywhere(play_one, COMM + tuple(NOCOMM)):
        k = part[0]
        if k["family"] in NOCOMM:
            same = same_as_recorded(part, k["level"], k["family"], k["train_seed"])
            print("as downstream:", k["level"], k["family"], k["train_seed"], same, flush=True)
            assert same is not False
        lines += part
    (HERE / "scratch_games.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines).encode(), mtime=0))


# ---------------------------------------------------------------- where it gets stuck
def hidden_group(level: int) -> tuple[int, int]:
    """(who is not told, the group whose state it is not told) in mech2"""
    r = RULES[str(level)]["mech2"]
    who = 0 if r["fb"]["gates"] else 1
    (g,), other = r[("fb", "wg")[who]]["gates"], r[("wg", "fb")[who]]
    assert not other["gates"] and not other["all"]
    return who, g


async def probe_weights(env, level: int, w, temp: float, pairs: int = PROBE_PAIRS) -> list[dict]:
    who, g = hidden_group(level)
    sets = s5.eval_set(level, "mech2", 2 * pairs, PROBE_SEED0)
    confs, eps = [c for _, c in sets], [e for e, _ in sets]

    async def play(E, **kw):
        out = []
        for i in range(0, len(E), 16):
            out += await env.play(w, E[i:i + 16], comm=True, greedy=not temp, protocol=s5.PROTOCOL_STRICT, **kw)
        return out
    zero = np.zeros((env.H, 2), int)
    free = await play(eps, obs=False)
    silent = await play([dict(e, commActions=zero.tolist()) for e in eps], obs=False)
    clear = []                                               # the silent games again, seen without a mask: when could NEED g be said
    again = [dict(e, conflict=s5.lift(c).to_js_config(), actions=x["actions"].tolist()) for e, c, x in zip(eps, confs, silent)]
    for i in range(0, len(again), 16):
        clear += await env.play(None, again[i:i + 16], comm=False, obs=True, protocol=None)
    assert [(x["outcome"], x["steps"]) for x in clear] == [(x["outcome"], x["steps"]) for x in silent]
    can, asked = [], []
    for e, c, x in zip(eps, confs, clear):
        t = next((k for k, r in enumerate(dm.requests(env, c, 1 - who, x, x["steps"])) if r[0] == g), None)
        say = zero.copy()
        if t is not None:
            say[t, 1 - who] = 1
        can.append(t)
        asked.append(dict(e, commActions=say.tolist()))
    told = await play(asked, obs=False)
    rows = []
    for c, t, f, q, a in zip(confs, can, free, silent, told):
        ops = [dm.ops_of(env, x, g, who) for x in (f, q, a)]
        end = ops[0][0] if ops[0] else f["steps"]
        rows.append({"theta": c.phase_theta, "seed": c.seed, "win": [x["outcome"] == "success" for x in (f, q, a)], "ops": ops, "can": t,
                     "said": [[int(s), int(cid), int(gr)] for s, sender, cid, gr, _ in f["messages"] if sender == 1 - who],
                     "before": int(end), "heard": any(sender == 1 - who and cid == 1 and gr == g for _, sender, cid, gr, _ in a["messages"])})
    return rows


async def probe_run(env, level: int, family: str, seed: int) -> list[dict]:
    st, out = stem(level, family, seed), []
    kept = torch.load(st.with_suffix(".steps.pt"), map_location="cpu", weights_only=False)
    js = json.loads(st.with_suffix(".json").read_text())
    hist, ln = js["history"], s5.Learner(family)
    assert len(kept) == len(hist) + 1
    cases = [("蒸馏后", 0, hist[0]["temp"])] + [(f"{h['steps'] / 1e4:.0f} 万步", h["steps"], h["temp"]) for h in hist]
    for i, (name, steps, temp) in enumerate(cases):
        ln.actor.load_state_dict(kept[i])
        actor = s5.merged(ln.actor, ln.k, ln.c) if i == 0 else ln.actor
        out.append({"level": level, "family": family, "train_seed": seed, "at": name, "group": hidden_group(level)[1], "steps": steps, "temp": temp,
                    "rows": await probe_weights(env, level, s5.at_temperature(actor, temp), temp)})
    actor, temp = chosen(st)
    out.append({"level": level, "family": family, "train_seed": seed, "at": "选中", "group": hidden_group(level)[1], "steps": js["selection"]["steps"], "temp": temp,
                "rows": await probe_weights(env, level, s5.at_temperature(actor, temp), temp)})
    return out


async def probe_all() -> None:
    parts = [x for p in await everywhere(probe_run, COMM) for x in p]
    (HERE / "scratch_probe.json.gz").write_bytes(gzip.compress(json.dumps(parts, separators=(",", ":")).encode(), mtime=0))


# ---------------------------------------------------------------- before training
def same_state(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same_state, a, b))
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


async def check() -> int:
    ok = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for fam in NOCOMM:
            other = subprocess.Popen([sys.executable, str(tr.ROOT / "tools/diag_train.py"), "--rule", str(tr.RETRAIN / "rule.json"), "--level", "31", "--family", fam,
                                      "--seed", "1", "--steps", "8000", "--rounds", "2", "--out", str(d / "theirs")], stdout=subprocess.DEVNULL)
            await train(31, fam, 1, d / "mine", steps=8000, rounds=2)
            assert other.wait() == 0
            a, b = (torch.load(d / x / "s1" / fam / "level_31.last.pt", map_location="cpu", weights_only=False) for x in ("mine", "theirs"))
            ok.append(same_state(a["actor"], b["actor"]) and same_state(a["critic"], b["critic"]))
            print(f"short training of {fam}: same weights as diag_train.py: {ok[-1]}", flush=True)
    for lv in (9, 31):
        async with s5.LevelEnv(lv, points=1) as env:
            for fam in NOCOMM:
                for s in SEEDS:
                    ok.append(same_as_recorded(await play_one(env, lv, fam, s), lv, fam, s) is True)
                    print(f"L{lv} {fam} seed {s}: 256 games as recorded downstream: {ok[-1]}", flush=True)
    print("PASSED" if all(ok) else "FAILED", flush=True)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "all":
        sys.exit(run_all(rest))
    tr.install()
    if what == "run":
        asyncio.run(run(int(rest[0]), rest[1], int(rest[2])))
    elif what == "check":
        sys.exit(asyncio.run(check()))
    else:
        asyncio.run({"play": play_all, "probe": probe_all}[what]())
