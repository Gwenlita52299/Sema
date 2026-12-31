"""Before the training. Reads no win rate.  python check.py plan | formal LEVEL FAMILY OUT | calm FAMILY OUT (in a checkout of the trial, 77f54fc) | diff A B

plan: what the 96 commands of run.py hand to stage05_train.train. formal / calm: a very short run (4 rounds of distillation, 6000 steps) with the options
of run.py, and with those of pilot/calm_train.py, seed 1, level 31; diff: compares every weight. The draws of the scenarios are counted on the way."""
import asyncio
import collections
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
SHORT = dict(max_steps=6000, rounds=4, seed=1, batch=4000)


def captured(cmd: list[str]) -> dict:
    import stage05_train as s5
    got = {}

    async def train(level, family, out, **kw):
        got.update(level=level, family=family, out=str(out), **kw)
        raise KeyboardInterrupt
    real, argv, s5.train, sys.argv = s5.train, sys.argv, train, cmd
    try:
        s5.main()
    except KeyboardInterrupt:
        pass
    finally:
        s5.train, sys.argv = real, argv
    got.pop("log")
    return got


def plan() -> None:
    import dag_pbrs as dp
    import run
    import stage05_train as s5
    refs, seen = json.loads(s5.REFS.read_text()), []
    for side in run.C["sides"]:
        for lv, f in run.jobs(side):
            kw = captured(run.command(lv, f))
            long = refs[str(lv)]["steps"] >= run.C["long_ref_steps"]
            want = dict(level=lv, family=f, max_steps=3.84e6 if long else 1.28e6, seed=0, batch=4000, backplay=True, rounds=18, distill_batch=16000,
                        mix=(("none", .5), ("mech1", .25), ("mech2", .25)), b_practice=None, msg_cost=s5.DEFAULT_MSG_COST, beta_coma=s5.DEFAULT_BETA_COMA,
                        alpha_listen=s5.DEFAULT_ALPHA_LISTEN, alpha_sig=s5.DEFAULT_ALPHA_SIG, out="experiments/stage05/teachers_v33",
                        init=Path(f"experiments/stage05/teachers_v33_bases/view/level_{lv:02d}.raw.pt"))
            assert kw == want, {k: (kw.get(k), want.get(k)) for k in set(kw) | set(want) if kw.get(k) != want.get(k)}
            assert long == (lv in run.C["long_levels"]) and kw["init"].exists()
            seen.append((lv, f))
    assert sorted(seen) == sorted((lv, f) for lv in dp.TRAIN_LEVELS for f in s5.FAMILIES)
    print(f"{len(seen)} runs, 24 levels x 4 families, each once; options as in PLAN.md; long: {run.C['long_levels']}")


def short(s5, level: int, family: str, out: Path, kw: dict) -> None:
    import torch
    n, distilling, real, distill = collections.Counter(), [False], (s5.scenario, s5.paired_scenario), s5.distill
    s5.SCREEN_N = {k: 2 for k in s5.SCREEN_N}

    def scenario(lv, mech, *a, **k):
        n["distillation" if distilling[0] else "training and screening", mech] += 1
        return real[0](lv, mech, *a, **k)

    def paired(lv, mech, *a, **k):
        n["distillation" if distilling[0] else "training and screening", mech] += 1
        return real[1](lv, mech, *a, **k)

    async def counted(*a, **k):
        distilling[0] = True
        await distill(*a, **k)
        distilling[0] = False
    s5.scenario, s5.paired_scenario, s5.distill = scenario, paired, counted
    tmp = Path(tempfile.mkdtemp())
    asyncio.run(s5.train(level, family, tmp, log=lambda s: None, **kw))
    got = {p.name: torch.load(p, map_location="cpu", weights_only=False) for p in sorted((tmp / family).glob("*.pt"))}
    meta = got[f"level_{level:02d}.pt"]["metadata"]
    print(level, family, {k: meta.get(k) for k in ("mix", "distill", "b_practice", "max_steps", "seed", "scenario_rule")})
    print("draws:", {f"{a}: {b}": v for (a, b), v in sorted(n.items())})
    torch.save({k: {x: v[x] for x in ("actor", "critic", "norm", "actor_state_dict", "critic_state_dict") if x in v} for k, v in got.items()}, out)


def formal(level: str, family: str, out: str) -> None:
    import run
    import stage05_train as s5
    kw = captured(run.command(int(level), family))
    for k in ("level", "family", "out"):
        kw.pop(k)
    short(s5, int(level), family, Path(out), {**kw, **SHORT})


def calm(family: str, out: str) -> None:
    sys.path.insert(0, str(ROOT / "experiments/stage05/diagnose_hidden_comm/pilot"))
    import calm_train
    import report_trial as rt
    rt.install()
    import diag_train as dt
    rt.use_groups()
    calm_train.calm(dt.s5)
    dt.install({"31": rt.rule_of(31)})
    init = Path(tempfile.mkdtemp()) / "level_31.raw.pt"
    rt.pad_state(dt.VIEWS / init.name, init)
    short(dt.s5, 31, family, Path(out), {**SHORT, "init": init})


def diff(a: str, b: str) -> None:
    import torch
    x, y = torch.load(a, weights_only=False), torch.load(b, weights_only=False)

    def flat(d, p=""):
        return {q: v for k, w in d.items() for q, v in flat(w, f"{p}/{k}").items()} if isinstance(d, dict) else {p: d}
    x, y = flat(x), flat(y)
    assert set(x) == set(y) and x
    wrong = [k for k in x if not (torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k])]
    print(f"{len(x)} entries, {len(wrong)} differ {wrong[:5]}")
    assert not wrong


if __name__ == "__main__":
    {"plan": plan, "formal": formal, "calm": calm, "diff": diff}[sys.argv[1]](*sys.argv[2:])
