"""Do the evaluation switches of play.py do what they say, and nothing else? In a process of its own, for the sizes of REPORT. Run by the tests."""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play as p  # noqa: E402

s5, rt, R, SEED = p.s5, p.rt, p.R, 9_655_000
p.SEED0 = SEED


async def main(level: int = 31, pairs: int = 3) -> None:
    async with s5.LevelEnv(level, points=1) as env:              # the kernel as it is
        w, sets = s5.Learner("oracle_comm").weights(), s5.eval_set(level, "mech2", 2 * pairs, SEED)
        rng = np.random.default_rng(1)
        eps = [dict(e, actions=rng.integers(0, 10, (env.H, 2)).tolist()) for e, _ in sets]
        # view's own moves instead of random ones, so that both come near gates
        view = s5.Learner("view")
        rt.pad_state(p.dt.VIEWS / f"level_{level:02d}.raw.pt", Path(sys.argv[1]) / "v.pt")
        view.load(Path(sys.argv[1]) / "v.pt")
        moves = await env.play(view.weights(), [dict(e, conflict=s5.lift(c).to_js_config()) for e, c in sets], comm=False, protocol=None)
        eps = [dict(e, actions=np.vstack([x["actions"], np.zeros((env.H - x["steps"], 2), int)]).astype(int).tolist()) for (e, _), x in zip(sets, moves)]
        rt.use_groups()
        eps = [p.dt.with_rule(e, env.devices, rt.rule_of(level)) for e in eps]
        base = await env.play(w, eps, comm=True, protocol=s5.PROTOCOL_STRICT)
    p.install()
    async with s5.LevelEnv(level, points=1) as env:
        page = env.pool.run_page

        async def go(E, cond="normal", seen=()):
            env.pool.run_page = lambda i, w, cfg: page(i, w, {**cfg, **p.extra(cond, seen)})
            return await env.play(w, E, comm=True, protocol=s5.PROTOCOL_STRICT)
        normal = await go(eps)
        same = lambda a, b: all(np.array_equal(x["obs"], y["obs"]) and x["messages"] == y["messages"] and np.array_equal(x["commActions"], y["commActions"]) for x, y in zip(a, b))  # noqa: E731
        assert same(base, normal)                                # nothing asked for, nothing changed
        said = {(e["seed"], p.tr.branch(e["conflict"])): (x["commActions"], x["messages"]) for e, x in zip(eps, normal)}
        again = [dict(e, commActions=x["commActions"].tolist()) for e, x in zip(eps, normal)]
        got = {c: await go(again, c, normal) for c in p.CONDS if c not in p.SPEECH and c != "muted"}
        kinds = lambda E: {m[2] for x in E for m in x["messages"]}  # noqa: E731
        assert R in kinds(normal) and len(kinds(normal)) > 2
        assert same(normal, got["normal"]) and R not in kinds(got["no_report"]) and kinds(got["only_report"]) == {R}
        heard = lambda x: [m for m in x["messages"] if m[2] == R]  # noqa: E731
        for x, y, z in zip(normal, got["flipped"], got["shuffled"]):
            assert [(*m[:5], 1 - m[5]) for m in heard(x)] == [tuple(m) for m in heard(y)]
            o = slice(rt.AT, rt.AT + rt.SLOTS)
            assert np.array_equal(x["obs"][..., o], -y["obs"][..., o]) and np.array_equal(np.delete(x["obs"], np.r_[o], 2), np.delete(y["obs"], np.r_[o], 2))
            assert [m[:3] for m in heard(x)] == [m[:3] for m in heard(z)] and np.array_equal(x["obs"][..., rt.AT + rt.SLOTS], z["obs"][..., rt.AT + rt.SLOTS])
        assert any(heard(x) != heard(z) for x, z in zip(normal, got["shuffled"]))
        own = await go(p.with_speech(eps, said, False, env.H, pairs, shift=0))                      # its own words: the same game, to the bit
        assert all(np.array_equal(a["obs"], b["obs"]) and sorted(a["messages"]) == sorted(b["messages"]) for a, b in zip(normal, own))   # two messages of one step may be logged the other way round
        other = await go(p.with_speech(eps, said, True, env.H, pairs))
        for e, x in zip(eps, other):
            want = said[SEED + (e["seed"] - SEED + 1) % pairs, 1 - p.tr.branch(e["conflict"])][1]
            assert [list(m) for m in heard(x)] == [list(m) for m in want if m[2] == R and m[0] < x["steps"]]   # the words of there, true or not here
        lies = sum(m[5] != t for x, y in zip(other, normal) for m, t in zip(heard(x), [k[5] for k in heard(y)]))
        print("fine, reports:", sum(len(heard(x)) for x in normal), "not as in one's own game:", lies)


asyncio.run(main(int(sys.argv[2])))
