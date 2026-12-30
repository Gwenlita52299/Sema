"""The games of the pilot (PLAN.md, sections 2 to 4), after all runs. The two sides need two processes, because REPORT changes the sizes of one.

  python play.py comm            both families with a channel, all conditions   -> games_comm.jsonl.gz
  python play.py nocomm DIR      both families without one; DIR/s1/no_comm_mlp/level_17.pt ... holds L17 and L27   -> games_nocomm.jsonl.gz

Conditions of the evaluation only, off by default; every one of them acts where messages arrive, so a speaker may say and is told what it may:
  muted, no_report, only_report    all / REPORT / everything but REPORT is lost on the way
  flipped                          a REPORT arrives when it did and about the group it did, but open and closed are exchanged
  shuffled                         messages arrive when they did, with the content of others of the same speaker, drawn from all its games
  speech_same, speech_other        a game gets what was said in the game of the next seed, of the same branch or of the other one: REPORTs with the
                                   content they had THERE (the kernel would fill in the truth here), the other messages at their times there
"""
import asyncio
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(ROOT / "tools")]
import report_trial as rt  # noqa: E402

SIDE = sys.argv[1] if Path(sys.argv[0]).name == "play.py" and len(sys.argv) > 1 else "comm"
if SIDE == "comm":
    rt.install()
import trial as tr  # noqa: E402

s5, tt, br, dt = tr.s5, tr.tt, tr.br, tr.dt
LEVELS, SEEDS, SEED0, PAIRS = tuple(rt.TRIAL), (1, 2), 1_299_502_000, 128
COMM, NOCOMM, R = ("oracle_comm", "oracle_comm_gru"), ("no_comm_mlp", "no_comm_gru"), rt.REPORT
SPEECH = ("speech_same", "speech_other")
CONDS = ("normal", "muted", "shuffled", "no_report", "only_report", "flipped", *SPEECH)
EDITS = (
    ("    if (!due.length) return;\n    // Deliver same-tick ACK", "    if (q.trial) due = trialDue(q, due, step);\n    if (!due.length) return;\n    // Deliver same-tick ACK"),
    ("  function strictV3Receive(q, step) {\n", """  // Evaluation only (cfg.trial, ep.hear; off by default): what arrives instead of the messages due now. See pilot/play.py
  function trialDue(q, due, step) {
    var t = q.trial, out = [], i, m;
    for (i = 0; i < due.length; i++) {
      m = due[i];
      if ((t.drop && t.drop.indexOf(m.commId) >= 0) || (t.hear && m.commId === REPORT)) continue;
      if (m.commId === REPORT && t.flip) m.open = 1 - m.open;
      if (m.commId === REPORT && t.reports && t.reports[m.sender].length) {
        var c = t.reports[m.sender][Math.floor(t.rand() * t.reports[m.sender].length)];
        m.group = c[0]; m.open = c[1];
      }
      out.push(m);
    }
    for (i = 0; t.hear && i < t.hear.length; i++) if (t.hear[i][0] === step) out.push({ sender: t.hear[i][1], commId: REPORT, group: t.hear[i][2], open: t.hear[i][3] });
    return out;
  }

  function strictV3Receive(q, step) {
"""),
    ("      if (q && report) { q.report = true;", "      if (q && (cfg.trial || ep.hear)) { q.trial = Object.assign({ hear: ep.hear || null, rand: rng(seed ^ 0x51ab7c3d) }, cfg.trial || {}); }\n"
     "      if (q && cfg.shuffle) { q.shuffle = cfg.shuffle; q.shuffleRand = rng(seed ^ 0x2d3b9e71); q.lv = lv; }\n"
     "      if (q && report) { q.report = true;"))


def kernel() -> str:
    """The kernel with the shuffling of the trials before and the conditions above"""
    here, tr.HERE = tr.HERE, HERE                                # its kernel.patch, cut anew for the present kernel: the same lines, the last one is in EDITS
    try:
        js = tr.patched_kernel()
    finally:
        tr.HERE = here
    for old, new in EDITS:
        assert js.count(old) == 1, old
        js = js.replace(old, new)
    return js


def install() -> None:
    """Every page of this process: the kernel above, the trial's groups and its hiding rule."""
    js, load = kernel(), br.RolloutPool.load

    async def patched(self, i, *a, **kw):
        await load(self, i, *a, **kw)
        await self.pages[i].evaluate(js)
    br.RolloutPool.load = patched
    rt.use_groups()
    dt.install({str(lv): rt.rule_of(lv) for lv in LEVELS})


def extra(cond: str, seen: list[dict]) -> dict:
    """What a condition adds to the configuration of the kernel. seen: the normal games, for shuffling"""
    if cond == "shuffled":
        reports = [[[m[3], m[5]] for r in seen for m in r["messages"] if m[2] == R and m[1] == s] for s in (0, 1)]
        return {"shuffle": tr.pools([{"messages": [m for m in r["messages"] if m[2] != R]} for r in seen]), "trial": {"reports": reports}}
    return {"no_report": {"trial": {"drop": [R]}}, "only_report": {"trial": {"drop": [1, 2, 3, 4, 5]}}, "flipped": {"trial": {"flip": True}}}.get(cond, {})


def with_speech(eps: list[dict], said: dict, other: bool, H: int, pairs: int = PAIRS, shift: int = 1) -> list[dict]:
    out = []
    for e in eps:
        acts, msgs = said[SEED0 + (e["seed"] - SEED0 + shift) % pairs, tr.branch(e["conflict"]) ^ int(other)]
        say = np.vstack([np.where(acts == R, 0, acts), np.zeros((H - len(acts), 2), np.uint8)])
        out.append(dict(e, commActions=say.tolist(), hear=[[m[0], m[1], m[3], m[5]] for m in msgs if m[2] == R]))
    return out


async def play_one(env, level: int, family: str, seed: int, stem: Path, pairs: int = PAIRS) -> list[dict]:
    comm, lines = family in COMM, []
    budget, t_nom = tr.sb._load_frozen_budget(level, tr.T)
    pol = tt.TeacherPolicy.from_checkpoint(stem.with_suffix(".pt"), device="cpu")
    players = {"chosen": (pol.actor, float(pol.metadata["temperature"])), "last": tr.end_weights(family, stem, level)}
    real_play, real_page = env.play, env.pool.run_page
    for m in ("mech2", "none"):
        seen, said = [], {}
        for which, cond in [("chosen", c) for c in (CONDS if comm else CONDS[:1])] + [("last", "normal")]:
            if m == "none" and cond not in ("normal", "muted"):
                continue
            more = extra(cond, seen)

            async def play(w, eps, **kw):
                if cond in SPEECH:
                    eps = with_speech(eps, said, cond == "speech_other", env.H, pairs)
                E = await real_play(w, eps, **kw)
                if (which, cond) == ("chosen", "normal") and comm:
                    said.update({(x["seed"], tr.branch(x["conflict"])): (e["commActions"], e["messages"]) for x, e in zip(eps, E)})
                return E

            async def page(i, w, cfg):
                return await real_page(i, w, {**cfg, **more})
            env.play, env.pool.run_page = play, page
            try:
                res = (await s5.evaluate(env, players[which][0], comm, {m: pairs if m == "none" else 2 * pairs}, SEED0, players[which][1], cut=cond == "muted",
                                         active_budget=budget, t_nom=t_nom, protocol=s5.PROTOCOL_STRICT if comm else None))[m]
            finally:
                env.play, env.pool.run_page = real_play, real_page
            if (which, cond) == ("chosen", "normal"):
                seen = res
            for r in res:
                lines.append({"level": level, "family": family, "train_seed": seed, "weights": which, "cond": cond, "temp": players[which][1], "mech": m, "seed": r["seed"],
                              "theta": r["theta"], "win": bool(r["win"]), "outcome": r["outcome"], "steps": r["steps"],
                              **({"messages": r["messages"]} if (which, cond) == ("chosen", "normal") and comm else {})})
    return lines


async def main() -> None:
    install()
    sem, comm = asyncio.Semaphore(4), SIDE == "comm"

    def stem(lv, fam, s):
        base = HERE / "weights" if comm else Path(sys.argv[2]) if lv in (17, 27) else tr.RETRAIN / "weights"
        return base / f"s{s}/{fam}/level_{lv:02d}"

    async def one(lv, fam, s):
        async with sem, s5.LevelEnv(lv, points=1) as env:
            r = await play_one(env, lv, fam, s, stem(lv, fam, s))
            print("done", lv, fam, s, flush=True)
            return r
    parts = await asyncio.gather(*[one(lv, f, s) for lv in LEVELS for f in (COMM if comm else NOCOMM) for s in SEEDS])
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for p in parts for r in p)
    (HERE / f"games_{SIDE}.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


if __name__ == "__main__":
    asyncio.run(main())
