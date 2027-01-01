"""Is it the content that helps? The families that stand for the channel on the chosen levels, on seeds of the DIAGNOSIS (1_299_502_000, not the final test).
Run from a checkout of the frozen commit, after the final test:  python talk33.py TEACHERS CONFLICT_SET OUT.json
Validate first on the trial's weights, whose games are recorded:  python talk33.py TEACHERS CONFLICT_SET OUT.json --against DIR/pilot

  normal; muted (nothing arrives); flipped (REPORT arrives with open and closed exchanged);
  speech_same / speech_other: a game gets what was said in the game of the next seed, of the same branch / of the other one.
Conditions and their meaning as in pilot/play.py; the kernel changes only in the pages of this process. Description, decides nothing."""
import asyncio
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "tools"))
import batch_rollout as br  # noqa: E402
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

SEED0, PAIRS, R = 1_299_502_000, 128, 6
CONDS = ("normal", "muted", "flipped", "speech_same", "speech_other")
EDITS = (
    ("    if (!due.length) return;\n    // Deliver same-tick ACK", "    if (q.trial) due = trialDue(q, due, step);\n    if (!due.length) return;\n    // Deliver same-tick ACK"),
    ("  function strictV3Receive(q, step) {\n", """  function trialDue(q, due, step) {
    var t = q.trial, out = [], i, m;
    for (i = 0; i < due.length; i++) {
      m = due[i];
      if (t.hear && m.commId === REPORT) continue;
      if (m.commId === REPORT && t.flip) m.open = 1 - m.open;
      out.push(m);
    }
    for (i = 0; t.hear && i < t.hear.length; i++) if (t.hear[i][0] === step) out.push({ sender: t.hear[i][1], commId: REPORT, group: t.hear[i][2], open: t.hear[i][3] });
    return out;
  }

  function strictV3Receive(q, step) {
"""),
    ("      if (q && report) { q.report = true;", "      if (q && (cfg.trial || ep.hear)) q.trial = Object.assign({ hear: ep.hear || null }, cfg.trial || {});\n      if (q && report) { q.report = true;"))


def install() -> None:
    js = (Path.cwd() / "tools/recorder/batch_rollout.js").read_text()
    for old, new in EDITS:
        assert js.count(old) == 1, old
        js = js.replace(old, new)
    load = br.RolloutPool.load

    async def patched(self, i, *a, **kw):
        await load(self, i, *a, **kw)
        await self.pages[i].evaluate(js)
    br.RolloutPool.load = patched


def branch(js: dict) -> int:
    return int(js["phase_theta"] == "B")


async def level(lv: int, fam: str, T: Path) -> dict:
    pol, out, said = tt.TeacherPolicy.from_checkpoint(T / fam / f"level_{lv:02d}.pt", device="cpu"), {}, {}
    async with s5.LevelEnv(lv, points=1) as env:
        real, page = env.play, env.pool.run_page
        for cond in CONDS:
            async def play(w, eps, **kw):
                if cond.startswith("speech"):
                    new = []
                    for e in eps:
                        acts, msgs = said[SEED0 + (e["seed"] - SEED0 + 1) % PAIRS, branch(e["conflict"]) ^ int(cond == "speech_other")]
                        say = np.vstack([np.where(acts == R, 0, acts), np.zeros((env.H - len(acts), 2), np.uint8)])
                        new.append(dict(e, commActions=say.tolist(), hear=[[m[0], m[1], m[3], m[5]] for m in msgs if m[2] == R]))
                    eps = new
                E = await real(w, eps, **kw)
                if cond == "normal":
                    said.update({(x["seed"], branch(x["conflict"])): (e["commActions"], e["messages"]) for x, e in zip(eps, E)})
                return E

            async def run_page(i, w, cfg):
                return await page(i, w, {**cfg, **({"trial": {"flip": True}} if cond == "flipped" else {})})
            env.play, env.pool.run_page = play, run_page
            try:
                out[cond] = (await s5.evaluate(env, pol.actor, True, {"mech2": 2 * PAIRS}, SEED0, float(pol.metadata["temperature"]), cut=cond == "muted", protocol=s5.PROTOCOL_STRICT))["mech2"]
            finally:
                env.play, env.pool.run_page = real, page
    return {c: [[r["seed"], r["theta"], bool(r["win"]), r["outcome"], r["steps"]] for r in rows] for c, rows in out.items()}


async def main() -> None:
    T, S, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    chosen, fams = json.loads(S.read_text())["chosen"]["mech2"], json.loads(S.with_name(S.stem + "_channel.json").read_text())["channel_family"]["mech2"]
    install()
    got = dict(zip(chosen, await asyncio.gather(*[level(lv, fams[str(lv)]["family"], T) for lv in chosen])))
    res = {str(lv): {"family": fams[str(lv)]["family"], "win_rate": {c: float(np.mean([r[2] for r in x])) for c, x in g.items()}, "games": g} for lv, g in got.items()}
    out.write_text(json.dumps({"seed0": SEED0, "pairs": PAIRS, "levels": res}, separators=(",", ":")))
    if "--against" in sys.argv:
        n = bad = 0
        idx = {(lv, res[str(lv)]["family"], c, r[0], r[1]): r for lv, g in got.items() for c, rows in g.items() for r in rows}
        for line in gzip.open(Path(sys.argv[-1]) / "games_comm.jsonl.gz", "rt"):
            g = json.loads(line)
            r = idx.get((g["level"], g["family"], g["cond"], g["seed"], g["theta"])) if (g["train_seed"], g["weights"], g["mech"]) == (1, "chosen", "mech2") else None
            if r:
                n, bad = n + 1, bad + ([g["win"], g["outcome"], g["steps"]] != r[2:])
        print("games of the trial:", n, "different:", bad)
    print({lv: x["win_rate"] for lv, x in res.items()} if "--against" in sys.argv else "written")


asyncio.run(main())
