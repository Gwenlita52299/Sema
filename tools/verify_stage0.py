"""Stage 0 acceptance on the real game (docs/ARCHITECTURE_V3.md 3.1 and part 7, row "Stage 0"). 24 training levels only.

  .venv/bin/python tools/verify_stage0.py                  the acceptance run; exit code 0 only if every line passes
  .venv/bin/python tools/verify_stage0.py --groups 24 --only pairs     a sample while developing: never exit code 0

 a  exactly 200 groups over all 24 levels. Reference: a fresh load of the level, replayed from t = 0 to T. Control:
    another fresh load, played to t, saved, usually led astray (other actions that move boxes, levers, ...), restored,
    then the same suffix t -> T. Every frame of the suffix is compared: all bodies, joints, both characters, doors and
    devices. Positions must differ by 0.000 px, everything else (states, events, outcome) must be identical.
    Plus the fixed level 4 case (box on the pulley), and the shortened frames of the batch rollout against normal ones.
 b  the prefixes really use the devices: groups and device types covered
 c  16 concurrent pages, 12 full physics frames per step and the policy network in the page: >= 30,000 steps/s wall clock
 d  chained jumps on the levels with pools in a row: 0 times locked by prohibitJump, and the later jumps leave the ground
 e  real wins and deaths: the episode ends with the step in which the engine decides it, 0 steps or inferences after
 f  no holdout level was opened

Results: results/stage0/verify_stage0.json and .md (not in git).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import ccg10  # noqa: E402
import sidecar_events as se  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage0"
REFS = ROOT / "configs" / "stage0" / "ref_actions.json"
PROBE_JS = Path(__file__).with_name("recorder") / "stage0_probe.js"
GROUPS, MIN_STEPS_PER_S, PAGES = 200, 30_000, 16
DEVICE_TYPES = sorted({d["type"] for lv in se.TRAIN_LEVELS for d in se.load_sidecar(lv)["devices"]})

# ------------------------------------------------------------------ actions

MACROS = ([0], 1), ([1], 4), ([2], 4), ([3], 1), ([4], 1), ([5], 1), ([6], 2), ([7], 2), ([8], 1.5), ([9], 1.5), \
    ([1, 6], 2), ([2, 7], 2)


def biased(rng: np.random.Generator, n: int) -> list[int]:
    """Random play that gets around: one movement held for 1-6 steps, then another."""
    p = np.array([m[1] for m in MACROS], float)
    out: list[int] = []
    while len(out) < n:
        out += MACROS[rng.choice(len(MACROS), p=p / p.sum())][0] * int(rng.integers(1, 7))
    return out[:n]


def pair_up(a: list[int], b: list[int]) -> list[list[int]]:
    return [[int(x), int(y)] for x, y in zip(a, b)]


def plan_group(i: int, refs: dict) -> dict:
    """Group i: level, prefix, suffix and the detour taken between saving and restoring (none for one group in five)."""
    rng = np.random.default_rng(90_000 + i)
    level = se.TRAIN_LEVELS[i % len(se.TRAIN_LEVELS)]
    ref = refs[str(level)]["actions"]
    n, turn = len(ref), i // len(se.TRAIN_LEVELS)
    k = int(rng.integers(15, 41))
    if turn == 0:                                          # up to and including the end of the reference episode
        t = max(1, n - k)
        kind, prefix, suffix = "to_the_end", ref[:t], ref[t:]
    elif turn % 3 == 1:
        t = int(rng.integers(n // 4, max(n // 4 + 1, n - k)))
        kind, prefix, suffix = "reference", ref[:t], ref[t:t + k]
    elif turn % 3 == 2:                                    # leaves the reference at t
        t = int(rng.integers(n // 4, n - 3))
        kind, prefix, suffix = "reference_then_random", ref[:t], pair_up(biased(rng, k), biased(rng, k))
    else:                                                  # leaves it before t
        t0, m = int(rng.integers(n // 5, n - 3)), int(rng.integers(5, 25))
        kind, prefix, suffix = "random", ref[:t0] + pair_up(biased(rng, m), biased(rng, m)), pair_up(biased(rng, k), biased(rng, k))
    astray, how = [], "none"
    if i % 5 != 4:
        d = int(rng.integers(15, 61))
        astray, how = pair_up(biased(rng, d), biased(rng, d)), "random"
        if i % 3 and kind != "random":                     # on along the reference, where the devices are, then random
            astray, how = ref[len(prefix):len(prefix) + d] + astray, "reference_then_random"
    return {"group": i, "level": level, "kind": kind, "prefix": prefix, "suffix": suffix, "astray": astray, "astray_kind": how}


# ------------------------------------------------------------------ in the page

# How long the prefix lives: tried with the batch rollout on a page of its own, so the compared pages stay untouched.
LIVES_JS = "a => { const e = window.__semaBatchRollout(null, {episodes: [{seed: 0, actions: a}], maxSteps: a.length}).episodes[0]; return [e.outcome, e.steps]; }"

REFERENCE_JS = """([prefix, suffix]) => {
  const P = window.__semaProbe, use = new P.Usage(), rec = new P.Recorder();
  const a = P.play(prefix, null, use), before = use.list();
  rec.add();
  const b = P.play(suffix, rec, use);
  return { prefix: a, end: b, rec: rec.done(), used_prefix: before, used: use.list() };
}"""

CONTROL_JS = """([prefix, astray, suffix]) => {
  const P = window.__semaProbe, N = window.__semaSnapshot, rec = new P.Recorder();
  const a = P.play(prefix, null, null);
  N.save("t");
  let off = null, moved = [];
  if (astray.length) { const u = new P.Usage(); off = P.play(astray, null, u); moved = u.list(); }
  N.load("t");
  const left = N.compare(N.get("t"));
  rec.add();
  const b = P.play(suffix, rec, null);
  N.drop("t");
  return { prefix: a, off, moved, left, end: b, rec: rec.done() };
}"""

# Level 4: Watergirl jumps left over the box; saved. She jumps back and pushes the box onto the pulley; restored. Then
# RIGHT for 240 frames must push the box to the wall, as on a page where she never went back.
LEVEL4_JS = """astray => {
  const P = window.__semaProbe, N = window.__semaSnapshot, C = window.__semaClock, s = P.level(), rec = new P.Recorder();
  const box = s.objects.find(o => o.options.type === "box");
  const run = (plan) => plan.forEach(([k, n]) => { P.keys(0, k); C.stepNoRender(n); });
  run([[2, 14], [3, 4], [2, 30], [0, 40]]);
  N.save("4");
  let detour = null;
  if (astray) { run([[4, 8], [5, 4], [4, 40], [2, 114]]); detour = [box.sprite.x, box.sprite.y]; }
  N.load("4");
  rec.add();
  P.keys(0, 4);
  for (let i = 0; i < 240; i++) { C.stepNoRender(1); rec.add(); }
  P.keys(0, 0);
  return { rec: rec.done(), box: [box.sprite.x, box.sprite.y], detour };
}"""

FAST_JS = """runs => {
  const P = window.__semaProbe, N = window.__semaSnapshot;
  N.save("0");
  const out = runs.map(steps => {
    const a = new P.Recorder(), b = new P.Recorder(), u = new P.Usage();
    N.load("0");
    const x = P.play(steps, a, u);
    N.load("0");
    const y = P.playFast(steps, b);
    return { normal: x, fast: y, a: a.done(), b: b.done(), used: u.list() };
  });
  N.load("0"); N.drop("0");
  return out;
}"""

# Chains of jumps from many places along the reference episode; also a chain with the key held all the time, which must
# be caught (it is the fault that CCG-10 removes).
JUMP_JS = """([ref, every, chains]) => {
  const P = window.__semaProbe, N = window.__semaSnapshot, sum = () => ({ tries: 0, locked: 0, not_fired: 0, again: 0, again_up: 0, again_ceiling: 0, again_died: 0, crossed: 0 });
  const got = { ccg10: sum(), reference: sum(), held: sum() };
  const count = (to, j) => j.list().forEach(w => {
    to.crossed += w.crossed;
    w.tries.forEach(t => { to.tries++; to.locked += t.locked; to.not_fired += !t.fired;
      if (t.again) { to.again++; to.again_up += t.rise >= 8; const low = t.rise < 8 && t.fired; to.again_died += low && t.died; to.again_ceiling += low && !t.died && t.head; } });
  });
  const j0 = new P.Jumps(), held = { l: Array(6).fill(3), r: Array(6).fill(5) };
  for (let t = 0; t < ref.length; t += every) {
    N.save("j");
    for (const c of chains) {
      N.load("j");
      const j = new P.Jumps(); P.play(c, null, null, j); count(got.ccg10, j);
    }
    for (const h of [held.l, held.r]) {                    // jump key down at every step, as if never released
      N.load("j");
      const s = P.level(); let locks = 0, n = 0;
      for (let k = 0; k < 8 && !s.pers1.dying && !s.pers2.dying; k++) {
        P.play([[h, h]], null, null);
        [s.pers1, s.pers2].forEach(p => { if (p.feetSensor.contacts.length && !p.dying) { n++; locks += p.prohibitJump === true; } });
      }
      got.held.tries += n; got.held.locked += locks;
    }
    N.load("j"); N.drop("j");
    if (P.play(ref.slice(t, t + every), null, null, j0).outcome) break;
  }
  count(got.reference, j0);
  return { got, pools: P.poolRows() };
}"""

# ------------------------------------------------------------------ comparing


def rows(rec: dict) -> list[tuple[list[str], np.ndarray]]:
    """[(names, values[frames, len(names)])] for the stretches between changes of the list of names."""
    data = np.frombuffer(base64.b64decode(rec["data"]), dtype="<f8")
    out, at = [], 0
    for i, (start, names) in enumerate(rec["names"]):
        end = rec["names"][i + 1][0] if i + 1 < len(rec["names"]) else rec["frames"]
        n = (end - start) * len(names)
        out.append((names, data[at:at + n].reshape(end - start, len(names))))
        at += n
    if at != len(data):
        raise ValueError("recording has the wrong length")
    return out


def compare(a: dict, b: dict) -> dict:
    """Bit for bit; also the largest difference in a position in px."""
    if a["frames"] != b["frames"] or a["names"] != b["names"]:
        return {"same": False, "max_px": None, "frames": a["frames"], "differing": None,
                "first": f"frames {a['frames']} / {b['frames']}, or other bodies"}
    worst, differing, first, row = 0.0, 0, None, 0
    for (names, x), (_, y) in zip(rows(a), rows(b)):
        pos = [i for i, n in enumerate(names) if n.endswith((".px", ".py"))]
        if len(x) and pos:
            worst = max(worst, float(np.abs(x[:, pos] - y[:, pos]).max()))
        bad = np.argwhere(x.view(np.int64) != y.view(np.int64))
        differing += len(bad)
        if len(bad) and first is None:
            f, i = bad[0]
            first = f"frame {row + f}: {names[i]} {x[f, i]!r} / {y[f, i]!r}"
        row += len(x)
    return {"same": differing == 0, "max_px": worst, "frames": a["frames"], "differing": differing, "first": first}


def device_events(rec: dict) -> list:
    """[frame, device or door quantity, new value] over a recording."""
    out, last, row = [], {}, 0
    for names, x in rows(rec):
        idx = [i for i, n in enumerate(names) if re.fullmatch(r"device\d+\.(state|running)|door\d\.(isOpen|isUp)|(fb|wg)\.dying|ended", n)]
        for f in range(len(x)):
            for i in idx:
                v = float(x[f, i])
                if names[i] in last and last[names[i]] != v:
                    out.append([row + f, names[i], v])
                last[names[i]] = v
        row += len(x)
    return out


# ------------------------------------------------------------------ the checks

class Bench:
    """Pages with the probe installed; notes every level file the browser asked for."""

    def __init__(self, pool: br.RolloutPool, maps: collections.Counter):
        self.pool, self.maps, self._watched = pool, maps, set()

    async def load(self, i: int, level: int):
        def seen(req):
            m = re.search(r"levels/[^?]*?_(\d+)\.json", req.url)
            if m:
                self.maps[int(m.group(1))] += 1
        self.pool.on_request = seen
        await self.pool.load(i, level)
        page = self.pool.pages[i]
        await page.evaluate(PROBE_JS.read_text(encoding="utf-8"))
        return page


async def workers(n: int, jobs: list, fn) -> list:
    todo, out = list(enumerate(jobs)), [None] * len(jobs)

    async def work(i: int) -> None:
        while todo:
            k, job = todo.pop(0)
            out[k] = await fn(i, job)
    await asyncio.gather(*[work(i) for i in range(n)])
    return out


async def check_pairs(bench: Bench, refs: dict, n: int) -> dict:
    t0, done = time.time(), 0

    async def one(i: int, g: dict) -> dict:
        nonlocal done
        page = await bench.load(i, g["level"])
        if g["kind"] == "random":                          # cut the prefix before a death it runs into
            how, steps = await page.evaluate(LIVES_JS, g["prefix"])
            if how != "timeout":
                g["prefix"] = g["prefix"][:max(1, steps - 1 - g["group"] % 4)]
            page = await bench.load(i, g["level"])
        a = await page.evaluate(REFERENCE_JS, [g["prefix"], g["suffix"]])
        page = await bench.load(i, g["level"])
        b = await page.evaluate(CONTROL_JS, [g["prefix"], g["astray"], g["suffix"]])
        c = compare(a["rec"], b["rec"])
        ev_a, ev_b = device_events(a["rec"]), device_events(b["rec"])
        done += 1
        if done % 20 == 0 or not c["same"]:
            print(f"  pairs {done}/{n} ({time.time() - t0:.0f} s)" + ("" if c["same"] else f" DIFFERENT group {g['group']} L{g['level']}: {c['first']}"),
                  flush=True)
        return {"group": g["group"], "level": g["level"], "kind": g["kind"], "t": a["prefix"]["steps"], "T": a["prefix"]["steps"] + a["end"]["steps"],
                "astray": g["astray_kind"], "astray_steps": b["off"]["steps"] if b["off"] else 0,
                "astray_end": b["off"]["outcome"] if b["off"] else None, "astray_moved": b["moved"], "not_restored": b["left"],
                "prefix_alive": a["prefix"]["outcome"] is None and b["prefix"]["outcome"] is None,
                "frames": c["frames"], "same": c["same"], "max_px": c["max_px"], "differing": c["differing"], "first": c["first"],
                "events": len(ev_a), "same_events": ev_a == ev_b,
                "outcome": a["end"]["outcome"] or "running", "same_outcome": a["end"] == b["end"],
                "used_prefix": a["used_prefix"], "used": a["used"]}

    res = await workers(bench.pool.n, [plan_group(i, refs) for i in range(n)], one)
    cover = lambda key: {t: sum(any(u[1] == t for u in r[key]) for r in res) for t in DEVICE_TYPES}  # noqa: E731
    astray = [r for r in res if r["astray_steps"]]
    px = [r["max_px"] for r in res]
    return {"groups": len(res), "levels": sorted({r["level"] for r in res}), "frames_compared": sum(r["frames"] for r in res),
            "max_px": None if None in px else max(px), "identical": sum(r["same"] for r in res),
            "same_events": sum(r["same_events"] for r in res), "same_outcome": sum(r["same_outcome"] for r in res),
            "valid": sum(r["prefix_alive"] and not r["not_restored"] for r in res),
            "outcomes": dict(collections.Counter(r["outcome"] for r in res)),
            "astray": {"groups": len(astray), "identical": sum(r["same"] for r in astray), "moved_a_device": sum(bool(r["astray_moved"]) for r in astray),
                       "ended_in_death": sum(r["astray_end"] == "death" for r in astray), "by_type": {
                           t: sum(any(u[1] == t for u in r["astray_moved"]) for r in astray) for t in DEVICE_TYPES}},
            "restored_at_once": len(res) - len(astray),
            "prefix_used_a_device": sum(bool(r["used_prefix"]) for r in res), "used_a_device": sum(bool(r["used"]) for r in res),
            "prefix_coverage": cover("used_prefix"), "coverage": cover("used"),
            "steps_t": [min(r["t"] for r in res), max(r["t"] for r in res)], "wall_s": round(time.time() - t0), "detail": res}


async def check_level4(bench: Bench) -> dict:
    a = await (await bench.load(0, 4)).evaluate(LEVEL4_JS, False)
    b = await (await bench.load(0, 4)).evaluate(LEVEL4_JS, True)
    c = compare(a["rec"], b["rec"])
    return {**c, "box_reference": a["box"], "box_after_restore": b["box"], "box_on_pulley": b["detour"]}


async def check_fast(bench: Bench, refs: dict) -> dict:
    async def one(i: int, level: int) -> dict:
        rng = np.random.default_rng(70_000 + level)
        page = await bench.load(i, level)
        ref = refs[str(level)]["actions"]
        cut = int(rng.integers(len(ref) // 3, len(ref) - 5))
        res = await page.evaluate(FAST_JS, [ref, ref[:cut] + pair_up(biased(rng, 40), biased(rng, 40)), pair_up(biased(rng, 60), biased(rng, 60))])
        cs = [compare(r["a"], r["b"]) for r in res]
        return {"level": level, "same": all(c["same"] and r["normal"] == r["fast"] for c, r in zip(cs, res)), "frames": sum(c["frames"] for c in cs),
                "first": next((c["first"] for c in cs if c["first"]), None), "outcomes": [r["normal"]["outcome"] for r in res]}
    res = await workers(bench.pool.n, list(se.TRAIN_LEVELS), one)
    return {"levels": len(res), "identical": sum(r["same"] for r in res), "frames_compared": sum(r["frames"] for r in res), "detail": res}


async def check_jumps(bench: Bench, refs: dict) -> dict:
    chains = [[[a, a]] * 6 for a in (5, 6, 7, 8, 9)] + [[[6, 7], [7, 6]] * 3, [[8, 9], [6, 7], [9, 8], [7, 6]], [[7, 7], [9, 9], [7, 7], [9, 9]],
                                                       [[6, 6], [8, 8], [6, 6], [8, 8]]]

    async def one(i: int, level: int) -> dict | None:
        page = await bench.load(i, level)
        if not await page.evaluate("() => window.__semaProbe.poolRows().length"):
            return None
        r = await page.evaluate(JUMP_JS, [refs[str(level)]["actions"], 6, chains])
        return {"level": level, **r}
    res = [r for r in await workers(bench.pool.n, list(se.TRAIN_LEVELS), one) if r]
    tot = {k: {f: sum(r["got"][k][f] for r in res) for f in ("tries", "locked", "not_fired", "again", "again_up", "again_ceiling", "again_died", "crossed")} for k in ("ccg10", "reference", "held")}
    return {"levels": [r["level"] for r in res], "total": tot, "detail": res}


class Scripted:
    """A policy that plays a list of CCG-10 ids and counts how often it is asked."""

    def __init__(self, ids: list[int]):
        self.ids, self.calls = ids, 0

    def __call__(self, messages, seed=None):
        a = self.ids[self.calls] if self.calls < len(self.ids) else 0
        self.calls += 1
        return f"<think>\n</think>\n\n{ccg10.ccg10_string(a)}", 0.0, None


async def check_terminal(bench: Bench, refs: dict, eval_levels: list[int]) -> dict:
    """All reference wins and as many real deaths, with normal frames; some of both through the evaluator."""
    import eval_sema as es

    async def one(i: int, level: int) -> dict:
        page = await bench.load(i, level)
        ref = refs[str(level)]["actions"]
        out = {"level": level, "win": None, "death": None}
        if refs[str(level)]["outcome"] == "success":
            r = await page.evaluate("a => { const N = window.__semaSnapshot, P = window.__semaProbe; N.save('0');"
                                    "const x = P.play(a.concat([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])), e = P.level().ended; N.load('0');"
                                    "const y = P.playFast(a.concat([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])); N.load('0'); return [x, y, e]; }", ref)
            x, y, ended = r
            out["win"] = {"steps": len(ref), "normal": x, "fast": y, "engine_ended": ended,
                          "after": max(x["steps"], y["steps"]) - len(ref) if x["outcome"] == y["outcome"] == "success" else None}
        for k in range(12):                                # a death: random play from the start until one happens
            rng = np.random.default_rng(50_000 + 100 * level + k)
            acts = pair_up(biased(rng, 200), biased(rng, 200))
            how, steps = await page.evaluate(LIVES_JS, acts)
            if how == "death":
                x = await page.evaluate("a => { const P = window.__semaProbe; return P.play(a); }", acts)
                out["death"] = {"steps": x["steps"], "fast_steps": steps, "outcome": x["outcome"], "actions": acts[:steps]}
                break
        return out
    res = await workers(bench.pool.n, list(se.TRAIN_LEVELS), one)
    evals, t0 = [], time.time()
    print(f"  {sum(bool(r['win']) for r in res)} wins, {sum(bool(r['death']) for r in res)} deaths replayed", flush=True)
    args = es.parse_args(["--model", "scripted", "--clock", "fixed", "--comm", "none", "--action-space", "ccg10", "--softlock", "off"])
    with ThreadPoolExecutor(2) as threads:
        for level in eval_levels:
            by = next(r for r in res if r["level"] == level)
            for kind, acts in (("success", refs[str(level)]["actions"] if by["win"] else None), ("death", by["death"] and by["death"]["actions"])):
                if not acts:
                    continue
                page = await bench.load(0, level)
                pol = {"fb": Scripted([a[0] for a in acts]), "wg": Scripted([a[1] for a in acts])}
                url = page.url
                bench.pool.loads.append(level)
                ep = await es.run_episode(bench.pool.managers[0], url, level, args, {r: pol[r] for r in pol}, False, threads)
                calls = [p.calls for p in pol.values()]
                print(f"  evaluator L{level} {kind}: {ep['outcome']} after {ep['steps']} steps, asked {calls} times ({time.time() - t0:.0f} s)", flush=True)
                evals.append({"level": level, "expected": kind, "outcome": ep["outcome"], "decisions_needed": len(acts), "steps": ep["steps"],
                              "policy_calls": calls, "extra_inferences": max(calls) - len(acts)})
    wins = [r["win"] for r in res if r["win"]]
    deaths = [r["death"] for r in res if r["death"]]
    return {"wins": len(wins), "wins_ended_in_time": sum(w["after"] == 0 and w["normal"] == w["fast"] for w in wins),
            "steps_after_win": sum(w["after"] if w["after"] is not None else 99 for w in wins),
            "deaths": len(deaths), "deaths_ended_in_time": sum(d["outcome"] == "death" and d["steps"] == d["fast_steps"] for d in deaths),
            "evaluator": evals, "detail": [{**r, "death": r["death"] and {k: v for k, v in r["death"].items() if k != "actions"}} for r in res]}


async def check_throughput(steps: int) -> dict:
    a, b = se.TRAIN_LEVELS[:PAGES], se.TRAIN_LEVELS[-PAGES:]
    out = {"16_pages_mlp": [await br.throughput(PAGES, steps, True, lv, repeats=3) for lv in (a, b)],
           "16_pages_no_mlp": [await br.throughput(PAGES, steps, False, lv, repeats=1) for lv in (a, b)],
           "1_page_mlp": await br.throughput(1, steps, True, [6]), "1_page_no_mlp": await br.throughput(1, steps, False, [6])}
    out["steps_per_s"] = min(r["steps_per_s"] for r in out["16_pages_mlp"])
    return out


# ------------------------------------------------------------------ report

def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"? {exc}"


def machine() -> dict:
    if sys.platform.startswith("linux"):
        cpu = re.search(r"model name\s*: (.+)", Path("/proc/cpuinfo").read_text())
        return {"model": platform.machine(), "cpu": cpu.group(1) if cpu else "?", "cores": f"{os.cpu_count()} logical",
                "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30), "os": platform.platform()}
    return {"model": sh("sysctl", "-n", "hw.model"), "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "cores": f'{sh("sysctl", "-n", "hw.perflevel0.physicalcpu")} performance + {sh("sysctl", "-n", "hw.perflevel1.physicalcpu")} efficiency',
            "memory_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30), "os": platform.platform()}


def verdict(r: dict, refs: dict) -> list[dict]:
    lines = []

    def line(key: str, what: str, limit: str, got, ok: bool) -> None:
        lines.append({"line": key, "check": what, "threshold": limit, "measured": got, "pass": bool(ok)})
    if p := r.get("pairs"):
        line("a1", "groups, all 24 training levels", f"= {GROUPS}, 24 levels, every group valid", f"{p['groups']}, {len(p['levels'])} levels, {p['valid']} valid",
             p["groups"] == GROUPS and p["levels"] == list(se.TRAIN_LEVELS) and p["valid"] == p["groups"])
        line("a2", "largest position difference over all frames and bodies", "0.000 px", "other bodies" if p["max_px"] is None else f"{p['max_px']:.3f} px",
             p["max_px"] == 0.0)
        line("a3", "groups identical in every quantity of every frame", f"{p['groups']}", f"{p['identical']} ({p['frames_compared']} frames)", p["identical"] == p["groups"])
        line("a4", "groups with the same device events and outcome", "100%", f"{p['same_events']} / {p['same_outcome']} of {p['groups']}",
             p["same_events"] == p["same_outcome"] == p["groups"])
        a = p["astray"]
        line("a5", "led astray before restoring: identical", "all", f"{a['identical']} of {a['groups']} ({a['moved_a_device']} moved a device)",
             a["groups"] > 0 and a["identical"] == a["groups"])
        line("b", "groups whose prefix used a device", "> 0, reported", f"{p['prefix_used_a_device']} of {p['groups']}; types never used: "
             + (", ".join(t for t, n in p["coverage"].items() if not n) or "none"), p["prefix_used_a_device"] > 0)
    if p := r.get("level4"):
        line("a6", "level 4, box on the pulley, 240 frames after restoring", "identical", f"{p['differing']} values differ, max {p['max_px']} px", p["same"])
    if p := r.get("fast"):
        line("a7", "batch-rollout frames equal normal frames", "24 levels", f"{p['identical']} of {p['levels']} levels ({p['frames_compared']} frames)",
             p["identical"] == p["levels"] == len(se.TRAIN_LEVELS))
    if p := r.get("throughput"):
        line("c", "16 pages, 12 frames per step, network included", f">= {MIN_STEPS_PER_S} steps/s", p["steps_per_s"], p["steps_per_s"] >= MIN_STEPS_PER_S)
    if p := r.get("jumps"):
        c, q = p["total"]["ccg10"], p["total"]["reference"]
        line("d1", "jumps locked by prohibitJump (levels with pools in a row)", "0", f"{c['locked'] + q['locked']} of {c['tries'] + q['tries']}",
             c["locked"] + q["locked"] + c["not_fired"] + q["not_fired"] == 0 and c["tries"] > 0 and p["total"]["held"]["locked"] > 0)
        n, rose, head, died = (c[k] + q[k] for k in ("again", "again_up", "again_ceiling", "again_died"))
        line("d2", "second and later jumps of a chain that leave the ground", "all (except head at a ceiling, or killed in mid-jump)",
             f"{rose} of {n} rise, {head} stopped by a ceiling, {died} killed in the jump, {n - rose - head - died} unexplained; {c['crossed'] + q['crossed']} deadly pools cleared",
             c["again"] > 0 and n == rose + head + died)
    if p := r.get("terminal"):
        line("e1", "steps after a real win", "0", f"{p['steps_after_win']} over {p['wins']} wins", p["wins"] > 0 and p["steps_after_win"] == 0
             and p["wins_ended_in_time"] == p["wins"])
        line("e2", "real deaths end in their own step", "all", f"{p['deaths_ended_in_time']} of {p['deaths']}", 0 < p["deaths"] == p["deaths_ended_in_time"])
        ev = p["evaluator"]
        line("e3", "evaluator: inferences after a win or death", "0", f"{sum(e['extra_inferences'] for e in ev)} over {len(ev)} episodes",
             any(e["expected"] == "success" for e in ev) and all(e["extra_inferences"] == 0 and e["outcome"] == e["expected"] and e["steps"] == e["decisions_needed"] for e in ev))
    if (p := r.get("holdout")) is not None:
        line("f", "holdout levels opened", "0", f"{len(p['holdout'])} (level files requested: {p['requested']})", not p["holdout"] and bool(p["requested"]))
    return lines


async def main_async(a) -> int:
    refs = json.loads(REFS.read_text())
    if set(map(int, refs)) & set(se.HOLDOUT):
        raise PermissionError("holdout level among the reference actions")
    only, maps, r = set(a.only or ["throughput", "pairs", "level4", "fast", "jumps", "terminal"]), collections.Counter(), {}
    t0, loads, chromium = time.time(), [], None
    if "throughput" in only:                               # first: nothing else is running
        print("throughput ...", flush=True)
        r["throughput"] = await check_throughput(a.steps)
        loads += [x for v in r["throughput"].values() if isinstance(v, (list, dict)) for w in (v if isinstance(v, list) else [v]) for x in w["loads"]]
        print("  steps/s", r["throughput"]["steps_per_s"], flush=True)
    if only - {"throughput"}:
        async with br.RolloutPool(a.pages) as pool:
            bench = Bench(pool, maps)
            for key, run in (("level4", lambda: check_level4(bench)), ("fast", lambda: check_fast(bench, refs)), ("jumps", lambda: check_jumps(bench, refs)),
                             ("terminal", lambda: check_terminal(bench, refs, a.eval_levels)), ("pairs", lambda: check_pairs(bench, refs, a.groups))):
                if key in only:
                    print(key, "...", flush=True)
                    r[key] = await run()
            chromium = next(m for m in pool.managers if m).browser.version
            loads += pool.loads
    asked = sorted(set(loads) | set(maps))
    r["holdout"] = {"holdout": sorted(set(asked) & set(se.HOLDOUT)), "requested": len(maps), "levels": asked, "loads": len(loads)}
    lines = verdict(r, refs)
    full = only == {"throughput", "pairs", "level4", "fast", "jumps", "terminal"} and a.groups == GROUPS
    ok = full and all(x["pass"] for x in lines)
    head = {"verdict": "PASS" if ok else "FAIL" if full else "SAMPLE, NOT AN ACCEPTANCE RUN", "lines": lines, "command": " ".join(["python", *sys.argv]),
            "when": time.strftime("%Y-%m-%d %H:%M:%S %z"), "wall_s": round(time.time() - t0), "machine": machine(), "chromium": chromium,
            "git": {"head": sh("git", "rev-parse", "HEAD"), "branch": sh("git", "branch", "--show-current"), "status": sh("git", "status", "--short").splitlines()}}
    OUT.mkdir(parents=True, exist_ok=True)
    name = "verify_stage0" if full else "verify_stage0_sample"
    (OUT / f"{name}.json").write_text(json.dumps({**head, **r}, indent=1))
    md = [f"# Stage 0: {head['verdict']}", "", f"{head['when']}, {head['wall_s']} s, `{head['command']}`", "",
          f"{head['machine']}, Chromium {chromium}, git {head['git']['head'][:7]} + {len(head['git']['status'])} changed files", "",
          "| line | check | threshold | measured | pass |", "|---|---|---|---|---|"]
    md += [f"| {x['line']} | {x['check']} | {x['threshold']} | {x['measured']} | {'yes' if x['pass'] else '**NO**'} |" for x in lines]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, default=GROUPS)
    ap.add_argument("--pages", type=int, default=8, help="pages for the comparisons (throughput always uses 16)")
    ap.add_argument("--steps", type=int, default=20_000, help="decision steps per page and throughput run")
    ap.add_argument("--only", nargs="*", choices=["throughput", "pairs", "level4", "fast", "jumps", "terminal"])
    ap.add_argument("--eval-levels", type=int, nargs="*", default=[6, 12, 26])
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
