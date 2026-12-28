"""Replays the Box2D witnesses named in experiments/stage05/solvability_audit.json, and looks for wins in the
configurations it calls deadlocked. Training levels only.

    python tools/check_solvability.py witnesses --out DIR
    python tools/check_solvability.py replay --out experiments/stage05/independent_check/witnesses
    python tools/check_solvability.py search --cases 5:0,2 19:1,2 21:3 --seconds 120 --out DIR

The audit keeps seed, jitter, policy and SHA-256 of a witness, but not its actions. `witnesses` plays the archived policy again
with that seed; if the hash is not met it looks for a win of its own with other seeds. Every win is replayed from its actions
alone, and the actions are saved. `replay` plays the saved actions of --out again; it needs no weights.

`search` explores from the start state (Go-Explore): it goes back to a stored state, plays a short random piece, and stores the
states that reach a new combination of positions and mechanisms; states along runs of the archived policies are stored first. A win refutes a deadlock. Finding none is evidence only as far
as the same search does win configurations that are known to be solvable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import stage05_audit as sa  # noqa: E402
import stage05_train as s5  # noqa: E402

PACKED = ROOT / "experiments" / "stage05" / "teachers"
AUDIT = ROOT / "experiments" / "stage05" / "solvability_audit.json"
OWN_SEED0 = 6_500_000


def policy(level: int, fam: str) -> Any:
    raw, pt = PACKED / fam / f"level_{level:02d}.raw.pt", PACKED / fam / f"level_{level:02d}.pt"
    if raw.exists():
        ln = s5.Learner(fam)
        ln.load(raw)
        return s5.merged(ln.actor, ln.k, ln.c).float()
    if pt.exists():
        return s5.tt.TeacherPolicy.from_checkpoint(pt, device="cpu").actor.float()
    return None


def config(level: int, groups: list[int]) -> cs.ConflictConfig:
    return cs.build_conflict_scenario(level, "mech2", theta="B", flip_groups=groups, seed=0)


async def one_witness(level: int, items: list[tuple[str, dict]], out: Path) -> list[dict]:
    rows = []
    async with s5.LevelEnv(level, points=1) as env:
        for name, w in items:
            cc = config(level, w["flip_groups"])
            row: dict[str, Any] = {"level": level, "case": name, "flip_groups": w["flip_groups"], "claimed": w["status"], "source": w.get("source"),
                                   "claimed_steps": w.get("steps")}
            parts = str(w.get("source", "")).split(":")
            named = policy(level, parts[0]) if len(parts) == 3 else None

            async def play(actor: Any, temp: float, clear: bool, seeds: list[int], jit: list[int] | None = None) -> list[tuple[dict, dict]]:
                branch = (s5.lift(cc) if clear else cc).to_js_config()
                cases = [{"seed": s, "conflict": branch, "jitter": jit or s5._jitter_for(level, s)} for s in seeds]
                return list(zip(cases, await env.play(s5.at_temperature(actor, temp), cases, comm=False, greedy=not temp, obs=False, protocol=None)))

            win = None
            if named is not None:
                temp, clear = float(parts[1][2:]), parts[2] == "clear"
                case, ep = (await play(named, temp, clear, [w["seed"]], w["jitter"]))[0]
                row["same_seed"] = {"outcome": ep["outcome"], "steps": ep["steps"], "same_sha256": sa.compute_states_sha256(ep["states"]) == w["states_sha256"]}
                if ep["outcome"] == "success":
                    win = (case, ep, "the audit's policy and seed")
            tried = 0
            for fam in ("view", "skill", "no_comm_mlp", "oracle_comm"):
                actor = policy(level, fam) if win is None else None
                for temp in (0.0, 0.5, 1.0) if actor is not None else ():
                    for clear in (True, False):
                        if win is None:
                            got = await play(actor, temp, clear, [OWN_SEED0 + k for k in range(32)])
                            tried += len(got)
                            win = next(((c, e, f"{fam}:T={temp}:{'clear' if clear else 'fog'}, own seed") for c, e in got if e["outcome"] == "success"), None)
            row["other_episodes_tried"] = tried
            if win:
                case, ep, how = win
                replay = {"seed": case["seed"], "conflict": cc.to_js_config(), "jitter": case["jitter"], "actions": ep["actions"].tolist()}
                ver = await sa.verify_witness_replay(env, replay, expected_states=ep["states"])
                row.update(own_witness=how, replay=ver)
                (out / f"L{level:02d}_{name}.json").write_text(json.dumps({"level": level, "case": name, "source": how, **ver, "replay": replay}, separators=(",", ":")))
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


SEARCH_JS = r"""([H, seed, cap, lead]) => {
  const R = window.__semaBatchRollout, N = window.__semaSnapshot, X = window.__sx = window.__sx || {cells: new Map(), list: [], seen: {}, steps: 0, a: seed, best: [0, 0], n: 0, win: null, far: {}};
  const rnd = () => { X.a = (X.a + 0x6D2B79F5) | 0; let t = Math.imul(X.a ^ (X.a >>> 15), 1 | X.a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const floats = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
  const cell = () => { const m = window.__semaMechanisms(), c = m.chars;
    const dev = m.devices.map(d => d.trig || d.type === 'platform' || d.type === 'wind' ? +(d.state || 0) : d.type === 'ball' || d.type === 'box' ? Math.round(d.x / 96) + '.' + Math.round(d.y / 96) : '').join('');
    return {dev, key: [c.fb.x, c.fb.y, c.wg.x, c.wg.y].map(v => Math.round(v / 64)).join() + '|' + dev, m}; };
  const add = (acts) => { const q = cell(); X.seen[q.dev] = (X.seen[q.dev] || 0) + 1;
    if (X.cells.has(q.key) || acts.length > H - 20) return; if (X.list.length >= cap) { const k = Math.floor(rnd() * (X.list.length - 1)) + 1, o = X.list[k]; N.drop(o.id); X.list.splice(k, 1); }
    const e = {id: 'x' + X.n++, acts, dev: q.dev, tries: 0}; N.save(e.id); X.cells.set(q.key, 1); X.list.push(e); };
  if (!X.list.length) { N.load('x_start'); add([]); }
  for (const acts of lead || []) {                            // states along the runs of the archived policies
    let at = 'x_start';
    for (let t = 0; t < acts.length && !X.win; t += 12) { const part = acts.slice(t, t + 12);
      const r = R(null, {episodes: [{seed: 0, actions: part}], from: at, maxSteps: H, obsVersion: 2, comm: false, keepEnd: true}).episodes[0]; X.steps += r.steps;
      if (r.outcome === 'success') X.win = acts.slice(0, t + r.steps); if (r.outcome !== 'timeout') break;
      add(acts.slice(0, t + 12)); N.save('x_lead'); at = 'x_lead'; } }
  for (let it = 0; it < (lead ? 0 : 400) && !X.win; it++) {
    let e = null, top = -1;                                   // rarely tried states and rare mechanism combinations first
    for (let k = 0; k < 24; k++) { const o = X.list[Math.floor(rnd() * X.list.length)], s = rnd() / Math.sqrt(1 + o.tries) / Math.sqrt(X.seen[o.dev] || 1); if (s > top) { top = s; e = o; } }
    e.tries++;
    const n = 8 + Math.floor(rnd() * 24), acts = [], hold = [0, 0], cur = [0, 0], still = rnd() < 0.5 ? Math.floor(rnd() * 2) : -1;
    const way = [rnd() < 0.5, rnd() < 0.5];
    for (let t = 0; t < n; t++) { for (let i = 0; i < 2; i++) if (hold[i]-- <= 0) { hold[i] = Math.floor(rnd() * 6);
        const r = rnd(); if (rnd() < 0.15) way[i] = !way[i];
        cur[i] = i === still ? 0 : r < 0.1 ? 0 : r < 0.45 ? (way[i] ? 1 : 2) : r < 0.55 ? 5 : r < 0.9 ? (way[i] ? [3, 6, 8] : [4, 7, 9])[Math.floor(rnd() * 3)] : Math.floor(rnd() * 10); }
      acts.push([cur[0], cur[1]]); }
    const r = R(null, {episodes: [{seed: 0, actions: acts}], from: e.id, maxSteps: H, obsVersion: 2, comm: false, keepEnd: true}).episodes[0];
    X.steps += r.steps;
    const st = floats(r.states);
    for (let t = 0; t < r.steps; t++) for (let i = 0; i < 2; i++) { X.best[i] = Math.max(X.best[i], st[10 * t + 8 + i]);
      const f = X.far[i] = X.far[i] || {x0: 1e9, x1: -1e9, y0: 1e9, y1: -1e9}, x = st[10 * t + 4 * i], y = st[10 * t + 4 * i + 1]; f.x0 = Math.min(f.x0, x); f.x1 = Math.max(f.x1, x); f.y0 = Math.min(f.y0, y); f.y1 = Math.max(f.y1, y); }
    const path = e.acts.concat(acts.slice(0, r.steps));
    if (r.outcome === 'success') X.win = path; else if (r.outcome === 'timeout') add(path);
  }
  return {steps: X.steps, cells: X.cells.size, stored: X.list.length, combinations: Object.keys(X.seen).length, best_doors: X.best, win: X.win, range: X.far};
}"""


async def search(level: int, groups: list[int], seconds: float, out: Path, seed: int) -> dict:
    import time
    cc = config(level, groups)
    async with s5.LevelEnv(level, points=1) as env:
        page = env.pool.pages[0]
        await page.evaluate(s5.SAVE_CONFLICT_JS, [{"seed": 0, "conflict": cc.to_js_config(), "jitter": [0, 0], "actions": [[0, 0]]}, env.H, "x_start"])
        lead: list[list] = []
        for fam in ("skill", "view", "no_comm_mlp"):
            actor = policy(level, fam)
            for temp, clear in ((0.5, True), (1.0, True), (0.5, False), (1.0, False)) if actor is not None else ():
                eps = await env.play(s5.at_temperature(actor, temp), [{"seed": OWN_SEED0 + 100 + k, "conflict": (s5.lift(cc) if clear else cc).to_js_config(),
                                     "jitter": [0, 0]} for k in range(8)], comm=False, greedy=False, obs=False, protocol=None)
                lead += [e["actions"].tolist() for e in eps]
        t0, r = time.time(), {}
        for k in range(0, len(lead), 8):
            r = await page.evaluate(SEARCH_JS, [env.H * 2, seed, 1200, lead[k:k + 8]])
        led = {"cells_from_policies": r["cells"], "best_doors_of_policies": list(r["best_doors"])}
        while time.time() - t0 < seconds and not r.get("win"):
            r = await page.evaluate(SEARCH_JS, [env.H * 2, seed, 1200, None])
        win = r.pop("win")
        row = {"level": level, "flip_groups": groups, "seconds": round(time.time() - t0), **led, **r, "won": bool(win)}
        if win:
            replay = {"seed": 0, "conflict": cc.to_js_config(), "jitter": [0, 0], "actions": [[0, 0], *win]}
            await page.evaluate("() => window.__semaSnapshot.load('level_start')")      # keepEnd left the page at the last state
            H, env.H = env.H, env.H * 2
            row["replay"] = await sa.verify_witness_replay(env, replay)
            row["within_horizon"] = row["replay"]["steps"] <= H
            (out / f"L{level:02d}_search_{'_'.join(map(str, groups))}.json").write_text(json.dumps({**row, "replay_actions": replay}, separators=(",", ":")))
        print(json.dumps(row), flush=True)
        return row


async def replay_saved(path: Path) -> bool:
    d = json.loads(path.read_text())
    async with s5.LevelEnv(d["level"], points=1) as env:
        got = await sa.verify_witness_replay(env, d["replay"])
    ok = got["outcome"] == "success" and got["states_sha256"] == d["states_sha256"]
    print(path.name, got["outcome"], got["steps"], "same SHA-256" if ok else "DIFFERENT", flush=True)
    return ok


async def main_async(a: argparse.Namespace) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(a.jobs)

    async def limited(coro: Any) -> Any:
        async with gate:
            return await coro
    if a.what == "replay":
        return int(not all(await asyncio.gather(*[limited(replay_saved(p)) for p in sorted(a.out.glob("L*.json"))])))
    if a.what == "witnesses":
        data = json.loads(AUDIT.read_text())["results"]
        jobs = [(int(lv), [(k, w) for k, w in cases.items() if w["flip_groups"] and "deadlock" not in w["status"].replace("non_deadlocked", "")])
                for lv, cases in data.items()]
        for lv, _ in jobs:
            cs.assert_not_holdout(lv)
        rows = sum(await asyncio.gather(*[limited(one_witness(lv, items, a.out)) for lv, items in jobs]), [])
    else:
        cases = [(int(c.split(":")[0]), [int(g) for g in c.split(":")[1].split(",")]) for c in a.cases]
        for lv, _ in cases:
            cs.assert_not_holdout(lv)
        rows = await asyncio.gather(*[limited(search(lv, g, a.seconds, a.out, a.seed)) for lv, g in cases])
    (a.out / f"{a.what}{a.tag}.json").write_text(json.dumps(list(rows), indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["witnesses", "replay", "search"])
    ap.add_argument("--cases", nargs="+", default=[], help="level:group,group")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
