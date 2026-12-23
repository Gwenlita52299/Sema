"""Stage 0 reference episodes: CCG-10 action sequences that play whole levels under the fixed clock.

A human demo was recorded in real time, so its keys do not reproduce it under the virtual clock. Its path does: at each
decision step this tries short action sequences from the current state (snapshot, roll out, compare with the demo's
positions, restore) and takes the best. The result is a plain list of actions which, replayed from a fresh load of the
level, always gives the same episode; that replay is done here, and only its outcome is recorded.

  .venv/bin/python tools/track_demos.py --demos ~/path/to/demos [--levels 1 4 ...] [--out configs/stage0/ref_actions.json]

The demos are only read. Holdout levels are refused.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sidecar_events as se
from batch_rollout import ROOT, RolloutPool, level_seed

OUT = ROOT / "configs" / "stage0" / "ref_actions.json"

# args: {path: [[fbx, fby, wgx, wgy], ...], n: candidates, h: horizon, seed, max: step limit}
TRACK_JS = r"""
(cfg) => {
  const N = window.__semaSnapshot, B = window.__semaBatchRollout, NS = B.spec.stateFields.length;
  const floats = (b) => new Float32Array(Uint8Array.from(atob(b), (c) => c.charCodeAt(0)).buffer);
  let q = cfg.seed >>> 0;
  const rnd = (n) => { q = (Math.imul(q, 1664525) + 1013904223) >>> 0; return Math.floor(q / 4294967296 * n); };
  const path = cfg.path, H = cfg.h, last = path.length - 1, taken = [];
  const run = (acts, keepEnd) => B(null, { from: "track", episodes: [{ seed: 0, actions: acts }], maxSteps: 1000, keepEnd }).episodes[0];
  // cost per character of a rolled-out sequence against path[p + 1 ...]
  const cost = (ep, p) => {
    const s = floats(ep.states), c = [0, 0];
    for (let r = 0; r < 2; r++) {
      for (let k = 0; k < H; k++) {
        const w = path[Math.min(p + 1 + k, last)], i = Math.min(k, ep.steps - 1) * NS + r * 4;
        c[r] += Math.hypot(s[i] - w[r * 2], s[i + 1] - w[r * 2 + 1]) * (k === H - 1 ? 2 : 1);
      }
      if (ep.outcome === "death") c[r] += 5000;
      if (ep.outcome === "success") c[r] = -1;
    }
    return c;
  };
  const blank = () => Array.from({ length: H }, () => 0);
  let plan = [blank(), blank()], p = 0, held = 0, outcome = null;
  while (taken.length < cfg.max && !outcome) {
    N.save("track");
    let best = [plan[0].slice(), plan[1].slice()], bc = [Infinity, Infinity];
    const seen = (seqs) => {
      const c = cost(run(seqs[0].map((a, k) => [a, seqs[1][k]]), false), p);
      for (let r = 0; r < 2; r++) if (c[r] < bc[r]) { bc[r] = c[r]; best[r] = seqs[r].slice(); }
      return c;
    };
    seen(plan);
    for (let i = 0; i < cfg.n; i++) {
      seen([0, 1].map((r) => {
        if (i % 3 === 0) { const s = blank(), a = rnd(10), b = rnd(10), k = 1 + rnd(H); return s.map((_, j) => (j < k ? a : b)); }
        const s = best[r].slice();
        for (let m = 1 + rnd(2); m > 0; m--) s[rnd(H)] = rnd(10);
        return s;
      }));
    }
    const ep = run([[best[0][0], best[1][0]]], true);     // the two were chosen apart: now one step together
    N.drop("track");
    taken.push([best[0][0], best[1][0]]);
    if (ep.outcome !== "timeout") { outcome = ep.outcome; break; }
    plan = best.map((s) => s.slice(1).concat([0]));
    const s = floats(ep.states), w = path[Math.min(p + 1, last)];
    const far = Math.max(Math.hypot(s[0] - w[0], s[1] - w[1]), Math.hypot(s[4] - w[2], s[5] - w[3]));
    if (far < 80 || held >= 10) { p = Math.min(p + 1, last); held = 0; } else held++;
  }
  return { actions: taken, outcome, p, last };
}
"""


def demo_paths(demos: Path, level: int) -> list[tuple[str, list[list[float]]]]:
    out = []
    for check in sorted((demos / f"level_{level:02d}").glob("*/check.json")):
        d = json.loads(check.read_text())
        if d["outcome"] != "success":
            continue
        path = []
        for line in (check.parent / "steps.jsonl").read_text().splitlines():
            gs = json.loads(line)["state"]["game_state"]
            path.append([gs["player"]["x"], gs["player"]["y"], gs["watergirl"]["x"], gs["watergirl"]["y"]])
        out.append((check.parent.name, path))
    return sorted(out, key=lambda t: len(t[1]))


def trim(path: list[list[float]]) -> list[list[float]]:
    """Without the wait before the first movement."""
    i = next((i for i, p in enumerate(path) if max(abs(a - b) for a, b in zip(p, path[0])) > 4), 0)
    return path[max(0, i - 1):]


async def track(pool: RolloutPool, page: int, level: int, paths, tries: int, n: int, h: int) -> dict:
    best = None
    for k in range(tries):
        name, path = paths[k % len(paths)]
        path = trim(path)
        await pool.load(page, level)
        r = await pool.pages[page].evaluate(TRACK_JS, {"path": path, "n": n, "h": h, "seed": 11 + k, "max": min(len(path) + 120, 900)})
        await pool.load(page, level)                       # fresh load: what these actions do when simply replayed
        ep = (await pool.run_page(page, None, {"episodes": [{"seed": 0, "actions": r["actions"]}], "maxSteps": 1000}))["episodes"][0]
        rec = {"seed": level_seed(level), "source": name, "outcome": ep["outcome"], "steps": ep["steps"],
               "events": len(ep["events"]), "followed": round(r["p"] / r["last"], 3), "actions": r["actions"][:ep["steps"]]}
        print(f"L{level:02d} try {k}: {rec['outcome']} after {rec['steps']} steps, {rec['events']} device events, "
              f"followed {rec['followed']:.0%} of {name}", flush=True)
        if ep["outcome"] != (r["outcome"] or "timeout"):
            raise RuntimeError(f"L{level}: the fresh replay ended with {ep['outcome']}, the search with {r['outcome']}")
        score = (rec["outcome"] == "success", rec["events"], rec["steps"])
        if best is None or score > best[0]:
            best = (score, rec)
        if rec["outcome"] == "success":
            break
    return best[1]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=se.TRAIN_LEVELS)
    ap.add_argument("--pages", type=int, default=8)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=120)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    todo = list(a.levels)
    t0 = time.time()
    async with RolloutPool(min(a.pages, len(todo))) as pool:
        async def worker(i: int) -> None:
            while todo:
                level = todo.pop(0)
                paths = demo_paths(a.demos.expanduser(), level)
                rec = await track(pool, i, level, paths, a.tries, a.candidates, a.horizon)
                old = out.get(str(level))
                if old is None or (rec["outcome"] == "success", rec["events"]) > (old["outcome"] == "success", old["events"]):
                    out[str(level)] = rec
                a.out.parent.mkdir(parents=True, exist_ok=True)
                a.out.write_text("{\n" + ",\n".join(f'"{k}": {json.dumps(out[k])}' for k in sorted(out, key=int)) + "\n}\n")
        await asyncio.gather(*[worker(i) for i in range(pool.n)])
    print(f"{sum(r['outcome'] == 'success' for r in out.values())} of {len(out)} levels won, {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    asyncio.run(main())
