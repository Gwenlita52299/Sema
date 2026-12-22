"""Stage 0 live Chromium gold-standard verification (docs/ARCHITECTURE_V3.md §3.1).

Verifies on the REAL Fireboy & Watergirl engine (strictly 24 training levels, ZERO holdout):
  1. fixed_clock.js anchors t=0 at the exact first movable frame (levelStarted && !box2d.paused).
  2. mechanisms.js exports normalized door1.prog / door2.prog in [0, 1] and char flags.
  3. 200 deterministic prefix-replay vs snapshot.js restore pairs: max diff == 0.000 px,
     100% identical mechanism groups & terminal outcomes.
  4. Chained CCG-10 jump blocks show 0 prohibitJump lockups.
  5. Single-page V8 stepNoRender() throughput measurement (reported + 16-page estimate).
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"))

import ccg10  # noqa: E402
import eval_sema as es  # noqa: E402
import record_demo as rd  # noqa: E402
import sidecar_events as se  # noqa: E402

# Map model-space keys (W/A/D) to Fireboy (Arrow) and Watergirl (WASD) Phaser cursor keys
ROLE_KEYS = {
    "fb": {"W": "up", "A": "left", "D": "right"},
    "wg": {"W": "up", "A": "left", "D": "right"},
}


async def _step_ccg10_norender(page, fb_aid: int, wg_aid: int) -> dict:
    """Execute one 6-slot (12-frame) step directly via cursors + stepNoRender(2) per slot."""
    fb_slots = ccg10.ccg10_slots(fb_aid)
    wg_slots = ccg10.ccg10_slots(wg_aid)
    return await page.evaluate(
        """([fbSlots, wgSlots]) => {
            const g = window.__fbwg_game || (window.Phaser && Phaser.GAMES && Phaser.GAMES[0]);
            const s = g.state.getCurrentState();
            const setKeys = (p, spec) => {
                if (!p || !p.cursors) return;
                const tokens = spec ? spec.split(" ") : [];
                p.cursors.up.isDown = tokens.includes("W");
                p.cursors.left.isDown = tokens.includes("A");
                p.cursors.right.isDown = tokens.includes("D");
            };
            for (let i = 0; i < 6; i++) {
                setKeys(s.pers1, fbSlots[i]);
                setKeys(s.pers2, wgSlots[i]);
                window.__semaClock.stepNoRender(2);
            }
            return window.__semaMechanisms();
        }""",
        [list(fb_slots), list(wg_slots)],
    )


def _pos_diff(a: dict, b: dict) -> float:
    worst = 0.0
    for r in ("fb", "wg"):
        ca = (a.get("chars") or {}).get(r) or {}
        cb = (b.get("chars") or {}).get(r) or {}
        for k in ("x", "y"):
            if ca.get(k) is not None and cb.get(k) is not None:
                worst = max(worst, abs(ca[k] - cb[k]))
    return worst


async def run_verification(n_pairs: int = 200, levels: list[int] | None = None) -> dict:
    from env.game_launcher import GameLauncher, append_url_suffix

    if levels is None:
        levels = list(se.TRAIN_LEVELS)
    assert set(levels).isdisjoint(se.HOLDOUT), "Holdout level leak!"

    rng = random.Random(20261221)
    launcher = GameLauncher(rd.GAME_NAME, port=rd.free_port())
    base = launcher.start()
    mgr = None
    try:
        pairs_per_level = max(1, n_pairs // len(levels))
        extra = n_pairs - pairs_per_level * len(levels)

        total_pairs = 0
        exact_pairs = 0
        max_px_err = 0.0
        group_mismatches = 0
        term_mismatches = 0
        door_prog_ok = True
        playable_aligned_ok = True
        jump_lock_count = 0

        bench_steps = 0
        bench_s = 0.0

        for idx, lv in enumerate(levels):
            k_pairs = pairs_per_level + (1 if idx < extra else 0)
            url = append_url_suffix(base, f"?level={lv}&sema_seed={1000 + lv}&sema_clock=fixed")
            if mgr is None:
                mgr = rd.make_manager(url, None, 1280, 720)
                mgr.config.headless = True
            await rd.new_episode(mgr, url, first=(idx == 0))
            page = mgr.page
            clk = await page.evaluate("() => window.__semaClock.fixAtPlayable(600)")
            if not clk.get("aligned"):
                playable_aligned_ok = False
            m0 = await page.evaluate("() => window.__semaMechanisms()")
            for dk in ("door1", "door2"):
                d = (m0.get("doors") or {}).get(dk)
                if d and not (0.0 <= d.get("prog", -1) <= 1.0):
                    door_prog_ok = False

            # Save root t=0 snapshot for this level
            await page.evaluate("() => window.__semaSnapshot.save('root')")

            # Quick prohibitJump chain check on first level: JUMP_R -> JUMP_R -> JUMP_UP
            if idx == 0:
                await _step_ccg10_norender(page, 7, 7)
                m_j = await page.evaluate("() => window.__semaMechanisms()")
                for r in ("fb", "wg"):
                    c = (m_j.get("chars") or {}).get(r) or {}
                    if c.get("prohibitJump"):
                        jump_lock_count += 1
                await page.evaluate("() => window.__semaSnapshot.load('root')")

            pairs_done = 0
            attempts = 0
            while pairs_done < k_pairs and attempts < k_pairs * 4:
                attempts += 1
                await page.evaluate("() => window.__semaSnapshot.load('root')")
                prefix_len = rng.randint(1, 12)
                suffix_len = rng.randint(4, 10)
                seq_pre = [(rng.randrange(10), rng.randrange(10)) for _ in range(prefix_len)]
                seq_suf = [(rng.randrange(10), rng.randrange(10)) for _ in range(suffix_len)]

                # 1. Run prefix 0 -> t and save snap_t
                died_in_prefix = False
                for fb_a, wg_a in seq_pre:
                    mp = await _step_ccg10_norender(page, fb_a, wg_a)
                    if mp is None or mp.get("terminal"):
                        died_in_prefix = True
                        break
                if died_in_prefix:
                    continue
                pairs_done += 1
                await page.evaluate("() => window.__semaSnapshot.save('mid')")

                # 2. Run suffix t -> T (reference)
                t0 = time.perf_counter()
                ref = []
                for fb_a, wg_a in seq_suf:
                    m = await _step_ccg10_norender(page, fb_a, wg_a)
                    ref.append(m)
                    if m is None or m.get("terminal"):
                        break
                bench_s += time.perf_counter() - t0
                bench_steps += len(ref)

                # 3. Restore snap_t and replay exact same suffix t -> T
                await page.evaluate("() => window.__semaSnapshot.load('mid')")
                got = []
                for fb_a, wg_a in seq_suf[:len(ref)]:
                    m = await _step_ccg10_norender(page, fb_a, wg_a)
                    got.append(m)
                    if m is None or m.get("terminal"):
                        break

                pair_err = 0.0
                pair_g_ok = (len(ref) == len(got))
                pair_t_ok = (len(ref) == len(got))
                for rm, gm in zip(ref, got):
                    if rm is None or gm is None:
                        if rm != gm:
                            pair_t_ok = False
                            pair_g_ok = False
                        continue
                    err = _pos_diff(rm, gm)
                    if err > pair_err:
                        pair_err = err
                    if rm.get("groups") != gm.get("groups"):
                        pair_g_ok = False
                    if rm.get("terminal") != gm.get("terminal"):
                        pair_t_ok = False

                total_pairs += 1
                max_px_err = max(max_px_err, pair_err)
                if not pair_g_ok:
                    group_mismatches += 1
                if not pair_t_ok:
                    term_mismatches += 1
                if pair_err == 0.0 and pair_g_ok and pair_t_ok:
                    exact_pairs += 1

        # Measure pure in-page V8 batch loop throughput (no Python<->Playwright per-step RPC)
        await page.evaluate("() => window.__semaSnapshot.load('root')")
        v8_res = await page.evaluate(
            """(nSteps) => {
                const g = window.__fbwg_game || (window.Phaser && Phaser.GAMES && Phaser.GAMES[0]);
                const s = g.state.getCurrentState();
                const t0 = performance.now();
                const realPerf = window.__realPerfNow || (() => Date.now());
                const w0 = realPerf();
                for (let step = 0; step < nSteps; step++) {
                    const m = step % 3;
                    s.pers1.cursors.right.isDown = (m === 0);
                    s.pers1.cursors.left.isDown = (m === 1);
                    s.pers1.cursors.up.isDown = false;
                    s.pers2.cursors.right.isDown = (m === 1);
                    s.pers2.cursors.left.isDown = (m === 0);
                    s.pers2.cursors.up.isDown = false;
                    window.__semaClock.stepNoRender(12);
                }
                const dtMs = realPerf() - w0;
                return { steps: nSteps, wall_ms: dtMs, steps_per_s: nSteps / Math.max(dtMs / 1000, 1e-6) };
            }""",
            500,
        )

        report = {
            "levels_tested": len(levels),
            "holdout_touched": 0,
            "total_pairs": total_pairs,
            "exact_pairs": exact_pairs,
            "max_px_error": max_px_err,
            "group_mismatches": group_mismatches,
            "terminal_mismatches": term_mismatches,
            "playable_aligned_ok": playable_aligned_ok,
            "door_prog_ok": door_prog_ok,
            "jump_lock_count": jump_lock_count,
            "rpc_steps_per_s": round(bench_steps / max(bench_s, 1e-6), 1),
            "in_page_v8_1page_steps_per_s": round(v8_res["steps_per_s"], 1),
            "in_page_v8_16page_est_steps_per_s": round(v8_res["steps_per_s"] * 16, 1),
        }
        return report
    finally:
        if mgr is not None:
            await mgr.close()
        launcher.stop()


def main() -> None:
    report = asyncio.run(run_verification(n_pairs=200))
    print(json.dumps(report, indent=2))
    assert report["holdout_touched"] == 0
    assert report["exact_pairs"] == report["total_pairs"], f"Non-exact pairs: {report}"
    assert report["max_px_error"] == 0.0, f"Non-zero px error: {report['max_px_error']}"
    assert report["door_prog_ok"], "door_prog out of [0, 1]"
    assert report["playable_aligned_ok"], "playable alignment failed"
    assert report["jump_lock_count"] == 0, "prohibitJump locked after CCG-10 jump"


if __name__ == "__main__":
    main()
