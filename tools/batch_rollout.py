"""Stage 0 driver of the in-page batch rollout: N concurrent game pages, each playing whole episodes by itself
(tools/recorder/batch_rollout.js; docs/ARCHITECTURE_V3.md 3.1 item 5).

  .venv/bin/python tools/batch_rollout.py [--pages 16] [--steps 20000] [--no-net]     throughput, measured by wall clock

Python sends the weights and the episode list once per call and gets trajectories back; nothing crosses per step.
Holdout levels are refused.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / "third_party" / "GameScaling" / "evaluation" / "bench_eval" / "gameworld"
for _p in (str(Path(__file__).resolve().parent), str(GW)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import record_demo as rd  # noqa: E402
import seed_rounds as sr  # noqa: E402
import sidecar_events as se  # noqa: E402

OBS_DIM, HIDDEN, OUT = 358, 240, 16                       # observation version 1, see batch_rollout.js
OBS_DIM_V2, N_ACT = 384, 10                               # observation version 2 (TaskQueue + DAG waypoint + Mech I/II), 6 messages
OBS_DIM_V3, N_COMM, OUT_V3 = 393, 7, 17                   # version 3: with the REPORT heard last, 7 messages (strict-v3.3)
COMM_PRIMITIVES: tuple[str, ...] = ("NONE", "NEED", "HOLD", "READY", "RELEASE", "ACK", "REPORT")
N_WEIGHTS = OBS_DIM * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT + OUT
N_WEIGHTS_V2 = OBS_DIM_V2 * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT + OUT
N_WEIGHTS_V3 = OBS_DIM_V3 * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * OUT_V3 + OUT_V3
GRU_HIDDEN = 128                                           # no-communication teacher, observation + elapsed time
N_WEIGHTS_GRU = ((OBS_DIM_V2 + 1) * HIDDEN + HIDDEN + HIDDEN * GRU_HIDDEN + GRU_HIDDEN
                 + 2 * (GRU_HIDDEN * 3 * GRU_HIDDEN + 3 * GRU_HIDDEN) + GRU_HIDDEN * N_ACT + N_ACT)
N_WEIGHTS_GRU_V3 = N_WEIGHTS_GRU + (OBS_DIM_V3 - OBS_DIM_V2) * HIDDEN
STEP_FRAMES = 12


TRIGGER_STARTS = ROOT / "configs" / "trigger_starts.json"   # made by tools/make_trigger_starts.py, training levels only
TRIGGERS_JS = """() => { const g = window.__fbwg_game || Phaser.GAMES[0], out = [];
  g.state.getCurrentState().objects.forEach((o, i) => { if (o.signal == null) return;
    const p = o.options.properties || {}, k = p.group == null ? NaN : parseInt(p.group, 10);
    out.push({device: i, type: o.options.type, group: Number.isNaN(k) ? null : k, x: o.options.x, y: o.options.y, on: +o.state ? 1 : 0}); });
  return out; }"""


@functools.lru_cache(maxsize=1)
def trigger_starts() -> dict[int, list[dict]]:
    """Level -> its triggers and whether each is pressed when the level starts: a fact of the map, the same in every game."""
    return {int(lv): rows for lv, rows in json.loads(TRIGGER_STARTS.read_text(encoding="utf-8"))["levels"].items()}


async def install_trigger_starts(page, level: int) -> None:
    """Give a freshly loaded page the table of its level, for the memory of the characters; refuse a level that starts otherwise."""
    rows = trigger_starts().get(level)
    if rows is not None and (found := await page.evaluate(TRIGGERS_JS)) != rows:
        raise RuntimeError(f"level {level} does not start as in {TRIGGER_STARTS.name}: {found}")
    await page.evaluate("rows => { window.__semaTriggerStarts = rows; }", rows)


def level_seed(level: int) -> int:
    return 1000 + level


def random_weights(seed: int = 0, scale: float = 1.0, obs_dim: int = OBS_DIM) -> np.ndarray:
    """An untrained policy in the layout of batch_rollout.js (He initialisation, zero biases)."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in ((obs_dim, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, OUT_V3 if obs_dim == OBS_DIM_V3 else OUT)):
        parts += [rng.normal(0, scale * (2 / n_in) ** 0.5, n_in * n_out), np.zeros(n_out)]
    return np.concatenate(parts).astype(np.float32)


def random_weights_v2(seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Untrained v2 (384-dim) policy weights matching batch_rollout.js v2 layout (154,096 float32s)."""
    return random_weights(seed=seed, scale=scale, obs_dim=OBS_DIM_V2)


def random_weights_v3(seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Untrained weights for observation version 3 and 7 messages."""
    return random_weights(seed=seed, scale=scale, obs_dim=OBS_DIM_V3)


def serialize_dag_nodes(level: int) -> list[dict]:
    """Serialize a training level's DAG skeleton into compact JSON dicts for batch_rollout.js `cfg.dagNodes`."""
    import dag_pbrs as dp
    import route_plan as rp

    pbrs = dp.get_dag_pbrs(level)
    out = []
    for nid in pbrs.skeleton.topo_order:
        nd = pbrs.skeleton.nodes_by_id[nid]
        op_idx = 0 if nd.primary_operator == "fb" else (1 if nd.primary_operator == "wg" else None)
        trig_xy = None
        is_hold = False
        if nd.group is not None:
            pts = pbrs._group_triggers.get(nd.group) or []
            if level == 8 and nd.group in pbrs._ball_triggers:  # trial: the ball that presses it, where the map starts it, as dag_pbrs._trigger_xy
                trig_xy = [float(v) for v in pbrs._ball_triggers[nd.group]["pos"]]
            elif pts:
                trig_xy = [float(pts[0][0]), float(pts[0][1])]
            is_hold = rp.trigger_mode(level, nd.group) == "hold"
        out.append({
            "id": nd.id,
            "kind": nd.kind,
            "group": nd.group,
            "milestone": nd.milestone,
            "op": op_idx,
            "fb_xy": list(nd.median_pos_fb) if nd.median_pos_fb else None,
            "wg_xy": list(nd.median_pos_wg) if nd.median_pos_wg else None,
            "trig_xy": trig_xy,
            "is_hold": is_hold,
            "preds": sorted(pbrs.skeleton.predecessors[nid]),
        })
    return out


def decode(ep: dict, obs_dim: int | None = None) -> dict:
    """The base64 arrays of one episode as numpy (observation version 1, 2 or 3)."""
    def arr(key, dtype, *shape):
        return np.frombuffer(base64.b64decode(ep[key]), dtype=dtype).reshape(ep["steps"], *shape)
    out = dict(ep, actions=arr("actions", np.uint8, 2), logp=arr("logp", np.float32, 2), states=arr("states", np.float32, 10))
    if "obs" in ep:
        raw = np.frombuffer(base64.b64decode(ep["obs"]), dtype=np.float32)
        inferred = obs_dim if obs_dim is not None else (raw.size // (2 * ep["steps"]) if ep["steps"] > 0 else OBS_DIM)
        out["obs"] = raw.reshape(ep["steps"], 2, inferred)
    if "commActions" in ep:
        out["commActions"] = arr("commActions", np.uint8, 2)
    if "travel" in ep:
        out["travel"] = np.frombuffer(base64.b64decode(ep["travel"]), dtype=np.float32).reshape(ep["steps"], len(ep["dev0"]))
    if "commLogp" in ep:
        out["commLogp"] = arr("commLogp", np.float32, 2)
    if "commMask" in ep:
        out["commMask"] = arr("commMask", np.uint8, 2)
    return out


class RolloutPool:
    """N pages, each its own browser with one level."""

    def __init__(self, pages: int = 16, headless: bool = True):
        self.n, self.headless = pages, headless
        self.managers: list = [None] * pages
        self.levels: list[int | None] = [None] * pages
        self.loads: list[int] = []                         # every level that was opened
        self.on_request = None                             # called with every request of the pages (set before load)

    @property
    def pages(self):
        return [m.page if m else None for m in self.managers]

    async def __aenter__(self) -> "RolloutPool":
        from env.game_launcher import GameLauncher

        self.launcher = GameLauncher(rd.GAME_NAME, port=rd.free_port())
        self.base = self.launcher.start()
        self._starting = asyncio.Lock()                    # browsers started at the same time do not get the game loaded
        return self

    async def __aexit__(self, *exc) -> None:
        await asyncio.gather(*[m.close() for m in self.managers if m], return_exceptions=True)
        self.launcher.stop()

    async def load(self, i: int, level: int, seed: int | None = None, *, allow_holdout: bool = False) -> None:
        """A fresh load of `level` in page i, frozen at the first playable frame."""
        from env.game_launcher import append_url_suffix

        if not allow_holdout and (level in se.HOLDOUT or level not in se.TRAIN_LEVELS):
            raise PermissionError(f"level {level} is not a training level")
        self.loads.append(level)
        url = append_url_suffix(self.base, f"?level={level}&sema_seed={level_seed(level) if seed is None else sr.guard(seed)}&sema_clock=fixed")
        first = self.managers[i] is None
        if first:
            self.managers[i] = rd.make_manager(url, None, 1280, 720)
            self.managers[i].config.headless = self.headless
        m = self.managers[i]
        if first:
            async with self._starting:
                await m.start()
                m.page.on("request", lambda q: self.on_request and self.on_request(q))
                await rd.new_episode(m, url, first=False)
        else:
            await rd.new_episode(m, url, first=False)
        fix = await m.page.evaluate("() => window.__semaClock.fixAtPlayable(600)")
        if not fix.get("aligned"):
            raise RuntimeError(f"level {level}: clock not aligned: {fix}")
        await install_trigger_starts(m.page, level)
        self.levels[i] = level

    async def run_page(self, i: int, weights: np.ndarray | None, cfg: dict) -> dict:
        for ep in cfg["episodes"]:                         # whoever calls: a game of a seed that is played once stops here
            sr.guard(ep.get("seed"))
        blob = None if weights is None else base64.b64encode(weights.astype("<f4").tobytes()).decode()
        return await self.pages[i].evaluate("([w, cfg]) => window.__semaBatchRollout(w, cfg)", [blob, cfg])

    async def run(self, weights: np.ndarray | None, cfgs: list[dict]) -> tuple[list[dict], float]:
        """One call per page, all at once; also the wall time from the first call to the last answer."""
        t = time.perf_counter()
        res = await asyncio.gather(*[self.run_page(i, weights, c) for i, c in enumerate(cfgs)])
        return list(res), time.perf_counter() - t


async def throughput(pages: int, steps: int, net: bool, levels: list[int] | None = None, warm: int = 3000, repeats: int = 1) -> dict:
    """Decision steps per second of `pages` concurrent pages by wall clock; every step is 12 full physics frames."""
    levels = levels or se.TRAIN_LEVELS[:pages]
    w = random_weights(0) if net else None
    cfg = lambda i, m, s: {"episodes": [{"seed": s * 1000 + i * 16 + k} for k in range(4)], "minSteps": m}  # noqa: E731
    async with RolloutPool(pages) as pool:
        for i in range(pages):
            await pool.load(i, levels[i % len(levels)])
        await pool.run(w, [cfg(i, warm, 1) for i in range(pages)])
        runs = []
        for r in range(repeats):
            res, wall = await pool.run(w, [cfg(i, steps, 2 + r) for i in range(pages)])
            n, frames = sum(x["steps"] for x in res), sum(x["frames"] for x in res)
            if frames != n * STEP_FRAMES:
                raise RuntimeError("a decision step was not 12 frames")
            runs.append({"steps": n, "frames": frames, "episodes": sum(x["played"] for x in res), "wall_s": round(wall, 3),
                         "steps_per_s": round(n / wall)})
        return {"pages": pages, "levels": levels[:pages], "mlp": net, "runs": runs,
                "steps_per_s": min(x["steps_per_s"] for x in runs), "loads": pool.loads}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000, help="decision steps per page")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--levels", type=int, nargs="*")
    a = ap.parse_args()
    print(json.dumps(asyncio.run(throughput(a.pages, a.steps, not a.no_net, a.levels, repeats=a.repeats)), indent=1))


if __name__ == "__main__":
    main()
