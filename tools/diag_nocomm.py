"""Why does a team without a channel win? Replays the stronger family without a channel on the levels it manages, game by game.

  .venv/bin/python tools/diag_nocomm.py --cases mech1:7 mech2:20 --pairs 64 --out DIR

Diagnosis only, on seeds of its own (SEED0 .. +999): above the scenario seeds of the production tools (< 1_299_000_000), below the
selection seeds (1_300_000_000) and the final test. No training. No family with a channel is loaded. Needs the switch `conflict.diag`
of batch_rollout.js, which exists on this branch only.

Both games of a pair have the same start and the same random numbers, so they are the same game until something differs.
For every game won:
  cross     the very same key presses in the other branch (mech2: the other theta; mech1: the other delay, the delayed character's
            presses moved by 80 steps). If that wins too, these presses do not depend on what is hidden: `fixed`.
  t_see     first step at which the own observation differs between the two branches, given the same presses (mech1: of the partner
            that is not delayed). Before it nobody can know.
  t_body    first step at which a character itself is somewhere else because of it, i.e. where the hidden thing begins to matter.
Controls, played by the policy itself. mech2: the flipped group is shown to both in the other state (`flip`) or not at all (`hide`).
mech1: everything the delayed partner has done is shown to the other one as at the start (`start`), as if done already (`done`), or not
at all (`hide`), and the partner's door is not shown.
Classes of the games won, decided in this order:
  fixed    the presses also win in the other branch, or (mech2) the policy still wins when it is shown the opposite, or (mech1) still
           wins when it is shown nothing that the partner has done: what is hidden is not needed.
  waited   mech1: stood still (within 96 px) >= 20 steps until something in view changed
  late     found out only after it had mattered, or after a trip of > 25 steps, and took > 25 steps longer than `view` on the same start
  saw      the rest: saw it itself in time
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)
import conflict_scenarios as cs  # noqa: E402
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402

SEED0 = 1_299_500_000
TEACHERS = ROOT / "experiments/stage05/teachers_v31"
SET = ROOT / "experiments/stage05/conflict_set.json"
CHUNK, PAD, WAIT, NEAR, LONGER = 16, 30, 20, 96, 25
DEV = slice(218, 358)


def strong_family(mech: str, level: int) -> str:
    fam = json.loads(SET.read_text())["levels"][mech][str(level)]["strong_no_comm"]
    assert fam in ("no_comm_mlp", "no_comm_gru")
    return fam


def cases_over_limit() -> list[tuple[str, int]]:
    d = json.loads(SET.read_text())["levels"]
    return [(m, int(lv)) for m in d for lv, r in d[m].items() if max(r["no_comm"].values()) > 0.70]


class Case:
    """One level and mechanism with its page, weights and resting places of the devices."""

    def __init__(self, env: s5.LevelEnv, mech: str, pairs: int):
        cs.assert_not_holdout(env.level)
        assert pairs <= 1000
        self.env, self.mech, self.lv = env, mech, env.level
        self.budget, _ = sb._load_frozen_budget(self.lv, TEACHERS)
        self.family = strong_family(mech, self.lv)
        self.sets = [c for _, c in s5.eval_set(self.lv, mech, 2 * pairs, SEED0)]
        self.w = {f: self.weights(f) for f in (self.family, s5.VIEW)}
        self.recv = {}
        for i, d in enumerate(env.devices):
            if d["g"] is not None and not d["trig"]:
                self.recv.setdefault(d["g"], []).append(i)

    def weights(self, fam: str):
        pol = s5.tt.TeacherPolicy.from_checkpoint(TEACHERS / fam / f"level_{self.lv:02d}.pt", device="cpu")
        s5.require_current(pol.metadata, fam, self.lv)
        t = float(pol.metadata.get("temperature", 0.0))
        return s5.at_temperature(pol.actor, t), not t

    async def play(self, fam: str | None, confs: list, *, diag: list | None = None, actions: list | None = None, obs: bool = False) -> list[dict]:
        w, greedy = self.w[fam] if fam else (None, False)
        eps = []
        for k, c in enumerate(confs):
            js = c.to_js_config()
            if diag and diag[k]:
                js["diag"] = diag[k]
            eps.append({"seed": c.seed, "conflict": js, "jitter": s5._jitter_for(self.lv, c.seed)})
            if actions:
                eps[-1]["actions"] = actions[k].tolist()
        out = []
        for i in range(0, len(eps), CHUNK):
            out += await self.env.play(w, eps[i:i + CHUNK], comm=False, greedy=greedy, obs=obs, protocol=None)
        return out

    def won(self, e: dict, c) -> bool:
        if self.mech != "mech1":
            return e["outcome"] == "success"
        return s5.active_budget_win(e["outcome"], e["steps"], max(c.private_delay_fb, c.private_delay_wg), self.budget)

    async def measure_poses(self) -> dict:
        """Where every device rests at the start and, for what a group moves, in its other state: 90 idle steps, all in view."""
        base = s5.lift(cs.build_conflict_scenario(self.lv, "mech2", theta="A", seed=SEED0, flip_groups=()))
        idle = np.zeros((90, 2), int)
        groups = sorted(self.recv)
        confs = [base] + [dataclasses.replace(base, phase_theta="B", flip_groups=(g,), group_phase_overrides={str(g): 1}) for g in groups]
        eps = await self.play(None, confs, actions=[idle] * len(confs), obs=True)

        def pose(e, i, t):
            o = e["obs"][t, 0]
            r = o[218 + 7 * i:225 + 7 * i]
            return int(r[3]), [float(o[0] * 1248 + r[1] * 1248), float(o[1] * 928 + r[2] * 928), float(r[4]), float(r[5])]
        self.poses, self.start = {}, {}
        for i, d in enumerate(self.env.devices):
            st, p = pose(eps[0], i, 0)
            self.poses[i], self.start[i] = [None, None], st
            self.poses[i][st] = p
        for g, e in zip(groups, eps[1:]):
            for i in self.recv[g]:
                st, p = pose(e, i, e["steps"] - 1)
                if st != self.start[i]:
                    self.poses[i][st] = p
        return self.poses

    def diag(self, fb: dict, wg: dict | None = None) -> dict | None:
        show = [{str(k): v for k, v in (x or {}).items()} for x in (fb, wg)]
        return {"show": show, "poses": {str(i): p for i, p in self.poses.items()}} if show[0] or show[1] else None

    # ---- the same presses in the other branch
    def crossed(self, e: dict, c, other) -> np.ndarray:
        a = np.vstack([e["actions"], np.zeros((PAD, 2), np.uint8)]).astype(int)
        if self.mech == "mech1":
            r = 0 if c.delayed_role == "fb" else 1
            mine, d = e["actions"][:, r].astype(int), 80
            later = max(other.private_delay_fb, other.private_delay_wg) > 0
            mine = np.concatenate([np.zeros(d, int), mine]) if later else mine[d:]
            n = max(len(mine), len(e["actions"])) + PAD
            a = np.zeros((n, 2), int)
            a[:len(mine), r], a[:len(e["actions"]), 1 - r] = mine, e["actions"][:, 1 - r]
        return a[:self.env.H]


def absolute(obs: np.ndarray) -> np.ndarray:
    """Device rows with places on the map instead of relative ones; out of sight stays 0. [T, devices, 7]"""
    r = obs[:, DEV].reshape(len(obs), 20, 7).astype(float).copy()
    seen = np.abs(r).sum(2) > 0
    r[..., 1] = (r[..., 1] + obs[:, None, 0]) * seen
    r[..., 2] = (r[..., 2] + obs[:, None, 1]) * seen
    return r


def first(mask: np.ndarray) -> int | None:
    k = np.flatnonzero(mask)
    return int(k[0]) if len(k) else None


def analyse(cas: Case, e: dict, x: dict, c, view_steps: float) -> dict:
    n = min(e["steps"], x["steps"])
    roles = (0, 1) if cas.mech == "mech2" else ((1,) if c.delayed_role == "fb" else (0,))
    best = {"t_see": None, "t_body": None, "who": None, "devices": [], "by_role": {}}
    for r in roles:
        A, B = absolute(e["obs"][:n, r]), absolute(x["obs"][:n, r])
        body = np.hypot(e["states"][:n, 4 * r] - x["states"][:n, 4 * r], e["states"][:n, 4 * r + 1] - x["states"][:n, 4 * r + 1]) > 1
        tb = first(body)
        tb = None if tb is None else tb + 1                # the observation after that step is the first from another place
        dd = (np.abs(A - B)[..., [0, 1, 2, 3, 4]] > (0.01, 2 / 1248, 2 / 928, .01, .01)).any(2)
        door = (np.abs(e["obs"][:n, r, 17:20] - x["obs"][:n, r, 17:20]) > .01).any(1)
        ts = first(dd.any(1) | door)
        upto = n if tb is None else tb
        cues = sorted(set(np.flatnonzero(dd[:upto].any(0)).tolist()))
        best["by_role"][("fb", "wg")[r]] = {"t_see": ts, "t_body": tb, "devices": cues}
        if ts is not None and (best["t_see"] is None or ts < best["t_see"]):
            best.update(t_see=ts, who=("fb", "wg")[r])
        if tb is not None and (best["t_body"] is None or tb < best["t_body"]):
            best["t_body"] = tb
        best["devices"] = sorted(set(best["devices"]) | set(cues))
    if cas.mech == "mech1":                                # the delayed one, 80 steps later: where it gets into trouble
        d, k = (0 if c.delayed_role == "fb" else 1), 80 if max(c.private_delay_fb, c.private_delay_wg) == 0 else -80
        P, Q = e["states"][:, [4 * d, 4 * d + 1]], x["states"][:, [4 * d, 4 * d + 1]]
        P, Q, off = (P, Q[80:], 80) if k > 0 else (P[80:], Q, 0)
        m = min(len(P), len(Q))
        t = first(np.hypot(*(P[:m] - Q[:m]).T) > 4)
        best["t_partner"] = None if t is None else t + 1 + off
    # stood still until something in view changed
    waited = 0
    for r in roles:
        p, A, i = e["states"][:, [4 * r, 4 * r + 1]], absolute(e["obs"][:, r]), 0
        kept = (A[1:, :, 0] > 0) & (A[:-1, :, 0] > 0)      # in view before and after
        change = np.r_[False, (kept & ((np.abs(np.diff(A[..., 3], axis=0)) > .5) | (np.abs(np.diff(A[..., 4], axis=0)) > .02))).any(1)]
        while i < e["steps"]:
            far = np.flatnonzero(np.hypot(*(p[i:] - p[i]).T) > NEAR)
            j = i + (int(far[0]) if len(far) else e["steps"] - i)
            if j - i >= WAIT and j < e["steps"] and change[max(i, j - 12):j + 1].any():
                waited = max(waited, j - i)
            i = max(j, i + 1)
    best["waited"] = waited
    tau = max(c.private_delay_fb, c.private_delay_wg)
    best["longer_than_view"] = float(e["steps"] - tau - view_steps)
    return best


def classify(mech: str, r: dict) -> tuple[str, str]:
    """Class of a game won, and what shows it."""
    if r["cross_won"]:
        return "fixed", "same presses win in the other branch"
    if mech == "mech1" and r["cross"][0] == "success":
        return "fixed", "same presses get there in the other branch, over the time limit"
    if r["sibling_covers"]:
        return "fixed", "the presses of the other game of the pair win here too"
    key = "c_flip" if mech == "mech2" else "c_start"
    if mech == "mech1" and not r[key]["applied"]:
        return "fixed", "never sees anything the partner did"
    if r[key]["won"]:
        return "fixed", "wins although shown the opposite" if mech == "mech2" else "wins although shown nothing the partner did"
    if mech == "mech1" and r["waited"] >= WAIT:
        return "waited", "loses when the change is not shown"
    touched_first = mech == "mech2" and r["t_body"] is not None and (r["t_see"] is None or r["t_see"] > r["t_body"])
    if touched_first or (r["longer_than_view"] > LONGER and (r["t_see"] is None or r["t_see"] > LONGER)):
        return "late", "loses when shown wrongly"
    return "saw", "loses when shown wrongly"


def partner_work(cas: Case, e: dict, c) -> list[int]:
    """Devices moved by the delayed character alone: buttons and levers it changed, what their groups move, and loose things near it."""
    d = 0 if c.delayed_role == "fb" else 1
    P = np.vstack([e["states"][:1], e["states"]])
    dev, out = cas.env.devices, set()
    for t, _f, i, _v in e["events"]:
        if not dev[i]["trig"]:
            continue
        near = [np.hypot(P[t, 4 * r] - dev[i]["x"], P[t, 4 * r + 1] - dev[i]["y"]) for r in (d, 1 - d)]
        if near[0] < near[1]:
            out |= {i, *cas.recv.get(dev[i]["g"], [])}
    return sorted(out)


async def run_case(env: s5.LevelEnv, mech: str, pairs: int) -> dict:
    t0 = time.time()
    cas = Case(env, mech, pairs)
    await cas.measure_poses()
    S = cas.sets
    base = await cas.play(cas.family, S, obs=True)
    view = await cas.play(s5.VIEW, [s5.lift(c) for c in S])
    other = [S[k ^ 1] for k in range(len(S))]
    cross = await cas.play(None, other, actions=[cas.crossed(e, c, o) for e, c, o in zip(base, S, other)], obs=True)
    tau = lambda c: max(c.private_delay_fb, c.private_delay_wg)  # noqa: E731
    vs = [e["steps"] - tau(c) for e, c in zip(view, S) if cas.won(e, c)]
    med = float(np.median(vs)) if vs else float("nan")
    for i in range(len(env.devices)):                      # what the idle run did not show (pressed buttons, pulled levers): as met in the games
        for st in (0, 1):
            if cas.poses[i][st] is None:
                got = [a[a[:, i, 0] > 0][:, i] for e in base for r in (0, 1) for a in [absolute(e["obs"][:, r])]]
                got = np.concatenate([g[g[:, 3] == st] for g in got])
                if len(got):
                    m = np.median(got, axis=0)
                    cas.poses[i][st] = [float(m[1] * 1248), float(m[2] * 928), float(m[4]), float(m[5])]
    rows = []
    for k, (e, c, x, o, v) in enumerate(zip(base, S, cross, other, view)):
        branch = str(tau(c)) if mech == "mech1" else c.phase_theta
        a = analyse(cas, e, x, c, v["steps"] - tau(c) if cas.won(v, c) else med)
        won, cw = cas.won(e, c), cas.won(x, o)
        rows.append({"k": k, "seed": c.seed, "branch": branch, "delayed": c.delayed_role, "won": won, "outcome": e["outcome"], "steps": e["steps"],
                     "left": (cas.budget - (e["steps"] - tau(c))) if mech == "mech1" else env.H - e["steps"],
                     "view_won": cas.won(v, c), "view_steps": v["steps"], "cross_won": cw,
                     "cross": [x["outcome"], x["steps"]], **a,
                     "partner_work": partner_work(cas, e, c) if mech == "mech1" else []})
    for k, r in enumerate(rows):
        r["sibling_covers"] = bool(rows[k ^ 1]["won"] and rows[k ^ 1]["cross_won"])
    # controls
    flips = [i for g in s5.select_mech2_flip_group(env.level) for i in cas.recv[g]] if mech == "mech2" else []
    controls = {}
    if mech == "mech2":
        for name in ("flip", "hide"):
            controls[name] = [cas.diag({i: name for i in flips}, {i: name for i in flips})] * len(S)
    else:
        for name in ("start", "done", "hide"):
            dg = []
            for r, c in zip(rows, S):
                show = {}
                me = 1 if c.delayed_role == "fb" else 0
                seen = absolute(base[r["k"]]["obs"][:, me])[..., 0] > 0
                loose = [i for i in r["devices"] if env.devices[i]["g"] is None]
                for i in [i for i in sorted({*r["partner_work"], *loose}) if seen[:, i].any()]:
                    m = "hide" if name == "hide" else cas.start[i] if name == "start" else 1 - cas.start[i]
                    if m == "hide" or cas.poses[i][m]:
                        show[i] = m
                g = cas.diag(*((None, show) if c.delayed_role == "fb" else (show, None))) if show else None
                if g:
                    g["no_door"] = [me == 0, me == 1]
                dg.append(g)
            controls[name] = dg
    for name, dg in controls.items():
        res = await cas.play(cas.family, S, diag=dg)
        for r, e, b, c, g in zip(rows, res, base, S, dg):
            n = min(e["steps"], b["steps"])
            r[f"c_{name}"] = {"applied": bool(g), "won": cas.won(e, c), "outcome": e["outcome"], "steps": e["steps"],
                              "t_act": first((e["actions"][:n] != b["actions"][:n]).any(1))}
    for r in rows:
        r["class"], r["why"] = classify(mech, r) if r["won"] else (None, None)
    return {"level": env.level, "mech": mech, "family": cas.family, "greedy": cas.w[cas.family][1], "pairs": pairs, "seed0": SEED0,
            "budget": cas.budget, "horizon": env.H, "flip_groups": list(s5.select_mech2_flip_group(env.level)) if mech == "mech2" else [],
            "devices": env.devices, "poses": cas.poses, "wall_s": round(time.time() - t0, 1), "rows": rows}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", help="mech1:7 ...; default: all over the limit of 70 %%")
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cases] if a.cases else cases_over_limit()
    a.out.mkdir(parents=True, exist_ok=True)
    levels, sem = sorted({lv for _, lv in cases}), asyncio.Semaphore(a.jobs)

    async def one(lv: int) -> None:
        async with sem:
            async with s5.LevelEnv(lv, points=1) as env:
                for m, l2 in cases:
                    f = a.out / f"{m}_{lv:02d}.json"
                    if l2 != lv or f.exists():
                        continue
                    d = await run_case(env, m, a.pairs)
                    f.write_text(json.dumps(d))
                    print(m, lv, d["wall_s"], "s", flush=True)
    await asyncio.gather(*[one(lv) for lv in levels])


if __name__ == "__main__":
    asyncio.run(main())
