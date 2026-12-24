"""SEMA v3.1 Stage 0.5: train one privileged CCG-10 teacher on one level in the real Box2D kernel (docs/ARCHITECTURE_V3.md 5.2).

  .venv/bin/python tools/stage05_train.py --level 5 --family oracle_comm --out checkpoints/stage05
  .venv/bin/python tools/stage05_train.py --all --jobs 4 --out checkpoints/stage05          every level x family, in a queue

Families (same reward, curriculum, scenario mix, step budget and stopping rule; only the policy class differs):
  oracle_comm   3-layer MLP, message primitives delivered through the TaskQueue
  no_comm_gru   GRU over the whole history + elapsed time, no messages ("strong no-comm" of 4.1)
  no_comm_mlp   the network of oracle_comm with the channel cut: separates the value of messages from that of the network
Delta J_oracle is taken against the better of the two no-comm families (tools/stage05_bench.py).

What the teacher is given beyond docs/ARCHITECTURE_V3.md 5.2, and must be reported with the results:
  - Start states. Part of the training episodes begin at snapshots along the reference run of configs/stage0/ref_actions.json
    ("backplay"). Only the states are used; no recorded action is ever a target or an input of the policy.
  - Horizon. A level gets max(300, 1.5 x reference length) decision steps; four references alone take 311-438.
Holdout levels are refused.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "configs" / "stage0" / "ref_actions.json"
FAMILIES = ("oracle_comm", "no_comm_gru", "no_comm_mlp")
MIX = (("none", 0.2), ("mech1", 0.4), ("mech2", 0.4))      # scenarios of the training episodes that start at the beginning
JITTER_PX = 16                                             # start positions vary by up to this much (5.3 uses the same)
EVAL_SEED0 = 1_000_000                                     # model selection; the benchmark uses seeds from 2_000_000
QUANT = 8                                                  # px; positions are rounded to this in the distance cache


def horizon(level: int, refs: dict | None = None) -> int:
    n = (refs or json.loads(REFS.read_text()))[str(level)]["steps"]
    return max(300, math.ceil(1.5 * n / 50) * 50)


class Shaping:
    """Reward and centralized critic state, computed for whole episodes.

    Subgoals, milestones and graph distances are those of tools/dag_pbrs.py; the reward built from them is not its potential
    difference. Along the winning reference runs that one summed to as little as -18.8 (level 15): (gamma - 1) * Phi charges
    for every step at high progress, a jump over a pool falls back to the straight-line distance (100 -> 12 -> 97 tiles),
    and reaching a subgoal is punished by the distance to the next one. Here instead, per step:
      + ALPHA per tile that a character gets closer to its current subgoal than ever before in this episode (standing only)
      + weight of every skeleton node cleared for the first time; + W_DOOR x change of the door progress
      + R_WIN / - C_DEATH at the end, - C_STEP always
    Every term but the last two is bounded by the level, so nothing can be farmed. Credit: a character's own progress goes to
    that character, everything else to both in equal halves; the two add up to the team reward. Group state is that of the doors and
    platforms (what is open), including its value at the start; pulley nodes are cleared when the pulley has moved.
    """
    ALPHA, W_DOOR, R_WIN, C_DEATH, C_STEP = 0.05, 1.0, 10.0, 2.0, 0.01

    def __init__(self, level: int, devices: list, gamma: float):
        self.level, self.gamma = level, gamma
        self.p = dp.get_dag_pbrs(level)
        self.group = [d["g"] for d in devices]
        has_recv = {d["g"] for d in devices if d["g"] is not None and not d["trig"]}
        self.counts = [d["g"] is not None and (not d["trig"] or d["g"] not in has_recv) for d in devices]
        self.pulleys = {}
        nodes = [n.id for n in self.p.skeleton.nodes if n.kind == "pulley_used"]
        for nid in nodes:
            x, y = map(float, nid.removesuffix("_used").split("@")[1].split(","))
            cand = [(math.hypot(d["x"] - x, d["y"] - y), i) for i, d in enumerate(devices) if d["type"] == "pulley"]
            self.pulleys[min(cand)[1]] = nid
        self.travel0 = None                                # pulley positions at the start of the level
        self.cache: dict = {}
        sp = self.p.sidecar["spawn"]
        self.spawn = np.array([sp["fb"][0], sp["fb"][1], 0, 0, sp["wg"][0], sp["wg"][1], 0, 0, 0, 0], np.float32)

    def groups_of(self, dev_state) -> frozenset:
        return frozenset(int(g) for g, c, s in zip(self.group, self.counts, dev_state) if c and s)

    def _dist(self, role: str, x: float, y: float, cleared: frozenset, on: frozenset) -> tuple[str, float | None]:
        """(current subgoal, tiles to it along the graph; None where the graph has no node)"""
        key = (role, int(x // QUANT), int(y // QUANT), cleared, on)
        d = self.cache.get(key)
        if d is None:
            pos = ((key[1] + 0.5) * QUANT, (key[2] + 0.5) * QUANT)
            st = dp.DAGState(fb_pos=pos, wg_pos=pos, groups_on=on, groups_open=on, cleared_nodes=cleared)
            goal = self.p.role_subgoal(role, st)
            on_graph = dp.rp.graph(self.level, role, on)[0].node_of(*pos) is not None
            d = self.cache[key] = (goal.node_id, self.p.d_dag(role, pos, goal.target_xy, on) if on_graph else None)
        return d

    def _clear(self, cleared: frozenset, row, on: frozenset, used: frozenset) -> frozenset:
        return dp.DAGState.from_rollout_step(self.level, row, groups_on=on, groups_open=on, pulleys_used=used,
                                             prev_cleared=cleared).cleared_nodes

    def trace(self, ep: dict, start: dict | None = None) -> dict:
        """r (T, 2: Fireboy's and Watergirl's share), and per state 0..T: progress so far, cleared fraction, distances, groups. State 0 is the start of the episode."""
        T = ep["steps"]
        dev = list(ep["dev0"])
        by_step: dict[int, list] = {}
        for t, _f, i, v in ep["events"]:
            by_step.setdefault(t, []).append((i, v))
        rows = np.vstack([(start or {}).get("row", self.spawn)[None], ep["states"]])
        cleared = (start or {}).get("cleared", frozenset())
        used: frozenset = frozenset()
        on = self.groups_of(dev)
        n_nodes, w = max(1, len(self.p.skeleton.nodes)), self.p.node_weight
        phi, prog, dist = np.zeros(T + 1, np.float32), np.zeros((T + 1, 2), np.float32), np.zeros((T + 1, 2), np.float32)
        groups = np.zeros((T + 1, 8), np.float32)
        ground = np.vstack([ep["obs"][:, :, 4], np.zeros((1, 2), np.float32)]) > 0
        closest: dict = {}                                 # (role, subgoal) -> smallest distance so far
        held = [0.0, 0.0]
        sets, exits = [], [self.p._exits["fb"], self.p._exits["wg"]]
        base, frontier, last, gained = 0.0, 0.0, None, np.zeros((T + 1, 2), np.float32)
        for k in range(T + 1):
            if k:
                ch = by_step.get(k - 1)
                if ch:
                    for i, v in ch:
                        dev[i] = v
                    on = self.groups_of(dev)
                for i, nid in self.pulleys.items():
                    if nid not in used and abs(ep["travel"][k - 1, i] - self.travel0[i]) * 928 >= 2 * dp.PULLEY_USED_PX:
                        used = used | {nid}
            r = rows[k]
            near = tuple(math.hypot(r[a] - e[0], r[a + 1] - e[1]) <= dp.EXIT_CLEAR_DIST_PX for a, e in ((0, exits[0]), (4, exits[1])))
            key = (on, used, near, r[8] >= 0.99, r[9] >= 0.99)
            if key != last:                                # nothing else can clear a node
                cleared, last = self._clear(cleared, r, on, used), key
                base = sum(w(n) for n in cleared)
                frontier = min(1.0, len(self.p.frontier_nodes(cleared)) / 4)
            for c, role in enumerate(("fb", "wg")):
                if k and not ground[k, c]:
                    continue
                goal, d = self._dist(role, r[4 * c], r[4 * c + 1], cleared, on)
                if d is None:
                    continue
                held[c], near_yet = d, closest.get((c, goal))
                if near_yet is None or d < near_yet:
                    gained[k, c] = 0.0 if near_yet is None else self.ALPHA * (near_yet - d)
                    closest[c, goal] = d
            dist[k] = held
            phi[k] = base + self.W_DOOR * (r[8] + r[9])
            prog[k] = len(cleared) / n_nodes, frontier
            for g in on:
                if g < 8:
                    groups[k, g] = 1
            sets.append(cleared)
        both = phi[1:] - phi[:-1] - self.C_STEP
        both[-1] += {"success": self.R_WIN, "death": -self.C_DEATH}.get(ep["outcome"], 0.0)
        rew = gained[1:] + 0.5 * both[:, None]
        phi = phi + gained.cumsum(0).sum(1)
        return {"r": rew, "phi": phi, "prog": prog, "dist": dist, "groups": groups, "rows": rows, "cleared": sets}

    def critic(self, ep: dict, tr: dict, conflict, H: int) -> np.ndarray:
        """The 64 numbers of teacher_obs.build_critic_state for the states 0..T-1, before each decision."""
        T, o = ep["steps"], ep["obs"]
        s = np.zeros((T, to.CRITIC_STATE_DIM), np.float32)
        t = ep["t0"] + np.arange(T)
        delays = (conflict.private_delay_fb, conflict.private_delay_wg) if conflict else (0, 0)
        for a, r in ((0, 0), (12, 1)):
            s[:, a:a + 9] = o[:, r, 0:9]
            s[:, a + 9] = o[:, r, 10]
            s[:, a + 10] = np.clip((delays[r] - t) / 60, 0, 1)
            s[:, a + 11] = 1
            s[:, 24 + 3 * r:27 + 3 * r] = o[:, r, 14:17]
        s[:, 30:38] = tr["groups"][:-1]
        n = min(8, ep["travel"].shape[1])
        first = self.travel_start(ep)[None]
        s[:, 38:38 + n] = np.clip(np.vstack([first, ep["travel"][:-1]])[:, :n], -2, 2)
        s[:, 46] = tr["prog"][:-1, 0]
        s[:, 47:49] = np.minimum(2, tr["dist"][:-1] / 40)
        s[:, 49] = tr["phi"][:-1] / 10
        for k, (a, e) in enumerate(((0, "fb"), (4, "wg"))):
            ex = self.p._exits[e]
            s[:, 50 + k] = np.hypot(tr["rows"][:-1, a] - ex[0], tr["rows"][:-1, a + 1] - ex[1]) <= 40
        s[:, 52] = tr["prog"][:-1, 1]
        s[:, 53] = 1 - t / H
        s[:, 54] = o[:, 0, 373]
        s[:, 55], s[:, 56] = o[:, 1, 365] * o[:, 1, 366], o[:, 0, 365] * o[:, 0, 366]
        s[:, 57:59], s[:, 59:61] = o[:, ::-1, 371], o[:, ::-1, 372]
        s[:, 61], s[:, 62] = min(1, delays[0] / 60), min(1, delays[1] / 60)
        s[:, 63] = 1 if conflict and conflict.phase_theta == "B" else 0
        return s

    def travel_start(self, ep: dict) -> np.ndarray:
        return ep["travel"][0] if len(ep["travel"]) else np.zeros(len(ep["dev0"]), np.float32)


DEVICES_JS = """() => { const g = window.__fbwg_game || Phaser.GAMES[0], s = g.state.getCurrentState();
  return s.objects.map(o => { const p = o.options.properties || {}, k = p.group == null ? null : parseInt(p.group, 10);
    return {type: o.options.type, g: Number.isNaN(k) ? null : k, trig: o.signal != null, x: o.options.x, y: o.options.y}; }); }"""
SAVE_JS = """([acts, H, key]) => { const n = window.__semaBatchRollout(null, {episodes: [{seed: 0, actions: acts}], maxSteps: H,
  obsVersion: 2, comm: false, keepEnd: true}).steps; window.__semaSnapshot.save(key); return n; }"""


class LevelEnv:
    """One browser page with one training level and snapshots along its reference run."""

    def __init__(self, level: int, gamma: float = 0.997, points: int = 80):
        dp.assert_train_level(level)
        self.level, self.gamma = level, gamma
        self.ref = json.loads(REFS.read_text())[str(level)]
        self.H, self.every = horizon(level), max(3, self.ref["steps"] // points)
        self.starts: list[dict] = []

    async def __aenter__(self) -> "LevelEnv":
        self.pool = br.RolloutPool(1)
        await self.pool.__aenter__()
        await self.pool.load(0, self.level)
        self.devices = await self.pool.pages[0].evaluate(DEVICES_JS)
        self.dag = br.serialize_dag_nodes(self.level)
        self.shape = Shaping(self.level, self.devices, self.gamma)
        ep = (await self.play(None, [{"seed": 0, "actions": self.ref["actions"]}], comm=False))[0]
        if ep["outcome"] != "success":
            raise RuntimeError(f"level {self.level}: the reference run no longer wins: {ep['outcome']}")
        self.shape.travel0 = ep["travel"][0]
        tr = self.shape.trace(ep)
        page = self.pool.pages[0]
        await page.evaluate("() => window.__semaSnapshot.save('level_start')")
        for t in range(self.every, ep["steps"] - 3, self.every):
            await page.evaluate(SAVE_JS, [self.ref["actions"][t - self.every:t], self.H, f"ref{t}"])
            self.starts.append({"key": f"ref{t}", "t0": t, "row": ep["states"][t - 1], "cleared": tr["cleared"][t]})
        await page.evaluate("() => { window.__semaSnapshot.load('level_start'); }")
        return self

    async def __aexit__(self, *exc) -> None:
        await self.pool.__aexit__(*exc)

    async def play(self, weights, episodes: list[dict], *, comm: bool, greedy: bool = False, obs: bool = True) -> list[dict]:
        res = await self.pool.run_page(0, weights, {
            "episodes": episodes, "maxSteps": self.H, "greedy": greedy, "obs": obs, "obsVersion": 2, "comm": comm,
            "dagNodes": self.dag, "travel": True})
        return [br.decode(e, obs_dim=br.OBS_DIM_V2) for e in res["episodes"]]


def scenario(level: int, mechanism: str, seed: int) -> tuple[dict, cs.ConflictConfig]:
    """Episode from the start of the level: conflict configuration, start jitter and sampling seed, all from `seed`."""
    cc = cs.build_conflict_scenario(level, mechanism, seed=seed)
    j = np.random.default_rng([seed, level]).integers(-JITTER_PX, JITTER_PX + 1, 2)
    return {"seed": seed, "conflict": cc.to_js_config(), "jitter": [int(j[0]), int(j[1])]}, cc


def eval_set(level: int, mechanism: str, n: int, seed0: int) -> list[tuple[dict, cs.ConflictConfig]]:
    """n balanced episodes: mech1 cycles through delay x delayed role, mech2 through theta."""
    out = []
    for k in range(n):
        ep, cc = scenario(level, mechanism, seed0 + k)
        if mechanism == "mech1":
            cc = cs.build_conflict_scenario(level, "mech1", tau_priv=cs.MECH1_DELAY_CHOICES[k % 3],
                                            delayed_role=("fb", "wg")[k // 3 % 2], seed=seed0 + k)
        elif mechanism == "mech2":
            cc = cs.build_conflict_scenario(level, "mech2", theta="AB"[k % 2], seed=seed0 + k)
        out.append((dict(ep, conflict=cc.to_js_config()), cc))
    return out


def input_scale() -> tuple[torch.Tensor, torch.Tensor]:
    """(scale, shift) of the observation during training. In the observation a whole tile is 0.026, but a jump is decided within
    a tile; the first layer would have to grow by an order of magnitude to see that. merged() folds both into its weights, so
    the finished network has the documented layout and reads the plain observation."""
    k, c = torch.ones(br.OBS_DIM_V2), torch.zeros(br.OBS_DIM_V2)
    k[0], k[1], c[0], c[1] = 20, 15, 0.5, 0.5
    k[[12, 13]], k[[374, 375]] = 5, 10
    for i in range(218, 358, 7):
        k[i + 1:i + 3] = 5
    return k, c


def merged(actor: nn.Module, k: torch.Tensor, c: torch.Tensor) -> nn.Module:
    out = copy.deepcopy(actor)
    first = out.enc[0] if isinstance(out, tt.StrongNoCommGRUActor) else out.fc1
    with torch.no_grad():
        n = len(k)
        first.bias -= first.weight[:, :n] @ (k * c)
        first.weight[:, :n] *= k
    return out


class Learner:
    """MAPPO; feed-forward or recurrent actor, centralized critic with one value per character (their sum is the team's)."""

    def __init__(self, family: str, seed: int = 0, lr: float = 5e-4):
        torch.manual_seed(seed)
        self.family, self.comm, self.gru = family, family == "oracle_comm", family == "no_comm_gru"
        self.actor = tt.StrongNoCommGRUActor() if self.gru else tt.OracleCommMLPActor()
        self.critic = tt.CentralizedCritic()
        self.critic.net[-1] = nn.Linear(self.critic.hidden_dim, 2)
        self.V = self.critic.net
        self.k, self.c = input_scale()
        self.opt = torch.optim.Adam([{"params": self.actor.parameters(), "lr": lr},
                                     {"params": self.critic.parameters(), "lr": 1e-3}], eps=1e-5)
        self.lr, self.mean, self.var, self.count = lr, 0.0, 1.0, 1e-4       # running statistics of the returns
        self.gen = np.random.default_rng(seed)

    def policy(self, **meta) -> tt.TeacherPolicy:
        """With the critic in reward units (it is trained on normalised returns)."""
        critic, std = tt.CentralizedCritic(), math.sqrt(self.var)
        with torch.no_grad():
            for a, b in ((0, 0), (2, 2)):
                critic.net[a].load_state_dict(self.V[b].state_dict())
            critic.net[-1].weight.copy_(self.V[-1].weight.sum(0, keepdim=True) * std)
            critic.net[-1].bias.copy_(self.V[-1].bias.sum(0, keepdim=True) * std + 2 * self.mean)
        # The format knows two modes; no_comm_mlp is an oracle_comm network whose metadata says comm = False.
        return tt.TeacherPolicy(merged(self.actor, self.k, self.c), critic, mode="strong_no_comm" if self.gru else "oracle_comm",
                                metadata=dict(meta, comm=self.comm))

    def weights(self) -> np.ndarray:
        return merged(self.actor, self.k, self.c).export_v8_weights()

    def update(self, eps: list[dict], *, gamma: float, lam: float = 0.95, epochs: int = 8, minibatch: int = 512,
               clip: float = 0.2, ent: float = 0.004) -> dict:
        std = math.sqrt(self.var)
        with torch.no_grad():
            sizes = [len(e["r"]) for e in eps]
            v = torch.split(self.V(torch.from_numpy(np.concatenate([e["s"] for e in eps]))) * std + self.mean, sizes)
        for e, ve in zip(eps, v):
            ve, r, adv, last = ve.numpy(), e["r"], np.zeros_like(e["r"]), np.zeros(2, np.float32)
            nxt = ve[-1] if e["cut"] else np.zeros(2, np.float32)        # stopped early, not by the clock of the level: carry on with V
            for t in range(len(r) - 1, -1, -1):
                delta = r[t] + gamma * nxt - ve[t]
                last = delta + gamma * lam * last
                adv[t], nxt = last, ve[t]
            e["adv"], e["ret"], e["v"] = adv, adv + ve, ve
        ret = np.concatenate([e["ret"] for e in eps])
        n, m, var = len(ret), float(ret.mean()), float(ret.var())
        tot, d = self.count + n, m - self.mean
        self.var = max(1e-2, (self.var * self.count + var * n + d * d * self.count * n / tot) / tot)
        self.mean, self.count = self.mean + d * n / tot, min(tot, 2e5)
        cat = lambda k: torch.from_numpy(np.concatenate([e[k] for e in eps]))  # noqa: E731
        obs, act, com, lpa, lpc, live, S = (cat(k) for k in ("obs", "act", "com", "lpa", "lpc", "live", "s"))
        obs = (obs - self.c) * self.k
        A = cat("adv")
        A = (A - A.mean(0)) / (A.std(0) + 1e-6)
        R, V0 = (cat("ret") - self.mean) / math.sqrt(self.var), (cat("v") - self.mean) / math.sqrt(self.var)
        offs = np.concatenate([[0], np.cumsum([len(e["r"]) for e in eps])])
        stats, kl = [], 0.0
        for _ in range(epochs):
            if self.gru:                                   # whole episodes, padded
                order = self.gen.permutation(len(eps))
                parts, cur, size = [], [], 0
                for i in order:
                    cur.append(i)
                    size += len(eps[i]["r"])
                    if size >= minibatch:
                        parts.append(cur)
                        cur, size = [], 0
                if cur:
                    parts.append(cur)
            else:
                perm = torch.from_numpy(self.gen.permutation(n))
                parts = list(perm.split(minibatch))
            for part in parts:
                if self.gru:
                    idx = torch.cat([torch.arange(offs[i], offs[i + 1]) for i in part])
                    T = max(len(eps[i]["r"]) for i in part)
                    x, mask = torch.zeros(len(part), 2, T, obs.shape[-1]), torch.zeros(len(part), T, dtype=torch.bool)
                    for b, i in enumerate(part):
                        L = offs[i + 1] - offs[i]
                        x[b, :, :L] = obs[offs[i]:offs[i + 1]].transpose(0, 1)
                        mask[b, :L] = True
                    la = self.actor(x.flatten(0, 1))[0].view(len(part), 2, T, -1).transpose(1, 2)[mask]
                else:
                    idx = part
                    la, lc, _ = self.actor(obs[idx])
                w = live[idx]
                da = torch.distributions.Categorical(logits=la)
                lp = da.log_prob(act[idx])
                ratio = torch.exp(lp - lpa[idx])
                a = A[idx]
                k = w.sum().clamp(min=1)
                loss = -(torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * w).sum() / k - ent * (da.entropy() * w).sum() / k
                if self.comm:
                    dc = torch.distributions.Categorical(logits=lc)
                    rc = torch.exp(dc.log_prob(com[idx]) - lpc[idx])
                    loss = loss - 0.5 * torch.min(rc * a, rc.clamp(1 - clip, 1 + clip) * a).mean() - 0.005 * dc.entropy().mean()
                vp = self.V(S[idx])
                vc = V0[idx] + (vp - V0[idx]).clamp(-0.2, 0.2)
                vl = 0.5 * torch.max((vp - R[idx]) ** 2, (vc - R[idx]) ** 2).mean()
                self.opt.zero_grad(set_to_none=True)
                (loss + vl).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.opt.step()
                with torch.no_grad():
                    kl = float((((ratio - 1) - (lp - lpa[idx])) * w).sum() / k)
                    stats.append((float(da.entropy().mean()), float(vl), kl))
            if kl > 0.03:
                break
        s = np.mean(stats, 0)
        return {"ent": round(float(s[0]), 3), "vloss": round(float(s[1]), 3), "kl": round(float(s[2]), 4)}


async def evaluate(env: LevelEnv, weights, comm: bool, n: dict[str, int], seed0: int) -> dict[str, list[dict]]:
    out = {}
    for mech, k in n.items():
        sets = eval_set(env.level, mech, k, seed0)
        eps = await env.play(weights, [e for e, _ in sets], comm=comm, greedy=True, obs=False)
        out[mech] = [{"seed": c.seed, "win": e["outcome"] == "success", "outcome": e["outcome"], "steps": e["steps"],
                      "tau_fb": c.private_delay_fb, "tau_wg": c.private_delay_wg, "theta": c.phase_theta,
                      "msgs": len(e.get("messages") or ())} for e, (_, c) in zip(eps, sets)]
    return out


async def train(level: int, family: str, out: Path, *, max_steps: float, seed: int, batch: int, backplay: bool = True,
                target: float = 0.98, log=print) -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, level])
    learner, t_start = Learner(family, seed), time.time()
    path = out / family / f"level_{level:02d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    env = LevelEnv(level)
    async with env:
        starts = env.starts if backplay else []
        rate = np.zeros(len(starts))                       # success from each start state, running average
        first, mean_len, steps, it, best, streak, hist = 0.0, 150.0, 0, 0, -1.0, 0, []
        next_eval, eval_every, clock = 150_000, 150_000, np.zeros(3)
        while True:
            weak = np.flatnonzero(rate < 0.3)                # from the end of the level backwards; the last of them is the frontier
            p_first = 1.0 if not starts else 0.1 if len(weak) and weak[-1] > 1 and first < 0.05 else 0.4 + 0.5 * first
            cfgs, info = [], []
            for _ in range(int(np.clip(batch / mean_len, 8, 96))):
                s = int(rng.integers(1, 2**30))
                if rng.random() < p_first:
                    e, cc = scenario(level, rng.choice([m for m, _ in MIX], p=[p for _, p in MIX]), s % EVAL_SEED0)
                    e["seed"] = s
                    cfgs.append(e), info.append((None, cc))
                else:
                    edge = len(weak) > 0 and rng.random() < 0.6
                    w = (rate * (1 - rate) + 0.05) * (np.arange(len(starts)) >= (weak[-1] if len(weak) else 0))
                    k = max(0, int(weak[-1] - rng.integers(0, 2))) if edge else int(rng.choice(len(starts), p=w / w.sum()))
                    left = env.ref["steps"] - starts[k]["t0"]
                    cfgs.append({"seed": s, "from": starts[k]["key"], "t0": starts[k]["t0"], "maxLen": int(1.3 * left) + 30})
                    if edge and rng.random() < 0.5:
                        cfgs[-1]["explore"] = [3 * env.every, 0.3]
                    info.append((k, None))
            weights, t0 = learner.weights(), time.time()
            eps = await env.play(weights, cfgs, comm=learner.comm)
            t1 = time.time()
            batch_eps = []
            for ep, c, (k, cc) in zip(eps, cfgs, info):
                T, won = ep["steps"], ep["outcome"] == "success"
                tr = env.shape.trace(ep, starts[k] if k is not None else None)
                live = np.ones((T, 2), np.float32)
                if cc is not None:
                    live[:cc.private_delay_fb, 0] = 0        # a frozen character's action does nothing
                    live[:cc.private_delay_wg, 1] = 0
                    first += 0.02 * (won - first)
                elif "explore" not in c:
                    rate[k] += 0.1 * (won - rate[k])
                batch_eps.append({"obs": ep["obs"], "act": ep["actions"].astype(np.int64), "com": ep["commActions"].astype(np.int64),
                                  "lpa": ep["logp"], "lpc": ep["commLogp"], "live": live, "r": tr["r"],
                                  "s": env.shape.critic(ep, tr, cc, env.H),
                                  "cut": ep["outcome"] == "timeout" and ep["t0"] + T < env.H})
                steps += T
            mean_len = 0.8 * mean_len + 0.2 * float(np.mean([e["steps"] for e in eps]))
            frac = min(1.0, steps / max_steps)
            for g, lr in zip(learner.opt.param_groups, (learner.lr, 1e-3)):
                g["lr"] = lr * (1 - 0.8 * frac)
            t2 = time.time()
            st = learner.update(batch_eps, gamma=env.gamma, ent=0.004 * (1 - 0.8 * frac))
            it += 1
            clock += [t1 - t0, t2 - t1, time.time() - t2]
            if steps >= next_eval or steps >= max_steps:
                next_eval += eval_every
                weights = learner.weights()
                res = await evaluate(env, weights, learner.comm, {"none": 8, "mech1": 24, "mech2": 16}, EVAL_SEED0)
                win = {m: float(np.mean([e["win"] for e in r])) for m, r in res.items()}
                score = float(np.mean(list(win.values())))
                row = {"level": level, "family": family, "steps": steps, "min": round((time.time() - t_start) / 60, 1),
                       "win": {m: round(x, 2) for m, x in win.items()}, "first": round(first, 2),
                       "rate": round(float(rate.mean()), 2) if len(rate) else None,
                       "edge": int(env.starts[weak[-1]]["t0"]) if len(weak) else 0, **st,
                       "sec": {k: round(float(x)) for k, x in zip(("play", "reward", "learn"), clock)}}
                hist.append(row)
                log(json.dumps(row))
                if score >= best:
                    best = score
                    learner.policy(level=level, family=family, win=win, steps=steps, horizon=env.H, seed=seed,
                                   backplay=backplay).save_checkpoint(path, export_blob=False)
                streak = streak + 1 if min(win.values()) >= target else 0
                path.with_suffix(".json").write_text(json.dumps({"best": best, "history": hist}, indent=1))
                if streak >= 2 or steps >= max_steps:
                    break
    return {"level": level, "family": family, "best": best, "steps": steps}


def queue(jobs: list[tuple[int, str]], n: int, args: argparse.Namespace) -> int:
    """Each (level, family) in its own process, n at a time; finished ones are skipped, so it can be started again."""
    running: list[tuple[subprocess.Popen, tuple]] = []
    failed = []
    todo = [j for j in jobs if not (args.out / j[1] / f"level_{j[0]:02d}.done").exists()]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)
    while todo or running:
        while todo and len(running) < n:
            lv, fam = j = todo.pop(0)
            logf = args.out / fam / f"level_{lv:02d}.log"
            logf.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, __file__, "--level", str(lv), "--family", fam, "--out", str(args.out), "--steps", str(args.steps),
                   "--seed", str(args.seed), "--batch", str(args.batch)] + (["--no-backplay"] if args.no_backplay else [])
            running.append((subprocess.Popen(cmd, stdout=logf.open("w"), stderr=subprocess.STDOUT), j))
        time.sleep(2)
        for p, j in list(running):
            if p.poll() is not None:
                running.remove((p, j))
                if p.returncode:
                    failed.append(j)
                last = (args.out / j[1] / f"level_{j[0]:02d}.log").read_text().strip().splitlines()[-1:]
                print(j, "exit", p.returncode, last, flush=True)
    print("failed:", failed, flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int)
    ap.add_argument("--family", choices=FAMILIES, default="oracle_comm")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS))
    ap.add_argument("--families", nargs="*", choices=FAMILIES, default=list(FAMILIES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "stage05")
    ap.add_argument("--steps", type=float, default=3e6, help="budget of decision steps per level and family")
    ap.add_argument("--batch", type=int, default=4000, help="decision steps per update")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-backplay", action="store_true", help="all episodes start at the beginning (ablation)")
    a = ap.parse_args()
    if a.all:
        return queue([(lv, f) for lv in a.levels for f in a.families], a.jobs, a)
    res = asyncio.run(train(a.level, a.family, a.out, max_steps=a.steps, seed=a.seed, batch=a.batch, backplay=not a.no_backplay,
                            log=lambda s: print(s, flush=True)))
    (a.out / a.family / f"level_{a.level:02d}.done").write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
