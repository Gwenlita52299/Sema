"""SEMA v3.1 Stage 0.5: train one privileged CCG-10 teacher on one level in the real Box2D kernel (docs/ARCHITECTURE_V3.md 5.2).

  .venv/bin/python tools/stage05_train.py --all --jobs 4 --out checkpoints/stage05          everything, in a queue (resumable)
  .venv/bin/python tools/stage05_train.py --level 5 --family skill --out checkpoints/stage05                  one run
  .venv/bin/python tools/stage05_train.py --level 5 --family oracle_comm --out checkpoints/stage05 --init checkpoints/stage05/skill/level_05.raw.pt

Two phases per level. "skill": the MLP without messages learns the level with its nominal physics, some of the time in fog. The three families then all
start from that one policy and learn the hidden conflicts, so a difference between them is not one of luck in learning to
jump. Same reward, scenario mix, step budget and stopping rule; only the policy class differs:
  oracle_comm      3-layer MLP, message primitives delivered through the TaskQueue
  oracle_comm_gru  the same with the memory of no_comm_gru, so that the two sides differ in the channel only
  no_comm_gru      GRU over the whole history + elapsed time, no messages ("strong no-comm" of 4.1)
  no_comm_mlp   the network of oracle_comm with the channel cut: separates the value of messages from that of the network
Delta J_oracle is taken against the better of the two no-comm families (tools/stage05_bench.py).

What the teacher is given beyond docs/ARCHITECTURE_V3.md 5.2, and must be reported with the results:
  - Start states. Part of the training episodes begin at snapshots along the reference run of configs/stage0/ref_actions.json
    ("backplay"), and the reward pays for getting on along the positions of that run (Shaping). Only the states are used; no
    recorded action is ever a target or an input of the policy.
  - Horizon. A level gets max(300, 1.5 x reference length) decision steps; four references alone take 311-438.
Holdout levels are refused.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import math
import shutil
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
import route_plan as rp  # noqa: E402
import teacher_obs as to  # noqa: E402
import train_teacher as tt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "configs" / "stage0" / "ref_actions.json"
# Levels whose skill was not won once with the reward as it is for the others. All practice begins where the reference run was, so
# what only goes wrong on the own way there was never met: a button left before its gate stays open (30), or before the partner
# is through (15), cost nothing; standing on a button, valued by a critic that never sees it end, looked good for ever (23).
# Here a gate that is lost costs its reward and holds up the route, a button may be left only when the partner is through, and
# practice that gets nowhere counts as failed; practice may also begin at more places. With 2 (level 30, where a box has to be
# fetched and pushed onto a button) the place counts too: see elsewhere(), and a detour that ends where it began cannot be left out.
STRICT = {15: 1, 23: 1, 30: 2}
FAMILIES = ("oracle_comm", "no_comm_gru", "oracle_comm_gru", "no_comm_mlp")
VIEW = "view"                                              # sees every gate, also the inverted ones: what the families imitate first
COMM = ("oracle_comm", "oracle_comm_gru")                  # each side has the same two networks: with and without a memory
SKILL, FIRST_LEVEL = "skill", 6                            # the skill of level 6, learned from nothing, is where the other levels start
MIX = (("none", 0.2), ("mech1", 0.4), ("mech2", 0.4))      # scenarios of the training episodes that start at the beginning
# How a teacher is played, chosen in model selection: greedy, sharpened, or as trained. Waiting learned as "leave with a small
# probability per step" lasts forever once it is sharpened, so without the last one a no-comm teacher can score 0 for no reason.
TEMPERATURES = (0.0, 0.5, 1.0)
VIEW_MIX = (("none", 0.2), ("mech1", 0.2), ("open", 0.6))
JITTER_PX = 16                                             # start positions vary by up to this much (5.3 uses the same)
EVAL_SEED0 = 1_000_000                                     # model selection; the benchmark uses seeds from 2_000_000
SHORT = 48                                                 # steps of a practice episode along the route
QUANT = 8                                                  # px; positions are rounded to this in the distance cache


def horizon(level: int, refs: dict | None = None) -> int:
    n = (refs or json.loads(REFS.read_text()))[str(level)]["steps"]
    return max(300, math.ceil(1.5 * n / 50) * 50)


class Shaping:
    """Reward and centralized critic state, computed for whole episodes.

    The skeleton (milestones, subgoals) is that of tools/dag_pbrs.py; the reward is not its potential difference, because
    along the winning reference runs that one summed to as little as -18.8 (level 15), and because its tile-graph distance
    points the wrong way at lifts (level 1: the lift counts as farther from the exit than the floor beside it). Per step:
      + BETA for every point of the character's reference route reached for the first time. The route is where the character was
        in the reference run (positions, never keys). It can be picked up again at most AHEAD points further on, and it
        does not go on past a moment of find_sync() that has not happened yet, nor past one at which the character would let the
        partner down (lets go of a button, sends the lift up) while that one is more than LEAD points behind it. Everywhere else
        each goes at its own pace: a general limit on being ahead taught them to wait for each other where nothing depends on it,
        by looking at far-away doors, and in fog they then waited for ever.
        OWN of it goes to the character, the rest to the partner.
      + weight of every skeleton node cleared for the first time, exits aside; + W_DOOR x change of the door progress, of
        which three quarters are for the door that is less open
      - change of W_STRAY x how far the character is from the last point of its route it reached (0 to 1, at 4 tiles). Standing
        on a button for the partner is a stretch of the route where that point does not move. A difference, as the next line
      + with inverted gates (theta = B): change of W_GATE x number of them that are as the route needs them at the point reached.
        The route alone is silent about putting a gate right, which is what theta = B is about. A difference: it cannot be farmed
      + the first line changes with inverted gates, because they can open a way that the reference run did not have (level 11: both
        doors are free from the start, but its route goes round by the buttons). As soon as the tile graph leads both characters
        to their doors, what counts is the shorter one of the rest of the route and that way, also when it gets longer. The tile
        graph can be wrong about it (level 4: a platform is in the way, and taking it away is the task). So this rule, `direct`,
        is a choice per level: the policy that sees all gates is trained without and, if it fails, with it (train_view)
      + R_WIN / - C_DEATH at the end, - C_STEP always; these and the line before in equal halves
    Every term but the last line is bounded by the level, so nothing can be farmed. Group state is that of the doors and
    platforms (what is open), including its value at the start; pulley nodes are cleared when the pulley has moved.
    """
    BETA, OWN, W_DOOR, R_WIN, C_DEATH, C_STEP = 0.05, 0.7, 1.0, 10.0, 2.0, 0.01
    W_GATE, W_STRAY = 1.0, 0.5
    REACH_PX, AHEAD, LEAD, BRUSH = 48, 20, 12, 10
    direct = False
    strict = 0                                             # see STRICT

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
        self.gates = None                                  # [t] groups that are open along the reference run
        self.route = None                                  # [t][fb x, y, wg x, y] along the reference run
        self.devices, self.sync, self.stay, self.holds = devices, [], [], []       # see find_sync()
        self.cache: dict = {}
        sp = self.p.sidecar["spawn"]
        self.spawn = np.array([sp["fb"][0], sp["fb"][1], 0, 0, sp["wg"][0], sp["wg"][1], 0, 0, 0, 0], np.float32)

    def groups_of(self, dev_state) -> frozenset:
        return frozenset(int(g) for g, c, s in zip(self.group, self.counts, dev_state) if c and s)

    def find_sync(self, ep: dict, opened: list) -> None:
        """Moments of the reference run at which one character changes something that the other may depend on: (step, group or
        None, pulley device or None, open?, who does it or None). That is where they have to wait for each other."""
        self.sync = []
        for t in range(1, len(opened)):
            for g in opened[t] ^ opened[t - 1]:
                near = [(min((math.hypot(d["x"] - self.route[t][2 * c], d["y"] - self.route[t][2 * c + 1]) for d in self.devices
                              if d["g"] == g and d["trig"]), default=1e9), c) for c in (0, 1)]
                self.sync.append((t, g, None, g in opened[t], min(near)[1]))
        k = 0
        while k < len(self.sync):                          # brushing against a button on the way past is not something to repeat
            t, g, _, _, who = self.sync[k]
            back = next((e for e in self.sync[k + 1:] if e[1] == g), None)
            if back and back[4] == who and back[0] - t <= self.BRUSH:
                self.sync.remove(back)
                del self.sync[k]
                k = 0
            else:
                k += 1
        for i in self.pulleys:
            way = (ep["travel"][:, i] - self.travel0[i]) * 928               # it first sinks a little under whoever steps on it
            moved = np.flatnonzero(way * np.sign(way[np.abs(way).argmax()]) > 8)
            if len(moved):
                self.sync.append((int(moved[0]) + 1, None, i, True, None))
        self.sync.sort(key=lambda e: e[0])
        # From when until when the reference run needs a group open.
        self.holds = [(t, next((e[0] for e in self.sync if e[0] > t and e[1] == g and not e[3]), len(opened)), g)
                      for t, g, _, state, _ in self.sync if g is not None and state]
        self.stay = []                                     # per moment and character: until when it stayed around that place
        for t, *_ in self.sync:
            gone = [np.flatnonzero(np.hypot(*(self.route[t:, 2 * c:2 * c + 2] - self.route[t, 2 * c:2 * c + 2]).T) > 2 * self.REACH_PX)
                    for c in (0, 1)]
            self.stay.append([t + int(g[0]) if len(g) else len(self.route) for g in gone])

    def right(self, g: int, on: frozenset, t: int) -> bool:
        """Is group g as the route needs it at point t? Wind is only ever in the way: if it is off already, good; with `direct`,
        so is what is open before the reference had opened it."""
        now = (g in on) == (g in self.gates[t]) or (self.direct and g in on and not any(g in x for x in self.gates[:t + 1]))
        return now or (g not in on and any(d["g"] == g and d["type"] == "wind" for d in self.devices))

    def lost(self, on: frozenset, t: int) -> int:
        """How many groups are shut that the route needs open at point t and for some time after, having been opened before."""
        return sum(a <= t < b - self.AHEAD and g not in on for a, b, g in self.holds)

    def elsewhere(self, e: tuple, row) -> bool:
        """Did whoever opens a gate at moment e do so away from where the reference run did it? Then it need not stay open: level 30
        has a box to be pushed onto the button, and standing on it oneself does not replace that."""
        t, _, _, state, who = e
        return state and who is not None and math.hypot(*(self.route[t, 2 * who:2 * who + 2] - row[4 * who:4 * who + 2])) > 1.5 * self.REACH_PX

    def to_door(self, role: str, x: float, y: float, on: frozenset) -> float | None:
        """Cost of the way to the character's door on the tile graph as the gates are now; None: no way, or not on the graph."""
        key = ("door", role, int(x // rp.TILE), int(y // rp.TILE), on)
        if key not in self.cache:
            n, e = rp.graph(self.level, role, on)[0].node_of(x, y), rp.exit_node(self.level, role, on)
            self.cache[key] = rp._dijkstra(self.level, role, on, (e,))[0].get(n) if n and e else None
        return self.cache[key]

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

    def trace(self, ep: dict, start: dict | None = None, conflict=None) -> dict:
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
        flipped = set(conflict.flip_groups) if conflict and conflict.phase_theta == "B" else ()
        held = [0.0, 0.0]                                  # distance to the subgoal, for the critic
        at = [(start or {}).get("t0", 0)] * 2 if self.route is not None else None       # points of the route reached
        base0 = self.BETA * sum(at) if at else 0.0
        stray = np.zeros((T + 1, 2), np.float32)
        door, rest = [None, None], None                    # with inverted gates: way to the door, and what is left to go
        # What a truthful speaker says (docs 3, 5.2), from where it is itself: READY / RELEASE while it is where the reference
        # had it at a synchronisation point of the other (whether that has happened it cannot see in fog, so it does not matter);
        # NEED when a gate in sight is not as its route needs.
        say, own = np.zeros((T + 1, 2), np.int64), list(at or (0, 0))
        # What each character still has to do itself, in order. Its route does not go on before that: a detour to a lever could
        # otherwise be skipped (level 9), and a place that the route passes twice be taken for the second time.
        todo = [[e for e in self.sync if e[4] in (c, None) and e[0] > own[c]] for c in (0, 1)]
        sets, opened, exits = [], [], [self.p._exits["fb"], self.p._exits["wg"]]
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
                base = sum(w(n) for n in cleared if not n.startswith("exit_"))
                frontier = min(1.0, len(self.p.frontier_nodes(cleared)) / 4)
            for mine in todo:
                while mine and ((mine[0][1] in on) == mine[0][3] if mine[0][2] is None else self.pulleys[mine[0][2]] in used) and \
                        not (self.strict > 1 and self.elsewhere(mine[0], r)):
                    mine.pop(0)
            for c, role in enumerate(("fb", "wg")):
                if at and k:
                    # As far as the next moment that has not happened, or at which it would let the partner down.
                    stop = next((e[0] for e in self.sync if e[0] >= at[c] and (
                        e in todo[0] or e in todo[1] or (e[4] in (c, None) and (e[1] is None or not e[3]) and at[1 - c] < e[0] - (0 if self.strict else self.LEAD)))),
                        len(self.route))
                    lo, hi = at[c] + 1, min(at[c] + self.AHEAD, stop, len(self.route) - 1) + 1
                    if hi > lo and not (self.strict and self.lost(on, at[c])):
                        q = self.route[lo:hi, 2 * c:2 * c + 2]
                        hit = np.flatnonzero((q[:, 0] - r[4 * c]) ** 2 + (q[:, 1] - r[4 * c + 1]) ** 2 <= self.REACH_PX ** 2)
                        if self.strict > 1 and len(hit):       # a detour that comes back to where it began is not to be left out
                            off = np.hypot(*(q - self.route[at[c], 2 * c:2 * c + 2]).T)
                            hit = [h for h in hit if off[h] > 2 * self.REACH_PX or off[:h + 1].max() <= 2 * self.REACH_PX]
                        if len(hit):
                            n = int(hit[-1]) + 1
                            at[c] += n
                            if not flipped:
                                gained[k, c] += self.OWN * self.BETA * n
                                gained[k, 1 - c] += (1 - self.OWN) * self.BETA * n
                if at:
                    q = self.route[at[c], 2 * c:2 * c + 2]
                    stray[k, c] = self.W_STRAY * min(1.0, math.hypot(q[0] - r[4 * c], q[1] - r[4 * c + 1]) / 128)
                if ground[k, c] or not k:
                    d = self._dist(role, r[4 * c], r[4 * c + 1], cleared, on)[1]
                    held[c] = held[c] if d is None else d
                if at:
                    q = self.route[own[c] + 1:own[c] + 1 + self.AHEAD, 2 * c:2 * c + 2]
                    hit = np.flatnonzero((q[:, 0] - r[4 * c]) ** 2 + (q[:, 1] - r[4 * c + 1]) ** 2 <= self.REACH_PX ** 2)
                    own[c] += int(hit[-1]) + 1 if len(hit) else 0
                    waits = min((e[0] for mine in todo for e in mine[:1]), default=len(self.route))
                    own[c] = min(own[c], max(waits, at[c]))
            if at and flipped:
                for c, role in enumerate(("fb", "wg")):
                    if ground[k, c] or not k:
                        door[c] = self.to_door(role, r[4 * c], r[4 * c + 1], on)
                left = [len(self.route) - at[c] for c in (0, 1)]
                if self.direct and None not in door:
                    stray[k] = [0 if door[c] < left[c] else stray[k, c] for c in (0, 1)]
                    left = [min(left[c], door[c]) for c in (0, 1)]
                for c in (0, 1) if rest else ():
                    gained[k, c] += self.OWN * self.BETA * (rest[c] - left[c])
                    gained[k, 1 - c] += (1 - self.OWN) * self.BETA * (rest[c] - left[c])
                if not rest:
                    base0 = self.BETA * (2 * len(self.route) - sum(left))
                rest = left
            if at:
                for c in (0, 1):
                    for (t_e, _g, _i, state, who), stay in zip(self.sync, self.stay):
                        x, y = self.route[t_e, 2 * c:2 * c + 2]
                        if who != c and t_e - 2 <= own[c] <= stay[c] and math.hypot(x - r[4 * c], y - r[4 * c + 1]) <= self.REACH_PX:
                            say[k, c] = 3 if state else 4
                    for d in self.devices if flipped else ():
                        if d["g"] in flipped and not d["trig"] and not self.right(d["g"], on, own[c]) and \
                                math.hypot(d["x"] - r[4 * c], d["y"] - r[4 * c + 1]) <= conflict.fog_radius_px:
                            say[k, c] = 1
            dist[k] = held
            phi[k] = base + self.W_DOOR * (1.5 * min(r[8], r[9]) + 0.5 * max(r[8], r[9]))
            if flipped and self.gates is not None:
                phi[k] += self.W_GATE * sum(self.right(g, on, min(at)) for g in flipped)
            if self.strict and at:
                phi[k] -= self.W_GATE * self.lost(on, min(at))
            prog[k] = len(cleared) / n_nodes, frontier
            opened.append(on)
            for g in on:
                if g < 8:
                    groups[k, g] = 1
            sets.append(cleared)
        if conflict:                                       # whoever cannot move yet is not ready
            say[:max(0, conflict.private_delay_fb - (start or {}).get("t0", 0)), 0] = 0
            say[:max(0, conflict.private_delay_wg - (start or {}).get("t0", 0)), 1] = 0
        both = phi[1:] - phi[:-1] - self.C_STEP
        both[-1] += {"success": self.R_WIN, "death": -self.C_DEATH}.get(ep["outcome"], 0.0)
        rew = gained[1:] + 0.5 * both[:, None] - (stray[1:] - stray[:-1])
        phi = phi + base0 + gained.cumsum(0).sum(1) - stray.sum(1)
        return {"r": rew, "phi": phi, "prog": prog, "dist": dist, "groups": groups, "rows": rows, "cleared": sets,
                "route": min(at) if at else 0, "open": opened, "say": say}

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
        self.H, self.every = horizon(level), 2 if level in STRICT and points >= 80 else max(3, self.ref["steps"] // points)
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
        self.shape.route = np.vstack([self.shape.spawn[None], ep["states"]])[:, [0, 1, 4, 5]]
        tr = self.shape.trace(ep)
        self.shape.gates = tr["open"]
        self.shape.find_sync(ep, tr["open"])
        say = self.shape.trace(ep)["say"]
        fog = scenario(self.level, "fog", 0)[0]["conflict"]
        page = self.pool.pages[0]
        await page.evaluate("() => window.__semaSnapshot.save('level_start')")
        for t in range(self.every, ep["steps"] - 3, self.every):
            await page.evaluate(SAVE_JS, [self.ref["actions"][t - self.every:t], self.H, f"ref{t}"])
            self.starts.append({"key": f"ref{t}", "t0": t, "row": ep["states"][t - 1], "cleared": tr["cleared"][t],
                                "heard": [next(([int(say[u, 1 - c]), t - u - 1] for u in range(t - 1, -1, -1) if say[u, 1 - c]), None)
                                          for c in (0, 1)]})
        await page.evaluate("() => { window.__semaSnapshot.load('level_start'); }")
        # What each character has seen by then when it comes from the beginning in fog. Without it, practice in fog showed other
        # waypoints than the real way there does (level 7: at 54 of 92 starts), and nobody found on after it.
        for k in range(0, len(self.starts), 24):
            part = self.starts[k:k + 24]
            seen = await self.play(None, [{"seed": 0, "actions": self.ref["actions"][:st["t0"]], "conflict": fog} for st in part], comm=False)
            for st, e in zip(part, seen):
                st["memory"] = e["memory"]
        return self

    def known(self, k: int, conflict) -> dict:
        """What the characters bring along to start k: see `known` in batch_rollout.js."""
        st = self.starts[k]
        out: dict = {"heard": st["heard"]}
        if conflict is not None:
            flip = {str(g) for g in conflict.flip_groups} if conflict.phase_theta == "B" else set()
            out["memory"] = [{"on": m["on"], "recv": {g: 1 - v if g in flip else v for g, v in m["recv"].items()}} for m in st["memory"]]
        return out

    async def __aexit__(self, *exc) -> None:
        await self.pool.__aexit__(*exc)

    async def play(self, weights, episodes: list[dict], *, comm: bool, greedy: bool = False, obs: bool = True) -> list[dict]:
        res = await self.pool.run_page(0, weights, {
            "episodes": episodes, "maxSteps": self.H, "greedy": greedy, "obs": obs, "obsVersion": 2, "comm": comm,
            "dagNodes": self.dag, "travel": True})
        return [br.decode(e, obs_dim=br.OBS_DIM_V2) for e in res["episodes"]]


def lift(cc: cs.ConflictConfig) -> cs.ConflictConfig:
    """The same scenario without the fog."""
    return dataclasses.replace(cc, fog_enabled=False)


def scenario(level: int, mechanism: str, seed: int) -> tuple[dict, cs.ConflictConfig]:
    """Episode from the start of the level ("fog": Mechanism II's fog with nominal gates, "open": its gates without fog): conflict configuration, start jitter and sampling seed, all from `seed`."""
    cc = cs.build_conflict_scenario(level, "mech2", theta="A", seed=seed) if mechanism == "fog" else \
        lift(cs.build_conflict_scenario(level, "mech2", seed=seed)) if mechanism == "open" else \
        cs.build_conflict_scenario(level, mechanism, seed=seed)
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
        elif mechanism in ("mech2", "open"):
            cc = cs.build_conflict_scenario(level, "mech2", theta="AB"[k % 2], seed=seed0 + k)
            cc = lift(cc) if mechanism == "open" else cc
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
        self.family, self.comm, self.gru = family, family in COMM, family.endswith("_gru")
        self.actor = (tt.OracleCommGRUActor if self.comm else tt.StrongNoCommGRUActor)() if self.gru else tt.OracleCommMLPActor()
        self.critic = tt.CentralizedCritic()
        self.critic.net[-1] = nn.Linear(self.critic.hidden_dim, 2)
        self.V = self.critic.net
        self.k, self.c = input_scale()
        self.opt = torch.optim.Adam([{"params": self.actor.parameters(), "lr": lr},
                                     {"params": self.critic.parameters(), "lr": 1e-3}], eps=1e-5)
        self.lr, self.mean, self.var, self.count = lr, 0.0, 1.0, 1e-4       # running statistics of the returns
        self.gen = np.random.default_rng(seed)

    def state(self) -> dict:
        """Everything another run can start from (before merging, with both value heads)."""
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "norm": (self.mean, self.var)}

    def load(self, path: Path) -> None:
        """Continue from another run. A recurrent actor cannot take over an MLP's weights: see distill()."""
        st = torch.load(path, map_location="cpu", weights_only=False)
        if not self.gru:
            self.actor.load_state_dict(st["actor"])
        if self.comm:                                        # the skill never used this head; begin by being mostly silent
            with torch.no_grad():
                (self.actor.act_head if self.gru else self.actor.fc3).bias[to.N_ACTIONS] += 3
        self.critic.load_state_dict(st["critic"])
        self.mean, self.var = st["norm"]

    def policy(self, **meta) -> tt.TeacherPolicy:
        """With the critic in reward units (it is trained on normalised returns)."""
        critic, std = tt.CentralizedCritic(), math.sqrt(self.var)
        with torch.no_grad():
            for a, b in ((0, 0), (2, 2)):
                critic.net[a].load_state_dict(self.V[b].state_dict())
            critic.net[-1].weight.copy_(self.V[-1].weight.sum(0, keepdim=True) * std)
            critic.net[-1].bias.copy_(self.V[-1].bias.sum(0, keepdim=True) * std + 2 * self.mean)
        # The format knows two modes; no_comm_mlp is an oracle_comm network whose metadata says comm = False.
        return tt.TeacherPolicy(merged(self.actor, self.k, self.c), critic, mode=("oracle_comm_gru" if self.comm else "strong_no_comm") if self.gru else "oracle_comm",
                                metadata=dict(meta, comm=self.comm))

    def weights(self) -> np.ndarray:
        return merged(self.actor, self.k, self.c).export_v8_weights()

    def update(self, eps: list[dict], *, gamma: float, lam: float = 0.95, epochs: int = 8, minibatch: int = 512,
               clip: float = 0.2, ent: float = 0.005) -> dict:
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
        obs, act, com, lpa, live, S = (cat(k) for k in ("obs", "act", "com", "lpa", "live", "s"))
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
                    la, lc = (y.view(len(part), 2, T, -1).transpose(1, 2)[mask] for y in self.actor(x.flatten(0, 1))[:2])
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
                    loss = loss - 0.5 * dc.log_prob(com[idx]).mean()          # tell the truth; what to do about it is learned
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


def at_temperature(actor: nn.Module, temperature: float) -> np.ndarray:
    """Weights of the actor whose logits are divided by the temperature (0: unchanged, to be played greedily)."""
    if temperature:
        actor = copy.deepcopy(actor)
        head = actor.act_head if isinstance(actor, tt.StrongNoCommGRUActor) else actor.fc3
        with torch.no_grad():
            head.weight /= temperature
            head.bias /= temperature
    return actor.export_v8_weights()


async def evaluate(env: LevelEnv, actor: nn.Module, comm: bool, n: dict[str, int], seed0: int, temperature: float) -> dict[str, list[dict]]:
    out, weights = {}, at_temperature(actor, temperature)
    for mech, k in n.items():
        sets = eval_set(env.level, mech, k, seed0)
        eps = await env.play(weights, [e for e, _ in sets], comm=comm, greedy=not temperature, obs=False)
        out[mech] = [{"seed": c.seed, "win": e["outcome"] == "success", "outcome": e["outcome"], "steps": e["steps"],
                      "tau_fb": c.private_delay_fb, "tau_wg": c.private_delay_wg, "theta": c.phase_theta,
                      "msgs": len(e.get("messages") or ())} for e, (_, c) in zip(eps, sets)]
    return out


async def distill(learner: Learner, env: LevelEnv, path: Path, rng: np.random.Generator, rounds: int = 18, batch: int = 10_000) -> None:
    """Every family first learns to act like the policy that sees all gates, from what the family itself gets to see; one that may
    speak also learns to say what is true. Round 0 follows that policy, afterwards the family acts and is told what the policy
    would have done (DAgger). What cannot be known in fog comes out as an average here; the rest is left to reinforcement."""
    view, data = Learner(VIEW), []
    view.load(path)
    opt = torch.optim.Adam(learner.actor.parameters(), 1e-3 if learner.gru else 5e-4)
    for i in range(rounds):
        cfgs, info = [], []
        for _ in range(batch // 300):
            s = int(rng.integers(1, 2**30))
            e, cc = scenario(env.level, rng.choice([m for m, _ in MIX], p=[p for _, p in MIX]), s % EVAL_SEED0)
            cfgs.append(dict(e, seed=s, stall=80)), info.append((None, cc))
            for _ in range(2):
                k = int(rng.integers(len(env.starts)))
                cc = scenario(env.level, "mech2", int(rng.integers(EVAL_SEED0)))[1] if rng.random() < 0.7 else None
                cfgs.append({"seed": s, "from": env.starts[k]["key"], "t0": env.starts[k]["t0"] + int(rng.integers(0, 40)),
                             "maxLen": SHORT, "known": env.known(k, cc), **({"conflict": cc.to_js_config()} if cc else {})})
                info.append((env.starts[k], cc))
        clear = [dict(c, conflict=dict(c["conflict"], fog_enabled=False)) if "conflict" in c else c for c in cfgs]
        played = await env.play(view.weights(), clear, comm=False) if not i else await env.play(learner.weights(), cfgs, comm=learner.comm)
        say = [env.shape.trace(ep, st, cc)["say"][:-1] for ep, (st, cc) in zip(played, info)]
        again = [dict(c, actions=ep["actions"].tolist(), **({} if i else {"commActions": w.tolist()}))
                 for c, ep, w in zip(cfgs if not i else clear, played, say)]
        other = await env.play(None, again, comm=learner.comm and not i)              # the same run as the other side sees it
        for ep, o, w, (st, cc) in zip(played, other, say, info):
            mine, seen = (o, ep) if not i else (ep, o)
            n = min(len(mine["obs"]), len(seen["obs"]))
            live = torch.ones(n, 2)
            if cc is not None and st is None:
                live[:cc.private_delay_fb, 0], live[:cc.private_delay_wg, 1] = 0, 0
            with torch.no_grad():
                y = torch.softmax(view.actor((torch.from_numpy(seen["obs"][:n].copy()) - view.c) * view.k)[0], -1)
            data.append(((torch.from_numpy(mine["obs"][:n].copy()) - learner.c) * learner.k, y, torch.from_numpy(w[:n].copy()), live))
        for _ in range(2 if i < rounds - 1 else 4):
            order = learner.gen.permutation(len(data))
            for part in np.array_split(order, max(1, len(data) // 16)):
                T = max(len(data[j][0]) for j in part)
                x, y, m = torch.zeros(len(part), 2, T, br.OBS_DIM_V2), torch.zeros(len(part), 2, T, to.N_ACTIONS), torch.zeros(len(part), 2, T)
                w, there = torch.zeros(len(part), 2, T, dtype=torch.long), torch.zeros(len(part), 2, T)
                for b, j in enumerate(part):
                    n = len(data[j][0])
                    x[b, :, :n], y[b, :, :n], w[b, :, :n], m[b, :, :n] = (z.transpose(0, 1) for z in data[j])
                    there[b, :, :n] = 1
                la, lc = (z.view(len(part), 2, T, -1) for z in learner.actor(x.flatten(0, 1))[:2])
                loss = -((y * torch.log_softmax(la, -1)).sum(-1) * m).sum() / m.sum()
                if learner.comm:
                    loss = loss - 0.5 * (torch.log_softmax(lc, -1).gather(-1, w[..., None])[..., 0] * there).sum() / there.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(learner.actor.parameters(), 0.5)
                opt.step()


async def train(level: int, family: str, out: Path, *, max_steps: float, seed: int, batch: int, backplay: bool = True, init: Path | None = None,
                target: float = 0.93, direct: bool | None = None, rounds: int = 18, log=print) -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, level])
    tune = family != SKILL
    learner, t_start = Learner(family, seed, lr=3e-4 if tune else 5e-4), time.time()
    mix, n_eval = (VIEW_MIX, {"none": 8, "mech1": 12, "open": 16}) if family == VIEW else \
        (MIX, {"none": 8, "mech1": 24, "mech2": 16}) if tune else ((("none", 0.75), ("fog", 0.25)), {"none": 16, "fog": 8})
    if init:
        learner.load(init)
    path = out / family / f"level_{level:02d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    # J is the win rate, so a family must not trade wins for time: with the skill's discount, always waiting 50 steps for a
    # partner who may be late costs more than it brings, and the no-comm baseline would look weaker than it is.
    env = LevelEnv(level, gamma=0.9995 if tune else 0.997)
    if direct is None:                                     # the families keep to what was right for the policy they imitate
        direct = bool(init and torch.load(init, map_location="cpu", weights_only=False).get("direct", False))
    async with env:
        env.shape.direct, env.shape.strict = direct, STRICT.get(level, 0)
        env.shape.C_STEP = 0.002 if tune else Shaping.C_STEP
        starts = env.starts if backplay else []
        pace = np.zeros(len(starts))                       # per start state: route covered / route that the reference covers
        first, mean_len, steps, it, best, streak, hist = 0.5 if tune and init else 0.0, 150.0, 0, 0, -1.0, 0, []
        if family in FAMILIES and init:
            await distill(learner, env, init, rng, rounds)
        next_eval, eval_every, clock = 200_000, 200_000, np.zeros(3)
        if family in FAMILIES and init:
            next_eval = 0                                  # how far imitation alone gets
        while True:
            p_first = 1.0 if not starts else 0.15 + 0.75 * first
            cfgs, info = [], []
            for _ in range(int(np.clip(batch / mean_len, 8, 96))):
                s = int(rng.integers(1, 2**30))
                if rng.random() < p_first:
                    e, cc = scenario(level, rng.choice([m for m, _ in mix], p=[p for _, p in mix]), s % EVAL_SEED0)
                    e.update(seed=s, stall=80)
                    if tune and env.shape.sync and rng.random() < (0.5 if cc.mechanism != "none" else 0.1):
                        # Waiting pays only when it is long enough, which step-by-step sampling never tries.
                        lags = cc.private_delay_fb, cc.private_delay_wg
                        if max(lags):                        # one is late: the other waits, most often at the first occasion
                            who = int(lags[0] > lags[1])
                            at_t = env.shape.sync[min(int(rng.geometric(0.6)), len(env.shape.sync)) - 1][0]
                        else:
                            ends = [x for x in env.shape.sync if not x[3]]      # letting go too early is what fog causes
                            among = ends if ends and rng.random() < 0.5 else env.shape.sync
                            at_t, *_, who = among[rng.integers(len(among))]
                            who = int(rng.integers(2)) if who is None else who
                        e["pause"] = [who, max(0, at_t - int(rng.integers(0, 25))), max(lags) + int(rng.integers(5, 40))]
                    if not tune and first < 0.05 and rng.random() < 0.5:
                        e["explore"] = [80, 0.2]             # no practice episode begins where the level does: get away from there
                    cfgs.append(e), info.append((None, cc))
                else:
                    w = (1.1 - pace) ** 2                           # practise all of the route at once, more where it goes badly
                    k = int(rng.choice(len(starts), p=w / w.sum()))
                    left = env.ref["steps"] - starts[k]["t0"]
                    # The clock must not tell the place: a slower run gets here later than the reference did.
                    late = int(rng.integers(0, max(1, min(80, env.H - starts[k]["t0"] - left - 20))))
                    cfgs.append({"seed": s, "from": starts[k]["key"], "t0": starts[k]["t0"] + late,
                                 "maxLen": SHORT if rng.random() < 0.8 else int(1.3 * left) + 30})
                    if rng.random() < 0.5 * (1 - pace[k]):
                        cfgs[-1]["explore"] = [12, 0.25]
                    if not tune and level in STRICT and rng.random() < 0.5 * (1 - pace[k]):
                        # Walking off a button takes several steps the same way, which independent draws hardly ever give (level 23).
                        cfgs[-1]["pause"] = [int(rng.integers(2)), int(rng.integers(0, 16)), int(rng.integers(2, 6)), int(rng.integers(1, 10))]
                    if rng.random() < 0.5:                   # practice in fog, and for the families also with inverted gates
                        fog = cs.build_conflict_scenario(level, "mech2", theta=rng.choice(["A", "B"]) if tune else "A", seed=s % EVAL_SEED0)
                        fog = lift(fog) if family == VIEW else fog
                        cfgs[-1]["conflict"] = fog.to_js_config()
                        if fog.phase_theta == "B":
                            cfgs[-1]["maxLen"] = min(cfgs[-1]["maxLen"], 2 * SHORT)
                    else:
                        fog = None
                    cfgs[-1]["known"] = env.known(k, fog)
                    info.append((k, fog))
            weights, t0 = learner.weights(), time.time()
            eps = await env.play(weights, cfgs, comm=learner.comm)
            t1 = time.time()
            batch_eps, before = [], steps
            for ep, (k, cc) in zip(eps, info):
                T, won = ep["steps"], ep["outcome"] == "success"
                tr = env.shape.trace(ep, starts[k] if k is not None else None, cc)
                live = np.ones((T, 2), np.float32)
                if k is None:
                    live[:cc.private_delay_fb, 0] = 0        # a frozen character's action does nothing
                    live[:cc.private_delay_wg, 1] = 0
                    first += 0.02 * (won - first)
                elif cc is None or cc.phase_theta == "A":
                    a, L = starts[k]["t0"], env.ref["steps"]
                    # Where the end is in reach only winning counts: standing in front of the doors is not enough.
                    got = 1.0 if won else 0.5 if L - a < 0.8 * SHORT else 1.0
                    if not won:
                        got *= min(1.0, (tr["route"] - a) / min(SHORT if ep["outcome"] == "death" else min(T, 0.8 * SHORT), L - a))
                        got *= 0.5 if ep["outcome"] == "death" else 1.0
                    pace[k] += 0.2 * (got - pace[k])
                batch_eps.append({"obs": ep["obs"], "act": ep["actions"].astype(np.int64), "com": tr["say"][:-1],
                                  "lpa": ep["logp"], "live": live, "r": tr["r"],
                                  "s": env.shape.critic(ep, tr, cc, env.H),
                                  # Practice that ran its length goes on in the critic. An episode stopped because nobody got anywhere
                                  # has failed: with the critic's estimate, standing still would vouch for its own value for ever.
                                  "cut": k is not None and ep["outcome"] == "timeout" and ep["t0"] + T < env.H
                                  and not (env.shape.strict and tr["route"] - starts[k]["t0"] < T // 5)})
                steps += T
            mean_len = 0.8 * mean_len + 0.2 * float(np.mean([e["steps"] for e in eps]))
            frac = min(1.0, steps / max_steps)
            for g, lr in zip(learner.opt.param_groups, (learner.lr, 1e-3)):
                g["lr"] = lr * (1 - 0.8 * frac)
            t2 = time.time()
            st = learner.update(batch_eps, gamma=env.gamma, ent=0.005 * (1 - 0.8 * max(frac, first)))
            it += 1
            clock += [t1 - t0, t2 - t1, time.time() - t2]
            if steps >= next_eval or before < max_steps <= steps or steps >= 2 * max_steps:
                next_eval += eval_every
                score = -1.0
                for tp in TEMPERATURES:
                    res = await evaluate(env, merged(learner.actor, learner.k, learner.c), learner.comm, n_eval, EVAL_SEED0, tp)
                    w = {m: float(np.mean([e["win"] for e in r])) for m, r in res.items()}
                    # Fog can need messages, which the skill does not have: there it only breaks ties.
                    sc = float(np.mean(list(w.values()))) if tune else w["none"] + 0.1 * w["fog"]
                    if sc > score:
                        score, win, temp = sc, w, tp
                row = {"level": level, "family": family, "steps": steps, "min": round((time.time() - t_start) / 60, 1),
                       "win": {m: round(x, 2) for m, x in win.items()}, "temp": temp, "first": round(first, 2),
                       "pace": round(float(pace.mean()), 2) if len(pace) else None,
                       "ok": round(float((pace > 0.6).mean()), 2) if len(pace) else None, **st,
                       "sec": {k: round(float(x)) for k, x in zip(("play", "reward", "learn"), clock)}}
                hist.append(row)
                log(json.dumps(row))
                torch.save(learner.state(), path.with_suffix(".last.pt"))
                if score >= best:
                    best = score
                    learner.policy(level=level, family=family, win=win, temperature=temp, steps=steps, horizon=env.H, seed=seed,
                                   backplay=backplay).save_checkpoint(path, export_blob=False)
                    torch.save(dict(learner.state(), direct=direct), path.with_suffix(".raw.pt"))
                streak = streak + 1 if (min(win.values()) if tune else win["none"]) >= target else 0
                path.with_suffix(".json").write_text(json.dumps({"best": best, "history": hist}, indent=1))
                # The families start from the skill, so a level that is not won yet gets up to twice the budget.
                if streak >= 2 or steps >= max_steps * (2 if not tune and win["none"] < 0.5 else 1):
                    break
    return {"level": level, "family": family, "best": best, "steps": steps, "win": max(hist, key=lambda h: sum(h["win"].values()))["win"],
            "direct": direct}


async def train_view(level: int, family: str, out: Path, *, target: float = 0.93, **kw) -> dict:
    """The policy that sees every gate, with either reward for inverted gates (see Shaping): the second is tried only if the first
    does not reach the target; the better one is kept. Chosen by whether it wins, before any family of the level is trained."""
    runs = []
    for direct in (False, True):
        sub = out / f"{family}_{'direct' if direct else 'route'}"
        runs.append((await train(level, family, sub, direct=direct, target=target, **kw), sub / family))
        if min(runs[-1][0]["win"].values()) >= target:
            break
    res, best = max(runs, key=lambda x: x[0]["best"])
    (out / family).mkdir(parents=True, exist_ok=True)
    for f in best.glob(f"level_{level:02d}.*"):
        shutil.copy(f, out / family / f.name)
    return dict(res, tried=[r["win"] for r, _ in runs])


def queue(jobs: list[tuple[int, str]], n: int, args: argparse.Namespace) -> int:
    """Each (level, family) in its own process, n at a time; finished ones are skipped, so it can be started again. A job waits
    until the one it starts from is done."""
    raw = lambda j: args.out / j[1] / f"level_{j[0]:02d}.raw.pt"  # noqa: E731
    done = lambda j: (args.out / j[1] / f"level_{j[0]:02d}.done").exists()  # noqa: E731
    running: list[tuple[subprocess.Popen, tuple]] = []
    failed: list[tuple] = []
    todo = [j for j in jobs if not done(j)]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)

    def base(j: tuple) -> tuple | None:
        return (j[0], VIEW) if j[1] in FAMILIES else (j[0], SKILL) if j[1] == VIEW else (FIRST_LEVEL, SKILL) if j[0] != FIRST_LEVEL else None

    while todo or running:
        ready = [j for j in todo if base(j) is None or done(base(j))]
        while ready and len(running) < n:
            lv, fam = j = ready.pop(0)
            todo.remove(j)
            logf = args.out / fam / f"level_{lv:02d}.log"
            logf.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, __file__, "--level", str(lv), "--family", fam, "--out", str(args.out), "--steps", str(args.steps),
                   "--tune-steps", str(args.tune_steps), "--view-steps", str(args.view_steps), "--seed", str(args.seed), "--batch", str(args.batch)]
            if fam == SKILL and raw(j).exists():             # interrupted earlier: go on from its best
                cmd += ["--init", str(raw(j))]
            else:
                cmd += ["--init", str(raw(base(j)))] if base(j) else []
            running.append((subprocess.Popen(cmd, stdout=logf.open("w"), stderr=subprocess.STDOUT), j))
        if not running:
            print("cannot start, what they build on is missing:", todo, flush=True)
            failed += todo
            break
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
    ap.add_argument("--family", choices=(SKILL, VIEW, *FAMILIES), default=SKILL)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--levels", type=int, nargs="*", default=list(dp.TRAIN_LEVELS))
    ap.add_argument("--families", nargs="*", choices=FAMILIES, default=list(FAMILIES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "stage05_r2")
    ap.add_argument("--steps", type=float, default=3e6, help="budget of decision steps for the skill of a level")
    ap.add_argument("--tune-steps", type=float, default=1.2e6, help="budget of each family after that")
    ap.add_argument("--view-steps", type=float, default=8e5, help="budget of the policy that sees all gates, for each of its two rewards")
    ap.add_argument("--batch", type=int, default=4000, help="decision steps per update")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-backplay", action="store_true", help="one run only: all episodes start at the beginning (ablation)")
    ap.add_argument("--rounds", type=int, default=18, help="rounds of imitation before a family is trained (one run only); 6 left recurrent networks short of what they imitate")
    ap.add_argument("--init", type=Path, help="start from this .raw.pt of the same family")
    a = ap.parse_args()
    if a.all:
        skills = sorted(a.levels, key=lambda lv: lv != FIRST_LEVEL)
        late = [f for f in a.families if f == "no_comm_mlp"]     # the weakest candidate comes last
        return queue([(lv, f) for lv in skills for f in (SKILL, *((VIEW,) if a.families else ()), *(f for f in a.families if f not in late))]
                     + [(lv, f) for f in late for lv in skills], a.jobs, a)
    budget = {SKILL: a.steps, VIEW: a.view_steps}.get(a.family, a.tune_steps)
    res = asyncio.run((train_view if a.family == VIEW else train)(
        a.level, a.family, a.out, max_steps=budget, seed=a.seed, batch=a.batch, backplay=not a.no_backplay, init=a.init, rounds=a.rounds,
        log=lambda s: print(s, flush=True)))
    (a.out / a.family / f"level_{a.level:02d}.done").write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
