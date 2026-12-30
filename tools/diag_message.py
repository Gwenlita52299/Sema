"""Could the partner tell? For the 14 units of rule decider-is-blind-v1: when does the one who may see a hidden group see it, when does the
blind one need to know, and may a message about it be said by then. Report only; nothing here decides anything. No training, no family with
a channel. Present weights: `view` (plays without a mask) and the stronger family without a channel (plays under the rule).

  .venv/bin/python tools/diag_message.py --out DIR          games (seeds SEED0 ...), one row per game
  .venv/bin/python tools/diag_message.py --report DIR       tables
A unit mech2:LEVEL:GROUP flips that group instead of the level's own one (as in diag_hideable.py).

Every game is replayed twice from its key presses: without a mask (where everything is) and under the mask and the rule (what each one
sees). Step t is the t-th observation; a message said at t is read at t + 1 (strict-v3.2), so it is in time if t + 1 <= the deadline.
mech2  asker = the one that sees the flipped group, decider = the operator, who is not told the state of its gates.
  t_see     first step at which the asker has a gate of the group in view
  t_need    first step from t_see on at which NEED about this very group is legal for it (within 192 px, nearest controllable gate)
  t_dec     deadline: the first operation of the group by the decider that has no counterpart (+-10 steps) in the other game of the pair;
            the same for both games. None: the two games do not differ in operations.
mech1  asker = the blind waiter (not delayed), teller = the operator (delayed), who knows its own operation at once.
  per hidden group that the delayed one operates: t_op = its first operation; t_at = the waiter first within 128 px of a gate of it;
  t_ask / t_ask_any = first step at which a NEED or HOLD about this group / about anything is legal for the waiter; without an open
  request the operator can say nothing (READY and ACK answer, NEED and HOLD ask).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

import diag_hideable as dh
import diag_nocomm as dn
import diag_retrain_eval as de
import diag_train as dt
import stage05_train as s5
import strict_v3 as sv

SEED0, PAIRS, NEAR, REACH = 1_299_504_000, 64, 128, 96
UNITS = [f"mech1:{x}" for x in (5, 11, 15, 19, 23, 27, 31)] + [f"mech2:{x}" for x in (9, 15, 16, 17, 21, 23, 31)]


def ops_of(env, e, g, role) -> list[int]:
    """Steps at which `role` changed a button or lever of g"""
    P, out = np.vstack([e["states"][:1], e["states"]]), []
    for t, _f, k, _v in e["events"]:
        d = env.devices[k]
        if d["trig"] and d["g"] == g:
            near = [float(np.hypot(P[t, 4 * r] - d["x"], P[t, 4 * r + 1] - d["y"])) for r in (0, 1)]
            if min(near) <= REACH and int(near[1] < near[0]) == role:
                out.append(int(t))
    return sorted(set(out))


def requests(env, conf, role, full, upto) -> list[tuple[int | None, int | None]]:
    """(group a NEED may name, group a HOLD may name; -1 = not legal) at every step, with no task open and nothing cooling down"""
    lv, A = sv.level_of(env.level), dn.absolute(full["obs"][:, role])
    dag = [n["group"] for n in env.dag]
    out, name = [], ("fb", "wg")[role]
    for t in range(upto):
        gates = [(d["g"], (A[t, i, 1] * 1248, A[t, i, 2] * 928)) for i, d in enumerate(env.devices) if d["g"] is not None and not d["trig"]]
        o = full["obs"][t, role]
        L = sv.legal(lv, name, (float(o[0]) * 1248, float(o[1]) * 928), gates, (), {}, t, dag_groups=dag, **sv.rules_for(conf, name, t))
        out.append((L.need.group if L.need else -1, L.hold.group if L.hold else -1))
    return out


def blank_ops(env, S, rows, full, recv) -> None:
    """For the game of a pair with the earliest operation that the other game lacks: cf_see, cf_need = when the asker would see the group
    and could name it, had it walked as in the other game (which goes on without that operation) with the group as it is in this one."""
    lv, dag = sv.level_of(env.level), [n["group"] for n in env.dag]
    for k in range(0, len(rows), 2):
        lone = [[t for t in rows[k + i]["ops"] if not any(abs(t - u) <= 10 for u in rows[k + 1 - i]["ops"])] for i in (0, 1)]
        if not (lone[0] or lone[1]):
            continue
        i = 0 if not lone[1] or (lone[0] and lone[0][0] <= lone[1][0]) else 1
        m, y, dec = rows[k + i], full[k + 1 - i], lone[i][0]
        role = 0 if m["teller"] == "fb" else 1
        A, B = dn.absolute(full[k + i]["obs"][:, role]), dn.absolute(y["obs"][:, role])
        m.update(extra=True, dec=dec, cf_see=None, cf_need=None)
        for t in range(min(lone[1 - i][0] if lone[1 - i] else len(B), len(B))):
            at = [(d["g"], tuple((A[min(t, dec - 1), j] if d["g"] == m["group"] else B[t, j])[1:3] * (1248, 928))) for j, d in enumerate(env.devices)
                  if d["g"] is not None and not d["trig"]]
            o = y["obs"][t, role]
            pos = (float(o[0]) * 1248, float(o[1]) * 928)
            if m["cf_see"] is None and min(np.hypot(x[0] - pos[0], x[1] - pos[1]) for g, x in at if g == m["group"]) <= sv.RADIUS_PX:
                m["cf_see"] = t
            L = sv.legal(lv, m["teller"], pos, at, (), {}, t, dag_groups=dag, **sv.rules_for(S[k + i], m["teller"], t))
            if L.need and L.need.group == m["group"]:
                m["cf_need"] = t
                break


async def unit(name: str, rules: dict, out: Path, seed0: int = SEED0) -> None:
    mech, lv, *alt = name.split(":")
    lv, alt, f = int(lv), int(alt[0]) if alt else None, out / f"{name.replace(':', '_')}.json"
    if f.exists():
        return
    rule = dh.rule_for(lv, mech, alt, rules)
    async with s5.LevelEnv(lv, points=1) as env:
        S = [c for _, c in s5.eval_set(lv, mech, 2 * PAIRS, seed0)]
        if alt is not None:
            S = [dh.flipped(c, alt) for c in S]
        tau = lambda c: max(c.private_delay_fb, c.private_delay_wg)  # noqa: E731
        budget, _ = dn.sb._load_frozen_budget(lv, dn.TEACHERS)
        fam = dn.strong_family(mech, lv)
        res = {"level": lv, "mech": mech, "family": fam, "budget": budget, "horizon": env.H, "seed0": seed0, "group": alt, "rows": {}}
        recv = {}
        for i, d in enumerate(env.devices):
            if d["g"] is not None and not d["trig"]:
                recv.setdefault(d["g"], []).append(i)

        async def replay(confs, games, ru):
            eps = [{"seed": c.seed, "conflict": c.to_js_config(), "jitter": s5._jitter_for(lv, c.seed), "actions": e["actions"].tolist()} for c, e in zip(confs, games)]
            if ru:
                eps = [dt.with_rule(x, env.devices, ru) for x in eps]
            r = []
            for i in range(0, len(eps), 16):
                r += await env.play(None, eps[i:i + 16], comm=False, greedy=False, obs=True, protocol=None)
            assert [(x["outcome"], x["steps"]) for x in r] == [(x["outcome"], x["steps"]) for x in games]
            return r
        for who in ("view", "no_comm"):
            w = de.weights(dn.TEACHERS / (s5.VIEW if who == "view" else fam) / f"level_{lv:02d}.pt")
            G = await de.games(env, w, [s5.lift(c) for c in S] if who == "view" else S, None if who == "view" else rule)
            full, masked = await replay([s5.lift(c) for c in S], G, None), await replay(S, G, rule)
            rows = []
            for k, (c, e) in enumerate(zip(S, G)):
                won = e["outcome"] == "success" if mech == "mech2" else s5.active_budget_win(e["outcome"], e["steps"], tau(c), budget)
                row = {"branch": c.phase_theta if mech == "mech2" else tau(c), "won": bool(won), "outcome": e["outcome"], "steps": e["steps"]}
                if mech == "mech2":
                    blind = 0 if rule[mech]["fb"]["gates"] else 1
                    g, = rule[mech][("fb", "wg")[blind]]["gates"]
                    seen = (np.abs(masked[k]["obs"][:, 1 - blind, dn.DEV].reshape(-1, 20, 7))[:, recv[g]].sum((1, 2)) > 0)
                    assert not np.abs(masked[k]["obs"][:, blind, dn.DEV].reshape(-1, 20, 7))[:, recv[g]].any()
                    ts = dn.first(seen)
                    rq = requests(env, c, 1 - blind, full[k], e["steps"])
                    a, b = ops_of(env, e, g, blind), ops_of(env, G[k ^ 1], g, blind)
                    alone = [t for t in a if not any(abs(t - u) <= 10 for u in b)] + [t for t in b if not any(abs(t - u) <= 10 for u in a)]
                    P = [x["obs"][:, blind, :2] * (1248, 928) for x in (full[k], full[k ^ 1])]
                    n = min(map(len, P))
                    row.update(group=g, teller=("wg", "fb")[blind], ops=a, t_see=ts,
                               t_need=None if ts is None else next((t for t in range(ts, len(rq)) if rq[t][0] == g), None),
                               t_dec=min(alone, default=None), t_split=dn.first(np.hypot(*(P[0][:n] - P[1][:n]).T) > 32))
                else:
                    d = 0 if c.delayed_role == "fb" else 1
                    hid = rule[mech][("wg", "fb")[d]]
                    rq = requests(env, c, 1 - d, full[k], e["steps"])
                    pos = full[k]["obs"][:, 1 - d, :2] * (1248, 928)
                    row.update(waiter=("wg", "fb")[d], t_ask_any=next((t for t, r in enumerate(rq) if r != (-1, -1)), None), groups={})
                    for g in hid["all"] + hid["gates"]:
                        o = ops_of(env, e, g, d)
                        if not o:
                            continue
                        at = np.min([np.hypot(pos[:, 0] - env.devices[i]["x"], pos[:, 1] - env.devices[i]["y"]) for i in recv.get(g, [])] or [np.full(len(pos), 9e9)], axis=0)
                        row["groups"][str(g)] = {"t_op": o[0], "t_at": dn.first(at <= NEAR), "t_ask": next((t for t, r in enumerate(rq) if g in r), None),
                                                 "t_ask_need": next((t for t, r in enumerate(rq) if r[0] == g), None), "ops": len(o)}
                rows.append(row)
            if mech == "mech2":
                blank_ops(env, S, rows, full, recv)
            res["rows"][who] = rows
    f.write_text(json.dumps(res))
    print(name, "done", flush=True)


def med(x) -> str:
    return "—" if not len(x) else f"{np.percentile(x, 10):.0f} / {np.median(x):.0f} / {np.percentile(x, 90):.0f}"


def report(d: Path) -> None:
    print("### 机制 II：看得见的人能不能赶在操作者之前说\n")
    print("只看每对里“需要多拨一次”的那一局（消息要说的就是这一次）；另一局沉默即可。\n")
    print("| 关 | 谁的局 | 局数 | 哪一支要多拨 | 决定在第几步 P10/中位/P90 | 决定前已看到 | 决定前能说 NEED | 若延迟 10 步 | 不拨也走得到能说的位置 | 为此要等 中位/P90 | 赢局剩余步数 P10/中位/P90 | 等得起 |")
    print("|--:|---|--:|---|---|--:|--:|--:|--:|---|---|--:|")
    for f in sorted(d.glob("mech2_*.json")):
        j = json.loads(f.read_text())
        for who, rows in j["rows"].items():
            X = [r for r in rows if r["won"] and r.get("extra")]
            if not X:
                print(f"| {j['level']} | {who} | 0 | 两支按法相同，没有可比的决定 | | | | | | | | |")
                continue
            pc = lambda v: f"{np.mean(list(v)):.0%}"  # noqa: E731
            wait, left = [max(0, r["cf_need"] + 1 - r["dec"]) if r["cf_need"] is not None else None for r in X], [j["horizon"] - r["steps"] for r in X]
            w = [x for x in wait if x is not None]
            n = {b: sum(r["branch"] == b for r in X) for b in "AB"}
            early = lambda r, key, lag: r[key] is not None and r[key] + lag <= r["dec"]  # noqa: E731
            print(f"| {j['level']} | {who} | {len(X)} | A {n['A']} / B {n['B']} | {med([r['dec'] for r in X])} | {pc(early(r, 't_see', 1) for r in X)} | "
                  f"{pc(early(r, 't_need', 1) for r in X)} | {pc(early(r, 't_need', 10) for r in X)} | {pc(x is not None for x in wait)} | "
                  f"{f'{np.median(w):.0f} / {np.percentile(w, 90):.0f}' if w else '—'} | {med(left)} | {pc(x is not None and x <= s for x, s in zip(wait, left))} |")
    print("\n### 机制 I：等待的人先问，操作的人才能答\n")
    print("得知 = max(拨动 + 1, 能问这组 + 2)：问到达 1 步，答到达再 1 步。\n")
    print("| 关 | 谁的局 | 组 | τ | 局数 | 能问这组 | 得知 − 到门口 P10/中位/P90（正 = 要在门口等） | 其中因消息多等 P50/P90 | 延迟 10 步时多等 P50/P90 | 赢局剩余步数 P10/中位/P90 | 等得起（1 步 / 10 步） |")
    print("|--:|---|--:|--:|--:|--:|---|---|---|---|---|")
    for f in sorted(d.glob("mech1_*.json")):
        j = json.loads(f.read_text())
        for who, rows in j["rows"].items():
            for g in sorted({g for r in rows if r["won"] for g in r["groups"]}, key=int):
                for tau in (0, 80):
                    R = [(r["groups"][g], j["budget"] - (r["steps"] - tau)) for r in rows if r["won"] and r["branch"] == tau and g in r["groups"]]
                    A = [(x, s) for x, s in R if x["t_ask"] is not None and x["t_at"] is not None]
                    if not R:
                        continue
                    if not A:
                        print(f"| {j['level']} | {who} | {g} | {tau} | {len(R)} | {np.mean([x['t_ask'] is not None for x, _ in R]):.0%} | 等待者没到过门口 | | | | |")
                        continue
                    know = {k: [max(x["t_op"] + k, x["t_ask"] + 2 * k) for x, _ in A] for k in (1, 10)}
                    # what the message costs over seeing it at once: later than both the arrival at the gate and the operation
                    more = {k: [max(0, t - max(x["t_at"], x["t_op"])) for t, (x, _) in zip(know[k], A)] for k in know}
                    h = lambda v: f"{np.median(v):.0f} / {np.percentile(v, 90):.0f}"  # noqa: E731
                    print(f"| {j['level']} | {who} | {g} | {tau} | {len(R)} | {np.mean([x['t_ask'] is not None for x, _ in R]):.0%} | {med([t - x['t_at'] for t, (x, _) in zip(know[1], A)])} | "
                          f"{h(more[1])} | {h(more[10])} | {med([s for _, s in A])} | {' / '.join(f'{np.mean([m <= s for m, (_, s) in zip(more[k], A)]):.0%}' for k in (1, 10))} |")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--seed0", type=int, default=SEED0)
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    a.out.mkdir(parents=True, exist_ok=True)
    rules, sem = json.loads((de.D / "rule.json").read_text())["levels"], asyncio.Semaphore(4)

    async def one(u):
        async with sem:
            await unit(u, rules, a.out, a.seed0)
    await asyncio.gather(*map(one, a.units))


if __name__ == "__main__":
    asyncio.run(main())
