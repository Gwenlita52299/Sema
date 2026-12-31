"""Behaviour metrics per episode for policy evaluations and human demos, plus a per-run audit report
(P0 #1 of the RL-trajectory-audit review, 2026-12-08; project file knowledge/claude/sema-rl-trajectory-audit-gaps.md).

Why: outcome counts (success / death / milestones) say *that* an episode failed, not *how*. These metrics are the
"look at these first" layer: they are computed the same way on human demos (the reference line) and on evaluation
episodes, and each flagged episode says why it is worth reading.

Per role:
  idle_rate          share of steps with no key pressed, from step DEAD_START on (the first ~2.4 s of a level ignore
                     input, so those steps say nothing)
  first_key_step     first step with W / A / D
  first_move_step    first step the character is >= MOVE_PX from its spawn (needs positions)
  start_dir          L / R of that first move (without positions: the first A / D key from step DEAD_START on)
  longest_stall      longest run of steps after the first move in which the character stays inside a
                     STALL_PX x STALL_PX box (stuck in front of a barrier, waiting, walking on the spot)
  reversals_per_100  left/right reversals of the actual x motion per 100 steps after the first move (loops)
  hazard_steps, hazard_jump_rate
                     steps at a pool that is deadly to this role (tools/skill_metrics.py geometry) and the share of
                     them with W pressed
Per episode: outcome, steps, death role / step, messages (count, per header, repeated-header rate), DONE support
(a DONE counts as supported when a mechanism event happened between the task's enqueue and the DONE), request /
parse errors, mean latency, mean output length (think_chars), and `flags`: why the episode is worth reading.

    python tools/behavior_metrics.py demos                                  # -> results/audit/demo_reference.json
    python tools/behavior_metrics.py report results/eval/RUN_A [RUN_B ...] --out results/audit/NAME
        # -> NAME/audit.json (every episode's metrics) and NAME/audit.md (per-level table vs demos, success with
        #    95 % Wilson intervals, run-vs-run comparison, flagged episodes in reading order)

Eval episodes need --trace basic (the default) for the position metrics; older runs without positions still get the
key, message and outcome metrics. Replayed --prefix steps are excluded from the policy's key metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402
import skill_metrics as sk  # noqa: E402

ROLES = ("fb", "wg")
NAME = {"fb": "Fireboy", "wg": "Watergirl"}
DEAD_START = 12          # steps (200 ms each) at the start of a level in which key presses do not move anyone
MOVE_PX = 16             # displacement from spawn that counts as the first real move
STALL_PX = 48            # box size for a stall
REV_PX = 4               # per-step |dx| below this is "not moving" for reversal counting
LONG_STALL = 40          # flag: stalls at least this long
EARLY_DEATH = 40         # flag: deaths before this step
IDLE_GAP = 0.30          # flag: idle rate this far from the demos' mean
MIN_IDLE_STEPS = 10      # idle rate needs at least this many steps after DEAD_START (else None)
DEMO_ROOT = ROOT / "results/demos"
REF_PATH = ROOT / "results/audit/demo_reference.json"


# ------------------------------------------------------------------ parsing

def keys_of(action: str | None) -> set[str] | None:
    """Keys pressed anywhere in the 6 slots of an action string; None when it does not parse."""
    m = sf.ACTION_RE.search(action or "")
    if not m:
        return None
    return set(m.group(2).partition(";")[2].replace(";", " ").split())


def header_key(msg: str) -> str | None:
    """The message without its free-text note ("NEED blue platform @4,6"), None when the header is malformed."""
    h = sf.parse_header(msg)
    return (msg.split(":", 1)[0].strip() if h else None)


def from_eval(ep: dict) -> dict:
    steps = []
    for s in ep.get("steps_log") or []:
        row = {"t": s["t"], "replay": bool(s.get("replay")), "pos": {}, "keys": {}, "msg": {}, "think": {},
               "dying": s.get("dying") or {}}
        for r in ROLES:
            p = (s.get("pos") or {}).get(r)
            row["pos"][r] = (p["x"], p["y"]) if p and p.get("x") is not None else None
            rr = s.get(r) or {}
            row["keys"][r] = keys_of(rr.get("action"))
            row["msg"][r] = rr.get("msg")
            row["think"][r] = rr.get("think_chars")
        steps.append(row)
    sw = [e["step"] for e in ((ep.get("skills") or {}).get("switch_events") or []) if e.get("step") is not None]
    return {"source": "eval", "level": int(ep["level"]), "outcome": ep.get("outcome"), "death": ep.get("death"),
            "n_steps": ep.get("steps", len(steps)), "steps": steps, "switch_steps": sorted(sw),
            "queue_log": ep.get("queue_log") or [], "errors": ep.get("errors") or {},
            "latency": ep.get("latency_mean_s"), "prefix_steps": (ep.get("prefix") or {}).get("steps") or 0}


def from_demo(ep_dir: Path) -> dict:
    level, raw = sk.load_demo_steps(ep_dir)
    acts = {}
    for r, fname in (("fb", "fireboy"), ("wg", "watergirl")):
        f = ep_dir / "roles" / f"{fname}.jsonl"
        acts[r] = {}
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    acts[r][d["step"]] = d.get("action")
    steps = []
    for s in raw:
        k = s["step"]
        row = {"t": k, "replay": False, "pos": {r: sk._pos(s.get("state"), r) for r in ROLES},
               "keys": {r: keys_of(acts[r].get(k)) for r in ROLES}, "msg": {r: None for r in ROLES},
               "think": {r: None for r in ROLES}, "dying": s.get("dying") or {}}
        steps.append(row)
    check = {}
    if (ep_dir / "check.json").exists():
        check = json.loads((ep_dir / "check.json").read_text())
    try:
        sw = [e["step"] for e in sk.demo_metrics(ep_dir)[1]["switches"]["events"] if e["step"] is not None]
    except Exception:  # noqa: BLE001  -- old demos without mechanism data
        sw = []
    return {"source": "demo", "id": ep_dir.name, "level": level, "outcome": check.get("outcome"),
            "death": check.get("death"), "n_steps": len(steps), "steps": steps, "switch_steps": sorted(sw),
            "queue_log": [], "errors": {}, "latency": None, "prefix_steps": 0}


# ------------------------------------------------------------------ metrics

def longest_stall(pos: list[tuple[float, float] | None]) -> int:
    best, i, n = 0, 0, len(pos)
    while i < n:
        if pos[i] is None:
            i += 1
            continue
        x0 = x1 = pos[i][0]
        y0 = y1 = pos[i][1]
        j = i + 1
        while j < n and pos[j] is not None:
            x, y = pos[j]
            nx0, nx1, ny0, ny1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            if nx1 - nx0 > STALL_PX or ny1 - ny0 > STALL_PX:
                break
            x0, x1, y0, y1 = nx0, nx1, ny0, ny1
            j += 1
        best = max(best, j - i)
        i += 1
    return best


def reversals(xs: list[float]) -> int:
    n, last = 0, 0
    for a, b in zip(xs, xs[1:]):
        dx = b - a
        if abs(dx) < REV_PX:
            continue
        sgn = 1 if dx > 0 else -1
        if last and sgn != last:
            n += 1
        last = sgn
    return n


def role_metrics(level: int, steps: list[dict], role: str, skip_before: int = 0) -> dict:
    own = [s for s in steps if s["t"] >= skip_before]          # policy-chosen steps (prefix replay excluded)
    keys = [s["keys"][role] for s in own]
    late = [k for s, k in zip(own, keys) if s["t"] >= DEAD_START and k is not None]
    out = {"idle_rate": round(sum(len(k) == 0 for k in late) / len(late), 3) if len(late) >= MIN_IDLE_STEPS else None,
           "first_key_step": next((s["t"] for s, k in zip(own, keys) if k and k & {"W", "A", "D"}), None),
           "first_move_step": None, "start_dir": None, "start_dir_from": None, "longest_stall": None,
           "reversals_per_100": None, "hazard_steps": None, "hazard_jump_rate": None}
    pos = [s["pos"][role] for s in steps]
    if any(pos):
        p0 = next(p for p in pos if p)
        fm = next((i for i, p in enumerate(pos) if p and abs(p[0] - p0[0]) >= MOVE_PX), None)
        if fm is not None:
            out.update(first_move_step=steps[fm]["t"], start_dir="R" if pos[fm][0] > p0[0] else "L",
                       start_dir_from="pos")
            after = pos[fm:]
            out["longest_stall"] = longest_stall(after)
            xs = [p[0] for p in after if p]
            out["reversals_per_100"] = round(100 * reversals(xs) / max(len(xs), 1), 2)
        else:
            out["longest_stall"] = 0
            out["reversals_per_100"] = 0.0
        mine = [p for p in sk.pools(level) if role in p["deadly_to"]]
        near = jumps = 0
        for s in own:
            p, k = s["pos"][role], s["keys"][role]
            if p is None or k is None:
                continue
            x, y = p
            if any(pl["y"] - sk.BAND_ABOVE <= y <= pl["y"] + sk.BAND_BELOW
                   and pl["x0"] - sk.APPROACH <= x <= pl["x1"] + sk.APPROACH for pl in mine):
                near += 1
                jumps += "W" in k
        out["hazard_steps"] = near
        out["hazard_jump_rate"] = round(jumps / near, 3) if near else None
    if out["start_dir"] is None:
        k = next((k for s, k in zip(own, keys) if s["t"] >= DEAD_START and k and k & {"A", "D"}), None)
        if k:
            out.update(start_dir="R" if "D" in k and "A" not in k else "L" if "A" in k and "D" not in k else None,
                       start_dir_from="keys")
    th = [s["think"][role] for s in own if s["think"][role] is not None]
    out["think_chars_mean"] = round(statistics.mean(th), 1) if th else None
    return out


def message_metrics(ep: dict) -> dict:
    per_role, types = {}, Counter()
    for r in ROLES:
        ms = [s["msg"][r] for s in ep["steps"] if s["msg"][r]]
        hk = [header_key(m) for m in ms]
        rep = sum(1 for a, b in zip(hk, hk[1:]) if a and a == b)
        per_role[r] = {"n": len(ms), "repeat_rate": round(rep / (len(ms) - 1), 3) if len(ms) > 1 else None}
        for m in ms:
            types[(sf.parse_header(m) or {"type": "BAD"})["type"]] += 1
    enq = {e["n"]: e["t"] for e in ep["queue_log"] if e.get("event") == "enqueued"}
    done = [e for e in ep["queue_log"] if e.get("event") in ("done", "done_unknown")]
    sup = 0
    for e in done:
        t0 = enq.get(e.get("n"))
        if t0 is not None and any(t0 - 1 <= k <= e["t"] for k in ep["switch_steps"]):
            sup += 1
    return {"n": sum(v["n"] for v in per_role.values()), "types": dict(types), "per_role": per_role,
            "done": len(done), "done_supported": sup, "done_unknown": sum(e["event"] == "done_unknown" for e in done)}


def death_step(ep: dict) -> int | None:
    if ep["outcome"] != "death":
        return None
    return next((s["t"] for s in ep["steps"] if any((s["dying"] or {}).get(r) for r in ROLES)), ep["n_steps"])


def episode_metrics(ep: dict) -> dict:
    return {"source": ep["source"], "level": ep["level"], "outcome": ep["outcome"], "death": ep["death"],
            "death_step": death_step(ep), "n_steps": ep["n_steps"], "prefix_steps": ep["prefix_steps"],
            "has_pos": any(s["pos"][r] for s in ep["steps"] for r in ROLES),
            "roles": {r: role_metrics(ep["level"], ep["steps"], r, ep["prefix_steps"]) for r in ROLES},
            "messages": message_metrics(ep), "errors": ep["errors"], "latency": ep["latency"]}


# ------------------------------------------------------------------ demo reference

def demo_dirs(levels: list[int] | None = None) -> list[Path]:
    out = []
    for d in sorted(DEMO_ROOT.glob("level_*")):
        lv = int(d.name.split("_")[1])
        if levels and lv not in levels:
            continue
        out += [e for e in sorted(d.iterdir()) if (e / "steps.jsonl").exists() and (e / "meta.json").exists()]
    return out


def build_reference(levels: list[int] | None = None) -> dict:
    per: dict[str, list[dict]] = defaultdict(list)
    for e in demo_dirs(levels):
        try:
            m = episode_metrics(from_demo(e))
        except Exception as exc:  # noqa: BLE001
            print(f"skip {e}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        m["id"] = e.name
        per[str(m["level"])].append(m)
    ref = {}
    for lv, eps in sorted(per.items(), key=lambda x: int(x[0])):
        ok = [m for m in eps if m["outcome"] == "success"]
        entry = {"episodes": len(eps), "success": len(ok), "steps_success_median":
                 statistics.median([m["n_steps"] for m in ok]) if ok else None, "roles": {}}
        for r in ROLES:
            rm = [m["roles"][r] for m in ok]
            dirs = Counter(x["start_dir"] for x in rm if x["start_dir"])
            hz = [(x["hazard_steps"], x["hazard_jump_rate"]) for x in rm if x["hazard_steps"]]
            entry["roles"][r] = {
                "idle_rate": _mean([x["idle_rate"] for x in rm]),
                "start_dir": dirs.most_common(1)[0][0] if dirs else None,
                "start_dir_share": round(dirs.most_common(1)[0][1] / sum(dirs.values()), 2) if dirs else None,
                "first_move_step": _median([x["first_move_step"] for x in rm]),
                "longest_stall": _median([x["longest_stall"] for x in rm]),
                "longest_stall_max": max([x["longest_stall"] for x in rm if x["longest_stall"] is not None],
                                         default=None),
                "reversals_per_100": _mean([x["reversals_per_100"] for x in rm]),
                "hazard_jump_rate": round(sum(n * j for n, j in hz) / sum(n for n, _ in hz), 3) if hz else None}
        entry["demos"] = [{"id": m["id"], "outcome": m["outcome"], "n_steps": m["n_steps"],
                           **{f"{r}_{k}": m["roles"][r][k] for r in ROLES
                              for k in ("idle_rate", "longest_stall", "reversals_per_100", "start_dir")}}
                          for m in eps]
        ref[lv] = entry
    return ref


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def load_reference() -> dict:
    if REF_PATH.exists():
        return json.loads(REF_PATH.read_text())
    ref = build_reference()
    REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    REF_PATH.write_text(json.dumps(ref, indent=1))
    return ref


# ------------------------------------------------------------------ flags

def flags_of(m: dict, ref: dict) -> list[str]:
    """Why this episode is worth reading, most important first."""
    f = []
    errs = m["errors"] or {}
    if errs.get("request") or errs.get("unparsed"):
        f.append(f"errors {dict(errs)}")
    if m["outcome"] == "success":
        f.append("success: check it is a real strategy (compare to demos / other checkpoints)")
    rl = (ref.get(str(m["level"])) or {}).get("roles", {})
    for r in ROLES:
        x, d = m["roles"][r], rl.get(r) or {}
        if d.get("start_dir") and x["start_dir"] and x["start_dir"] != d["start_dir"] and (d.get("start_dir_share") or 0) >= 0.8:
            f.append(f"{r} starts {x['start_dir']}, demos {d['start_dir']} ({d['start_dir_share']:.0%})")
        if x["longest_stall"] is not None and x["longest_stall"] >= LONG_STALL and \
                x["longest_stall"] > (d.get("longest_stall_max") or 0):
            f.append(f"{r} stalls {x['longest_stall']} steps (demos max {d.get('longest_stall_max')})")
        if x["idle_rate"] is not None and d.get("idle_rate") is not None and abs(x["idle_rate"] - d["idle_rate"]) > IDLE_GAP:
            f.append(f"{r} idle {x['idle_rate']:.0%} vs demos {d['idle_rate']:.0%}")
        if x["reversals_per_100"] is not None and d.get("reversals_per_100") is not None and \
                x["reversals_per_100"] >= 8 and x["reversals_per_100"] > 2 * d["reversals_per_100"]:
            f.append(f"{r} back-and-forth {x['reversals_per_100']}/100 steps vs demos {d['reversals_per_100']}")
        if x["hazard_jump_rate"] is not None and d.get("hazard_jump_rate") and x["hazard_steps"] >= 5 and \
                x["hazard_jump_rate"] < 0.5 * d["hazard_jump_rate"]:
            f.append(f"{r} jumps at {x['hazard_jump_rate']:.0%} of pool steps vs demos {d['hazard_jump_rate']:.0%}")
    if m["death_step"] is not None and m["death_step"] < EARLY_DEATH:
        f.append(f"early death ({m['death']}, step {m['death_step']})")
    mm = m["messages"]
    if mm["done"] > mm["done_supported"]:
        f.append(f"{mm['done'] - mm['done_supported']}/{mm['done']} DONE without a mechanism event")
    for r in ROLES:
        rr = mm["per_role"][r]["repeat_rate"]
        if rr is not None and rr >= 0.5 and mm["per_role"][r]["n"] >= 3:
            f.append(f"{r} repeats the same message header ({rr:.0%})")
    if m["outcome"] == "timeout":
        f.append("timeout")
    return f


# ------------------------------------------------------------------ SEMA v3.1 mech_validator & silent-control audits

FALSE_DONE_RELEASE_LIMIT = 0.05  # Oral acceptance criterion: < 5% false DONE/RELEASE


def mech_validator_audit(
    ep: dict,
    sidecar: dict | None = None,
    *,
    horizon: int = 80,
) -> dict:
    """Audit every emitted message in an episode against Stage 0 `mech_validator.py`.

    Tracks:
      - `total_messages`, `valid_messages`, `invalid_messages`, `grounding_pass_rate`
      - `done_release_total`, `false_done_count`, `false_release_count`, `false_done_release_rate`
      - `passes_false_done_release_gate` (< 5% when done_release_total > 0, True when 0)
      - `reports`: how many REPORTs, how many of them name the wrong state, how many are about what the sender cannot see. Described
        only: no gate depends on it
      - `per_type`, `per_reason`

    `ep["conflict"]` has to be there for episodes of mechanism II: without it a REPORT about a hidden gate looks right.
    """
    level = int(ep["level"])
    sc = sidecar if sidecar is not None else se.load_sidecar(level)
    raw_steps = ep.get("steps_log") or []

    # Normalize eval_sema step dicts to the shape expected by mech_validator
    norm_steps: list[dict] = []
    for s in raw_steps:
        mech = dict(s.get("mechanisms") or s.get("mech") or {})
        if "chars" not in mech and isinstance(s.get("pos"), dict):
            mech["chars"] = {
                r: s["pos"][r]
                for r in ROLES
                if isinstance(s["pos"].get(r), dict) and s["pos"][r].get("x") is not None
            }
        norm_steps.append({
            "mechanisms": mech,
            "state": s.get("state") or {},
        })

    # Reconstruct task_info context per task ID from queue_log + enqueued message headers
    task_contexts: dict[int, dict] = {}
    qlog = ep.get("queue_log") or []
    for q in qlog:
        if q.get("event") == "enqueued" and "n" in q:
            n = int(q["n"])
            t_enq = int(q.get("t", 0))
            sender_q = q.get("from")
            msg_q = q.get("msg")
            if not msg_q and 0 <= t_enq < len(raw_steps) and sender_q in ROLES:
                msg_q = (raw_steps[t_enq].get(sender_q) or {}).get("msg")
            group = q.get("group")
            zone = q.get("zone")
            origin_pos = q.get("sent_from")
            if origin_pos is None and 0 <= t_enq < len(norm_steps) and sender_q in ROLES:
                origin_pos = mv._char_pos(norm_steps[t_enq], sender_q)
            task_contexts[n] = mv.task_context(msg_q, sc, origin_pos, group=group, zone=zone, asker=sender_q)

    total = 0
    valid = 0
    done_release_total = 0
    false_done = 0
    false_release = 0
    reports: Counter = Counter()
    per_type: Counter = Counter()
    per_reason: Counter = Counter()
    details: list[dict] = []

    for idx, s in enumerate(raw_steps):
        for r in ROLES:
            msg = (s.get(r) or {}).get("msg")
            if not msg:
                continue
            total += 1
            parsed = mv.parse_msg_header(msg)
            tinfo = None
            if parsed and "ref" in parsed:
                tinfo = task_contexts.get(int(parsed["ref"]))
            res = mv.validate_message(
                msg, r, idx, norm_steps, sc, task_info=tinfo, horizon=horizon, conflict=ep.get("conflict"),
            )
            mtype = res.msg_type or "MALFORMED"
            per_type[mtype] += 1
            per_reason[res.reason] += 1
            if res.valid:
                valid += 1
            if mtype == "REPORT":
                reports["total"] += 1
                reports["wrong_state"] += res.stages.get("state_true") is False
                reports["not_seen"] += not res.stages.get("sender_sees_it")
            if mtype in ("DONE", "READY", "RELEASE"):
                done_release_total += 1
                if not res.valid:
                    if mtype == "RELEASE":
                        false_release += 1
                    else:
                        false_done += 1
            details.append({
                "t": int(s.get("t", idx)),
                "role": r,
                "msg": msg,
                "type": mtype,
                "valid": res.valid,
                "reason": res.reason,
                "matched_group": res.matched_group,
            })

    false_dr = false_done + false_release
    false_dr_rate = (false_dr / done_release_total) if done_release_total > 0 else 0.0
    grounding_rate = (valid / total) if total > 0 else 1.0
    return {
        "level": level,
        "total_messages": total,
        "valid_messages": valid,
        "invalid_messages": total - valid,
        "grounding_pass_rate": round(grounding_rate, 4),
        "done_release_total": done_release_total,
        "false_done_count": false_done,
        "false_release_count": false_release,
        "false_done_release_count": false_dr,
        "false_done_release_rate": round(false_dr_rate, 4),
        "passes_false_done_release_gate": false_dr_rate < FALSE_DONE_RELEASE_LIMIT,
        "reports": {k: reports[k] for k in ("total", "wrong_state", "not_seen")},
        "per_type": dict(per_type),
        "per_reason": dict(per_reason),
        "details": details,
    }


def silent_control_chatter_audit(
    episodes: list[dict],
    *,
    silent_levels: tuple[int, ...] = cs.INDEPENDENT_CONTROL_LEVELS,
    max_msgs_per_ep: float = 0.5,
) -> dict:
    """Audit communication silence on independent control levels `(3, 6, 12, 26)` where Delta J_oracle ~ 0."""
    target_set = set(int(lv) for lv in silent_levels)
    matched = [ep for ep in episodes if int(ep.get("level", -1)) in target_set]
    if not matched:
        return {
            "silent_levels": list(silent_levels),
            "n_episodes": 0,
            "msgs_per_ep": 0.0,
            "comm_tokens_per_ep": 0.0,
            "zero_msg_episode_rate": 1.0,
            "passes_silent_chatter_gate": True,
            "per_level": {},
        }

    total_msgs = 0
    total_toks = 0
    zero_eps = 0
    by_lv: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for ep in matched:
        lv = int(ep["level"])
        n_m = 0
        c_tok = 0
        if "steps_log" in ep and ep["steps_log"]:
            for s in ep["steps_log"]:
                for r in ROLES:
                    m = (s.get(r) or {}).get("msg")
                    if m:
                        n_m += 1
                        c_tok += max(1, (len(m.strip()) + 3) // 4)
        else:
            n_m = int(ep.get("n_messages") or 0)
            c_tok = int(ep.get("comm_tokens") or 0)
        total_msgs += n_m
        total_toks += c_tok
        if n_m == 0:
            zero_eps += 1
        by_lv[lv].append((n_m, c_tok))

    n_eps = len(matched)
    msgs_per_ep = total_msgs / float(n_eps)
    toks_per_ep = total_toks / float(n_eps)
    zero_rate = zero_eps / float(n_eps)
    per_level = {
        str(lv): {
            "n_episodes": len(rows),
            "msgs_per_ep": round(sum(m for m, _ in rows) / len(rows), 3),
            "comm_tokens_per_ep": round(sum(t for _, t in rows) / len(rows), 2),
            "zero_msg_rate": round(sum(1 for m, _ in rows if m == 0) / len(rows), 3),
        }
        for lv, rows in sorted(by_lv.items())
    }
    return {
        "silent_levels": list(silent_levels),
        "n_episodes": n_eps,
        "msgs_per_ep": round(msgs_per_ep, 3),
        "comm_tokens_per_ep": round(toks_per_ep, 2),
        "zero_msg_episode_rate": round(zero_rate, 4),
        "passes_silent_chatter_gate": msgs_per_ep <= max_msgs_per_ep,
        "per_level": per_level,
    }


# ------------------------------------------------------------------ runs + report

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run_episodes(run: Path) -> list[tuple[str, dict]]:
    files = sorted(run.glob("items/*/episodes/L*.json")) + sorted(run.glob("episodes/L*.json"))
    out = []
    for f in files:
        if f.name.endswith("_frames"):
            continue
        ep = json.loads(f.read_text())
        if (ep.get("errors") or {}).get("request", 0) >= ep.get("steps", 0) > 0:     # server down: invalid
            continue
        out.append((str(f.relative_to(run)), ep))
    return out


def run_config(run: Path) -> dict:
    for c in (run / "config.json", *sorted(run.glob("items/*/config.json"))[:1]):
        if c.exists():
            return json.loads(c.read_text())
    return {}


def audit_run(run: Path, ref: dict) -> dict:
    cfg = run_config(run)
    eps = []
    for name, raw in run_episodes(run):
        m = episode_metrics(from_eval(raw))
        m.update(file=name, seed=raw.get("seed"), flags=flags_of(m, ref))
        eps.append(m)
    return {"run": str(run.relative_to(ROOT) if run.is_relative_to(ROOT) else run),
            "ckpt": cfg.get("ckpt"), "temperature": cfg.get("temperature"), "seed": cfg.get("seed"),
            "hist_actions": cfg.get("hist_actions"), "episodes": eps}


def level_summary(eps: list[dict]) -> dict:
    by = defaultdict(list)
    for m in eps:
        by[m["level"]].append(m)
    out = {}
    for lv, ms in sorted(by.items()):
        n, k = len(ms), sum(m["outcome"] == "success" for m in ms)
        row = {"n": n, "success": k, "ci": wilson(k, n), "deaths": sum(m["outcome"] == "death" for m in ms),
               "timeouts": sum(m["outcome"] == "timeout" for m in ms),
               "death_step_median": _median([m["death_step"] for m in ms]), "roles": {}}
        for r in ROLES:
            rm = [m["roles"][r] for m in ms]
            row["roles"][r] = {"idle_rate": _mean([x["idle_rate"] for x in rm]),
                               "start_dirs": dict(Counter(x["start_dir"] for x in rm if x["start_dir"])),
                               "first_move_step": _median([x["first_move_step"] for x in rm]),
                               "longest_stall": _median([x["longest_stall"] for x in rm]),
                               "reversals_per_100": _mean([x["reversals_per_100"] for x in rm]),
                               "hazard_jump_rate": _mean([x["hazard_jump_rate"] for x in rm])}
        mm = [m["messages"] for m in ms]
        row["msgs_per_ep"] = round(sum(x["n"] for x in mm) / n, 2)
        row["done"], row["done_supported"] = sum(x["done"] for x in mm), sum(x["done_supported"] for x in mm)
        out[lv] = row
    return out


def _f(x, pct=False):
    if x is None:
        return "–"
    if pct:
        return f"{x:.0%}"
    if isinstance(x, float):
        return f"{x:.1f}".rstrip("0").rstrip(".")
    return str(x)


def _dirs(d: dict) -> str:
    return " ".join(f"{k}{v}" for k, v in sorted(d.items())) or "–"


def report_md(runs: list[dict], ref: dict) -> str:
    L = ["# Behaviour audit", "",
         "Model value / demo value where both exist. Demo reference: successful human demos "
         "(`results/audit/demo_reference.json`). Success intervals are 95 % Wilson intervals: with few episodes "
         "per level they are wide, so a 0/2 vs 1/2 difference is noise.", ""]
    for a in runs:
        eps = a["episodes"]
        n, k = len(eps), sum(m["outcome"] == "success" for m in eps)
        lo, hi = wilson(k, n)
        L += [f"## {a['run']}", "",
              f"ckpt `{a['ckpt']}` · temperature {a['temperature']} · seed {a['seed']} · {n} valid episodes · "
              f"success {k}/{n} (95 % CI {lo:.0%}–{hi:.0%})", ""]
        L += ["| level | n | success (CI) | death/timeout | death step med | role | idle | start dir (demo) | "
              "first move (demo) | longest stall (demo) | rev/100 (demo) | pool jump rate (demo) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lv, row in level_summary(eps).items():
            rr = (ref.get(str(lv)) or {}).get("roles", {})
            for i, r in enumerate(ROLES):
                x, d = row["roles"][r], rr.get(r) or {}
                head = (f"| {lv} | {row['n']} | {row['success']} ({row['ci'][0]:.0%}–{row['ci'][1]:.0%}) | "
                        f"{row['deaths']}/{row['timeouts']} | {_f(row['death_step_median'])} " if i == 0 else
                        "| | | | | ")
                L.append(head + f"| {r} | {_f(x['idle_rate'], True)} / {_f(d.get('idle_rate'), True)} | "
                         f"{_dirs(x['start_dirs'])} ({_f(d.get('start_dir'))}) | {_f(x['first_move_step'])} "
                         f"({_f(d.get('first_move_step'))}) | {_f(x['longest_stall'])} ({_f(d.get('longest_stall'))}) | "
                         f"{_f(x['reversals_per_100'])} ({_f(d.get('reversals_per_100'))}) | "
                         f"{_f(x['hazard_jump_rate'], True)} ({_f(d.get('hazard_jump_rate'), True)}) |")
        msgs = sum(m["messages"]["n"] for m in eps)
        done = sum(m["messages"]["done"] for m in eps)
        sup = sum(m["messages"]["done_supported"] for m in eps)
        errs = Counter()
        for m in eps:
            errs.update(m["errors"] or {})
        lat = [m["latency"] for m in eps if m["latency"]]
        L += ["", f"Messages {msgs} ({msgs / max(n, 1):.1f}/episode); DONE {done}, of which {sup} follow a mechanism "
              f"event. Errors {dict(errs) or 'none'}; mean latency {_f(_mean(lat))} s. "
              f"Positions available in {sum(m['has_pos'] for m in eps)}/{n} episodes.", ""]
        flagged = [m for m in eps if m["flags"]]
        if flagged:
            L += ["### Episodes to read first", ""]
            for m in sorted(flagged, key=lambda m: (-len(m["flags"]), m["level"])):
                L.append(f"- `{m['file']}` (L{m['level']}, {m['outcome']}, {m['n_steps']} steps): "
                         + "; ".join(m["flags"]))
            L.append("")
    if len(runs) > 1:
        L += ["## Run comparison", "",
              "| level | " + " | ".join(Path(a["run"]).name for a in runs) + " |",
              "|---|" + "---|" * len(runs)]
        sums = [level_summary(a["episodes"]) for a in runs]
        for lv in sorted({lv for s in sums for lv in s}):
            cells = []
            for s in sums:
                row = s.get(lv)
                if not row:
                    cells.append("–")
                    continue
                idle = "/".join(_f(row["roles"][r]["idle_rate"], True) for r in ROLES)
                stall = "/".join(_f(row["roles"][r]["longest_stall"]) for r in ROLES)
                cells.append(f"{row['success']}/{row['n']} · idle {idle} · stall {stall} · "
                             f"dir {_dirs(row['roles']['fb']['start_dirs'])}|{_dirs(row['roles']['wg']['start_dirs'])}")
            L.append(f"| {lv} | " + " | ".join(cells) + " |")
        L += ["", "Cells: success/n · idle fb/wg · median longest stall fb/wg · start directions fb|wg.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demos", help="(re)build the demo reference")
    d.add_argument("--levels", type=int, nargs="*")
    d.add_argument("--out", default=str(REF_PATH))
    r = sub.add_parser("report", help="audit one or more eval runs")
    r.add_argument("runs", nargs="+")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "demos":
        ref = build_reference(a.levels)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(ref, indent=1))
        for lv, e in ref.items():
            print(f"L{lv}: {e['success']}/{e['episodes']} successful demos; " + "; ".join(
                f"{r} idle {_f(e['roles'][r]['idle_rate'], True)} start {_f(e['roles'][r]['start_dir'])} "
                f"stall {_f(e['roles'][r]['longest_stall'])} jump {_f(e['roles'][r]['hazard_jump_rate'], True)}"
                for r in ROLES))
        return 0
    ref = load_reference()
    runs = [audit_run((ROOT / p) if not Path(p).is_absolute() else Path(p), ref) for p in a.runs]
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1, default=list))
    (out / "audit.md").write_text(report_md(runs, ref))
    print(f"wrote {out / 'audit.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
