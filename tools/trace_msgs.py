"""Read an eval_sema episode trace: every message with the scene it was sent in, or a per-step timeline.

    python tools/trace_msgs.py results/eval/<run>/items/L05_e00/episodes/L05_00.json            # messages
    python tools/trace_msgs.py <episode.json> --steps 60-80                                      # timeline
    python tools/trace_msgs.py <episode.json> --steps 60-80 --think                              # + reasoning

Per message: sender and receiver positions (game px, coarse cell c,r = px // 128 as used in the message headers),
the mechanism groups that are on, what the sender was shown (task list / new messages), the sender's full
reasoning, and the queue event the message caused at delivery ([t9 enqueued #1]: sent at t, the partner sees it
one step later). Switch-event steps and steps_log t are the same clock as the send step. Episodes recorded without --trace (before 2026-12-07) only have
actions and messages; the scene columns are then empty.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

NAME = {"wg": "WG", "fb": "FB"}
OTHER = {"wg": "fb", "fb": "wg"}


def think_of(text: str | None) -> str:
    """The reasoning between <think> and </think> (the <msg> stays in: it is part of the reasoning)."""
    if not text:
        return ""
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    return (m.group(1) if m else text.split("<|action_start|>")[0]).strip()


def keys_of(action: str | None) -> str:
    """'<|action_start|>0 0 0 ; W D ; ... <|action_end|>' -> 'WD WD . . A A' (one token per 33 ms slot)."""
    m = re.search(r"<\|action_start\|>(.*?)<\|action_end\|>", action or "")
    if not m:
        return "?"
    slots = [s.strip() for s in m.group(1).split(";")][1:7]
    return " ".join(s.replace(" ", "") or "." for s in slots)


def pos_str(pos: dict | None, role: str) -> str:
    p = (pos or {}).get(role)
    if not p:
        return f"{NAME[role]} ?"
    dead = "" if p.get("alive") in (True, None) else " DEAD"
    return f"{NAME[role]} ({p['x']:.0f},{p['y']:.0f}) cell {p['cell'][0]},{p['cell'][1]}{dead}"


def groups_str(mech: dict | None) -> str:
    g = (mech or {}).get("groups")
    if not g:
        return "groups ?"
    return "groups on: " + (",".join(str(k) for k, v in sorted(g.items(), key=lambda kv: str(kv[0])) if v) or "none")


def queue_events(ep: dict) -> dict[tuple[int, str], list[dict]]:
    """Queue-log entries keyed by the step the message was SENT. queue_log's t is the delivery step (sent + DELAY),
    so each entry is matched to the first unmatched step at or before it with the same sender and text."""
    sent = [(s["t"], r, s[r]["msg"]) for s in ep["steps_log"] for r in ("wg", "fb") if (s.get(r) or {}).get("msg")]
    used: set[int] = set()
    out: dict[tuple[int, str], list[dict]] = {}
    for e in ep.get("queue_log") or []:
        for i in range(len(sent) - 1, -1, -1):
            t, r, m = sent[i]
            if i not in used and r == e.get("from") and t <= e["t"] and e.get("msg", "").startswith(m[:40]):
                used.add(i)
                out.setdefault((t, r), []).append(e)
                break
    return out


def messages(ep: dict, think: bool = True) -> str:
    qe = queue_events(ep)
    lines = [f"L{ep['level']:02d} episode {ep.get('episode')}: {ep['outcome']} after {ep['steps']} steps, "
             f"{ep.get('n_messages')} messages {ep.get('messages')}"]
    sw = [e for e in (ep.get("skills") or {}).get("switch_events") or [] if e.get("step") is not None]
    if sw:
        lines.append("switch events: " + ", ".join(f"t{e['step']} {e['id']}" + (f" by {NAME.get(e['by'], e['by'])}"
                                                                              if e.get("by") else "") for e in sw))
    for s in ep["steps_log"]:
        for role in ("wg", "fb"):
            r = s.get(role) or {}
            if not r.get("msg"):
                continue
            ev = "; ".join(f"t{e['t']} {e['event']}" + (f" #{e['n']}" if e.get("n") else "")
                           for e in qe.get((s["t"], role), []))
            lines += ["", f"t={s['t']:<4d}{NAME[role]}: {r['msg']}" + (f"   [{ev}]" if ev else "")]
            if "pos" in s:
                lines.append(f"      {pos_str(s['pos'], role)} | {pos_str(s['pos'], OTHER[role])} | {groups_str(s.get('mech'))}")
                lines.append(f"      keys {NAME[role]}: {keys_of(r.get('action'))}")
            if r.get("extra"):
                lines.append("      shown: " + r["extra"].replace("\n", " / "))
            if think and r.get("text"):
                lines.append("      think: " + think_of(r["text"]).replace("\n", "\n             "))
    return "\n".join(lines)


def timeline(ep: dict, a: int, b: int, think: bool = False) -> str:
    lines = [f"{'t':>4}  {'WG':<26}{'FB':<26}{'groups':<16}{'WG keys':<20}{'FB keys':<20}msg"]
    for s in ep["steps_log"][a:b + 1]:
        msg = "  ".join(f"{NAME[r]}: {s[r]['msg']}" for r in ("wg", "fb") if (s.get(r) or {}).get("msg"))
        lines.append(f"{s['t']:>4}  {pos_str(s.get('pos'), 'wg')[3:]:<26}{pos_str(s.get('pos'), 'fb')[3:]:<26}"
                     f"{groups_str(s.get('mech'))[11:]:<16}{keys_of(s['wg']['action']):<20}"
                     f"{keys_of(s['fb']['action']):<20}{msg}")
        if think:
            for r in ("wg", "fb"):
                t = think_of((s.get(r) or {}).get("text"))
                if t:
                    lines.append(f"        {NAME[r]} think: " + t.replace("\n", " ")[:400])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--steps", help="A-B: per-step timeline instead of the message list")
    ap.add_argument("--think", action="store_true", help="timeline: add each step's reasoning")
    ap.add_argument("--no-think", action="store_true", help="messages: leave the reasoning out")
    a = ap.parse_args(argv)
    ep = json.loads(a.episode.read_text())
    if a.steps:
        lo, _, hi = a.steps.partition("-")
        print(timeline(ep, int(lo), int(hi or lo), a.think))
    else:
        print(messages(ep, not a.no_think))
    return 0


if __name__ == "__main__":
    sys.exit(main())
