"""Check Stage 1 data against the game itself, not against what the generator says about it.

    python tools/check_stage1_data.py results/sft/v3_stage1 --replay 12 --pages 2 --out check.json

From the files alone: the aim of every CoT against its action; no `go:?`; every message that is said is one the grammar can write; words that
must not be said; what the operator of a hidden gate is told, and when; twins; the two episodes of a pair (theta = A and B).
With `--replay N`: N kept episodes, those with REPORTs first, are played again with the recorded actions, and at every REPORT the state is
read off the gate's own body, and the sender's picture is drawn with and without the gate. The operator's picture is drawn with and
without it all along: it must not change by a single pixel.
Exit code 1 if anything that must hold does not. The rest is described only.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import conflict_scenarios as cs  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402

CELL = 128
OTHER = {"fb": "wg", "wg": "fb"}
LEFT, RIGHT = {1, 3, 6, 8}, {2, 4, 7, 9}                   # CCG-10 actions that press only this side
COT = re.compile(r"^(fb|wg)@(\d),(\d)(?: haz:\S+)? aim:([a-z0-9_]+)@(\d),(\d)$")
# A gate that is drawn half transparent on the rock is there or not there; no text may call that open, or name it at all.
DRAWN = re.compile(r"transparen|translucen|faded|faint|ghost|see-through|behind the rock|inside the rock|buried|half", re.I)
# The operator often acts first and hears the report later: no text may say that a report was the reason.
BECAUSE = re.compile(r"\b(because|since|due to|thanks to|as you (said|told)|you (said|told|reported)|after your (report|message)|heard)\b", re.I)
SIGHT_PX, SIGHT_LEVELS = 20, 24                            # a gate is visible if at least so many pixels change by so much without it

# Every capture below draws the present moment again; no time passes between them.
OPPOSITE = "report_picture_opposite"                       # written here again: this script shares no rule with the generator
JS = r"""async ([groups, quality]) => {
  const g = window.__fbwg_game || window.Phaser.GAMES[0], s = g.state.getCurrentState();
  const gates = s.objects.filter(o => o && o.options && o.signal == null && o.options.properties
                                 && groups.indexOf(parseInt(o.options.properties.group, 10)) >= 0);
  const shoot = async () => (await window.__semaRec.captureDual({quality: quality, mode: 'bitmap', occlude: true, split: true})).frames;
  const parts = new Set(), add = v => { if (v && typeof v === 'object' && typeof v.visible === 'boolean' && v.worldTransform && v.parent) parts.add(v); };
  gates.forEach(o => { Object.keys(o).forEach(k => { if (k !== 'parent') add(o[k]); }); (o.lights || []).forEach(add); });
  const was = [...parts].map(v => [v, v.visible]), a = await shoot(), again = await shoot();
  was.forEach(w => { w[0].visible = false; });
  let b; try { b = await shoot(); } finally { was.forEach(w => { w[0].visible = w[1]; }); }
  return {with: a, again: again, without: b, gates: gates.map(o => ({
    group: parseInt(o.options.properties.group, 10), type: o.options.type, state: +o.state, running: !!o.running,
    home: [o.options.x, o.options.y], at: o.sprite ? [o.sprite.x, o.sprite.y] : null,
    turned: o.sprite ? (o.sprite.rotation || 0) * 180 / Math.PI - (o.options.rotation || 0) * 180 / Math.PI : null, blows: o.windEffect ? !!o.windEffect.visible : null}))};
}"""


def read(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def picture(b64: str):
    import base64

    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.int16)


def changed(a: str, b: str) -> int:
    return 0 if a == b else int((abs(picture(a) - picture(b)).max(axis=2) >= SIGHT_LEVELS).sum())


def hidden_groups(conflict: dict[str, Any], role: str) -> set[int]:
    return {int(g) for part in ((conflict.get("hidden") or {}).get(role) or {}).values() for g in part}


def named_groups(level: int, head: dict[str, Any]) -> set[int]:
    """The groups whose gates a header can mean: right color and kind, in the cell it names or one next to it."""
    return {int(d["group"]) for d in se.load_sidecar(level)["devices"]
            if d.get("role") != "trigger" and d.get("group") is not None and d["type"] == head["obj"] and se.group_color(d["group"]) == head["color"]
            and max(abs(int(d["x"] // CELL) - head["cell"][0]), abs(int(d["y"] // CELL) - head["cell"][1])) <= 1}


class Checks:
    def __init__(self) -> None:
        self.n: Counter = Counter()
        self.bad: dict[str, list[Any]] = defaultdict(list)

    def __call__(self, name: str, ok: bool, what: Any = None) -> None:
        self.n[name] += 1
        if not ok:
            self.bad[name].append(what)

    def table(self) -> dict[str, Any]:
        return {k: {"checked": self.n[k], "wrong": len(self.bad[k]), "examples": self.bad[k][:5]} for k in self.n}


def check_rows(rows: list[dict[str, Any]], ck: Checks) -> dict[str, Any]:
    kinds, notes, goals, reports = Counter(), defaultdict(Counter), Counter(), []
    for r in rows:
        cs.assert_not_holdout(int(r["level"]), allow_holdout=False)
        a, m = int(r["ccg10_id"]), COT.match(r["cot"])
        ck("no go:?", "go:?" not in r["cot"], r["id"])
        ck("CoT is one well formed line", bool(m), (r["id"], r["cot"]))
        if m:
            c, ac = int(m[2]), int(m[5])
            goals[m[4]] += 1
            ck("aim is not on the other side than the action", not (a in LEFT and ac > c or a in RIGHT and ac < c), (r["id"], r["cot"], a))
            ck("name of the aim has the side of the action",
               not (m[4].endswith("_l") and a in RIGHT or m[4].endswith("_r") and a in LEFT), (r["id"], r["cot"], a))
            ck("CoT speaks of its own character", m[1] == r["role"], r["id"])
        said, conflict, role = [x for x in (r.get("msg"), r.get("unlabelled_msg")) if x], r["conflict"], r["role"]
        for text in said:
            head = sf.parse_header(text)
            ck("message has a header", bool(head), (r["id"], text))
            if not head:
                continue
            if text == r.get("msg"):
                kinds[head["type"]] += 1
            note = text.partition(":")[2].strip()
            ck("a message that is no label has no note", text == r.get("msg") or not note, (r["id"], text))
            notes[head["type"]][note] += 1
            ck("no text speaks of how a gate is drawn", not DRAWN.search(text), (r["id"], text))
            ck("no text gives a report as the reason", not BECAUSE.search(note), (r["id"], text))
            if head.get("cell"):
                can = named_groups(int(r["level"]), head)
                ahead = head["type"] == "HOLD" and conflict["mechanism"] in ("mech1", "both")      # strict_v3: this one needs no gate in sight
                ck("nobody speaks of a gate hidden from it", ahead or not can or not can <= hidden_groups(conflict, role), (r["id"], text))
            if head["type"] == "REPORT":
                reports.append({"episode": r["episode"], "t": r["t"], "role": role, "level": r["level"], "msg": text, "label": text == r.get("msg"),
                                "conflict": conflict, "twin": r.get("twin_id")})
        ck("no CoT speaks of how a gate is drawn", not DRAWN.search(r["cot"]), (r["id"], r["cot"]))
    return {"messages": dict(kinds), "aims": dict(goals.most_common()), "notes": {k: dict(v.most_common()) for k, v in notes.items()}, "reports": reports}


def check_queue_text(rows: list[dict[str, Any]], ck: Checks) -> None:
    """What stands in a character's text about reports was said by the partner before, word for word."""
    by: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["episode"], r["role"])][int(r["t"])] = r
    for (ep, role), mine in by.items():
        other = by.get((ep, OTHER[role]), {})
        told: list[tuple[int, str]] = []
        for t in sorted(other):
            text = other[t].get("msg") or other[t].get("unlabelled_msg") or ""
            if text.startswith("REPORT "):
                told.append((t, sf.parse_header(text)["header"][len("REPORT "):]))
        for t, r in sorted(mine.items()):
            for line in (r["current"]["extra"] or "").splitlines():
                m = re.search(r"(?:REPORT |ago: )(\S+ \S+ @\d+,\d+ (?:open|closed))", line)
                if m:
                    ck("a report in the text was said before", any(at < t and h == m[1] for at, h in told), (r["id"], line, told[-3:]))
            heard = [h for at, h in told if at < t]
            hid = hidden_groups(r["conflict"], role)
            if hid and not heard:
                ck("no open or closed in the operator's text before a report", not re.search(r"@\d+,\d+ (open|closed)\b", r["current"]["extra"] or ""),
                   (r["id"], r["current"]["extra"]))


def check_twins(folder: Path, rows: list[dict[str, Any]], ck: Checks) -> dict[str, Any]:
    out, kinds = Counter(), Counter()
    by: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["twin_id"]][r["twin_branch"]].append(r)
    for m in read(folder / "twins_manifest.jsonl"):
        branches, sender = by[m["twin_id"]], m["sender"]
        kinds[(sf.parse_header(m["msg_a"]) or {"type": "?"})["type"]] += 1
        ck("a twin has both branches", len(branches) == 2, (m["twin_id"], sorted(branches)))
        if len(branches) != 2:
            continue
        a, b = (sorted(x, key=lambda r: (r["t"], r["role"])) for _, x in sorted(branches.items()))      # deliver, drop
        mine = [[r for r in x if r["role"] == OTHER[sender]] for x in (a, b)]
        ck("the branches differ in the receiver's action", any(p["ccg10_id"] != q["ccg10_id"] for p, q in zip(*mine)), m["twin_id"])
        head = (sf.parse_header(m["msg_a"]) or {}).get("header", "?")
        seen = [any(head.partition(" ")[2] in (r["current"]["extra"] or "") for r in x) for x in mine]
        ck("only one branch hears the message", seen[0], (m["twin_id"], m["msg_a"], seen))
        first = [x[0] for x in mine if x]
        pics = [[(ROOT / r["current"][k]).read_bytes() for k in ("global_image", "ego_image")] for r in first]
        ck("the receiver starts from the same pictures", pics[0] == pics[1], m["twin_id"])
        ck("the receiver starts at the same step", first[0]["t"] == first[1]["t"], m["twin_id"])
        out["pairs"] += 1
    return {**out, "kinds": dict(kinds)}


def check_pairs(log: list[dict[str, Any]], rows: list[dict[str, Any]], ck: Checks) -> dict[str, Any]:
    """Two kept episodes that differ in theta alone: until the operator was told something, or was somewhere else, it was shown the same."""
    import numpy as np
    from PIL import Image

    by: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in log:
        if r.get("pair") and r["kept"]:
            by[r["pair"]][r["conflict"]["theta"]] = r
    steps: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        steps[(r["episode"], r["role"])][int(r["t"])] = r
    shown, worst = [], 0.0
    for name, two in by.items():
        if len(two) != 2:
            continue
        who = next((x for x in ("fb", "wg") if hidden_groups(two["A"]["conflict"], x)), None)
        if who is None:
            continue
        a, b = (steps[(two[k]["episode"], who)] for k in "AB")
        same = 0
        for t in range(min(len(a), len(b))):
            if a[t]["current"]["extra"] != b[t]["current"]["extra"] or t and a[t - 1]["exec_ccg10_id"] != b[t - 1]["exec_ccg10_id"]:
                break
            same = t + 1
            if t % 10 == 0:
                for k in ("global_image", "ego_image"):
                    p, q = (np.asarray(Image.open(ROOT / x[t]["current"][k]).convert("RGB"), dtype=np.int16) for x in (a, b))
                    d = float((abs(p - q).max(axis=2) >= 60).mean())
                    worst = max(worst, d)
        shown.append({"pair": name, "operator": who, "steps_with_the_same_text_and_actions": same, "length": [len(a), len(b)]})
    return {"pairs": shown, "largest_share_of_changed_pixels_while_the_same": round(worst, 5)}


def replay(job: dict[str, Any], env: Any, ck: Checks, every: int, save: Path | None) -> dict[str, Any]:
    import base64

    log, own = job["log"], job["rows"]
    level, conflict = int(log["level"]), log["conflict"]
    last = max(t for t, _ in own)
    target = conflict.get("target_groups") or []
    operator = next((r for r in ("fb", "wg") if hidden_groups(conflict, r) & set(target)), None)
    out = {"episode": log["episode"], "level": level, "mechanism": conflict["mechanism"], "theta": conflict.get("theta"), "reports": [], "not_judged": 0, "cells": [0, 0],
           "operator_pictures": 0, "gate_in_operators_picture_if_not_hidden": 0}
    cells: dict[str, list[tuple[int, int]]] = {"fb": [], "wg": []}
    for t in range(last + 1):
        rec = env.get_step_record()
        now = {r: own[(t, r)] for r in ("fb", "wg")}
        for r in ("fb", "wg"):
            ch = rec["mechanisms"]["chars"][r]
            cells[r].append((min(9, max(0, int(ch["x"] // CELL))), min(7, max(0, int(ch["y"] // CELL)))))
            m = COT.match(now[r]["cot"])
            ck("CoT names the cell the character is in", (int(m[2]), int(m[3])) == cells[r][-1], (now[r]["id"], now[r]["cot"], ch["x"], ch["y"]))
            text = now[r].get("msg") or now[r].get("unlabelled_msg") or ""
            if text.startswith("REPORT "):
                head = sf.parse_header(text)
                can = named_groups(level, head)
                shot = env._call(JS, [sorted(can), 0.95])
                cx, cy = ((k + 0.5) * CELL for k in head["cell"])
                gate = min(shot["gates"], key=lambda g: math.dist(g["home"], (cx, cy)))
                px = {v: changed(shot["with"][f"{v}_{r}"], shot["without"][f"{v}_{r}"]) for v in ("ego", "global")}
                away = math.dist(gate["at"], gate["home"]) if gate["at"] else None
                row = {"t": t, "role": r, "msg": text, "label": bool(now[r].get("msg")), "state": gate["state"], "running": gate["running"],
                       "type": gate["type"], "px_from_its_place_on_the_map": round(away, 1) if away is not None else None, "pixels": px}
                dev = min((d for d in se.load_sidecar(level)["devices"] if d.get("group") == gate["group"] and d["type"] == gate["type"]),
                          key=lambda d: math.dist((d["x"], d["y"]), gate["home"]))
                way = math.hypot(dev.get("open_dx") or 0, dev.get("open_dy") or 0)
                # The state is that of the switch; the gate itself takes some steps to get there. Measured at its picture, not at its joint.
                share = (float(gate["blows"]) if gate["blows"] is not None else away / way if way and away is not None
                         else abs((gate["turned"] + 180) % 360 - 180) / abs(dev["open_dtheta"]) if dev.get("open_dtheta") and gate["turned"] is not None else None)
                if share is None:
                    out["not_judged"] += 1
                else:
                    row["share_of_its_way"] = round(share, 2)
                    gone = share if head["open"] else 1 - share
                    why = now[r].get("unlabelled_reason")
                    if abs(gone - 0.5) > 0.06 and why in (None, OPPOSITE):
                        ck("a report is a label where the gate looks like it, and none where it looks the opposite", (why == OPPOSITE) == (gone < 0.5),
                           (now[r]["id"], row, why))
                row["group"] = gate["group"]
                out["reports"].append(row)
                ck("a report says how the gate is", bool(gate["state"]) == head["open"], (now[r]["id"], row))
                ck("the sender's picture shows the gate", max(px.values()) >= SIGHT_PX, (now[r]["id"], row))
                if save and len(list(save.glob("*.jpg"))) < 120:
                    for v in ("ego", "global"):
                        (save / f"{log['episode']}_t{t:04d}_{r}_{'open' if head['open'] else 'closed'}_{v}.jpg").write_bytes(
                            base64.b64decode(shot["with"][f"{v}_{r}"]))
        if operator and t % every == 0:
            shot = env._call(JS, [sorted(hidden_groups(conflict, operator)), 0.95])
            ck("drawing twice gives the same picture", all(shot["with"][k] == shot["again"][k] for k in shot["with"]), (log["episode"], t))
            ck("the operator's picture does not show the hidden gate",
               all(shot["with"][f"{v}_{operator}"] == shot["without"][f"{v}_{operator}"] for v in ("ego", "global")), (log["episode"], t))
            out["operator_pictures"] += 1
            partner = OTHER[operator]
            out["gate_in_operators_picture_if_not_hidden"] += any(
                shot["with"][f"{v}_{partner}"] != shot["without"][f"{v}_{partner}"] for v in ("ego", "global"))
        env.step(*(int(now[r]["exec_ccg10_id"]) for r in ("fb", "wg")))
    out["ended"] = env.get_step_record()["mechanisms"]["terminal"]
    ck("played again the episode ends as before", out["ended"] == (log["outcome"] if log["outcome"] != "timeout" else None), (log["episode"], out["ended"]))
    # Described: did the character really get into the cell of its aim next?
    for r in ("fb", "wg"):
        for t in range(last):
            m = COT.match(own[(t, r)]["cot"])
            nxt = next((c for c in cells[r][t + 1:] if c != cells[r][t]), None)
            if nxt and (int(m[5]), int(m[6])) != cells[r][t]:
                out["cells"][1] += 1
                out["cells"][0] += nxt == (int(m[5]), int(m[6]))
    return out


def job_env(pool: Any, page: int, log: dict[str, Any], run: dict[str, Any], levels: list[int]):
    """The episode's own start: the scenario and the unrounded offsets are drawn again, and have to be those in its line of the log."""
    import batch_rollout as br
    import gen_teacher_data as gtd

    n, c = int(log["episode"].rsplit("_", 1)[1]), log["conflict"]
    lap, at = divmod(n, len(levels))
    first = (lap - lap % 2) * len(levels) + at
    cfg = gtd.DataGenConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in run.items() if k in gtd.DataGenConfig.__dataclass_fields__})
    for key, kw in ((f"{run['seed']}/{first}", {"theta": "AB"[lap % 2]}), (f"{run['seed']}/{n}/mech1", {"mechanism": "mech1"})):
        rng = random.Random(key)
        conflict = gtd.sample_conflict_config(log["level"], cfg, rng, **kw)
        dx = tuple(rng.uniform(-cfg.jitter_px, cfg.jitter_px) for _ in range(2))
        if [round(x, 2) for x in dx] == log["jitter_px"] and gtd.conflict_meta(conflict) == c:
            return pool.open(page, log["level"], br.level_seed(log["level"]), conflict=conflict, jitter_px=dx, look=log.get("look"))
    raise SystemExit(f"{log['episode']}: its start cannot be drawn again from run.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--replay", type=int, default=0, help="episodes to play again")
    ap.add_argument("--every", type=int, default=5, help="look at the operator's picture every so many steps")
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--save", type=Path, help="write the pictures of the senders of REPORTs here")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    main_rows, twin_rows = read(a.folder / "stage1_main.jsonl"), read(a.folder / "stage1_twins.jsonl")
    if not main_rows:
        raise SystemExit(f"{a.folder} has no stage1_main.jsonl: has the run ended?")
    log = read(a.folder / "episodes.jsonl")
    ck = Checks()
    stats = check_rows(main_rows + twin_rows, ck)
    reports = stats.pop("reports")
    check_queue_text(main_rows, ck)
    res: dict[str, Any] = {"rows": len(main_rows), "twin_rows": len(twin_rows), "marked_not_for_training": all(r.get("not_for_training") for r in main_rows + twin_rows),
                           **stats, "twins": check_twins(a.folder, twin_rows, ck), "theta_pairs": check_pairs(log, main_rows, ck)}
    order: dict[str, Counter] = defaultdict(Counter)
    for d in (r["decision"] for r in log if r["kept"]):
        if d:
            at, told = d["operated_at"], d["told_at"]
            order[d["theta"]]["never operated" if at is None else "operated before any report" if told is None or told > at else "operated after a report"] += 1
    res["operator_and_reports"] = {k: dict(v) for k, v in sorted(order.items())}

    if a.replay:
        import live_env

        said = Counter(r["episode"] for r in reports if not r["twin"])
        by: dict[str, dict] = defaultdict(dict)
        for r in main_rows:
            by[r["episode"]][(int(r["t"]), r["role"])] = r
        kept = sorted((r for r in log if r["kept"]), key=lambda r: (said[r["episode"]] == 0, r["n_steps"]))
        turns: dict[int, list] = defaultdict(list)
        for r in kept:
            turns[r["level"]].append(r)
        todo: list[dict] = []
        while len(todo) < a.replay and any(turns.values()):
            todo += [v.pop(0) for v in turns.values() if v]
        run = json.loads((a.folder / "run.json").read_text(encoding="utf-8"))
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
        res["replayed"] = []
        chosen = {r["episode"]: r for r in todo[:a.replay]}
        with live_env.LivePool(a.pages) as pool:
            pool.run(iter(chosen),
                     lambda i, ep: replay({"log": chosen[ep], "rows": by[ep]}, job_env(pool, i, chosen[ep], run, run["levels"]), ck, a.every, a.save),
                     lambda _ep, out: bool(res["replayed"].append(out)))
        got = {r["episode"] for r in res["replayed"]}
        for ep in chosen:
            ck("the episode could be played again", ep in got, ep)
        # Described: how many REPORTs were said while the gate was still on its way, by level and group.
        on_way: dict[str, Counter] = defaultdict(Counter)
        for r in res["replayed"]:
            for x in r["reports"]:
                if "share_of_its_way" in x:
                    gone = x["share_of_its_way"] if x["state"] else 1 - x["share_of_its_way"]
                    on_way[f"L{r['level']} {x['msg'].split()[1]}"]["there" if gone > 0.8 else "over half way" if gone >= 0.5 else "looks the opposite"] += 1
        res["reports_not_judged"] = sum(r["not_judged"] for r in res["replayed"])
        res["gate_when_reported"] = {k: dict(v) for k, v in sorted(on_way.items())}
        hit, n = (sum(r["cells"][k] for r in res["replayed"]) for k in (0, 1))
        res["next_cell_was_the_aim"] = round(hit / n, 4) if n else None
    res["checks"] = ck.table()
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{'ok ' if not v['wrong'] else 'BAD'} {k}: {v['checked'] - v['wrong']}/{v['checked']}" + (f"  e.g. {v['examples'][0]}" if v["wrong"] else ""))
    return int(any(v["wrong"] for v in res["checks"].values()))


if __name__ == "__main__":
    sys.exit(main())
