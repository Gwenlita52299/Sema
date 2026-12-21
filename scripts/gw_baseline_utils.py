"""Helpers for the SEMA GameWorld zero-shot baseline (stdlib only, so they run before the venv exists).

  python3 scripts/gw_baseline_utils.py find-weights [--pattern 0.8B-S3]
  python3 scripts/gw_baseline_utils.py action-end-id MODEL_DIR
  python3 scripts/gw_baseline_utils.py selftest http://127.0.0.1:8088
  python3 scripts/gw_baseline_utils.py summarize RESULTS_DIR OUT_DIR
  python3 scripts/gw_baseline_utils.py analyze OUT_MD RESULTS_DIR [RESULTS_DIR ...]
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zlib
import struct
from pathlib import Path

HOME = Path.home()


def _valid_ckpt(d: Path) -> bool:
    if not (d / "config.json").is_file() or not (d / "tokenizer.json").is_file():
        return False
    return any(d.glob("*.safetensors"))


def find_weights(pattern: str = "0.8B-S3") -> list[Path]:
    """Look for a local GameScaling checkpoint directory matching e.g. 0.8B-S3."""
    norm = re.compile(re.escape(pattern).replace(r"\-", "[-_ ]?").replace(r"\.", r"[._p]?"), re.I)
    hits: list[Path] = []

    # 1) Hugging Face cache (default + HF_HOME)
    for root in {HOME / ".cache/huggingface/hub", Path(os.environ.get("HF_HOME", HOME / ".cache/huggingface")) / "hub"}:
        for repo in root.glob("models--*GameScaling*"):
            if norm.search(repo.name):
                hits += [s for s in (repo / "snapshots").glob("*") if _valid_ckpt(s)]

    # 2) Spotlight: config.json files whose path mentions the pattern
    try:
        out = subprocess.run(["mdfind", "-name", "config.json"], capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            p = Path(line).parent
            if norm.search(str(p)) and _valid_ckpt(p):
                hits.append(p)
    except Exception:
        pass

    # 3) Bounded filesystem walk of likely roots
    roots = [HOME / n for n in ("Documents", "Downloads", "Desktop", "models", "Models", "papers", "ODD",
                                "STREAM", "probe_v3_local", ".cache", "ComfyUI")]
    skip = {"node_modules", ".git", "Library", ".Trash", "site-packages", ".venv"}
    for root in roots:
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip]
            if len(Path(dirpath).parts) - base_depth >= 7:
                dirnames[:] = []
            if "config.json" in filenames and norm.search(dirpath) and _valid_ckpt(Path(dirpath)):
                hits.append(Path(dirpath))

    seen, uniq = set(), []
    for h in hits:
        r = h.resolve()
        if r not in seen:
            seen.add(r)
            uniq.append(h)
    return uniq


def action_end_id(model_dir: str) -> int | None:
    """Id of <|action_end|> if it is a single token (added token or plain vocab entry), else None."""
    tok = json.loads((Path(model_dir) / "tokenizer.json").read_text())
    ids = [t["id"] for t in tok.get("added_tokens", []) if t["content"] == "<|action_end|>"]
    if ids:
        return ids[0]
    vocab = (tok.get("model") or {}).get("vocab") or {}
    return vocab.get("<|action_end|>") if isinstance(vocab, dict) else None


def _tiny_png(w: int = 64, h: int = 36) -> bytes:
    raw = b"".join(b"\x00" + bytes([30, 80, 30]) * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def selftest(base: str, action_end: int | None) -> int:
    """Send one request shaped like the official connector's (think prefill, stops, special tokens kept)."""
    url = base.rstrip("/") + "/v1/chat/completions"
    img = "data:image/png;base64," + base64.b64encode(_tiny_png()).decode()
    payload = {
        "model": "/model",
        "messages": [
            {"role": "system", "content": "You are playing a 2D platformer. Output a plain string: "
                                          "<|action_start|>X Y Z ; k1 k2 ; k3 ; k4 ; k5 ; k6<|action_end|>"},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                         {"type": "image_url", "image_url": {"url": img}}]},
            {"role": "assistant", "content": "<think>"},
        ],
        "temperature": 1.0, "max_tokens": 512, "include_stop_str_in_output": True,
        "stop": ["<|action_end|>"], "skip_special_tokens": False,
        "continue_final_message": True, "add_generation_prompt": False,
    }
    if action_end is not None:
        payload["stop_token_ids"] = [action_end]
    t0 = time.time()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read())
    text = resp["choices"][0]["message"]["content"]
    print(f"[selftest] {time.time()-t0:.1f}s finish={resp['choices'][0]['finish_reason']} usage={resp.get('usage')}")
    print("[selftest] output:", text[-400:].replace("\n", "\\n"))
    ok = "<|action_start|>" in text or "</think>" in text
    print("[selftest]", "OK" if ok else "WARN: no action window / think close in output")
    return 0


def summarize(results_dir: str, out_dir: str) -> int:
    res, out = Path(results_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_files = sorted(res.rglob("summary.json"))
    suite_summary = next((p for p in summary_files if "agent_" not in str(p)), None)
    rows = []
    for csv_path in res.rglob("*.csv"):
        with csv_path.open() as fh:
            for row in csv.DictReader(fh):
                if "final_status" in row:
                    rows.append(row)
    per_run = []
    for row in rows:
        detail = {}
        run_dir = Path(row.get("run_dir") or "")
        ev = run_dir / "agent_0" / "evaluation" / "summary.json"
        if ev.is_file():
            try:
                detail = json.loads(ev.read_text())
            except Exception:
                pass
        per_run.append({**{k: row.get(k) for k in ("task_id", "model_spec", "repeat_index", "final_status",
                                                     "final_score", "progress", "step", "max_steps", "duration_sec")},
                        "evaluation": detail})
    data = {"results_dir": str(res), "suite_summary": json.loads(suite_summary.read_text()) if suite_summary else None,
            "runs": per_run}
    (out / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))

    lines = ["# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl", "",
             f"Raw results: `{res}`", "",
             "| task | status | score | progress | steps | duration (s) |", "|---|---|---|---|---|---|"]
    for r in sorted(per_run, key=lambda x: (x["task_id"] or "", x["repeat_index"] or "")):
        lines.append(f"| {r['task_id']} | {r['final_status']} | {r['final_score']} | {r['progress']} | "
                     f"{r['step']}/{r['max_steps']} | {r['duration_sec']} |")
    if data["suite_summary"]:
        lines += ["", "## Suite summary", "", "```json", json.dumps(data["suite_summary"], indent=2), "```"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    n_err = sum(1 for r in per_run if r["final_status"] == "error")
    if per_run and n_err == len(per_run):
        print(f"!! all {n_err} runs errored -- see runs/*/stderr.log")
        return 7
    return 0


ROLE_KEYS = {"agent_0": ("Watergirl", {"w", "a", "s", "d"}), "agent_1": ("Fireboy", {"ArrowUp", "ArrowLeft", "ArrowRight", "ArrowDown"})}


def _role_stats(run: Path, agent: str) -> dict:
    name, own = ROLE_KEYS[agent]
    partner = ROLE_KEYS["agent_1" if agent == "agent_0" else "agent_0"][1]
    st = {"role": name, "steps": 0, "presses": 0, "own": 0, "partner": 0, "junk": 0, "slots": 0, "empty": 0, "think": 0}
    path = run / agent / "interactions.jsonl"
    if not path.is_file():
        return st
    for line in path.open():
        r = json.loads(line)
        st["steps"] += 1
        out = r.get("output") or {}
        try:
            raw = json.loads(out.get("raw_response") or "{}")["choices"][0]["message"]["content"]
        except Exception:
            raw = ""
        m = re.search(r"^(.*?)</think>", raw, re.S)
        if m and m.group(1).strip():
            st["think"] += 1
        for slot in (out.get("executed_action") or {}).get("slots") or []:
            st["slots"] += 1
            keys = [k for k in slot if not str(k).startswith("MOUSE")]
            if not keys:
                st["empty"] += 1
            for k in keys:
                st["presses"] += 1
                st["own" if k in own else "partner" if k in partner else "junk"] += 1
    return st


def _episode_stats(run: Path) -> dict:
    ev = {}
    p = run / "agent_0" / "evaluation" / "summary.json"
    if p.is_file():
        ev = json.loads(p.read_text())
    peak = {"fireboy": 0, "watergirl": 0}
    dist = {"fireboy": [], "watergirl": []}
    deaths = {"fireboy": 0, "watergirl": 0}
    path = run / "agent_0" / "interactions.jsonl"
    if path.is_file():
        for line in path.open():
            gs = json.loads(line).get("game_state") or {}
            m = gs.get("metrics") or {}
            for c in peak:
                peak[c] = max(peak[c], m.get(f"{c}_diamonds_collected") or 0)
                if m.get(f"{c}_distance_to_goal") is not None:
                    dist[c].append(m[f"{c}_distance_to_goal"])
            for e in (gs.get("game_state") or {}).get("entities", []):
                if e.get("type") in deaths and not (e.get("props") or {}).get("alive", True):
                    deaths[e["type"]] += 1
    met = ev.get("metrics") or {}
    return {"status": ev.get("task_status"), "progress": ev.get("progress"), "score": met.get("score_run_best"),
            "target": met.get("task_target_score"), "peak": peak, "deaths": deaths,
            "moved": {c: (round(max(d) - min(d)) if d else None) for c, d in dist.items()},
            "best_gain": {c: (round(d[0] - min(d)) if d else None) for c, d in dist.items()}}


def analyze(out_md: str, result_dirs: list[str]) -> int:
    rows = []
    for rd in result_dirs:
        for run in sorted(Path(rd).rglob("run_*")):
            if not (run / "agent_0" / "interactions.jsonl").is_file():
                continue
            task = re.search(r"_(12_\d\d)_", run.name)
            ep = _episode_stats(run)
            rows.append({"task": task.group(1) if task else run.name, "run": str(run), **ep,
                         "agents": {a: _role_stats(run, a) for a in ROLE_KEYS}})
    rows.sort(key=lambda r: r["task"])
    L = ["| task | status | progress | score | peak FB / WG | deaths FB / WG | door-distance gain FB / WG |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['task']} | {r['status']} | {r['progress']} | {r['score']} / {r['target']} | "
                 f"{r['peak']['fireboy']} / {r['peak']['watergirl']} | {r['deaths']['fireboy']} / {r['deaths']['watergirl']} | "
                 f"{r['best_gain']['fireboy']} / {r['best_gain']['watergirl']} |")
    L += ["", "Per role (executed keys: own = moves own character, partner = moves the other one, junk = neither):", "",
          "| task | role | presses | own | partner | junk | empty slots | think |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for a, s in r["agents"].items():
            L.append(f"| {r['task']} | {s['role']} | {s['presses']} | {s['own']} | {s['partner']} | {s['junk']} | "
                     f"{s['empty']}/{s['slots']} | {s['think']} |")
    tot = {}
    for a in ROLE_KEYS:
        agg = {k: sum(r["agents"][a][k] for r in rows) for k in ("presses", "own", "partner", "junk", "empty", "slots", "think")}
        tot[ROLE_KEYS[a][0]] = agg
    inert = sum(1 for r in rows if (r["best_gain"]["fireboy"] or 0) < 1)
    L += ["", f"Totals: {json.dumps(tot)}", f"Fireboy never got closer to the door in {inert}/{len(rows)} tasks.",
          f"Successes: {sum(1 for r in rows if r['status'] == 'success')}/{len(rows)}; "
          f"mean progress {sum((r['progress'] or 0) for r in rows) / max(1, len(rows)):.3f}"]
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(L) + "\n")
    Path(out_md).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "find-weights":
        pat = sys.argv[sys.argv.index("--pattern") + 1] if "--pattern" in sys.argv else "0.8B-S3"
        for p in find_weights(pat):
            print(p)
    elif cmd == "action-end-id":
        v = action_end_id(sys.argv[2])
        print("" if v is None else v)
    elif cmd == "selftest":
        sys.exit(selftest(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None))
    elif cmd == "analyze":
        sys.exit(analyze(sys.argv[2], sys.argv[3:]))
    elif cmd == "summarize":
        sys.exit(summarize(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
