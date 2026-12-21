"""Replay one recorded eval step N times: how likely was that action, and what does the model say when made to think?

Needs an episode recorded with `eval_sema.py --trace frames`: the exact request of step t is rebuilt from the saved
frames (<episode>_frames/<t>_<role>.jpg are the bytes that agent was sent), the task list it was shown and its last
5 turns, so the replayed prompt is the original prompt.

    python tools/replay_step.py --episode results/eval/<run>/items/L05_e00/episodes/L05_00.json --role fb --t 21 22 \\
        --ckpt checkpoints/sft_v4_msg/final_bf16 --device mps --n-plain 24 --n-force 12 \\
        --base-model ~/.cache/huggingface/hub/models--THUSI-Lab--GameScaling-0.8B-S3/snapshots/<rev> --n-base 12 \\
        --out results/replay/L05_fb_t21-22

Arms (each sampled at the eval temperature):
  plain       the eval request as it was (prefill "<think>"): the action distribution of that state.
  force       prefill "<think>\\n" + --prefix and ban </think> / EOS for the first --min-think tokens: the SFT model
              has only ever seen empty reasoning, so this is out of distribution. Compare its action distribution
              with plain: if they differ, the written reasoning explains a different policy, not the original one.
  base_force  the same forced request to the GameScaling base checkpoint (trained with reasoning): a reference
              for how a model that does think reads this frame. Same SEMA system prompt and W/A/D action mask.

Output: <out>/samples.jsonl (one line per sample), <out>/report.md (distributions per step and arm, every forced
reasoning grouped by the action it led to), <out>/frames/ (the frame of each replayed step).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema as ev  # noqa: E402
import sema_format as sf  # noqa: E402

DEFAULT_PREFIX = "Let me think about the current situation before I act."
PORT0 = 8350
NAME = {"wg": "Watergirl", "fb": "Fireboy"}


# ------------------------------------------------------------------ pure helpers (tests/test_replay_step.py)

def file_url(path: Path) -> str:
    """The saved frame as the data URL it was sent as (eval_sema.save_jpeg wrote the URL's bytes unchanged)."""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def prompt_settings_for_episode(ep_path: Path, ep: dict | None = None) -> dict:
    """Read `hist_actions`, `history_len`, `prompt_style`, and `comm_prompt` from the eval run's `config.json`."""
    cfg_file = ep_path.parent.parent / "config.json"
    cfg_d = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    comm_raw = cfg_d.get("comm") if "comm" in cfg_d else ((ep or {}).get("comm", "msg"))
    return {
        "hist_actions": cfg_d.get("hist_actions", "full") != "none",
        "history_len": int(cfg_d.get("history", ev.HISTORY)),
        "prompt_style": cfg_d.get("prompt_style", "full"),
        "comm_prompt": sf.comm_enabled(comm_raw),
    }


def rebuild(
    ep: dict,
    frames: Path,
    role: str,
    t: int,
    hist_actions: bool,
    history_len: int = ev.HISTORY,
    prompt_style: str = "full",
    comm_prompt: bool | None = None,
) -> list[dict]:
    """The chat messages `role` was sent at step t (system + up to `history_len` past turns + current turn)."""
    by_t = {s["t"]: s for s in ep["steps_log"]}
    if t not in by_t:
        raise ValueError(f"step {t} not in the episode (0..{len(ep['steps_log']) - 1})")
    if "extra" not in by_t[t][role]:
        raise ValueError("episode recorded without --trace: the task list each step was shown is missing")
    hist = []
    for k in range(max(0, t - max(0, int(history_len))), t):
        s = by_t[k][role]
        hist.append({"url": file_url(frames / f"{k:04d}_{role}.jpg"), "extra": s.get("extra", ""),
                     "action": s["action"], "msg": s["msg"]})
    cur = by_t[t][role]
    use_comm = sf.comm_enabled(ep.get("comm", "msg")) if comm_prompt is None else sf.comm_enabled(comm_prompt)
    return ev.build_messages(
        role, ep["level"], hist, file_url(frames / f"{t:04d}_{role}.jpg"), cur.get("extra", ""),
        comm_prompt=use_comm, hist_actions=hist_actions, prompt_style=prompt_style,
    )


def body_for(messages: list[dict], arm: str, prefix: str, min_think: int, temperature: float) -> dict:
    forced = arm.endswith("force")
    b = ev.request_body(messages, "/model", temperature, 640 if forced else 256)
    if forced:
        b["messages"][-1] = {"role": "assistant", "content": "<think>\n" + prefix}
        b["min_think_tokens"] = min_think
    return b


def split(text: str, arm: str, prefix: str) -> dict:
    """Reasoning, message, keys and a coarse action category of one completion."""
    full = ("<think>\n" + prefix + text) if arm.endswith("force") else ev.finish_text(text)
    if arm.endswith("force") and "<|action_start|>" in full and "<|action_end|>" not in full:
        full += "<|action_end|>"
    m = re.search(r"<think>(.*?)</think>", full, re.S)
    think = (m.group(1) if m else full.split("<|action_start|>")[0].replace("<think>", "")).strip()
    msg = sf.extract_msg(full)
    if msg:
        think = think.replace(f"<msg>{msg}</msg>", "").strip()
    a = re.search(r"<\|action_start\|>(.*?)<\|action_end\|>", full, re.S)
    return {"think": think, "msg": msg, "keys": keys(a.group(1)) if a else None,
            "category": category(a.group(1)) if a else "no action", "full": full}


def keys(action_body: str) -> str:
    slots = [s.strip() for s in action_body.split(";")][1:7]
    return " ".join(s.replace(" ", "") or "." for s in slots)


def category(action_body: str) -> str:
    """idle / left / right / jump / jump-left / jump-right over the 6 slots of one step."""
    slots = [s.split() for s in [s.strip() for s in action_body.split(";")][1:7]]
    jump = any("W" in s for s in slots)
    dx = sum(("D" in s) - ("A" in s) for s in slots)
    side = "right" if dx > 0 else "left" if dx < 0 else ""
    if not jump:
        return side or "idle"
    return "jump" + (f"-{side}" if side else "")


def report(ep: dict, role: str, rows: list[dict], args) -> str:
    lines = [f"# Replay L{ep['level']:02d} {NAME[role]}, steps {' '.join(map(str, args.t))}", "",
             f"episode `{args.episode}`; temperature {args.temperature}; forced prefix \"{args.prefix}\", "
             f"min {args.min_think} reasoning tokens.", ""]
    by_t = {s["t"]: s for s in ep["steps_log"]}
    for t in args.t:
        s = by_t[t]
        pos = s.get("pos") or {}
        lines += [f"## t={t}", "",
                  f"- positions: FB {pos.get('fb', {}).get('x')},{pos.get('fb', {}).get('y')} (cell "
                  f"{pos.get('fb', {}).get('cell')}), WG {pos.get('wg', {}).get('x')},{pos.get('wg', {}).get('y')} "
                  f"(cell {pos.get('wg', {}).get('cell')}); groups on: "
                  f"{[g for g, v in ((s.get('mech') or {}).get('groups') or {}).items() if v] or 'none'}",
                  f"- in the episode: `{keys(re.search(r'<.action_start.>(.*?)<.action_end.>', s[role]['action']).group(1))}`"
                  f" ({category(re.search(r'<.action_start.>(.*?)<.action_end.>', s[role]['action']).group(1))})"
                  + (f", msg `{s[role]['msg']}`" if s[role].get("msg") else ""),
                  f"- shown: {(s[role].get('extra') or '(nothing)').replace(chr(10), ' / ')}",
                  f"- frame: `frames/{t:04d}_{role}.jpg`", "",
                  "| arm | n | " + " | ".join(CATS) + " | msgs |", "|---|---|" + "---|" * (len(CATS) + 1)]
        for arm in ARMS:
            rs = [r for r in rows if r["t"] == t and r["arm"] == arm]
            if not rs:
                continue
            c = Counter(r["category"] for r in rs)
            lines.append(f"| {arm} | {len(rs)} | " + " | ".join(f"{c.get(k, 0)}" for k in CATS)
                         + f" | {sum(bool(r['msg']) for r in rs)} |")
        for arm in [a for a in ARMS if a.endswith("force")]:
            rs = [r for r in rows if r["t"] == t and r["arm"] == arm]
            if not rs:
                continue
            lines += ["", f"### {arm}: reasoning, grouped by the action it led to", ""]
            for cat in sorted({r["category"] for r in rs}, key=lambda k: CATS.index(k) if k in CATS else 99):
                lines.append(f"**{cat}**")
                lines.append("")
                for r in [r for r in rs if r["category"] == cat]:
                    t_ = r["think"].replace("\n", " ")
                    lines.append(f"- `{r['keys']}`" + (f" msg `{r['msg']}`" if r["msg"] else "") + f": {t_[:700]}")
                lines.append("")
        lines.append("")
    return "\n".join(lines) + "\n"


ARMS = ["plain", "force", "base_plain", "base_force"]
CATS = ["idle", "left", "right", "jump", "jump-left", "jump-right", "no action"]


# ------------------------------------------------------------------ servers and sampling

def spawn(model: str, device: str, port: int, log: Path) -> subprocess.Popen:
    import eval_parallel as epar
    p = subprocess.Popen([sys.executable, "tools/serve_gamescaling_mps.py", "--model", model, "--device", device,
                          "--port", str(port), "--action-keys", "W,A,D", "--quiet"],
                         cwd=ROOT, stdout=open(log, "a"), stderr=subprocess.STDOUT)
    epar.wait_ready(port, p)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--role", choices=["fb", "wg"], required=True)
    ap.add_argument("--t", type=int, nargs="+", required=True)
    ap.add_argument("--ckpt", help="the checkpoint that played the episode (plain / force arms)")
    ap.add_argument("--base-model", help="GameScaling base checkpoint (base_plain / base_force arms)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--base-url", help="use a running server instead of --ckpt")
    ap.add_argument("--n-plain", type=int, default=24)
    ap.add_argument("--n-force", type=int, default=12)
    ap.add_argument("--n-base", type=int, default=0, help="samples per base arm (0: no base arms)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--min-think", type=int, default=48)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.episode = a.episode if a.episode.is_absolute() else ROOT / a.episode
    a.out = a.out if a.out.is_absolute() else ROOT / a.out
    ep = json.loads(a.episode.read_text())
    frames = a.episode.parent / f"{a.episode.stem}_frames"
    ps = prompt_settings_for_episode(a.episode, ep)
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    reqs = {t: rebuild(ep, frames, a.role, t, **ps) for t in a.t}   # fail early, before loading models
    for t in a.t:
        for v in ("full", a.role):
            shutil.copy(frames / f"{t:04d}_{v}.jpg", a.out / "frames" / f"{t:04d}_{v}.jpg")

    servers, urls = [], {}
    try:
        if a.base_url:
            urls["sft"] = a.base_url
        elif a.ckpt:
            servers.append(spawn(a.ckpt, a.device, PORT0, a.out / "serve_sft.log"))
            urls["sft"] = f"http://127.0.0.1:{PORT0}/v1"
        if a.base_model and a.n_base:
            servers.append(spawn(str(Path(a.base_model).expanduser()), a.device, PORT0 + 1, a.out / "serve_base.log"))
            urls["base"] = f"http://127.0.0.1:{PORT0 + 1}/v1"
        plan = []
        for t in a.t:
            if "sft" in urls:
                plan += [(t, "plain", "sft")] * a.n_plain + [(t, "force", "sft")] * a.n_force
            if "base" in urls:
                plan += [(t, "base_plain", "base")] * a.n_base + [(t, "base_force", "base")] * a.n_base
        import requests
        sess = requests.Session()
        rows = []
        with open(a.out / "samples.jsonl", "w") as f:
            for i, (t, arm, srv) in enumerate(plan):
                t0 = time.perf_counter()
                r = sess.post(urls[srv] + "/chat/completions",
                              json=body_for(reqs[t], arm, a.prefix, a.min_think, a.temperature), timeout=600)
                r.raise_for_status()
                ch = r.json()["choices"][0]
                row = {"t": t, "arm": arm, "i": i, "finish": ch.get("finish_reason"),
                       "sec": round(time.perf_counter() - t0, 1), **split(ch["message"]["content"], arm, a.prefix)}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(plan)}] t={t} {arm:<10} {row['category']:<11} {row['keys']}  {row['sec']}s"
                      + (f"  msg: {row['msg']}" if row["msg"] else ""), flush=True)
        (a.out / "report.md").write_text(report(ep, a.role, rows, a))
        print((a.out / "report.md").read_text())
    finally:
        for p in servers:
            p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
