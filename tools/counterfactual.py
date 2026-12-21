"""Counterfactual replay: edit one input of a recorded step and see whether the action distribution moves.

The model's own reasoning is empty (SFT format), so what it attends to is measured instead: rebuild the exact
request of step t (tools/replay_step.py), change one thing, sample N times per condition, compare categories.

    python tools/counterfactual.py --episode results/eval/<run>/items/L05_e00/episodes/L05_00.json --role fb \\
        --t 22 --ckpt checkpoints/sft_v4_msg/final_bf16 --device mps --n 24 --out results/counterfactual/L05_fb_t22
    python tools/counterfactual.py ... --images-only        # write the edited frames, no model (check the edits)

Conditions (--conditions, default all):
  orig            the request as recorded (control)
  green_open_now  the current frame with the level-5 green platform (group 2) in its OPEN spot
  green_open_all  the same edit on the current frame and on the 5 history frames
  no_tasks        the task list / new messages removed from every turn
  no_history      no past turns, only the system prompt and the current turn

Green-platform edit: the region covering the platform's closed and open spots is copied from a later frame of the
same episode where the game itself has the platform open (the "donor": group 2 on, at least --donor-after steps after
it opened, the agent's own character outside the region), so the pixels are the game's own rendering.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema as ev  # noqa: E402
import replay_step as rs  # noqa: E402
import sema_format as sf  # noqa: E402
from sidecar_events import load_sidecar  # noqa: E402

CONDITIONS = ["orig", "green_open_now", "green_open_all", "no_tasks", "no_history"]
# game px -> 1280x720 screenshot: map 1248x928 drawn at scale S from (OX, OY); agent frames are that resized to 480 high
S, OX, OY = 0.6955, 206.0, 38.0
ROLE_KEY = {"fb": "fb", "wg": "wg"}


def game_box_to_frame(box: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Game-px box (x0, y0, x1, y1) -> pixel box in a frame of `size` (the 1280x720 screenshot, resized)."""
    k = size[1] / 720.0
    x0, y0, x1, y1 = box
    return (int((OX + x0 * S) * k) - 1, int((OY + y0 * S) * k) - 1, int((OX + x1 * S) * k) + 2, int((OY + y1 * S) * k) + 2)


def platform_region(level: int, device_id: str, margin: float = 6.0) -> tuple[float, float, float, float]:
    """Game-px box covering a sliding platform's closed and open spots (sidecar geometry)."""
    d = next(x for x in load_sidecar(level)["devices"] if x["id"] == device_id)
    xs = [d["x"], d["x"] + d.get("open_dx", 0)]
    ys = [d["y"], d["y"] + d.get("open_dy", 0)]
    return (min(xs) - d["w"] / 2 - margin, min(ys) - d["h"] / 2 - margin,
            max(xs) + d["w"] / 2 + margin, max(ys) + d["h"] / 2 + margin)


def paste_region(target: bytes, donor: bytes, game_box) -> bytes:
    """Copy `game_box` from donor into target (both agent frames of the same size); JPEG quality as eval_sema."""
    from PIL import Image
    a = Image.open(io.BytesIO(target)).convert("RGB")
    b = Image.open(io.BytesIO(donor)).convert("RGB")
    box = game_box_to_frame(game_box, a.size)
    a.paste(b.crop(box), box[:2])
    out = io.BytesIO()
    a.save(out, "JPEG", quality=90)
    return out.getvalue()


def pick_donor(ep: dict, role: str, group: str, region, after: int = 10) -> int:
    """First step >= (group opened + after) with the group on and `role` outside the region."""
    opened = next((e["step"] for e in (ep.get("skills") or {}).get("switch_events") or []
                   if e["id"] == f"group{group}_open" and e.get("step") is not None), None)
    if opened is None:
        raise ValueError(f"group {group} never opened in this episode: no donor frame")
    x0, y0, x1, y1 = region
    for s in ep["steps_log"]:
        if s["t"] < opened + after or not ((s.get("mech") or {}).get("groups") or {}).get(group):
            continue
        p = (s.get("pos") or {}).get(role)
        if p and not (x0 - 40 <= p["x"] <= x1 + 40 and y0 - 60 <= p["y"] <= y1 + 60):
            return s["t"]
    raise ValueError("no donor frame with the platform open and the character out of the way")


def build(ep: dict, frames: Path, role: str, t: int, hist_actions: bool, cond: str, donor: bytes | None,
          region, history_len: int = ev.HISTORY, prompt_style: str = "full",
          comm_prompt: bool | None = None) -> tuple[list[dict], dict[int, bytes]]:
    """Messages for one condition, and the (possibly edited) frame bytes used, by step."""
    by_t = {s["t"]: s for s in ep["steps_log"]}
    ks = [] if cond == "no_history" else list(range(max(0, t - max(0, int(history_len))), t))
    used = {}
    for k in ks + [t]:
        img = (frames / f"{k:04d}_{role}.jpg").read_bytes()
        if (cond == "green_open_all") or (cond == "green_open_now" and k == t):
            img = paste_region(img, donor, region)
        used[k] = img
    url = {k: "data:image/jpeg;base64," + base64.b64encode(v).decode() for k, v in used.items()}
    extra = {k: ("" if cond == "no_tasks" else by_t[k][role].get("extra", "")) for k in ks + [t]}
    hist = [{"url": url[k], "extra": extra[k], "action": by_t[k][role]["action"], "msg": by_t[k][role]["msg"]} for k in ks]
    use_comm = sf.comm_enabled(ep.get("comm", "msg")) if comm_prompt is None else sf.comm_enabled(comm_prompt)
    return ev.build_messages(role, ep["level"], hist, url[t], extra[t],
                             comm_prompt=use_comm, hist_actions=hist_actions, prompt_style=prompt_style), used


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--role", choices=["fb", "wg"], required=True)
    ap.add_argument("--t", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--platform", default="platform@672,624", help="sidecar id of the platform to show open")
    ap.add_argument("--group", default="2")
    ap.add_argument("--donor-after", type=int, default=10)
    ap.add_argument("--ckpt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--base-url")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--images-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.episode = a.episode if a.episode.is_absolute() else ROOT / a.episode
    a.out = a.out if a.out.is_absolute() else ROOT / a.out
    ep = json.loads(a.episode.read_text())
    frames = a.episode.parent / f"{a.episode.stem}_frames"
    ps = rs.prompt_settings_for_episode(a.episode, ep)
    need_green = any("green" in c for c in a.conditions)
    region = platform_region(ep["level"], a.platform) if need_green else None
    donor_t = pick_donor(ep, a.role, a.group, region, a.donor_after) if need_green else None
    donor = (frames / f"{donor_t:04d}_{a.role}.jpg").read_bytes() if donor_t is not None else None
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    reqs = {}
    for t in a.t:
        for c in a.conditions:
            msgs, used = build(ep, frames, a.role, t, ps["hist_actions"], c, donor, region,
                               history_len=ps["history_len"], prompt_style=ps["prompt_style"],
                               comm_prompt=ps["comm_prompt"])
            reqs[(t, c)] = msgs
            (a.out / "images" / f"t{t:04d}_{c}.jpg").write_bytes(used[t])
    meta = {"episode": str(a.episode), "role": a.role, "t": a.t, "conditions": a.conditions, "donor_t": donor_t,
            "region_game_px": region, "n": a.n, "temperature": a.temperature}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"donor frame t={donor_t}, region {region}; images in {a.out / 'images'}", flush=True)
    if a.images_only:
        return 0

    servers = []
    try:
        if a.base_url:
            url = a.base_url
        else:
            servers.append(rs.spawn(a.ckpt, a.device, rs.PORT0 + 2, a.out / "serve.log"))
            url = f"http://127.0.0.1:{rs.PORT0 + 2}/v1"
        import requests
        sess = requests.Session()
        rows = []
        plan = [(t, c) for t in a.t for _ in range(a.n) for c in a.conditions]       # interleaved: drift-fair
        with open(a.out / "samples.jsonl", "w") as f:
            for i, (t, c) in enumerate(plan):
                t0 = time.perf_counter()
                r = sess.post(url + "/chat/completions",
                              json=rs.body_for(reqs[(t, c)], "plain", "", 0, a.temperature), timeout=600)
                r.raise_for_status()
                row = {"t": t, "condition": c, "i": i, "sec": round(time.perf_counter() - t0, 1),
                       **rs.split(r.json()["choices"][0]["message"]["content"], "plain", "")}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(plan)}] t={t} {c:<15} {row['category']:<11} {row['keys']}", flush=True)
        lines = [f"# Counterfactual replay L{ep['level']:02d} {rs.NAME[a.role]}", "",
                 f"episode `{a.episode.relative_to(ROOT) if a.episode.is_relative_to(ROOT) else a.episode}`, "
                 f"n={a.n} per condition, temperature {a.temperature}; green-open donor frame t={donor_t}.", ""]
        for t in a.t:
            lines += [f"## t={t}", "", "| condition | n | " + " | ".join(rs.CATS) + " | msgs |",
                      "|---|---|" + "---|" * (len(rs.CATS) + 1)]
            for c in a.conditions:
                rr = [r for r in rows if r["t"] == t and r["condition"] == c]
                cc = Counter(r["category"] for r in rr)
                lines.append(f"| {c} | {len(rr)} | " + " | ".join(str(cc.get(k, 0)) for k in rs.CATS)
                             + f" | {sum(bool(r['msg']) for r in rr)} |")
            lines.append("")
        (a.out / "report.md").write_text("\n".join(lines) + "\n")
        print((a.out / "report.md").read_text())
    finally:
        for p in servers:
            p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
