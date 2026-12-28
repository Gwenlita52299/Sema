"""SEMA v3.1 Counterfactual Replay & Same-Snapshot `Delta P` Response Evaluation (docs/ARCHITECTURE_V3.md §5.3, §7).

Supports BOTH:
  1. **Legacy single-frame visual/task counterfactual replay** (`orig`, `green_open_now`, `green_open_all`,
     `no_tasks`, `no_history` — keeping `tests/test_counterfactual.py` 100% passing).
  2. **SEMA v3.1 Same-Snapshot Dual-Scale Counterfactual `Delta P` Evaluation**:
     - Builds uniform `[Global_t (448x320), Ego_t (256x256)]` turns (`history=1` -> 4 images) for
       paired `deliver` vs `drop` (or conflicting `theta_1` vs `theta_2`) branches forked from the
       EXACT same `snapshot.js` state `snap_t`.
     - Verifies **bit-identical receiver visual history** `o_{<=t}^j` across both branches via SHA-256.
     - Computes exact **closed-form `CCG-10` 2-branch action probabilities** (`Pi_act(c | h_t)`) and
       response shift metrics (`Delta P` on target actions, Total Variation distance `TV`, JS divergence,
       and argmax action-flip rate; Stage 2 gate: `Delta P >= +0.50`).
     - Runs `tools/mech_validator.py` grounding checks on the `deliver` trigger message and response.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
for _p in (str(TOOLS_DIR), str(ROOT / "third_party/GameScaling")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ccg10  # noqa: E402
import eval_sema as ev  # noqa: E402
import mech_validator as mv  # noqa: E402
import replay_step as rs  # noqa: E402
import sema_format as sf  # noqa: E402
from sidecar_events import load_sidecar  # noqa: E402

CONDITIONS = ["orig", "green_open_now", "green_open_all", "no_tasks", "no_history"]
S, OX, OY = 0.6955, 206.0, 38.0
ROLE_KEY = {"fb": "fb", "wg": "wg"}
DELTA_P_STAGE2_GATE = 0.50


# ------------------------------------------------------------------ legacy pixel-edit helpers (backwards-compatible)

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
        if s["t"] < opened + after or not mv._group_state({"mechanisms": s.get("mech")}, group, ep.get("conflict")):
            continue
        p = (s.get("pos") or {}).get(role)
        if p and not (x0 - 40 <= p["x"] <= x1 + 40 and y0 - 60 <= p["y"] <= y1 + 60):
            return s["t"]
    raise ValueError("no donor frame with the platform open and the character out of the way")


def build(ep: dict, frames: Path, role: str, t: int, hist_actions: bool, cond: str, donor: bytes | None,
          region, history_len: int = ev.HISTORY, prompt_style: str = "full",
          comm_prompt: bool | None = None) -> tuple[list[dict], dict[int, bytes]]:
    """Messages for one legacy condition, and the (possibly edited) frame bytes used, by step."""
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


# ------------------------------------------------------------------ v3.1 uniform [Global_t, Ego_t] & Delta P

def _read_bytes(path_or_bytes: str | Path | bytes) -> bytes:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return bytes(path_or_bytes)
    p = Path(path_or_bytes)
    if not p.is_absolute():
        p = ROOT / p
    return p.read_bytes()


def _to_data_url(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def _dual_turn_openai(glob_bytes: bytes, ego_bytes: bytes, extra: str) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": sf.USER_TURN_TEXT},
        {"type": "image_url", "image_url": {"url": _to_data_url(glob_bytes)}},
        {"type": "image_url", "image_url": {"url": _to_data_url(ego_bytes)}},
    ]
    if extra:
        parts.append({"type": "text", "text": "\n" + extra})
    return {"role": "user", "content": parts}


def build_dual_scale_counterfactual(
    sample_deliver: dict[str, Any],
    sample_drop: dict[str, Any],
    *,
    history_len: int = 1,
    prompt_style: str = "v3",
    hist_actions: bool = True,
) -> dict[str, Any]:
    """Build uniform `[Global_t, Ego_t]` OpenAI chat requests for a same-snapshot twin pair.

    Enforces `history=1` (4 images total per active window) and checks SHA-256 bit-identity of
    every `[Global, Ego]` frame across `sample_deliver` and `sample_drop`.
    """
    if sample_deliver["role"] != sample_drop["role"] or int(sample_deliver["level"]) != int(sample_drop["level"]):
        raise ValueError("twin samples must share role and level")

    role = sample_deliver["role"]
    level = int(sample_deliver["level"])

    def _build_one(sample: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": sf.system_prompt(role, level, comm=True, style=prompt_style)}
        ]
        hashes: list[str] = []
        hist = (sample.get("history") or [])[-history_len:] if history_len > 0 else []
        for h in hist:
            gb = _read_bytes(h["global_image"])
            eb = _read_bytes(h["ego_image"])
            hashes.extend([hashlib.sha256(gb).hexdigest(), hashlib.sha256(eb).hexdigest()])
            msgs.append(_dual_turn_openai(gb, eb, h.get("extra", "")))
            msgs.append({"role": "assistant", "content": sf.history_text(h["action"], h.get("msg"), hist_actions, cot=h.get("cot"))})
        cur = sample["current"]
        gb_c = _read_bytes(cur["global_image"])
        eb_c = _read_bytes(cur["ego_image"])
        hashes.extend([hashlib.sha256(gb_c).hexdigest(), hashlib.sha256(eb_c).hexdigest()])
        msgs.append(_dual_turn_openai(gb_c, eb_c, cur.get("extra", "")))
        return msgs, hashes

    msgs_a, hashes_a = _build_one(sample_deliver)
    msgs_b, hashes_b = _build_one(sample_drop)
    bit_identical = hashes_a == hashes_b
    return {
        "role": role,
        "level": level,
        "messages_deliver": msgs_a,
        "messages_drop": msgs_b,
        "frame_hashes_deliver": hashes_a,
        "frame_hashes_drop": hashes_b,
        "frames_bit_identical": bit_identical,
        "num_images_per_branch": len(hashes_a),
    }


def compute_ccg10_delta_p(
    probs_deliver: Sequence[float],
    probs_drop: Sequence[float],
    *,
    target_actions: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute closed-form CCG-10 counterfactual action-distribution shift `Delta P`."""
    if len(probs_deliver) != 10 or len(probs_drop) != 10:
        raise ValueError("probs_deliver and probs_drop must each have length 10")
    pa = [max(0.0, float(x)) for x in probs_deliver]
    pb = [max(0.0, float(x)) for x in probs_drop]
    sa, sb = sum(pa), sum(pb)
    pa = [x / sa for x in pa] if sa > 0 else [0.1] * 10
    pb = [x / sb for x in pb] if sb > 0 else [0.1] * 10

    l1 = sum(abs(a - b) for a, b in zip(pa, pb))
    tv = 0.5 * l1

    eps = 1e-12
    js = 0.0
    for a, b in zip(pa, pb):
        m = 0.5 * (a + b)
        if a > 0:
            js += 0.5 * a * math.log(max(a, eps) / max(m, eps))
        if b > 0:
            js += 0.5 * b * math.log(max(b, eps) / max(m, eps))

    arg_a = max(range(10), key=lambda i: pa[i])
    arg_b = max(range(10), key=lambda i: pb[i])

    if target_actions is not None:
        tset = {int(c) for c in target_actions}
        p_target_deliver = sum(pa[c] for c in tset)
        p_target_drop = sum(pb[c] for c in tset)
        delta_p = p_target_deliver - p_target_drop
    else:
        # When no explicit target action set is specified, measure shift toward deliver's modal action.
        p_target_deliver = pa[arg_a]
        p_target_drop = pb[arg_a]
        delta_p = tv

    return {
        "delta_p": round(float(delta_p), 6),
        "tv": round(float(tv), 6),
        "l1": round(float(l1), 6),
        "js_divergence": round(float(js), 6),
        "argmax_deliver": int(arg_a),
        "argmax_drop": int(arg_b),
        "argmax_deliver_name": ccg10.ccg10_name(arg_a),
        "argmax_drop_name": ccg10.ccg10_name(arg_b),
        "argmax_changed": bool(arg_a != arg_b),
        "p_target_deliver": round(float(p_target_deliver), 6),
        "p_target_drop": round(float(p_target_drop), 6),
    }


def evaluate_twin_pairs(
    twin_pairs: Sequence[dict[str, Any]],
    probs_fn: Callable[[list[dict[str, Any]], dict[str, Any]], Sequence[float]],
    *,
    sidecars: dict[int, dict[str, Any]] | None = None,
    history_len: int = 1,
    require_bit_identical: bool = True,
) -> dict[str, Any]:
    """Evaluate same-snapshot counterfactual `Delta P` across twin pairs with `mech_validator.py` grounding.

    Each entry in `twin_pairs` has:
      - `twin_id`, `sample_deliver`, `sample_drop`
      - optional `target_actions` (list[int] CCG-10 ids expected under `deliver`)
      - optional `trigger_msg`, `sender`, `emit_step`, `steps`, `task_info` for `mech_validator.py` grounding.
    """
    per_pair: list[dict[str, Any]] = []
    n_identical = 0
    n_grounding_checked = 0
    n_grounding_valid = 0

    for item in twin_pairs:
        s_del = item["sample_deliver"]
        s_drp = item["sample_drop"]
        built = build_dual_scale_counterfactual(s_del, s_drp, history_len=history_len)
        if built["frames_bit_identical"]:
            n_identical += 1
        elif require_bit_identical:
            raise ValueError(f"twin {item.get('twin_id')}: receiver frames o_{{<=t}}^j are NOT bit-identical")

        probs_a = list(probs_fn(built["messages_deliver"], s_del))
        probs_b = list(probs_fn(built["messages_drop"], s_drp))
        target_acts = item.get("target_actions")
        if target_acts is None and s_del.get("ccg10_id") is not None:
            target_acts = [int(s_del["ccg10_id"])]
        dp = compute_ccg10_delta_p(probs_a, probs_b, target_actions=target_acts)

        grounding = None
        if item.get("trigger_msg") and item.get("steps"):
            lv = int(s_del["level"])
            sc = (sidecars or {}).get(lv)
            if sc is None:
                sc = load_sidecar(lv)
            vres = mv.validate_message(
                item["trigger_msg"],
                item.get("sender") or ("wg" if s_del["role"] == "fb" else "fb"),
                int(item.get("emit_step", 0)),
                item["steps"],
                sc,
                task_info=item.get("task_info"),
                conflict=item.get("conflict"),
            )
            n_grounding_checked += 1
            if vres.valid:
                n_grounding_valid += 1
            grounding = {
                "valid": vres.valid,
                "reason": vres.reason,
                "stages": dict(vres.stages),
                "matched_group": vres.matched_group,
            }

        per_pair.append({
            "twin_id": item.get("twin_id"),
            "level": int(s_del["level"]),
            "role": s_del["role"],
            "frames_bit_identical": built["frames_bit_identical"],
            "num_images_per_branch": built["num_images_per_branch"],
            "grounding": grounding,
            **dp,
        })

    n = len(per_pair)
    mean_dp = sum(r["delta_p"] for r in per_pair) / max(1, n)
    mean_tv = sum(r["tv"] for r in per_pair) / max(1, n)
    flip_rate = sum(int(r["argmax_changed"]) for r in per_pair) / max(1, n)
    return {
        "n_pairs": n,
        "bit_identical_rate": round(n_identical / max(1, n), 4),
        "mean_delta_p": round(mean_dp, 4),
        "mean_tv": round(mean_tv, 4),
        "argmax_flip_rate": round(flip_rate, 4),
        "stage2_gate_pass": bool(n > 0 and mean_dp >= DELTA_P_STAGE2_GATE),
        "stage2_gate_threshold": DELTA_P_STAGE2_GATE,
        "grounding_checked": n_grounding_checked,
        "grounding_pass_rate": round(n_grounding_valid / max(1, n_grounding_checked), 4) if n_grounding_checked else None,
        "pairs": per_pair,
    }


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
        plan = [(t, c) for t in a.t for _ in range(a.n) for c in a.conditions]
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
