"""SEMA v3.1 Vision Sensitivity & Section 4.2 Dual-Image vs Concat-704x320 Coordinate Linear Probe.

Two modes:
  1. `sensitivity` (legacy + v3.1): probes first-step directional sensitivity under orig / mirror /
     gray / swaprole / hist5 / dual / concat_704x320.
  2. `linear_probe` (ARCHITECTURE_V3.md §4.2): 20-minute Stage 1 pre-flight linear probe comparing:
       - `dual`:           two `<image>` tags per turn (`[Global_t 448x320, Ego_t 256x256]`)
       - `concat_704x320`: single side-by-side concatenated `704x320` image (`448x320 | 256x256`)
     Fits a ridge linear probe from last-token VLM hidden representations to normalized ego `(x, y)`
     coordinates and reports `r2_xy`, `mae_px`, `cell_acc`, `cell_acc_tol1`, and the winning layout.

Usage:
  .venv/bin/python tools/probe_view_sensitivity.py --mode linear_probe --model CKPT --samples samples.jsonl
  .venv/bin/python tools/probe_view_sensitivity.py --mode sensitivity --model CKPT --conds orig mirror dual concat_704x320
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema as E  # noqa: E402
import sema_format as sf  # noqa: E402

FRAMES = ROOT / "_local_ops/diag/probe_frames"
EMPTY = "<|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>"
OTHER = {"wg": "fb", "fb": "wg"}
DEMO_DIR = {(4, "fb"): "L (mostly)", (4, "wg"): "L", (5, "fb"): "R", (5, "wg"): "L",
            (6, "fb"): "L", (6, "wg"): "R", (7, "fb"): "L", (7, "wg"): "L"}


def url_of(img) -> str:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=90)
    return E.data_url(base64.b64encode(b.getvalue()).decode())


def raw_url_of(img) -> str:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def frame(lv: int, role: str, t: int):
    from PIL import Image
    return Image.open(FRAMES / f"L{lv}_{E.FRAME_OF['occluded'][role]}_t{t}.jpg").convert("RGB")


def direction(text: str):
    m = re.search(r"<\|action_start\|>(.*?)<\|action_end\|>", text or "")
    if not m:
        return "unparsed", 0, 0
    slots = [p.split() for p in m.group(1).split(";")[1:7]]
    a = sum("A" in s for s in slots)
    d = sum("D" in s for s in slots)
    return ("idle" if a == d == 0 else "R" if d > a else "L" if a > d else "tie"), a, d


# ------------------------------------------------------------------ Section 4.2 Linear Probe (Dual vs Concat 704x320)

@dataclass(frozen=True)
class ProbeMetrics:
    layout: str
    n_train: int
    n_val: int
    r2_xy: float
    mae_px: float
    cell_acc: float
    cell_acc_tol1: float


def build_probe_messages(
    role: str,
    level: int,
    raw_im,
    ego_xy: tuple[float, float],
    *,
    layout: str = "dual",
    history_frames: Sequence[tuple[Any, tuple[float, float]]] = (),
    prompt_style: str = "v3",
) -> list[dict]:
    """Build paired OpenAI-style messages for `layout in {'dual', 'concat_704x320'}` from identical raw frames."""
    if layout not in ("dual", "concat_704x320"):
        raise ValueError(f"layout must be 'dual' or 'concat_704x320', got {layout!r}")

    def encode_view(im, xy):
        glob_im, ego_im = sf.make_dual_frames(im, game_xy=xy)
        if layout == "dual":
            return (raw_url_of(glob_im), raw_url_of(ego_im))
        return raw_url_of(sf.concat_dual_frame(glob_im, ego_im))

    hist = [
        {"url": encode_view(h_im, h_xy), "extra": "", "action": EMPTY, "msg": None}
        for h_im, h_xy in history_frames
    ]
    cur_url = encode_view(raw_im, ego_xy)
    return E.build_messages(
        role, level, hist, cur_url, "",
        comm_prompt=False, hist_actions=False, prompt_style=prompt_style,
    )


def fit_linear_coord_probe(
    X_train: np.ndarray,
    xy_train: np.ndarray,
    X_val: np.ndarray,
    xy_val: np.ndarray,
    *,
    layout: str = "dual",
    ridge_alpha: float = 1.0,
) -> ProbeMetrics:
    """Fit ridge-regularized linear probe `h -> (x / MAP_W, y / MAP_H)` and evaluate coordinate readout."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    Y_tr = np.asarray(xy_train, dtype=np.float64)
    X_va = np.asarray(X_val, dtype=np.float64)
    Y_va = np.asarray(xy_val, dtype=np.float64)
    if X_tr.ndim != 2 or X_va.ndim != 2 or X_tr.shape[1] != X_va.shape[1]:
        raise ValueError("X_train and X_val must be 2D arrays with matching feature dimension")
    if Y_tr.shape != (X_tr.shape[0], 2) or Y_va.shape != (X_va.shape[0], 2):
        raise ValueError("xy_train and xy_val must have shape (N, 2)")

    scale = np.array([float(sf.MAP_W), float(sf.MAP_H)], dtype=np.float64)
    y_tr_norm = Y_tr / scale
    y_va_norm = Y_va / scale

    # Augment with bias column (unpenalized intercept)
    d = X_tr.shape[1]
    A_tr = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float64)], axis=1)
    A_va = np.concatenate([X_va, np.ones((X_va.shape[0], 1), dtype=np.float64)], axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * float(ridge_alpha)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr_norm)

    pred_norm = A_va @ W
    pred_xy = pred_norm * scale

    ss_res = float(np.sum((y_va_norm - pred_norm) ** 2))
    ss_tot = float(np.sum((y_va_norm - np.mean(y_va_norm, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    mae_px = float(np.mean(np.hypot(pred_xy[:, 0] - Y_va[:, 0], pred_xy[:, 1] - Y_va[:, 1])))

    exact = 0
    tol1 = 0
    for (px, py), (tx, ty) in zip(pred_xy, Y_va):
        pc, pr = sf.cell_clamped(float(px), float(py))
        tc, tr = sf.cell_clamped(float(tx), float(ty))
        if pc == tc and pr == tr:
            exact += 1
        if abs(pc - tc) <= 1 and abs(pr - tr) <= 1:
            tol1 += 1
    n_val = max(1, len(Y_va))
    return ProbeMetrics(
        layout=layout,
        n_train=len(Y_tr),
        n_val=len(Y_va),
        r2_xy=round(r2, 4),
        mae_px=round(mae_px, 2),
        cell_acc=round(exact / n_val, 4),
        cell_acc_tol1=round(tol1 / n_val, 4),
    )


def evaluate_dual_vs_concat_probe(
    samples: Sequence[dict[str, Any]],
    feature_fn: Callable[[list[dict]], np.ndarray],
    *,
    train_fraction: float = 0.75,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Compare two `<image>` tags (`dual`) vs single `704x320` concat (`concat_704x320`) on paired samples.

    Each sample dict must contain: `role`, `level`, `image` (PIL Image), `ego_xy` (`(x, y)` in game px),
    and optional `history_frames`. `feature_fn(messages)` returns a 1D feature vector for that prompt.
    """
    if len(samples) < 4:
        raise ValueError(f"Need at least 4 samples for train/val linear probe, got {len(samples)}")
    split = max(2, min(len(samples) - 2, int(round(len(samples) * train_fraction))))
    xy = np.array([s["ego_xy"] for s in samples], dtype=np.float64)

    results: dict[str, ProbeMetrics] = {}
    for layout in ("dual", "concat_704x320"):
        feats = []
        for s in samples:
            msgs = build_probe_messages(
                s["role"], int(s["level"]), s["image"], tuple(s["ego_xy"]),
                layout=layout, history_frames=s.get("history_frames") or (),
            )
            feats.append(np.asarray(feature_fn(msgs), dtype=np.float64).reshape(-1))
        X = np.stack(feats, axis=0)
        results[layout] = fit_linear_coord_probe(
            X[:split], xy[:split], X[split:], xy[split:],
            layout=layout, ridge_alpha=ridge_alpha,
        )

    m_dual = results["dual"]
    m_concat = results["concat_704x320"]
    if (m_dual.cell_acc, -m_dual.mae_px) >= (m_concat.cell_acc, -m_concat.mae_px):
        winner = "dual"
    else:
        winner = "concat_704x320"
    return {
        "winner": winner,
        "dual": m_dual.__dict__,
        "concat_704x320": m_concat.__dict__,
        "delta_cell_acc": round(m_dual.cell_acc - m_concat.cell_acc, 4),
        "delta_mae_px": round(m_dual.mae_px - m_concat.mae_px, 2),
    }


def make_hf_feature_extractor(model, processor) -> Callable[[list[dict]], np.ndarray]:
    """Extract last-token final hidden state from a HuggingFace Qwen3.5-VL model."""
    import torch
    import serve_gamescaling_mps as S

    def extract(messages: list[dict]) -> np.ndarray:
        conv = S._convert_messages(messages)
        inputs = processor.apply_chat_template(
            conv, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
        ).to(model.device)
        with torch.inference_mode():
            out = model(**inputs, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1][0, -1].detach().float().cpu().numpy()
        return h

    return extract


# ------------------------------------------------------------------ Legacy + v3.1 View Sensitivity CLI

HIST_ACTIONS = True


def load(model_path: str, device: str):
    import torch
    import serve_gamescaling_mps as S
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    tok = processor.tokenizer
    eos = [i for s in S.EOS_STRINGS for i in [tok.convert_tokens_to_ids(s)] if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    strings = [tok.decode([i], skip_special_tokens=False) for i in range(len(tok))]
    S.STATE.update(processor=processor, model=model, served_name="/model", eos_ids=eos, verbose=False,
                   grammar=S.ActionGrammar(strings, ["W", "A", "D"]))
    return model, processor


def messages_for(cond: str, lv: int, role: str):
    from PIL import Image, ImageOps
    prompt_role = OTHER[role] if cond == "swaprole" else role
    if cond == "hist5":
        hist = [{"url": url_of(frame(lv, role, t)), "extra": "", "action": EMPTY, "msg": None} for t in range(5)]
        return E.build_messages(prompt_role, lv, hist, url_of(frame(lv, role, 5)), "", hist_actions=HIST_ACTIONS,
                                prompt_style="full")
    img = frame(lv, role, 0)
    if cond == "dual":
        glob_im, ego_im = sf.make_dual_frames(img)
        return E.build_dual_messages(prompt_role, lv, [], raw_url_of(glob_im), raw_url_of(ego_im), "",
                                     comm_prompt=False, hist_actions=HIST_ACTIONS, prompt_style="v3")
    if cond == "concat_704x320":
        glob_im, ego_im = sf.make_dual_frames(img)
        return E.build_messages(prompt_role, lv, [], raw_url_of(sf.concat_dual_frame(glob_im, ego_im)), "",
                                comm_prompt=False, hist_actions=HIST_ACTIONS, prompt_style="v3")
    if cond == "mirror":
        img = ImageOps.mirror(img)
    elif cond == "gray":
        img = Image.new("RGB", img.size, (128, 128, 128))
    return E.build_messages(prompt_role, lv, [], url_of(img), "", hist_actions=HIST_ACTIONS, prompt_style="full")


def main(argv=None):
    import torch
    import serve_gamescaling_mps as S
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["sensitivity", "linear_probe"], default="sensitivity")
    ap.add_argument("--model", default="checkpoints/sft_v1_msg/final_bf16")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 5, 6, 7])
    ap.add_argument("--conds", nargs="+", default=["orig", "mirror", "gray", "swaprole", "hist5"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--samples", default=None, help="JSONL with {level, role, image_path, ego_xy} for --mode linear_probe")
    ap.add_argument("--ridge-alpha", type=float, default=1.0)
    ap.add_argument("--hist-actions", choices=["full", "none"], default="full", help="must match the checkpoint (v3: none)")
    ap.add_argument("--out", default=f"results/probe/view_{dt.datetime.now():%Y%m%d-%H%M%S}")
    a = ap.parse_args(argv)
    global HIST_ACTIONS
    HIST_ACTIONS = a.hist_actions != "none"
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading {a.model} on {a.device}", flush=True)
    model, processor = load(str(ROOT / a.model), a.device)

    if a.mode == "linear_probe":
        if not a.samples:
            ap.error("--mode linear_probe requires --samples path/to/samples.jsonl")
        raw_rows = [json.loads(line) for line in Path(a.samples).read_text().splitlines() if line.strip()]
        probe_samples = [
            {
                "level": int(r["level"]),
                "role": r["role"],
                "image": Image.open(r["image_path"]).convert("RGB"),
                "ego_xy": tuple(r["ego_xy"]),
            }
            for r in raw_rows
        ]
        summary = evaluate_dual_vs_concat_probe(
            probe_samples,
            make_hf_feature_extractor(model, processor),
            ridge_alpha=a.ridge_alpha,
        )
        (out / "linear_probe.json").write_text(json.dumps(summary, indent=2))
        md = [
            "# Section 4.2 Coordinate Readout Linear Probe (Dual `<image>` vs Concat `704x320`)",
            "",
            f"Winner: **`{summary['winner']}`** (delta_cell_acc={summary['delta_cell_acc']:+.4f}, delta_mae_px={summary['delta_mae_px']:+.2f} px)",
            "",
            "| layout | n_train | n_val | R2_xy | MAE (px) | cell_acc | cell_acc_tol1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in ("dual", "concat_704x320"):
            m = summary[k]
            md.append(f"| {k} | {m['n_train']} | {m['n_val']} | {m['r2_xy']} | {m['mae_px']} | {m['cell_acc']} | {m['cell_acc_tol1']} |")
        (out / "summary.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
        return

    rows, t_all = [], time.time()
    total = len(a.levels) * 2 * len(a.conds) * a.n
    with (out / "samples.jsonl").open("w") as fh:
        for lv in a.levels:
            for role in ("wg", "fb"):
                for cond in a.conds:
                    msgs = messages_for(cond, lv, role)
                    for k in range(a.n):
                        torch.manual_seed(1000 * lv + 100 * k + hash(role + cond) % 97)
                        t0 = time.time()
                        r = S._generate(E.request_body(msgs, "/model", 1.0, 256))
                        text = E.finish_text(r["choices"][0]["message"]["content"])
                        dirn, na, nd = direction(text)
                        row = {"level": lv, "role": role, "cond": cond, "k": k, "dir": dirn, "A": na, "D": nd,
                               "text": text, "sec": round(time.time() - t0, 2)}
                        rows.append(row)
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        print(f"[{len(rows)}/{total}] L{lv} {role} {cond:14s} #{k}: {dirn:5s} A{na} D{nd} ({row['sec']}s)", flush=True)
    lines = ["# view-sensitivity probe", "", f"model `{a.model}`, n={a.n} per cell, T=1.0, W/A/D mask, {time.time()-t_all:.0f}s", "",
             "| level | role | demo first move | " + " | ".join(a.conds) + " |", "|---|---|---|" + "---|" * len(a.conds)]
    for lv in a.levels:
        for role in ("wg", "fb"):
            cells = []
            for cond in a.conds:
                c = Counter(r["dir"] for r in rows if (r["level"], r["role"], r["cond"]) == (lv, role, cond))
                cells.append(f"R{c['R']} L{c['L']} i{c['idle']}" + (f" ?{c['tie']+c['unparsed']}" if c['tie'] + c['unparsed'] else ""))
            lines.append(f"| {lv} | {role} | {DEMO_DIR.get((lv, role), '?')} | " + " | ".join(cells) + " |")
    lines += ["", "R/L = more D/A slots in the 6-slot window, i = all idle, ? = tie/unparsed."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
