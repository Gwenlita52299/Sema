"""SEMA v3.1 Multi-Turn Trajectory Packing (M=16) & Dual-Scale SFT Archiver (docs/ARCHITECTURE_V3.md §4.2, §5.4).

Two complementary roles:
  1. **Multi-Turn Trajectory Packing (`pack_trajectories`)**:
     Groups per-step uniform `[Global_t (448x320), Ego_t (256x256)]` samples into contiguous
     multi-turn trajectory chunks of up to `M=16` steps/chunk (KV-cache / prefix-cache aligned,
     `history=1` -> 4 images per active step window, 204 visual tokens per newly appended step).
     Cleanly generates paired baseline datasets:
       - `sema`: full communication prompt, open task list & messages, CoT + `<msg>` + `CCG-10`
       - `no_comm`: strips task lists, messages, and comm prompt; identical trajectories & `CCG-10`
       - `equal_compute_no_comm`: strips comm channel & `<msg>`, preserves matched `<think>` compute
         token budget (spatial CoT + silent reasoning pad) for iso-compute comparison.
  2. **Tarball Archiver (CLI backwards-compatible)**:
     Packages JSONL datasets + all referenced legacy (`image`) and v3.1 dual-scale
     (`global_image`, `ego_image`) frames into `<version_dir>_pack.tar`.

    python3 tools/pack_sft.py results/sft/v3_stage1 --pack-chunks --chunk-size 16 --mode sema
    python3 tools/pack_sft.py results/sft/v1                # -> results/sft/v1_pack.tar
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402

HOLDOUT_LEVELS: frozenset[int] = cs.HOLDOUT_SET
BASELINE_MODES: tuple[str, ...] = ("sema", "no_comm", "equal_compute_no_comm")
DEFAULT_CHUNK_SIZE: int = 16
DEFAULT_HISTORY_WINDOW: int = 1
EQUAL_COMPUTE_PAD: str = "plan:verify_corridor_and_timing"

JSONL_CANDIDATES: tuple[str, ...] = (
    "msg.jsonl",
    "nomsg.jsonl",
    "stage1_main.jsonl",
    "stage1_twins.jsonl",
    "sema.jsonl",
    "no_comm.jsonl",
    "equal_compute_no_comm.jsonl",
    "packed_sema.jsonl",
    "packed_no_comm.jsonl",
    "packed_equal_compute_no_comm.jsonl",
)


def _assert_not_holdout(level: int, allow_holdout: bool = False) -> None:
    if not allow_holdout and int(level) in HOLDOUT_LEVELS:
        raise PermissionError(
            f"Refused holdout level {level} during SFT packing (holdout={sorted(HOLDOUT_LEVELS)})"
        )


def _step_images(step: dict[str, Any]) -> list[str]:
    """Return all image paths referenced by a step dict (supports both dual-scale v3.1 and legacy)."""
    out: list[str] = []
    if step.get("global_image"):
        out.append(step["global_image"])
    if step.get("ego_image"):
        out.append(step["ego_image"])
    if not out and step.get("image"):
        out.append(step["image"])
    return out


def apply_baseline_mode(sample: dict[str, Any], mode: str) -> dict[str, Any]:
    """Transform a v3.1 or legacy sample into `sema`, `no_comm`, or `equal_compute_no_comm`.

    Preserves exact trajectory, images, and canonical `CCG-10` action target across all 3 modes.
    """
    if mode not in BASELINE_MODES:
        raise ValueError(f"unknown baseline mode {mode!r}; expected one of {BASELINE_MODES}")

    out = dict(sample)
    out["baseline_mode"] = mode
    if "current" in sample and isinstance(sample["current"], dict):
        out["current"] = dict(sample["current"])
    if "history" in sample and isinstance(sample["history"], list):
        out["history"] = [dict(h) for h in sample["history"]]

    if mode == "sema":
        out["comm_prompt"] = True
        out["equal_compute"] = False
        return out

    # Both `no_comm` and `equal_compute_no_comm` disable the communication channel completely.
    out["comm_prompt"] = False
    out["equal_compute"] = mode == "equal_compute_no_comm"
    out["msg"] = None
    out["msg_tier"] = None
    out["comm_primitive"] = "NONE"
    out["unlabelled_msg"] = out["unlabelled_reason"] = None  # without a channel, silence is right everywhere
    out["w_msg"] = float(out.get("w_action", 1.0))
    if "current" in out and isinstance(out["current"], dict):
        out["current"]["extra"] = ""
    if "history" in out and isinstance(out["history"], list):
        out["history"] = [dict(h, extra="", msg=None) for h in out["history"]]

    if mode == "equal_compute_no_comm":
        # Preserve matched <think> reasoning compute budget without any message channel.
        cot = (out.get("cot") or "").strip()
        if sample.get("msg"):
            # Match approximate token length of dropped message with non-communicative internal compute.
            n_words = max(2, min(14, len(str(sample["msg"]).split())))
            pad = " ".join(["chk"] * n_words)
            out["cot"] = f"{cot} {EQUAL_COMPUTE_PAD} {pad}".strip() if cot else f"{EQUAL_COMPUTE_PAD} {pad}"
        elif not cot:
            out["cot"] = EQUAL_COMPUTE_PAD
    return out


def _canonicalize_step(row: dict[str, Any], mode: str, require_ccg10: bool = True) -> dict[str, Any]:
    r = apply_baseline_mode(row, mode)
    action = r["action"]
    cid = r.get("ccg10_id")
    parsed = ccg10.parse_ccg10_id(action)
    if require_ccg10:
        if parsed is None:
            raise ValueError(f"non-CCG10 action in sample {r.get('id')}: {action!r}")
        cid = parsed
    elif cid is None:
        cid = parsed

    cur = r.get("current") or {}
    return {
        "id": r.get("id"),
        "t": int(r.get("t", 0)),
        "global_image": cur.get("global_image") or cur.get("image"),
        "ego_image": cur.get("ego_image"),
        "image": cur.get("image") or cur.get("global_image"),
        "extra": cur.get("extra", ""),
        "action": action,
        "ccg10_id": cid,
        "cot": r.get("cot"),
        "msg": r.get("msg"),
        "msg_tier": r.get("msg_tier"),
        "comm_primitive": r.get("comm_primitive", "NONE"),
        "w_action": float(r.get("w_action", 1.0)),
        "w_msg": float(r.get("w_msg", 1.0)),
        "key": bool(r.get("key", False)),
        "response": bool(r.get("response", False)),
        "is_counterfactual": bool(r.get("is_counterfactual", False)),
        "is_silent_negative": bool(r.get("is_silent_negative", False)),
        "negative_type": r.get("negative_type"),
        "unlabelled_msg": r.get("unlabelled_msg"),
        "unlabelled_reason": r.get("unlabelled_reason"),
        "teacher_p_speak": r.get("teacher_p_speak"),
        "repeat": int(r.get("repeat", 1)),
    }


def _build_prefix_step(first_row: dict[str, Any], prev_step: dict[str, Any] | None, mode: str) -> dict[str, Any] | None:
    """Build the 1-step prefix turn so chunk step 0 has `history=1` (4 images in active window)."""
    if prev_step is not None:
        return dict(prev_step)
    r = apply_baseline_mode(first_row, mode)
    hist = r.get("history") or []
    if not hist:
        return None
    h = hist[-1]
    return {
        "t": int(h.get("t", int(r.get("t", 1)) - 1)),
        "global_image": h.get("global_image") or h.get("image"),
        "ego_image": h.get("ego_image"),
        "image": h.get("image") or h.get("global_image"),
        "extra": h.get("extra", ""),
        "action": h.get("action", ccg10.ccg10_string(0)),
        "ccg10_id": h.get("ccg10_id", ccg10.parse_ccg10_id(h.get("action", ""))),
        "cot": h.get("cot"),
        "msg": h.get("msg"),
    }


def pack_trajectories(
    rows: Sequence[dict[str, Any]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    history_window: int = DEFAULT_HISTORY_WINDOW,
    mode: str = "sema",
    require_ccg10: bool = True,
    allow_holdout: bool = False,
    prompt_style: str | None = None,
) -> list[dict[str, Any]]:
    """Group per-step samples into chunks of contiguous steps (`M=16` steps/chunk).

    Each chunk contains:
      - `prefix_steps`: up to `history_window` (default 1) preceding context turns (no loss) so
        step 0 of the chunk immediately forms a 4-image window `[Global_{t-1}, Ego_{t-1}, Global_t, Ego_t]`.
      - `steps`: up to `chunk_size` (default 16) contiguous training turns; each turn appends
        exactly one uniform `[Global_k, Ego_k]` pair (204 visual tokens).
    A chunk is a unit of storage and of the loss. train_sft.chunk_windows gives the model one sequence per step, which holds
    the `history_window` turns before it and nothing older.
    `prompt_style` replaces the system prompt style of the rows (default: what the rows say, else "v3").
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if history_window < 0:
        raise ValueError("history_window must be >= 0")
    if mode not in BASELINE_MODES:
        raise ValueError(f"unknown baseline mode: {mode!r}")

    # Group by (level, episode, role, twin_id, twin_branch)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        _assert_not_holdout(int(row["level"]), allow_holdout=allow_holdout)
        key = (
            int(row["level"]),
            str(row.get("episode", "ep")),
            str(row["role"]),
            row.get("twin_id"),
            row.get("twin_branch"),
        )
        groups[key].append(row)

    chunks: list[dict[str, Any]] = []
    for (level, episode, role, twin_id, twin_branch), grp in sorted(groups.items(), key=lambda kv: str(kv[0])):
        grp_sorted = sorted(grp, key=lambda r: int(r.get("t", 0)))
        # Split into contiguous step runs (t increments by 1)
        runs: list[list[dict[str, Any]]] = []
        cur_run: list[dict[str, Any]] = []
        for r in grp_sorted:
            t_val = int(r.get("t", 0))
            if cur_run and t_val != int(cur_run[-1].get("t", 0)) + 1:
                runs.append(cur_run)
                cur_run = []
            cur_run.append(r)
        if cur_run:
            runs.append(cur_run)

        chunk_idx = 0
        versions = {r.get("image_version") for r in grp}
        if len(versions) > 1:
            raise ValueError(f"level {level}, {episode}, {role}: pictures of different versions in one episode: {versions}")
        texts = {r.get("cot_version") for r in grp}
        if len(texts) > 1:
            raise ValueError(f"level {level}, {episode}, {role}: CoT of different versions in one episode: {texts}")
        told = {r.get("message_version") for r in grp}
        if len(told) > 1:
            raise ValueError(f"level {level}, {episode}, {role}: messages of different versions in one episode: {told}")
        for run in runs:
            canon_steps = [_canonicalize_step(r, mode, require_ccg10=require_ccg10) for r in run]
            for start in range(0, len(canon_steps), chunk_size):
                seg = canon_steps[start:start + chunk_size]
                prefix_steps: list[dict[str, Any]] = []
                if history_window > 0:
                    if start > 0:
                        prefix_steps = [dict(s) for s in canon_steps[max(0, start - history_window):start]]
                    else:
                        p0 = _build_prefix_step(run[0], None, mode)
                        if p0 is not None:
                            prefix_steps = [p0]

                has_dual = all(bool(s.get("global_image") and s.get("ego_image")) for s in seg)
                imgs_per_turn = 2 if has_dual else 1
                active_window_images = imgs_per_turn * (1 + history_window)
                cid_suffix = f"/{twin_id}_{twin_branch}" if twin_id else ""
                chunks.append({
                    "chunk_id": f"L{level:02d}/{episode}{cid_suffix}/{role}/c{chunk_idx:03d}",
                    "schema_version": "v3.1_packed",
                    "level": level,
                    "episode": episode,
                    "role": role,
                    "twin_id": twin_id,
                    "twin_branch": twin_branch,
                    "baseline_mode": mode,
                    "comm_prompt": mode == "sema",
                    "chunk_size": len(seg),
                    "max_chunk_size": chunk_size,
                    "history_window": history_window,
                    "dual_scale": has_dual,
                    "images_per_turn": imgs_per_turn,
                    "active_window_images": active_window_images,
                    "prefix_steps": prefix_steps,
                    "steps": seg,
                    "t_start": seg[0]["t"],
                    "t_end": seg[-1]["t"],
                    "mirror": bool(run[start].get("mirror", False)),
                    "prompt_style": prompt_style or run[start].get("prompt_style", "v3"),
                    "image_version": grp[0].get("image_version"),
                    "cot_version": grp[0].get("cot_version"),
                    "message_version": grp[0].get("message_version"),
                    "not_for_training": any(bool(r.get("not_for_training")) for r in run),
                })
                chunk_idx += 1

    return chunks


# ------------------------------------------------------------------ tar archiver (backwards-compatible)

def referenced(version_dir: Path) -> list[str]:
    """Collect all image paths referenced by legacy or v3.1 (including packed) JSONL files."""
    imgs: set[str] = set()
    candidates = [version_dir / name for name in JSONL_CANDIDATES if (version_dir / name).exists()]
    # Also scan any other .jsonl in version_dir
    seen = {p.resolve() for p in candidates}
    for p in sorted(version_dir.glob("*.jsonl")):
        if p.resolve() not in seen:
            candidates.append(p)
    for p in candidates:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            if "steps" in s and isinstance(s["steps"], list):
                for st in (s.get("prefix_steps") or []) + s["steps"]:
                    imgs.update(_step_images(st))
                continue
            cur = s.get("current") or {}
            imgs.update(_step_images(cur))
            for h in s.get("history") or []:
                imgs.update(_step_images(h))
    return sorted(imgs)


def _resize_jpeg(rel: str, height: int, quality: int) -> tuple[str, bytes]:
    from PIL import Image

    src = Path(rel) if Path(rel).is_absolute() else (ROOT / rel)
    im = Image.open(src).convert("RGB")
    if im.height > height:
        w = max(1, round(im.width * height / im.height))
        im = im.resize((w, height), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return rel, buf.getvalue()


def write_packed_jsonl(
    rows: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    history_window: int = DEFAULT_HISTORY_WINDOW,
    mode: str = "sema",
    require_ccg10: bool = True,
    prompt_style: str | None = None,
) -> list[dict[str, Any]]:
    chunks = pack_trajectories(
        rows,
        chunk_size=chunk_size,
        history_window=history_window,
        mode=mode,
        require_ccg10=require_ccg10,
        prompt_style=prompt_style,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    return chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version_dir", nargs="?", default=str(ROOT / "results/sft/v1"))
    ap.add_argument("--height", type=int, default=0,
                    help="pre-downscale frames to this height (leave 0 for v3.1 native 448x320 / 256x256)")
    ap.add_argument("--quality", type=int, default=88, help="JPEG quality when --height is set (default 88)")
    ap.add_argument("--out", default=None, help="output tar path (default: <version_dir>_pack.tar)")
    ap.add_argument("--pack-chunks", action="store_true",
                    help="pack per-step jsonl rows into M-step multi-turn trajectory chunks")
    ap.add_argument("--input-jsonl", nargs="+", default=None,
                    help="source jsonls for --pack-chunks (default: stage1_main.jsonl and stage1_twins.jsonl, else msg.jsonl)")
    ap.add_argument("--prompt-style", choices=("full", "compact", "v3"), default="v3",
                    help="system prompt of the chunks; the model must be served with the same one")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="steps per packed chunk (default 16)")
    ap.add_argument("--history-window", type=int, default=DEFAULT_HISTORY_WINDOW, help="prefix context turns (default 1)")
    ap.add_argument("--mode", choices=BASELINE_MODES, default="sema")
    ap.add_argument("--all-modes", action="store_true", help="emit packed jsonls for sema, no_comm, equal_compute_no_comm")
    ap.add_argument("--allow-smoke-data", action="store_true",
                    help="SMOKE RUNS ONLY: pack rows marked not_for_training; the chunks keep the mark, and train_sft.py refuses them")
    ap.add_argument("--no-tar", action="store_true", help="skip writing tarball when using --pack-chunks")
    a = ap.parse_args(argv)
    vdir = Path(a.version_dir) if Path(a.version_dir).is_absolute() else (ROOT / a.version_dir).resolve()

    if a.pack_chunks:
        stage1 = [p for p in (vdir / "stage1_main.jsonl", vdir / "stage1_twins.jsonl") if p.exists()]
        srcs = [Path(p) for p in a.input_jsonl] if a.input_jsonl else (stage1 or [vdir / "msg.jsonl"])
        rows = [json.loads(line) for src in srcs for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
        marked = sum(bool(r.get("not_for_training")) for r in rows)
        if marked and not a.allow_smoke_data:
            raise SystemExit(f"{marked} of {len(rows)} rows are smoke-run data (not_for_training); nothing was packed")
        print(f"packing {', '.join(p.name for p in srcs)}", flush=True)
        modes = BASELINE_MODES if a.all_modes else (a.mode,)
        for m in modes:
            out_j = vdir / f"packed_{m}.jsonl"
            chunks = write_packed_jsonl(rows, out_j, chunk_size=a.chunk_size, history_window=a.history_window, mode=m,
                                        prompt_style=a.prompt_style)
            print(f"packed {len(rows)} steps -> {len(chunks)} chunks ({m}) -> {out_j}", flush=True)
        if a.no_tar:
            return 0

    out = Path(a.out) if a.out else (vdir.parent / f"{vdir.name}_pack.tar")
    imgs = referenced(vdir)
    with tarfile.open(out, "w") as tf:
        for p in sorted(vdir.iterdir()):
            if p.is_file() and p.suffix in (".jsonl", ".json", ".md"):
                arc = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name
                tf.add(p, arcname=arc)
        if a.height > 0:
            workers = min(8, os.cpu_count() or 4)
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                for i, (rel, data) in enumerate(
                        pool.map(lambda r: _resize_jpeg(r, a.height, a.quality), imgs)):
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                    if i % 5000 == 0:
                        print(f"{i}/{len(imgs)}", flush=True)
        else:
            for i, rel in enumerate(imgs):
                src = Path(rel) if Path(rel).is_absolute() else (ROOT / rel)
                tf.add(src, arcname=rel)
                if i % 5000 == 0:
                    print(f"{i}/{len(imgs)}", flush=True)
    print(f"{len(imgs)} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
