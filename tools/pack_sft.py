"""Pack an SFT data version with exactly the frames it references, for a GPU machine (step 4).

    python3 tools/pack_sft.py results/sft/v1                # -> results/sft/v1_pack.tar (raw frames)
    python3 tools/pack_sft.py results/sft/step1 --height 360  # -> ~6x smaller tar, preserves 16:9 aspect ratio

Paths inside the tar are relative to the repo root, so `tar -xf <v>_pack.tar` in a fresh clone of the repo puts the
jsonl files under results/sft/<v>/ and the frames under results/demos/... where the samples expect them.
Stdlib only without --height (Pillow when --height is given). v1 raw: 36,376 frames, ~4.3 GB.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def referenced(version_dir: Path) -> list[str]:
    imgs = set()
    for name in ("msg.jsonl", "nomsg.jsonl"):
        p = version_dir / name
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            if l.strip():
                s = json.loads(l)
                imgs.add(s["current"]["image"])
                imgs.update(h["image"] for h in s["history"])
    return sorted(imgs)


def _resize_jpeg(rel: str, height: int, quality: int) -> tuple[str, bytes]:
    from PIL import Image
    im = Image.open(ROOT / rel).convert("RGB")
    if im.height > height:
        w = max(1, round(im.width * height / im.height))
        im = im.resize((w, height), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return rel, buf.getvalue()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version_dir", nargs="?", default=str(ROOT / "results/sft/v1"))
    ap.add_argument("--height", type=int, default=0,
                    help="pre-downscale frames to this height (preserving aspect ratio, e.g. 360 for Step 1 288p)")
    ap.add_argument("--quality", type=int, default=88, help="JPEG quality when --height is set (default 88)")
    ap.add_argument("--out", default=None, help="output tar path (default: <version_dir>_pack.tar)")
    a = ap.parse_args(argv)
    vdir = (ROOT / a.version_dir).resolve()
    out = Path(a.out) if a.out else (vdir.parent / f"{vdir.name}_pack.tar")
    imgs = referenced(vdir)
    with tarfile.open(out, "w") as tf:
        for p in sorted(vdir.iterdir()):
            if p.is_file() and p.suffix in (".jsonl", ".json", ".md"):
                tf.add(p, arcname=str(p.relative_to(ROOT)))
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
                tf.add(ROOT / rel, arcname=rel)
                if i % 5000 == 0:
                    print(f"{i}/{len(imgs)}", flush=True)
    print(f"{len(imgs)} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
