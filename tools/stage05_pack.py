"""Copy finished Stage 0.5 runs in half precision into the repository, or back.

  .venv/bin/python tools/stage05_pack.py                 # checkpoints/stage05_r2 -> experiments/stage05/teachers
  .venv/bin/python tools/stage05_pack.py --restore       # the other way; tools/stage05_train.py --all then goes on from there

The files keep their format: TeacherPolicy.from_checkpoint reads them as they are. Of the skills only the .raw.pt is
kept, which is what others start from; `view` keeps the .pt as well. The families keep the selected and the final weights and every game
of the confirmation stage. Each finished seed of `view` (view_seeds/) is kept by itself, so that a restart does not repeat it. SHA256SUMS lists all packed files (check with sha256sum -c).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def cast(x, dtype):
    if isinstance(x, dict):
        return {k: cast(v, dtype) for k, v in x.items()}
    return x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "checkpoints" / "stage05_r2")
    ap.add_argument("--packed", type=Path, default=ROOT / "experiments" / "stage05" / "teachers")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    src, dst, dtype = (a.packed, a.runs, torch.float32) if a.restore else (a.runs, a.packed, torch.float16)
    n = 0
    seeds = "view_seeds/s*/view/level_*"
    for done in sorted([*src.glob("*/level_*.done"), *src.glob(f"{seeds}.done")]):
        if done.stat().st_size == 0:  # being written; next time
            continue
        if done.parent.is_symlink():  # a family borrowed from another directory of runs, which packs it itself
            continue
        fam, out = done.parent.name, dst / done.parent.relative_to(src)
        weights = done.with_suffix(".raw.pt" if fam in ("skill", "view") else ".pt")
        target = out / weights.name
        if target.exists() and target.stat().st_mtime >= weights.stat().st_mtime:
            continue
        out.mkdir(parents=True, exist_ok=True)
        torch.save(cast(torch.load(weights, map_location="cpu", weights_only=False), dtype), target)
        last = done.with_suffix(".last.pt")
        if (fam not in ("skill", "view") or "view_seeds" in out.parts) and last.exists():      # the final weights, whatever was selected
            torch.save(cast(torch.load(last, map_location="cpu", weights_only=False), dtype), out / last.name)
        if fam == "view":                                       # with its temperature, for tools/stage05_conflict_set.py
            torch.save(cast(torch.load(done.with_suffix(".pt"), map_location="cpu", weights_only=False), dtype), out / f"{done.stem}.pt")
        for extra in (done, done.with_suffix(".json"), done.with_suffix(".episodes.json.gz")):
            if extra.exists():
                shutil.copy(extra, out / extra.name)
        n += 1
    if not a.restore:
        files = sorted(p for p in [*dst.glob("*/level_*"), *dst.glob(seeds)] if p.is_file())
        (dst / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dst)}\n" for p in files))
    print(f"{n} runs copied to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
