"""Are two Stage 1 or DAgger folders the same data? Every row field by field, every picture that a row names byte by byte.

    python tools/compare_datasets.py <folder> <other folder> --out same.json

Made for a run with pictures against the same run recorded and drawn later (render_records.py). Episodes that only one of them has are listed and
left out: with several pages the last ones depend on who was faster. Paths are compared below the folder. Exit code 1 at any difference.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import tape  # noqa: E402

VIEWS = ("global_image", "ego_image")


def load(folder: Path) -> dict[str, dict[str, Any]]:
    """Name of a line -> the line, its paths below $F."""
    out = {}
    files = [folder / n for n in ("stage1_main.jsonl", "stage1_twins.jsonl", "twins_manifest.jsonl")] + sorted(folder.glob("dagger_r?.jsonl"))
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else ():
            r = tape._moved(json.loads(line), tape.name_of(folder), tape.FRAMES)
            key = r.get("id") or f"manifest/{r['twin_id']}"
            if key in out:
                raise SystemExit(f"{folder}: two lines named {key}")
            out[key] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs=2)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    x, y = (load(f.resolve()) for f in a.folders)
    episodes = [{r["episode"] for r in d.values()} for d in (x, y)]
    both = episodes[0] & episodes[1]
    x, y = ({k: r for k, r in d.items() if r["episode"] in both} for d in (x, y))
    bad = [f"only in one: {k}" for k in sorted(set(x) ^ set(y))]
    bad += [f"{k}: {[f for f in {*x[k], *y[k]} if json.dumps(x[k].get(f)) != json.dumps(y[k].get(f))] or 'order of the fields'}"
            for k in sorted(set(x) & set(y)) if json.dumps(x[k]) != json.dumps(y[k])]
    pictures = {h[v] for d in (x, y) for r in d.values() if "current" in r for h in (r["current"], *r["history"]) for v in VIEWS}
    size = 0
    for p in sorted(pictures):
        files = [ROOT / (tape.name_of(f) + p[len(tape.FRAMES):]) for f in a.folders]
        data = [f.read_bytes() if f.exists() else None for f in files]
        size += len(data[0] or b"")
        if data[0] is None or data[0] != data[1]:
            bad.append(f"picture {p}: {'missing' if None in data else 'other bytes'}")
    rows = [r for r in x.values() if "current" in r]
    res = {"same": not bad and bool(rows), "differences": len(bad), "examples": bad[:10], "episodes": sorted(both), "only_in_one": sorted(episodes[0] ^ episodes[1]),
           "rows": len(rows), "rows_by_level": dict(sorted(Counter(f"L{r['level']:02d}" for r in rows).items())),
           "twin_rows": sum(r["is_counterfactual"] for r in rows), "twin_pairs": len(x) - len(rows), "pictures": len(pictures), "picture_mb": round(size / 2**20, 1)}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["same"] else 1


if __name__ == "__main__":
    sys.exit(main())
