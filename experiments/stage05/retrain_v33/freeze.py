"""Freezes teachers_v33: checks that the 96 runs are all there and were trained as planned, then writes SHA256SUMS over every file.
Prints no win rates. `--check` only compares. Run from the root: python experiments/stage05/retrain_v33/freeze.py [--check]"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parent / "teachers_v33"
FAMILIES = ("no_comm_mlp", "no_comm_gru", "oracle_comm", "oracle_comm_gru")
END = (".pt", ".raw.pt", ".last.pt", ".json", ".episodes.json.gz", ".done")
LEVELS = [lv for lv in range(1, 33) if lv not in (10, 13, 14, 18, 22, 25, 29, 32)]
LONG = (15, 16, 23)

rows = [json.loads(x) for side in ("downstream", "retraining") for x in (HERE / f"runs_{side}.jsonl").read_text().splitlines()]
start = {(r["level"], r["family"]): r for r in rows if r["event"] == "start"}
starts, done = (Counter((r["level"], r["family"]) for r in rows if r["event"] == e) for e in ("start", "done"))
want = {(lv, f) for lv in LEVELS for f in FAMILIES}
assert set(done) == want and set(done.values()) == {1}, (want - set(done), [k for k, n in done.items() if n > 1])
assert {(r["seed"], r["commit"]) for r in start.values()} == {(0, "2a472c5b58063dc424eb31530818ec5e0cb44f6a")}
assert all(r["steps"] == (3_840_000 if lv in LONG else 1_280_000) for (lv, _), r in start.items())
print("96 runs, each finished once; started again after a crash:", [k for k, n in starts.items() if n > 1] or "none")
files = sorted(p for p in T.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".") and "__pycache__" not in p.parts)
assert {str(p.relative_to(T)) for p in files if p.parent.name in FAMILIES} == {f"{f}/level_{lv:02d}{e}" for lv, f in want for e in END}
for f in ("view", "skill"):
    assert all((T / f / f"level_{lv:02d}.pt").exists() for lv in LEVELS) or f == "skill", f
text = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(T)}\n" for p in files)
if "--check" in sys.argv:
    assert (T / "SHA256SUMS").read_text() == text, "differs"
    print("SHA256SUMS agrees,", len(files), "files")
else:
    (T / "SHA256SUMS").write_text(text)
    print("written,", len(files), "files", Counter(p.parent.name for p in files))
