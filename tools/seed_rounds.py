"""The seeds that are played once, and the files of the first round (docs/ARCHITECTURE_V3.md §4.1).

Every seed from CLOSED_FROM on belongs to a choice of levels or to a final test. Four stretches are spent or promised:

  1_300_000_000  choice of conflict-set-v1          spent
  1_400_000_000  first choice of conflict-set-v2    spent
  1_500_000_000  first final test                   spent, result FAIL
  1_600_000_000  second choice: level 15 alone      once, with selection2_approved.json
  1_700_000_000  second final test                  once, with final_test2_approved.json

Nothing else may play them: every way into a scenario or a game calls `guard`. Only stage05_conflict_set.py and stage05_bench.py open a stretch
(`opened`), after the approval has been checked and the record written. A spent stretch is never opened again.

The files of the first round stay as they are: the two programs write other names and refuse to start when one of these has changed.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

CLOSED_FROM = 1_300_000_000
SPENT = (1_300_000_000, 1_400_000_000, 1_500_000_000)
SELECTION2, TEST2 = 1_600_000_000, 1_700_000_000
REJUDGED = (15,)                                           # the level whose four families were trained anew after the first final test
FOLDER = Path("experiments") / "stage05"
FIRST_LIST, FIRST_CHANNEL, FIRST_REPORT = "conflict_set.json", "conflict_set_channel.json", "oracle_delta.json"
FIRST_FILES = {
    FIRST_LIST: "3f8bf78de443d586d0799444d35d525b73e89841e0ea9153fc758a495752fba9",
    "conflict_set_raw.json": "b6206723cad3a41f4a123ab09bc3a396dc5d7d04162fe42ba107a960d31d9e93",
    FIRST_CHANNEL: "311d6f3c3f2162f6cebca2f2e2734302e60e3c371818b6af9fad15668f6c4769",
    "selection_approved.json": "3b56eb44a76acfd1cb13a424cf3cd27ddb44cfec8a5a52026a38c60532d29b63",
    "selection_seeds_opened.json": "3732014348c58cb911302a97ee9c11ed467adacde18dbd36ac9af08ea3705ea5",
    "selection_channel_opened.json": "189be62dfcf51c9eb606411f109730510c4f2e65a41ab25e2f9a7db8a822600d",
    "final_test_approved.json": "3c7d857b5e435b65d011c518401ab949093a346af6ad9305c0c3211e842a2b43",
    "test_seeds_opened.json": "dc49bb6a3ddd99c17a400b3b4be48a95960c473184f0653d6c3f9f4f7015e8ec",
    "episodes.json": "9a98b0da064bc278cd7e2ed449107340da91cf02cb87e17bc6cd379c5e1a2eae",
    FIRST_REPORT: "cf5d776ad4adebdbb4aca95f31bc456f070aaf59c74ffec80c1f97d6ba9c6cca",
    "oracle_delta.md": "a765ce12084525f4e9dd28728a3a1831ed02bcbcdd1c87083088d56e66d26795",
}
_open: list[range] = []


def guard(seed: int | None) -> int | None:
    """The seed itself. Raises for one that is played once, unless its stretch is open now."""
    if seed is not None and int(seed) >= CLOSED_FROM and not any(int(seed) in r for r in _open):
        raise RuntimeError(f"seed {seed} belongs to a choice of levels or to a final test (tools/seed_rounds.py): it is played once, by those programs")
    return seed


@contextmanager
def opened(seed0: int, pairs: int) -> Iterator[None]:
    """`seed0` ... `seed0 + pairs - 1` may be played inside. Only after the approval was checked and the record written."""
    if seed0 not in (SELECTION2, TEST2):
        raise RuntimeError(f"the seeds from {seed0} are spent or were never set aside")
    r = range(seed0, seed0 + pairs)
    _open.append(r)
    try:
        yield
    finally:
        _open.remove(r)


def refuse_first(paths: Iterable[Path], root: Path) -> None:
    """Raises if one of the files to be written is one of the first round."""
    kept = {(root / FOLDER / name).resolve() for name in FIRST_FILES}
    hit = [Path(p).name for p in paths if Path(p).resolve() in kept]
    if hit:
        raise RuntimeError(f"{', '.join(hit)}: of the first round, never written again; use another --out")


def first_kept(root: Path) -> None:
    """Raises unless every file of the first round is there, byte for byte."""
    for name, want in FIRST_FILES.items():
        f = root / FOLDER / name
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != want:
            raise RuntimeError(f"{FOLDER / name} of the first round is gone or changed: put it back from git")


def read_first(name: str, root: Path) -> dict[str, Any]:
    text = (root / FOLDER / name).read_bytes()
    if hashlib.sha256(text).hexdigest() != FIRST_FILES[name]:
        raise RuntimeError(f"{FOLDER / name} is not the file of the first round")
    return json.loads(text)
