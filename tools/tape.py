"""Play now, draw later: an episode kept as what was done in the game, small enough for git, from which its pictures can be made anywhere.

Generation (`gen_teacher_data.py --record-only`, `dagger_rewind.py --record-only`) plays through a `TapeEnv`. It draws nothing; it notes every
step, every return to an earlier state, and which picture would have been taken where. `tools/render_records.py` plays that again in the real
game, takes the pictures, and stops at the first step whose physical state is not the one noted.

An episode is a tree of states. A step leads to a new state; a snapshot that is loaded leads back to an old one, and the next step begins a
branch there (twins, DAgger takeovers). Branches that no picture of the dataset lies on are left out of the file.

File `<episode>.json.xz`: one JSON object. `rows` are the samples without what follows from their neighbours (`pack_rows`); they are unpacked
and compared before the file is written, so a file that exists gives the very rows.
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import subprocess
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import ccg10

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1
FRAMES = "$F"                                              # in a record: the folder of the pictures
VIEWS = ("global", "ego")
CHECK_BYTES = 3
SUFFIX = ".json.xz"

# A hash of every number that decides how the physics goes on, unrounded: bodies, joints, characters, doors, devices.
_STATE_JS = """() => { const v = Float64Array.from(window.__semaSnapshot.physics().values, Number), w = new Uint32Array(v.buffer);
  let a = 0xdeadbeef, b = 0x41c6ce57;
  for (let i = 0; i < w.length; i++) { a = Math.imul(a ^ w[i], 2654435761); b = Math.imul(b ^ w[i], 1597334677); a ^= a >>> 15; b ^= b >>> 13; }
  return (a ^ Math.imul(b, 2246822507)) >>> 0; }"""


class Mismatch(RuntimeError):
    """Played again, the game did not go as recorded."""


def state_check(env: Any) -> bytes:
    return int(env._call(_STATE_JS)).to_bytes(4, "big")[:CHECK_BYTES]


@dataclass(frozen=True)
class Later:
    """A picture that was not drawn: what `role` sees in one state of the tape."""
    tape: "TapeEnv"
    node: int
    role: str
    view: str

    def mark(self) -> str:                                 # takes the place of the hash: the same state gives the same picture
        return f"state {self.node} {self.role} {self.view}"


class TapeEnv:
    """A `LiveGameEnv` that notes what is done to it. Everything that changes the state has to go through this object."""

    _OWN = frozenset(("_env", "_check", "nodes", "pictures", "now", "_named", "_ring"))

    def __init__(self, env: Any, check=state_check):
        self._env, self._check = env, check
        self.nodes: list[tuple[int, int, int, bytes]] = [(-1, 0, 0, check(env))]      # parent, both actions, check of the state
        self.pictures: dict[str, tuple[int, str]] = {}     # path without _global.jpg / _ego.jpg -> state, role
        self.now = 0
        self._named: dict[str, int] = {}
        self._ring: deque[int] = deque()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def __setattr__(self, name: str, value: Any) -> None:  # `carried`, the memory of the teacher, belongs to the game's snapshots
        object.__setattr__(self if name in self._OWN else self._env, name, value)

    def step(self, action_fb: int, action_wg: int) -> dict[str, Any]:
        rec = self._env.step(action_fb, action_wg)
        self.nodes.append((self.now, int(action_fb), int(action_wg), self._check(self._env)))
        self.now = len(self.nodes) - 1
        return rec

    def capture_dual_frames(self, role: str) -> tuple[Later, Later]:
        return Later(self, self.now, role, "global"), Later(self, self.now, role, "ego")

    def save_snapshot(self, key: str) -> Any:
        self._named[key] = self.now
        return self._env.save_snapshot(key)

    def load_snapshot(self, key: str) -> bool:
        ok = self._env.load_snapshot(key)
        self.now = self._named[key]
        return ok

    def drop_snapshot(self, key: str) -> None:
        self._env.drop_snapshot(key)
        self._named.pop(key, None)

    def push_ring(self, max_len: int = 20) -> int:
        n = self._env.push_ring(max_len)
        self._ring.append(self.now)
        while len(self._ring) > n:
            self._ring.popleft()
        return n

    def restore_ring(self, steps_ago: int) -> bool:
        ok = self._env.restore_ring(steps_ago)
        if ok:
            self.now = self._ring[len(self._ring) - 1 - int(steps_ago)]
        return ok

    def clear_ring(self) -> None:
        self._env.clear_ring()
        self._ring.clear()


def keep_picture(stem: str, picture: Later) -> None:
    """Called in place of writing the file `<stem>_<view>.jpg`."""
    picture.tape.pictures[stem] = (picture.node, picture.role)


# ------------------------------------------------------------------ the tree of an episode, as chains of steps

def chains_of(nodes: Sequence[tuple[int, int, int, bytes]], pictures: dict[str, tuple[int, str]]) -> dict[str, Any]:
    """The part of the tree that leads to `pictures`. A chain: `at` (chain, steps) where it leaves another one, the actions of its steps, the
    checks of the states they lead to, and `pics`: [steps into the chain, stem, role]."""
    at: dict[int, list] = {}
    for stem, (node, role) in pictures.items():
        at.setdefault(node, []).append([stem, role])
    need = set()
    for node in at:
        while node >= 0 and node not in need:
            need.add(node)
            node = nodes[node][0]
    chains: list[dict[str, Any]] = [{"at": None, "a": "", "c": b"", "pics": []}]
    place = {0: (0, 0)}                                    # state -> chain and steps into it
    for n in sorted(need | {0}):
        if n:
            parent, a, b, check = nodes[n]
            i, k = place[parent]
            if k != len(chains[i]["a"]) // 2:              # the chain went on from there already
                chains.append({"at": [i, k], "a": "", "c": b"", "pics": []})
                i, k = len(chains) - 1, 0
            chains[i]["a"] += f"{a}{b}"
            chains[i]["c"] += check
            place[n] = (i, k + 1)
        i, k = place[n]
        chains[i]["pics"] += [[k, *p] for p in sorted(at.get(n, ()))]   # they come from a set: another order in every process
    return {"start": nodes[0][3].hex(), "chains": [{**c, "c": base64.b64encode(c["c"]).decode(), "pics": _shorten(c["pics"])} for c in chains]}


def _shorten(pics: list[list]) -> list[list]:
    """[k, stem_0007, role] of steps that follow each other -> [k, number of them, 7, stem, role]."""
    runs: list[list] = []
    open_: dict[tuple[str, str], list] = {}
    for k, stem, role in pics:
        name, t = stem[:-len(f"_0000_{role}")], int(stem[:-len(role) - 1][-4:])
        assert stem == f"{name}_{t:04d}_{role}", stem
        run = open_.get((name, role))
        if run and run[0] + run[1] == k and run[2] + run[1] == t:
            run[1] += 1
        else:
            runs.append([k, 1, t, name, role])
            open_[name, role] = runs[-1]
    return runs


def play_chains(env: Any, tree: dict[str, Any], take, check=state_check) -> int:
    """Plays the tree on a fresh `env` and calls `take(role, stems)` in every state that a picture is taken of. Returns the steps played."""
    if check(env).hex() != tree["start"]:
        raise Mismatch("the start is another one")
    chains, steps = tree["chains"], 0
    leave: dict[tuple[int, int], list[int]] = {}
    for i, c in enumerate(chains):
        if c["at"]:
            leave.setdefault(tuple(c["at"]), []).append(i)

    def play(i: int) -> None:
        nonlocal steps
        c = chains[i]
        want = base64.b64decode(c["c"])
        pics: dict[int, dict[str, list[str]]] = {}
        for k, n, t, name, role in c["pics"]:
            for j in range(n):
                pics.setdefault(k + j, {}).setdefault(role, []).append(f"{name}_{t + j:04d}_{role}")
        for k in range(len(c["a"]) // 2 + 1):
            if k:
                env.step(int(c["a"][2 * k - 2]), int(c["a"][2 * k - 1]))
                steps += 1
                if check(env) != want[(k - 1) * CHECK_BYTES:k * CHECK_BYTES]:
                    raise Mismatch(f"chain {i}, step {k} of {len(c['a']) // 2}: the physical state is not the recorded one")
            for role, stems in pics.get(k, {}).items():
                take(role, stems)
            if (i, k) in leave:
                key = f"tape_{i}_{k}"
                env.save_snapshot(key)
                for j in leave[i, k]:
                    play(j)
                    env.load_snapshot(key)
                env.drop_snapshot(key)
                if check(env) != (want[(k - 1) * CHECK_BYTES:k * CHECK_BYTES] if k else check_start(tree, i, want)):
                    raise Mismatch(f"chain {i}, step {k}: another state after coming back from a branch")

    def check_start(tree: dict[str, Any], i: int, _want: bytes) -> bytes:
        if chains[i]["at"] is None:
            return bytes.fromhex(tree["start"])
        up, k = chains[i]["at"]
        return base64.b64decode(chains[up]["c"])[(k - 1) * CHECK_BYTES:k * CHECK_BYTES] if k else check_start(tree, up, b"")

    play(0)
    return steps


# ------------------------------------------------------------------ rows

def past_of(r: dict[str, Any]) -> dict[str, Any]:
    """The history entry that the step of row `r` leaves to the next one."""
    c = r["current"]
    return {"t": r["t"], "global_image": c["global_image"], "ego_image": c["ego_image"], "image": c["image"], "extra": c["extra"], "action": r["action"],
            "ccg10_id": r["ccg10_id"], "msg": r["msg"] or r["unlabelled_msg"], "cot": r["cot"]}


class _Neighbours:
    """The rows before a row that it is told apart from."""

    def __init__(self) -> None:
        self.any: dict[str, Any] | None = None
        self.stream: dict[str, dict] = {}
        self.at: dict[tuple, dict] = {}

    def add(self, r: dict[str, Any]) -> None:
        self.any = self.stream[r["id"][:-5]] = r
        self.at[r["id"][:-5], r["t"]] = r

    # Packed rows: {"=": all fields}, or the fields that differ from the row before; "s": the number of the stream to compare with instead.
    def before(self, stream: str) -> dict[str, Any] | None:
        return self.stream.get(stream, self.any)

    def past(self, how: str, stream: str, r: dict[str, Any]) -> list[dict[str, Any]] | None:
        main = f"L{r['level']:02d}/{r['episode']}/{r['role']}"
        p = self.at.get((stream if how == "own" else main, r["t"] - 1))
        return [past_of(p)] if p else None


def _stem(r: dict[str, Any]) -> str | None:
    """The common part of the paths of a row's two pictures, if they are named as `_save_dual_frames` names them."""
    c, tail = r["current"], f"_{r['t']:04d}_{r['role']}"
    g = c["global_image"]
    stem = g[:-len(tail + "_global.jpg")] if g.endswith(tail + "_global.jpg") else None
    return stem if stem and c == {"global_image": g, "ego_image": f"{stem}{tail}_ego.jpg", "image": g, "extra": c["extra"]} else None


def pack_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out, near = [], _Neighbours()
    for r in rows:
        stream, d = r["id"][:-5], dict(r)
        if r["id"] != f"{stream}/{r['t']:04d}" or r["action"] != ccg10.ccg10_string(r["ccg10_id"]) or _stem(r) is None:
            raise ValueError(f"{r['id']}: not a row that this file can hold")
        how = "" if not r["history"] else next((h for h in ("own", "main") if near.past(h, stream, r) == r["history"]), r["history"])
        d.update(id=stream, action=None, current=[_stem(r), r["current"]["extra"]], history=how)
        prev = near.before(stream)
        if prev is None or list(prev) != list(r):          # another set of fields, or another order
            out.append({"=": d})
        else:
            p = {**prev, "id": prev["id"][:-5], "t": prev["t"] + 1, "action": None, "current": [_stem(prev), prev["current"]["extra"]], "history": "own"}
            diff = {k: v for k, v in d.items() if json.dumps(v) != json.dumps(p[k])}               # json: 1 is not 1.0
            out.append(diff if prev is near.any else {"s": list(near.stream).index(stream), **diff})
        near.add(r)
    return out


def unpack_rows(packed: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    out, near = [], _Neighbours()
    for d in packed:
        if "=" in d:
            r = dict(d["="])
        else:
            prev = near.stream[list(near.stream)[d["s"]]] if "s" in d else near.any
            d = {k: v for k, v in d.items() if k != "s"}
            r = {**prev, "id": prev["id"][:-5], "t": prev["t"] + 1, "action": None, "current": [_stem(prev), prev["current"]["extra"]], "history": "own", **d}
        stream, (stem, extra) = r["id"], r["current"]
        g = f"{stem}_{r['t']:04d}_{r['role']}"
        r.update(id=f"{stream}/{r['t']:04d}", action=ccg10.ccg10_string(r["ccg10_id"]),
                 current={"global_image": f"{g}_global.jpg", "ego_image": f"{g}_ego.jpg", "image": f"{g}_global.jpg", "extra": extra})
        r["history"] = [] if r["history"] == "" else near.past(r["history"], stream, r) if isinstance(r["history"], str) else r["history"]
        near.add(r)
        out.append(r)
    return out


def _moved(x: Any, old: str, new: str) -> Any:
    """Every path below the folder `old` put below `new`."""
    if isinstance(x, str):
        return new + x[len(old):] if x.startswith(old + "/") else x
    if isinstance(x, list):
        return [_moved(v, old, new) for v in x]
    return {k: _moved(v, old, new) for k, v in x.items()} if isinstance(x, dict) else x


# ------------------------------------------------------------------ files

@lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.rstrip()  # noqa: E731
    return {"commit": git("rev-parse", "HEAD"), "changed_files": git("status", "--porcelain", "tools").splitlines()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name_of(path: Path) -> str:
    """A path as the rows have it (`gen_teacher_data._save_dual_frames`)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def start_of(level: int, page_seed: int, conflict: Any, jitter_px: Sequence[float], look: int) -> dict[str, Any]:
    """All that `LivePool.open` needs for the same start, the offsets unrounded."""
    return {"level": level, "page_seed": page_seed, "conflict": conflict.to_dict(), "jitter_px": [float(x) for x in jitter_px], "look": look}


def open_start(pool: Any, page: int, start: dict[str, Any]) -> Any:
    import conflict_scenarios as cs

    conflict = cs.ConflictConfig.from_dict(start["conflict"])
    if json.loads(json.dumps(conflict.to_dict())) != start["conflict"]:
        raise ValueError("the scenario of the record does not come back as it was")
    return pool.open(page, start["level"], start["page_seed"], conflict=conflict, jitter_px=start["jitter_px"], look=start["look"])


def write_record(path: Path, tape: TapeEnv, rows: Sequence[dict[str, Any]], frames: Path, **about: Any) -> int:
    """`rows`: all samples of the episode that are kept, main path first. Returns the size of the file."""
    root = name_of(frames)
    rows = _moved(list(rows), root, FRAMES)
    stems = {h[k][:-len("_global.jpg")] for r in rows for h in (r["current"], *r["history"]) for k in ("global_image",)}
    known = {FRAMES + k[len(root):]: v for k, v in tape.pictures.items()}
    if lost := stems - set(known):
        raise ValueError(f"{path.name}: rows name pictures that were never looked at, e.g. {min(lost)}")
    packed = pack_rows(rows)
    if json.dumps(unpack_rows(packed)) != json.dumps(rows):
        raise AssertionError(f"{path.name}: the rows do not come back as they were")
    body = {"version": VERSION, **about, "code": code_version(), "tree": chains_of(tape.nodes, {s: known[s] for s in stems}), "rows": packed}
    data = lzma.compress(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(), preset=9 | lzma.PRESET_EXTREME)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.rename(path)
    return len(data)


def read_record(path: Path, frames: Path | None = None) -> dict[str, Any]:
    """The record with its rows, their pictures below `frames`."""
    rec = json.loads(lzma.decompress(path.read_bytes()))
    if rec["version"] != VERSION:
        raise ValueError(f"{path} is a record of version {rec['version']}; this code reads {VERSION}")
    rec["rows"] = unpack_rows(rec["rows"])
    if frames is not None:
        rec["rows"] = _moved(rec["rows"], FRAMES, name_of(frames))
    return rec
