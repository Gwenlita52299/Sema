"""Record teacher episodes for hours on a machine that may vanish: keep the generator going, and commit and push what it has made.

    python tools/record_run.py --out experiments/stage1_v33_records/main -- --teacher-ckpt $TEACHERS --pages 4 --seed 0 --no-extra-steps \\
        --target-steps 250000 --target-twins 5000 --max-twins-per-episode 16 --max-twin-share-per-level 0.15

What stands behind `--` goes to gen_teacher_data.py, which gets `--record-only --out <out>` as well. If it ends with an error it is started again
(it goes on from where it was), at most `--restarts` times. Every `--every` seconds, and at the end, <out> is committed and pushed to the branch
that is checked out. On a new machine: clone, check out the branch, give the same command.

If two saves in a row do not get to the remote, or one cannot be committed, a banner goes to the terminal at every save until one does; the
generator plays on and nothing is lost that stays on this disk. The exit code is then 4, unless a later save did get through.
`python tools/record_run.py --out <out> --status` tells how it stands, also while it runs: 0 all well, 4 look at it.

<log> (default results/record_run/<name>, not in git) holds generator.log, events.jsonl and memory.csv: one line a minute with the memory of the
generator and its browsers, their number, the episodes made and the free disk.
"""
from __future__ import annotations

import argparse
import calendar
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
NEVER = ("main", "master")


def git(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, input=stdin, timeout=600)   # a push that hangs counts as failed


def not_committed(rel: str) -> list[str]:
    """Episodes that the committed log calls recorded and whose record is not in the same commit."""
    files = set(git("ls-tree", "-r", "--name-only", "HEAD", "--", f"{rel}/").stdout.splitlines())
    rows = [json.loads(x) for x in git("show", f"HEAD:{rel}/episodes.jsonl").stdout.splitlines()]
    return [r["episode"] for r in rows if r.get("record_bytes") and f"{rel}/records/{r['episode']}.json.xz" not in files] + \
        ([] if f"{rel}/run.json" in files or not rows else ["run.json"])


def save(out: Path, trailers: list[str], push: bool) -> dict[str, Any]:
    """Commit and push `out`. The log goes into the index before the records: a record is written before its line, so every line that is
    committed has its record, and after a loss of the machine no episode is taken for done that is not there."""
    lines = len((out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()) if (out / "episodes.jsonl").exists() else 0
    with (ROOT / ".git" / "record_run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rel = str(out.resolve().relative_to(ROOT))
        other = [f for f in git("diff", "--cached", "--name-only").stdout.splitlines() if not f.startswith(rel + "/")]
        if other:
            return {"saved": False, "why": f"other files are staged: {other[:3]}"}
        # Named one by one: in this repository `git add <dir> ":!*.part"` (git 2.43) passes over the new files and ends with 0. Not so in a small
        # repository; why is not known, so what was committed is looked at below.
        for names in ([out / "episodes.jsonl"] if lines else [],
                      [p for p in sorted(out.rglob("*")) if p.is_file() and p.suffix != ".part" and p != out / "episodes.jsonl"]):
            if names and (r := git("add", "--pathspec-from-file=-", stdin="\n".join(str(p.resolve().relative_to(ROOT)) for p in names))).returncode:
                return {"saved": False, "why": r.stderr.strip()[-300:]}
        if git("diff", "--cached", "--quiet").returncode:
            r = git("commit", "-q", "-m", f"Records: {lines} episodes played in {rel}", *(x for t in trailers for x in ("--trailer", t)))
            if r.returncode:
                return {"saved": False, "why": (r.stdout + r.stderr).strip()[-300:]}
        if lines and (gone := not_committed(rel)):
            return {"saved": False, "why": f"the commit has no record of {len(gone)} episodes, e.g. {gone[0]}"}
        res = {"saved": True, "episodes": lines, "commit": git("rev-parse", "--short", "HEAD").stdout.strip()}
        if push:
            branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            for wait in (0, 5, 15, 45):
                time.sleep(wait)
                if not (r := git("push", "-q", "-u", "origin", branch)).returncode:
                    return {**res, "pushed": True}
            res.update(pushed=False, why=r.stderr.strip()[-300:])
        return res


def unsaved(saves: list[dict[str, Any]]) -> str | None:
    """Why somebody has to look, from the saves so far: the last one could not be committed, or the last two were not pushed."""
    if saves and not saves[-1]["saved"]:
        return f"NOT COMMITTED: {saves[-1].get('why')}"
    failed = 0
    for x in reversed(saves):
        if x["saved"] and x.get("pushed") is not False:
            break
        failed += 1
    return f"NOT PUSHED, {failed} times in a row: {saves[-1].get('why')}" if failed >= 2 else None


def status(log: Path, every: float) -> int:
    events = [json.loads(x) for x in (log / "events.jsonl").read_text(encoding="utf-8").splitlines()] if (log / "events.jsonl").exists() else []
    if not events:
        print(f"{log}: nothing was started")
        return 4
    saves = [e for e in events if e["event"] == "saved"]
    since = [e for e in events if e["event"] == "started" or e["event"] == "saved"][-1]
    age = time.time() - calendar.timegm(time.strptime(since["at"], "%Y-%m-%dT%H:%M:%SZ"))
    why = unsaved(saves)
    if not why and not events[-1].get("last"):
        with (log / "lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                why = "it does not run any more, and did not end by itself: give the same command again"
            except BlockingIOError:
                why = f"no save for {age / 60:.0f} minutes" if age > 1.5 * every else None
    print(json.dumps({"ok": not why, "why": why, "last_save": saves[-1] if saves else None}, ensure_ascii=False))
    return 4 if why else 0


class Family:
    """A process and all it ever started: browsers put themselves into sessions of their own and can outlive a parent that was killed."""

    def __init__(self, pid: int):
        self.root, self.seen = psutil.Process(pid), {}

    def look(self) -> list[psutil.Process]:
        try:
            for p in (self.root, *self.root.children(recursive=True)):
                self.seen[p.pid, p.create_time()] = p
        except psutil.NoSuchProcess:
            pass
        return [p for p in self.seen.values() if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]

    def end(self) -> int:
        left = self.look()
        for p in left:
            try:
                p.kill()                                   # psutil compares the start time: never another process with the same number
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(left, 10)
        return len(left)


def measure(procs: list[psutil.Process]) -> dict[str, int]:
    mb = {"python_mb": 0, "browser_mb": 0, "other_mb": 0, "browser_processes": 0, "processes": 0}
    for p in procs:
        try:
            name, pss = p.name(), p.memory_full_info().pss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        kind = "python" if "python" in name else "browser" if "chrom" in name or "headless" in name else "other"
        mb[f"{kind}_mb"] += pss // 2**20
        mb["browser_processes"] += kind == "browser"
        mb["processes"] += 1
    return mb


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--every", type=float, default=1800, help="seconds between two commits")
    ap.add_argument("--for", dest="limit", type=float, help="stop after so many seconds; the same command goes on later")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--trailer", action="append", default=[], help="for the commit messages")
    ap.add_argument("--status", action="store_true", help="start nothing; exit code 4 if somebody has to look")
    ap.add_argument("generator", nargs=argparse.REMAINDER, help="-- and the arguments of gen_teacher_data.py")
    a = ap.parse_args(argv)
    if a.status:
        return status(a.log or ROOT / "results" / "record_run" / a.out.name, a.every)
    gen = a.generator[1:] if a.generator[:1] == ["--"] else a.generator
    if not gen or any(x.split("=")[0] in ("--out", "--record-only") for x in gen):
        raise SystemExit("give the arguments of gen_teacher_data.py behind --, without --out and --record-only")
    out = a.out if a.out.is_absolute() else ROOT / a.out
    if git("check-ignore", "-q", str(out / "run.json")).returncode == 0:
        raise SystemExit(f"{out} is ignored by git")
    if (branch := git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()) in (*NEVER, "HEAD"):
        raise SystemExit(f"on {branch}: check out a branch for the records first")
    log = a.log or ROOT / "results" / "record_run" / out.name
    log.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    # Held by the generator too: if only this process is killed, the generator plays on, and a second one must not write to the same files.
    lock = (log / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out} is being written: another record_run.py runs, or its generator still does (ps aux | grep gen_teacher_data)") from None

    def event(**kw: Any) -> None:
        line = json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw}, ensure_ascii=False)
        print(line, flush=True)
        with (log / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    saves: list[dict[str, Any]] = []

    def keep(**kw: Any) -> None:
        try:
            saves.append(save(out, a.trailer, not a.no_push))
        except Exception as exc:  # noqa: BLE001 - whatever git or the disk does, the generator plays on
            saves.append({"saved": False, "why": f"{type(exc).__name__}: {exc}"[-300:]})
        event(event="saved", **kw, **saves[-1])
        if why := unsaved(saves):
            bar = "!" * 100
            print(f"\a\n{bar}\n!!  {out.name}: {why}\n!!  The generator plays on. The records are only on this machine: repair this before it goes away.\n{bar}\n",
                  file=sys.stderr, flush=True)

    stop = False

    def on_signal(*_: Any) -> None:
        nonlocal stop
        stop = True

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, on_signal)
    command = [sys.executable, str(ROOT / "tools" / "gen_teacher_data.py"), *gen, "--record-only", "--out", str(a.out)]
    t0 = saved = time.time()
    code: int | None = None
    for n in range(a.restarts + 1):
        with (log / "generator.log").open("a", encoding="utf-8") as f:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
        family, minute = Family(proc.pid), 0.0
        event(event="started", run=n, pid=proc.pid)
        while proc.poll() is None and not stop:
            now = time.time()
            if a.limit and now - t0 >= a.limit:
                stop = True
            alive = family.look()
            if now - minute >= 60:
                minute = now
                row = {"seconds": round(now - t0), "run": n, **measure(alive),
                       "episodes": sum(1 for _ in (out / "episodes.jsonl").open()) if (out / "episodes.jsonl").exists() else 0,
                       "free_gb": round(shutil.disk_usage(out).free / 2**30, 1)}
                new = not (log / "memory.csv").exists()
                with (log / "memory.csv").open("a") as f:
                    f.write((",".join(row) + "\n" if new else "") + ",".join(map(str, row.values())) + "\n")
            if now - saved >= a.every:
                saved = now
                keep()
            time.sleep(1)
        code = proc.poll()
        event(event="stopped" if stop else "ended", run=n, code=code, processes_left=family.end())
        proc.wait()
        if stop or code == 0:
            break
    keep(last=True)
    if unsaved(saves) or not saves[-1]["saved"] or saves[-1].get("pushed") is False:
        return 4
    return 0 if stop or code == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
