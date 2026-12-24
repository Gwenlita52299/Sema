"""Run one step of the Stage 2 smoke run (scripts/smoke_stage2.sh) and write down what it cost.

    python tools/smoke_step.py --run results/smoke_stage2/cpu-tiny --name pack --after stage1 -- python tools/pack_sft.py ...

The output of the command goes to `<run>/logs/<name>.log` as well. `<run>/steps/<name>.json` holds command, exit code, wall
time and the peak memory of the whole process tree. A step that ended with 0 is skipped if its command is unchanged and no
step named in `--after` has run since, so an interrupted run continues where it stopped.

With `--serve "<command>" --health <url>` a server runs next to the command: started first, stopped at the end, included in
the memory. Its output goes to `<run>/logs/<name>.serve.log`.
"""
from __future__ import annotations

import argparse
import json
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil


def tree_memory(root: psutil.Process) -> int:
    """Memory of the process and everything it started. PSS where the system has it: the browser's processes share a lot."""
    total = 0
    try:
        procs = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    for p in procs:
        try:
            total += getattr(p.memory_full_info(), "pss", 0) or p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return total


def up_to_date(record: Path, cmd: list[str], after: list[Path]) -> bool:
    if not record.exists():
        return False
    rec = json.loads(record.read_text(encoding="utf-8"))
    if rec.get("exit") != 0 or rec.get("cmd") != cmd:
        return False
    for dep in after:
        if not dep.exists() or json.loads(dep.read_text(encoding="utf-8"))["ended_at"] > rec["started_at"]:
            return False
    return True


def start_server(cmd: str, health: str, log: Path, timeout: float = 600.0) -> subprocess.Popen:
    try:
        urllib.request.urlopen(health, timeout=2).close()
    except OSError:
        pass
    else:
        raise SystemExit(f"[smoke] something else already answers at {health}; choose another port")
    with log.open("wb") as out:
        srv = subprocess.Popen(shlex.split(cmd), stdout=out, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while True:
        if srv.poll() is not None:
            raise SystemExit(f"[smoke] the server ended with {srv.returncode}, see {log}")
        try:
            with urllib.request.urlopen(health, timeout=2):
                return srv
        except OSError:
            pass
        if time.monotonic() - t0 > timeout:
            stop_server(srv)
            raise SystemExit(f"[smoke] no answer from {health} after {timeout:.0f} s, see {log}")
        time.sleep(0.5)


def stop_server(srv: subprocess.Popen) -> None:
    srv.terminate()
    try:
        srv.wait(20)
    except subprocess.TimeoutExpired:
        srv.kill()
        srv.wait()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: smoke_step.py --run DIR --name NAME [--after NAME ...] -- command ...")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--after", nargs="*", default=[], help="earlier steps whose output this one reads")
    ap.add_argument("--serve", help="command line of a server that the step needs")
    ap.add_argument("--health", help="URL that answers once the server is ready")
    a = ap.parse_args(argv[:cut])
    if a.serve and not a.health:
        ap.error("--serve needs --health")
    cmd = argv[cut + 1:]
    full = cmd + (["--serve", a.serve] if a.serve else [])
    steps, logs = a.run / "steps", a.run / "logs"
    steps.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    record = steps / f"{a.name}.json"
    if up_to_date(record, full, [steps / f"{d}.json" for d in a.after]):
        print(f"[smoke] {a.name}: done before, skipped", flush=True)
        return 0
    record.unlink(missing_ok=True)
    print(f"[smoke] {a.name}: {' '.join(cmd)}", flush=True)
    started, t0, peak = time.time(), time.monotonic(), 0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that `finally` stops the server as well
    srv = start_server(a.serve, a.health, logs / f"{a.name}.serve.log") if a.serve else None
    ready = round(time.monotonic() - t0, 1)
    p = None
    try:
        with (logs / f"{a.name}.log").open("wb") as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            stop = threading.Event()

            def watch() -> None:
                nonlocal peak
                roots = [psutil.Process(x.pid) for x in (p, srv) if x is not None]
                while not stop.is_set():
                    peak = max(peak, sum(map(tree_memory, roots)))
                    stop.wait(0.25)

            th = threading.Thread(target=watch, daemon=True)
            th.start()
            assert p.stdout is not None
            for line in p.stdout:
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.flush()
            code = p.wait()
            stop.set()
            th.join()
    finally:
        if p is not None and p.poll() is None:             # interrupted
            p.terminate()
        if srv is not None:
            stop_server(srv)
    rec = {"name": a.name, "cmd": full, "exit": code, "seconds": round(time.monotonic() - t0, 1),
           **({"server_start_seconds": ready} if a.serve else {}), "peak_mb": round(peak / 2**20), "started_at": started, "ended_at": time.time()}
    record.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[smoke] {a.name}: exit {code}, {rec['seconds']} s, peak {rec['peak_mb']} MB", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
