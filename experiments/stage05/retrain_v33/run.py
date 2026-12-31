"""Trains one side of the levels of config.json, four runs at a time. Nothing here can be chosen on the command line but the side and where to publish.

  python experiments/stage05/retrain_v33/run.py --side downstream --publish TREE --branch BRANCH      TREE: a checkout of the session's own branch
  python experiments/stage05/retrain_v33/run.py --print                                               only the 96 commands

Each finished run is copied to TREE, committed and pushed. A run that crashed or was cut short starts again from the beginning with the same seed; every
start and end is a line of runs_<side>.jsonl. Can be started again: what is done is skipped. NO WIN RATES ARE PRINTED OR WRITTEN HERE, and nobody reads
those of the families with a channel (level_XX.json, .done, the log files, the metadata) before the final test: see PLAN.md.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "config.json").read_text())
FILES = (".pt", ".raw.pt", ".last.pt", ".json", ".episodes.json.gz", ".done")
TRIES, SLOTS = 3, 4
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/"


def steps_of(level: int) -> int:
    return C["long_steps"] if level in C["long_levels"] else C["steps"]


def command(level: int, family: str) -> list[str]:
    return ["tools/stage05_train.py", "--level", str(level), "--family", family, "--out", C["out"], "--seed", str(C["seed"]),
            "--init", f"{C['init']}/level_{level:02d}.raw.pt", "--tune-steps", str(steps_of(level)), "--rounds", str(C["rounds"]),
            "--distill-batch", str(C["distill_batch"]), "--mix", *(str(C["mix"][m]) for m in ("none", "mech1", "mech2"))]


def jobs(side: str) -> list[tuple[int, str]]:
    """Longest first. A GRU takes about 1.8 times as long as an MLP."""
    w = lambda j: C["minutes_expected"][str(j[0])] * (1.8 if j[1].endswith("gru") else 1.0)  # noqa: E731
    return sorted(((lv, f) for lv in C["sides"][side] for f in C["families"]), key=lambda j: (-w(j), j))


def git(tree: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True)


def publish(tree: Path, branch: str, session: str, names: list[str], message: str) -> bool:
    with (tree / C["out"] / ".publish.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in names:
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            if ROOT != tree:
                shutil.copy2(ROOT / name, tree / name)
        for k in range(6):                                 # somebody else may hold the index for a moment
            git(tree, "add", "-f", "--", *names)
            done = git(tree, "commit", "-qm", message + TRAILER + session, "--", *names)
            if not done.returncode or not git(tree, "status", "--porcelain", "--", *names).stdout.strip():
                break
            time.sleep(5 * (k + 1))
        for k in range(5):
            if not git(tree, "push", "-q", "origin", f"HEAD:refs/heads/{branch}").returncode:
                return True
            time.sleep(2 ** (k + 1))
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", choices=sorted(C["sides"]))
    ap.add_argument("--publish", type=Path)
    ap.add_argument("--branch")
    ap.add_argument("--session", default="", help="id of the session, for the commit messages")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    if a.print:
        for side in C["sides"]:
            for j in jobs(side):
                print(side, " ".join(command(*j)))
        return 0
    if not (a.side and a.publish and a.branch):
        ap.error("--side, --publish and --branch are needed")
    tree = a.publish.resolve()
    if git(tree, "branch", "--show-current").stdout.strip() != a.branch or a.branch == "main":
        ap.error(f"{tree} is not on {a.branch}")
    commit = git(ROOT, "rev-parse", "HEAD").stdout.strip()
    if git(ROOT, "status", "--porcelain", "--untracked-files=no", "--", "tools", "configs", str(HERE), C["init"]).stdout.strip():
        ap.error("the code differs from its commit")
    out, record = ROOT / C["out"], f"experiments/stage05/retrain_v33/runs_{a.side}.jsonl"
    (tree / C["out"]).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if (tree / record).exists() and not (ROOT / record).exists():
        shutil.copy2(tree / record, ROOT / record)
    only = (out / ".run.lock").open("w")
    fcntl.flock(only, fcntl.LOCK_EX | fcntl.LOCK_NB)       # one at a time
    logs = ROOT / "checkpoints" / "retrain_v33_logs"
    logs.mkdir(parents=True, exist_ok=True)

    def note(**d) -> None:
        line = json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **d})
        with (ROOT / record).open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    name = lambda j: f"{C['out']}/{j[1]}/level_{j[0]:02d}"  # noqa: E731
    todo, tries, running, failed = [], {}, [], []
    for j in jobs(a.side):
        if (tree / f"{name(j)}.done").exists() and not (ROOT / f"{name(j)}.done").exists():      # published before this machine was replaced
            continue
        if not (ROOT / f"{name(j)}.done").exists():
            todo.append(j)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    note(event="queue", commit=commit, todo=len(todo))
    while todo or running:
        while todo and len(running) < SLOTS:
            j = todo.pop(0)
            tries[j] = tries.get(j, 0) + 1
            log = (logs / f"{j[1]}_{j[0]:02d}_{tries[j]}_{int(time.time())}.log").open("w")
            note(event="start", level=j[0], family=j[1], seed=C["seed"], steps=steps_of(j[0]), attempt=tries[j], commit=commit)
            running.append((subprocess.Popen([sys.executable, *command(*j)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), j, time.time()))
        time.sleep(5)
        for p, j, t0 in list(running):
            if p.poll() is None:
                continue
            running.remove((p, j, t0))
            ok = p.returncode == 0 and (ROOT / f"{name(j)}.done").exists()
            note(event="done" if ok else "crash", level=j[0], family=j[1], exit=p.returncode, minutes=round((time.time() - t0) / 60, 1))
            if ok:
                sent = publish(tree, a.branch, a.session, [f"{name(j)}{x}" for x in FILES] + [record], f"teachers_v33: {j[1]} of level {j[0]} trained")
                if not sent:
                    note(event="push failed", level=j[0], family=j[1])
            elif tries[j] < TRIES:
                todo.insert(0, j)
            else:
                failed.append(j)
    note(event="end", failed=failed)
    publish(tree, a.branch, a.session, [record], f"teachers_v33: the {a.side} side is through")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
