"""Run tools/eval_sema.py over many GPUs with a dynamic per-episode work queue, then merge the results.

    python tools/eval_parallel.py --ckpt checkpoints/sft_v2_msg/final_bf16 --gpus 0-7 \\
        --levels 1 2 3 4 5 6 7 8 --episodes 10 --comm msg --view occluded --out results/eval/q52_sft_v2_msg_occluded
    python tools/eval_parallel.py --policy noop --levels 1 2 --episodes 2 --workers 2 --cap 20 --out /tmp/x  # smoke
    python tools/eval_parallel.py --ckpt checkpoints/sft_v2_msg/final_bf16 --device mps --workers 2 \
        --levels 1 2 3 4 5 6 7 8 --episodes 3 --out results/eval/q52mini_sft_v2_msg_occluded           # Mac

Why (2026-12-05 Q52 run, project doc sema-pipeline-review.md):
  - one episode is one work item: per-level episode lengths differ 1-33 min, so a fixed level->GPU split leaves a
    long tail; items are handed out longest-cap first to whichever worker is free;
  - each worker owns two inference servers (Watergirl, Fireboy) so the two requests of a step run in parallel;
  - inference ports start at 8300 and every worker's game server gets a fixed port 8101+w: record_demo.free_port
    scans 8101-8199, and concurrent workers would otherwise race for the same game port;
  - items whose summary.json exists are skipped, so rerunning after a preemption resumes.
Comparable runs (RL-trajectory-audit P0 #2, 2026-12-08): --seed BASE (default 0) gives item L<lv>_e<k> the seed
eval_sema.episode_seed(BASE, lv, k), the same for every checkpoint; --temperatures 0 1 runs the whole item list once per
temperature into <out>/temp<T>/ with the same servers (temperature 0 shows the policy's argmax, 1 its sampled
behaviour). Then: python tools/behavior_metrics.py report <out>/temp0 <out>/temp1 --out results/audit/<name>.
Fewer than 5 episodes per level gives success intervals too wide to compare checkpoints (a warning is printed).
Output: <out>/items/L<lv>_e<k>/ (one eval_sema run each), <out>/summary.{json,md} (merged), <out>/DONE; with several
--temperatures the same layout under <out>/temp<T>/.
"""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema as E  # noqa: E402
from sidecar_events import load_sidecar  # noqa: E402

SERVE_PORT0 = 8300
GAME_PORT0 = 8101


def parse_gpus(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def items_in_order(levels: list[int], episodes: int) -> list[tuple[int, int]]:
    """Longest step cap first (LPT), episodes interleaved across levels of equal cap."""
    caps = {lv: int(load_sidecar(lv)["step_cap"]) for lv in levels}
    return sorted(((lv, k) for lv in levels for k in range(episodes)), key=lambda x: (-caps[x[0]], x[1], x[0]))


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server on {port} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2)
    raise TimeoutError(f"server on {port} not ready after {timeout_s}s")


def port_open(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10)
        return True
    except Exception:  # noqa: BLE001
        return False


def invalid(e: dict) -> bool:
    """Episodes whose policy requests mostly failed (server down) say nothing about the model."""
    return (e.get("errors") or {}).get("request", 0) >= e.get("steps", 0)        # 2 requests per step


def wait_port_free(port: int, timeout_s: float = 60) -> bool:
    """The previous item's game server (python -m http.server) can hold its port for a few seconds after exit."""
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return True
            except OSError:
                time.sleep(1)
    return False


def wilson_hi(n: int, z: float = 1.96) -> float:
    """Upper end of the 95 % Wilson interval for 0 successes in n episodes."""
    return (z * z / n) / (1 + z * z / n) if n else 1.0


def merge(out: Path, args) -> dict:
    eps = []
    for f in sorted((out / "items").glob("L*_e*/summary.json")):
        for e in json.loads(f.read_text())["episodes"]:
            e = dict(e, episode=int(f.parent.name.split("_e")[1]), item=f.parent.name)
            eps.append(e)
    bad = [e["item"] for e in eps if invalid(e)]
    if bad:
        print(f"merge: ignoring {len(bad)} invalid episodes (policy server down): {bad}", flush=True)
    eps = [e for e in eps if not invalid(e)]
    s = E.summarize(eps)
    s["invalid_items"] = bad
    (out / "summary.json").write_text(json.dumps({**s, "episodes": eps}, ensure_ascii=False, indent=1))
    ns = argparse.Namespace(out=str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out), comm=args.comm,
                            view=args.view, temperature=getattr(args, "run_temperature", args.temperature))
    (out / "summary.md").write_text(E.summary_md(s, ns))
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--gpus", default="0-7")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"],
                    help="cuda: servers on --gpus; mps/cpu (Mac): --workers workers, all servers on that device")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None, help="workers for --device mps/cpu and noop smoke tests")
    ap.add_argument("--levels", type=int, nargs="+", default=list(E.GATE_LEVELS))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--comm", choices=["msg", "none"], default="msg")
    ap.add_argument("--view", choices=["occluded", "full"], default="occluded")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--temperatures", type=float, nargs="+", default=None,
                    help="run everything once per temperature into <out>/temp<T>/ (e.g. 0 1); overrides --temperature")
    ap.add_argument("--seed", type=int, default=0, help="passed to eval_sema.py (base seed; -1 = unseeded)")
    ap.add_argument("--clock", choices=["wall", "fixed"], default="wall", help="passed to eval_sema.py")
    ap.add_argument("--policy", choices=["http", "noop"], default="http")
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--hist-actions", choices=["full", "none"], default=E.pc.V31["hist_actions"],
                    help="must match how the checkpoint was trained")
    ap.add_argument("--vision-mode", choices=list(E.sf.VISION_MODES), default=E.pc.V31["vision_mode"], help="passed to eval_sema.py")
    ap.add_argument("--action-space", choices=["keys", "ccg10"], default="ccg10", help="for the servers and eval_sema.py")
    E.pc.add_unchecked_flag(ap)
    ap.add_argument("--history", type=int, default=E.pc.V31["history"], help="passed to eval_sema.py")
    ap.add_argument("--image-height", type=int, default=E.sf.IMAGE_HEIGHT, help="passed to eval_sema.py (Step 1: 288)")
    ap.add_argument("--crop-viewport", action="store_true", help="passed to eval_sema.py (Step 1)")
    ap.add_argument("--prompt-style", choices=["full", "compact", "v3"], default=E.pc.V31["prompt_style"],
                    help="passed to eval_sema.py")
    ap.add_argument("--trace", choices=["off", "basic", "frames"], default="basic", help="passed to eval_sema.py")
    ap.add_argument("--softlock", choices=["stop", "tag", "off"], default="stop", help="passed to eval_sema.py")
    ap.add_argument("--prefix", default=None, help="passed to eval_sema.py: replay the first steps of this episode")
    ap.add_argument("--prefix-steps", type=int, default=0, help="passed to eval_sema.py")
    ap.add_argument("--prefix-keep", nargs="*", choices=["fb", "wg"], default=None, help="passed to eval_sema.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root_out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    temps = a.temperatures or [a.temperature]
    if a.episodes < 5 and not a.cap:
        print(f"warning: {a.episodes} episodes per level -- success intervals will be too wide to compare checkpoints "
              f"(95 % Wilson upper bound for 0/{a.episodes} is {wilson_hi(a.episodes):.0%})", flush=True)
    root_out.mkdir(parents=True, exist_ok=True)
    (root_out / "logs").mkdir(exist_ok=True)
    out = root_out

    if a.policy == "noop":
        slots = [(w, None) for w in range(a.workers or 2)]
    else:
        if not a.ckpt:
            raise SystemExit("--ckpt is required with --policy http")
        E.pc.check_checkpoint(a.ckpt, E.pc.contract(a.prompt_style, a.hist_actions, a.history, a.vision_mode),
                              unchecked=a.unchecked_prompt)
        if a.device == "cuda":
            slots = [(w, f"cuda:{g}") for w, g in enumerate(g for g in parse_gpus(a.gpus) for _ in range(a.workers_per_gpu))]
        else:
            slots = [(w, a.device) for w in range(a.workers or 1)]
    servers: list[subprocess.Popen] = []
    by_worker: dict[int, dict[str, subprocess.Popen]] = {}
    devices = dict(slots)

    def spawn(w: int, role: str, port: int) -> subprocess.Popen:
        log = open(out / "logs" / f"serve_w{w}_{role}.log", "a")
        p = subprocess.Popen(
            [sys.executable, "tools/serve_gamescaling_mps.py", "--model", a.ckpt, "--device", devices[w],
             "--port", str(port), "--quiet", *(["--ccg10"] if a.action_space == "ccg10" else ["--action-keys", "W,A,D"])],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        servers.append(p)
        by_worker.setdefault(w, {})[role] = p
        return p

    def ensure_servers(w: int) -> None:
        """Restart a worker's server if it died: a dead server must never turn an episode into no-op 'timeouts'."""
        for role, port in zip(("wg", "fb"), ports[w]):
            p = by_worker[w][role]
            if p.poll() is None and port_open(port):
                continue
            print(f"w{w} {role} server on :{port} is down (rc={p.poll()}); restarting", flush=True)
            if p.poll() is None:
                p.kill()
            wait_port_free(port)
            wait_ready(port, spawn(w, role, port))

    try:
        ports = {}
        for w, g in slots:
            if g is None:
                continue
            ports[w] = (SERVE_PORT0 + 2 * w, SERVE_PORT0 + 2 * w + 1)        # (Watergirl, Fireboy)
            for role, port in zip(("wg", "fb"), ports[w]):
                spawn(w, role, port)
        for w in sorted(ports):
            for role, port in zip(("wg", "fb"), ports[w]):
                wait_ready(port, by_worker[w][role])
        print(f"{len(servers)} servers ready, {len(slots)} workers", flush=True)

        all_failed = []
        for temp in temps:
            out = root_out / f"temp{temp:g}" if len(temps) > 1 else root_out
            (out / "items").mkdir(parents=True, exist_ok=True)
            (out / "logs").mkdir(exist_ok=True)
            a.temperature = a.run_temperature = temp
            (out / "config.json").write_text(json.dumps(vars(a), indent=1))
            print(f"== temperature {temp:g} -> {out}", flush=True)
            todo = [it for it in items_in_order(a.levels, a.episodes)
                    if not (out / "items" / f"L{it[0]:02d}_e{it[1]:02d}" / "summary.json").exists()]
            q: queue.Queue = queue.Queue()
            for it in todo:
                q.put(it)
            done, failed, lock = [], [], threading.Lock()
            print(f"{len(todo)} episodes to run", flush=True)

            def worker(w: int):
                while True:
                    try:
                        lv, k = q.get_nowait()
                    except queue.Empty:
                        return
                    name = f"L{lv:02d}_e{k:02d}"
                    cmd = [sys.executable, "tools/eval_sema.py", "--levels", str(lv), "--episodes", "1", "--comm", a.comm,
                           "--view", a.view, "--policy", a.policy, "--temperature", str(a.temperature), "--headless",
                           "--port", str(GAME_PORT0 + w), "--hist-actions", a.hist_actions,
                           "--history", str(a.history), "--image-height", str(a.image_height),
                           "--prompt-style", a.prompt_style, "--trace", a.trace,
                           "--softlock", a.softlock, "--seed", str(a.seed), "--episode-offset", str(k),
                           "--clock", a.clock, "--vision-mode", a.vision_mode, "--action-space", a.action_space,
                           "--out", str(out / "items" / name)]
                    if a.unchecked_prompt:
                        cmd.append("--unchecked-prompt")
                    if a.crop_viewport:
                        cmd.append("--crop-viewport")
                    if a.policy == "http":
                        cmd += ["--base-url", f"http://127.0.0.1:{ports[w][0]}/v1",
                                "--base-url-fb", f"http://127.0.0.1:{ports[w][1]}/v1"]
                    if a.cap:
                        cmd += ["--cap", str(a.cap)]
                    if a.prefix and a.prefix_steps:
                        cmd += ["--prefix", str(a.prefix), "--prefix-steps", str(a.prefix_steps)]
                        if a.prefix_keep:
                            cmd += ["--prefix-keep", *a.prefix_keep]
                    for attempt in (1, 2):
                        if attempt == 2:
                            time.sleep(5)
                        wait_port_free(GAME_PORT0 + w)
                        if a.policy == "http":
                            try:
                                ensure_servers(w)
                            except Exception as exc:  # noqa: BLE001
                                print(f"w{w} server restart failed: {exc}", flush=True)
                                ok = False
                                continue
                        t0 = time.time()
                        with open(out / "logs" / f"{name}.log", "a") as log:
                            rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        ok = rc == 0 and (out / "items" / name / "summary.json").exists()
                        if ok:
                            break
                    with lock:
                        (done if ok else failed).append(name)
                        print(f"[{len(done) + len(failed)}/{len(todo)}] w{w} {name} {'ok' if ok else 'FAILED'} "
                              f"{time.time() - t0:.0f}s", flush=True)

            threads = [threading.Thread(target=worker, args=(w,)) for w, _ in slots]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            s = merge(out, a)
            (out / "DONE").write_text(json.dumps({"failed": failed, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
            print((out / "summary.md").read_text())
            if failed:
                print(f"FAILED items: {failed}", flush=True)
            all_failed += failed
        return 1 if all_failed else 0
    finally:
        for p in servers:
            p.terminate()
        for p in servers:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(main())
