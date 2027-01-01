#!/usr/bin/env python3
"""一条命令把一台 GPU 机器准备到可以开始 Stage 2：查机器、装依赖、画图、核对、打包、试训并推算时间。

    git clone -b <分支> https://github.com/gwenlita52299/sema && cd sema
    python3 scripts/gpu_setup.py --records experiments/stage1_v33_records/main --twins experiments/stage1_v33_records/twins_heldout

每步做完记在 <work>/state.json，再跑同一条命令就从没做完的那步接着来；输入变了的步骤和它后面的会重做。缺条件就停下说明，退出码 3；
某一步失败退出码 1；记录与游戏对不上退出码 2。只用系统自带的 Python（3.8 以上），其余它自己装。

  machine  显卡、驱动、显存、内存、磁盘              pictures  先画一小份对照记录，与容器里画的逐张比哈希
  deps     两个游戏仓库、Python 包（都锁定版本）     render    画图（每步核对物理），再做数据检查
  browser  与产记录时同一版的 Chromium               pack      打包三种对照，抽查逐 token 核对
  model    0.8B 权重（锁定版本）                     sft       试训几步：峰值显存、每步时间、推算全程
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
GS = ROOT / "third_party" / "GameScaling"
GW = GS / "evaluation" / "bench_eval" / "gameworld"
REPOS = ((GS, "https://github.com/THUSI-Lab/GameScaling.git", "32d1355cea6c0f44c5e7b6e993846d16e09ea896"),
         (GW / "games" / "gameworld-games", "https://github.com/gameworld-project/GameWorld-Games.git", "e5ddb16df85b91a1d17bb0577621cc7c5e65d738"))
CHROMIUM = "159.0.8154.112"                                 # the records and the reference pictures were made with it
CHROMIUM_URL = f"https://storage.googleapis.com/chrome-for-testing-public/{CHROMIUM}/linux64/chrome-linux64.zip"
MODEL = ("THUSI-Lab/GameScaling-0.8B-S3", "f40c5875a145ac9682c9bbe0894fb7aa0394bd14", ROOT / "models" / "GameScaling-0.8B-S3")
REFERENCE = ROOT / "experiments" / "stage1_3_v33_smoke" / "gpu_check"
WEIGHTS_GB = 13.7                                           # 0.853e9 parameters: weight, gradient and two moments in float32


class Missing(Exception):
    """A condition is not met: say so and stop."""


def sh(*cmd, env=None, log=None, check=True):
    print("  $", " ".join(map(str, cmd)), flush=True)
    if log is None:
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, check=check)
    tail = []
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in p.stdout:
            f.write(line)
            f.flush()
            tail = [*tail[-400:], line]
            print("   ", line.rstrip()[:220], flush=True)
        p.wait()
    if p.returncode and check:
        err = subprocess.CalledProcessError(p.returncode, cmd)
        err.output = "".join(tail)
        raise err
    return p


def text(*cmd):
    try:
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def size_gb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**30 if path.exists() else 0.0


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def compare_pictures(drawn, reference):
    """Names of the pictures that are not, byte for byte, those of the container that made the reference."""
    return sorted(n for n, h in reference["pictures"].items()
                  if not (drawn / n).exists() or hashlib.sha256((drawn / n).read_bytes()).hexdigest() != h)


def is_trial(run):
    return bool(run.get("smoke") or run.get("not_for_training") or any(t.get("trial") for t in (run.get("teachers") or {}).values()))


class Setup:
    def __init__(self, a):
        self.a, self.work, self.found = a, a.work, {}
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_file = self.work / "state.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.env = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false",
                    "SEMA_CHROMIUM": str(a.chromium or ROOT / "models" / f"chromium-{CHROMIUM}" / "chrome-linux64" / "chrome")}
        self.one = {**self.env, "OMP_NUM_THREADS": "1"}
        self.trial = ["--allow-smoke-data"] if a.trial else []

    # ---- each step returns what it wants to keep in the report
    def machine(self):
        res = {"cores": os.cpu_count(), "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)}
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise Missing(f"要 Linux x86_64，这里是 {platform.system()} {platform.machine()}（锁定的浏览器和包只有这一种）")
        mine = size_gb(self.a.out)
        res["disk_gb"] = round(shutil.disk_usage(ROOT).free / 2**30 + mine)
        if res["disk_gb"] < self.a.min_disk:
            raise Missing(f"磁盘只有 {res['disk_gb']} GB 可用（含已画的图），要 {self.a.min_disk} GB。图片约 46 GB，其余是打包、权重和检查点")
        if self.a.device == "cuda":
            rows = text("nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits").splitlines()
            if not rows:
                raise Missing("找不到 NVIDIA 显卡（nvidia-smi 没有输出）。没有显卡只想试流程：--device cpu --trial")
            name, total, used, driver = (x.strip() for x in rows[0].split(","))
            res.update(gpu=name, gpus=len(rows), gpu_gb=round(int(total) / 1024, 1), gpu_used_gb=round(int(used) / 1024, 1), driver=driver)
            if res["gpu_gb"] < self.a.min_vram:
                raise Missing(f"显存 {res['gpu_gb']} GB，至少要 {self.a.min_vram} GB：只是权重、梯度和动量就占 {WEIGHTS_GB} GB")
            if res["gpu_used_gb"] > 1:
                raise Missing(f"显卡上已有别的程序占着 {res['gpu_used_gb']} GB，量出来的显存和时间不准。先停掉它")
        return res

    def deps(self):
        if not shutil.which("git"):
            raise Missing("没有 git")
        for where, url, commit in REPOS:
            if text("git", "-C", where, "rev-parse", "HEAD") != commit or not (where / ".git").exists():
                where.mkdir(parents=True, exist_ok=True)
                if not (where / ".git").exists():
                    sh("git", "-C", where, "init", "-q")
                sh("git", "-C", where, "fetch", "-q", "--depth", "1", url, commit)
                sh("git", "-C", where, "checkout", "-q", "FETCH_HEAD")
        link = GW / "games" / "benchmark"
        if not link.is_symlink():
            link.symlink_to("gameworld-games/benchmark")
        tasks = GW / "catalog" / "tasks" / "12_fireboy-and-watergirl"
        for f in (ROOT / "configs" / "gameworld" / "tasks" / "12_fireboy-and-watergirl").glob("*.yaml"):
            shutil.copy(f, tasks / f.name)
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if not Path(uv).exists():
            sh(sys.executable, "-m", "pip", "install", "--user", "uv")
            if not Path(uv).exists():
                raise Missing("装不上 uv；见 https://docs.astral.sh/uv/ 装好后重跑")
        if not PY.exists():
            sh(uv, "venv", "--python", "3.12", ROOT / ".venv")
        sh(uv, "pip", "install", "-q", "--python", PY, "-r", ROOT / "requirements-lock.txt")
        res = {"torch": text(PY, "-c", "import torch; print(torch.__version__)")}
        if self.a.device == "cuda":
            if text(PY, "-c", "import torch; print(torch.cuda.is_available())") != "True":
                raise Missing(f"torch {res['torch']} 用不了这块显卡，多半是驱动太旧（现在 {self.found['machine']['driver']}）。升级驱动后重跑")
            # without these two the model runs its linear attention in a loop over the tokens: right, but slow
            fast = sh(uv, "pip", "install", "-q", "--python", PY, "--no-build-isolation", "ninja", "setuptools", "wheel", "packaging", check=False).returncode
            fast = fast or sh(uv, "pip", "install", "-q", "--python", PY, "--no-build-isolation", "causal-conv1d==1.7.0", "flash-linear-attention==0.6.2",
                              check=False).returncode
            res["fast_attention"] = not fast and not subprocess.run([str(PY), "-c", "import fla, causal_conv1d"]).returncode
            if not res["fast_attention"]:
                print("  注意：加速包没装上（通常是缺 nvcc 或 CUDA 版本不符）。结果不变，但训练会慢很多，下面量到的时间也是慢的。")
        return res

    def browser(self):
        exe = Path(self.env["SEMA_CHROMIUM"])
        if not exe.exists():
            if self.a.chromium:
                raise Missing(f"没有 {exe}")
            pack = self.work / "chrome.zip"
            sh("curl", "-fsSL", "--retry", "3", "-o", pack, CHROMIUM_URL)
            with zipfile.ZipFile(pack) as z:
                for i in z.infolist():
                    got = Path(z.extract(i, exe.parents[1]))
                    if i.external_attr >> 16 & 0o111 and got.is_file():
                        got.chmod(0o755)
            pack.unlink()
        p = subprocess.run([str(exe), "--version"], capture_output=True, text=True)
        if p.returncode:
            raise Missing(f"浏览器起不来：{p.stderr.strip()[-300:]}\n  多半缺系统库。Ubuntu/Debian：sudo {PY} -m playwright install-deps chromium")
        if CHROMIUM not in p.stdout:
            raise Missing(f"浏览器是 {p.stdout.strip()}，记录用的是 {CHROMIUM}")
        return {"browser": p.stdout.strip()}

    def model(self):
        name, rev, where = MODEL
        if self.a.model:
            if not (self.a.model / "model.safetensors").exists():
                raise Missing(f"{self.a.model} 里没有 model.safetensors")
            return {"model": str(self.a.model)}
        sh(PY, "-c", "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],"
                     " ignore_patterns=['*.zip'])", name, rev, where, env=self.env)
        return {"model": f"{name}@{rev[:12]}"}

    def pictures(self):
        ref = json.loads((REFERENCE / "pictures.json").read_text())
        out = self.work / "reference"
        shutil.rmtree(out, ignore_errors=True)
        self.draw(REFERENCE, out)
        bad = compare_pictures(out, ref)
        print(f"  对照：{len(ref['pictures'])} 张，{len(bad)} 张不同")
        if bad and not self.a.accept_other_pixels:
            raise Missing(f"{len(bad)} 张图与容器里画的不是逐字节相同（例：{bad[0]}）。物理每步都对，差的是画面。\n"
                          f"  请人看一眼 {out}：肉眼看不出差别，且训练和评测的图都在这类机器上画，就加 --accept-other-pixels 继续")
        return {"compared": len(ref["pictures"]), "different": len(bad)}

    def draw(self, src, out):
        sh(PY, "tools/render_records.py", src, "--out", out, "--pages", self.a.pages, env=self.one, log=self.work / f"render_{out.name}.log")

    def render(self):
        res = {}
        for src, out in self.sets():
            self.draw(src, out)
            sh(PY, "tools/check_stage1_data.py", out, "--replay", self.a.replay, "--pages", self.a.pages, "--out", out / "check.json",
               env=self.one, log=self.work / f"check_{out.name}.log")
            res[out.name] = {"gb": round(size_gb(out), 2)}
        return res

    def pack(self):
        sh(PY, "tools/pack_sft.py", self.a.out, "--pack-chunks", "--chunk-size", self.a.chunk_size, "--all-modes", "--prompt-style", "v3", "--no-tar",
           *self.trial, env=self.one, log=self.work / "pack.log")
        cfg = self.sft_config("check_sft")
        sh(PY, "tools/train_sft.py", "--config", cfg, "--check", "--max_samples", self.a.check_chunks, env=self.one, log=self.work / "pack_check.log")
        return {m: sum(1 for _ in open(self.a.out / f"packed_{m}.jsonl", encoding="utf-8")) for m in ("sema", "no_comm", "equal_compute_no_comm")}

    def sft_config(self, name):
        cfg = json.loads(self.a.sft_config.read_text())
        cfg.pop("_note", None)
        cfg.update(data=str(self.a.out / "packed_sema.jsonl"), output_dir=str(self.work / name), device=self.a.device, verify_reload=False, save_steps=10**9)
        if self.a.model:
            cfg["model"] = str(self.a.model)
        if self.a.trial:
            cfg["allow_smoke_data"] = True
        if self.a.device == "cpu":
            cfg.update(num_workers=0, bf16_autocast=False)
        path = self.work / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=1))
        return path

    def sft(self):
        cfg = self.sft_config("time_sft")
        try:
            sh(PY, "tools/train_sft.py", "--config", cfg, "--max_steps", self.a.sft_steps, env=self.env if self.a.device == "cuda" else self.one,
               log=self.work / "time_sft.log")
        except subprocess.CalledProcessError as exc:
            if "out of memory" in (exc.output or "").lower():
                raise Missing(f"显存不够（每块 {self.a.chunk_size} 轮）。加 --chunk-size {max(1, self.a.chunk_size // 2)} 重跑；正式训练时把 grad_accum 加倍") from exc
            raise
        cost = json.loads((self.work / "time_sft" / "cost.json").read_text())
        for d in (self.work / "time_sft").glob("*"):
            if d.is_dir():
                shutil.rmtree(d)                            # weights of a few steps: of no use
        return cost

    def sets(self):
        return [(self.a.records, self.a.out)] + ([(self.a.twins, self.a.out.with_name(self.a.out.name + "_twins"))] if self.a.twins else [])

    def inputs(self, step):
        a = self.a
        logs = [s / "episodes.jsonl" for s, _ in self.sets()]
        return {"deps": [digest([ROOT / "requirements-lock.txt"]), a.device], "browser": [self.env["SEMA_CHROMIUM"]], "model": [str(a.model)],
                "pictures": [digest([REFERENCE / "pictures.json"]), a.accept_other_pixels], "render": [digest(logs), str(a.out), a.replay],
                "pack": [a.chunk_size, a.trial], "sft": [a.sft_steps, a.device, digest([a.sft_config])]}[step]

    def run(self):
        before = None
        for step in ("machine", "deps", "browser", "model", "pictures", "render", "pack", "sft"):
            old = self.state.get(step)
            key = None if step == "machine" else [before, *self.inputs(step)]
            if key and old and old["key"] == key:
                print(f"== {step}: 做过了", flush=True)
                self.found[step] = old["result"]
            else:
                print(f"== {step}", flush=True)
                t0 = time.time()
                self.found[step] = getattr(self, step)()
                print("  ", json.dumps(self.found[step], ensure_ascii=False), flush=True)
                old = self.state[step] = {"key": key, "id": time.time_ns(), "seconds": round(time.time() - t0, 1), "result": self.found[step]}
                self.state_file.write_text(json.dumps(self.state, indent=1, ensure_ascii=False))
            before = None if step == "machine" else old["id"]
            if step == self.a.until:
                print(f"按 --until {step} 停在这里")
                return
        c, n = self.found["sft"], self.found["pack"]
        print(f"\n== 可以开始训练\n  一步（{c['items_per_step']} 块）{c['seconds_per_step']} 秒；全程 {c['steps_of_whole_training']} 步，约 {c['hours_of_whole_training']} 小时；"
              f"连两个对照组约 {round(3 * (c['hours_of_whole_training'] or 0), 1)} 小时\n  峰值显存 {c.get('peak_gpu_reserved_gb', '（没用显卡）')} GB；"
              f"{n['sema']} 块\n  只量了 {c['steps_timed']} 步，存检查点的时间没算")
        if self.a.trial or self.a.device == "cpu":
            print("  这是试跑，数字不能用来安排正式训练。")
        else:
            print(f"  {PY} tools/train_sft.py --config {self.a.sft_config} --data {self.a.out / 'packed_sema.jsonl'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="a run of --record-only")
    ap.add_argument("--twins", type=Path, help="the run with the held out twins")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sft" / "v33_stage1")
    ap.add_argument("--work", type=Path, default=ROOT / "results" / "gpu_setup")
    ap.add_argument("--pages", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    ap.add_argument("--replay", type=int, default=24)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--check-chunks", type=int, default=500)
    ap.add_argument("--sft-config", type=Path, default=ROOT / "configs" / "sft" / "v33_sema.json")
    ap.add_argument("--sft-steps", type=int, default=12)
    ap.add_argument("--min-disk", type=int, default=200, help="GB")
    ap.add_argument("--min-vram", type=int, default=24, help="GB")
    ap.add_argument("--chromium", type=Path, help="another copy of the same version")
    ap.add_argument("--model", type=Path, help="weights that are here already")
    ap.add_argument("--accept-other-pixels", action="store_true")
    ap.add_argument("--until", choices=("machine", "deps", "browser", "model", "pictures", "render", "pack", "sft"))
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: only to try the script")
    ap.add_argument("--trial", action="store_true", help="take records that are marked not_for_training")
    a = ap.parse_args(argv)
    for k in ("records", "twins", "out", "work", "sft_config", "chromium", "model"):
        if getattr(a, k):
            setattr(a, k, Path(getattr(a, k)).absolute())
    try:
        for r in filter(None, (a.records, a.twins)):
            if not (r / "run.json").exists() or not (r / "episodes.jsonl").exists():
                raise Missing(f"{r} 里没有记录。确认克隆的是放记录的分支")
            if is_trial(json.loads((r / "run.json").read_text())) and not a.trial:
                raise Missing(f"{r} 是试跑记录（not_for_training），不能拿来训练")
        Setup(a).run()
    except Missing as exc:
        print(f"\n停下：{exc}", file=sys.stderr)
        return 3
    except subprocess.CalledProcessError as exc:
        print(f"\n这一步失败（退出码 {exc.returncode}）：{' '.join(map(str, exc.cmd))}\n  日志在 {a.work}；修好后重跑同一条命令", file=sys.stderr)
        return 2 if exc.returncode == 2 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
