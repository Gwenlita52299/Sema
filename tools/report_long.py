"""l15_long/PLAN.md: judges the runs of level 15 with 2.4e6 steps, with the pilot's own evaluation (pilot/play.py).

  report_long.py play comm|nocomm    plays; the two sides need two processes      report_long.py check comm|nocomm    the pilot's games once more
  report_long.py judge               tables and verdict
"""
from __future__ import annotations

import asyncio
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/stage05/diagnose_hidden_comm/pilot"
O = ROOT / "experiments/stage05/diagnose_nocomm/l15_long"
FAM = {"comm": "oracle_comm_gru", "nocomm": "no_comm_gru"}
SEEDS0 = {"main": 1_299_502_000, "again": 1_299_530_000}


async def play(side: str, check: bool) -> None:
    sys.argv = ["play.py", side, "-"]                      # tells pilot/play.py which side this process is
    sys.path.insert(0, str(PILOT))
    import play as pp
    pp.CONDS = pp.CONDS[:1] if check else ("normal", "muted", "speech_same", "speech_other") if side == "comm" else ("normal",)
    pp.install()

    async def one(s: int, part: str) -> list[dict]:
        pp.SEED0 = SEEDS0[part]
        base = (O / "weights") if not check else (PILOT / "weights" if side == "comm" else pp.tr.RETRAIN / "weights")
        async with pp.s5.LevelEnv(15, points=1) as env:
            r = await pp.play_one(env, 15, FAM[side], s, base / f"s{s}/{FAM[side]}/level_15", 8 if check else pp.PAIRS)
        return [dict(x, part=part) for x in r]
    lines = []
    for part in ("main",) if check else SEEDS0:            # one part after the other: SEED0 belongs to the whole module
        lines += sum(await asyncio.gather(*(one(s, part) for s in (1, 2))), [])
    if check:
        key = lambda r: (r["family"], r["train_seed"], r["weights"], r["cond"], r["mech"], r["seed"], r["theta"])  # noqa: E731
        old = {key(r): (r["outcome"], r["steps"]) for r in map(json.loads, gzip.open(PILOT / f"games_{side}.jsonl.gz")) if r["level"] == 15}
        ok = [old[key(r)] == (r["outcome"], r["steps"]) for r in lines]
        print(side, f"{sum(ok)} of {len(ok)} games are those of the pilot")
        assert all(ok) and len(ok) >= 80
        return
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines)
    (O / f"games_{side}.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


def verdict(both: list[float]) -> str:
    return "训练不够" if min(both) >= 60 else "光加步数没用" if max(both) < 10 else "分不清"


def start(history: list[dict]) -> int | None:
    m = [h["win"]["mech2"] >= .25 for h in history]
    return next((h["steps"] for k, h in enumerate(history) if m[k] and all(m[k:k + 2])), None)


def judge() -> None:
    R = [json.loads(x) for side in FAM for x in gzip.open(O / f"games_{side}.jsonl.gz")]

    def win(fam, s, part, w="chosen", cond="normal", mech="mech2", theta=None):
        r = [x["win"] for x in R if (x["family"], x["train_seed"], x["part"], x["weights"], x["cond"], x["mech"]) == (fam, s, part, w, cond, mech)
             and theta in (None, x["theta"])]
        assert len(r) == (256 if mech == "mech2" and theta is None else 128), len(r)
        return 100 * float(np.mean(r))
    c, n = FAM["comm"], FAM["nocomm"]
    for part in SEEDS0:
        for w in ("chosen", "last"):
            v = [win(c, s, part, w) for s in (1, 2)]
            print(f"\n## {'主' if part == 'main' else '复核'}，{'选中' if w == 'chosen' else '末尾'}权重：{verdict(v)}{'' if w == 'chosen' else '（只作说明）'}\n")
            print("| 种子 | 通信 合计 | A | B | 无干扰 | 不通信 合计 | A | B | 无干扰 | 不通信 ≤70 | 差 |\n|--:|" + "--:|" * 10)
            for s in (1, 2):
                q = [f"{win(f, s, part, w, mech=m, theta=t):.1f}" for f in (c, n) for m, t in (("mech2", None), ("mech2", "A"), ("mech2", "B"), ("none", None))]
                x = win(n, s, part, w)
                print(f"| {s} | " + " | ".join(q) + f" | {'是' if x <= 70 else '否'} | {win(c, s, part, w) - max(x, 50):+.1f} |")
        print("\n| 种子 | 通信：正常 | 静音 | 同一分支的话 | 另一分支的话 |\n|--:|--:|--:|--:|--:|")
        for s in (1, 2):
            print(f"| {s} | " + " | ".join(f"{win(c, s, part, cond=k):.1f}" for k in ("normal", "muted", "speech_same", "speech_other")) + " |")
    print("\n## 初筛曲线（每点 32 局：无干扰 / 机制 I / 机制 II）和起步\n")
    for f in (c, n):
        for s in (1, 2):
            j = json.loads((O / f"weights/s{s}/{f}/level_15.json").read_text())
            print(f"- {f} 种子 {s}，起步 {start(j['history'])}：" +
                  "；".join(f"{h['steps'] / 1e4:.0f} 万 " + " / ".join(f"{100 * h['win'][m]:.0f}" for m in ("none", "mech1", "mech2")) for h in j["history"]))


if __name__ == "__main__":
    judge() if sys.argv[1] == "judge" else asyncio.run(play(sys.argv[2], sys.argv[1] == "check"))
