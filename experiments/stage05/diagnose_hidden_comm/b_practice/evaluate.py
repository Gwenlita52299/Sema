"""PLAN.md: judges the runs with half of the starts on the way in theta=B. The games and the code are those of tools/report_long.py. Written before the training.

  python evaluate.py play comm; python evaluate.py play nocomm        two processes      python evaluate.py judge > tables.md
"""
import asyncio
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools"))
import report_long as rl  # noqa: E402

BEFORE = rl.O
C, N = rl.FAM["comm"], rl.FAM["nocomm"]


def verdict(comm: list[float], b: list[float], silent: list[float]) -> str:
    """Per training seed, in percent: mechanism II of the family with a channel, its theta=B, and mechanism II without a channel"""
    if min(comm) >= 60 and min(b) >= 30 and max(silent) <= 70:
        return "有用"
    return "没用" if max(b) < 10 else "分不清"


def judge() -> None:
    G = {}
    for name, d in (("新", HERE), ("l15_long", BEFORE)):
        for x in (json.loads(x) for side in rl.FAM for x in gzip.open(d / f"games_{side}.jsonl.gz")):
            G.setdefault((name, x["family"], x["train_seed"], x["part"], x["weights"], x["cond"], x["mech"]), []).append((x["theta"], x["win"]))

    def win(name, fam, s, part, w="chosen", cond="normal", mech="mech2", theta=None):
        r = [ok for t, ok in G[name, fam, s, part, w, cond, mech] if theta in (None, t)]
        assert len(r) == (256 if mech == "mech2" and theta is None else 128), len(r)
        return 100 * float(np.mean(r))
    print("# L15 加 θ=B 半路练习：结果表\n\n由 `evaluate.py judge` 生成，%。l15_long 是没有这种练习的同样训练。")
    for part, w in (("main", "chosen"), ("again", "chosen"), ("main", "last"), ("again", "last")):
        v = verdict([win("新", C, s, part, w) for s in (1, 2)], [win("新", C, s, part, w, theta="B") for s in (1, 2)], [win("新", N, s, part, w) for s in (1, 2)])
        used = (part, w) == ("main", "chosen")
        print(f"\n## {'主段' if part == 'main' else '复核段'}，{'选中' if w == 'chosen' else '末尾'}权重：{'**' + v + '**（判定）' if used else v + '（只作说明）'}\n")
        print("| 训练 | 种子 | 通信 合计 | A | B | 无干扰 | 不通信 合计 | A | B | 无干扰 | 差 |\n|---|--:|" + "--:|" * 9)
        for name in ("新", "l15_long"):
            for s in (1, 2):
                q = [f"{win(name, f, s, part, w, mech=m, theta=t):.1f}" for f in (C, N) for m, t in (("mech2", None), ("mech2", "A"), ("mech2", "B"), ("none", None))]
                print(f"| {name} | {s} | " + " | ".join(q) + f" | {win(name, C, s, part, w) - max(win(name, N, s, part, w), 50):+.1f} |")
    print("\n## 说话：通信，选中权重，机制 II 合计（A / B）\n\n| 训练 | 段 | 种子 | 正常 | 静音 | 同一分支的话 | 另一分支的话 |\n|---|---|--:|--:|--:|--:|--:|")
    for name in ("新", "l15_long"):
        for part in rl.SEEDS0:
            for s in (1, 2):
                print(f"| {name} | {part} | {s} | " + " | ".join(f"{win(name, C, s, part, cond=k):.1f}（{win(name, C, s, part, cond=k, theta='A'):.0f} / {win(name, C, s, part, cond=k, theta='B'):.0f}）"
                                                                 for k in ("normal", "muted", "speech_same", "speech_other")) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        judge()
    else:
        rl.O = HERE
        asyncio.run(rl.play(sys.argv[2], False))
