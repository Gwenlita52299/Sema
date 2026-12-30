"""The extra trial of PLAN.md, section 5: level 31 with more undisturbed games. Same games and same functions as play.py and judge.py.
Written before any of its weights was evaluated.

  python calm_play.py comm DIR; python calm_play.py nocomm DIR     -> calm_comm.jsonl.gz, calm_nocomm.jsonl.gz (two processes, see play.py)
  python calm_play.py judge > calm_tables.md
"""
import asyncio
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LEVEL, SEEDS = 31, (1, 2)


async def play(side: str, root: Path) -> None:
    sys.argv = ["play.py", side]                            # play.py turns the process to the sizes of this side when it is imported
    import play as pl
    pl.install()
    sem = asyncio.Semaphore(4)

    async def one(f, s):
        async with sem, pl.s5.LevelEnv(LEVEL, points=1) as env:
            r = await pl.play_one(env, LEVEL, f, s, root / f"s{s}/{f}/level_{LEVEL}")
            print("done", f, s, flush=True)
            return r
    parts = await asyncio.gather(*[one(f, s) for f in (pl.COMM if side == "comm" else pl.NOCOMM) for s in SEEDS])
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for p in parts for r in p)
    (HERE / f"calm_{side}.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


def judge() -> None:
    import judge as jd
    new = jd.load(HERE / "calm_comm.jsonl.gz", HERE / "calm_nocomm.jsonl.gz")
    old = jd.load(HERE / "games_comm.jsonl.gz", HERE / "games_nocomm.jsonl.gz")
    done = []
    print("# L31 平常局附加试验：结果表\n\n由 `calm_play.py judge` 生成。做到 = 两个种子里，机制 II 通信较强者的选中权重无干扰 ≥90% 且差（基准至少 50）≥ +10。不进主判定。\n")
    print("| 训练 | 种子 | 通信 | 合计 | A | B | 无干扰 | 不通信 | 合计 | A | B | 无干扰 | 差（基准至少 50） |\n|" + "---|" * 13)
    for name, G in (("新：多练平常局", new), ("主试验", old)):
        for s in SEEDS:
            c = jd.cell(G, LEVEL, s)
            d = c["comm"] - max(jd.BET, c["nocomm"])
            if G is new:
                done.append(c["comm_none"] >= 90 and d >= 10)
            print(f"| {name} | {s} | " + " | ".join(f"{jd.NAME[c[x + '_family']]} | {c[x]:.1f} | {c[x + '_A']:.1f} | {c[x + '_B']:.1f} | {c[x + '_none']:.1f}" for x in ("comm", "nocomm")) + f" | {d:+.1f} |")
    print(f"\n**{'做到' if all(done) else '没做到'}**（种子 1：{'是' if done[0] else '否'}，种子 2：{'是' if done[1] else '否'}）")
    print("\n## 每份权重\n\n| 种子 | 家族 | 权重 | 新：合计 | A | B | 无干扰 | 主试验：合计 | A | B | 无干扰 |\n|" + "---|" * 11)
    for s in SEEDS:
        for f in jd.COMM + jd.NOCOMM:
            for w, n in (("chosen", "选中"), ("last", "末尾")):
                print(f"| {s} | {f} | {n} | " + " | ".join(f"{jd.rate(G, LEVEL, s, f, w):.1f} | {jd.rate(G, LEVEL, s, f, w, theta='A'):.1f} | {jd.rate(G, LEVEL, s, f, w, theta='B'):.1f} | "
                                                            f"{jd.rate(G, LEVEL, s, f, w, m='none'):.1f}" for G in (new, old)) + " |")
    print("\n## 说话：选中权重，机制 II 合计\n\n| 种子 | 家族 | 正常 | " + " | ".join(jd.CONDS.values()) + " |\n|" + "---|" * (3 + len(jd.CONDS)))
    for s in SEEDS:
        for f in jd.COMM:
            print(f"| {s} | {jd.NAME[f]} | " + " | ".join(f"{jd.rate(new, LEVEL, s, f, c=c):.0f}" for c in ("normal", *jd.CONDS)) + " |")


if __name__ == "__main__":
    judge() if sys.argv[1] == "judge" else asyncio.run(play(sys.argv[1], Path(sys.argv[2])))
