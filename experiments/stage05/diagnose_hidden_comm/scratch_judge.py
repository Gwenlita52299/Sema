"""Answers of plan2.md from scratch_games.jsonl.gz and scratch_probe.json.gz. Written before any training of the trial."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMM, NOCOMM, JUDGED = ("oracle_comm", "oracle_comm_gru"), ("no_comm_mlp", "no_comm_gru"), (21, 31)


def verdict(cells: list[dict]) -> dict:
    """cells of L21 and L31: comm, nocomm = score of the stronger family, comm_B = its theta = B, same, other = its score with such speech"""
    assert len(cells) == 4
    a = sum(c["comm_B"] >= 30 and c["comm"] - c["nocomm"] >= 10 for c in cells) >= 3
    b = float(np.mean([c["same"] - c["other"] for c in cells])) >= 10
    if a and b:
        text = "隐藏后通信能补上"
    elif not a and all(c["comm_B"] < 10 for c in cells):
        text = "现有训练办法教不会"
    else:
        text = "分不出" + ("（有增益，但不是靠传递被藏的状态）" if a else "")
    return {"a": a, "b": b, "text": text}


def load(path: Path) -> dict:
    G = defaultdict(list)
    for r in map(json.loads, gzip.open(path, "rt")):
        G[r["level"], r["train_seed"], r["family"], r["weights"], r["cond"], r["mech"]].append((r["theta"], r["win"]))
    return G


def rate(G, *k, theta=None) -> float:
    v = [w for t, w in G[k] if theta is None or t == theta]
    return 100 * float(np.mean(v))


def cell(G, level: int, seed: int, weights: str = "chosen") -> dict:
    s = lambda f, c="normal", **kw: rate(G, level, seed, f, weights, c, "mech2", **kw)  # noqa: E731
    x, y = max(COMM, key=s), max(NOCOMM, key=s)
    out = {"level": level, "seed": seed, "comm_family": x, "nocomm_family": y, "comm": s(x), "nocomm": s(y),
           "comm_A": s(x, theta="A"), "comm_B": s(x, theta="B"), "nocomm_A": s(y, theta="A"), "nocomm_B": s(y, theta="B")}
    if weights == "chosen":
        out.update(same=s(x, "speech_same"), other=s(x, "speech_other"), muted=s(x, "muted"), shuffled=s(x, "shuffled"))
    return out


def stuck(rows: list[dict], group: int) -> dict:
    """Section 4 for one set of weights"""
    by = {t: [r for r in rows if r["theta"] == t] for t in "AB"}
    early = lambda r: [(c, g) for t, c, g in r["said"] if t <= r["before"]]  # noqa: E731
    said = {t: 100 * np.mean([(1, group) in early(r) for r in v]) for t, v in by.items()}
    when = {t: [min(s for s, c, g in r["said"] if (c, g) == (1, group)) for r in v if (1, group) in early(r)] for t, v in by.items()}
    freq = {t: Counter(x for r in v for x in set(early(r)) if x[0] in (1, 2)) for t, v in by.items()}
    kinds = set(freq["A"]) | set(freq["B"])
    gap = lambda k: 100 * (freq["A"][k] / len(by["A"]) - freq["B"][k] / len(by["B"]))  # noqa: E731
    top = max(sorted(kinds), key=lambda k: abs(gap(k)), default=None)
    heard = [r for r in rows if r["heard"]]
    moved = [len(r["ops"][1]) != len(r["ops"][2]) or (len(r["ops"][1]) > 0 and abs(r["ops"][1][0] - r["ops"][2][0]) > 10) for r in heard]
    out = {"said": said, "when": {t: float(np.median(v)) if v else None for t, v in when.items()}, "top": None if top is None else (top, gap(top)),
           "heard": 100 * len(heard) / len(rows), "moved": 100 * float(np.mean(moved)) if heard else None,
           "win": {(t, c): 100 * float(np.mean([r["win"][i] for r in v])) for t, v in by.items() for i, c in enumerate(("free", "silent", "told"))}}
    out["where"] = "没人说或没有区别" if abs(said["A"] - said["B"]) < 10 else "听了不用" if out["moved"] is None or out["moved"] < 10 else "别处"
    return out


def tables(G, P) -> None:
    name = {"oracle_comm": "MLP", "oracle_comm_gru": "GRU", "no_comm_mlp": "MLP", "no_comm_gru": "GRU"}
    levels = sorted({k[0] for k in G}, key=lambda v: (v not in JUDGED, v))
    print("# 结果：通信家族在隐藏规则下从头训\n\n由 `scratch_judge.py` 从 `scratch_games.jsonl.gz`、`scratch_probe.json.gz` 生成。单位为百分点。\n")
    C = {(lv, s): cell(G, lv, s) for lv in levels for s in (1, 2)}
    v = verdict([C[lv, s] for lv in JUDGED for s in (1, 2)])
    mean = np.mean([C[lv, s]["same"] - C[lv, s]["other"] for lv in JUDGED for s in (1, 2)])
    print(f"**判定：{v['text']}。** a {'成立' if v['a'] else '不成立'}；b {'成立' if v['b'] else '不成立'}（平均 {mean:+.1f}）。L9 不进判定。\n")
    for w, title in (("chosen", "选中权重（判定用）"), ("last", "末尾权重（只作说明）")):
        print(f"## 每格较强者：{title}\n\n| 关 | 种子 | 通信 | 合计 | θ=A | θ=B | 不通信 | 合计 | θ=A | θ=B | 合计差 | θ=B 差 |\n|" + "---|" * 12)
        for lv, s in C:
            c = cell(G, lv, s, w)
            print(f"| L{lv} | {s} | {name[c['comm_family']]} | {c['comm']:.1f} | {c['comm_A']:.1f} | {c['comm_B']:.1f} | {name[c['nocomm_family']]} | {c['nocomm']:.1f} | "
                  f"{c['nocomm_A']:.1f} | {c['nocomm_B']:.1f} | {c['comm'] - c['nocomm']:+.1f} | {c['comm_B'] - c['nocomm_B']:+.1f} |")
        print()
    print("## 较强的通信家族换话\n\n| 关 | 种子 | 正常 | 静音 | 打乱内容 | 同一分支的话 | 另一分支的话 | 同−另 |\n|" + "---|" * 8)
    for (lv, s), c in C.items():
        print(f"| L{lv} | {s} | {c['comm']:.1f} | {c['muted']:.1f} | {c['shuffled']:.1f} | {c['same']:.1f} | {c['other']:.1f} | {c['same'] - c['other']:+.1f} |")
    print("\n## 每个家族（选中权重）与无干扰\n\n| 关 | 种子 | 家族 | 合计 | θ=A | θ=B | 无干扰 | 无干扰（末尾权重） |\n|" + "---|" * 8)
    low = []
    for lv, s in C:
        for f in COMM + NOCOMM:
            k = (lv, s, f, "chosen", "normal")
            n = rate(G, *k, "none")
            low += [f"L{lv} 种子 {s} {f} {n:.0f}"] if n < 90 else []
            print(f"| L{lv} | {s} | {f} | {rate(G, *k, 'mech2'):.1f} | {rate(G, *k, 'mech2', theta='A'):.1f} | {rate(G, *k, 'mech2', theta='B'):.1f} | {n:.1f} | "
                  f"{rate(G, lv, s, f, 'last', 'normal', 'none'):.1f} |")
    print(f"\n**无干扰低于 90%（选中权重）：** {'；'.join(low) or '无'}。\n")
    if not P:
        return
    print("## 卡在哪一步\n\n“说”= 听者首次拨 g 之前说出 NEED g 的局。“改变”= 只说一次 NEED g 与全程沉默相比，听者拨 g 的次数不同或首拨差 >10 步。胜率三项：自由 / 沉默 / 只说一次 NEED g。\n")
    print("| 关 | 家族 | 种子 | 时候 | 说：A | 说：B | 首次说 A / B | A、B 差别最大的请求 | 送到 | 听者改变 | A 胜率 | B 胜率 | 归类 |\n|" + "---|" * 13)
    f0 = lambda x: "—" if x is None else f"{x:.0f}"  # noqa: E731
    for p in P:
        r = stuck(p["rows"], p["group"])
        top = "—" if r["top"] is None else f"{('NEED', 'HOLD')[r['top'][0][0] - 1]} {r['top'][0][1]}：{r['top'][1]:+.0f}"
        w = lambda t: " / ".join(f0(r["win"][t, c]) for c in ("free", "silent", "told"))  # noqa: E731
        print(f"| L{p['level']} | {name[p['family']]} | {p['train_seed']} | {p['at']} | {r['said']['A']:.0f} | {r['said']['B']:.0f} | {f0(r['when']['A'])} / {f0(r['when']['B'])} | {top} | "
              f"{r['heard']:.0f} | {f0(r['moved'])} | {w('A')} | {w('B')} | {r['where']} |")


if __name__ == "__main__":
    probe = HERE / "scratch_probe.json.gz"
    tables(load(HERE / "scratch_games.jsonl.gz"), json.loads(gzip.open(probe, "rt").read()) if probe.exists() else [])
