"""How the verdict of the second test depends on level 15. The four other levels are drawn from the games of the FIRST test (pairs with replacement), level 15 from
given win rates per branch: communicating family (A, B), no channel always wins A and never B (50 %). Verdict as in the test: mean >= .25 and lower end of the
bootstrap (levels, then pairs; baseline max(no channel, 50 %) recomputed) > 0."""
import json
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
L = json.loads((E / "episodes.json").read_text())
L = L if isinstance(L, list) else L.get("levels", L)
L = {int(x["level"]): x for x in (L.values() if isinstance(L, dict) else L)}
per = json.loads((E / "oracle_delta.json").read_text())["real_conflict"]["mech2"]["per_level"]
rng = np.random.default_rng(0)


def pairs(lv: int, fam: str) -> np.ndarray:
    got = {}
    for e in L[lv]["families"][fam]["episodes"]["mech2"]:
        got.setdefault(e["seed"], {})[e["theta"]] = e["win"]
    return np.array([(v["A"] + v["B"]) / 2 for _, v in sorted(got.items())])


REST = [(pairs(int(k), x["oracle"]), pairs(int(k), x["strong_no_comm"])) for k, x in per.items() if int(k) != 15]


def verdict(data: list, n: int = 1000) -> tuple[float, float]:
    d, K = [c.mean() - max(.5, b.mean()) for c, b in data], len(data)
    boot = []
    draws = np.empty((n, K))                               # the level's own mean, resampled by pairs; each slot is an independent resample
    which = rng.integers(K, size=(n, K))
    for k, (c, b) in enumerate(data):
        m = which == k
        i = rng.integers(len(c), size=(m.sum(), len(c)))
        draws[m] = c[i].mean(1) - np.maximum(.5, b[i].mean(1))
    boot = draws.mean(1)
    return float(np.mean(d)), float(np.percentile(boot, 2.5))


rows = []
for a, b in ((0, 0), (.3, 0), (.42, 0), (.5, 0), (.6, 0), (.7, 0), (.8, 0), (.9, 0), (1, 0), (.9, .3), (.9, .6), (.9, .9)):
    ok, lo, me = [], [], []
    for _ in range(300):
        data = [(c[i], n_[i]) for c, n_ in REST for i in [rng.integers(len(c), size=len(c))]]
        data.append((((rng.random(128) < a) + 0. + (rng.random(128) < b)) / 2, np.full(128, .5)))
        m, l = verdict(data, 600)
        ok.append(m >= .25 and l > 0), lo.append(l), me.append(m)
    rows.append([a, b, (a + b) / 2 - .5, np.mean(me), np.median(lo), np.mean(ok)])
print("| 通信 L15 θ=A / θ=B | L15 的 ΔJ | 平均 ΔJ | 95% 下限（中位） | 判通过的比例 |\n|---|--:|--:|--:|--:|")
for a, b, d, m, l, k in rows:
    print(f"| {100*a:.0f}% / {100*b:.0f}% | {100*d:+.0f} | {100*m:+.1f} | {100*l:+.1f} | {100*k:.0f}% |")
print("only the four other levels:", [round(100 * x, 1) for x in verdict(REST, 5000)])
