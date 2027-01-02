"""Where the games of play15.py stop.  python where.py NEW.json"""
import json, sys
from collections import Counter
import numpy as np
d = json.load(open(sys.argv[1]))
for f, g in d["families"].items():
    ref = g["ref"]; print("\n==", f, "temperature", g["temperature"], "route", ref["route_len"])
    if f == next(iter(d["families"])): print("sync (step, group, on, who):", ref["sync"])
    for c in ("none", "fog only", "mech2 A", "mech1 tau 0", "mech2 B"):
        R = g["games"][c]; lost = [r for r in R if not r["win"]]
        at = np.array([[a[0] for a in r["at"]] for r in R]); med = lambda x: [int(v) for v in np.median(x, 0)]
        sp = [r["split"] for r in R if r.get("split")]
        print(f"{c:12s} win {len(R)-len(lost)}/{len(R)} furthest on the route fb/wg {med(at)}  slower one, quartiles {np.percentile(at.min(1),[25,50,75]).astype(int).tolist()}",
              "| first other key", int(np.median([s[0] for s in sp if s[0] is not None])) if sp else "-", "| 64 px apart", int(np.median([s[1] for s in sp if s[1] is not None])) if sp else "-",
              "| groups ever open", dict(Counter(k for r in R for k in r["first_open"]).most_common()), "| standing still at the end fb/wg", [round(np.mean([max(r['span'][i]) < 24 for r in lost]), 2) for i in (0, 1)] if lost else "-")
        if lost and c != "none":
            for i, n in enumerate(("fb", "wg")):
                print("     ", n, "ends near", Counter(tuple(int(round(v / 64) * 64) for v in r["end"][i]) for r in lost).most_common(3), "waypoint", Counter(tuple(r["way"][i]) for r in lost).most_common(2))
