"""Without a mask the fix must change nothing: `view` plays 24 levels in one kernel; hashes of every observation, action and state.

  python unmasked.py --kernel <repo> --weights <dir> --out <file>       # once for each kernel, then compare the two files
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", type=Path, required=True)
ap.add_argument("--weights", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out, a.weights = a.out.resolve(), a.weights.resolve()
sys.path.insert(0, str(a.kernel.resolve() / "tools"))
os.chdir(a.kernel)
import stage05_train as s5  # noqa: E402


async def main() -> None:
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for level in s5.dp.TRAIN_LEVELS:
        if any(k.startswith(f"{level:02d} ") for k in res):    # after an interruption; written once a level is complete
            continue
        async with s5.LevelEnv(level) as env:
            pol = s5.tt.TeacherPolicy.from_checkpoint(a.weights / "view" / f"level_{level:02d}.pt", device="cpu")
            t = float(pol.metadata.get("temperature", 0.0))
            for name, mech, n in (("none", "none", 8), ("mech1", "mech1", 4), ("open", "open", 4)):
                if name != "none" and {"mech1": "mech1", "open": "mech2"}[name] not in s5.selection_scenarios(level):
                    continue
                sets = [(dict(e, conflict=s5.lift(c).to_js_config()) if name != "none" else e) for e, c in s5.eval_set(level, mech, n, s5.DESIGN_SEED0 if hasattr(s5, "DESIGN_SEED0") else 3_000_000)]
                for k, ep in enumerate(await env.play(s5.at_temperature(pol.actor, t), sets, comm=False, greedy=not t, protocol=None)):
                    h = hashlib.sha256()
                    for x in ("obs", "actions", "states", "logp"):
                        h.update(ep[x].tobytes())
                    res[f"{level:02d} {name} {k}"] = f"{ep['outcome']} {ep['steps']} {h.hexdigest()}"
        a.out.write_text(json.dumps(res, indent=1))
    print("done", len(res))


asyncio.run(main())
