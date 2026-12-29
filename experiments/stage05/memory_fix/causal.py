"""The trained weights in the kernel as trained and in the kernel with the fix: 128 pairs per mechanism, selection seeds.

  python causal.py --kernel <repo> --name old|new --weights <dir> --levels ... --out <dir>

The weights were trained with the wrong waypoints, so no gain here does not show that the fault did no harm.
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", type=Path, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--weights", type=Path, required=True)
ap.add_argument("--levels", type=int, nargs="*", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--pairs", type=int, default=128)
a = ap.parse_args()
a.out, a.weights = a.out.resolve(), a.weights.resolve()
sys.path.insert(0, str(a.kernel.resolve() / "tools"))
os.chdir(a.kernel)
import stage05_train as s5  # noqa: E402

FAMILIES = ("no_comm_mlp", "no_comm_gru", "oracle_comm", "oracle_comm_gru")


async def main() -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    for level in a.levels:
        async with s5.LevelEnv(level) as env:
            for fam in FAMILIES:
                f, to = a.weights / fam / f"level_{level:02d}", a.out / f"{a.name}_{level:02d}_{fam}.json"
                if not f.with_suffix(".done").exists() or to.exists():
                    continue
                meta = json.loads(f.with_suffix(".json").read_text())
                pol = s5.tt.TeacherPolicy.from_checkpoint(f.with_suffix(".pt"), device="cpu")
                comm = fam.startswith("oracle")
                res = await s5.evaluate(env, pol.actor, comm, {m: 2 * a.pairs for m in s5.selection_scenarios(level) if m != "none"},
                                        s5.CONFIRM_SEED0, float(pol.metadata.get("temperature", 0.0)),
                                        protocol=s5.PROTOCOL_STRICT if comm else None,
                                        active_budget=meta["active_budget"], t_nom=meta["t_nom_view"])
                to.write_text(json.dumps({m: [{"seed": e["seed"], "tau": e["tau"], "theta": e["theta"], "outcome": e["outcome"], "steps": e["steps"],
                                               "won": bool(e["active_win" if m == "mech1" else "win"])} for e in r] for m, r in res.items()}))
                print(a.name, level, fam, {m: round(sum(e["active_win" if m == "mech1" else "win"] for e in r) / len(r), 3) for m, r in res.items()}, flush=True)


asyncio.run(main())
