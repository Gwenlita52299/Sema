"""Win rate of Stage 0.5 teachers at the temperature they were selected with and greedily, by the evaluation of Stage 0.5.

    python experiments/train_prep/temperature_check.py <teachers directory> oracle_comm:1 oracle_comm_gru:4
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import stage05_train as st  # noqa: E402
import train_teacher as tt  # noqa: E402


async def main() -> None:
    for arg in sys.argv[2:]:
        family, level = arg.split(":")
        policy = tt.TeacherPolicy.from_checkpoint(Path(sys.argv[1]) / family / f"level_{int(level):02d}.pt", device="cpu")
        chosen, rate = policy.metadata["temperature"], {}
        async with st.LevelEnv(int(level)) as env:
            for t in {chosen, 0.0}:
                res = await st.evaluate(env, policy.actor, True, {"mech1": 24, "mech2": 24}, 777000, t)
                rate[t] = round(sum(e["win"] for eps in res.values() for e in eps) / 48, 3)
        print(family, level, "selected temperature", chosen, rate, flush=True)


asyncio.run(main())
