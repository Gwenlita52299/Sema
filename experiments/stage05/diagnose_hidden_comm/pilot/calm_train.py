"""PLAN.md, section 5: level 31 with more undisturbed games. The same options as tools/report_train.py, which it runs.

  python calm_train.py --family no_comm_gru --seed 1 --out DIR

The mixture is 50 / 25 / 25 instead of 20 / 40 / 40 and everything is 1.6 times as much: 1.28e6 steps, 26 instead of 16 draws of games per round of
distillation. So the games with a mechanism stay as many as they were, and the undisturbed ones are 4 times as many. The same for all four families.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
import report_trial as rt  # noqa: E402

MORE, MIX = 1.6, (("none", 0.5), ("mech1", 0.25), ("mech2", 0.25))


def calm(s5) -> None:
    distill = s5.distill

    async def longer(*a, **kw):
        return await distill(*a, batch=round(10_000 * MORE), **kw)
    s5.MIX, s5.distill = MIX, longer


if __name__ == "__main__":
    import report_train
    groups = rt.use_groups

    def use_groups():                                      # report_train calls it once the sizes are set, right before the training
        groups()
        calm(sys.modules["stage05_train"])
    rt.use_groups = use_groups
    sys.argv += ["--level", "31", "--steps", str(8e5 * MORE)]
    report_train.main()
