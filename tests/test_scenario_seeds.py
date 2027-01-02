"""The scenarios of the data are not those that choose the levels or those of the final test."""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import seed_rounds as sr  # noqa: E402
import stage05_bench as bench  # noqa: E402
import stage05_conflict_set as chosen  # noqa: E402

USERS = ("gen_teacher_data", "measure_message_funnel", "check_aim", "dagger_rewind", "voi_offline")


class Top(random.Random):
    """Always the largest number that may be drawn."""

    def randrange(self, start, stop=None, step=1):
        return (start if stop is None else stop) - 1


def test_seeds_stay_below_the_selection_and_the_test():
    first = min(*sr.SPENT, chosen.SET_SEED0, bench.TEST_SEED0)      # the spent ones stay out of the data too
    assert first == sr.CLOSED_FROM == 1_300_000_000
    top = gtd.draw_scenario_seed(Top())
    assert top == gtd.SCENARIO_SEEDS - 1 and top + 1009 * 900 < first      # also those made from it: t * 31, 1009 per segment
    rng = random.Random(0)
    drawn = [gtd.draw_scenario_seed(rng) for _ in range(20000)]
    assert 0 <= min(drawn) and max(drawn) < first and max(drawn) > 0.99 * gtd.SCENARIO_SEEDS


def test_the_conflict_of_an_episode_gets_such_a_seed(monkeypatch):
    got = []
    real = cs.build_conflict_scenario
    monkeypatch.setattr(cs, "build_conflict_scenario", lambda *a, **k: got.append(k["seed"]) or real(*a, **k))
    cfg = gtd.DataGenConfig(levels=(4,))
    for n in range(300):
        gtd.sample_conflict_config(4, cfg, random.Random(n))
    assert len(got) == 300 and all(0 <= s < gtd.SCENARIO_SEEDS for s in got)
    assert gtd.sample_conflict_config(4, cfg, random.Random(7)) == gtd.sample_conflict_config(4, cfg, random.Random(7))


def test_nobody_draws_them_otherwise():
    for name in USERS:
        text = (ROOT / "tools" / f"{name}.py").read_text(encoding="utf-8")
        assert re.search(r"draw_scenario_seed\(r", text) and not re.search(r"2 ?\*\* ?3[012]|1 ?<< ?3[012]", text), name


def test_the_seed_of_a_request_stays_below_them_too():
    import eval_sema as es
    assert es.REQUEST_SEEDS == gtd.SCENARIO_SEEDS
    assert all(0 <= es.request_seed(s, t, r) < gtd.SCENARIO_SEEDS for s in (0, 7, 1_471_817, gtd.SCENARIO_SEEDS - 1) for t in (0, 700) for r in ("fb", "wg"))
