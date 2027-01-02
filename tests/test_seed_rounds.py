"""Seeds that are played once: nobody else gets into them, and the files of the first round stay as they are."""
import asyncio
import contextlib
import io
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import eval_sema as es  # noqa: E402
import live_env  # noqa: E402
import seed_rounds as sr  # noqa: E402
import stage05_bench as bench  # noqa: E402
import stage05_conflict_set as chosen  # noqa: E402
import stage05_train as s5  # noqa: E402

STRETCHES = (*sr.SPENT, sr.SELECTION2, sr.TEST2)


def test_the_stretches_are_apart_and_the_programs_use_the_new_ones():
    assert STRETCHES == tuple(1_300_000_000 + k * 100_000_000 for k in range(5)) and max(STRETCHES) + 1000 < 2 ** 31
    assert (chosen.SET_SEED0, bench.TEST_SEED0, sr.REJUDGED) == (1_600_000_000, 1_700_000_000, (15,))
    assert all(x < sr.CLOSED_FROM for x in (s5.EVAL_SEED0, s5.CONFIRM_SEED0, s5.DESIGN_SEED0, bench.DEV_SEED0, 2 ** 30))


@pytest.mark.parametrize("seed", [s + k for s in STRETCHES for k in (0, 127)])
def test_no_way_in(seed):
    """Scenarios, games of the kernel, pages of the live game and seeds of the evaluation and of RL."""
    with pytest.raises(RuntimeError, match="played once"):
        cs.build_conflict_scenario(15, "mech2", seed=seed)
    for mech in ("none", "mech1", "mech2", "open"):
        with pytest.raises(RuntimeError, match="played once"):
            s5.eval_set(15, mech, 2, seed)
    env = object.__new__(s5.LevelEnv)
    with pytest.raises(RuntimeError, match="played once"):
        asyncio.run(env.play(None, [{"seed": 1}, {"seed": seed}], comm=False))
    with pytest.raises(RuntimeError, match="played once"):
        live_env.LivePool.open(object.__new__(live_env.LivePool), 0, 15, seed)


@pytest.mark.parametrize("seed", [s + k for s in STRETCHES for k in (0, 127)])
def test_the_pages_themselves_refuse_them(seed):
    """The layer below LevelEnv, which scripts call directly, also for games without a scenario; nothing gets to a page."""
    page = mock.Mock(evaluate=mock.AsyncMock(return_value="played"), goto=mock.AsyncMock(side_effect=AssertionError("loaded")))
    pool = object.__new__(br.RolloutPool)
    pool.managers, pool.base, pool.loads = [mock.Mock(page=page)], "http://127.0.0.1/", []
    with pytest.raises(RuntimeError, match="played once"):
        asyncio.run(pool.run_page(0, None, {"episodes": [{"seed": 1}, {"seed": seed}]}))
    with pytest.raises(RuntimeError, match="played once"):
        asyncio.run(pool.load(0, 15, seed=seed))
    page.evaluate.assert_not_called()
    assert asyncio.run(pool.run_page(0, None, {"episodes": [{"seed": 1}]})) == "played"
    if seed >= sr.SELECTION2:
        with sr.opened(seed - seed % 1000, 128):
            assert asyncio.run(pool.run_page(0, None, {"episodes": [{"seed": seed}]})) == "played"


def test_evaluation_and_rl_stop_before_them():
    assert es.episode_seed(12_999, 31, 7) == 1_299_931_007 and es.episode_seed(None, 1, 0) is None
    for base in (13_000, 14_000, 15_000, 16_000, 17_000, 10 ** 6):
        with pytest.raises(RuntimeError, match="played once"):
            es.episode_seed(base, 1, 0)


def test_rl_says_so_at_the_start_and_the_present_configs_are_clear():
    import train_grpo as tg
    last = lambda c: es.episode_seed(c.get("seed", 0) + (c["num_iterations"] - 1) * 100, 32, c.get("group_size", 8) - 1)  # noqa: E731
    configs = [json.loads(f.read_text()) for f in (ROOT / "configs" / "rl").glob("*.json")]
    assert configs and all(last(c) < sr.CLOSED_FROM for c in configs)
    with pytest.raises(RuntimeError, match="played once"):                # iteration 131 would have been the first one in them
        tg.run_training(tg.TrainGRPOConfig(num_iterations=131, output_dir="/nonexistent/x"))


def test_only_the_new_stretches_open_and_only_while_they_are_played():
    for spent in (*sr.SPENT, 1_800_000_000, 5):
        with pytest.raises(RuntimeError, match="spent or were never"), sr.opened(spent, 128):
            pass
    with pytest.raises(ZeroDivisionError), sr.opened(sr.SELECTION2, 128):
        assert len(s5.eval_set(15, "mech2", 256, sr.SELECTION2)) == 256
        for other in (sr.SELECTION2 + 128, sr.TEST2, 1_500_000_000):
            with pytest.raises(RuntimeError, match="played once"):
                sr.guard(other)
        1 / 0
    with pytest.raises(RuntimeError, match="played once"):
        sr.guard(sr.SELECTION2)


def test_nobody_else_opens_them_or_names_them():
    for f in (ROOT / "tools").glob("*.py"):
        text = f.read_text(encoding="utf-8")
        if f.name not in ("seed_rounds.py", "stage05_conflict_set.py", "stage05_bench.py"):
            assert "sr.opened" not in text and "seed_rounds.opened" not in text, f.name
            code = re.sub(r"#.*", "", text)
            assert not re.search(r"\b1_?[3-7]00_?000_?000\b", code), f.name


def test_the_files_of_the_first_round_are_as_they_were(tmp_path):
    sr.first_kept(ROOT)
    assert sr.read_first(sr.FIRST_REPORT, ROOT)["real_conflict"]["mech2"]["result"] == "FAIL"
    assert sr.read_first("test_seeds_opened.json", ROOT)["seed0"] == 1_500_000_000
    with pytest.raises(RuntimeError, match="gone or changed"):
        sr.first_kept(tmp_path)
    f = tmp_path / sr.FOLDER / sr.FIRST_REPORT
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    with pytest.raises(RuntimeError, match="not the file"):
        sr.read_first(sr.FIRST_REPORT, tmp_path)


def _refused(main, argv):
    with contextlib.redirect_stderr(io.StringIO()) as err, pytest.raises(SystemExit):
        with mock.patch.object(sys, "argv", ["x", *argv]):
            main() if main is bench.main else main(argv)
    return err.getvalue()


def test_no_run_writes_over_them():
    folder = ROOT / sr.FOLDER
    with mock.patch.object(bench, "run_all", side_effect=AssertionError("played")), mock.patch.object(chosen, "run_all", side_effect=AssertionError("played")):
        assert "first round" in _refused(bench.main, ["--dev"])               # a trial writes the plain names, by default into that folder
        assert "first round" in _refused(chosen.main, ["--teachers", str(folder / "teachers_v33"), "--out", str(folder / "selection_approved.json"), "--dev", "--levels", "15"])
        for argv, why in ((["--out", str(folder / "conflict_set.json")], "conflict_set_2.json"), (["--out", str(chosen.LIST), "--levels", "15", "17"], "levels [15]"),
                          (["--out", str(chosen.LIST), "--pairs", "64"], "128 pairs")):
            assert why in _refused(chosen.main, ["--teachers", str(folder / "teachers_v33"), *argv])


def test_without_approval_nothing_opens():
    """Until the user's approvals are committed, both stretches are closed; and none of the old approvals fits."""
    for check, new, old in ((chosen.check_approved, chosen.APPROVAL, "selection_approved.json"), (bench.check_test_approved, bench.TEST_APPROVAL, "final_test_approved.json")):
        assert new.name not in sr.FIRST_FILES
        with pytest.raises(RuntimeError, match="not an approval"):
            check(new.with_name(old))
        with pytest.raises(RuntimeError, match="locked: no"):
            check(new.with_name("there_is_none.json"))
    for f in (chosen.OPENED, chosen.CHANNEL_OPENED, chosen.LIST, bench.OPENED):
        assert f.name not in sr.FIRST_FILES


def test_the_weights_of_level_15_have_to_be_new_and_no_others():
    old = sr.read_first(sr.FIRST_LIST, ROOT)["weights_sha256"]
    new = {k: "new" if k.endswith("level_15.pt") and not k.startswith("view/") else h for k, h in old.items()}
    chosen.check_new_weights(new, ROOT)
    for wrong in (old, {**new, "oracle_comm/level_15.pt": old["oracle_comm/level_15.pt"]}, {**new, "view/level_15.pt": "new"}, {**new, "no_comm_gru/level_17.pt": "new"}):
        with pytest.raises(RuntimeError, match="have to be new and nothing else"):
            chosen.check_new_weights(wrong, ROOT)


def test_draws_of_the_data_stay_below():
    import gen_teacher_data as gtd
    rng = random.Random(1)
    assert max(gtd.draw_scenario_seed(rng) for _ in range(5000)) < gtd.SCENARIO_SEEDS < sr.CLOSED_FROM
    assert subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(bench.TEST_APPROVAL)]).returncode == 1        # git would show it
