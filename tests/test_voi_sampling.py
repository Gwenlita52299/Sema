"""Stage 2.5: which messages of an episode are forked, and what the results look like when every kind counts as often as it was said."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import voi_estimator as ve  # noqa: E402
import voi_offline as vo  # noqa: E402
from test_unlabelled_messages import ASK, _env, _header, _teacher  # noqa: E402


@pytest.mark.parametrize("kinds, limit, want", [
    ("HHAHRHN", 4, [0, 2, 4, 6]), ("HHAHRHN", 5, [0, 1, 2, 4, 6]), ("HHAHRHN", 2, [0, 2]), ("HHH", 2, [0, 1]), ("", 3, []), ("HR", 8, [0, 1]), ("HR", 0, [])])
def test_first_of_every_kind_then_the_earliest(kinds, limit, want):
    assert vo.choose_events(list(kinds), limit) == want


def test_the_episode_is_the_same_whatever_is_forked():
    """The forks come after the episode: same log, and the weights add up to the messages said."""
    script = {0: 1, 2: 1, 3: 1}
    runs = []
    for limit in (0, 1, 4):
        env = _env()
        events, info = vo.play_episode(env, vo.teacher_decider(env, _teacher(script), _header, 0.0), episode="e", k=1, max_steps=6, seed=0, max_events=limit)
        runs.append((info["steps_log"], info["queue_log"], info["return"], info["gamma_phi_end"]))
        assert len(events) <= limit and info["events"] == len(events)
        if events:
            assert sum(e.weight for e in events) == pytest.approx(sum(info["messages_by_kind"].values())) and events[0].msg_text.startswith(ASK)
    assert runs[0] == runs[1] == runs[2]


def event(i, kind, gain, weight, hidden_from_h8=False):
    def branch(extra):
        r = [0.0] * 40
        r[39 if hidden_from_h8 else 0] = extra
        return ve.BranchRollout(seed=i, rewards=r, values=[0.0] * 40, dones=[False] * 39 + [True], tau_event=5, full_episode_return=extra)
    return ve.CalibrationEvent(event_id=f"ep{i}/0/fb", level=5, sender="fb", emit_step=0, msg_text=f"{kind} x", deliver_branches=[branch(gain)],
                               drop_branches=[branch(0.0)], delta_j_inf=gain, weight=weight)


def test_weights_count_a_message_as_often_as_it_was_said():
    events = [event(0, "HOLD", 1.0, 9.0, hidden_from_h8=True), event(1, "REPORT", 2.0, 1.0)]
    res = ve.weighted_results(events, ve.VoIConfig(), 8)
    assert ve._score_horizons(events, ve.VoIConfig(), intervals=False)["8"].sign_accuracy == 0.5
    assert res["as_often_as_said"]["8"]["sign_accuracy"] == 0.1
    assert (res["by_kind"]["REPORT"]["forked"], res["by_kind"]["REPORT"]["sign_accuracy_h_star"], res["by_kind"]["HOLD"]["said"]) == (1, 1.0, 9.0)
    assert ve.weighted_results(events[:1], ve.VoIConfig(), 8)["by_kind"]["REPORT"]["forked"] == 0      # it always has its line


def test_weighted_rho_is_rho_of_the_repeated_events():
    rng = np.random.default_rng(0)
    p, t, w = rng.normal(size=12).round(1), rng.normal(size=12).round(1), rng.integers(1, 5, 12)
    assert ve._weighted_spearman(p, t, w) == pytest.approx(ve.spearman_rank_corr(list(np.repeat(p, w)), list(np.repeat(t, w))))
