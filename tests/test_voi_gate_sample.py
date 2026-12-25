"""The admission gate of Stage 2.5: how much data a verdict needs, and that no episode is used twice."""
import dataclasses
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import critic_ccg as cc  # noqa: E402
import voi_estimator as ve  # noqa: E402
import voi_offline as vo  # noqa: E402

H8 = ve.VoIConfig(horizons=(8,), bootstrap_samples=200)


def event(ep, n, level, gain, predicted=None):
    """A message worth `gain` whose VoI at any horizon is `predicted` (the same if not given)."""
    p = gain if predicted is None else predicted
    b = lambda r: [ve.BranchRollout(seed=0, rewards=[r], values=[0.0], dones=[True], tau_event=1)]  # noqa: E731
    return ve.CalibrationEvent(event_id=f"{ep}/{n:04d}/fb", level=level, sender="fb", emit_step=n, msg_text="",
                               deliver_branches=b(p), drop_branches=b(0.0), delta_j_inf=gain)


def events(n, levels, *, wrong=0, tag="s", per_episode=4):
    """`wrong` of the n events get the wrong sign."""
    rng = random.Random(0)
    out = []
    for i in range(n):
        g = rng.choice((-1, 1)) * rng.uniform(0.5, 2.0)
        ep = i // per_episode
        out.append(event(f"{tag}{ep}", i, cs.TRAIN_LEVELS[ep % levels], g, -g if i < wrong else None))
    return out


def test_a_small_sample_gives_no_verdict_whatever_it_says():
    good = ve.run_offline_calibration_gate(events(200, 12), cfg=H8)
    assert (good.passed, good.verdict, good.shortfall) == (True, "通过", [])
    for evs, missing in ((events(199, 12), 1), (events(200, 11), 1), (events(8, 2), 2)):
        for bad in (evs, [dataclasses.replace(e, delta_j_inf=-e.delta_j_inf) for e in evs]):       # neither passed nor failed
            res = ve.run_offline_calibration_gate(bad, cfg=H8)
            assert res.passed is None and res.verdict == "样本不足，未判定" and len(res.shortfall) == missing
            assert res.per_horizon["8"].passes_gate is None
    assert ve.run_offline_calibration_gate([], cfg=H8).passed is None


def test_messages_without_effect_do_not_fill_the_sample():
    padded = events(150, 12) + [event(f"z{i}", i, cs.TRAIN_LEVELS[12 + i % 12], 0.0) for i in range(100)]
    d = ve.run_offline_calibration_gate(padded, cfg=H8).to_dict()
    assert (d["passed"], d["n_events"], d["n_effect_events"], d["n_zero_events"], len(d["levels"])) == (None, 250, 150, 100, 12)


def test_thresholds_are_applied_to_the_point_estimates():
    assert (ve.VoIConfig.sign_acc_threshold, ve.VoIConfig.spearman_threshold) == (0.85, 0.75)
    assert (ve.VoIConfig.min_effect_events, ve.VoIConfig.min_levels) == (200, 12)
    # 14% wrong signs: the accuracy is above 85% though its interval reaches below; the rank correlation decides.
    cfg = dataclasses.replace(H8, spearman_threshold=0.0)
    res = ve.run_offline_calibration_gate(events(400, 12, wrong=56), cfg=cfg)
    m = res.per_horizon["8"]
    assert m.sign_accuracy == pytest.approx(0.86) and m.sign_accuracy_ci95[0] < 0.85 < m.sign_accuracy_ci95[1]
    assert res.passed is True
    assert ve.run_offline_calibration_gate(events(400, 12, wrong=61), cfg=cfg).passed is False


def test_no_episode_in_two_parts():
    a, b, c = (events(200, 12, tag=t) for t in "abc")
    two = ve.VoIConfig(horizons=(8, 32), bootstrap_samples=50)
    assert ve.run_offline_calibration_gate(c, select_events=b, cfg=two).passed is True
    with pytest.raises(ValueError, match="select and score"):
        ve.run_offline_calibration_gate(c, select_events=b + c[:1], cfg=two)
    with pytest.raises(ValueError, match="needs `select_events`"):
        ve.run_offline_calibration_gate(c, cfg=two)
    critic = cc.CCGPrivilegedCritic(state_dim=96, hidden_dim=8)
    for kw, what in ((dict(fit_events=c), "fit and score"), (dict(fit_events=b, select_events=b), "fit and select"),
                     (dict(select_events=b), "needs `critic` and `fit_events`")):
        with pytest.raises(ValueError, match=what):
            ve.run_offline_calibration_gate(c, cfg=two, critic=critic, calibrate_critic_steps=1, **kw)
    # The critic fitted beforehand, then scored on the same episodes
    fitted = [dataclasses.replace(e, s_tilde_deliver=np.zeros(96, np.float32), s_tilde_drop=np.zeros(96, np.float32)) for e in a]
    ve.fit_offline_critic(fitted, critic, steps=1)
    with pytest.raises(ValueError, match="earlier fit"):
        ve.run_offline_calibration_gate(a, cfg=H8, critic=critic)
    assert ve.run_offline_calibration_gate(c, cfg=H8, critic=critic).passed is True
    with pytest.raises(ValueError, match="not training levels"):
        ve.run_offline_calibration_gate([event("h", 0, 10, 1.0)], cfg=H8)


def test_h_star_is_chosen_on_its_own_part():
    """H = 8 looks right on the part it is chosen on and is wrong on the scored one: the gate fails, it does not switch."""
    def late(ep, i, lv, g, early):
        d = ve.BranchRollout(seed=0, rewards=[0.0] * 40, values=[0.0] * 40, dones=[False] * 39 + [True], tau_event=40)
        d = dataclasses.replace(d, rewards=[0.0] * 20 + [g] + [0.0] * 19, values=[early] * 40)
        return ve.CalibrationEvent(f"{ep}/{i}/fb", lv, "fb", i, "", [d], [dataclasses.replace(d, rewards=[0.0] * 40, values=[0.0] * 40)], g)

    rng, sel, sc = random.Random(1), [], []
    for i in range(240):
        g, lv = rng.choice((-1, 1)) * rng.uniform(0.5, 2.0), cs.TRAIN_LEVELS[i % 12]
        sel.append(late(f"a{i}", i, lv, g, g))
        sc.append(late(f"b{i}", i, lv, g, -g))
    cfg = ve.VoIConfig(horizons=(8, 32), gamma=1.0, bootstrap_samples=50)
    res = ve.run_offline_calibration_gate(sc, select_events=sel, cfg=cfg)
    assert (res.selected_h_star, res.passed) == (8, False)


def test_intervals_resample_episodes():
    """Copying every event k times within its episode adds no information; the interval must stay as wide."""
    base = [e for e in events(60, 12, wrong=12, per_episode=1)]
    copies = [dataclasses.replace(e, event_id=f"{e.episode}/{k}/fb") for e in base for k in range(5)]
    apart = [dataclasses.replace(e, event_id=f"{e.episode}_{k}/0/fb") for e in base for k in range(5)]
    width = {}
    for name, evs in (("base", base), ("copies", copies), ("apart", apart)):
        m = ve.run_offline_calibration_gate(evs, cfg=dataclasses.replace(H8, bootstrap_samples=1000)).per_horizon["8"]
        for ci, x in ((m.sign_accuracy_ci95, m.sign_accuracy), (m.spearman_ci95, m.spearman_rho)):
            assert ci[0] < x < ci[1]
        width[name] = m.sign_accuracy_ci95[1] - m.sign_accuracy_ci95[0]
    assert width["copies"] == pytest.approx(width["base"], rel=0.1) and width["apart"] < 0.6 * width["base"]
    assert width["base"] == pytest.approx(2 * 1.96 * (0.8 * 0.2 / 60) ** 0.5, rel=0.15)
    one = ve.run_offline_calibration_gate([event("e", i, 5, 1.0 + i) for i in range(5)], cfg=H8).per_horizon["8"]
    assert one.sign_accuracy_ci95 is None and one.spearman_ci95 is None


def test_fast_rank_correlation_is_the_exact_one():
    rng = np.random.default_rng(0)
    for n in (2, 5, 40):
        x, y = rng.integers(0, 6, n).astype(float), rng.integers(0, 6, n).astype(float)
        assert ve._spearman_np(x, y) == pytest.approx(ve.spearman_rank_corr(list(x), list(y)), abs=1e-12)


def test_split_of_a_run():
    evs = [event(f"L{lv:02d}_{k}", i, lv, 1.0) for lv in cs.TRAIN_LEVELS for k in range(4) for i in range(3)]
    parts = vo.split_episodes(evs)
    eps = {k: {e.episode for e in v} for k, v in parts.items()}
    assert {k: len(v) for k, v in eps.items()} == {"fit": 24, "select": 24, "score": 48}
    assert not (eps["fit"] & eps["select"] or eps["fit"] & eps["score"] or eps["select"] & eps["score"])
    assert len({e.level for e in parts["score"]}) == 24
    few = vo.split_episodes([event(f"e{k}", 0, 5, 1.0) for k in range(3)])
    assert all(few.values())
