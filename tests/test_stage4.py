"""Stage 4: that the baselines differ in what they are said to differ in, and that holdout levels stay shut."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import behavior_metrics as bm  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import eval_matrix as em  # noqa: E402
import eval_sema as es  # noqa: E402
import matrix_runner as mr  # noqa: E402
import mech_validator as mv  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402

MODEL = ROOT / "models" / "GameScaling-0.8B-S3"
needs_model = pytest.mark.skipif(not (MODEL / "tokenizer_config.json").is_file(), reason="needs the released model's processor")


def config(tmp_path, **kw):
    f = tmp_path / "m.json"
    f.write_text(json.dumps({"models": {b: "m" for b in mr.BASELINES if b != "oracle_comm"}, "teacher": "t", "levels": [5],
                             "mechanisms": ["mech1"], "seeds": [0], **kw}))
    return f


@pytest.mark.parametrize("level", cs.HOLDOUT_LEVELS)
def test_holdout_levels_are_refused_before_anything_is_opened(tmp_path, level):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Holdout guard"):
        mr.main(["--config", str(config(tmp_path, levels=[5, level])), "--out", str(out)])
    # Without a conflict mechanism there used to be no guard at all.
    with pytest.raises(ValueError, match="Holdout guard"):
        es.main(["--levels", str(level), "--mechanism", "none", "--policy", "noop", "--out", str(out)])
    assert not out.exists()


def test_the_final_evaluation_has_its_flag_and_every_baseline_a_checkpoint(tmp_path):
    f = config(tmp_path, levels=list(cs.HOLDOUT_LEVELS), seeds=[0, 1, 2], mechanisms=["mech1", "mech2"], teacher=None, hiding=cs.PLAIN_FOG)
    assert mr.load_config(f, allow_holdout=True)["levels"] == list(cs.HOLDOUT_LEVELS)       # read only, nothing is played
    with pytest.raises(SystemExit, match="no checkpoint"):
        mr.load_config(config(tmp_path, models={"sema": "m"}), allow_holdout=False)
    assert set(mr.BASELINES) == set(em.ORAL_BASELINES)


def test_the_teacher_is_asked_for_on_training_levels_and_refused_on_holdout_levels(tmp_path):
    with pytest.raises(SystemExit, match="oracle_comm"):
        mr.load_config(config(tmp_path, teacher=None), allow_holdout=False)
    with pytest.raises(SystemExit, match="not played on holdout"):
        mr.load_config(config(tmp_path, levels=[10], hiding=cs.PLAIN_FOG), allow_holdout=True)
    with pytest.raises(SystemExit, match="training and holdout levels in one matrix"):
        mr.load_config(config(tmp_path, levels=[5, 10], teacher=None), allow_holdout=True)


def test_ccr_is_measured_on_training_levels_and_nowhere_else():
    def recs(levels, baselines, won):
        return [em.EpisodeEvalRecord(b, "mech1", 0, lv, success=i < won[b], steps=3) for b in baselines for i, lv in enumerate(levels)]

    won = dict(dict.fromkeys(em.ORAL_BASELINES, 1), sema=3, oracle_comm=4)
    train = em.evaluate_oral_matrix(recs([1, 2, 4, 5], em.ORAL_BASELINES, won), seeds=[0])
    c = train["main_matrix"]["cells"]["mech1"]["sema"]
    assert c["delta_j_oracle"] == 0.75 and c["ccr"] == pytest.approx(2 / 3, abs=1e-4) and "ccr" not in train["not_measured"]
    assert "训练关参考上界" in em.generate_oral_report(train)

    held = list(cs.HOLDOUT_LEVELS[:4])                     # made-up records; nothing is opened
    sweep = [em.EpisodeEvalRecord("sema", "mech1", 0, held[0], success=True, steps=3, comm_tokens=5, lambda_tok=0.01)]
    s = em.evaluate_oral_matrix(recs(held, em.HOLDOUT_BASELINES, won), pareto_records=sweep, seeds=[0])
    cells = s["main_matrix"]["cells"]["mech1"]
    assert "oracle_comm" not in cells and "ccr" in s["not_measured"]
    assert all(x["ccr"] == x["delta_j_oracle"] == "not measured" for x in cells.values())
    assert s["rate_distortion_pareto"]["points"][0]["ccr"] == "not measured"
    row = next(x for x in em.generate_oral_report(s).splitlines() if x.startswith("| `sema`"))
    assert row.count("not measured") == 2 and "oracle" not in row
    # Anchors from other levels, or one of the two, are no anchors; and a teacher on a holdout level is an error.
    part = em.aggregate_main_matrix(recs([1, 2], ["sema"], won) + recs([1, 2, 4], ["oracle_comm", "equal_compute_no_comm"], won))
    assert part["cells"]["mech1"]["sema"]["ccr"] == "not measured"
    assert em.aggregate_main_matrix(recs([1, 2], ["sema", "oracle_comm", "no_comm"], won))["cells"]["mech1"]["sema"]["ccr"] == "not measured"
    with pytest.raises(ValueError, match="training levels only"):
        em.aggregate_main_matrix(recs(held, em.ORAL_BASELINES, won))
    with pytest.raises(ValueError, match="training levels only"):
        em.build_oral_matrix_plan(baselines=em.ORAL_BASELINES)


def test_sham_messages_keep_form_and_length_and_nothing_else():
    devices = se.load_sidecar(5)["devices"]
    for i, said in enumerate(["NEED green platform @5,4: my route is blocked here", "HOLD blue lever @2,3", "ACK #1: on it", "READY #2",
                              "REPORT green platform @5,4 open: seen here", "REPORT blue wind @2,3 closed"] * 25):
        sham = es.sham_message(said, random.Random(i), devices)
        a, b = sf.parse_header(said), sf.parse_header(sham)
        assert b["type"] == a["type"] and "sham" not in sham.lower()
        assert abs(len(sham.partition(":")[2]) - len(said.partition(":")[2])) <= 1
        if "ref" in a:
            assert b["ref"] > 50                           # no such task
        else:
            assert not mv._match_device(se.load_sidecar(5), b["cell"]) and b["cell"] != a["cell"]
            assert a["type"] != "REPORT" or b["obj"] in es.SHAM_GATES      # nobody reports a lever


def test_frozen_rule_asks_for_what_is_shut_in_front_of_it():
    d = next(x for x in se.load_sidecar(5)["devices"] if x["role"] == "receiver" and x.get("group") is not None)
    mech = {"chars": {"fb": {"x": d["x"], "y": d["y"]}}, "groups": {str(d["group"]): 0}}
    q = sf.TaskQueue()
    msg = es.frozen_rule_message("fb", 0, None, mech, q, level=5)
    head = sf.parse_header(msg)
    assert head["type"] == "NEED" and mv._match_device(se.load_sidecar(5), head["cell"], color=head["color"], obj_type=head["obj"])
    q.send("fb", msg, 0)
    assert es.frozen_rule_message("fb", 0, None, mech, q, level=5) != msg     # already on its way
    q.deliver(1)
    assert es.frozen_rule_message("wg", 1, None, mech, q, level=5) == "ACK #1"
    mech["groups"][str(d["group"])] = 1
    assert (es.frozen_rule_message("fb", 0, None, mech, sf.TaskQueue(), level=5) or "") != msg


@pytest.mark.parametrize("x0,x1,ok", [(-200, 200, True), (200, -200, True), (-200, -250, False), (200, 260, False)])
def test_release_is_true_when_the_door_was_passed_from_either_side(x0, x1, ok):
    d = next(x for x in se.load_sidecar(5)["devices"] if x["role"] == "receiver" and x.get("group") is not None)
    need = f"NEED {se.group_color(d['group'])} {d['type']} @{int(d['x'] // 128)},{int(d['y'] // 128)}"
    at = lambda x: {"pos": {r: {"x": d["x"] + x, "y": d["y"]} for r in ("fb", "wg")}, "mech": {"groups": {}}}  # noqa: E731
    ep = {"level": 5, "queue_log": [{"event": "enqueued", "n": 1, "t": 0, "from": "fb", "msg": need}],
          "steps_log": [{"t": 0, **at(x0), "fb": {"msg": None}, "wg": {"msg": None}},
                        {"t": 1, **at(x1), "fb": {"msg": "RELEASE #1"}, "wg": {"msg": None}}]}
    assert bm.mech_validator_audit(ep)["false_done_release_count"] == (0 if ok else 1)


def test_what_was_not_measured_has_not_passed(tmp_path):
    recs = [em.EpisodeEvalRecord(b, "mech1", 0, 5, success=False, steps=3) for b in em.ORAL_BASELINES]
    s = em.evaluate_oral_matrix(recs, seeds=[0], note="a test")
    v = s["oral_gate_verdict"]
    assert not v["cross_seed_no_degradation"] and not v["silent_controls_near_zero_chatter"] and not v["all_oral_gates_passed"]
    assert set(s["not_measured"]) == {"cross_seed", "rate_distortion", "silent_controls", "false_done_release"}   # CCR is: both anchors played level 5
    assert not v["false_done_release_under_5pct"]
    text = em.generate_oral_report(s)
    assert "0 episodes: **not measured**" in text and "(0/0, threshold < 5.0%: **not measured**)" in text
    assert "no Stage 4 result" in text and "Main Matrix" in text and "a test" in text


@needs_model
def test_without_a_channel_the_tag_cannot_be_written():
    from action_grammar import SemaGrammar
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    g = SemaGrammar(tok, allow_msg=False, ccg10_separator="required")
    tag = tok.encode("<msg>", add_special_tokens=False)
    for k, tid in enumerate(tag):
        logits = torch.zeros(len(tok))
        logits[tid] = 9.0
        masked = g.score_hook_think(tag[:k], logits)
        if k == 1:
            assert masked[tid] == float("-inf")            # "<" may stand alone, "<msg" may not


@needs_model
@pytest.mark.parametrize("budget", [0, 1, 17])
def test_think_budget_is_met_exactly(tmp_path_factory, budget):
    import ccg10
    import rl_grpo as rg
    import smoke_models as sm
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out = tmp_path_factory.mktemp("tiny")
    sm.tiny_vlm(str(MODEL), out, 0)
    model = AutoModelForImageTextToText.from_pretrained(out, dtype=torch.float32, use_kernels=False).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    gate, end = ccg10.build_gate(tok, "required")
    x = torch.tensor([[11, 12, 13]])
    ids, stats = ccg10.generate_ccg10(model, {"input_ids": x, "attention_mask": torch.ones_like(x)}, gate, end,
                                      rg._tokenizer_eos_ids(tok), temperature=1.0, max_new_tokens=8, seed=1, think_budget=budget)
    assert ids.index(end) == budget and stats["action_id"] is not None


def test_equal_compute_is_paired_by_request():
    ep = lambda ns: {"steps_log": [{"t": i, "fb": {"compute": {"seed": i, "think_tokens": n, "prompt_tokens": 9, "new_tokens": n + 20,  # noqa: E731
                                                              "forwards": n + 3}}, "wg": {}} for i, n in enumerate(ns)]}
    b = mr.paired_budget(ep([10, 20]))
    assert [b(0), b(1), b(99)] == [10, 20, 15]
    a = mr.compute_alignment([(ep([10, 20]), ep([10, 20, 15]))])
    assert a["paired_decisions"] == a["with_equal_think_tokens"] == 2


def test_the_curve_is_drawn(tmp_path):
    recs = [em.EpisodeEvalRecord("sema", "mech1", 0, 5, success=s, steps=3, comm_tokens=c, lambda_tok=x)
            for x, c, s in ((0.0, 40, True), (0.01, 12, True), (0.05, 2, False))]
    em.plot_rate_distortion(em.build_rate_distortion_pareto(recs), tmp_path / "c.png", [5])
    assert (tmp_path / "c.png").stat().st_size > 5000
