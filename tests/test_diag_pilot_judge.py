"""Criteria of the pilot on five levels (experiments/stage05/diagnose_hidden_comm/pilot/PLAN.md)"""
import contextlib
import gzip
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments/stage05/diagnose_hidden_comm/pilot"
spec = importlib.util.spec_from_file_location("pilot_judge", HERE / "judge.py")
j = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j)


def cells(change=None, **kw):
    c = {(lv, s): dict(comm=85, nocomm=50, same=80, other=40, **{}) for lv in j.LEVELS for s in j.SEEDS}
    for v in c.values():
        v.update(kw)
    for k, v in (change or {}).items():
        c[k].update(v)
    return c


@pytest.mark.parametrize("change,kw,text", [
    ({}, {}, "通过"),
    ({(15, 1): {"comm": 55}}, {}, "通过"),                                                  # one level may miss
    ({(15, 1): {"comm": 55}, (17, 2): {"comm": 55}}, {}, "分不出"),
    ({(15, 1): {"comm": 55}, (17, 2): {"comm": 55}, (21, 1): {"comm": 55}}, {}, "不通过"),   # 2 levels left
    ({(17, 1): {"nocomm": 71}}, {}, "分不出"),
    ({}, {"other": 71}, "分不出"),
    ({}, {"comm": 70}, "分不出"),
    ({}, {"comm": 59}, "不通过")])
def test_verdict(change, kw, text):
    assert j.verdict(cells(change, **kw))["text"] == text


def test_a_level_nobody_plays_without_a_channel_is_no_gain():
    c = cells({(15, 1): {"comm": 50, "nocomm": 0}, (15, 2): {"comm": 50, "nocomm": 0}, (17, 1): {"comm": 50}})
    assert j.verdict(c, 0)["levels"] == 4 and j.verdict(c)["levels"] == 3


def test_report_runs(tmp_path):
    rows = []
    for lv in j.LEVELS:
        for s in j.SEEDS:
            for f in j.COMM + j.NOCOMM:
                for w, c in [("chosen", "normal"), ("last", "normal")] + ([("chosen", x) for x in j.CONDS] if f in j.COMM else []):
                    for m in ("mech2", "none"):
                        rows += [{"level": lv, "train_seed": s, "family": f, "weights": w, "cond": c, "mech": m, "seed": k, "theta": t,
                                  "win": m == "none" and f != "oracle_comm" or t == "A" or f == "oracle_comm_gru" and c != "speech_other"} for k in range(2) for t in "AB"]
    p = tmp_path / "g.jsonl.gz"
    p.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode()))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        j.main(p)
    assert out.getvalue().count("**通过**") == 2 and "有 5 关" in out.getvalue()


@pytest.mark.parametrize("level", [27, 31])
def test_the_switches_of_the_evaluation(level, tmp_path):
    r = subprocess.run([sys.executable, str(HERE / "check_play.py"), str(tmp_path), str(level)], capture_output=True, text=True)
    assert r.returncode == 0 and "fine" in r.stdout, r.stderr[-2000:]
