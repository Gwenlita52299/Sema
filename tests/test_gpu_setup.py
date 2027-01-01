"""scripts/gpu_setup.py and tools/record_run.py: what does not need a GPU or the game."""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import record_run as rr  # noqa: E402
import train_sft as ts  # noqa: E402

spec = importlib.util.spec_from_file_location("gpu_setup", ROOT / "scripts" / "gpu_setup.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def records(tmp_path, **run):
    (tmp_path / "rec").mkdir()
    (tmp_path / "rec" / "run.json").write_text(json.dumps(run))
    (tmp_path / "rec" / "episodes.jsonl").write_text("{}\n")
    return ["--records", str(tmp_path / "rec"), "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work")]


def test_records_of_a_trial_are_refused(tmp_path, capsys):
    assert gs.main(records(tmp_path, teachers={"5": {"trial": True}})) == 3
    assert "not_for_training" in capsys.readouterr().err


def test_a_disk_that_is_too_small_stops_it(tmp_path, capsys):
    assert gs.main([*records(tmp_path), "--min-disk", "10000000", "--device", "cpu"]) == 3
    assert "磁盘" in capsys.readouterr().err


def test_finished_steps_are_skipped_and_all_after_a_change_are_done_again(tmp_path, monkeypatch):
    done = []
    for step in ("machine", "deps", "browser", "model", "pictures", "render", "pack", "sft"):
        monkeypatch.setattr(gs.Setup, step, lambda self, step=step: done.append(step) or {
            "items_per_step": 8, "seconds_per_step": 1, "steps_of_whole_training": 1, "hours_of_whole_training": 1, "sema": 1, "steps_timed": 1})
    args = records(tmp_path)
    assert gs.main([*args, "--until", "render"]) == 0 and done[-1] == "render"
    done.clear()
    assert gs.main(args) == 0 and done == ["machine", "pack", "sft"]
    done.clear()
    (tmp_path / "rec" / "episodes.jsonl").write_text("{}\n{}\n")
    assert gs.main(args) == 0 and done == ["machine", "render", "pack", "sft"]


def test_other_and_absent_pictures_are_found(tmp_path):
    (tmp_path / "a.png").write_bytes(b"a")
    (tmp_path / "b.png").write_bytes(b"b")
    want = {n: hashlib.sha256(n[0].encode()).hexdigest() for n in ("a.png", "b.png", "c.png")}
    assert gs.compare_pictures(tmp_path, {"pictures": want}) == ["c.png"]
    (tmp_path / "b.png").write_bytes(b"x")
    assert gs.compare_pictures(tmp_path, {"pictures": want}) == ["b.png", "c.png"]


def test_cost_leaves_out_the_first_steps_and_counts_the_whole_training():
    c = ts.cost_of([0, 50, 60, 62, 64, 66], items=54000, per_step=8, epochs=2, peak={})
    assert c["seconds_per_step"] == 2 and c["steps_timed"] == 3
    assert c["steps_of_whole_training"] == 13500 and c["hours_of_whole_training"] == 7.5


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    git("init", "-q", "-b", "work")
    git("config", "user.name", "t"), git("config", "user.email", "t@example.com")
    (tmp_path / "rec" / "records").mkdir(parents=True)
    monkeypatch.setattr(rr, "ROOT", tmp_path)
    return tmp_path, git


def test_records_are_saved_without_half_written_ones_and_without_other_files(repo):
    root, git = repo
    (root / "rec" / "episodes.jsonl").write_text('{"episode": "a", "record_bytes": 1}\n')
    (root / "rec" / "records" / "a.json.xz").write_bytes(b"1")
    (root / "rec" / "records" / "b.json.xz.part").write_bytes(b"1")
    (root / "rec" / "run.json").write_text("{}")
    (root / "other.py").write_text("x")
    got = rr.save(root / "rec", ["Co-Authored-By: n <n@example.com>"], push=False)
    assert got["saved"] and got["episodes"] == 1
    assert git("ls-files").split() == ["rec/episodes.jsonl", "rec/records/a.json.xz", "rec/run.json"]
    assert git("log", "-1", "--format=%b").strip() == "Co-Authored-By: n <n@example.com>"
    head = git("rev-parse", "HEAD")
    assert rr.save(root / "rec", [], push=False)["saved"] and git("rev-parse", "HEAD") == head      # nothing new, no commit
    git("add", "other.py")
    assert not rr.save(root / "rec", [], push=False)["saved"]


def test_nothing_is_recorded_on_main(repo):
    _, git = repo
    git("commit", "-q", "--allow-empty", "-m", "x"), git("checkout", "-q", "-b", "main")
    with pytest.raises(SystemExit, match="main"):
        rr.main(["--out", "rec", "--", "--seed", "0"])


def test_a_generator_that_outlives_its_shell_keeps_a_second_one_away(repo, tmp_path_factory):
    import os
    import signal
    import time
    root, git = repo
    git("commit", "-q", "--allow-empty", "-m", "x")
    (root / "tools").mkdir()
    (root / "tools" / "gen_teacher_data.py").write_text("import os, time\nopen('pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    log = tmp_path_factory.mktemp("log")
    args = ["--out", "rec", "--log", str(log), "--no-push", "--", "--seed", "0"]
    code = f"import sys; sys.path.insert(0, {str(ROOT / 'tools')!r}); import record_run as r, pathlib; r.ROOT = pathlib.Path({str(root)!r}); sys.exit(r.main({args!r}))"
    shell = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(100):
        if (root / "pid").exists() and (root / "pid").read_text():
            break
        time.sleep(0.1)
    shell.kill(), shell.wait()
    pid = int((root / "pid").read_text())
    try:
        with pytest.raises(SystemExit, match="being written"):
            rr.main(args)
    finally:
        os.kill(pid, signal.SIGKILL)


def test_new_records_are_saved_where_some_files_are_tracked_already(repo):
    """Two commits of the endurance run held the log and no record. The `git add` that did it works in a repository as small as this one: the test
    that guards against it is the next."""
    root, git = repo
    out = root / "a" / "b" / "rec"
    (out / "records").mkdir(parents=True)
    (out / "NOTE").write_text("x")
    git("add", "a"), git("commit", "-q", "-m", "x")
    (out / "run.json").write_text("{}")
    for n in range(2):
        with (out / "episodes.jsonl").open("a") as f:
            f.write(json.dumps({"episode": f"e{n}", "record_bytes": 1}) + "\n")
        (out / "records" / f"e{n}.json.xz").write_bytes(b"1")
        assert rr.save(out, [], push=False)["saved"]
        assert f"a/b/rec/records/e{n}.json.xz" in git("ls-files").split()


def test_a_commit_without_a_record_is_not_called_saved(repo):
    root, _ = repo
    (root / "rec" / "run.json").write_text("{}")
    (root / "rec" / "episodes.jsonl").write_text('{"episode": "a", "record_bytes": 1}\n{"episode": "b", "record_bytes": null}\n')
    got = rr.save(root / "rec", [], push=False)
    assert not got["saved"] and "no record of 1" in got["why"]


def test_two_failed_pushes_in_a_row_are_an_alarm_until_one_gets_through():
    ok, no, bad = {"saved": True, "pushed": True}, {"saved": True, "pushed": False, "why": "403"}, {"saved": False, "why": "disk"}
    assert [bool(rr.unsaved(x)) for x in ([], [ok], [no], [no, ok, no], [no, no], [ok, no, no], [no, no, ok], [bad])] == \
        [False, False, False, False, True, True, False, True]
    assert rr.unsaved([{"saved": True}]) is None           # --no-push


def test_the_generator_plays_on_when_nothing_can_be_pushed(repo, tmp_path_factory, monkeypatch, capsys):
    import time
    root, git = repo
    git("commit", "-q", "--allow-empty", "-m", "x")
    (root / "tools").mkdir()
    (root / "tools" / "gen_teacher_data.py").write_text("""
import json, pathlib, time
out = pathlib.Path("rec")
(out / "run.json").write_text("{}")
for n in range(8):
    (out / "records" / f"e{n}.json.xz").write_bytes(b"1")
    with (out / "episodes.jsonl").open("a") as f:
        f.write(json.dumps({"episode": f"e{n}", "record_bytes": 1}) + chr(10))
    time.sleep(0.5)
""")
    sleep = time.sleep
    monkeypatch.setattr(rr.time, "sleep", lambda s: sleep(min(s, 0.2)))
    log = tmp_path_factory.mktemp("log")
    args = ["--out", "rec", "--log", str(log), "--every", "1"]
    assert rr.main([*args, "--", "--seed", "0"]) == 4      # there is no remote
    err = capsys.readouterr().err
    assert "NOT PUSHED, 2 times in a row" in err and "!!!!" in err
    events = [json.loads(x) for x in (log / "events.jsonl").read_text().splitlines()]
    assert [e["run"] for e in events if e["event"] == "started"] == [0] and events[-2]["code"] == 0      # never stopped or started again
    assert len([x for x in git("ls-tree", "-r", "--name-only", "HEAD").split() if "records/" in x]) == 8
    assert rr.main([*args, "--status"]) == 4
    remote = tmp_path_factory.mktemp("remote")
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git("remote", "add", "origin", str(remote))
    (root / "tools" / "gen_teacher_data.py").write_text("")
    assert rr.main([*args, "--", "--seed", "0"]) == 0 and rr.main([*args, "--status"]) == 0
    assert subprocess.run(["git", "-C", str(remote), "log", "--oneline", "work"], capture_output=True, text=True).stdout
