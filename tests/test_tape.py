"""Play now, draw later: a record gives back the rows and the tree of states, and a game that goes another way is noticed."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import tape  # noqa: E402


class Game:
    """The state is the list of actions so far."""

    def __init__(self, drift_at=None):
        self.state, self.named, self.carried, self.drift_at = (), {}, {}, drift_at

    def step(self, a, b):
        self.state += ((a, b) if len(self.state) != self.drift_at else (a, b, "drift"),)
        return {}

    def save_snapshot(self, k): self.named[k] = self.state, self.carried
    def load_snapshot(self, k): self.state, self.carried = self.named[k]; return True
    def drop_snapshot(self, k): del self.named[k]


def check(env):
    import hashlib
    return hashlib.sha256(repr(env.state).encode()).digest()[:tape.CHECK_BYTES]


def play_something(seed=0):
    rng, env = random.Random(seed), tape.TapeEnv(Game(), check)
    seen, keys = {}, []
    for n in range(120):
        what = rng.random()
        if what < 0.1:
            env.save_snapshot(f"k{n}"); keys.append(f"k{n}")
        elif what < 0.2 and keys:
            env.load_snapshot(rng.choice(keys))
        else:
            env.step(rng.randrange(10), rng.randrange(10))
        if rng.random() < 0.3:
            role = rng.choice(("fb", "wg"))
            stem = f"$F/x{n}_{n:04d}_{role}"
            tape.keep_picture(stem, env.capture_dual_frames(role)[0])
            seen[stem] = env.state
    return env, seen


@pytest.mark.parametrize("seed", range(8))
def test_every_picture_is_taken_in_its_state(seed):
    env, seen = play_something(seed)
    tree = json.loads(json.dumps(tape.chains_of(env.nodes, env.pictures)))
    game, got = Game(), {}
    steps = tape.play_chains(game, tree, lambda role, stems: got.update({s: game.state for s in stems if s.endswith(role)}), check)
    assert got == seen and steps <= len(env.nodes) - 1 and not game.named


def test_steps_without_pictures_behind_them_are_left_out():
    env = tape.TapeEnv(Game(), check)
    env.save_snapshot("k")
    for _ in range(5):
        env.step(1, 1)
    env.load_snapshot("k")
    env.step(2, 2)
    tape.keep_picture("$F/a_0001_fb", env.capture_dual_frames("fb")[0])
    tree = tape.chains_of(env.nodes, env.pictures)
    assert [c["a"] for c in tree["chains"]] == ["22"]


def test_another_course_of_the_game_stops_the_drawing():
    env = tape.TapeEnv(Game(), check)
    for t in range(6):
        env.step(t, 0)
    tape.keep_picture("$F/a_0006_fb", env.capture_dual_frames("fb")[0])
    with pytest.raises(tape.Mismatch, match="step 4 of 6"):
        tape.play_chains(Game(drift_at=3), tape.chains_of(env.nodes, env.pictures), lambda *_: None, check)
    other = Game()
    other.step(0, 0)
    with pytest.raises(tape.Mismatch, match="start"):
        tape.play_chains(other, tape.chains_of(env.nodes, env.pictures), lambda *_: None, check)


def test_the_memory_of_the_teacher_is_kept_by_the_game():
    """`carried` is saved and restored by the environment inside; set on the tape only, a branch would leave its memory behind."""
    game = Game()
    env = tape.TapeEnv(game, check)
    env.carried = {"fb": 1}
    env.save_snapshot("k")
    env.carried = {"fb": 2}
    env.load_snapshot("k")
    assert game.carried == env.carried == {"fb": 1}


def rows_of(folder, episode="L17_x"):
    def row(stream, role, t, past=None, **kw):
        g, e = gtd._save_dual_frames(folder, stream, role, t, b"", b"")
        return gtd.build_sft_sample(sample_id=f"{'L17/' + episode if stream == 'm' else stream}/{role}/{t:04d}", level=17, episode=episode, role=role, t=t, seed=5, global_image=g, ego_image=e,
                                    extra=f"Open tasks:\n#1 {t}", history=[tape.past_of(past)] if past else [], c_star=0, c_exec=0, cot=f"{role}@1,1 aim:hold@1,1", msg=None,
                                    extra_meta={"p": 0.1 * t, "said": "ACK" if t % 3 else None}, **kw)
    out, last = [], {}
    for t in range(6):
        for role in ("fb", "wg"):
            last[role] = row("m", role, t, last.get(role), unlabelled_msg="ACK #1" if t == 2 else None, unlabelled_reason="x")
            out.append(last[role])
    main = {(r["role"], r["t"]): r for r in out}
    for stream in ("b1", "b2"):
        p = main["wg", 2]
        for t in range(3, 6):
            p = row(stream, "wg", t, p, is_counterfactual=True, twin_id="tw", twin_branch=stream)
            out.append(p)
    return out


def test_rows_come_back_word_for_word(tmp_path):
    rows = rows_of(tmp_path)
    rows[3]["p"] = 0                                       # an integer where the row before has a float
    rows[7]["history"] = [{**rows[7]["history"][0], "msg": "something else"}]
    packed = tape.pack_rows(rows)
    assert json.dumps(tape.unpack_rows(json.loads(json.dumps(packed)))) == json.dumps(rows)
    with pytest.raises(ValueError, match="cannot|can hold"):
        tape.pack_rows([{**rows[0], "action": ccg10.ccg10_string(3)}])


def test_a_record_is_written_and_read(tmp_path):
    env = tape.TapeEnv(Game(), check)
    rows = []
    for t in range(3):
        for role in ("fb", "wg"):
            g, e = gtd._save_dual_frames(tmp_path / "a", "m", role, t, *env.capture_dual_frames(role))
            rows.append(gtd.build_sft_sample(sample_id=f"m/{role}/{t:04d}", level=17, episode="m", role=role, t=t, seed=5, global_image=g, ego_image=e,
                                             extra="", history=[], c_star=0, c_exec=0, cot=f"{role}@1,1 aim:hold@1,1", msg=None))
        env.step(t, t)
    assert not (tmp_path / "a").exists()                   # nothing was drawn
    f = tmp_path / f"m{tape.SUFFIX}"
    assert tape.write_record(f, env, rows, tmp_path / "a", episode="m") == f.stat().st_size
    got = tape.read_record(f, tmp_path / "b")["rows"]
    assert json.dumps(got).replace(str(tmp_path / "b"), str(tmp_path / "a")) == json.dumps(rows)
    rows[0]["current"].update(global_image="x_0000_fb_global.jpg", ego_image="x_0000_fb_ego.jpg", image="x_0000_fb_global.jpg")
    with pytest.raises(ValueError, match="never looked at"):
        tape.write_record(f, env, rows, tmp_path / "a", episode="m")


@pytest.mark.parametrize("mechanism", ["mech1", "mech2"])
def test_a_scenario_comes_back_from_its_record(mechanism):
    conflict = cs.build_conflict_scenario(17, mechanism=mechanism, tau_priv=80, theta="B", fog_radius_tiles=6, occlude_partner=True, seed=5)

    class Pool:
        def open(self, page, level, seed, *, conflict, jitter_px, look):
            return level, seed, conflict, tuple(jitter_px), look

    start = json.loads(json.dumps(tape.start_of(17, 3, conflict, (0.1 + 0.2, -1 / 3), 7)))
    level, seed, got, jitter, look = tape.open_start(Pool(), 0, start)
    assert (level, seed, jitter, look) == (17, 3, (0.1 + 0.2, -1 / 3), 7) and got.to_dict() == conflict.to_dict() and got.to_js_config() == conflict.to_js_config()


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "third_party" / "GameScaling").exists(), reason="needs the game")
def test_recorded_and_drawn_later_is_the_same_data_as_drawn_at_once(tmp_path, capsys):
    """In the real game, with messages and a twin. Then a record whose action was changed: the drawing stops."""
    import lzma

    import compare_datasets
    import render_records

    def run(*extra):
        return gtd.main(["--smoke-ref-comm", "--levels", "5", "--keep-failed", "--target-steps", "1", "--target-twins", "0", "--max-twins-per-episode", "1",
                         "--max-steps", "60", "--pages", "1", *extra])

    at_once, records, later = (tmp_path / n for n in ("at_once", "records", "later"))
    assert run("--out", str(at_once)) == run("--record-only", "--out", str(records)) == 0
    assert not (records / "frames").exists() and not (records / "stage1_main.jsonl").exists()
    assert render_records.main([str(records), "--out", str(later), "--pages", "1"]) == 0
    capsys.readouterr()
    assert compare_datasets.main([str(at_once), str(later)]) == 0
    same = json.loads(capsys.readouterr().out)
    assert same["pictures"] > 100 and same["rows"] >= 100

    file = next((records / "records").iterdir())
    body = json.loads(lzma.decompress(file.read_bytes()))
    first = body["tree"]["chains"][0]
    k = next(i for i, a in enumerate(first["a"]) if a in "1267")
    first["a"] = first["a"][:k] + {"1": "2", "2": "1", "6": "7", "7": "6"}[first["a"][k]] + first["a"][k + 1:]
    file.write_bytes(lzma.compress(json.dumps(body).encode()))
    assert render_records.main([str(records), "--out", str(tmp_path / "size"), "--pages", "1"]) == 2
    assert "wrong_files" in capsys.readouterr().out and not (tmp_path / "size").exists()      # another file than the log speaks of
    rows = [json.loads(x) for x in (records / "episodes.jsonl").read_text().splitlines()]
    rows[0]["record_bytes"] = file.stat().st_size          # past that check: now only playing it can tell
    (records / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert render_records.main([str(records), "--out", str(tmp_path / "bad"), "--pages", "1"]) == 2
    assert "STOPPED" in capsys.readouterr().err
    assert not list((tmp_path / "bad" / "episodes").iterdir())


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "third_party" / "GameScaling").exists(), reason="needs the game")
def test_no_extra_steps_for_rare_twins_and_more_steps_go_on_from_there(tmp_path):
    def run(out, steps, *extra):
        assert gtd.main(["--smoke-ref-comm", "--levels", "5", "--keep-failed", "--target-steps", str(steps), "--target-twins", "100", "--max-steps", "60",
                         "--max-twins-per-episode", "0", "--pages", "1", "--record-only", "--out", str(tmp_path / out), *extra]) == 0
        return [json.loads(x)["episode"] for x in (tmp_path / out / "episodes.jsonl").read_text().splitlines()]

    first = run("a", 50, "--no-extra-steps")
    assert len(first) == 1 and len(run("b", 50)) == 2      # without the option: up to twice the steps
    with (tmp_path / "a" / "episodes.jsonl").open("a") as f:
        f.write('{"episode": "L05_s0_0000')                # killed in the middle of a line
    more = run("a", 100, "--no-extra-steps")
    assert len(more) == 2 and more[:1] == first


def test_the_order_of_the_pictures_does_not_change_the_record():
    nodes = [(-1, 0, 0, b"abc"), (0, 1, 2, b"def")]
    pics = {"x_0000_fb": (0, "fb"), "x_0000_wg": (0, "wg"), "x_0001_fb": (1, "fb")}
    assert tape.chains_of(nodes, pics) == tape.chains_of(nodes, dict(reversed(pics.items())))
