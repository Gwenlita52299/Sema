"""Draw the pictures of a run made with `--record-only`, and write the dataset that the same run would have written with pictures.

    python tools/render_records.py <run> --out results/sft/v3_stage1 --pages 4                 # the whole run
    python tools/render_records.py <run> --out ... --shard 1/4                                 # a quarter, here or on another machine
    python tools/render_records.py <run> --out ... --join                                      # only put finished episodes together
    python tools/render_records.py <run> --verify --shard 1/10                                 # no pictures: is the run whole, can it be played?

<run> is the folder of `gen_teacher_data.py --record-only` or `dagger_rewind.py --record-only` (run.json, episodes.jsonl, records/).
Every episode is played again in the real game (tape.py). After every step the physical state is compared with the recorded one; at the first
difference everything stops with exit code 2, and that episode leaves nothing in the dataset. Finished episodes are kept, so the same command goes
on where it stopped. With shards on several machines, copy `episodes/` and `frames/` of all of them into one --out and run `--join` there.
Use one kind of machine and browser for all shards: the physics is the same everywhere, the pixels of another browser may not be.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import conflict_scenarios as cs  # noqa: E402
import gen_teacher_data as gtd  # noqa: E402
import prompt_contract as pc  # noqa: E402
import tape  # noqa: E402


def hashes_of(twin_rows: list[dict[str, Any]], base: Path) -> list[str]:
    """Of the pictures that the receiver had seen when the branches parted: those of the step before, and the first of the branch."""
    first = twin_rows[0]
    return [gtd.hash_frame_bytes((base / x[f"{v}_image"]).read_bytes()) for x in (*first["history"], first["current"]) for v in tape.VIEWS]


def draw(pool: Any, page: int, record: Path, out: Path, cfg: gtd.DataGenConfig) -> dict[str, Any]:
    """One episode: its pictures to out/frames/<id>, its rows to out/episodes/<id>, which appears when all is written."""
    t0, ep = time.time(), record.name[:-len(tape.SUFFIX)]
    frames, done = out / "frames" / ep, out / "episodes" / ep
    rec = tape.read_record(record, frames)
    gtd.assert_train_level(rec["start"]["level"])
    wrong = {r["image_version"] for r in rec["rows"]} - {pc.IMAGES}
    if wrong:
        raise tape.Mismatch(f"{ep}: its rows are for pictures of {wrong}; this code draws {pc.IMAGES}")
    shutil.rmtree(frames, ignore_errors=True)              # left by an interrupted run
    env, base, pictures = tape.open_start(pool, page, rec["start"]), Path(tape.name_of(frames)), 0

    def take(role: str, stems: list[str]) -> None:
        nonlocal pictures
        for stem in stems:
            path = ROOT / (str(base) + stem[len(tape.FRAMES):])
            path.parent.mkdir(parents=True, exist_ok=True)
            for view, data in zip(tape.VIEWS, env.capture_dual_frames(role)):
                path.with_name(f"{path.name}_{view}.jpg").write_bytes(data)
                pictures += 1

    try:
        steps = tape.play_chains(env, rec["tree"], take)
    except tape.Mismatch as exc:
        raise tape.Mismatch(f"{ep}: {exc}. Recorded with commit {rec['code']['commit'][:12]}, changed files {rec['code']['changed_files']}") from exc
    part = out / "episodes" / f"{ep}.part"
    shutil.rmtree(part, ignore_errors=True)
    main = rec["rows"][:rec["main_rows"]]
    if rec["kind"] == "stage1":
        twins = []
        for m in rec["twins"]:
            pair = gtd.twin_from_manifest(m, rec["rows"][rec["main_rows"]:], ([], []))
            pair.receiver_frame_hashes_a, pair.receiver_frame_hashes_b = hashes_of(pair.samples_a, ROOT), hashes_of(pair.samples_b, ROOT)
            if pair.receiver_frame_hashes_a != pair.receiver_frame_hashes_b:
                raise tape.Mismatch(f"{m['twin_id']}: the branches do not begin with the same pictures")
            twins.append(pair)
        gtd.write_dataset_shards(part, main, twins, cfg=cfg)
    else:
        part.mkdir(parents=True)
        (part / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in main), encoding="utf-8")
    (part / "drawn.json").write_text(json.dumps({"record_sha256": tape.sha256(record), "browser": pool.version(page), "recorded_with": rec["browser"],
                                                 "commit": tape.code_version()["commit"], "pictures": pictures, "steps": steps}), encoding="utf-8")
    part.rename(done)
    return {"episode": ep, "steps": steps, "pictures": pictures, "seconds": time.time() - t0, "browser": pool.version(page), "recorded_with": rec["browser"]}


def whole(src: Path, rows: list[dict[str, Any]], log: list[dict[str, Any]]) -> list[str]:
    """What is wrong with the files of a run: every episode has one line, every line its record, and every
    record can be read. (A record without a line was left by a run that was stopped at that moment; it is made again when the run goes on.)"""
    bad = [f"{e}: {n} lines in episodes.jsonl" for e, n in Counter(r["episode"] for r in log).items() if n > 1]
    files = {p.name[:-len(tape.SUFFIX)]: p for p in (src / "records").glob(f"*{tape.SUFFIX}")}
    kept = {r["episode"]: r for r in rows}
    bad += [f"{e}: no record" for e in sorted(set(kept) - set(files))]
    for e in sorted(set(files) & set(kept)):
        try:
            rec, row = tape.read_record(files[e]), kept[e]
        except Exception as exc:  # noqa: BLE001 - whatever a damaged file raises
            bad.append(f"{e}: cannot be read: {type(exc).__name__}: {exc}")
            continue
        ids = [r["id"] for r in rec["rows"]]
        if rec["episode"] != e or files[e].stat().st_size != row["record_bytes"] or len(set(ids)) != len(ids):
            bad.append(f"{e}: not the file that its line speaks of, or rows twice")
        if rec["kind"] == "stage1" and (rec["main_rows"] != 2 * row["n_steps"] or len(rec["twins"]) != row["twins"]
                                        or [r["t"] for r in rec["rows"][:rec["main_rows"]:2]] != list(range(row["n_steps"]))):
            bad.append(f"{e}: steps or twins are missing")
    return bad


def play_only(pool: Any, page: int, record: Path) -> dict[str, Any]:
    rec = tape.read_record(record)
    gtd.assert_train_level(rec["start"]["level"])
    env = tape.open_start(pool, page, rec["start"])
    env.draw = False
    try:
        steps = tape.play_chains(env, rec["tree"], lambda *_: None)
    except tape.Mismatch as exc:
        raise tape.Mismatch(f"{rec['episode']}: {exc}. Recorded with commit {rec['code']['commit'][:12]}") from exc
    return {"steps": steps, "pictures": 0, "browser": pool.version(page), "recorded_with": rec["browser"]}


def join(src: Path, out: Path, run: dict[str, Any], rows: list[dict[str, Any]], cfg: gtd.DataGenConfig) -> dict[str, Any]:
    drawn = [json.loads((out / "episodes" / r["episode"] / "drawn.json").read_text(encoding="utf-8")) for r in rows]
    for r, d in zip(rows, drawn):
        if d["record_sha256"] != tape.sha256(src / "records" / f"{r['episode']}{tape.SUFFIX}"):
            raise SystemExit(f"{r['episode']} was drawn from another record")
    browsers = sorted({d["browser"] for d in drawn})
    if len(browsers) > 1:
        raise SystemExit(f"episodes were drawn with different browsers, {browsers}: draw them all with one")
    if "round_idx" in run:
        shard = out / f"dagger_r{run['round_idx']}.jsonl"
        with shard.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write((out / "episodes" / r["episode"] / "rows.jsonl").read_text(encoding="utf-8"))
        summary = {**json.loads((src / "summary.json").read_text(encoding="utf-8")), "shard": str(shard)}
    else:
        log = gtd._read_jsonl(src / "episodes.jsonl")
        old = json.loads((src / "summary.json").read_text(encoding="utf-8")) if (src / "summary.json").exists() else {}
        summary = gtd._join_episodes(out, log, cfg, failed_loads=old.get("failed_loads", 0),
                                     smoke=run["smoke"] or any(m.get("trial") for m in (run["teachers"] or {}).values()) or old.get("not_for_training", False))
    summary["drawn_with_browser"] = browsers
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy(src / "episodes.jsonl", out / "episodes.jsonl")
    return summary


def main(argv: list[str] | None = None) -> int:
    import live_env

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, help="where the dataset goes; not the folder of the records")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--shard", default="1/1", help="i/n: every n-th episode, beginning with the i-th")
    ap.add_argument("--join", action="store_true", help="draw nothing")
    ap.add_argument("--verify", action="store_true", help="draw and write nothing: check the files of the run, and play the --shard of it")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"--shard {a.shard}: i from 1 to n")
    if (a.out is None) != a.verify:
        raise SystemExit("give either --out or --verify")
    if a.verify:
        log = gtd._read_jsonl(a.run / "episodes.jsonl")
        rows = [r for r in log if r.get("record_bytes")]
        wrong = whole(a.run, rows, log)
        res: dict[str, Any] = {"episodes_played": len(log), "records": len(rows), "wrong_files": wrong, "unfinished": sorted({p.name[:-len(tape.SUFFIX)] for p in (a.run / "records").glob(f"*{tape.SUFFIX}")} - {r["episode"] for r in rows}), "replayed": 0, "steps": 0, "mismatch": None}
        mine = [r["episode"] for r in rows[i - 1::n]]

        def one(page: int, ep: str) -> Any:
            try:
                return play_only(pool, page, a.run / "records" / f"{ep}{tape.SUFFIX}")
            except tape.Mismatch as exc:
                return exc

        def count(_ep: str, got: Any) -> bool:
            if isinstance(got, tape.Mismatch):
                res["mismatch"] = res["mismatch"] or str(got)
                return True
            res.update(replayed=res["replayed"] + 1, steps=res["steps"] + got["steps"])
            return False

        if mine and not wrong:
            with live_env.LivePool(a.pages) as pool:
                res["failed_loads"] = pool.run(mine, one, count)
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return 2 if wrong or res["mismatch"] else 1 if res.get("failed_loads") else 0
    log = gtd._read_jsonl(a.run / "episodes.jsonl")
    if wrong := whole(a.run, [r for r in log if r.get("record_bytes")], log):
        print(json.dumps({"wrong_files": wrong}, ensure_ascii=False))
        return 2
    out = a.out if a.out.is_absolute() else ROOT / a.out
    run = json.loads((a.run / "run.json").read_text(encoding="utf-8"))
    if not run.pop("record_only", None) or out.resolve() == a.run.resolve():
        raise SystemExit(f"{a.run} holds no run of --record-only, or is --out itself")
    dagger = "round_idx" in run
    run["output_dir"] = str(a.out)
    for lv in run["levels"]:
        cs.assert_not_holdout(int(lv), allow_holdout=False)
    old = json.loads((a.run / "summary.json").read_text(encoding="utf-8")).get("config", {}) if (a.run / "summary.json").exists() else {}
    cfg = gtd.DataGenConfig() if dagger else gtd.DataGenConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in {**old, **run}.items()
                                                                  if k in gtd.DataGenConfig.__dataclass_fields__})
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    mine = json.dumps(run, indent=1 if dagger else 2)
    if (out / "run.json").exists() and (out / "run.json").read_text(encoding="utf-8") != mine:
        raise SystemExit(f"{out} holds another dataset; choose another --out")
    (out / "run.json").write_text(mine, encoding="utf-8")

    rows = [r for r in gtd._read_jsonl(a.run / "episodes.jsonl") if r.get("record_bytes")]
    todo = [] if a.join else [r["episode"] for r in rows[i - 1::n] if not (out / "episodes" / r["episode"]).exists()]
    t0, steps, bad, other, failed = time.time(), 0, None, False, 0

    def play(page: int, ep: str) -> Any:
        try:
            return draw(pool, page, a.run / "records" / f"{ep}{tape.SUFFIX}", out, cfg)
        except tape.Mismatch as exc:                       # not a page that failed: another game than the recorded one
            return exc

    def on_result(ep: str, res: Any) -> bool:
        nonlocal steps, bad, other
        if isinstance(res, tape.Mismatch):
            bad = bad or res
            return True
        steps += res["steps"]
        if res["browser"] != res["recorded_with"] and not other:
            other = True
            print(f"note: browser {res['browser']}, recorded with {res['recorded_with']}", flush=True)
        print(f"[{time.time() - t0:6.0f}s] {ep}: {res['steps']} steps, {res['pictures']} pictures", flush=True)
        return False

    if todo:
        with live_env.LivePool(a.pages) as pool:
            failed = pool.run(todo, play, on_result)
    if bad:
        print(f"STOPPED. {bad}", file=sys.stderr)
        return 2
    left = [r["episode"] for r in rows if not (out / "episodes" / r["episode"]).exists()]
    print(f"{steps} steps in {time.time() - t0:.0f} s; {failed} failed; {len(rows) - len(left)} of {len(rows)} episodes are there", flush=True)
    if left:
        return 1 if failed or a.join else 0                # other shards
    print(json.dumps(join(a.run, out, run, rows, cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
