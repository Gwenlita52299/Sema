"""Choose, before the final test seeds are opened, the levels on which Mechanism II is a real conflict (ARCHITECTURE_V3.md §4.1).

  .venv/bin/python tools/stage05_conflict_set.py --teachers DIR --out experiments/stage05/conflict_set_2.json
  .venv/bin/python tools/stage05_conflict_set.py --teachers DIR --out experiments/stage05/conflict_set_2.json --channel       second step
  .venv/bin/python tools/stage05_conflict_set.py --teachers DIR --out FILE --dev --levels 15 21      trial on other seeds, never usable later

Rule `conflict-set-v2` (2026-12-31). Candidates are the 19 fog-separated training levels. A level is in if
  a. `view` wins >= 90% on each branch (theta = A / B),
  b. the better of the two families without a channel wins <= 70% over both branches together,
  c. the group that is turned round has a single operator (configs/mech2_groups.json),
  d. the search has not found the other character operating it instead (configs/mech2_swap_search.json), and
  e. the other character can say in time how the group stands: in >= 90% of the pairs, in at least one game of the pair, a REPORT that is
     under way for one step is heard before the operator does what it does in only one of the two games. Only pairs that `view` wins and in
     which the operator does something in one game alone can be compared; with fewer than MIN_COMPARABLE there is no conclusion and the level is out.
Wins count within the fixed horizon. No level is taken out by name. A level that only lacks the search of d. stops the choice: search first.

Mechanism I has no list and no acceptance any more; stage05_bench.py still describes it.

`choose_level` gets no result of a family with a channel: its input has no place for one; e. is measured on the games of `view`. The family
that represents the channel is fixed by a second run of this program (`--channel`, same seeds), which starts only when the list of the first one is
committed and pushed, reads it and writes another file. No family with a channel plays in the first run.

SECOND ROUND (approved by the user on 2027-01-02, after the first final test had failed). The rule and its thresholds are the same. Only the levels in
`seed_rounds.REJUDGED` are played, on new seeds: their four families were trained anew. The other levels keep their rows, their family for the channel
and their weights from the first list, `conflict_set.json`, which stays as it is. A level played again is in or out by the rule, like any other.

LOCKED: the selection seeds are played once, and only with a committed `APPROVAL` file that names this rule and these seeds.
Before the first game `OPENED` is written; with it there only `--resume` goes on, on the same commit with the same weights. Commit it.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import seed_rounds as sr  # noqa: E402
import stage05_bench as sb  # noqa: E402
import stage05_train as s5  # noqa: E402
import strict_v3 as sv  # noqa: E402
import train_teacher as tt  # noqa: E402

SET_SEED0 = sr.SELECTION2        # above every training noise seed (< 2^30); used for nothing else. Those of the earlier choices are spent: sr.SPENT
SET_PAIRS = 128
VIEW_MIN, NO_COMM_MAX, IN_TIME_MIN, MIN_LEVELS = 0.90, 0.70, 0.90, 4
RULE = "conflict-set-v2"
MIN_COMPARABLE = 29              # agreed by the user on 2026-12-31, set after the counts of the diagnosis were seen. Pairs `share_in_time` needs: with a true share of 90%, 29 of 29 in time has a chance below 5% (0.9 ** 29); with fewer
                                 # even a perfect count does not show 90%. Levels 15, 17, 21, 27, 31 give 55-63 of 64
MECH = "mech2"
APPROVAL = s5.ROOT / "experiments" / "stage05" / "selection2_approved.json"      # {"rule", "seed0", "pairs", "approved"}: written when the user says so
OPENED = s5.ROOT / "experiments" / "stage05" / "selection2_seeds_opened.json"      # written before the first game: they are played once
CHANNEL_OPENED = OPENED.with_name("selection2_channel_opened.json")                 # the same for the second step
LIST = OPENED.with_name("conflict_set_2.json")                                     # where the second round writes its list
SWAP_FILE = s5.ROOT / "configs" / "mech2_swap_search.json"
SAME_OP, REACH = 10, 96.0        # steps within which two operations of a pair are the same one; px from which a character operates a device


def candidates(mech: str = MECH) -> list[int]:
    if mech != MECH:
        raise ValueError(f"{RULE} chooses levels for {MECH} only")
    return [lv for lv in dp.TRAIN_LEVELS if s5.is_mech2_spatial_conflict(lv)]


def branch_wins(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Win rates of the two branches, theta = A / B."""
    return tuple(float(np.mean([bool(r["win"]) for r in rows if r["theta"] == th])) for th in "AB")


def swap_search(level: int, group: int) -> dict[str, int] | None:
    """What the search for the other character as operator found for this group; None if it was not searched."""
    return json.loads(SWAP_FILE.read_text())["units"].get(str(level), {}).get(str(group))


def share_in_time(timing: list[list[int | None]]) -> float | None:
    """Of the pairs `[decision, heard in the game with the operation, heard in the other one]`: with a REPORT heard in time in either game."""
    ok = [any(h is not None and h <= dec for h in heard) for dec, *heard in timing]
    return float(np.mean(ok)) if ok else None


def choose_level(view: tuple[float, float], no_comm_mlp: tuple[float, float], no_comm_gru: tuple[float, float], operator: str | None,
                 swap: dict[str, int] | None, timing: list[list[int | None]]) -> dict[str, Any]:
    """The rule for one level, from the branch win rates of `view` and of the two families without a channel, who operates the group, the
    search for a swap, and the pairs of `share_in_time`."""
    totals = {"no_comm_gru": float(np.mean(no_comm_gru)), "no_comm_mlp": float(np.mean(no_comm_mlp))}
    strong = max(totals, key=totals.get)                                     # a tie goes to the family with memory
    share, reasons = share_in_time(timing), []
    if min(view) < VIEW_MIN:
        reasons.append(f"未解出: view does not solve both branches ({view[0]:.3f} / {view[1]:.3f} < {VIEW_MIN})")
    if totals[strong] > NO_COMM_MAX:
        reasons.append(f"{strong} manages without a channel ({totals[strong]:.3f} > {NO_COMM_MAX})")
    if operator not in ("fb", "wg"):
        reasons.append(f"no single operator ({operator})")
    elif len(timing) < MIN_COMPARABLE:
        reasons.append(f"来得及不下结论: only {len(timing)} comparable pairs, {MIN_COMPARABLE} needed")
    elif share < IN_TIME_MIN:
        reasons.append(f"来不及: a REPORT is heard before the decision in {share:.3f} < {IN_TIME_MIN} of {len(timing)} pairs")
    if swap is not None and swap["found"]:
        reasons.append(f"the other character can operate the group itself ({swap['found']} of {swap['pairs']} pairs)")
    searched = swap is not None and swap["pairs"] > 0      # 0 pairs: none could be searched, which says nothing about a swap
    return {"view": list(view), "no_comm": totals, "branches": {"no_comm_mlp": list(no_comm_mlp), "no_comm_gru": list(no_comm_gru)},
            "strong_no_comm": strong, "operator": operator, "swap": swap, "timing": timing, "in_time": share, "in_time_pairs": len(timing),
            "in_set": not reasons and searched, "unchecked": not reasons and not searched, "why_not": reasons}


def choose_channel_family(totals: dict[str, float]) -> str:
    """The family that stands for the channel, fixed on the same seeds; a tie goes to the MLP."""
    return max(s5.COMM, key=lambda f: totals[f])


def weights_file(teachers: Path, family: str, level: int) -> Path:
    return teachers / family / f"level_{level:02d}.pt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher(teachers: Path, family: str, level: int) -> Any:
    pol = tt.TeacherPolicy.from_checkpoint(weights_file(teachers, family, level), device="cpu")
    s5.require_current(pol.metadata, family, level)
    if family in s5.COMM and pol.metadata.get("protocol") != s5.PROTOCOL_STRICT:
        raise ValueError(f"{family} of level {level} was trained with the messages of {pol.metadata.get('protocol')}, not of {s5.PROTOCOL_STRICT}")
    return pol


async def play(env: s5.LevelEnv, teachers: Path, family: str, pairs: int, seed0: int) -> tuple[float, float]:
    """Branch win rates within the fixed horizon."""
    pol, comm = teacher(teachers, family, env.level), family in s5.COMM
    res = await s5.evaluate(env, pol.actor, comm, {MECH: 2 * pairs}, seed0, float(pol.metadata.get("temperature", 0.0)),
                            protocol=s5.PROTOCOL_STRICT if comm else None, clear=family == s5.VIEW)
    return branch_wins(res[MECH])


def operations(devices: list[dict[str, Any]], game: dict[str, Any], group: int, role: int) -> list[int]:
    """The steps at which `role` changed a button or lever of the group."""
    places, out = np.vstack([game["states"][:1], game["states"]]), set()
    for t, _frame, k, _value in game["events"]:
        d = devices[k]
        if d["trig"] and d["g"] == group:
            near = [float(np.hypot(places[t, 4 * r] - d["x"], places[t, 4 * r + 1] - d["y"])) for r in (0, 1)]
            if min(near) <= REACH and int(near[1] < near[0]) == role:
                out.add(int(t))
    return sorted(out)


def decision(ops: list[list[int]]) -> tuple[int, int] | None:
    """(game, step) of the first operation of a pair of games that has no counterpart in the other one."""
    lone = [[t for t in ops[i] if not any(abs(t - u) <= SAME_OP for u in ops[1 - i])] for i in (0, 1)]
    return min(((i, v[0]) for i, v in enumerate(lone) if v), key=lambda x: (x[1], x[0]), default=None)


async def report_timing(env: s5.LevelEnv, teachers: Path, pairs: int, seed0: int) -> list[list[int | None]]:
    """The pairs of `share_in_time`. `view` plays both games; its key presses are played again under the masks, where the character that
    is not blind says REPORT whenever the protocol lets it. No family with a channel plays."""
    group, = s5.select_mech2_flip_group(env.level)
    who = cs.operator_of(env.level, group)
    if who not in ("fb", "wg"):
        return []
    blind, pol = ("fb", "wg").index(who), teacher(teachers, s5.VIEW, env.level)
    sets, temp, out = s5.eval_set(env.level, MECH, 2 * pairs, seed0), float(pol.metadata.get("temperature", 0.0)), []
    say = [0 if r == blind else sv.REPORT for r in (0, 1)]
    for k in range(0, len(sets), 8):
        part = sets[k:k + 8]
        clear = [dict(e, conflict=s5.lift(c).to_js_config()) for e, c in part]
        seen = await env.play(s5.at_temperature(pol.actor, temp), clear, comm=False, greedy=not temp, obs=False, protocol=None)
        again = [dict(e, actions=v["actions"].tolist(), commActions=[say] * v["steps"]) for (e, _), v in zip(part, seen)]
        told = await env.play(None, again, comm=True, greedy=False, obs=False, protocol=s5.PROTOCOL_STRICT)
        if [(x["outcome"], x["steps"]) for x in told] != [(x["outcome"], x["steps"]) for x in seen]:
            raise RuntimeError(f"level {env.level}: the same key presses gave another game")
        for i in range(0, len(part), 2):
            first = decision([operations(env.devices, seen[i + j], group, blind) for j in (0, 1)])
            if first is None or any(seen[i + j]["outcome"] != "success" for j in (0, 1)):
                continue
            game, dec = first
            heard = [next((int(m[0]) for m in told[i + j]["messages"] if m[2] == sv.REPORT and m[3] == group), None) for j in (game, 1 - game)]
            out.append([dec, *heard])
    return out


async def run_level(level: int, teachers: Path, pairs: int, families: tuple[str, ...], seed0: int) -> dict[str, Any]:
    cs.assert_not_holdout(level)
    async with s5.LevelEnv(level, points=1) as env:
        out: dict[str, Any] = {f: await play(env, teachers, f, pairs, seed0) for f in families}
        if s5.VIEW in families:
            out["timing"] = await report_timing(env, teachers, pairs, seed0)
    return out


async def run_all(levels: list[int], teachers: Path, pairs: int, jobs: int, families: tuple[str, ...], seed0: int) -> dict[int, dict]:
    sem = asyncio.Semaphore(jobs)

    async def one(lv: int):
        async with sem:
            return lv, await run_level(lv, teachers, pairs, families, seed0)
    return dict(await asyncio.gather(*[one(lv) for lv in levels]))


def judge(level: int, r: dict[str, Any]) -> dict[str, Any]:
    group, = s5.select_mech2_flip_group(level)
    return {"group": group, **choose_level(r[s5.VIEW], r["no_comm_mlp"], r["no_comm_gru"], cs.operator_of(level, group), swap_search(level, group), r["timing"])}


def committed(path: Path, root: Path) -> str:
    """The path relative to `root` of a file that is committed as it is on disk. Raises otherwise."""
    rel = str(path.resolve().relative_to(root.resolve()))
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True)  # noqa: E731
    if git("cat-file", "-e", f"HEAD:{rel}").returncode or git("diff", "--quiet", "HEAD", "--", rel).returncode:
        raise RuntimeError(f"{rel} is not committed as it is on disk")
    return rel


def check_approved(path: Path = APPROVAL, root: Path = s5.ROOT) -> dict[str, Any]:
    """The user's go-ahead for this very rule and these seeds. Without it the selection seeds stay closed."""
    if not path.exists():
        raise RuntimeError(f"locked: no {path.name}, the user has not approved playing the selection seeds")
    rel, d = committed(path, root), json.loads(path.read_text())
    if (d.get("rule"), d.get("seed0"), d.get("pairs")) != (RULE, SET_SEED0, SET_PAIRS) or not d.get("approved"):
        raise RuntimeError(f"locked: {rel} is not an approval of {RULE} on {SET_PAIRS} pairs from {SET_SEED0}")
    return d


def pushed(path: Path, root: Path) -> None:
    """Raises unless the last commit of the file is on a branch of the remote."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    last = git("log", "-1", "--format=%H", "--", str(path.resolve().relative_to(root.resolve())))
    if not last or not git("branch", "-r", "--contains", last):
        raise RuntimeError(f"{path.name} has not been pushed")


def check_record(record: Path, made: Path, root: Path) -> None:
    record = root / record.relative_to(s5.ROOT)
    seen = json.loads(record.read_text()) if record.exists() and committed(record, root) else {}
    if not seen.get("finished") or seen["out_sha256"] != sha256(made):
        raise RuntimeError(f"{record.name} is not the committed record of the run that made {made.name}")


def unsearched() -> list[int]:
    """Candidates that could be chosen but were never searched for a swap. The search has to come before the selection seeds are opened: the
    list is fixed when it is written, a result added later no longer agrees with it."""
    single = [(lv, cs.select_mech2_flip_group(lv)[0]) for lv in candidates()]
    return [lv for lv, g in single if cs.operator_of(lv, g) in ("fb", "wg") and swap_search(lv, g) is None]


def check_second(d: dict[str, Any], root: Path) -> None:
    """Raises unless the list is the first one with nothing but the levels of REJUDGED played again: the same rows and the same weights for all
    the others. Of a level played again the four families are all new, and its `view` is not."""
    first = sr.read_first(sr.FIRST_LIST, root)
    if d.get("first_list_sha256") != sr.FIRST_FILES[sr.FIRST_LIST] or d.get("rejudged") != list(sr.REJUDGED):
        raise RuntimeError("the list does not say that it follows the first one")
    moved = [lv for lv, r in first["levels"][MECH].items() if int(lv) not in sr.REJUDGED and d["levels"][MECH][lv] != r]
    if moved:
        raise RuntimeError(f"levels {moved} are not as in the first list, and were not to be played again")
    check_new_weights(d["weights_sha256"], root)


def check_new_weights(weights: dict[str, str], root: Path) -> None:
    new = {f"{f}/level_{lv:02d}.pt" for lv in sr.REJUDGED for f in s5.FAMILIES}
    old = sr.read_first(sr.FIRST_LIST, root)["weights_sha256"]
    wrong = [f for f, h in weights.items() if (old[f] == h) == (f in new)]
    if wrong:
        raise RuntimeError(f"weights: all four families of levels {list(sr.REJUDGED)} have to be new and nothing else, but see {wrong[:5]}")


def channel_file(path: Path) -> Path:
    """Where the second step writes, next to the list of the first one."""
    return path.with_name(path.stem + "_channel.json")


def check_frozen(path: Path, teachers: Path, root: Path = s5.ROOT) -> dict[str, Any]:
    """The list of the first step and the families of the second one, if both are committed unchanged. Raises otherwise."""
    d, f = check_list(path, teachers, root), channel_file(path)
    rel, c = committed(f, root), json.loads(f.read_text())
    if (c["rule"], c["seed0"], c["pairs"], c["complete"], c["list_sha256"]) != (RULE, SET_SEED0, SET_PAIRS, True, sha256(path)):
        raise RuntimeError(f"{rel} was not made after {path.name} by the registered rule")
    if set(c["channel_family"][MECH]) != set(d["levels"][MECH]):
        raise RuntimeError(f"{rel} does not cover exactly the candidate levels")
    for lv, r in c["channel_family"][MECH].items():
        if choose_channel_family(r["wins"]) != r["family"]:
            raise RuntimeError(f"{rel}: level {lv} names another family for the channel than its win rates")
    first = sr.read_first(sr.FIRST_CHANNEL, root)["channel_family"][MECH]
    if any(c["channel_family"][MECH][lv] != r for lv, r in first.items() if int(lv) not in sr.REJUDGED):
        raise RuntimeError(f"{rel}: a level that was not played again has another family for the channel than before")
    check_record(CHANNEL_OPENED, f, root)
    return {**d, "channel_family": c["channel_family"]}


def check_list(path: Path, teachers: Path, root: Path = s5.ROOT) -> dict[str, Any]:
    """The frozen list, if it is committed unchanged and every weights file is the one it was made with. Raises otherwise."""
    rel, d = committed(path, root), json.loads(path.read_text())
    if d["rule"] != RULE or d["seed0"] != SET_SEED0 or d["pairs"] != SET_PAIRS or not d["complete"]:
        raise RuntimeError(f"{rel} was not made by the registered rule on all levels")
    if (d["view_min"], d["no_comm_max"], d["in_time_min"], d["min_comparable"], d["min_levels"]) != (VIEW_MIN, NO_COMM_MAX, IN_TIME_MIN, MIN_COMPARABLE, MIN_LEVELS):
        raise RuntimeError(f"{rel} has other thresholds than the registered ones")
    if d["scenario_rule"] != s5.SCENARIO_RULE or d["swap_search"] != json.loads(SWAP_FILE.read_text())["version"]:
        raise RuntimeError(f"{rel} was made with other lists of groups")
    if set(d["levels"]) != {MECH} or sorted(int(lv) for lv in d["levels"][MECH]) != candidates() or "channel_family" in d:
        raise RuntimeError(f"{rel} does not cover exactly the candidate levels")
    for lv, r in d["levels"][MECH].items():                # the list has to follow from the numbers next to it
        if judge(int(lv), {s5.VIEW: r["view"], **r["branches"], "timing": r["timing"]}) != r:
            raise RuntimeError(f"{rel}: level {lv} does not follow from its numbers")
        if r["unchecked"]:
            raise RuntimeError(f"{rel}: level {lv} passes all but the search for a swap, which has not been done")
    if [int(lv) for lv, r in d["levels"][MECH].items() if r["in_set"]] != d["chosen"][MECH]:
        raise RuntimeError(f"{rel}: the list does not follow from its levels")
    if len(d["chosen"][MECH]) < MIN_LEVELS:                # nothing is played after such a list: neither the second step nor the final test
        raise RuntimeError(f"{rel}: INSUFFICIENT_SCENARIOS, {len(d['chosen'][MECH])} levels, {MIN_LEVELS} needed")
    need = {f"{f}/level_{lv:02d}.pt" for lv in dp.TRAIN_LEVELS for f in (s5.VIEW, *s5.FAMILIES)}
    if set(d["weights_sha256"]) != need:
        raise RuntimeError(f"{rel} does not name the weights of every run")
    wrong = [f for f, h in d["weights_sha256"].items() if not (teachers / f).exists() or sha256(teachers / f) != h]
    if wrong:
        raise RuntimeError(f"weights differ from those the set was frozen with: {wrong[:5]}")
    check_second(d, root)
    check_record(OPENED, path, root)
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="*", help="only with --dev, all candidates by default; the second round plays those of seed_rounds.REJUDGED")
    ap.add_argument("--pairs", type=int, default=SET_PAIRS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--channel", action="store_true", help="second step: --out is the frozen list, committed and pushed; it is only read")
    ap.add_argument("--resume", action="store_true", help="go on with a run that was cut short: same commit, same weights")
    ap.add_argument("--dev", action="store_true", help="trial on the seeds of stage05_bench.py --dev; the file cannot be used for the final test")
    a = ap.parse_args(argv)
    a.levels = a.levels or (candidates() if a.dev else list(sr.REJUDGED))
    for lv in a.levels:
        cs.assert_not_holdout(lv)
    if not set(a.levels) <= set(candidates()):
        ap.error(f"candidates are {candidates()}")
    if not a.dev:
        if a.levels != list(sr.REJUDGED) or a.pairs != SET_PAIRS:
            ap.error(f"the selection seeds are played once: levels {list(sr.REJUDGED)}, {SET_PAIRS} pairs")
        if a.out.resolve() != LIST.resolve():
            ap.error(f"the list of the second round is {LIST.name}")
        try:
            check_approved()
            sr.first_kept(s5.ROOT)
        except RuntimeError as e:
            ap.error(str(e))
        if unsearched():
            ap.error(f"the selection seeds stay closed: levels {unsearched()} have not been searched for a swap ({SWAP_FILE.name})")
    trained = a.levels if a.dev else dp.TRAIN_LEVELS
    need = [weights_file(a.teachers, f, lv) for lv in trained for f in (s5.VIEW, *s5.FAMILIES)]
    gone = [str(p.relative_to(a.teachers)) for p in need if not p.exists()]
    if gone:
        ap.error(f"all runs have to be finished first; missing: {gone[:6]}")
    weights = {str(p.relative_to(a.teachers)): sha256(p) for p in need}
    seed0 = sb.DEV_SEED0 if a.dev else SET_SEED0
    made = channel_file(a.out) if a.channel else a.out
    try:
        sr.refuse_first([made, a.out.with_name(a.out.stem + "_raw.json")], s5.ROOT)
    except RuntimeError as e:
        ap.error(str(e))
    if made.exists() and json.loads(made.read_text()).get("complete"):
        ap.error(f"{made} is frozen already")
    same = {"rule": RULE, "seed0": SET_SEED0, "pairs": SET_PAIRS, "weights_sha256": weights, "rejudged": list(sr.REJUDGED), "first_list_sha256": sr.FIRST_FILES[sr.FIRST_LIST]}
    record, opened = CHANNEL_OPENED if a.channel else OPENED, {}
    try:
        if a.channel and not a.dev:
            check_list(a.out, a.teachers)
            pushed(a.out, s5.ROOT)
        if a.channel:
            same["list_sha256"] = sha256(a.out)
        if not a.dev:
            check_new_weights(weights, s5.ROOT)
            sb.check_trained_alike(a.teachers, trained)
            opened = sb.open_once(record, same, a.resume)
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        ap.error(f"the selection seeds stay closed: {e}")

    def games(families: tuple[str, ...]) -> dict[int, dict]:
        with contextlib.nullcontext() if a.dev else sr.opened(SET_SEED0, SET_PAIRS):
            return asyncio.run(run_all(a.levels, a.teachers, a.pairs, a.jobs, families, seed0))

    def write(d: dict[str, Any]) -> None:
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_text(json.dumps({"rule": RULE, "seed0": seed0, "pairs": a.pairs, "complete": not a.dev, **d}, indent=1) + "\n")
        if not a.dev:
            record.write_text(json.dumps(dict(opened, finished=datetime.now(timezone.utc).isoformat(timespec="seconds"), out_sha256=sha256(made)), indent=1) + "\n")

    if a.channel:                                          # the list is fixed by now and nothing here can change it
        heard = games(s5.COMM)
        channel = {str(lv): {"family": choose_channel_family(t), "wins": t} for lv, r in heard.items() for t in ({f: float(np.mean(r[f])) for f in s5.COMM},)}
        if not a.dev:
            channel = {**sr.read_first(sr.FIRST_CHANNEL, s5.ROOT)["channel_family"][MECH], **channel}
        write({"list_sha256": same["list_sha256"], "channel_family": {MECH: channel}})
        print(json.dumps({"channel_family": {lv: r["family"] for lv, r in channel.items()}}, indent=1))       # not how often they win
        return 0

    blind = games((s5.VIEW, "no_comm_mlp", "no_comm_gru"))
    sb.write_whole(a.out.with_name(a.out.stem + "_raw.json"), json.dumps({"seed0": seed0, "pairs": a.pairs, "levels": blind}, indent=1) + "\n")   # before anything can fail
    levels = {str(lv): judge(lv, r) for lv, r in blind.items()}
    if not a.dev:
        levels = {**sr.read_first(sr.FIRST_LIST, s5.ROOT)["levels"][MECH], **levels}
    chosen = [int(lv) for lv, r in levels.items() if r["in_set"]]
    open_ = [int(lv) for lv, r in levels.items() if r["unchecked"]]
    write({"view_min": VIEW_MIN, "no_comm_max": NO_COMM_MAX, "in_time_min": IN_TIME_MIN, "min_comparable": MIN_COMPARABLE, "min_levels": MIN_LEVELS,
           "scenario_rule": s5.SCENARIO_RULE, "swap_search": json.loads(SWAP_FILE.read_text())["version"], "chosen": {MECH: chosen},
           "levels": {MECH: levels}, "weights_sha256": weights, **({} if a.dev else {"rejudged": same["rejudged"], "first_list_sha256": same["first_list_sha256"]})})
    print(json.dumps({"chosen": chosen, "unchecked": open_, "pairs_compared_for_in_time": {lv: r["in_time_pairs"] for lv, r in levels.items()},
                      "why_not": {lv: r["why_not"] for lv, r in levels.items() if r["why_not"]}}, ensure_ascii=False, indent=1))
    if open_:
        print(f"levels {open_} pass all but the search for a swap, which has not been done: the list is not usable before it is", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
