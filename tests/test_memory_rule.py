"""The memory of doors out of view (teacher_obs._saw_triggers, sawTriggers in batch_rollout.js) on every sequence of sights, without games.

A group is described by its triggers and which of them are pressed when the level starts; a lever and a button are the same to the rule.
Hidden: which way round the door is (w: open while a trigger is pressed, or while none is) and every trigger, which may change at any
step after the first. At every step any part may be in view: the door, each trigger. Against the rule stands the plain enumeration of
all hidden states that agree with what was seen, as in experiments/stage05/memory_fix/beliefs.py.
"""
import itertools
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import dag_pbrs as dp  # noqa: E402
import teacher_obs as to  # noqa: E402

try:
    import playwright  # noqa: F401
    GAME = (ROOT / "third_party").exists()
except ImportError:
    GAME = False

FEW_SURE = (4, 8, 9, 21, 23, 28, 30, 31)      # hardly any step of the games of the final check on these levels was certain
MERGED, IN_KERNEL, ONE_BY_ONE = 10, 7, {1: 6, 2: 4}       # steps; two triggers have 32 ways to go on at every step, hence fewer


def structures(levels) -> dict[tuple[int, ...], list[tuple[int, int]]]:
    """{pressed at the start, one entry per trigger: the (level, group) that are like this}; groups without a door are left out."""
    rows, out = json.loads((ROOT / "configs" / "trigger_starts.json").read_text())["levels"], {}
    for level in levels:
        doors = {int(d["group"]) for d in dp.get_dag_pbrs(level).sidecar["devices"] if d["role"] == "receiver" and d.get("group") is not None}
        for g in sorted(doors):
            on = tuple(sorted(int(r["on"]) for r in rows[str(level)] if r["group"] == g))
            if on:
                out.setdefault(on, []).append((level, g))
    return out


def step(memory: dict, sight: tuple, start: bool, first: bool) -> dict:
    """The memory after one sight (door or None, each trigger or None), as _visible_groups_from_mech calls the rule."""
    door, trig = sight
    m = {k: {g: (list(v) if isinstance(v, list) else v) for g, v in d.items()} for k, d in memory.items()}
    now = {0: any(trig)} if any(trig) or None not in trig else {}
    doors = {} if door is None else {0: bool(door)}
    m["recv"].update(doors)
    to._saw_triggers(m, now, doors, {0: start}, first)
    return m


def sight_of(w: int, trig: tuple, view: tuple) -> tuple:
    return (int(any(trig)) ^ w if view[0] else None), tuple(s if v else None for s, v in zip(trig, view[1:]))


def fits(sight: tuple, w: int, trig: tuple) -> bool:
    return sight[0] in (None, int(any(trig)) ^ w) and all(a in (None, b) for a, b in zip(sight[1], trig))


def freeze(m: dict) -> tuple:
    return tuple((k, tuple((g, tuple(v) if isinstance(v, list) else int(v)) for g, v in sorted(m[k].items()))) for k in sorted(m))


def every_step(start: tuple, steps: int):
    """Yields (memory before, sight, memory after, worlds after, first step?) for all sequences of `steps` sights. Sequences that leave
    the same hidden states and the same memory go on alike and are followed once."""
    n, trigs = len(start), list(itertools.product((0, 1), repeat=len(start)))
    layer = {(frozenset((w, start) for w in (0, 1)), freeze({"recv": {}, "turns": {}, "was": {}})): {"recv": {}, "turns": {}, "was": {}}}
    for t in range(steps):
        after = {}
        for (worlds, _), memory in layer.items():
            may = worlds if t == 0 else {(w, s) for w, _ in worlds for s in trigs}
            for sight in {sight_of(w, s, v) for w, s in may for v in itertools.product((0, 1), repeat=n + 1)}:
                left = frozenset(x for x in may if fits(sight, *x))
                m = step(memory, sight, bool(any(start)), t == 0)
                yield memory, sight, m, left, t == 0
                after[left, freeze(m)] = m
        layer = after


class MemoryRule(unittest.TestCase):
    def test_what_is_certain_is_remembered_right(self):
        found = structures(dp.TRAIN_LEVELS)
        self.assertLessEqual(set(structures(FEW_SURE)), set(found))
        self.assertEqual({lv for lv in FEW_SURE}, {lv for v in structures(FEW_SURE).values() for lv, _ in v})
        for start in found:
            sure = steps = 0
            for _, sight, m, worlds, _ in every_step(start, MERGED):
                can, steps = {int(any(s)) ^ w for w, s in worlds}, steps + 1
                self.assertTrue(can)
                if sight[0] is not None:
                    self.assertEqual(int(m["recv"][0]), sight[0])
                if len(can) == 1:
                    sure += 1
                    self.assertEqual({int(m["recv"][0])}, can, f"triggers {start}, sight {sight}, memory {m}")
            self.assertGreater(sure, 100, start)
            print(f"triggers pressed at the start {start}: {steps} different steps, {sure} certain", file=sys.stderr)

    def test_the_same_sights_leave_the_same_memory(self):
        """One by one, from the hidden side: w, every change of the triggers, everything that can be in view."""
        for start in structures(dp.TRAIN_LEVELS):
            n, length, games, orders = len(start), ONE_BY_ONE[len(start)], 0, 0
            views, trigs = list(itertools.product((0, 1), repeat=n + 1)), list(itertools.product((0, 1), repeat=n))
            empty = {"recv": {}, "turns": {}, "was": {}}
            todo = [(0, [(w, 1, empty) for w in (0, 1)])]              # all hidden games with the same sights: (w, how many, memory)
            while todo:
                t, alike = todo.pop()
                if t == length:
                    games, orders = games + sum(k for _, k, _ in alike), orders + 1
                    continue
                after = {}
                for w, k, memory in alike:
                    for s, v in itertools.product(trigs if t else [start], views):
                        sight = sight_of(w, s, v)
                        after.setdefault(sight, []).append((w, k, step(memory, sight, bool(any(start)), t == 0)))
                for sight, rows in after.items():
                    self.assertEqual(len({freeze(m) for _, _, m in rows}), 1, sight)
                    todo.append((t + 1, [(w, sum(k for x, k, _ in rows if x == w), next(m for x, _, m in rows if x == w)) for w in {x for x, _, _ in rows}]))
            self.assertEqual(games, 2 * len(views) ** length * len(trigs) ** (length - 1))
            print(f"triggers pressed at the start {start}: {games} games of {length} steps, {orders} different sequences of sights", file=sys.stderr)

    @unittest.skipUnless(GAME, "needs the game")
    def test_the_kernel_does_the_same(self):
        import live_env as le

        plain = lambda m: {k: {str(g): list(v) if isinstance(v, list) else int(v) for g, v in d.items()} for k, d in m.items()}  # noqa: E731
        with le.LivePool(1) as pool:
            env = pool.open(0, 1, 0)
            for start in structures(dp.TRAIN_LEVELS):
                todo, n = every_step(start, IN_KERNEL), 0
                while rows := list(itertools.islice(todo, 5000)):
                    cases = [[plain(memory), {"0": int(any(trig))} if any(trig) or None not in trig else {}, {} if door is None else {"0": door}, first]
                             for memory, (door, trig), _, _, first in rows]
                    got = env._call("""([initial, cases]) => cases.map(([m, now, doors, start]) => {
                        Object.assign(m.recv, doors); window.__semaBatchRollout.sawTriggers(m, now, doors, initial, start); return m; })""",
                                    [{"0": int(any(start))}, cases])
                    self.assertEqual(got, [plain(m) for _, _, m, _, _ in rows])
                    n += len(rows)
                print(f"triggers pressed at the start {start}: {n} steps the same in the kernel", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
