"""Links for the way of the CoT aim (`cot_aim.next_place`) where the walking graph of route_plan has none, from the reference episodes.

  .venv/bin/python tools/aim_links.py            # plays the public references of six training levels, writes configs/aim_links.json

With all doors open the graph has no way from the start to the own exit on levels 16 (wg), 19, 20, 23, 24 (fb) and 30. A link leads from a place
of the graph over the places where the character stood to the next place of the graph that the graph does not reach from the first. It is
one-way, fixed, and the same whatever the doors, theta, the delays or the partner do. The graph itself (rewards use it) is not changed."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import cot_aim  # noqa: E402
import live_env as le  # noqa: E402
import mech_validator as mv  # noqa: E402
import route_plan as rp  # noqa: E402
import stage05_train as s5  # noqa: E402

LEVELS = (16, 19, 20, 23, 24, 30)


def play(pool: le.LivePool, page: int, lv: int, actions: list[list[int]]) -> dict[str, list[tuple[float, float, bool]]]:
    """Of each character, step by step: where it is, and whether it is on the ground."""
    env, nodes, out = pool.open(page, lv, br.level_seed(lv), conflict=None), br.serialize_dag_nodes(lv), {r: [] for r in le.ROLES}
    for t in range(len(actions) + 1):
        rec = env.get_step_record()
        for r in le.ROLES:
            out[r].append((*mv._char_pos(rec, r), bool(env.teacher_obs(r, t, None, nodes, s5.horizon(lv))[4] > 0)))
        if rec["mechanisms"]["terminal"]:
            assert rec["mechanisms"]["terminal"] == "success", (lv, rec["mechanisms"]["terminal"])
            return out
        if t < len(actions):
            env.step(*actions[t])
    raise RuntimeError(f"the reference of level {lv} does not finish")


def stood(track: list[tuple[float, float, bool]]) -> list[tuple[tuple[int, int], int]]:
    """The tiles it stood on or walked over, with the step. Between two steps on the ground: the tiles on the line."""
    out: list[tuple[tuple[int, int], int]] = []
    for t, (x, y, ground) in enumerate(track):
        if not ground:
            continue
        line = [(x, y)]
        if t and track[t - 1][2]:
            a, b, _ = track[t - 1]
            n = max(1, round(abs(x - a) / 8))
            line = [(a + (x - a) * k / n, b + (y - b) * k / n) for k in range(1, n + 1)]
        for p in line:
            tile = cot_aim.tile(*p)
            if not out or out[-1][0] != tile:
                out.append((tile, t))
    return out


def missing(level: int, role: str, track: list[tuple[float, float, bool]]) -> list[dict[str, Any]]:
    graph, links, last, over = rp.graph(level, role, None)[1], [], None, []
    for tile, t in stood(track):
        if tile not in graph:
            over.append(tile)
            continue
        if last is not None:
            seen, todo = {last[0]}, [last[0]]
            while todo:
                for n, _cost, _kind in graph.get(todo.pop(), ()):
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
            if tile not in seen:
                links.append({"steps": [last[1], t], "tiles": [list(p) for p in (last[0], *over, tile)]})
        last, over = (tile, t), []
    return links


def main() -> int:
    refs, got = json.loads(s5.REFS.read_text()), {}
    with le.LivePool(2) as pool:
        failed = pool.run(list(LEVELS), lambda p, lv: play(pool, p, lv, refs[str(lv)]["actions"]), lambda lv, r: got.__setitem__(lv, r) or False)
    if failed:
        return 1
    table = {"source": "tools/aim_links.py: the public reference episode of each level, without interference", "levels": {
        str(lv): {r: links for r in le.ROLES if (links := missing(lv, r, got[lv][r]))} for lv in LEVELS}}
    cot_aim.LINKS_FILE.write_text(json.dumps(table).replace('{"steps"', '\n  {"steps"') + "\n")
    print({lv: {r: len(v) for r, v in x.items()} for lv, x in table["levels"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
