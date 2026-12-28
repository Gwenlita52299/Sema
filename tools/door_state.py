"""Paths, milestones and potential of `dag_pbrs.py` by the doors and not by their levers.

`dag_pbrs.DAGState.from_mechanisms` takes `groups[g] == 1` for "the doors of g are open". Under Mechanism II, theta = B, the doors of the
flipped group are open while the lever is off, and pulling it closes them. VoI, CTDE, DAgger, data generation and
`teacher_obs.build_critic_state` get their state and potential from here. Without a flipped group everything is that of `dag_pbrs.py`.
(Stage 0.5 training has its own handling of theta = B and does not use this file.)
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
from typing import Any

import dag_pbrs as dp
import mech_validator as mv


def _flipped(mech: dict[str, Any], conflict: Any) -> frozenset[int]:
    flipped = mech.get("flipped")
    return frozenset(int(g) for g in (mv.flipped_groups(conflict) if flipped is None else flipped))


def dag_state(level: int, step_rec: dict[str, Any], *, conflict: Any = None, **kw: Any) -> dp.DAGState:
    """`DAGState.from_mechanisms` of a record.

    The nodes of a flipped group count as done from the start. Its doors are open then, and what the reference run has to bring
    about there is there already: no reward for the state at the start, nor for closing the door. What a closed door costs is
    in the length of the way. `group_open` of dag_pbrs means "moved since the start", which here is when the door has closed."""
    mech = step_rec.get("mechanisms") or {}
    flipped = _flipped(mech, conflict)
    if not flipped:
        return dp.DAGState.from_mechanisms(level, mech, **kw)
    nodes = dp.load_skeleton(level).nodes if level in dp.TRAIN_LEVELS else ()
    done = {n.id for n in nodes if n.kind in ("group_on", "group_open") and n.group in flipped}
    kw["prev_cleared"] = frozenset(kw.get("prev_cleared") or ()) | done
    st = dp.DAGState.from_mechanisms(level, mv.as_open(mech, conflict), **kw)
    return dataclasses.replace(st, groups_open=st.groups_open - flipped | st.groups_on & flipped)


class FlippedPBRS(dp.DAGPBRS):
    """Where there is no way, `d_dag` takes the shortest way with every door of the level open, plus 2 tiles. That can be less than the
    way there was before the door closed (level 1: 26.04 against 26.94), and closing it would earn something. So a way is
    never shorter than with the flipped doors open. The potential is still a function of the state alone."""

    def __init__(self, level: int, flipped: frozenset[int], config: dp.DAGPBRSConfig | None = None):
        super().__init__(level, config=config)
        self.flipped = flipped

    def d_dag(self, role, pos, goal_xy, opened=None):
        opened = frozenset(opened or ())
        d = super().d_dag(role, pos, goal_xy, opened)
        return d if self.flipped <= opened else max(d, super().d_dag(role, pos, goal_xy, opened | self.flipped))


@lru_cache(maxsize=64)
def _pbrs(level: int, flipped: frozenset[int], config: dp.DAGPBRSConfig | None) -> FlippedPBRS:
    return FlippedPBRS(level, flipped, config)


def pbrs(level: int, mech: dict[str, Any], config: dp.DAGPBRSConfig | None = None, conflict: Any = None) -> dp.DAGPBRS:
    """The potential for the episode a record comes from."""
    flipped = _flipped(mech, conflict)
    return _pbrs(level, flipped, config) if flipped else dp.get_dag_pbrs(level, config)
