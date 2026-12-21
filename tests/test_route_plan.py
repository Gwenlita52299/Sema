import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import route_plan as rp  # noqa: E402


def test_goal_is_standing_cell_in_front_of_exit():
    L, goal, dist, _ = rp.plan(1, "fb")
    assert goal == (33, 5) and dist[goal] == 0 and L.stand(*goal)


def test_level1_start_routes_right_and_whole_floor_connects():
    assert rp.direction(1, "fb", 96, 860.55) == "D"          # spawn: the route starts along the bottom floor
    L, _, dist, _ = rp.plan(1, "fb")
    assert all((c, 27) in dist for c in range(1, 26))       # the start floor reaches the exit


def test_mirror_flips_direction_and_hint():
    d = rp.direction(1, "fb", 96, 860.55)
    assert rp.direction(1, "fb", 96, 860.55, mirror=True) == {"A": "D", "D": "A"}[d]
    assert "right" in rp.hint(1, "fb", 96, 860.55) and "left" in rp.hint(1, "fb", 96, 860.55, mirror=True)


def test_falls_and_jumps_never_land_in_a_deadly_pool():
    for lv in range(1, 9):
        for role in ("fb", "wg"):
            L, _, _, nxt = rp.plan(lv, role)
            for (t, _kind) in nxt.values():
                assert not L.deadly(t[0], t[1] + 1)


def test_lift_platform_is_floor_not_wall():
    L = rp.Level(1, "fb")
    assert (34, 12) in L.plat and L.free(34, 12)              # the shaft stays open for jumps
    assert L.stand(34, 11)                                    # but the platform can be stood on


def test_jump_does_not_pass_through_walls():
    # level 6: from the ledge at (30, 9) the exit (32, 14) is behind the wall at rows 10-11
    L = rp.Level(6, "fb")
    assert all(t != (32, 14) for t, _c, k in L.edges(30, 9))


# --- v2: mechanism state, level 2 / 3 / 5 / 7 devices, slopes ---------------------------------------------------

def test_ceiling_slopes_do_not_block_the_body_but_floor_slopes_do():
    L7, L6 = rp.Level(7, "fb"), rp.Level(6, "fb")
    assert L7.gid(4, 15) == 4 and L7.free(4, 15)             # ceiling slope (gid 4 / 5): half empty
    assert L7.gid(5, 15) == 3 and not L7.free(5, 15)
    assert L6.gid(8, 6) == 2 and not L6.free(8, 6)            # floor slope: a wall and a floor, as in v1
    assert L7.stand(3, 16) and (3, 16) in rp._dijkstra(7, "fb", None, ((2, 25),))[0]   # level 7's left descent


def test_closed_gate_is_a_wall_open_gate_is_not():
    closed, opened = rp.Level(2, "fb", frozenset()), rp.Level(2, "fb", frozenset({0}))
    assert not any(closed.free(19, r) for r in range(16, 20))
    assert all(opened.free(19, r) for r in range(16, 20))
    assert all(rp.Level(2, "fb").free(19, r) for r in range(16, 20))   # unknown state: everything open (v1)


def test_box_is_a_step_never_a_wall():
    L = rp.Level(1, "fb", frozenset())
    assert (22, 7) in L.plat and L.free(22, 7) and L.free(22, 8)
    assert rp.direction(1, "fb", 96, 860.55) == "D"


def test_hanging_platform_is_a_floor_below_its_pivot():
    L = rp.Level(2, "fb")
    assert L.stand(12, 10) and L.stand(27, 10)                # pivots at columns 12 and 27, row 8


def test_fan_carries_you_up_its_column():
    L = rp.Level(3, "fb")
    ups = {t for t, _c, k in L.edges(36, 14) if k == "wind"}
    assert ups and all(t[1] < 14 for t in ups)


def test_fan_steers_onto_ledge_only_near_the_top():
    # L3 right fan (cols 35-37), landing ledge (32,3) to the left. Airborne in the shaft the start node stays
    # anchored to the fan bottom, so steering must follow the character's actual height.
    low = rp.waypoint(3, "fb", 1200, 300)
    assert low["kind"] == "wind" and low["dir"] == "none"     # still low in the shaft: just ride the wind
    for y in (60, 120, 150):                                  # hovering near the top: drift left onto the ledge
        top = rp.waypoint(3, "fb", 1200, y)
        assert top["kind"] == "wind" and top["dir"] == "L" and top["dx_px"] < 0


def test_pulley_platform_is_an_elevator():
    L = rp.Level(5, "fb")
    kinds = [(t, k) for t, _c, k in L.edges(4, 20)]
    assert ((4, 19), "lift") in kinds and ((4, 21), "lift") in kinds


def test_mechanism_first_goal_rule():
    sp = rp.load_sidecar(5)["spawn"]
    # level 5, nothing open: fireboy helps watergirl (stuck points g0 / g3) -> its switch first; watergirl waits
    assert rp.choose(5, "fb", *sp["fb"], opened=frozenset())[0] == "trigger"
    assert rp.hint(5, "fb", *sp["fb"], opened=frozenset()).endswith("(switch first)")
    assert rp.choose(5, "wg", *sp["wg"], opened=frozenset())[0] == "blocked"
    # group 3 open: now watergirl is out and helps fireboy (stuck point g2) -> her switch first
    assert rp.choose(5, "wg", *sp["wg"], opened=frozenset({3}))[0] == "trigger"
    # level 6 has no mechanisms: the exit; unknown state keeps the v1 behaviour (exit on the all-open map)
    assert rp.choose(6, "fb", *rp.load_sidecar(6)["spawn"]["fb"], opened=frozenset())[0] == "exit"
    assert rp.choose(5, "wg", *sp["wg"])[0] == "exit"


def test_opened_groups_from_episode_events(tmp_path):
    ep = tmp_path / "l07_ep"
    ep.mkdir()
    (ep / "meta.json").write_text(json.dumps({"level": 7, "recorder_version": "0.1"}))
    sc = rp.load_sidecar(7)
    open_steps = {1: 63, 2: 99, 5: 142, 0: 180, 3: 247}
    final = {f"group{g}_open": {"step": s, "confidence": "high", "source": "backfill"} for g, s in open_steps.items()}
    tracks = {}
    for e in sc["events"]:
        if e["kind"] == "group_open":
            g = int(e["group"])
            for rid in e["detect"]["receivers_moved"]:
                tracks[rid] = {"series": {"150": [1.0 if open_steps[g] <= 150 else 0.0]}}
    (ep / "mech_backfill.json").write_text(json.dumps({"final": final, "tracks": tracks}))

    st = rp.episode_open_steps(7, str(ep))
    assert st == open_steps
    assert rp.opened_at(7, str(ep), 150) == frozenset({1, 2, 5})


def test_pulley_shaft_respects_weight_and_chain_conservation():
    L_unweighted = rp.Level(4, "fb", frozenset())
    assert {(1, 27), (2, 27), (3, 27)} <= L_unweighted.plat
    assert (2, 13) not in L_unweighted.plat and (2, 4) not in L_unweighted.plat
    L_open = rp.Level(4, "fb")
    assert {(1, 13), (2, 13), (3, 13)} <= L_open.plat  # chain-length top stop at row 13
    assert (2, 4) not in L_open.plat                   # never bypasses the pink gate above


def test_diamonds_come_from_the_map_objects():
    d = rp.diamonds(4)
    assert len(d) == 12 and sum(r == "fb" for r, _, _ in d) == 6


def test_diamond_on_the_way_becomes_the_goal_until_taken():
    x, y = rp.load_sidecar(6)["spawn"]["fb"]
    assert rp.choose(6, "fb", x, y, frozenset(), 2, frozenset())[0] == "diamond"
    assert rp.choose(6, "fb", x, y, frozenset(), 2, frozenset(range(20)))[0] == "exit"
    assert rp.choose(6, "fb", x, y, frozenset(), 2, None)[0] == "exit"    # got=None: diamonds ignored
    assert rp.hint(6, "fb", x, y, opened=frozenset(), got=frozenset()).endswith("(diamond)")


def test_l4_fb_cannot_jump_over_yellow_barrier():
    x, y = rp.load_sidecar(4)["spawn"]["fb"]
    assert rp.choose(4, "fb", x, y, frozenset(), 2, None)[0] == "blocked"


def test_blocked_role_goes_for_its_reachable_diamonds():
    fb_x, fb_y = rp.load_sidecar(8)["spawn"]["fb"]
    assert rp.choose(8, "fb", fb_x, fb_y, frozenset(), 2, None)[0] == "blocked"
    assert rp.choose(8, "fb", fb_x, fb_y, frozenset(), 2, frozenset())[0] == "diamond"
    wg_x, wg_y = rp.load_sidecar(8)["spawn"]["wg"]
    assert rp.choose(8, "wg", wg_x, wg_y, frozenset(), 2, None)[0] == "push_ball"


def test_taken_diamonds_use_only_past_positions(tmp_path):
    ep = tmp_path / "l04_diamonds"
    ep.mkdir()
    fb_diamonds = [(i, x, y) for i, (r, x, y) in enumerate(rp.diamonds(4)) if r == "fb"]
    assert len(fb_diamonds) >= 2
    (i0, x0, y0), (i1, x1, y1) = fb_diamonds[0], fb_diamonds[1]
    rows = [
        {"step": 0, "state": {"game_state": {"player": {"x": 10.0, "y": 10.0}, "diamonds": {"fireboy": {"collected": 0}}}}},
        {"step": 20, "state": {"game_state": {"player": {"x": x0, "y": y0}, "diamonds": {"fireboy": {"collected": 1}}}}},
        {"step": 120, "state": {"game_state": {"player": {"x": x1, "y": y1}, "diamonds": {"fireboy": {"collected": 2}}}}},
    ]
    (ep / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    a, b = rp.taken_at(4, str(ep), "fb", 50), rp.taken_at(4, str(ep), "fb", 400)
    assert a == frozenset({i0})
    assert b == frozenset({i0, i1})
    assert a < b
    assert rp.taken_at(4, str(ep), "fb", -1) == frozenset()


def test_episode_pulley_tracks_reads_recorder_02_steps_jsonl(tmp_path):

    ep = tmp_path / "synth_l04_pulley"
    ep.mkdir()
    (ep / "meta.json").write_text(json.dumps({"level": 4, "recorder_version": "0.2"}))
    rows = [
        {"step": 0, "mechanisms": {"groups": {}, "devices": [
            {"id": "pulley@80,890", "type": "pulley", "p1": [80, 880], "p2": [912, 194]},
        ]}},
        {"step": 38, "mechanisms": {"groups": {}, "devices": [
            {"id": "pulley@80,890", "type": "pulley", "p1": [80, 438.6], "p2": [912, 635.4]},
        ]}},
    ]
    (ep / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    tracks = rp.episode_pulley_tracks(4, str(ep))
    assert tracks == {"pulley@80,890": [(0, 0.0, 0.0), (38, 441.4, -441.4)]}

    # Before lift (step 0): WG still goes to push_box; after 441.4px lift (step 38): box placed -> switches to trigger
    wg_x, wg_y = rp.load_sidecar(4)["spawn"]["wg"]
    st0 = rp.episode_state_at(4, str(ep), "wg", 0, wg_x, wg_y)
    st38 = rp.episode_state_at(4, str(ep), "wg", 38, wg_x, wg_y)
    assert "box@1087,127" not in st0.boxes_placed
    assert "box@1087,127" in st38.boxes_placed
    assert ("pulley@80,890", 0) in st38.pulley_weighted
    assert rp.choose(4, "wg", wg_x, wg_y, frozenset(), 2, None, state=st0)[0] == "push_box"
    assert rp.choose(4, "wg", wg_x, wg_y, frozenset(), 2, None, state=st38)[0] == "trigger"
