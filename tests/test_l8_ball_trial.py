"""Trial of the level 8 waypoint: the two buttons that balls press send the characters to the ball; no other level changes."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import batch_rollout as br  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402

BEFORE = {  # sha256 of the node table at 22fa2ca
    1: "f0c150093b91ac9126b949cbfe997f07e2e21cdcc1357b4f960cd883257ecac1",
    2: "7831f712502cdd31130b548f8880ab92021e8f9a179c46664bfa68b2d07554ea",
    3: "2a38e2a9ac70b1392781f5bea949ced42b6f2ea141e92b643fa8b5378f216dbd",
    4: "bfc8fa983b2e6c57981f7b28e20caf8a16e2a3ac1fdcd89ed582ef5a39586428",
    5: "9e74b1363e72e94c3ff5e76b7c045161241def8e01c932cf0c9917d1ceeca312",
    6: "6f4f338e789c53565dde6a76781f9c8ebcc47af572accbd2fc633e0525f4a79c",
    7: "7264226553131a5a861f470a867efe3b9b33672650a9f83d06ea4a94f60516ff",
    9: "4e91bb28eb270665a14de5897c8efedff932d4863bf8ff46a9845c09a8d48d8b",
    11: "66e587454c3eab09121752d7dd792e468caa4accaa20134b1415a0bf72997abd",
    12: "0d5d3fd6180752fa3f69a20e2056031ad227f56727c1b5a0e2e09c1d46348296",
    15: "5a0399a7fe806359d93a604421f022aff072d552352af4b9dae1523a329f4f75",
    16: "c160db53234fe1b38430690c3a080b598a30ccada8f44e55b3a1c2a73ee1844f",
    17: "35e8f56db4809d2807d6322eccfe567b713706e32596a3681d85a8da4ab32484",
    19: "34f2887bd91dd8ffb759afb66ca40f73d8cb1e9c306454e82e5ce49d5ac76b78",
    20: "77deb99dea1ca0f287042b3da7ee10debe2c6b3a20efb0914e063ee19525dc3a",
    21: "129914170bced763cdbcf9386fe835686d3f5dfd98bdc91411240fe363b8dd72",
    23: "c178e105778b898cb556b977f826f2d7e10a5450f7bf3ee8326256385e6d14f7",
    24: "22ae648870ff77457903d97d10ed332488157b32f516f66e9535de4490a27308",
    26: "7e3ddb22d927a644a2c5715cf90217d3d9498d677f15f3a7f9cedfd6850298a7",
    27: "077d3c541b597d45fdbd1a2c273ddf9bd23f2e4f9260e22da98d9b9386f1b839",
    28: "e0726d80ce7bda64cae683bd6bf21314fe36f741d30723eebe919e16bee37826",
    30: "2107395c57fdf3cd9593b1f70795a98c5db67f7bad166aa40efc0df9f4036079",
    31: "4e280b9d1f738dc37458ad2df41c3b8ab0368034de19db7b99681eb0de3a10a4",
}


def test_the_other_23_levels_are_byte_identical():
    now = {lv: hashlib.sha256(json.dumps(br.serialize_dag_nodes(lv), sort_keys=True).encode()).hexdigest() for lv in cs.TRAIN_LEVELS if lv != 8}
    assert len(now) == 23 and now == BEFORE


def test_level_8_goes_to_the_ball_as_the_python_waypoint_does():
    p, buttons = dp.get_dag_pbrs(8), {}
    for n in br.serialize_dag_nodes(8):
        if n["group"] is not None:
            buttons.setdefault(n["group"], set()).add(tuple(n["trig_xy"]))
    assert buttons == {5: {(992.0, 352.0)}, 0: {(1088.0, 160.0)}, 1: {(448.0, 896.0)}, 2: {(192.0, 896.0)}}
    assert all(buttons[g] == {p._trigger_xy(g, (0.0, 0.0))} for g in (5, 0))
