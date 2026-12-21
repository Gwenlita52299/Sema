"""tools/counterfactual.py: geometry of the platform edit and the per-condition requests (no model)."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party/GameScaling"))
import counterfactual as cf  # noqa: E402

ACT = "<|action_start|>0 0 0 ; W ; ; ; ; ; <|action_end|>"


def _jpeg(color):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (853, 480), color).save(b, "JPEG", quality=90)
    return b.getvalue()


def test_platform_region_covers_closed_and_open_spots():
    x0, y0, x1, y1 = cf.platform_region(5, "platform@672,624")
    assert (x0, x1) == (544 - 64 - 6, 672 + 64 + 6) and (y0, y1) == (624 - 16 - 6, 624 + 16 + 6)
    bx = cf.game_box_to_frame((x0, y0, x1, y1), (853, 480))
    assert 340 < bx[0] < bx[2] < 500 and 290 < bx[1] < bx[3] < 340          # mid-screen, as seen in the frames


def test_paste_region_only_changes_the_box():
    from PIL import Image
    out = Image.open(io.BytesIO(cf.paste_region(_jpeg((0, 0, 0)), _jpeg((250, 250, 250)), (474, 602, 742, 646))))
    bx = cf.game_box_to_frame((474, 602, 742, 646), out.size)
    assert out.getpixel(((bx[0] + bx[2]) // 2, (bx[1] + bx[3]) // 2))[0] > 200
    assert out.getpixel((10, 10))[0] < 30


def test_conditions(tmp_path):
    frames = tmp_path / "f"
    frames.mkdir()
    for t in range(4):
        (frames / f"{t:04d}_fb.jpg").write_bytes(_jpeg((t * 40, 0, 0)))
    ep = {"level": 5, "steps_log": [{"t": t, "fb": {"action": ACT, "msg": None, "extra": "Open tasks:\n#1 x"}}
                                    for t in range(4)]}
    donor, region = _jpeg((250, 250, 250)), (474, 602, 742, 646)
    users = lambda m: [x for x in m if x["role"] == "user"]  # noqa: E731
    m, used = cf.build(ep, frames, "fb", 3, False, "orig", donor, region)
    assert len(users(m)) == 4 and used[3] == (frames / "0003_fb.jpg").read_bytes()
    m, used = cf.build(ep, frames, "fb", 3, False, "green_open_now", donor, region)
    assert used[3] != (frames / "0003_fb.jpg").read_bytes() and used[2] == (frames / "0002_fb.jpg").read_bytes()
    m, used = cf.build(ep, frames, "fb", 3, False, "green_open_all", donor, region)
    assert all(used[k] != (frames / f"{k:04d}_fb.jpg").read_bytes() for k in range(4))
    m, _ = cf.build(ep, frames, "fb", 3, False, "no_tasks", donor, region)
    assert all(len(u["content"]) == 2 for u in users(m))                      # no task-list text part
    m, _ = cf.build(ep, frames, "fb", 3, False, "no_history", donor, region)
    assert len(users(m)) == 1


def test_pick_donor():
    ep = {"skills": {"switch_events": [{"id": "group2_open", "step": 5}]},
          "steps_log": [{"t": t, "mech": {"groups": {"2": int(t >= 5)}},
                         "pos": {"fb": {"x": 600 if t < 17 else 300, "y": 620 if t < 17 else 860}}} for t in range(30)]}
    assert cf.pick_donor(ep, "fb", "2", (474, 602, 742, 646), after=10) == 17
