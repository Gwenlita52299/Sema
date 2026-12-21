"""tools/replay_step.py: rebuilding a recorded request and reading completions (no model, no browser)."""
import base64
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party/GameScaling"))
import eval_sema as ev  # noqa: E402
import replay_step as rs  # noqa: E402

ACT = "<|action_start|>0 0 0 ; W ; W D ; D ; ; ; <|action_end|>"


def _frames(tmp_path, n, role="fb"):
    from PIL import Image
    d = tmp_path / "L05_00_frames"
    d.mkdir()
    for t in range(n):
        b = io.BytesIO()
        Image.new("RGB", (1280, 720), (t, 0, 0)).save(b, "JPEG")
        url = ev.data_url(base64.b64encode(b.getvalue()).decode())
        ev.save_jpeg(url, d / f"{t:04d}_{role}.jpg")
    return d


def _ep(n):
    return {"level": 5, "steps_log": [{"t": t, "fb": {"action": ACT, "msg": "ACK #1: ok" if t == 2 else None,
                                                      "extra": f"shown {t}"}} for t in range(n)]}


def test_rebuild_matches_eval_structure_and_bytes(tmp_path):
    frames = _frames(tmp_path, 8)
    msgs = rs.rebuild(_ep(8), frames, "fb", 7, hist_actions=False)
    users = [m for m in msgs if m["role"] == "user"]
    assert len(users) == 6                                              # 5 past turns + current
    assert users[-1]["content"][-1]["text"].strip() == "shown 7"
    img = users[-1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(img.split(",", 1)[1]) == (frames / "0007_fb.jpg").read_bytes()
    first = rs.rebuild(_ep(8), frames, "fb", 0, hist_actions=False)
    assert sum(m["role"] == "user" for m in first) == 1
    with pytest.raises(ValueError):
        rs.rebuild({"level": 5, "steps_log": [{"t": 0, "fb": {"action": ACT, "msg": None}}]}, frames, "fb", 0, False)


def test_body_for_forced_reasoning():
    m = [{"role": "user", "content": "x"}]
    plain = rs.body_for(m, "plain", "P.", 48, 1.0)
    assert plain["messages"][-1]["content"] == "<think>" and "min_think_tokens" not in plain
    force = rs.body_for(m, "force", "P.", 48, 1.0)
    assert force["messages"][-1]["content"] == "<think>\nP." and force["min_think_tokens"] == 48
    assert force["max_tokens"] > plain["max_tokens"] and len(force["messages"]) == 2


def test_split_and_category():
    r = rs.split(" I am on the ledge, wait.\n<msg>DONE #1: done</msg>\n</think>\n\n" + ACT, "force", "P.")
    assert r["msg"] == "DONE #1: done" and r["think"].startswith("P. I am on the ledge") and "<msg>" not in r["think"]
    assert r["keys"] == "W WD D . . ." and r["category"] == "jump-right"
    p = rs.split("\n\n</think>\n\n<|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>", "plain", "")
    assert p["category"] == "idle" and p["think"] == "" and p["msg"] is None
    assert rs.split("still thinking", "force", "P.")["category"] == "no action"
    assert rs.category("0 0 0 ; A ; A ; ; ; ; ") == "left"


def test_rebuild_respects_step2_config_history_prompt_style_and_comm(tmp_path):
    import json
    import counterfactual as cf
    import sema_format as sf

    ep_dir = tmp_path / "run" / "episodes"
    ep_dir.mkdir(parents=True)
    ep_path = ep_dir / "L05_00.json"
    ep = _ep(8)
    ep_path.write_text(json.dumps(ep))
    frames = _frames(ep_dir, 8)
    (tmp_path / "run" / "config.json").write_text(json.dumps({
        "hist_actions": "none", "history": 1, "prompt_style": "compact", "comm": "none",
    }))

    ps = rs.prompt_settings_for_episode(ep_path, ep)
    assert ps == {"hist_actions": False, "history_len": 1, "prompt_style": "compact", "comm_prompt": False}

    msgs = rs.rebuild(ep, frames, "fb", 7, **ps)
    cf_msgs, _ = cf.build(ep, frames, "fb", 7, ps["hist_actions"], "orig", None, None,
                          history_len=ps["history_len"], prompt_style=ps["prompt_style"], comm_prompt=ps["comm_prompt"])
    assert msgs == cf_msgs
    users = [m for m in msgs if m["role"] == "user"]
    assert len(users) == 2                                              # history=1 + current turn
    assert users[0]["content"][-1]["text"].strip() == "shown 6"
    assert users[1]["content"][-1]["text"].strip() == "shown 7"
    assert msgs[0]["content"] == sf.system_prompt("fb", 5, comm=False, style="compact")
    assert "F1-F12" not in msgs[0]["content"] and "<msg>" not in msgs[0]["content"]
