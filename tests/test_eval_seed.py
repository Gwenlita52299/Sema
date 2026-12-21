"""Seeds and the fixed clock of tools/eval_sema.py (pure parts; the browser side was checked on L6 replays, see
experiments/eval_reproducibility/README.md)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_sema as ev  # noqa: E402


def test_episode_seed_is_per_level_and_episode_and_can_be_off():
    assert ev.episode_seed(0, 6, 0) == 6000
    assert ev.episode_seed(0, 6, 1) == 6001
    assert ev.episode_seed(2, 6, 1) == 206001
    assert ev.episode_seed(-1, 6, 1) is None and ev.episode_seed(None, 6, 1) is None


def test_request_seed_differs_per_step_and_role():
    s = {ev.request_seed(6000, t, r) for t in range(50) for r in ("fb", "wg")}
    assert len(s) == 100
    assert ev.request_seed(None, 3, "fb") is None


def test_request_body_carries_the_seed_only_when_set():
    assert "seed" not in ev.request_body([], "/model", 1.0, 16)
    assert ev.request_body([], "/model", 1.0, 16, seed=7)["seed"] == 7


def test_cli_defaults():
    a = ev.parse_args([])
    assert a.seed == 0 and a.clock == "wall" and a.episode_offset == 0


def test_page_scripts_only_act_on_their_url_flags():
    seed_js = (ROOT / "tools/recorder/seed_random.js").read_text()
    clock_js = (ROOT / "tools/recorder/fixed_clock.js").read_text()
    assert "sema_seed=" in seed_js and "sema_clock=fixed" in clock_js
