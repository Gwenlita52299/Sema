"""Experimental conditions layered on GameScaling's official GameWorld connector.

  python scripts/sema_conditions.py apply keyswap GW_DIR
  python scripts/sema_conditions.py apply wasdmask GW_DIR
  python scripts/sema_conditions.py restore GW_DIR      (git checkout of the touched files)

keyswap (role-swap control): each agent keeps its character identity, but the key set shown in
its prompt is swapped — Watergirl is told Up/Left/Right, Fireboy is told W/A/D. With
SEMA_KEY_SWAP=1 the connector maps every executed key through the bijection
w<->ArrowUp, a<->ArrowLeft, s<->ArrowDown, d<->ArrowRight (instead of SFT_WASD_REMAP), so an
agent's *prompted* keys move its own character and the other set moves its partner — the mirror
image of the baseline.

wasdmask (SEMA action interface): both roles are told W/A/D. With SEMA_ROLE_WASD=1 the connector maps
w/a/s/d to arrows for the arrow-key role (Fireboy) and then drops every key that is not legal for the role.
Pair with the server's sampling-time mask (tools/serve_gamescaling_mps.py --action-keys W,A,D).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GAME_YAML = "catalog/games/12_fireboy-and-watergirl.yaml"
AGENT_PY = "agents/mm_agents/qwen_3_vl_sft.py"

WG_CONTROLS = """        - W: Jump
        - A: Move left
        - D: Move right
        - W + A: Jump left
        - W + D: Jump right"""
FB_CONTROLS = """        - ArrowUp: Jump
        - ArrowLeft: Move left
        - ArrowRight: Move right
        - ArrowUp + ArrowLeft: Jump left
        - ArrowUp + ArrowRight: Jump right"""

PATCH_MARK = "# SEMA_KEY_SWAP patch"
YAML_MARK = "# SEMA keyswap: ACTION SPACE blocks swapped between roles"
YAML_MARK_WASD = "# SEMA wasdmask: both roles are told W/A/D (Fireboy mapped to arrows by the connector)"
PATCH = f'''    def _remap_wasd(self, action: dict) -> dict:  {PATCH_MARK}
        def _map_keys(action, f, keep=lambda k: True, dedupe=False):
            if action.get("action") == "press_key" and action.get("key"):
                action["key"] = f(action["key"])
            elif action.get("action") == "press_keys" and action.get("keys"):
                action["keys"] = [k for k in (f(k) for k in action["keys"]) if keep(k)]
            elif action.get("action") == "key_timeline" and action.get("slots"):
                slots = [[it for it in (it if str(it).startswith("MOUSE:") else f(it) for it in slot)
                          if str(it).startswith("MOUSE:") or keep(it)] for slot in action["slots"]]
                action["slots"] = [list(dict.fromkeys(sl)) for sl in slots] if dedupe else slots
            return action
        if os.environ.get("SEMA_ROLE_WASD"):
            allowed = set(getattr(self.config, "allowed_keys", None) or ())
            to_arrow = {{"w": "ArrowUp", "a": "ArrowLeft", "s": "ArrowDown", "d": "ArrowRight"}}
            arrow_role = bool(allowed) and allowed <= set(to_arrow.values())
            f = (lambda k: to_arrow.get(k, k)) if arrow_role else (lambda k: k)
            return _map_keys(action, f, keep=lambda k: (not allowed) or k in allowed, dedupe=True)
        if os.environ.get("SEMA_KEY_SWAP"):
            swap = {{"w": "ArrowUp", "a": "ArrowLeft", "s": "ArrowDown", "d": "ArrowRight"}}
            swap.update({{v: k for k, v in list(swap.items())}})
            return _map_keys(action, lambda k: swap.get(k, k))
        return self._remap_wasd_official(action)

    def _remap_wasd_official(self, action: dict) -> dict:'''



def apply_keyswap(gw: Path) -> None:
    g = gw / GAME_YAML
    s = g.read_text()
    if not s.startswith(YAML_MARK):
        assert s.count(WG_CONTROLS) == 1 and s.count(FB_CONTROLS) == 1, "unexpected game yaml layout"
        s = s.replace(WG_CONTROLS, "@@WG@@").replace(FB_CONTROLS, WG_CONTROLS).replace("@@WG@@", FB_CONTROLS)
        g.write_text(YAML_MARK + "\n" + s)

    a = gw / AGENT_PY
    t = a.read_text()
    if PATCH_MARK not in t:
        old = "    def _remap_wasd(self, action: dict) -> dict:"
        assert t.count(old) == 1, "unexpected agent layout"
        a.write_text(t.replace(old, PATCH))
    print(f"[conditions] keyswap active in {g.name} and {a.name}")


def _patch_agent(gw: Path) -> None:
    a = gw / AGENT_PY
    t = a.read_text()
    if PATCH_MARK not in t:
        old = "    def _remap_wasd(self, action: dict) -> dict:"
        assert t.count(old) == 1, "unexpected agent layout"
        a.write_text(t.replace(old, PATCH))


def apply_wasdmask(gw: Path) -> None:
    g = gw / GAME_YAML
    s = g.read_text()
    if not s.startswith("# SEMA"):
        assert s.count(WG_CONTROLS) == 1 and s.count(FB_CONTROLS) == 1, "unexpected game yaml layout"
        g.write_text(YAML_MARK_WASD + "\n" + s.replace(FB_CONTROLS, WG_CONTROLS))
    _patch_agent(gw)
    print(f"[conditions] wasdmask active in {g.name} and {AGENT_PY.rsplit('/', 1)[-1]}")


def restore(gw: Path) -> None:
    repo = subprocess.run(["git", "-C", str(gw), "rev-parse", "--show-toplevel"],
                          capture_output=True, text=True, check=True).stdout.strip()
    rels = [str((gw / p).resolve().relative_to(Path(repo).resolve())) for p in (GAME_YAML, AGENT_PY)]
    subprocess.run(["git", "-C", repo, "checkout", "--", *rels], check=True)
    print("[conditions] restored official connector files")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "apply" and sys.argv[2] == "keyswap":
        apply_keyswap(Path(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "apply" and sys.argv[2] == "wasdmask":
        apply_wasdmask(Path(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == "restore":
        restore(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
