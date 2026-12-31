"""Second look at withBuriedGates (f390f7a), written without the author's script. Run in a checkout of f390f7a:  python check24.py OUT [LEVEL ...]

Along the reference of each of the 24 training levels, under Mechanism I and II (theta A and B), every EVERY steps and for both characters:
 hidden  a gate farther than 192 px, or of a group the character is not told about: taking it out of the scene leaves both pictures byte-identical;
 shown   any other gate: taking it out changes the global picture (at least one pixel by more than 8 of 255);
 else    the picture with and without the new layer differs only near the gates the character may see (16 px, a JPEG block, around what they cover).
`gained` counts shown gates that made no difference to the old picture and do to the new one. No teacher and no seed segment is used."""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.cwd() / "tools"))
import check_strict_v3 as ck  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import live_env as le  # noqa: E402
import strict_v3 as sv  # noqa: E402

EVERY, NEAR = 30, 16
STATE = "const s = (window.__fbwg_game || Phaser.GAMES[0]).state.getCurrentState();"
GATES = "() => { " + STATE + """ return s.objects.map((o, i) => [i, o && o.options, o]).filter(x => x[1] && x[1].type === "platform")
  .map(x => { const p = x[1].properties || {}; return [x[0], p.group == null ? null : parseInt(p.group, 10), !!(x[2].sprite && x[2].sprite.visible)]; }); }"""
OLD = "(on) => { " + STATE + " const c = s.root.children; if (on) c.splice = function () { return []; }; else delete c.splice; }"
KIDS = "() => { " + STATE + " return s.root.children.length; }"
px = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), int)  # noqa: E731


def grown(m: np.ndarray) -> np.ndarray:
    out = np.zeros_like(m)
    for y, x in zip(*np.nonzero(m)):
        out[max(0, y - NEAR):y + NEAR + 1, max(0, x - NEAR):x + NEAR + 1] = True
    return out


def look(env) -> dict:
    env._frames = None
    return {r: env.capture_dual_frames(r) for r in le.ROLES}


def check(pool, page: int, level: int) -> dict:
    n = dict(level=level, states=0, hidden=0, shown=0, gained=0, changed_pictures=0, leak=[], missing=[], elsewhere=[], scene=0)
    for label, conf in (("mech1", cs.build_conflict_scenario(level, "mech1", tau_priv=0, seed=1)),
                        ("A", cs.build_conflict_scenario(level, "mech2", theta="A", seed=1)), ("B", cs.build_conflict_scenario(level, "mech2", theta="B", seed=1))):
        env = pool.open(page, level, ck.br.level_seed(level), conflict=conf, jitter_px=(0, 0))
        js = conf.to_js_config()
        acts = ck.REFS[str(level)]["actions"]
        for t in range(len(acts)):
            if env.get_step_record()["mechanisms"]["terminal"]:
                break
            if t % EVERY == 0:
                n["states"] += 1
                b, gates, kids = env.bodies(), env._call(GATES), env._call(KIDS)
                new = look(env)
                env._call(OLD, True)
                old = look(env)
                env._call(OLD, False)
                may = {r: np.zeros(px(new[r][0]).shape[:2], bool) for r in le.ROLES}
                for i, g, seen in gates:
                    if not seen:
                        continue
                    env._call(ck.TAKE_OUT_JS, [i, True])
                    a = look(env)
                    env._call(OLD, True)
                    a_old = look(env)
                    env._call(OLD, False)
                    env._call(ck.TAKE_OUT_JS, [i, False])
                    for r in le.ROLES:
                        d, h = math.dist(b["chars"][r], b["devices"][i]), (js.get("hidden") or {}).get(r) or {"all": [], "gates": []}
                        blind = g in h["all"] or g in h["gates"]
                        if not blind and abs(d - sv.RADIUS_PX) < 0.5:
                            continue
                        what = [label, t, r, i]
                        if blind or d > sv.RADIUS_PX:
                            n["hidden"] += 1
                            if a[r] != new[r]:
                                n["leak"].append(what)
                            continue
                        n["shown"] += 1
                        diff = np.abs(px(a[r][0]) - px(new[r][0])).max(2)
                        may[r] |= diff > 0
                        if diff.max() <= 8:
                            n["missing"].append(what + [round(d)])
                        elif np.abs(px(a_old[r][0]) - px(old[r][0])).max() <= 8:
                            n["gained"] += 1
                for r in le.ROLES:
                    wrong = np.abs(px(new[r][0]) - px(old[r][0])).max(2) > 0
                    n["changed_pictures"] += bool(wrong.any())
                    left = int((wrong & ~grown(may[r])).sum()) if wrong.any() else 0
                    if left:
                        n["elsewhere"].append([label, t, r, left])
                n["scene"] += env._call(KIDS) != kids or look(env) != new
            env.step(*acts[t])
    return n


if __name__ == "__main__":
    out = Path(sys.argv[1])
    done = {json.loads(x)["level"] for x in out.read_text().splitlines()} if out.exists() else set()
    levels = [lv for lv in (map(int, sys.argv[2:]) if sys.argv[2:] else dp.TRAIN_LEVELS) if lv not in done]
    for lv in levels:
        cs.assert_not_holdout(lv)

    def save(_j, r) -> bool:
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print({k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}, flush=True)
        return False
    with le.LivePool(2) as pool:
        lost = pool.run(levels, lambda page, lv: check(pool, page, lv), save)
    assert not lost, lost
