"""Which triggers are pressed when a level starts: configs/trigger_starts.json, read once from each training level as loaded.

  .venv/bin/python tools/make_trigger_starts.py [--check]

Read at the first playable frame, before anybody moves, from a fresh load of the game in third_party/. A fact of the map: it does not
depend on theta, the delay or the seed. Held-out levels are never opened (RolloutPool.load refuses them).
"""
from __future__ import annotations

import argparse
import asyncio
import json

import batch_rollout as br
import sidecar_events as se


async def read() -> dict[str, list[dict]]:
    out = {}
    async with br.RolloutPool(1) as pool:
        for level in se.TRAIN_LEVELS:
            await pool.load(0, level)
            out[str(level)] = await pool.pages[0].evaluate(br.TRIGGERS_JS)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare only")
    a = ap.parse_args()
    if not a.check:                                        # the old table must not refuse the levels
        br.trigger_starts = lambda: {}
    levels = asyncio.run(read())
    if a.check:
        print("the table holds" if levels == json.loads(br.TRIGGER_STARTS.read_text())["levels"] else "the table differs")
        return int(levels != json.loads(br.TRIGGER_STARTS.read_text())["levels"])
    rows = ",\n".join(f' "{lv}": [\n' + ",\n".join("  " + json.dumps(r) for r in t) + "\n ]" for lv, t in levels.items())
    br.TRIGGER_STARTS.write_text('{"source": "tools/make_trigger_starts.py: every training level as loaded, first playable frame, before anybody moves",\n'
                                 f'"levels": {{\n{rows}\n}}}}\n')
    print("pressed at the start:", {lv: [r["group"] for r in t if r["on"]] for lv, t in levels.items() if any(r["on"] for r in t)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
