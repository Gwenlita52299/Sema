"""The prompt of SEMA v3.1, and the check that a model is asked with the prompt it was trained on.

SFT, DAgger, evaluation, serving, RL and Stage 4 all use `V31`: system prompt "v3", one past turn that carries its action,
message and reasoning, two views per turn. train_sft.py and train_grpo.py write what they trained with into the checkpoint
(`sema_prompt.json`); serve_gamescaling_mps.py passes it on in /v1/models. Whoever asks a model compares that with what it is
about to send. A difference is an error, and so is a checkpoint that does not say: `unchecked` is for base weights and for
checkpoints from before this file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import strict_v3 as sv

# What the pictures show, as page_recorder.js says it (`__semaRec.images`). "partner-gems-no-hints", from 2026-12-28 on:
# the gems the partner took stay visible, and the texts with which the game explains itself (level 1) are never drawn. "partner-gems", for
# some hours before, still had the texts. Before that the gems vanished; rows and checkpoints without a mark are from then. None of them mix.
# "/decider-is-blind-v1", from 2026-12-31 on: masked games also leave out what conflict_scenarios.hidden_by_rule names, however near it is.
# "/buried-gates-v1", from later that day on: gates behind the rock are drawn half transparent above it (withBuriedGates in page_recorder.js).
IMAGES = "partner-gems-no-hints/decider-is-blind-v1/buried-gates-v1"
OLD_IMAGES = "gems-vanish"
# What the aim of a CoT is (cot_aim.VERSION). "next-cell", from 2026-12-28 on: the coarse cell the character gets into next, never on the other
# side than its action. "next-cell/own-sight-v3.1", from 2026-12-29 on: the same, on the way to the goal of the new memory rule
# (stage05_train.MEMORY_RULE); before, the goal could lie back at a lever just pulled. Before "next-cell" it was the cell of the far goal;
# rows and checkpoints without a mark are from then. None of them mix.
COT = "next-cell/own-sight-v3.1"
OLD_COT = "far-goal"
# Which messages the system prompt explains and the queue shows (strict_v3.PROTOCOL). Without a mark: before REPORT.
# "/report-is-the-switch-v1", from 2027-01-01 on: the prompt says that open|closed of a REPORT is what the control has switched to, while
# the gate may still be moving.
MESSAGES = sv.PROTOCOL + "/report-is-the-switch-v1"
OLD_MESSAGES = sv.V32
V31: dict[str, Any] = {"prompt_style": "v3", "hist_actions": "full", "history": 1, "vision_mode": "dual", "images": IMAGES, "cot": COT,
                       "messages": MESSAGES}
FILE = "sema_prompt.json"


class PromptMismatch(ValueError):
    """A model would see another prompt than in training."""


def contract(prompt_style: str, hist_actions: str | bool, history: int, vision_mode: str,
             images: str = IMAGES, cot: str = COT, messages: str = MESSAGES) -> dict[str, Any]:
    if isinstance(hist_actions, bool):
        hist_actions = "full" if hist_actions else "none"
    return {"prompt_style": prompt_style, "hist_actions": hist_actions, "history": int(history), "vision_mode": vision_mode,
            "images": images, "cot": cot, "messages": messages}


def compare(trained: dict[str, Any] | None, asked: dict[str, Any], where: str, *, unchecked: bool = False) -> None:
    """Raises PromptMismatch unless a model trained with `trained` may be asked with `asked`."""
    if trained is None:
        if not unchecked:
            raise PromptMismatch(f"{where} does not say which prompt it was trained with ({FILE} is missing); asked with {asked}. "
                                 "If that is known to be right, say so: --unchecked-prompt, or prompt_unchecked in a config")
        print(f"[prompt] WARNING: {where} does not say which prompt it was trained with; asked with {asked}", flush=True)
        return
    trained = {"images": OLD_IMAGES, "cot": OLD_COT, "messages": OLD_MESSAGES, **trained}
    bad = {k: (trained.get(k), v) for k, v in asked.items() if trained.get(k) != v}
    if bad:                                                # `unchecked` does not excuse a difference that is known
        raise PromptMismatch(f"{where}: " + ", ".join(f"{k} was {a!r} in training, is {b!r} now" for k, (a, b) in bad.items()))


def require_v31(asked: dict[str, Any], where: str) -> None:
    compare(V31, asked, f"{where} (the v3.1 prompt)")


def write(ckpt: Path, trained: dict[str, Any]) -> None:
    (Path(ckpt) / FILE).write_text(json.dumps(trained, indent=1) + "\n", encoding="utf-8")


SMOKE = "not_for_training"                                 # in FILE: made with smoke-run data, or from weights that were


def is_smoke(ckpt: str | Path) -> bool:
    return bool((read(ckpt) or {}).get(SMOKE))


def read(ckpt: str | Path) -> dict[str, Any] | None:
    f = Path(ckpt) / FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def check_checkpoint(ckpt: str | Path, asked: dict[str, Any], *, unchecked: bool = False) -> None:
    compare(read(ckpt), asked, str(ckpt), unchecked=unchecked)


def check_server(base_url: str, asked: dict[str, Any], *, unchecked: bool = False) -> None:
    """Our server says it in /v1/models. vLLM gives the path of the model there (`root`), which is read if it is on this machine."""
    import requests

    url = base_url.rstrip("/") + "/models"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    m = (r.json().get("data") or [{}])[0]
    compare(m.get("sema_prompt") or read(m.get("root") or ""), asked, f"the model behind {base_url}", unchecked=unchecked)


def add_unchecked_flag(ap: Any) -> None:
    ap.add_argument("--unchecked-prompt", action="store_true",
                    help="ask a model that does not say which prompt it was trained with (base weights, old checkpoints)")
