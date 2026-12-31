"""Carry weights of before strict-v3.3 (384 numbers in, 6 messages) over to the observation of now (393 in, 7 messages).

  .venv/bin/python tools/pad_checkpoint.py --src experiments/stage05/teachers_v31/view --dst experiments/stage05/teachers_v33_bases/view

The new inputs get columns of zeros and REPORT a row of zeros, so a player without messages chooses the same as before, bit for bit in the
kernel: the added products are 0. The critic gets zeros likewise. This is meant for `view` and `skill`, from which training starts. A family
with a channel can be carried over as well, but it plays another game then: REPORT is legal, with logit 0. Sources are never changed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_rollout as br  # noqa: E402
import teacher_obs as to  # noqa: E402

AT, DIM = to.REPORT_AT, to.REPORT_DIM


def pad_actor(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """State dict of the MLP or of either GRU, in the order it had."""
    gru = "enc.0.weight" in sd
    first, head = ("enc.0.weight", "act_head") if gru else ("fc1.weight", "fc3")
    w = sd[first]
    if w.shape[1] != to.OBS_DIM_V2 + gru:
        raise ValueError(f"reads {w.shape[1] - gru} numbers, not {to.OBS_DIM_V2}")
    out = dict(sd)
    out[first] = torch.cat([w[:, :AT], w.new_zeros(w.shape[0], DIM), w[:, AT:]], 1)
    if sd[f"{head}.bias"].shape[0] != to.N_ACTIONS:          # the GRU without a channel has no message outputs
        out[f"{head}.weight"] = torch.cat([sd[f"{head}.weight"], w.new_zeros(1, sd[f"{head}.weight"].shape[1])], 0)
        out[f"{head}.bias"] = torch.cat([sd[f"{head}.bias"], w.new_zeros(1)])
    return out


def pad_critic(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    w = sd["net.0.weight"]
    if w.shape[1] != to.CRITIC_STATE_DIM_V2:
        raise ValueError(f"critic reads {w.shape[1]} numbers, not {to.CRITIC_STATE_DIM_V2}")
    return {**sd, "net.0.weight": torch.cat([w, w.new_zeros(w.shape[0], to.CRITIC_STATE_DIM - w.shape[1])], 1)}


def pad(ckpt: dict[str, Any]) -> dict[str, Any]:
    """A `.raw.pt` of stage05_train.Learner or a `.pt` of TeacherPolicy."""
    if "actor" in ckpt:
        return {**ckpt, "actor": pad_actor(ckpt["actor"]), "critic": pad_critic(ckpt["critic"]), "padded_from_obs_dim": to.OBS_DIM_V2}
    return {**ckpt, "obs_dim": to.OBS_DIM_V3, "critic_state_dim": to.CRITIC_STATE_DIM, "actor_state_dict": pad_actor(ckpt["actor_state_dict"]),
            "critic_state_dict": ckpt["critic_state_dict"] and pad_critic(ckpt["critic_state_dict"]),
            "metadata": {**ckpt["metadata"], "padded_from_obs_dim": to.OBS_DIM_V2}}


def pad_blob(w: np.ndarray) -> np.ndarray:
    """Weights of the MLP as the kernel takes them."""
    if w.size != br.N_WEIGHTS_V2:
        raise ValueError(f"{w.size} numbers are not an MLP with {to.OBS_DIM_V2} inputs")
    cut = br.OBS_DIM_V2 * br.HIDDEN
    last = br.HIDDEN + br.HIDDEN * br.HIDDEN + br.HIDDEN
    head = w[cut + last:].reshape(br.HIDDEN + 1, -1)
    return np.concatenate([np.insert(w[:cut].reshape(-1, br.HIDDEN), [AT] * DIM, 0, axis=0).ravel(), w[cut:cut + last],
                           np.pad(head, ((0, 0), (0, 1))).ravel()]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="directory with level_NN.pt / level_NN.raw.pt")
    ap.add_argument("--dst", type=Path, required=True, help="another directory; existing files are not overwritten")
    a = ap.parse_args()
    if "teachers_v31" in a.dst.resolve().parts:
        raise SystemExit("teachers_v31 stays as it is: choose another directory")
    a.dst.mkdir(parents=True, exist_ok=True)
    for src in sorted(p for p in a.src.iterdir() if p.name.startswith("level_") and p.is_file()):
        dst = a.dst / src.name
        if dst.exists():
            raise SystemExit(f"{dst} exists")
        if src.suffix == ".pt":
            torch.save(pad(torch.load(src, map_location="cpu", weights_only=False)), dst)
        else:                                              # budgets and records of the choice, unchanged
            shutil.copy(src, dst)
        print(src.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
