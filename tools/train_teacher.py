"""SEMA v3.1 Stage 0.5 CTDE-MAPPO Privileged Teacher Trainer & `TeacherPolicy` Wrapper.

Implements `docs/ARCHITECTURE_V3.md` §5.2 & §4.1:
  1. `oracle_comm`: Information-Shielded Native `CCG-10` Privileged Teacher
     - Decentralized Actor: 3-layer MLP `393 -> 240 ReLU -> 240 ReLU -> 17` (156,497 params;
       `384 -> 240 -> 240 -> 16` before strict-v3.3, `358 -> 240 -> 240 -> 16` in v1 mode), outputting:
         * 10 `CCG-10` canonical action logits (`0..9`)
         * 7 communication primitive logits (`0:NONE, 1:NEED, 2:HOLD, 3:READY, 4:RELEASE, 5:ACK, 6:REPORT`)
     - Exportable bit-for-bit to `Float32Array` weight blobs for V8 WASM `window.__semaBatchRollout`.
     - Centralized Critic: 80-dim privileged state `s_t^full` -> scalar team value `V(s_t^full)`.

  2. `strong_no_comm`: Bayesian-Strong Decentralized No-Comm Teacher
     - History-bearing GRU actor + explicit step counter (`obs_dim -> 240 -> GRU(128) -> 10`).
     - Communication channel strictly disabled: everything heard (`teacher_obs.heard_slice`) zeroed inside forward(),
       comm output locked to `0:NONE`.

  3. `TeacherPolicy`: Fast inference wrapper exported for `data-sft` Stage 1 & DAgger
     (greedy optimal `c*`, safe advantage-threshold exploration `{c : A(s, c) >= -delta_safe}`,
     safety-mask support, checkpoint save/load, and V8 `Float32Array` export).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOOLS_PATH = Path(__file__).resolve().parent
if str(TOOLS_PATH) not in sys.path:
    sys.path.insert(0, str(TOOLS_PATH))

import batch_rollout as br  # noqa: E402
import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import dag_pbrs as dp  # noqa: E402
import strict_v3 as sv  # noqa: E402
import teacher_obs as to  # noqa: E402


# ------------------------------------------------------------------ Device Selection

def select_device(requested: str = "auto") -> torch.device:
    """Cleanly select CPU / MPS / CUDA device."""
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("cpu")
    return torch.device(req)


# ------------------------------------------------------------------ Networks

class OracleCommMLPActor(nn.Module):
    """Information-Shielded 3-layer MLP Actor (~156K params for v3 393-dim, ~154K for v2 384-dim, ~148K for v1 358-dim).

    Architecture matches `tools/recorder/batch_rollout.js` WASM SIMD MLP identically:
      fc1(obs_dim, 240) -> ReLU -> fc2(240, 240) -> ReLU -> fc3(240, 17)
    where outputs `0..9` are `CCG-10` action logits and `10..16` are the 7 comm primitive logits (6 of them before version 3).
    """

    def __init__(
        self,
        obs_dim: int = to.OBS_DIM_V3,
        hidden_dim: int = to.HIDDEN_DIM,
        n_actions: int = to.N_ACTIONS,
        n_comm: int | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        self.n_comm = to.n_comm_of(self.obs_dim) if n_comm is None else int(n_comm)
        self.out_dim = self.n_actions + self.n_comm

        self.fc1 = nn.Linear(self.obs_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.out_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for layer, gain in ((self.fc1, math.sqrt(2.0)), (self.fc2, math.sqrt(2.0)), (self.fc3, 0.1)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_raw(self, obs: torch.Tensor) -> torch.Tensor:
        """Return the raw logits (matches V8 WASM `forward()` output exactly)."""
        h = F.relu(self.fc1(obs))
        h = F.relu(self.fc2(h))
        return self.fc3(h)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        raw = self.forward_raw(obs)
        act_logits = raw[..., : self.n_actions]
        comm_logits = raw[..., self.n_actions : self.out_dim]
        return act_logits, comm_logits, None

    def export_v8_weights(self) -> np.ndarray:
        """Export parameters as flat little-endian `float32` array matching `batch_rollout.js` layout.

        Layout: W1[in][out], b1, W2[in][out], b2, W3[in][out], b3 (row-major transposed from PyTorch).
        """
        parts: list[np.ndarray] = []
        for layer in (self.fc1, self.fc2, self.fc3):
            w_t = layer.weight.detach().to(device="cpu", dtype=torch.float32).numpy().T.reshape(-1)
            b = layer.bias.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1)
            parts.append(np.ascontiguousarray(w_t, dtype="<f4"))
            parts.append(np.ascontiguousarray(b, dtype="<f4"))
        return np.concatenate(parts).astype("<f4", copy=False)

    def load_v8_weights(self, blob: np.ndarray | bytes) -> None:
        """Load flat `Float32Array` blob in `batch_rollout.js` layout into this PyTorch module."""
        arr = np.frombuffer(blob, dtype="<f4") if isinstance(blob, (bytes, bytearray)) else np.asarray(blob, dtype=np.float32).reshape(-1)
        expected = self.num_parameters()
        if arr.size != expected:
            raise ValueError(f"Expected {expected} floats for obs_dim={self.obs_dim}, got {arr.size}")
        offset = 0
        with torch.no_grad():
            for layer in (self.fc1, self.fc2, self.fc3):
                n_out, n_in = layer.weight.shape
                w_sz = n_in * n_out
                w = arr[offset : offset + w_sz].reshape(n_in, n_out).T.copy()
                offset += w_sz
                b = arr[offset : offset + n_out].copy()
                offset += n_out
                layer.weight.copy_(torch.from_numpy(w).to(device=layer.weight.device, dtype=layer.weight.dtype))
                layer.bias.copy_(torch.from_numpy(b).to(device=layer.bias.device, dtype=layer.bias.dtype))


class StrongNoCommGRUActor(nn.Module):
    """Bayesian-strong decentralized no-comm teacher with GRU history memory + explicit step counter.

    Strictly disables communication:
      - Zeroes everything heard (`teacher_obs.heard_slice`) inside `forward()` so messages can never leak.
      - Outputs deterministic `0:NONE` comm logits (`[0, -1e9, ...]`).
    """

    def __init__(
        self,
        obs_dim: int = to.OBS_DIM_V3,
        hidden_dim: int = to.HIDDEN_DIM,
        gru_hidden: int = 128,
        n_actions: int = to.N_ACTIONS,
        n_comm: int | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_hidden = int(gru_hidden)
        self.n_actions = int(n_actions)
        self.n_comm = to.n_comm_of(self.obs_dim) if n_comm is None else int(n_comm)

        # +1 extra explicit normalized step-progress channel (derived from obs[..., 11] = time_left)
        self.enc = nn.Sequential(
            nn.Linear(self.obs_dim + 1, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.gru_hidden),
            nn.ReLU(),
        )
        self.gru = nn.GRU(self.gru_hidden, self.gru_hidden, batch_first=True)
        self.act_head = nn.Linear(self.gru_hidden, self.n_actions)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.act_head.weight, gain=0.1)
        nn.init.zeros_(self.act_head.bias)

    def export_v8_weights(self) -> np.ndarray:
        """Flat `float32` weights for the in-page GRU of `batch_rollout.js` (`loadGru`)."""
        def flat(*ts: torch.Tensor) -> list[np.ndarray]:
            return [t.detach().to(device="cpu", dtype=torch.float32).numpy() for t in ts]
        g, parts = self.gru, []
        for w, b in ((self.enc[0].weight, self.enc[0].bias), (self.enc[2].weight, self.enc[2].bias),
                     (g.weight_ih_l0, g.bias_ih_l0), (g.weight_hh_l0, g.bias_hh_l0),
                     (self.act_head.weight, self.act_head.bias)):
            w_np, b_np = flat(w, b)
            parts += [w_np.T.reshape(-1), b_np.reshape(-1)]
        return np.concatenate(parts).astype("<f4")

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        return torch.zeros(1, batch_size, self.gru_hidden, device=dev, dtype=torch.float32)

    def _mask_comm_channels(self, obs: torch.Tensor) -> torch.Tensor:
        """Zero out what was heard (TaskQueue and report) and append explicit elapsed-step fraction `1 - time_left`."""
        x = obs.clone()
        if x.shape[-1] >= to.OBS_DIM_V1 + to.TASK_QUEUE_DIM:
            x[..., to.heard_slice(x.shape[-1])] = 0.0
        elapsed = (1.0 - x[..., 11:12]).clamp(0.0, 1.0)
        return torch.cat([x, elapsed], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accepts `(B, D)` or `(B, T, D)` obs tensor and returns `(act_logits, comm_logits, next_hidden)`."""
        squeeze_t = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0).unsqueeze(0)
            squeeze_t = True
            squeeze_b = True
        elif obs.dim() == 2:
            obs = obs.unsqueeze(1)
            squeeze_t = True
            squeeze_b = False
        else:
            squeeze_b = False

        x = self._mask_comm_channels(obs)
        feat = self.enc(x)
        if hidden is None:
            hidden = self.init_hidden(batch_size=feat.shape[0], device=feat.device)
        out, next_h = self.gru(feat, hidden)
        act_logits = self.act_head(out)

        # Deterministic NONE comm logits (comm strictly disabled)
        comm_logits = torch.full(
            (*act_logits.shape[:-1], self.n_comm),
            -1e9,
            device=act_logits.device,
            dtype=act_logits.dtype,
        )
        comm_logits[..., 0] = 0.0

        if squeeze_t:
            act_logits = act_logits.squeeze(1)
            comm_logits = comm_logits.squeeze(1)
        if squeeze_b:
            act_logits = act_logits.squeeze(0)
            comm_logits = comm_logits.squeeze(0)
        return act_logits, comm_logits, next_h


class OracleCommGRUActor(StrongNoCommGRUActor):
    """The same recurrent network with the TaskQueue as input and the message primitives as output.

    `StrongNoCommGRUActor` has a memory and `OracleCommMLPActor` has none, so their difference is not the value of messages
    alone; with this one the two sides can be compared at equal capacity.
    """

    def __init__(self, obs_dim: int = to.OBS_DIM_V3, hidden_dim: int = to.HIDDEN_DIM, gru_hidden: int = 128,
                 n_actions: int = to.N_ACTIONS, n_comm: int | None = None):
        super().__init__(obs_dim, hidden_dim, gru_hidden, n_actions, n_comm)
        self.act_head = nn.Linear(self.gru_hidden, self.n_actions + self.n_comm)
        nn.init.orthogonal_(self.act_head.weight, gain=0.1)
        nn.init.zeros_(self.act_head.bias)

    def _mask_comm_channels(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, (1.0 - obs[..., 11:12]).clamp(0.0, 1.0)], dim=-1)

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        both, _, next_h = super().forward(obs, hidden)
        return both[..., : self.n_actions], both[..., self.n_actions :], next_h


class CentralizedCritic(nn.Module):
    """Centralized 80-dim privileged team value network `V(s_t^full)`."""

    def __init__(self, state_dim: int = to.CRITIC_STATE_DIM, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, state_full: torch.Tensor) -> torch.Tensor:
        return self.net(state_full).squeeze(-1)


# ------------------------------------------------------------------ TeacherPolicy Inference Wrapper

@dataclass
class TeacherDecision:
    """Single-step output of `TeacherPolicy.act()` for Stage 1 data gen, DAgger, and eval."""

    action_id: int
    action_str: str
    action_probs: np.ndarray
    action_logits: np.ndarray
    comm_id: int
    comm_name: str
    comm_probs: np.ndarray
    comm_logits: np.ndarray
    logp_action: float
    logp_comm: float
    value: float | None = None
    hidden: torch.Tensor | None = None


class TeacherPolicy:
    """Fast inference wrapper around a trained `oracle_comm` or `strong_no_comm` teacher.

    Usable directly by `data-sft` (`gen_teacher_data.py`, `dagger_rewind.py`) and `eval_oracle_delta.py`.
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: CentralizedCritic | None = None,
        *,
        mode: str = "oracle_comm",
        device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
    ):
        if mode not in ("oracle_comm", "oracle_comm_gru", "strong_no_comm"):
            raise ValueError(f"mode must be 'oracle_comm', 'oracle_comm_gru' or 'strong_no_comm', got {mode!r}")
        self.mode = mode
        self.device = select_device(device) if isinstance(device, str) else device
        self.actor = actor.to(self.device)
        self.actor.eval()
        self.critic = critic.to(self.device) if critic is not None else None
        if self.critic is not None:
            self.critic.eval()
        self.obs_dim = int(getattr(actor, "obs_dim", to.OBS_DIM_V3))
        self.metadata = dict(metadata or {})

    @property
    def comm_enabled(self) -> bool:
        return self.mode != "strong_no_comm"

    @property
    def recurrent(self) -> bool:
        return isinstance(self.actor, StrongNoCommGRUActor)

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor | None:
        if isinstance(self.actor, StrongNoCommGRUActor):
            return self.actor.init_hidden(batch_size=batch_size, device=self.device)
        return None

    def export_v8_weights(self) -> np.ndarray:
        return self.actor.export_v8_weights()

    def save_checkpoint(self, path: str | Path, *, export_blob: bool = True, extra_meta: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        if extra_meta:
            meta.update(extra_meta)
        payload: dict[str, Any] = {
            "format": "sema_teacher_v3",
            "mode": self.mode,
            "obs_dim": self.obs_dim,
            "hidden_dim": int(getattr(self.actor, "hidden_dim", to.HIDDEN_DIM)),
            "gru_hidden": int(getattr(self.actor, "gru_hidden", 128)),
            "critic_state_dim": int(self.critic.state_dim) if self.critic is not None else to.CRITIC_STATE_DIM,
            "critic_hidden_dim": int(self.critic.hidden_dim) if self.critic is not None else 256,
            "actor_state_dict": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic_state_dict": (
                {k: v.detach().cpu() for k, v in self.critic.state_dict().items()}
                if self.critic is not None
                else None
            ),
            "metadata": meta,
        }
        torch.save(payload, p)
        if export_blob and isinstance(self.actor, OracleCommMLPActor):
            blob_path = p.with_suffix(".v8.bin")
            blob_path.write_bytes(self.actor.export_v8_weights().tobytes())
        return p

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto") -> "TeacherPolicy":
        dev = select_device(device)
        ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
        mode = str(ckpt.get("mode", "oracle_comm"))
        obs_dim = int(ckpt.get("obs_dim", to.OBS_DIM_V2))
        hidden_dim = int(ckpt.get("hidden_dim", to.HIDDEN_DIM))
        if mode == "oracle_comm":
            actor: nn.Module = OracleCommMLPActor(obs_dim=obs_dim, hidden_dim=hidden_dim)
        else:
            actor = (OracleCommGRUActor if mode == "oracle_comm_gru" else StrongNoCommGRUActor)(
                obs_dim=obs_dim,
                hidden_dim=hidden_dim,
                gru_hidden=int(ckpt.get("gru_hidden", 128)),
            )
        actor.load_state_dict(ckpt["actor_state_dict"])
        critic = None
        if ckpt.get("critic_state_dict") is not None:
            critic = CentralizedCritic(
                state_dim=int(ckpt.get("critic_state_dim", to.CRITIC_STATE_DIM_V2)),
                hidden_dim=int(ckpt.get("critic_hidden_dim", 256)),
            )
            critic.load_state_dict(ckpt["critic_state_dict"])
        return cls(actor, critic, mode=mode, device=dev, metadata=ckpt.get("metadata"))

    @classmethod
    def from_v8_blob(
        cls,
        blob_or_path: np.ndarray | bytes | str | Path,
        *,
        obs_dim: int = to.OBS_DIM_V3,
        device: str = "cpu",
    ) -> "TeacherPolicy":
        if isinstance(blob_or_path, (str, Path)):
            raw: np.ndarray | bytes = Path(blob_or_path).read_bytes()
        else:
            raw = blob_or_path
        arr = np.frombuffer(raw, dtype="<f4") if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.float32)
        if arr.size == br.N_WEIGHTS:
            obs_dim = br.OBS_DIM
        elif arr.size == br.N_WEIGHTS_V2:
            obs_dim = br.OBS_DIM_V2
        elif arr.size == br.N_WEIGHTS_V3:
            obs_dim = br.OBS_DIM_V3
        actor = OracleCommMLPActor(obs_dim=obs_dim)
        actor.load_v8_weights(arr)
        return cls(actor, None, mode="oracle_comm", device=device)

    @torch.no_grad()
    def _eval_logits(
        self,
        obs_i: np.ndarray | torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None]:
        x = torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        act_l, comm_l, next_h = self.actor(x, hidden)
        return (
            act_l[0].detach().cpu().numpy().astype(np.float32),
            comm_l[0].detach().cpu().numpy().astype(np.float32),
            next_h,
        )

    @torch.no_grad()
    def value(self, s_full: np.ndarray | torch.Tensor) -> float:
        if self.critic is None:
            return 0.0
        x = torch.as_tensor(s_full, dtype=torch.float32, device=self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return float(self.critic(x)[0].item())

    def act(
        self,
        obs_i: np.ndarray | torch.Tensor,
        *,
        greedy: bool = True,
        temperature: float = 1.0,
        safety_mask: Sequence[float] | np.ndarray | None = None,
        s_full: np.ndarray | torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        rng: np.random.Generator | None = None,
        comm_enabled: bool | None = None,
        comm_mask: int | None = None,
    ) -> TeacherDecision:
        """Select a native `CCG-10` action and comm primitive from information-shielded `s_t^i`.

        `comm_mask` (bit c: primitive c is legal, `strict_v3.Legal.mask`) is applied before the choice, as in the training kernel."""
        act_logits, comm_logits, next_h = self._eval_logits(obs_i, hidden)
        if comm_mask is not None:
            comm_logits = to.apply_comm_mask_logits(comm_logits, comm_mask)
        masked_act = to.apply_safety_mask_logits(act_logits, safety_mask)

        temp = max(1e-4, float(temperature))
        scaled = (masked_act.astype(np.float64) - float(np.max(masked_act))) / temp
        probs_a64 = np.exp(scaled)
        probs_a64 /= float(np.sum(probs_a64))
        probs_a = probs_a64.astype(np.float32)

        if greedy:
            aid = int(np.argmax(masked_act))
        else:
            gen = rng if rng is not None else np.random.default_rng()
            aid = int(gen.choice(to.N_ACTIONS, p=probs_a64))
        logp_a = float(math.log(max(float(probs_a64[aid]), 1e-12)))

        use_comm = self.comm_enabled if comm_enabled is None else (bool(comm_enabled) and self.comm_enabled)
        if not use_comm:
            cid = 0
            probs_c = np.zeros(to.N_COMM, dtype=np.float32)
            probs_c[0] = 1.0
            logp_c = 0.0
        else:
            c_scaled = (comm_logits.astype(np.float64) - float(np.max(comm_logits))) / temp
            probs_c64 = np.exp(c_scaled)
            probs_c64 /= float(np.sum(probs_c64))
            probs_c = probs_c64.astype(np.float32)
            if greedy:
                cid = int(np.argmax(comm_logits))
            else:
                gen = rng if rng is not None else np.random.default_rng()
                cid = int(gen.choice(len(probs_c64), p=probs_c64))
            logp_c = float(math.log(max(float(probs_c64[cid]), 1e-12)))

        val = self.value(s_full) if (s_full is not None and self.critic is not None) else None
        return TeacherDecision(
            action_id=aid,
            action_str=ccg10.ccg10_string(aid),
            action_probs=probs_a,
            action_logits=masked_act,
            comm_id=cid,
            comm_name=to.COMM_PRIMITIVES[cid],
            comm_probs=probs_c,
            comm_logits=comm_logits,
            logp_action=logp_a,
            logp_comm=logp_c,
            value=val,
            hidden=next_h,
        )

    def safe_action_subset(
        self,
        obs_i: np.ndarray | torch.Tensor,
        *,
        delta_safe: float = 0.5,
        safety_mask: Sequence[float] | np.ndarray | None = None,
        hidden: torch.Tensor | None = None,
    ) -> list[int]:
        """Return safe exploration action set `{c : A_teacher(s_t, c) >= -delta_safe}` (ARCHITECTURE_V3 §5.3).

        Uses log-policy advantage `log pi(c|s) - max_{c'} log pi(c'|s)` after applying `safety_mask`.
        Always includes the greedy optimal action `c*`.
        """
        act_logits, _, _ = self._eval_logits(obs_i, hidden)
        masked = to.apply_safety_mask_logits(act_logits, safety_mask)
        lse = float(np.log(np.sum(np.exp(masked - float(np.max(masked))))) + float(np.max(masked)))
        log_probs = masked - lse
        best_lp = float(np.max(log_probs))
        adv = log_probs - best_lp
        subset = [c for c in range(to.N_ACTIONS) if adv[c] >= -float(delta_safe) and masked[c] > -1e8]
        best_c = int(np.argmax(masked))
        if best_c not in subset:
            subset.insert(0, best_c)
        return sorted(subset)

    def sample_safe_exploration(
        self,
        obs_i: np.ndarray | torch.Tensor,
        *,
        delta_safe: float = 0.5,
        temperature: float = 0.5,
        safety_mask: Sequence[float] | np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        hidden: torch.Tensor | None = None,
    ) -> tuple[int, int, TeacherDecision]:
        """Stage 1 wide-pipe exploration: sample from safe subset while returning greedy optimal `c*` as SFT label."""
        greedy_dec = self.act(obs_i, greedy=True, safety_mask=safety_mask, hidden=hidden)
        subset = self.safe_action_subset(obs_i, delta_safe=delta_safe, safety_mask=safety_mask, hidden=hidden)
        temp = max(1e-4, float(temperature))
        sub_logits = np.array([greedy_dec.action_logits[c] for c in subset], dtype=np.float64)
        sub_logits = (sub_logits - np.max(sub_logits)) / temp
        p = np.exp(sub_logits)
        p /= np.sum(p)
        gen = rng if rng is not None else np.random.default_rng()
        sampled = int(subset[int(gen.choice(len(subset), p=p))])
        return sampled, greedy_dec.action_id, greedy_dec


# ------------------------------------------------------------------ CTDE-MAPPO Trainer

@dataclass
class MAPPOConfig:
    """Hyperparameters for CTDE-MAPPO training of `oracle_comm` and `strong_no_comm` teachers."""

    mode: str = "oracle_comm"  # "oracle_comm" | "strong_no_comm"
    obs_dim: int = to.OBS_DIM_V3
    hidden_dim: int = to.HIDDEN_DIM
    gru_hidden: int = 128
    critic_hidden: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    ent_coef_act: float = 0.01
    ent_coef_comm: float = 0.01
    comm_loss_coef: float = 0.5
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    device: str = "auto"


@dataclass
class TrajectoryBatch:
    """Flat or episodic CTDE-MAPPO rollout batch for both roles (`N_steps, 2, ...`)."""

    obs: np.ndarray  # (T, 2, obs_dim) float32
    critic_states: np.ndarray  # (T, 80) float32
    actions: np.ndarray  # (T, 2) int64
    comm_actions: np.ndarray  # (T, 2) int64
    old_logp_act: np.ndarray  # (T, 2) float32
    old_logp_comm: np.ndarray  # (T, 2) float32
    rewards: np.ndarray  # (T,) float32 (team reward r_team)
    dones: np.ndarray  # (T,) float32 (1.0 at episode end else 0.0)
    episode_stats: list[dict[str, Any]] = field(default_factory=list)
    comm_masks: np.ndarray | None = None  # (T, 2) bits of the legal messages if `old_logp_comm` is that of the masked choice (kernel)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) over team rewards & centralized critic values."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        non_term = 1.0 - float(dones[t])
        next_val = float(values[t + 1]) if (t + 1 < T and non_term > 0.0) else 0.0
        delta = float(rewards[t]) + gamma * next_val * non_term - float(values[t])
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae
    returns = adv + values.astype(np.float32)
    return adv, returns


class CTDEMAPPOTrainer:
    """Centralized-Training Decentralized-Execution MAPPO trainer for SEMA v3.1 teachers."""

    def __init__(self, config: MAPPOConfig | None = None):
        self.cfg = config or MAPPOConfig()
        if self.cfg.mode not in ("oracle_comm", "strong_no_comm"):
            raise ValueError(f"Unknown teacher mode: {self.cfg.mode!r}")
        self.device = select_device(self.cfg.device)
        if self.cfg.mode == "oracle_comm":
            self.actor: nn.Module = OracleCommMLPActor(
                obs_dim=self.cfg.obs_dim,
                hidden_dim=self.cfg.hidden_dim,
            ).to(self.device)
        else:
            self.actor = StrongNoCommGRUActor(
                obs_dim=self.cfg.obs_dim,
                hidden_dim=self.cfg.hidden_dim,
                gru_hidden=self.cfg.gru_hidden,
            ).to(self.device)
        self.critic = CentralizedCritic(
            state_dim=to.CRITIC_STATE_DIM,
            hidden_dim=self.cfg.critic_hidden,
        ).to(self.device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor, eps=1e-5)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic, eps=1e-5)
        self.total_updates = 0
        self.total_steps = 0

    def policy(self, metadata: dict[str, Any] | None = None) -> TeacherPolicy:
        return TeacherPolicy(
            self.actor,
            self.critic,
            mode=self.cfg.mode,
            device=self.device,
            metadata=metadata,
        )

    def _evaluate_actor_batch(
        self,
        obs_t: torch.Tensor,  # (B, 2, obs_dim)
        dones_t: torch.Tensor,  # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_t.shape[0]
        if isinstance(self.actor, OracleCommMLPActor):
            act_l, comm_l, _ = self.actor(obs_t.reshape(B * 2, -1))
            return act_l.reshape(B, 2, -1), comm_l.reshape(B, 2, -1)

        # Sequential GRU unroll respecting episode boundaries (`dones_t`) for strong_no_comm
        act_list: list[torch.Tensor] = []
        comm_list: list[torch.Tensor] = []
        h = self.actor.init_hidden(batch_size=2, device=self.device)
        for t in range(B):
            a_l, c_l, h = self.actor(obs_t[t], h)
            act_list.append(a_l)
            comm_list.append(c_l)
            if float(dones_t[t].item()) > 0.5:
                h = self.actor.init_hidden(batch_size=2, device=self.device)
        return torch.stack(act_list, dim=0), torch.stack(comm_list, dim=0)

    def update(self, batch: TrajectoryBatch) -> dict[str, float]:
        """Run CTDE-MAPPO clipped PPO update on a collected `TrajectoryBatch`."""
        T = int(batch.obs.shape[0])
        if T == 0:
            raise ValueError("Empty TrajectoryBatch")

        self.actor.train()
        self.critic.train()

        obs_t = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        crit_t = torch.as_tensor(batch.critic_states, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(batch.actions, dtype=torch.long, device=self.device)
        comm_t = torch.as_tensor(batch.comm_actions, dtype=torch.long, device=self.device)
        old_lp_a = torch.as_tensor(batch.old_logp_act, dtype=torch.float32, device=self.device)
        old_lp_c = torch.as_tensor(batch.old_logp_comm, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device)
        illegal_t = None if batch.comm_masks is None else torch.as_tensor(~to.comm_mask_to_bool(batch.comm_masks), device=self.device)

        with torch.no_grad():
            old_values = self.critic(crit_t).detach().cpu().numpy()
        adv_np, ret_np = compute_gae(
            batch.rewards,
            old_values,
            batch.dones,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
        )
        adv_std = float(np.std(adv_np))
        if adv_std > 1e-6:
            adv_np = (adv_np - float(np.mean(adv_np))) / (adv_std + 1e-8)

        adv_t = torch.as_tensor(adv_np, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret_np, dtype=torch.float32, device=self.device)
        old_val_t = torch.as_tensor(old_values, dtype=torch.float32, device=self.device)

        is_gru = isinstance(self.actor, StrongNoCommGRUActor)
        mb = T if is_gru else min(T, max(1, int(self.cfg.minibatch_size)))

        metrics = {
            "policy_loss": 0.0,
            "comm_loss": 0.0,
            "value_loss": 0.0,
            "entropy_act": 0.0,
            "entropy_comm": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        n_iters = 0

        for _ in range(self.cfg.ppo_epochs):
            if is_gru:
                # Preserve exact temporal ordering for GRU hidden state unroll
                idx_chunks = [torch.arange(T, device=self.device)]
            else:
                perm = torch.randperm(T, device=self.device)
                idx_chunks = [perm[i : i + mb] for i in range(0, T, mb)]

            for idx in idx_chunks:
                b_obs = obs_t[idx]
                b_crit = crit_t[idx]
                b_act = act_t[idx]
                b_comm = comm_t[idx]
                b_old_lpa = old_lp_a[idx]
                b_old_lpc = old_lp_c[idx]
                b_adv = adv_t[idx].unsqueeze(-1).expand(-1, 2)  # shared team advantage for both roles
                b_ret = ret_t[idx]
                b_old_v = old_val_t[idx]
                b_done = dones_t[idx]

                act_logits, comm_logits = self._evaluate_actor_batch(b_obs, b_done)
                dist_a = torch.distributions.Categorical(logits=act_logits)
                new_lpa = dist_a.log_prob(b_act)
                ent_a = dist_a.entropy().mean()

                ratio_a = torch.exp((new_lpa - b_old_lpa).clamp(-20.0, 20.0))
                surr1_a = ratio_a * b_adv
                surr2_a = torch.clamp(ratio_a, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * b_adv
                loss_act = -torch.min(surr1_a, surr2_a).mean()

                if self.cfg.mode == "oracle_comm":
                    if illegal_t is not None:
                        comm_logits = comm_logits.masked_fill(illegal_t[idx], -1e9)
                    dist_c = torch.distributions.Categorical(logits=comm_logits)
                    new_lpc = dist_c.log_prob(b_comm)
                    ent_c = dist_c.entropy().mean()
                    ratio_c = torch.exp((new_lpc - b_old_lpc).clamp(-20.0, 20.0))
                    surr1_c = ratio_c * b_adv
                    surr2_c = torch.clamp(ratio_c, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * b_adv
                    loss_comm = -torch.min(surr1_c, surr2_c).mean()
                else:
                    loss_comm = torch.tensor(0.0, device=self.device)
                    ent_c = torch.tensor(0.0, device=self.device)

                actor_loss = (
                    loss_act
                    + self.cfg.comm_loss_coef * loss_comm
                    - self.cfg.ent_coef_act * ent_a
                    - (self.cfg.ent_coef_comm * ent_c if self.cfg.mode == "oracle_comm" else 0.0)
                )

                self.opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
                self.opt_actor.step()

                # Centralized Critic update
                v_pred = self.critic(b_crit)
                v_clipped = b_old_v + torch.clamp(v_pred - b_old_v, -self.cfg.value_clip_eps, self.cfg.value_clip_eps)
                v_loss = 0.5 * torch.max((v_pred - b_ret).pow(2), (v_clipped - b_ret).pow(2)).mean()

                self.opt_critic.zero_grad()
                (self.cfg.value_loss_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                self.opt_critic.step()

                with torch.no_grad():
                    approx_kl = float((b_old_lpa - new_lpa).mean().item())
                    clip_frac = float(((ratio_a - 1.0).abs() > self.cfg.clip_eps).float().mean().item())

                metrics["policy_loss"] += float(loss_act.item())
                metrics["comm_loss"] += float(loss_comm.item())
                metrics["value_loss"] += float(v_loss.item())
                metrics["entropy_act"] += float(ent_a.item())
                metrics["entropy_comm"] += float(ent_c.item())
                metrics["approx_kl"] += approx_kl
                metrics["clip_frac"] += clip_frac
                n_iters += 1

        for k in metrics:
            metrics[k] /= max(1, n_iters)
        self.total_updates += 1
        self.total_steps += T
        metrics["total_updates"] = float(self.total_updates)
        metrics["total_steps"] = float(self.total_steps)
        return metrics


# ------------------------------------------------------------------ Rollout Conversion & Collection

def build_trajectory_batch_from_v8(
    level: int,
    decoded_episodes: Sequence[dict[str, Any]],
    *,
    conflict_cfgs: Sequence[cs.ConflictConfig | None] | None = None,
    pbrs_config: dp.DAGPBRSConfig | None = None,
) -> TrajectoryBatch:
    """Convert decoded V8 `__semaBatchRollout` episodes into a CTDE-MAPPO `TrajectoryBatch`
    with exact `DAG-PBRS` team rewards and centralized Critic states."""
    dp.assert_train_level(level)
    pbrs = dp.get_dag_pbrs(level, config=pbrs_config)
    sidecar = pbrs.sidecar
    dev_groups: list[int | None] = [
        int(d["group"]) if d.get("group") is not None else None for d in sidecar.get("devices", ())
    ]

    all_obs: list[np.ndarray] = []
    all_crit: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    all_comm: list[np.ndarray] = []
    all_lpa: list[np.ndarray] = []
    all_lpc: list[np.ndarray] = []
    all_rew: list[np.ndarray] = []
    all_done: list[np.ndarray] = []
    ep_stats: list[dict[str, Any]] = []
    all_mask: list[np.ndarray] = []

    for ei, ep in enumerate(decoded_episodes):
        T = int(ep["steps"])
        if T <= 0:
            continue
        obs = ep["obs"]  # (T, 2, obs_dim)
        states = ep["states"]  # (T, 10)
        actions = ep["actions"].astype(np.int64)
        lpa = ep["logp"].astype(np.float32)
        comm_act = ep.get("commActions", np.zeros((T, 2), dtype=np.uint8)).astype(np.int64)
        lpc = ep.get("commLogp", np.zeros((T, 2), dtype=np.float32)).astype(np.float32)
        if "commMask" in ep:
            all_mask.append(ep["commMask"].astype(np.uint8))
        ccfg = conflict_cfgs[ei] if (conflict_cfgs and ei < len(conflict_cfgs)) else None

        # Index device state-change events by step
        events_by_step: dict[int, list[tuple[int, int]]] = {}
        for ev in ep.get("events") or ():
            st_idx, _fr, d_idx, new_st = int(ev[0]), int(ev[1]), int(ev[2]), int(ev[3])
            events_by_step.setdefault(st_idx, []).append((d_idx, new_st))

        groups_active: set[int] = set()
        if ccfg is not None:
            for g_str, val in ccfg.group_phase_overrides.items():
                if int(val) != 0:
                    groups_active.add(int(g_str))

        spawn = sidecar["spawn"]
        prev_dag = dp.DAGState(
            fb_pos=(float(spawn["fb"][0]), float(spawn["fb"][1])),
            wg_pos=(float(spawn["wg"][0]), float(spawn["wg"][1])),
            groups_on=frozenset(groups_active),
        )
        crit_rows = np.zeros((T, to.CRITIC_STATE_DIM), dtype=np.float32)
        rews = np.zeros(T, dtype=np.float32)
        dones = np.zeros(T, dtype=np.float32)

        for t in range(T):
            for d_idx, new_st in events_by_step.get(t, ()):
                if 0 <= d_idx < len(dev_groups) and dev_groups[d_idx] is not None:
                    g_id = dev_groups[d_idx]
                    if new_st != 0:
                        groups_active.add(g_id)
                    else:
                        groups_active.discard(g_id)

            st_row = states[t]
            next_dag = dp.DAGState.from_rollout_step(
                level,
                st_row,
                groups_on=groups_active,
                groups_open=groups_active,
                prev_cleared=prev_dag.cleared_nodes,
            )
            is_last = t == T - 1
            won = is_last and ep.get("outcome") == "success"
            died = is_last and ep.get("outcome") == "death"
            r_info = pbrs.team_reward(prev_dag, next_dag, won=won, died=died)
            rews[t] = float(r_info["r_team"])
            dones[t] = 1.0 if is_last else 0.0

            mech_synth = {
                "chars": {
                    "fb": {"x": float(st_row[0]), "y": float(st_row[1]), "vx": float(st_row[2]), "vy": float(st_row[3]), "dying": died},
                    "wg": {"x": float(st_row[4]), "y": float(st_row[5]), "vx": float(st_row[6]), "vy": float(st_row[7]), "dying": died},
                },
                "doors": {
                    "door1": {"open": st_row[8] > 0.0, "up": st_row[8] >= 0.99, "prog": float(st_row[8])},
                    "door2": {"open": st_row[9] > 0.0, "up": st_row[9] >= 0.99, "prog": float(st_row[9])},
                },
                "groups": {str(g): 1 for g in groups_active},
                "devices": [],
            }
            crit_rows[t] = to.build_critic_state(
                level,
                mech_synth,
                step=t,
                max_steps=max(T, 300),
                dag_state=next_dag,
                dag_pbrs_obj=pbrs,
                conflict_cfg=ccfg,
            )
            prev_dag = next_dag

        all_obs.append(obs.astype(np.float32))
        all_crit.append(crit_rows)
        all_act.append(actions)
        all_comm.append(comm_act)
        all_lpa.append(lpa)
        all_lpc.append(lpc)
        all_rew.append(rews)
        all_done.append(dones)
        ep_stats.append({
            "level": level,
            "outcome": ep.get("outcome"),
            "steps": T,
            "return": float(np.sum(rews)),
            "messages": len(ep.get("messages") or ()),
        })

    if not all_obs:
        raise ValueError("No non-empty episodes in decoded_episodes")

    return TrajectoryBatch(
        obs=np.concatenate(all_obs, axis=0),
        critic_states=np.concatenate(all_crit, axis=0),
        actions=np.concatenate(all_act, axis=0),
        comm_actions=np.concatenate(all_comm, axis=0),
        old_logp_act=np.concatenate(all_lpa, axis=0),
        old_logp_comm=np.concatenate(all_lpc, axis=0),
        rewards=np.concatenate(all_rew, axis=0),
        dones=np.concatenate(all_done, axis=0),
        episode_stats=ep_stats,
        comm_masks=np.concatenate(all_mask, axis=0) if all_mask else None,
    )


async def collect_v8_rollouts(
    pool: br.RolloutPool,
    trainer: CTDEMAPPOTrainer,
    levels: Sequence[int],
    *,
    episodes_per_page: int = 4,
    max_steps: int = 300,
    mechanism: str = "mech1",
    seed: int = 0,
) -> TrajectoryBatch:
    """Collect a batch of in-page V8 rollouts in the real physics, for either teacher mode."""
    for lv in levels:
        dp.assert_train_level(lv)
    weights = trainer.actor.export_v8_weights()
    n_pages = min(pool.n, len(levels))
    cfgs: list[dict[str, Any]] = []
    page_conflicts: list[list[cs.ConflictConfig]] = []
    for i in range(n_pages):
        lv = int(levels[i])
        if pool.levels[i] != lv:
            await pool.load(i, lv)
        eps_cfg = []
        cc_list = []
        for k in range(episodes_per_page):
            ep_seed = int(seed) * 1009 + i * 37 + k
            cc = cs.build_conflict_scenario(lv, mechanism=mechanism, seed=ep_seed)
            cc_list.append(cc)
            eps_cfg.append({"seed": ep_seed, "conflict": cc.to_js_config()})
        page_conflicts.append(cc_list)
        cfgs.append({
            "episodes": eps_cfg,
            "maxSteps": int(max_steps),
            "obs": True,
            "obsVersion": sv.OBS_VERSION if trainer.cfg.obs_dim == to.OBS_DIM_V3 else 1,
            "comm": trainer.cfg.mode == "oracle_comm",
            **(sv.kernel_config(lv, sv.PROTOCOL) if trainer.cfg.mode == "oracle_comm" else {}),
            "dagNodes": br.serialize_dag_nodes(lv),
        })

    results, _wall = await pool.run(weights, cfgs)
    batches: list[TrajectoryBatch] = []
    for i, res in enumerate(results):
        decoded = [br.decode(ep, obs_dim=trainer.cfg.obs_dim) for ep in res["episodes"]]
        batches.append(
            build_trajectory_batch_from_v8(
                int(levels[i]),
                decoded,
                conflict_cfgs=page_conflicts[i],
            )
        )

    return TrajectoryBatch(
        obs=np.concatenate([b.obs for b in batches], axis=0),
        critic_states=np.concatenate([b.critic_states for b in batches], axis=0),
        actions=np.concatenate([b.actions for b in batches], axis=0),
        comm_actions=np.concatenate([b.comm_actions for b in batches], axis=0),
        old_logp_act=np.concatenate([b.old_logp_act for b in batches], axis=0),
        old_logp_comm=np.concatenate([b.old_logp_comm for b in batches], axis=0),
        rewards=np.concatenate([b.rewards for b in batches], axis=0),
        dones=np.concatenate([b.dones for b in batches], axis=0),
        episode_stats=[s for b in batches for s in b.episode_stats],
        comm_masks=np.concatenate([b.comm_masks for b in batches], axis=0) if all(b.comm_masks is not None for b in batches) else None,
    )


def collect_synthetic_rollout_batch(
    trainer: CTDEMAPPOTrainer,
    level: int,
    *,
    num_episodes: int = 2,
    horizon: int = 20,
    mechanism: str = "mech1",
    seed: int = 0,
) -> TrajectoryBatch:
    """Fast browser-free kinematic rollout batch for unit testing and dry runs."""
    dp.assert_train_level(level)
    pbrs = dp.get_dag_pbrs(level)
    sc = pbrs.sidecar
    rng = np.random.default_rng(seed)
    pol = trainer.policy()

    all_obs, all_crit, all_act, all_comm, all_lpa, all_lpc, all_rew, all_done = (
        [], [], [], [], [], [], [], []
    )
    ep_stats = []

    for e in range(num_episodes):
        cc = cs.build_conflict_scenario(level, mechanism=mechanism, seed=seed + e)
        tq, said = to.TeacherTaskQueue(), {}
        pos = {"fb": [float(sc["spawn"]["fb"][0]), float(sc["spawn"]["fb"][1])],
               "wg": [float(sc["spawn"]["wg"][0]), float(sc["spawn"]["wg"][1])]}
        hidden = {"fb": pol.init_hidden(1), "wg": pol.init_hidden(1)}
        prev_dag = dp.DAGState(fb_pos=tuple(pos["fb"]), wg_pos=tuple(pos["wg"]))

        ep_obs = np.zeros((horizon, 2, trainer.cfg.obs_dim), dtype=np.float32)
        ep_crit = np.zeros((horizon, to.CRITIC_STATE_DIM), dtype=np.float32)
        ep_act = np.zeros((horizon, 2), dtype=np.int64)
        ep_comm = np.zeros((horizon, 2), dtype=np.int64)
        ep_lpa = np.zeros((horizon, 2), dtype=np.float32)
        ep_lpc = np.zeros((horizon, 2), dtype=np.float32)
        ep_rew = np.zeros(horizon, dtype=np.float32)
        ep_done = np.zeros(horizon, dtype=np.float32)

        for t in range(horizon):
            tq.deliver(t)
            mech = {
                "chars": {
                    r: {"x": pos[r][0], "y": pos[r][1], "vx": 0.0, "vy": 0.0, "grounded": True}
                    for r in ("fb", "wg")
                },
                "doors": {
                    "door1": {"open": False, "up": False, "prog": 0.0, "x": sc["exits"]["fb"][0], "y": sc["exits"]["fb"][1]},
                    "door2": {"open": False, "up": False, "prog": 0.0, "x": sc["exits"]["wg"][0], "y": sc["exits"]["wg"][1]},
                },
                "groups": {},
                "devices": [],
            }
            for ri, role in enumerate(("fb", "wg")):
                o = to.build_actor_obs(
                    level,
                    role,
                    mech,
                    step=t,
                    max_steps=horizon,
                    task_queue=tq,
                    conflict_cfg=cc,
                    comm_enabled=(trainer.cfg.mode == "oracle_comm"),
                    dag_pbrs_obj=pbrs,
                    version=3 if trainer.cfg.obs_dim == to.OBS_DIM_V3 else 1,
                )
                ep_obs[t, ri] = o
                may, about = to.compute_strict_v3_comm_mask(level, role, mech, step=t, task_queue=tq, conflict_cfg=cc, cooldown_sent=said)
                dec = pol.act(o, greedy=False, hidden=hidden[role], rng=rng)
                hidden[role] = dec.hidden
                ep_act[t, ri] = dec.action_id
                ep_comm[t, ri] = dec.comm_id
                ep_lpa[t, ri] = dec.logp_action
                ep_lpc[t, ri] = dec.logp_comm
                # Illegal choices are not sent, as commActions in the kernel; the choice itself stays unmasked, like the update.
                if trainer.cfg.mode == "oracle_comm" and dec.comm_id > 0 and may >> dec.comm_id & 1:
                    ask = about.get({1: "need", 2: "hold", sv.REPORT: "report"}.get(dec.comm_id)) or {}
                    if "cooldown_key" in ask:
                        said[ask["cooldown_key"]] = t
                    tq.send_primitive(role, dec.comm_id, t, **{k: v for k, v in ask.items() if k != "cooldown_key"})
                if not cc.is_role_frozen(role, t):
                    dx = -24.0 if dec.action_id in (1, 3, 6, 8) else (24.0 if dec.action_id in (2, 4, 7, 9) else 0.0)
                    pos[role][0] = max(32.0, min(1216.0, pos[role][0] + dx))

            next_dag = dp.DAGState(
                fb_pos=(pos["fb"][0], pos["fb"][1]),
                wg_pos=(pos["wg"][0], pos["wg"][1]),
                cleared_nodes=prev_dag.cleared_nodes,
                active_requests=tq.active_help_requests(),
            )
            ep_crit[t] = to.build_critic_state(
                level, mech, step=t, max_steps=horizon, dag_state=next_dag, dag_pbrs_obj=pbrs, task_queue=tq, conflict_cfg=cc
            )
            ep_rew[t] = float(pbrs.team_reward(prev_dag, next_dag)["r_team"])
            ep_done[t] = 1.0 if t == horizon - 1 else 0.0
            prev_dag = next_dag

        all_obs.append(ep_obs)
        all_crit.append(ep_crit)
        all_act.append(ep_act)
        all_comm.append(ep_comm)
        all_lpa.append(ep_lpa)
        all_lpc.append(ep_lpc)
        all_rew.append(ep_rew)
        all_done.append(ep_done)
        ep_stats.append({"level": level, "outcome": "timeout", "steps": horizon, "return": float(np.sum(ep_rew))})

    return TrajectoryBatch(
        obs=np.concatenate(all_obs, axis=0),
        critic_states=np.concatenate(all_crit, axis=0),
        actions=np.concatenate(all_act, axis=0),
        comm_actions=np.concatenate(all_comm, axis=0),
        old_logp_act=np.concatenate(all_lpa, axis=0),
        old_logp_comm=np.concatenate(all_lpc, axis=0),
        rewards=np.concatenate(all_rew, axis=0),
        dones=np.concatenate(all_done, axis=0),
        episode_stats=ep_stats,
    )


# ------------------------------------------------------------------ CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("oracle_comm", "strong_no_comm"), default="oracle_comm")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 5])
    ap.add_argument("--updates", type=int, default=5)
    ap.add_argument("--episodes-per-page", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--mechanism", choices=cs.MECHANISMS, default="mech1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None, help="Output checkpoint path (.pt)")
    ap.add_argument("--dry-run", action="store_true", help="Run fast synthetic dry run without Chromium")
    args = ap.parse_args(argv)

    for lv in args.levels:
        dp.assert_train_level(lv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = MAPPOConfig(mode=args.mode, device=args.device)
    trainer = CTDEMAPPOTrainer(cfg)

    history: list[dict[str, float]] = []
    if args.dry_run:
        for u in range(args.updates):
            lv = args.levels[u % len(args.levels)]
            batch = collect_synthetic_rollout_batch(
                trainer,
                lv,
                num_episodes=max(2, args.episodes_per_page),
                horizon=min(30, args.max_steps),
                mechanism=args.mechanism,
                seed=args.seed + u * 17,
            )
            stats = trainer.update(batch)
            history.append(stats)
    else:
        async def _run_live() -> None:
            async with br.RolloutPool(pages=min(16, len(args.levels))) as pool:
                for u in range(args.updates):
                    batch = await collect_v8_rollouts(
                        pool,
                        trainer,
                        args.levels,
                        episodes_per_page=args.episodes_per_page,
                        max_steps=args.max_steps,
                        mechanism=args.mechanism,
                        seed=args.seed + u * 101,
                    )
                    stats = trainer.update(batch)
                    history.append(stats)

        asyncio.run(_run_live())

    if args.save is not None:
        trainer.policy(metadata={"levels": list(args.levels), "mechanism": args.mechanism}).save_checkpoint(args.save)

    print(json.dumps({"mode": args.mode, "device": str(trainer.device), "updates": len(history), "last": history[-1] if history else {}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
