"""GRPO loss, dual-bucket advantage, rollout-trace bridge, and RL-A / RL-B update loop for SEMA
(Q20, Q39, Q45, Q55-Q58).

CLI dry-run on recorded `eval_sema.py --trace basic|frames` episodes (no GPU needed):
    python3 tools/rl_grpo.py --episodes results/eval/<run>/items/L05_*/episodes/L05_*.json --stage rl_b

Design goals (coupling SFT -> RL-A -> RL-B):
  1. Action-grammar consistency (Q39): policy, old, and reference log-probs all share `masked_token_logprobs`,
     applying the exact same `mask_ids` layout as `tools/train_sft.py` so ratios and KLs are valid under W/A/D mask.
  2. Dual-bucket credit assignment:
       - Action bucket (`<|action_start|>..<|action_end|>`, non-deterministic grammar slots only):
         receives `A_task` ONLY, anchored by `beta_action` KL. Never polluted by message-length penalties.
       - Think/Msg bucket (post-`<think>` sampled tokens through `</think>` / pre-action, message gate + `<msg>` tokens):
         receives `A_task + A_eff` (`A_eff == 0` in RL-A), anchored by `beta_think` KL (weak/zero in RL-B so KL
         does not pull compressed messages back to verbose SFT templates).
     The two buckets are normalized independently (`L = L_action + lambda_msg * L_think`) so ~60 `<msg>` tokens
     are not drowned out 200:1 by ~12,000 action tokens in an episode.
  3. Lexicographic efficiency gating in RL-B (Q45, Q58):
       - `A_eff` is computed ONLY among episodes in the group that reach the top `R_task` tier AND meet
         `min_eff_r_task` (failing / lower-milestone episodes get `A_eff = 0`, preventing silence collapse).
       - Invalid headers (`bad_headers`) and premature/unfounded DONE (`false_dones`) penalize efficiency score.
       - `A_eff` is bounded by `eps_eff` (default 0.5 = half the 1.0 milestone step), staying subordinate to `A_task`.
  4. Micro-batch / gradient-accumulation exactness:
       - One episode has 300-600 VLM steps, so backward runs step-by-step. `plan_episode_scales()` precomputes exact
         per-step bucket denominators so summing `step_grpo_loss(...).backward()` over all steps of a group matches
         hierarchical episode-first group averaging (Q20) identically.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import conflict_scenarios as cs  # noqa: E402
import sema_format as sf  # noqa: E402
import sidecar_events as se  # noqa: E402

THINK_INNER_RE = re.compile(r"<think>(.*?)</think>", re.S)
EXIT_Y_OFFSET_PX = 36.0     # gameAPI exit target sits 36px below sidecar Tiled exit coordinate
GOAL_DIST_KEYS = (("fb", "fireboy_distance_to_goal"), ("wg", "watergirl_distance_to_goal"))


# ------------------------------------------------------------------ config & records

@dataclass
class GRPOConfig:
    stage: str = "rl_a"                 # "rl_a" (task milestones only) | "rl_b" (task + lexicographic msg efficiency)
    clip_low: float = 0.2
    clip_high: float = 0.2
    beta_action: float = 0.02           # KL penalty on action tokens (RL-B typically raises e.g. 0.04 vs ref=RL-A)
    beta_think: float = 0.02            # KL penalty on think/msg tokens (RL-B typically lowers e.g. 0.0-0.005)
    lambda_msg: float = 1.0             # weight of think/msg bucket loss relative to action bucket loss
    norm_task_std: bool = True          # divide (R_task - mean) by group std (False -> Dr.GRPO centered advantage)
    adv_eps: float = 1e-6

    # RL-B communication token efficiency (Q45, Q58)
    eps_eff: float = 0.5                # max magnitude of efficiency advantage (half of 1.0 milestone step)
    t_max: int = 320                    # episode comm-token normalization budget (~10 msgs x 32 tokens)
    min_eff_r_task: float = 1.0         # never award efficiency bonus below this R_task (prevents 0-score silence)
    eff_tier_tol: float = 1e-6          # episodes within `max(R_task) - tol` share the top task tier
    eff_require_success: bool = False   # if True, only full successes compete on token efficiency
    bad_header_penalty: float = 0.25    # subtracted from normalized eff_score per unparseable header
    false_done_penalty: float = 0.25    # subtracted from normalized eff_score per unfounded DONE
    silent_think_weight: float = 0.15   # relative weight of silent-step think gate vs msg-step think tokens (0..1)
    death_discount: float = 1.0         # Q56: keep earned milestones on death (1.0); lower (<1.0) if death rate rises
    temperature: float = 1.0            # sampling temperature used during rollout (must match behavior policy)
    count_open_exits: bool = False      # also credit individual arrivals verified by the game's door sensors
    task_std_floor: float = 0.0         # lower bound in reward units for the GRPO normalization denominator

    def __post_init__(self) -> None:
        if self.stage not in ("rl_a", "rl_b", "ctde_ccg"):
            raise ValueError(f"stage must be 'rl_a', 'rl_b', or 'ctde_ccg', got {self.stage!r}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0 for GRPO log-prob evaluation, got {self.temperature!r}")
        if not math.isfinite(self.task_std_floor) or self.task_std_floor < 0:
            raise ValueError("task_std_floor must be finite and non-negative")


@dataclass
class EpisodeOutcome:
    """Summary of one rollout episode (both roles combined) for group advantage calculation."""
    episode_id: str
    level: int
    r_task: float                       # from compute_r_task()
    success: bool
    died: bool = False
    comm_tokens: int = 0                # total <msg> communication tokens actually sent by both roles
    n_messages: int = 0                 # total <msg> tags emitted
    bad_headers: int = 0                # headers that failed sema_format.parse_header
    false_dones: int = 0                # DONE sent before sidecar confirmed a mechanism event / unknown task id
    n_action_tokens: int = 0            # sum of active (non-deterministic) action tokens across all steps of both roles
    n_think_tokens_weighted: float = 0.0  # sum of weighted think/msg tokens across all steps
    cot_tokens: int = 0                 # total non-<msg> reasoning (spatial CoT) tokens inside <think>


@dataclass
class EpisodeAdvantage:
    episode_id: str
    a_task: float
    a_eff: float
    eff_eligible: bool
    eff_score: float


@dataclass
class StepRecord:
    """One un-tokenized policy decision step reconstructed from an `eval_sema.py --trace frames` rollout."""
    episode_id: str
    level: int
    role: str
    t: int
    history: list[dict]                 # [{"image": Path | (global, ego), "extra", "action", "msg", "cot"}]
    current_image: Any                  # Path, or (global, ego) paths of a dual-view rollout
    current_extra: str
    target_text: str                    # assistant completion (may include prefilled "<think>" / finish_text suffix)
    has_msg: bool
    comm_prompt: bool = True
    hist_actions: bool = True           # past turns with their action; False for checkpoints from before v3.1
    prompt_style: str = "v3"            # "compact" for Step 1/2/2d checkpoints
    token_ids: list[int] | None = None  # exact rollout-sampled token IDs after prefilled "<think>"
    msg: str | None = None              # actual <msg> payload sent on this step (None if silent or comm="none")
    equal_compute: bool = False         # system prompt variants of eval_sema.resolve_condition
    prompt_evolved: bool = False


@dataclass
class TokenizedStep:
    """One model-ready rollout step aligned with `train_sft.model_forward` and `step_grpo_loss`."""
    episode_id: str
    role: str
    t: int
    item: dict                          # model inputs (input_ids, attention_mask, pixel_values, image_grid_thw, ...)
    target_ids: Any                     # (n_t,) LongTensor
    mask_ids: Any                       # (n_t, W) LongTensor (-1 padded)
    action_start_idx: int               # token offset of `<|action_start|>` inside target_ids
    has_msg: bool
    comm_tokens: int                    # <msg> communication token count actually sent (0 when no <msg> sent)
    n_action_tokens: int                # active non-deterministic action token count
    n_think_tokens_weighted: float      # weighted think/msg token count for this step
    cot_tokens: int = 0                 # non-<msg> spatial CoT token count inside <think> (tracked separately)


# ------------------------------------------------------------------ milestone reward R_task (Q55, Q56)

def compute_r_task(sidecar: dict, first_hit: dict[str, int | None], success: bool,
                   died: bool = False, death_discount: float = 1.0) -> tuple[float, dict]:
    """One-shot milestone reward R_task (Q55):
      +1 for every sidecar event with `milestone == True` achieved at least once (coop devices + each exit),
      +B (total count of milestone events in the sidecar) when both characters reach their exits (`success`),
      optionally scaled by `death_discount` if `died` and not `success` (Q56).
    """
    milestones = [e["id"] for e in sidecar.get("events") or [] if e.get("milestone")]
    hits = [eid for eid in milestones if first_hit.get(eid) is not None]
    b_bonus = float(len(milestones)) if success else 0.0
    raw = float(len(hits)) + b_bonus
    reward = raw * float(death_discount) if (died and not success) else raw
    return reward, {"milestones_hit": len(hits), "milestones_total": len(milestones),
                    "completion_bonus": b_bonus, "raw": raw, "reward": reward}


# ------------------------------------------------------------------ eval_sema trace -> milestones, validity, StepRecords

def _state_from_trace_step(step_entry: dict | None, exits: dict | None) -> dict | None:
    """Build a minimal `getState()`-shaped dict for `sidecar_events.first_steps`.

    Prefers the exact gameAPI `fireboy_distance_to_goal` / `watergirl_distance_to_goal` fields preserved in
    eval_sema traces. Falls back to `(ex_x, ex_y + EXIT_Y_OFFSET_PX)` distance from `pos` only for legacy traces
    that lack those fields (never zeroing a 36px radius around the unshifted sidecar exit).
    """
    if not isinstance(step_entry, dict):
        return None
    gs: dict[str, Any] = {}
    nested_gs = ((step_entry.get("state") or {}).get("game_state")) or {}
    pos = step_entry.get("pos") or {}
    for role, key in GOAL_DIST_KEYS:
        val = step_entry.get(key)
        if val is None:
            val = nested_gs.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            gs[key] = float(val)
            continue
        if exits:
            p = pos.get(role)
            ex = exits.get(role)
            if p and ex and p.get("x") is not None and p.get("y") is not None:
                gs[key] = math.hypot(float(p["x"]) - float(ex[0]), float(p["y"]) - (float(ex[1]) + EXIT_Y_OFFSET_PX))
    return {"game_state": gs} if gs else None


def _at_open_exit(step: dict, role: str) -> bool:
    """Door 1 responds exclusively to fb and door 2 to wg. The game finishes when both are up.

    A matching character can hold a fully raised door while its center is still ~39 px from the
    gameAPI target. Require both ongoing contact and full lift to exclude fly-bys and closing doors.
    """
    doors = (step.get("mech") or {}).get("doors") or {}
    door = doors.get({"fb": "door1", "wg": "door2"}[role]) or {}
    pos = (step.get("pos") or {}).get(role) or {}
    return (door.get("open") is True and door.get("up") is True and pos.get("alive") is True
            and not (step.get("dying") or {}).get(role))


def extract_episode_milestones(ep: dict, sidecar: dict, *, count_open_exits: bool = False) -> dict[str, int | None]:
    """Extract `{event_id: first_step | None}` from an `eval_sema.py` episode dict.

    Reuses `sidecar_events.first_steps` on `steps_log` + `final` mechanism/distance snapshots, prefers exact
    gameAPI `distance_to_goal` fields when present (even if `mech` is absent on a step), merges with
    `ep["skills"]["switch_events"]`, and marks both exit milestones on `outcome == "success"`.
    """
    exits = sidecar.get("exits")
    seq: list[dict] = []
    for s in ep.get("steps_log") or []:
        seq.append({"mechanisms": s.get("mech"), "state": _state_from_trace_step(s, exits)})
    fin = ep.get("final")
    if isinstance(fin, dict) and (fin.get("mech") or fin.get("pos")
                                  or fin.get("fireboy_distance_to_goal") is not None
                                  or fin.get("watergirl_distance_to_goal") is not None):
        seq.append({"mechanisms": fin.get("mech"), "state": _state_from_trace_step(fin, exits)})

    hits = se.first_steps(sidecar, seq)
    if count_open_exits:
        snapshots = list(ep.get("steps_log") or [])
        if isinstance(fin, dict):
            snapshots.append(fin)
        for event in sidecar.get("events") or []:
            if event.get("kind") != "exit" or event.get("who") not in sf.ROLES:
                continue
            prior = hits[event["id"]]
            for index, step in enumerate(snapshots):
                if prior is not None and index >= prior:
                    break
                if _at_open_exit(step, event["who"]):
                    hits[event["id"]] = index
                    break

    # Merge any pre-computed switch_events from skill_metrics (covers traces where mech was not stored per step)
    for sw in ((ep.get("skills") or {}).get("switch_events") or []):
        eid, step = sw.get("id"), sw.get("step")
        if eid in hits and hits[eid] is None and step is not None:
            hits[eid] = int(step)

    if ep.get("outcome") == "success":
        end_t = int(ep.get("steps") or len(seq))
        for e in sidecar.get("events") or []:
            if e.get("kind") == "exit" and hits.get(e["id"]) is None:
                hits[e["id"]] = end_t
    return hits


def count_comm_validity(ep: dict) -> tuple[int, int]:
    """Return `(bad_headers, false_dones)` for an `eval_sema.py` episode (aligned with `tools/behavior_metrics.py`).

    - `bad_headers`: messages failing `sema_format.parse_header` (or logged as `bad_header` in `queue_log`).
    - `false_dones`: `DONE` entries in `queue_log` that either reference an unknown task (`done_unknown`) or
      have no mechanism switch event between task enqueue (`t_enq - 1`) and `DONE` (`t_done`).
    """
    qlog = ep.get("queue_log") or []
    bad_q = sum(1 for e in qlog if e.get("event") == "bad_header")
    bad_s = 0
    for s in ep.get("steps_log") or []:
        for r in sf.ROLES:
            m = (s.get(r) or {}).get("msg")
            if m and sf.parse_header(m) is None:
                bad_s += 1
    bad_headers = max(bad_q, bad_s)

    sw_steps = sorted(
        int(e["step"]) for e in ((ep.get("skills") or {}).get("switch_events") or [])
        if e.get("step") is not None
    )
    enq = {e["n"]: int(e["t"]) for e in qlog if e.get("event") == "enqueued" and "n" in e}
    dones = [e for e in qlog if e.get("event") in ("done", "done_unknown")]
    supported = 0
    for e in dones:
        if e.get("event") == "done_unknown":
            continue
        t0 = enq.get(e.get("n"))
        if t0 is not None and any(t0 - 1 <= k <= int(e["t"]) for k in sw_steps):
            supported += 1
    false_dones = max(0, len(dones) - supported)
    return bad_headers, false_dones


def think_body_text(target_text: str) -> str:
    """Text inside `<think>...</think>`, stripped of surrounding whitespace (empty string for silent steps)."""
    m = THINK_INNER_RE.search(target_text or "")
    return m.group(1).strip() if m else ""


def msg_body_text(target_text: str) -> str:
    """Actually-sent `<msg>...</msg>` payload inside reasoning (empty string when no message is emitted)."""
    return sf.extract_msg(target_text or "") or ""


def cot_body_text(target_text: str) -> str:
    """Non-`<msg>` reasoning (spatial CoT) inside `<think>...</think>`, stripped of whitespace."""
    body = think_body_text(target_text)
    if not body:
        return ""
    return sf.MSG_RE.sub("", body).strip()


def count_text_tokens(text: str, tokenizer=None) -> int:
    """Token count for a plain text string (0 for empty/whitespace-only text)."""
    s = (text or "").strip()
    if not s:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(s, add_special_tokens=False))
    return max(1, (len(s) + 3) // 4)


def count_comm_tokens(target_text: str, tokenizer=None) -> int:
    """Token count of the `<msg>` communication payload ONLY (Q45).

    Excludes spatial CoT / private reasoning inside `<think>` so silent CoT steps count 0 toward the RL-B
    communication budget (`t_max`).
    """
    return count_text_tokens(msg_body_text(target_text), tokenizer)


def count_cot_tokens(target_text: str, tokenizer=None) -> int:
    """Token count of non-`<msg>` reasoning (spatial CoT) inside `<think>...</think>`."""
    return count_text_tokens(cot_body_text(target_text), tokenizer)


def _normalize_target_text(raw_text: str) -> str:
    t = raw_text or ""
    if not t.startswith("<think>"):
        t = "<think>" + t
    return t


def _is_replayed_role(step_entry: dict, role: str) -> bool:
    rep = step_entry.get("replay")
    if rep is True:
        return True
    if isinstance(rep, (list, tuple, set)):
        return role in rep
    return False


def build_rollout_steps(
    ep: dict,
    frames_dir: Path,
    episode_id: str | None = None,
    hist_actions: bool = True,
    comm_prompt: bool | None = None,
    max_history: int = 1,
    require_frames: bool = True,
    prompt_style: str = "v3",
) -> list[StepRecord]:
    """Reconstruct per-step policy decision records from an `eval_sema.py --trace frames` episode.

    Skips prefix-replayed steps (`--prefix`) and steps where the policy request failed (`err`).
    Each StepRecord carries lightweight image paths (loaded lazily during tokenization).
    """
    eid = episode_id or str(ep.get("episode") or f"L{int(ep['level']):02d}")
    level = int(ep["level"])
    use_comm = sf.comm_enabled(ep.get("comm", "msg")) if comm_prompt is None else sf.comm_enabled(comm_prompt)
    # eval_sema.run_episode: "dual" saves two pictures per role, and every mode but "legacy" keeps the CoT of past turns.
    dual = ep.get("vision_mode") == "dual"
    keep_cot = ep.get("vision_mode", "legacy") != "legacy"
    condition = ep.get("condition")
    log = ep.get("steps_log") or []
    out: list[StepRecord] = []

    for role in sf.ROLES:
        hist: list[dict] = []

        def need(image: Any) -> None:
            for f in image if isinstance(image, tuple) else (image,):
                if require_frames and not f.exists():
                    raise FileNotFoundError(f"missing traced frame {f} (run eval_sema with --trace frames)")

        for s in log:
            t = int(s["t"])
            rr = s.get(role) or {}
            files = [frames_dir / f"{t:04d}_{role}{s}.jpg" for s in (("_global", "_ego") if dual else ("",))]
            img_path = tuple(files) if dual else files[0]
            extra = rr.get("extra", "")
            action = rr.get("action") or ""
            msg = rr.get("msg")
            raw_text = rr.get("text")
            raw_tok_ids = rr.get("token_ids")

            # "partner": this role was played by another checkpoint (Other-Play); its tokens are not the learner's.
            if not _is_replayed_role(s, role) and s.get("partner") != role and not rr.get("err") and (raw_text or raw_tok_ids):
                for image in (*[h["image"] for h in (hist[-max_history:] if max_history > 0 else [])], img_path):
                    need(image)
                out.append(StepRecord(
                    episode_id=eid,
                    level=level,
                    role=role,
                    t=t,
                    history=[dict(h) for h in hist[-max_history:]] if max_history > 0 else [],
                    current_image=img_path,
                    current_extra=extra,
                    target_text=_normalize_target_text(raw_text) if raw_text else "",
                    has_msg=bool(msg),
                    comm_prompt=use_comm,
                    hist_actions=hist_actions,
                    prompt_style=prompt_style,
                    token_ids=[int(i) for i in raw_tok_ids] if raw_tok_ids is not None else None,
                    msg=msg,
                    equal_compute=condition == "equal_compute_no_comm",
                    prompt_evolved=condition == "prompt_evolved",
                ))
            hist.append({"image": img_path, "extra": extra, "action": action, "msg": msg,
                         "cot": sf.extract_cot(raw_text or "") if keep_cot else None})
    return out


def _load_pil_image(path: Path, height: int):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if height and im.height != height:
        im = im.resize((max(1, round(im.width * height / im.height)), height), Image.BILINEAR)
    return im


def step_to_prompt_chat(
    step: StepRecord,
    image_height: int = sf.IMAGE_HEIGHT,
    image_loader: Callable[[Path, int], Any] | None = None,
    prefill: str = "<think>",
) -> list[dict]:
    """Render a StepRecord into prompt chat messages matching rollout (`continue_final_message=True`)."""
    load_fn = image_loader or _load_pil_image

    def load(image: Any) -> Any:
        # The two views of a dual turn have fixed sizes (448x320 and 256x256) and are shown as saved.
        return [load_fn(p, 0) for p in image] if isinstance(image, (tuple, list)) else load_fn(image, image_height)

    msgs: list[dict] = [{"role": "system", "content": sf.system_prompt(
        step.role, step.level, step.comm_prompt, style=step.prompt_style, equal_compute=step.equal_compute,
        prompt_evolved=step.prompt_evolved)}]
    for h in step.history:
        msgs.append({"role": "user", "content": sf.user_content(load(h["image"]), h["extra"])})
        msgs.append({"role": "assistant", "content": sf.history_text(h["action"], h["msg"], step.hist_actions, cot=h.get("cot"))})
    msgs.append({"role": "user", "content": sf.user_content(load(step.current_image), step.current_extra)})
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
    return msgs


def step_to_chat(step: StepRecord, image_height: int = sf.IMAGE_HEIGHT,
                 image_loader: Callable[[Path, int], Any] | None = None) -> list[dict]:
    """Render a StepRecord into HF processor chat messages (identical layout to `train_sft.chat`)."""
    return step_to_prompt_chat(step, image_height=image_height, image_loader=image_loader, prefill=step.target_text)


def _tokenizer_eos_ids(tok) -> list[int]:
    ids: list[int] = []
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if tid is not None and int(tid) not in ids:
            ids.append(int(tid))
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id not in ids:
        ids.append(eos_id)
    elif isinstance(eos_id, (list, tuple)):
        for x in eos_id:
            if x is not None and int(x) not in ids:
                ids.append(int(x))
    return ids


def _label_ccg10_tokens(gen_ids: list[int], gate, think_end_id: int) -> tuple[int, list[list[int] | None]]:
    """`(action_start_idx, allowed)` of an answer sampled under `ccg10.CCG10ActionGate`: free text up to the first
    `</think>`, after it the tokens the gate allowed. Raises ValueError on a token the gate would not have allowed."""
    n = len(gen_ids)
    if think_end_id not in gen_ids:
        return n, [None] * n
    start = gen_ids.index(think_end_id) + 1
    allowed: list[list[int] | None] = [None] * start
    for j in range(start, n):
        cand = list(gate.allowed(gen_ids[start:j]))
        if gen_ids[j] not in cand:
            raise ValueError(f"token {gen_ids[j]} at {j} is not a CCG-10 continuation")
        allowed.append(cand)
    sep = gate.separator != "none" and start < n and gen_ids[start] == gate.sep_id
    return start + int(sep), allowed


def _label_sampled_tokens(
    gen_ids: list[int],
    tok,
    grammar,
    eos_ids: list[int],
) -> tuple[int, list[list[int] | None], str]:
    """Compute `(action_start_idx, allowed, gen_text)` directly over the exact rollout-sampled `gen_ids`.

    Mirrors `action_grammar.make_logits_processor` at every sampled token position `j`:
      - while `constrained_tail(decode(gen_ids[:j]))` is None: unconstrained (`allowed[j] = None`).
      - once `</think>` has been generated: constrained by `grammar.allowed(tail)` (or `eos_ids` if complete);
        raises `ValueError` if `gen_ids[j]` is not in `cand`.
    Does not require `<|action_end|>` to be present so truncated rollouts still train strictly on their sampled
    tokens and never on suffixes appended by `eval_sema.finish_text`.
    """
    from action_grammar import ACTION_START, THINK_END, constrained_tail

    n_t = len(gen_ids)
    pref_texts = [tok.decode(gen_ids[:j], skip_special_tokens=False) for j in range(n_t + 1)]
    gen_text = pref_texts[-1]
    pref = [len(s) for s in pref_texts]

    te = gen_text.rfind(THINK_END)
    a_char = gen_text.find(ACTION_START, te + len(THINK_END)) if te >= 0 else -1
    if a_char >= 0:
        action_start_idx = next(j for j in range(n_t) if pref[j + 1] > a_char)
    else:
        action_start_idx = n_t

    allowed: list[list[int] | None] = [None] * n_t
    if grammar is not None:
        for j in range(n_t):
            tail = constrained_tail(pref_texts[j])
            if tail is None:
                continue
            cand = list(eos_ids) if grammar.complete(tail) else grammar.allowed(tail)
            if not cand:
                cand = list(eos_ids)
            if gen_ids[j] not in cand:
                raise ValueError(
                    f"sampled token {tok.decode([gen_ids[j]], skip_special_tokens=False)!r} "
                    f"(id={gen_ids[j]}) not allowed after {tail!r}"
                )
            allowed[j] = cand
    return action_start_idx, allowed, gen_text


def encode_prompt(step: StepRecord, processor, image_height: int = sf.IMAGE_HEIGHT,
                  image_loader: Callable[[Any, int], Any] | None = None) -> dict[str, Any]:
    """Model inputs up to and including the prefilled `<think>`: what the policy is sampled from and trained on."""
    msgs = step_to_prompt_chat(step, image_height=image_height, image_loader=image_loader, prefill="<think>")
    return processor.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                         add_generation_prompt=False, continue_final_message=True)


def comm_token_indices(gen_ids: Sequence[int], tok) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """`(gate, message)` positions in a sampled answer (the text after the prefilled `<think>`).

    The gate is the one token that decides between speaking and not: the first token of `<msg>`, or `</think>` when there
    is no message. Both stand in the same place, after the CoT. The message is everything between the tags and the start
    of the closing tag, whose choice ends the message; if there are several, the last one, which is the one that is sent.
    An answer that was cut off before it did either has no gate.
    """
    pref = [len(tok.decode(list(gen_ids[:j]), skip_special_tokens=False)) for j in range(len(gen_ids) + 1)]
    text = tok.decode(list(gen_ids), skip_special_tokens=False)
    end = text.find("</think>")
    spans = [m.span() for m in sf.MSG_RE.finditer(text[:end] if end >= 0 else text)]

    def at(c: int) -> int:
        return next(j for j in range(len(gen_ids)) if pref[j + 1] > c)

    if not spans:
        return ((at(end),) if end >= 0 else ()), ()
    gate = at(spans[0][0])
    first, last = at(spans[-1][0] + len("<msg>")), at(spans[-1][1] - len("</msg>"))
    return (gate,), tuple(j for j in range(first, last + 1) if j != gate)


def tokenize_rollout_step(
    step: StepRecord,
    processor,
    labeller,
    cfg: GRPOConfig,
    image_height: int = sf.IMAGE_HEIGHT,
    image_loader: Callable[[Path, int], Any] | None = None,
) -> TokenizedStep | None:
    """Build a model-ready `TokenizedStep` restricted strictly to rollout-sampled tokens.

    Primary path (`step.token_ids` present, from `LocalModelPolicy`):
      - Applies the rollout prefill prompt (`assistant: "<think>"`, `continue_final_message=True`).
      - Appends the exact sampled `step.token_ids` directly (no re-tokenization, no prefilled `<think>`,
        no template-appended `<|im_end|>` / newline, and no `finish_text`-appended suffix).
      - Computes grammar masks directly against `action_grammar.constrained_tail` on the sampled prefix.

    Fallback path (`step.token_ids is None`, e.g. legacy offline eval traces):
      - Renders via `apply_chat_template` + `labeller`, and when a tokenizer is available, strips the
        prefilled `<think>` prefix and post-`<|action_end|>` template suffix (`<|im_end|>`, newline).

    Returns `None` if the completion is empty or violates the action grammar.
    """
    import torch

    tok = getattr(processor, "tokenizer", None) or getattr(labeller, "tok", None)

    if step.token_ids is not None and tok is not None:
        gen_ids = [int(i) for i in step.token_ids]
        if not gen_ids:
            return None
        enc = encode_prompt(step, processor, image_height=image_height, image_loader=image_loader)
        prompt_len = int(enc["input_ids"].shape[1])
        grammar = getattr(labeller, "grammar", None)
        gate = getattr(labeller, "ccg10_gate", None)
        try:
            if gate is not None:
                action_start_idx, cand = _label_ccg10_tokens(gen_ids, gate, labeller.think_end_id)
                gen_text = tok.decode(gen_ids, skip_special_tokens=False)
            else:
                action_start_idx, cand, gen_text = _label_sampled_tokens(gen_ids, tok, grammar, _tokenizer_eos_ids(tok))
        except ValueError:
            return None

        n_t = len(gen_ids)
        gen_t = torch.tensor([gen_ids], dtype=enc["input_ids"].dtype)
        item: dict[str, Any] = {}
        for k, v in enc.items():
            if k == "input_ids":
                item[k] = torch.cat([v, gen_t], dim=1)
            elif k == "attention_mask":
                item[k] = torch.cat([v, torch.ones((v.shape[0], n_t), dtype=v.dtype)], dim=1)
            elif isinstance(v, torch.Tensor) and v.shape == enc["input_ids"].shape:   # not pixel_values (patches, 1536)
                item[k] = torch.cat([v, torch.zeros((v.shape[0], n_t), dtype=v.dtype)], dim=1)
            else:
                item[k] = v

        target_ids = torch.tensor(gen_ids, dtype=torch.long)
        comm_text = "<think>" + gen_text
    else:
        msgs = step_to_chat(step, image_height=image_height, image_loader=image_loader)
        enc = processor.apply_chat_template(
            msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False
        )
        ids = enc["input_ids"][0].tolist()
        try:
            # Distinct sentinel weights (1.0 vs 2.0) recover `action_start_idx` directly from `train_sft.Labeller`
            lab = labeller(ids, step.target_text, w_msg=1.0, w_action=2.0)
        except ValueError:
            return None

        t0 = int(lab["t0"])
        weights = list(lab["weights"])
        cand = list(lab["allowed"])
        tgt = ids[t0:]

        s0, s1 = 0, len(tgt)
        if tok is not None and tgt:
            pref = [len(tok.decode(tgt[:j], skip_special_tokens=False)) for j in range(len(tgt) + 1)]
            full_t = tok.decode(tgt, skip_special_tokens=False)
            if full_t.startswith("<think>"):
                k0 = next((j for j in range(len(tgt) + 1) if pref[j] >= len("<think>")), 0)
                if pref[k0] == len("<think>"):
                    s0 = k0
            a_c = full_t.find("<|action_start|>")
            e_c = full_t.find("<|action_end|>", a_c) if a_c >= 0 else -1
            if e_c >= 0:
                e_end = e_c + len("<|action_end|>")
                s1 = next((j for j in range(len(tgt) + 1) if pref[j] >= e_end), len(tgt))
        if s1 <= s0:
            return None

        tgt = tgt[s0:s1]
        weights = weights[s0:s1]
        cand = cand[s0:s1]
        n_t = len(tgt)
        action_start_idx = next((j for j, w in enumerate(weights) if w == 2.0), len(weights))
        seq_end = t0 + s1
        item = {
            k: (v[:, :seq_end] if (isinstance(v, torch.Tensor) and v.shape == enc["input_ids"].shape) else v)
            for k, v in enc.items()
        }
        target_ids = torch.tensor(tgt, dtype=torch.long)
        comm_text = step.target_text

    width = max([len(c) for c in cand if c] or [1])
    mask_ids = torch.full((n_t, width), -1, dtype=torch.long)
    for j, c in enumerate(cand):
        if c:
            mask_ids[j, :len(c)] = torch.tensor(c, dtype=torch.long)

    has_mask = mask_ids[:, 0] >= 0
    n_allowed = torch.where(has_mask, (mask_ids >= 0).sum(dim=-1), torch.zeros(n_t, dtype=torch.long))
    action_w, think_w = build_bucket_masks(n_t, action_start_idx, n_allowed, step.has_msg, cfg)

    if step.has_msg:
        comm_toks = count_comm_tokens(comm_text, tok)
        if comm_toks == 0 and step.msg:
            comm_toks = count_text_tokens(step.msg, tok)
    else:
        comm_toks = 0
    cot_toks = count_cot_tokens(comm_text, tok)
    return TokenizedStep(
        episode_id=step.episode_id,
        role=step.role,
        t=step.t,
        item=item,
        target_ids=target_ids,
        mask_ids=mask_ids,
        action_start_idx=action_start_idx,
        has_msg=step.has_msg,
        comm_tokens=comm_toks,
        n_action_tokens=int(action_w.sum().item()),
        n_think_tokens_weighted=float(think_w.sum().item()),
        cot_tokens=cot_toks,
    )


def episode_outcome_from_eval(
    ep: dict,
    sidecar: dict,
    cfg: GRPOConfig,
    tokenized_steps: Sequence[TokenizedStep] | None = None,
    episode_id: str | None = None,
    tokenizer=None,
) -> tuple[EpisodeOutcome, dict]:
    """Assemble `EpisodeOutcome` + diagnostic breakdown from an `eval_sema.py` episode dict."""
    eid = episode_id or str(ep.get("episode") or f"L{int(ep['level']):02d}")
    level = int(ep["level"])
    success = ep.get("outcome") == "success"
    died = ep.get("outcome") == "death"
    first_hit = extract_episode_milestones(ep, sidecar, count_open_exits=cfg.count_open_exits)
    r_task, r_info = compute_r_task(sidecar, first_hit, success=success, died=died, death_discount=cfg.death_discount)
    bad_headers, false_dones = count_comm_validity(ep)

    if tokenized_steps is not None:
        comm_tokens = sum(s.comm_tokens for s in tokenized_steps)
        cot_tokens = sum(s.cot_tokens for s in tokenized_steps)
        n_messages = sum(1 for s in tokenized_steps if s.has_msg)
        n_act = sum(s.n_action_tokens for s in tokenized_steps)
        n_thk = sum(s.n_think_tokens_weighted for s in tokenized_steps)
    else:
        comm_tokens = 0
        cot_tokens = 0
        n_messages = 0
        for s in ep.get("steps_log") or []:
            for r in sf.ROLES:
                rr = s.get(r) or {}
                raw_t = _normalize_target_text(rr["text"]) if rr.get("text") else ""
                if rr.get("msg"):
                    n_messages += 1
                    c_tok = count_comm_tokens(raw_t, tokenizer) if raw_t else 0
                    comm_tokens += c_tok if c_tok > 0 else count_text_tokens(rr["msg"], tokenizer)
                if raw_t:
                    cot_tokens += count_cot_tokens(raw_t, tokenizer)
        n_act = 0
        n_thk = 0.0

    outcome = EpisodeOutcome(
        episode_id=eid,
        level=level,
        r_task=r_task,
        success=success,
        died=died,
        comm_tokens=comm_tokens,
        n_messages=n_messages,
        bad_headers=bad_headers,
        false_dones=false_dones,
        n_action_tokens=n_act,
        n_think_tokens_weighted=n_thk,
        cot_tokens=cot_tokens,
    )
    info = {**r_info, "first_hit": first_hit, "bad_headers": bad_headers, "false_dones": false_dones}
    return outcome, info


# ------------------------------------------------------------------ group advantages (RL-A & RL-B)

def _eff_score(ep: EpisodeOutcome, cfg: GRPOConfig) -> float:
    """Higher is better: 1 - comm_tokens/T_max minus validity penalties, clipped to [-1, 1]."""
    frac = min(max(0, ep.comm_tokens), max(1, cfg.t_max)) / float(max(1, cfg.t_max))
    pen = cfg.bad_header_penalty * max(0, ep.bad_headers) + cfg.false_done_penalty * max(0, ep.false_dones)
    return max(-1.0, 1.0 - frac - pen)


def compute_group_advantages(episodes: Sequence[EpisodeOutcome],
                             cfg: GRPOConfig) -> tuple[list[EpisodeAdvantage], dict]:
    """Compute dual-bucket advantages (a_task, a_eff) for a group of G rollouts on the same level.

    - `a_task`: standard GRPO group advantage on `r_task`.
    - `a_eff`: 0.0 in RL-A. In RL-B, computed strictly within the top `r_task` tier (lexicographic), requiring
      `r_task >= min_eff_r_task` (and `success` if configured) and at least 2 eligible episodes in the tier.
      Bounded to `[-eps_eff, +eps_eff]` so efficiency can never override task milestones.
    """
    g = len(episodes)
    if g == 0:
        return [], {"group_size": 0}

    rs = [float(e.r_task) for e in episodes]
    mean_r = sum(rs) / g
    var_r = sum((r - mean_r) ** 2 for r in rs) / g
    std_r = math.sqrt(var_r)

    if var_r <= 1e-12:
        a_tasks = [0.0] * g
    elif cfg.norm_task_std:
        # Otherwise group normalization can cancel a shared death discount on small rewards.
        # Keep the true variance for diagnostics, zero-signal skips and level sampling.
        divisor = max(std_r, cfg.task_std_floor) + cfg.adv_eps
        a_tasks = [(r - mean_r) / divisor for r in rs]
    else:
        a_tasks = [r - mean_r for r in rs]

    eff_scores = [_eff_score(e, cfg) for e in episodes]
    a_effs = [0.0] * g
    eligible_idx: list[int] = []

    if cfg.stage == "rl_b":
        top_r = max(rs)
        for i, e in enumerate(episodes):
            ok_task = (e.r_task >= cfg.min_eff_r_task) and (e.r_task >= top_r - cfg.eff_tier_tol)
            ok_succ = (not cfg.eff_require_success) or e.success
            if ok_task and ok_succ:
                eligible_idx.append(i)
        if len(eligible_idx) >= 2:
            el_scores = [eff_scores[i] for i in eligible_idx]
            mean_eff = sum(el_scores) / len(el_scores)
            max_dev = max(abs(s - mean_eff) for s in el_scores)
            if max_dev > 1e-12:
                scale = max(max_dev, 0.5)
                for i in eligible_idx:
                    raw_a = (eff_scores[i] - mean_eff) / scale
                    a_effs[i] = max(-cfg.eps_eff, min(cfg.eps_eff, cfg.eps_eff * raw_a))

    out = [
        EpisodeAdvantage(
            episode_id=episodes[i].episode_id,
            a_task=a_tasks[i],
            a_eff=a_effs[i],
            eff_eligible=(i in eligible_idx),
            eff_score=eff_scores[i],
        )
        for i in range(g)
    ]
    stats = {
        "group_size": g,
        "r_task_mean": mean_r,
        "r_task_std": std_r,
        "r_task_var": var_r,
        "task_std_floor": cfg.task_std_floor,
        "r_task_max": max(rs),
        "success_rate": sum(e.success for e in episodes) / g,
        "comm_tokens_mean": sum(e.comm_tokens for e in episodes) / g,
        "n_messages_mean": sum(e.n_messages for e in episodes) / g,
        "eff_eligible_count": len(eligible_idx),
        "zero_task_var": var_r <= 1e-12,
    }
    return out, stats


def plan_episode_scales(episodes: Sequence[EpisodeOutcome], cfg: GRPOConfig) -> dict[str, tuple[float, float]]:
    """Per-episode exact scaling factors `(action_denom, think_denom)` for step-by-step gradient accumulation.

    For step s of episode i:
      `step_loss = (action_loss_sum_s / action_denom_i) + lambda_msg * (think_loss_sum_s / think_denom_i)`
    Summing `step_loss` over every step of every episode in the group yields the exact hierarchical loss:
      `(1 / G_act) * sum_i mean_tok(action_i) + lambda_msg * (1 / G_think) * sum_i mean_tok(think_i)`.
    """
    g_act = sum(1 for e in episodes if e.n_action_tokens > 0)
    g_think = sum(1 for e in episodes if e.n_think_tokens_weighted > 0)
    scales: dict[str, tuple[float, float]] = {}
    for e in episodes:
        a_den = float(g_act * e.n_action_tokens) if (g_act and e.n_action_tokens > 0) else 0.0
        t_den = float(g_think * e.n_think_tokens_weighted) if (g_think and e.n_think_tokens_weighted > 0) else 0.0
        scales[e.episode_id] = (a_den, t_den)
    return scales


# ------------------------------------------------------------------ token-level masks & masked logprobs (Q39)

def masked_token_logprobs(logits, target_ids, mask_ids, temperature: float = 1.0):
    """Exact log pi(target_ids | context, grammar, temperature) under `train_sft.py`'s `mask_ids` layout.

    Args:
      logits:      (n_t, V) float/bf16 logits for the n_t target positions.
      target_ids:  (n_t,) long token ids generated/evaluated at each position.
      mask_ids:    (n_t, W) long allowed token ids (-1 padded); row with mask_ids[j, 0] < 0 is unconstrained.
      temperature: > 0 rollout sampling temperature applied to logits before softmax.

    Returns:
      logp:       (n_t,) float32 log-probabilities.
      n_allowed:  (n_t,) long count of allowed tokens (0 for unconstrained full-vocab rows, 1 for deterministic slots).
    """
    import torch

    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    logits_f = logits.float()
    if temp != 1.0:
        logits_f = logits_f / temp
    picked = logits_f.gather(1, target_ids[:, None])[:, 0]
    lse_full = torch.logsumexp(logits_f, dim=-1)

    has_mask = mask_ids[:, 0] >= 0
    n_allowed = (mask_ids >= 0).sum(dim=-1)
    n_allowed = torch.where(has_mask, n_allowed, torch.zeros_like(n_allowed))

    if has_mask.any():
        idx = mask_ids.clamp(min=0)
        sub = logits_f.gather(1, idx).masked_fill(mask_ids < 0, float("-inf"))
        lse_masked = torch.logsumexp(sub, dim=-1)
        lse = torch.where(has_mask, lse_masked, lse_full)
    else:
        lse = lse_full
    return picked - lse, n_allowed


def build_bucket_masks(n_t: int, action_start_idx: int, n_allowed, has_msg: bool, cfg: GRPOConfig,
                       include_im_end: bool = True):
    """Partition the n_t target tokens into two disjoint, weighted buckets:
      - `action_w`: 1.0 on non-deterministic action tokens (positions >= action_start_idx with n_allowed != 1);
                    0.0 on deterministic grammar tokens (`n_allowed == 1`, whose log-prob is identically 0).
      - `think_w`:  1.0 on think/msg tokens (positions < action_start_idx) if `has_msg`, else `cfg.silent_think_weight`.
    """
    import torch

    dev = n_allowed.device
    pos = torch.arange(n_t, device=dev)
    in_think = pos < action_start_idx
    in_action = pos >= action_start_idx
    if not include_im_end and n_t > 0:
        in_action = in_action & (pos < n_t - 1)

    non_det = n_allowed != 1
    action_w = (in_action & non_det).float()
    t_scale = 1.0 if has_msg else float(cfg.silent_think_weight)
    think_w = (in_think & non_det).float() * t_scale
    return action_w, think_w


# ------------------------------------------------------------------ GRPO surrogate + dual-bucket loss

def _k3_kl(logp_theta, logp_ref):
    """Unbiased non-negative Schulman k3 KL approximation: exp(r) - r - 1 where r = logp_ref - logp_theta."""
    import torch

    delta = (logp_ref - logp_theta).clamp(-20.0, 20.0)
    return torch.exp(delta) - delta - 1.0


def _clipped_surrogate(logp_theta, logp_old, advantage: float, clip_low: float, clip_high: float):
    """Per-token clipped PPO/GRPO policy loss (negative objective)."""
    import torch

    log_ratio = (logp_theta - logp_old).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    adv = float(advantage)
    surr1 = ratio * adv
    surr2 = clipped * adv
    return -torch.minimum(surr1, surr2), ratio


def step_grpo_loss(
    logits_theta,
    target_ids,
    mask_ids,
    logp_old,
    logp_ref,
    action_start_idx: int,
    has_msg: bool,
    a_task: float,
    a_eff: float,
    cfg: GRPOConfig,
    action_denom: float | None = None,
    think_denom: float | None = None,
) -> tuple:
    """Compute dual-bucket GRPO loss for ONE step (ready for micro-batched `.backward()`).

    Advantage & KL isolation:
      - Action bucket:    advantage = a_task,           KL weight = cfg.beta_action
      - Think/Msg bucket: advantage = a_task + a_eff,   KL weight = cfg.beta_think

    When `action_denom` / `think_denom` come from `plan_episode_scales()`, summing this loss over all steps in a
    group produces the exact episode-first group average (Q20) without holding the whole group in VRAM.
    """
    import torch

    logp_theta, n_allowed = masked_token_logprobs(logits_theta, target_ids, mask_ids, temperature=cfg.temperature)
    action_w, think_w = build_bucket_masks(target_ids.numel(), action_start_idx, n_allowed, has_msg, cfg)

    pg_act, ratio_act = _clipped_surrogate(logp_theta, logp_old, a_task, cfg.clip_low, cfg.clip_high)
    kl_act = _k3_kl(logp_theta, logp_ref)
    tok_loss_act = pg_act + cfg.beta_action * kl_act

    adv_think = a_task + (a_eff if cfg.stage == "rl_b" else 0.0)
    pg_thk, ratio_thk = _clipped_surrogate(logp_theta, logp_old, adv_think, cfg.clip_low, cfg.clip_high)
    kl_thk = _k3_kl(logp_theta, logp_ref)
    tok_loss_thk = pg_thk + cfg.beta_think * kl_thk

    act_sum = (action_w * tok_loss_act).sum()
    thk_sum = (think_w * tok_loss_thk).sum()

    a_tok_n = float(action_w.sum().item())
    t_tok_n = float(think_w.sum().item())

    a_den = a_tok_n if action_denom is None else float(action_denom)
    t_den = t_tok_n if think_denom is None else float(think_denom)

    zero = logits_theta.sum() * 0.0
    loss_act = act_sum / a_den if (a_den > 0 and a_tok_n > 0) else zero
    loss_thk = thk_sum / t_den if (t_den > 0 and t_tok_n > 0) else zero
    total = loss_act + cfg.lambda_msg * loss_thk

    with torch.no_grad():
        metrics = {
            "loss_total": float(total.item()),
            "loss_action": float(loss_act.item()),
            "loss_think": float(loss_thk.item()),
            "action_tokens": a_tok_n,
            "think_tokens_w": t_tok_n,
            "kl_action_sum": float((action_w * kl_act).sum().item()),
            "kl_think_sum": float((think_w * kl_thk).sum().item()),
            "kl_action": float(((action_w * kl_act).sum() / max(1.0, a_tok_n)).item()),
            "kl_think": float(((think_w * kl_thk).sum() / max(1.0, t_tok_n)).item()),
            "clip_frac_action": float(
                ((action_w * ((ratio_act < 1.0 - cfg.clip_low) | (ratio_act > 1.0 + cfg.clip_high)).float()).sum()
                 / max(1.0, a_tok_n)).item()
            ),
            "clip_frac_think": float(
                ((think_w * ((ratio_thk < 1.0 - cfg.clip_low) | (ratio_thk > 1.0 + cfg.clip_high)).float()).sum()
                 / max(1.0, t_tok_n)).item()
            ),
        }
    return total, metrics


# ------------------------------------------------------------------ micro-batched group update loop

def _default_forward(model, item: dict, n_t: int):
    """Same logits slicing as `train_sft.model_forward`: only keep the (n_t + 1) tail logits."""
    out = model(**item, logits_to_keep=n_t + 1, use_cache=False)
    return out.logits[:, :-1].squeeze(0)


def _move_item(item: dict, device) -> dict:
    import torch
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}


def _step_logits(model, steps, device, forward_fn):
    """Right-pad inputs as in SFT and return only the logits predicting each sampled completion."""
    if len(steps) == 1:
        step = steps[0]
        return [forward_fn(model, _move_item(step.item, device), step.target_ids.numel())]

    import torch
    from train_sft import META_KEYS, make_collate

    # make_collate pads on the right, so each sample has its own offset in the shared tail.
    pad_id = getattr(getattr(model, "config", None), "pad_token_id", None) or 0
    batch = make_collate(pad_id)([
        dict(step.item, target_ids=step.target_ids, mask_ids=step.mask_ids,
             target_w=torch.ones_like(step.target_ids, dtype=torch.float32))
        for step in steps
    ])
    inputs = {key: value for key, value in batch.items() if key not in META_KEYS}
    starts = batch["t0"].tolist()
    first = min(starts)
    tail = inputs["input_ids"].shape[1] - first
    logits = forward_fn(model, _move_item(inputs, device), tail)
    return [logits[i, start - first:start - first + step.target_ids.numel()]
            for i, (start, step) in enumerate(zip(starts, steps))]


def cache_step_logprobs(
    model,
    steps: Sequence[TokenizedStep],
    device,
    forward_fn: Callable[[Any, dict, int], Any] = _default_forward,
    temperature: float = 1.0,
    batch_size: int = 1,
) -> list:
    """Compute detached CPU float32 masked log-probs for a list of TokenizedSteps (for `logp_old` / `logp_ref`)."""
    import torch

    was_training = model.training
    model.eval()
    first_param = next(model.parameters(), None)
    dev = first_param.device if first_param is not None else device
    cached = []
    with torch.no_grad():
        for start in range(0, len(steps), batch_size):
            group = steps[start:start + batch_size]
            for st, logits in zip(group, _step_logits(model, group, dev, forward_fn)):
                lp, _ = masked_token_logprobs(logits, st.target_ids.to(dev), st.mask_ids.to(dev), temperature=temperature)
                cached.append(lp.detach().cpu())
    if was_training:
        model.train()
    return cached


def grpo_update_group(
    model,
    ref_model,
    optimizer,
    episodes: Sequence[EpisodeOutcome],
    tokenized_by_ep: dict[str, Sequence[TokenizedStep]],
    cfg: GRPOConfig,
    device,
    ppo_epochs: int = 1,
    max_grad_norm: float = 1.0,
    forward_fn: Callable[[Any, dict, int], Any] = _default_forward,
    update_batch_size: int = 1,
) -> dict:
    """Execute one complete RL-A or RL-B GRPO update over a group of G rollouts.

    Steps:
      1. Compute dual-bucket advantages `(a_task, a_eff)` and exact per-episode denominators.
      2. Early-skip if every episode has `a_task == 0` and `a_eff == 0` (saves wasted forward/backward).
      3. Cache `logp_old` (current policy) and `logp_ref` (reference policy) on CPU.
      4. Accumulate gradients over microbatches using the same group-wide denominators for every sample.
    """
    import torch

    advs, group_stats = compute_group_advantages(episodes, cfg)
    scales = plan_episode_scales(episodes, cfg)
    adv_map = {a.episode_id: a for a in advs}

    has_signal = any(abs(a.a_task) > 1e-12 or abs(a.a_eff) > 1e-12 for a in advs)
    if not has_signal:
        return {**group_stats, "skipped_zero_adv": True, "loss_total": 0.0, "loss_action": 0.0,
                "loss_think": 0.0, "grad_norm": 0.0}

    flat_steps: list[TokenizedStep] = []
    for ep in episodes:
        flat_steps.extend(tokenized_by_ep.get(ep.episode_id) or [])
    if not flat_steps:
        return {**group_stats, "skipped_zero_adv": True, "loss_total": 0.0, "loss_action": 0.0,
                "loss_think": 0.0, "grad_norm": 0.0}

    if update_batch_size < 1:
        raise ValueError("update_batch_size must be positive")
    if update_batch_size > 1:
        # Group similar prompt lengths to bound the cost of the shared vocabulary projection.
        flat_steps.sort(key=lambda step: step.item["input_ids"].shape[1] - step.target_ids.numel())
    logp_old_list = cache_step_logprobs(model, flat_steps, device, forward_fn, cfg.temperature, update_batch_size)
    logp_ref_list = (cache_step_logprobs(ref_model, flat_steps, device, forward_fn, cfg.temperature, update_batch_size)
                     if ref_model is not None else logp_old_list)

    last_metrics: dict[str, float] = {}
    model.train()
    for _ in range(max(1, int(ppo_epochs))):
        optimizer.zero_grad(set_to_none=True)
        tot_loss = act_loss = thk_loss = 0.0
        kl_a_sum = kl_t_sum = a_toks = t_toks = 0.0

        for start in range(0, len(flat_steps), update_batch_size):
            group = flat_steps[start:start + update_batch_size]
            losses = []
            for i, (st, logits) in enumerate(zip(group, _step_logits(model, group, device, forward_fn)), start):
                a = adv_map[st.episode_id]
                a_den, t_den = scales[st.episode_id]
                if a_den <= 0.0 and t_den <= 0.0:
                    continue
                loss, m = step_grpo_loss(
                    logits,
                    st.target_ids.to(device),
                    st.mask_ids.to(device),
                    logp_old_list[i].to(device),
                    logp_ref_list[i].to(device),
                    action_start_idx=st.action_start_idx,
                    has_msg=st.has_msg,
                    a_task=a.a_task,
                    a_eff=a.a_eff,
                    cfg=cfg,
                    action_denom=a_den,
                    think_denom=t_den,
                )
                losses.append(loss)
                tot_loss += m["loss_total"]
                act_loss += m["loss_action"]
                thk_loss += m["loss_think"]
                kl_a_sum += m["kl_action_sum"]
                kl_t_sum += m["kl_think_sum"]
                a_toks += m["action_tokens"]
                t_toks += m["think_tokens_w"]
            if losses:
                torch.stack(losses).sum().backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True).item())
        optimizer.step()
        last_metrics = {
            "loss_total": tot_loss,
            "loss_action": act_loss,
            "loss_think": thk_loss,
            "kl_action": kl_a_sum / max(1.0, a_toks),
            "kl_think": kl_t_sum / max(1.0, t_toks),
            "grad_norm": grad_norm,
            "n_steps": len(flat_steps),
        }

    return {**group_stats, "skipped_zero_adv": False, **last_metrics}


# ------------------------------------------------------------------ SEMA v3.1 CTDE-CCG Three-Bucket MARL, Adaptive KL, Other-Play & PLR

@dataclass
class AdaptiveKLController:
    """Independent per-bucket adaptive KL controller (Ziegler / PPO-KL style)."""
    beta: float = 0.02
    target_kl: float = 0.005
    min_beta: float = 1e-4
    max_beta: float = 1.0
    adapt_rate: float = 1.5
    tol_ratio: float = 1.5

    def __post_init__(self) -> None:
        if self.target_kl <= 0.0:
            raise ValueError(f"target_kl must be > 0, got {self.target_kl}")
        if self.min_beta <= 0.0 or self.max_beta < self.min_beta:
            raise ValueError(f"invalid beta bounds: [{self.min_beta}, {self.max_beta}]")
        self.beta = max(self.min_beta, min(self.max_beta, float(self.beta)))

    def update(self, observed_kl: float) -> float:
        kl = max(0.0, float(observed_kl))
        if kl > self.target_kl * self.tol_ratio:
            self.beta = min(self.max_beta, self.beta * self.adapt_rate)
        elif kl < self.target_kl / self.tol_ratio:
            self.beta = max(self.min_beta, self.beta / self.adapt_rate)
        return self.beta


@dataclass
class ThreeBucketConfig:
    """SEMA v3.1 CTDE-CCG three-bucket decoupled gradient & independent adaptive KL config.

    Strict invariants (docs/ARCHITECTURE_V3.md Section 6.2):
      - Bucket 1 (Action): ONLY the 1–2 CCG-10 branch decision tokens from `ccg10.py`, analytical A_act^i(t),
        independent target KL_act = 0.005.
      - Bucket 2 (Message binary gate): STRICT equal weight 1.0 for BOTH silent and speaking steps
        (permanently eliminating the legacy 6.67x spam amplifier), independent adaptive beta_gate.
      - Bucket 3 (`<msg>` content tokens): A_comm(m_t^i) = VoI_{H*}(m_t^i) - lambda_tok * len(m_t^i) - c_false * I[invalid],
        independent adaptive beta_msg.
    """
    clip_low: float = 0.2
    clip_high: float = 0.2
    temperature: float = 1.0

    # Bucket 1: Action (CCG-10 1-2 branch tokens)
    beta_act: float = 0.02
    target_kl_act: float = 0.005

    # Bucket 2: Message binary gate (STRICT 1.0 silent == 1.0 speaking)
    beta_gate: float = 0.02
    target_kl_gate: float = 0.01
    lambda_gate: float = 1.0
    gate_silent_weight: float = 1.0
    gate_speak_weight: float = 1.0

    # Bucket 3: <msg> content tokens
    beta_msg: float = 0.01
    target_kl_msg: float = 0.02
    lambda_msg: float = 1.0

    # Communication advantage shaping
    lambda_tok: float = 0.01
    c_false: float = 1.0

    # Adaptive KL bounds
    min_beta: float = 1e-4
    max_beta: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        # Hard redline: never allow unequal silent vs speaking gate weight (prevents 6.67x spam amplifier)
        if abs(self.gate_silent_weight - 1.0) > 1e-9 or abs(self.gate_speak_weight - 1.0) > 1e-9:
            raise ValueError(
                "SEMA v3.1 Bucket 2 redline: gate_silent_weight and gate_speak_weight must BOTH be 1.0 "
                f"(got silent={self.gate_silent_weight}, speak={self.gate_speak_weight})"
            )

    def make_kl_controllers(self) -> tuple[AdaptiveKLController, AdaptiveKLController, AdaptiveKLController]:
        return (
            AdaptiveKLController(self.beta_act, self.target_kl_act, self.min_beta, self.max_beta),
            AdaptiveKLController(self.beta_gate, self.target_kl_gate, self.min_beta, self.max_beta),
            AdaptiveKLController(self.beta_msg, self.target_kl_msg, self.min_beta, self.max_beta),
        )


@dataclass
class CTDEStepRecord:
    """One tokenized decision step for Stage 3 CTDE-CCG three-bucket MARL."""
    episode_id: str
    role: str
    t: int
    item: dict[str, Any]
    target_ids: Any                         # (n_t,) LongTensor
    mask_ids: Any                           # (n_t, W) LongTensor (-1 padded)
    action_start_idx: int
    has_msg: bool
    a_act: float                            # analytical counterfactual advantage A_act^i(t) from critic_ccg
    a_comm: float = 0.0                     # VoI_{H*} - lambda_tok * len(m) - c_false * I[invalid]
    a_gate: float | None = None             # binary gate advantage (defaults to a_comm when speaking, 0.0 when silent)
    # None: guess from action_start_idx. A tuple is taken as it is, also when it is empty.
    gate_token_indices: tuple[int, ...] | None = None
    msg_token_indices: tuple[int, ...] | None = None
    branch_token_indices: tuple[int, ...] | None = None
    msg_tokens: int = 0
    invalid_msg: bool = False
    voi_est: float = 0.0
    action_id: int | None = None            # CCG-10 action id 0..9
    logp_sampled: tuple[float, ...] | None = None   # as recorded by the sampler, to check the recomputed ones


def compute_comm_advantage(
    voi_h: float,
    msg_tokens: int,
    *,
    invalid: bool = False,
    lambda_tok: float = 0.01,
    c_false: float = 1.0,
) -> float:
    """SEMA v3.1 communication advantage:
      A_comm(m_t^i) = VoI_{H*}(m_t^i) - lambda_tok * len(m_t^i) - c_false * I[invalid]
    """
    return float(voi_h) - float(lambda_tok) * max(0, int(msg_tokens)) - (float(c_false) if invalid else 0.0)


def extract_ccg10_branch_indices(
    action_start_idx: int,
    n_allowed,
    *,
    branch_token_indices: Sequence[int] | None = None,
) -> list[int]:
    """Identify ONLY the 1–2 CCG-10 branch decision token indices inside target_ids.

    When `branch_token_indices` is explicitly supplied (from `CCG10TokenTrie`), those indices are
    validated to lie at `>= action_start_idx`. Otherwise, selects positions `>= action_start_idx`
    with `n_allowed > 1` (which for `CCG-10` is strictly the 1–2 branch decision positions).
    """
    n_t = int(n_allowed.numel())
    if branch_token_indices is not None:
        return [int(j) for j in branch_token_indices if action_start_idx <= int(j) < n_t]
    out: list[int] = []
    al = n_allowed.tolist()
    for j in range(max(0, action_start_idx), n_t):
        if int(al[j]) > 1:
            out.append(j)
    return out


def build_three_bucket_masks(
    n_t: int,
    action_start_idx: int,
    n_allowed,
    has_msg: bool,
    cfg: ThreeBucketConfig,
    *,
    gate_token_indices: Sequence[int] | None = None,
    msg_token_indices: Sequence[int] | None = None,
    branch_token_indices: Sequence[int] | None = None,
):
    """Partition `n_t` target tokens into THREE strictly disjoint buckets:

      1. `action_w`: 1.0 ONLY on the 1–2 CCG-10 branch decision tokens (`>= action_start_idx` and `n_allowed > 1`,
                     or explicit `branch_token_indices`). All deterministic prefix/suffix tokens get 0.0.
      2. `gate_w`:   STRICT equal weight 1.0 for BOTH silent and speaking steps on the binary message-gate
                     decision token(s) (`< action_start_idx`). Eliminates the 6.67x spam amplifier.
      3. `msg_w`:    1.0 on `<msg>` content tokens (`< action_start_idx`, disjoint from `gate_w`) when
                     `has_msg=True`, else 0.0.
    """
    import torch

    dev = n_allowed.device
    action_w = torch.zeros(n_t, dtype=torch.float32, device=dev)
    gate_w = torch.zeros(n_t, dtype=torch.float32, device=dev)
    msg_w = torch.zeros(n_t, dtype=torch.float32, device=dev)

    # Bucket 1: ONLY the 1–2 CCG-10 branch decision tokens
    b_idx = extract_ccg10_branch_indices(action_start_idx, n_allowed, branch_token_indices=branch_token_indices)
    for j in b_idx:
        if 0 <= j < n_t:
            action_w[j] = 1.0

    # Bucket 2: Message binary gate (strict 1.0 weight for BOTH silent and speaking steps!)
    think_end = max(0, min(int(action_start_idx), n_t))
    if gate_token_indices is not None:
        g_idx = [int(j) for j in gate_token_indices if 0 <= int(j) < think_end]
    elif think_end > 0:
        # Default gate decision position: first token inside <think> (or last CoT token before <msg> / </think>)
        if msg_token_indices:
            first_m = min(int(j) for j in msg_token_indices if 0 <= int(j) < think_end)
            g_idx = [first_m]
        else:
            g_idx = [think_end - 1]
    else:
        g_idx = []

    gate_weight = cfg.gate_speak_weight if has_msg else cfg.gate_silent_weight  # strictly 1.0 == 1.0
    g_set: set[int] = set()
    for j in g_idx:
        if action_w[j].item() == 0.0:
            gate_w[j] = float(gate_weight)
            g_set.add(j)

    # Bucket 3: <msg> content tokens (only when speaking, strictly disjoint from gate_w & action_w)
    if has_msg and think_end > 0:
        if msg_token_indices is not None:
            m_idx = [int(j) for j in msg_token_indices if 0 <= int(j) < think_end and int(j) not in g_set]
        else:
            m_idx = [j for j in range(think_end) if j not in g_set]
        for j in m_idx:
            if action_w[j].item() == 0.0 and gate_w[j].item() == 0.0:
                msg_w[j] = 1.0

    return action_w, gate_w, msg_w


def step_ctde_ccg_loss(
    logits_theta,
    target_ids,
    mask_ids,
    logp_old,
    logp_ref,
    *,
    action_start_idx: int,
    has_msg: bool,
    a_act: float,
    a_comm: float,
    cfg: ThreeBucketConfig,
    a_gate: float | None = None,
    beta_act: float | None = None,
    beta_gate: float | None = None,
    beta_msg: float | None = None,
    gate_token_indices: Sequence[int] | None = None,
    msg_token_indices: Sequence[int] | None = None,
    branch_token_indices: Sequence[int] | None = None,
    act_denom: float | None = None,
    gate_denom: float | None = None,
    msg_denom: float | None = None,
) -> tuple:
    """Compute SEMA v3.1 three-bucket decoupled CTDE-CCG loss for ONE step:

      L = L_act(A_act^i, beta_act) + lambda_gate * L_gate(A_gate, beta_gate) + lambda_msg * L_msg(A_comm, beta_msg)

    Guarantees complete gradient isolation across all 3 buckets:
      - `a_comm` NEVER flows into Bucket 1 (CCG-10 action branch tokens).
      - `a_act` NEVER flows into Bucket 2 (message gate) or Bucket 3 (`<msg>` content).
      - Bucket 2 weights silent and speaking steps identically (1.0 == 1.0).
    """
    import torch

    logp_theta, n_allowed = masked_token_logprobs(logits_theta, target_ids, mask_ids, temperature=cfg.temperature)
    action_w, gate_w, msg_w = build_three_bucket_masks(
        target_ids.numel(),
        action_start_idx,
        n_allowed,
        has_msg,
        cfg,
        gate_token_indices=gate_token_indices,
        msg_token_indices=msg_token_indices,
        branch_token_indices=branch_token_indices,
    )

    b_act = cfg.beta_act if beta_act is None else float(beta_act)
    b_gate = cfg.beta_gate if beta_gate is None else float(beta_gate)
    b_msg = cfg.beta_msg if beta_msg is None else float(beta_msg)

    kl_tok = _k3_kl(logp_theta, logp_ref)

    # Bucket 1: Action (1-2 CCG-10 branch tokens)
    pg_act, ratio_act = _clipped_surrogate(logp_theta, logp_old, a_act, cfg.clip_low, cfg.clip_high)
    tok_loss_act = pg_act + b_act * kl_tok

    # Bucket 2: Message binary gate
    adv_gate = float(a_gate) if a_gate is not None else (float(a_comm) if has_msg else 0.0)
    pg_gate, ratio_gate = _clipped_surrogate(logp_theta, logp_old, adv_gate, cfg.clip_low, cfg.clip_high)
    tok_loss_gate = pg_gate + b_gate * kl_tok

    # Bucket 3: <msg> content tokens
    pg_msg, ratio_msg = _clipped_surrogate(logp_theta, logp_old, a_comm, cfg.clip_low, cfg.clip_high)
    tok_loss_msg = pg_msg + b_msg * kl_tok

    n_act = float(action_w.sum().item())
    n_gate = float(gate_w.sum().item())
    n_msg = float(msg_w.sum().item())

    d_act = n_act if act_denom is None else float(act_denom)
    d_gate = n_gate if gate_denom is None else float(gate_denom)
    d_msg = n_msg if msg_denom is None else float(msg_denom)

    zero = logits_theta.sum() * 0.0
    loss_act = (action_w * tok_loss_act).sum() / d_act if (d_act > 0 and n_act > 0) else zero
    loss_gate = (gate_w * tok_loss_gate).sum() / d_gate if (d_gate > 0 and n_gate > 0) else zero
    loss_msg = (msg_w * tok_loss_msg).sum() / d_msg if (d_msg > 0 and n_msg > 0) else zero

    total = loss_act + cfg.lambda_gate * loss_gate + cfg.lambda_msg * loss_msg

    with torch.no_grad():
        kl_act_sum = float((action_w * kl_tok).sum().item())
        kl_gate_sum = float((gate_w * kl_tok).sum().item())
        kl_msg_sum = float((msg_w * kl_tok).sum().item())
        metrics = {
            "loss_total": float(total.item()),
            "loss_act": float(loss_act.item()),
            "loss_gate": float(loss_gate.item()),
            "loss_msg": float(loss_msg.item()),
            "act_tokens": n_act,
            "gate_tokens": n_gate,
            "msg_tokens": n_msg,
            "kl_act_sum": kl_act_sum,
            "kl_gate_sum": kl_gate_sum,
            "kl_msg_sum": kl_msg_sum,
            "kl_act": kl_act_sum / max(1.0, n_act),
            "kl_gate": kl_gate_sum / max(1.0, n_gate),
            "kl_msg": kl_msg_sum / max(1.0, n_msg),
            "beta_act": b_act,
            "beta_gate": b_gate,
            "beta_msg": b_msg,
            "clip_frac_act": float(
                ((action_w * ((ratio_act < 1.0 - cfg.clip_low) | (ratio_act > 1.0 + cfg.clip_high)).float()).sum()
                 / max(1.0, n_act)).item()
            ),
            "clip_frac_gate": float(
                ((gate_w * ((ratio_gate < 1.0 - cfg.clip_low) | (ratio_gate > 1.0 + cfg.clip_high)).float()).sum()
                 / max(1.0, n_gate)).item()
            ),
            "clip_frac_msg": float(
                ((msg_w * ((ratio_msg < 1.0 - cfg.clip_low) | (ratio_msg > 1.0 + cfg.clip_high)).float()).sum()
                 / max(1.0, n_msg)).item()
            ),
        }
    return total, metrics


def ctde_ccg_update_group(
    model,
    ref_model,
    optimizer,
    steps: Sequence[CTDEStepRecord],
    cfg: ThreeBucketConfig,
    device,
    *,
    kl_controllers: tuple[AdaptiveKLController, AdaptiveKLController, AdaptiveKLController] | None = None,
    ppo_epochs: int = 1,
    max_grad_norm: float = 1.0,
    forward_fn: Callable[[Any, dict, int], Any] = _default_forward,
) -> dict[str, Any]:
    """Execute one SEMA v3.1 CTDE-CCG three-bucket group update with independent adaptive KL."""
    import torch

    if not steps:
        return {
            "skipped": True,
            "loss_total": 0.0,
            "loss_act": 0.0,
            "loss_gate": 0.0,
            "loss_msg": 0.0,
            "kl_act": 0.0,
            "kl_gate": 0.0,
            "kl_msg": 0.0,
            "grad_norm": 0.0,
            "n_steps": 0,
        }

    if kl_controllers is None:
        kl_act_ctrl, kl_gate_ctrl, kl_msg_ctrl = cfg.make_kl_controllers()
    else:
        kl_act_ctrl, kl_gate_ctrl, kl_msg_ctrl = kl_controllers

    # Cache logp_old and logp_ref
    def _cache(m):
        was_tr = m.training
        m.eval()
        dev_m = getattr(next(m.parameters(), None), "device", device)
        out = []
        with torch.no_grad():
            for st in steps:
                logits = forward_fn(m, _move_item(st.item, dev_m), st.target_ids.numel())
                lp, _ = masked_token_logprobs(logits, st.target_ids.to(dev_m), st.mask_ids.to(dev_m),
                                              temperature=cfg.temperature)
                out.append(lp.detach().cpu())
        if was_tr:
            m.train()
        return out

    logp_old_list = _cache(model)
    logp_ref_list = _cache(ref_model) if ref_model is not None else logp_old_list
    # The recomputed log probabilities have to be those the tokens were drawn with, or every ratio is off from the start.
    drift = [abs(a - b) for st, lp in zip(steps, logp_old_list) if st.logp_sampled is not None
             for a, b in zip(lp.tolist(), st.logp_sampled, strict=True)]
    logp_check = {"logp_replay_tokens": len(drift), "logp_replay_max_diff": max(drift, default=0.0),
                  "logp_replay_mean_diff": sum(drift) / max(1, len(drift))}

    # Precompute group-wide bucket denominators so each bucket is normalized cleanly
    tot_act_tok = 0.0
    tot_gate_tok = 0.0
    tot_msg_tok = 0.0
    for st in steps:
        has_mask = st.mask_ids[:, 0] >= 0
        n_allowed = torch.where(has_mask, (st.mask_ids >= 0).sum(dim=-1), torch.zeros(st.target_ids.numel(), dtype=torch.long))
        aw, gw, mw_t = build_three_bucket_masks(
            st.target_ids.numel(),
            st.action_start_idx,
            n_allowed,
            st.has_msg,
            cfg,
            gate_token_indices=st.gate_token_indices,
            msg_token_indices=st.msg_token_indices,
            branch_token_indices=st.branch_token_indices,
        )
        tot_act_tok += float(aw.sum().item())
        tot_gate_tok += float(gw.sum().item())
        tot_msg_tok += float(mw_t.sum().item())

    model.train()
    last_m: dict[str, Any] = {}
    for _ in range(max(1, int(ppo_epochs))):
        optimizer.zero_grad(set_to_none=True)
        tot_loss = act_loss = gate_loss = msg_loss = 0.0
        kl_a_sum = kl_g_sum = kl_m_sum = 0.0
        a_cnt = g_cnt = m_cnt = 0.0

        for i, st in enumerate(steps):
            logits = forward_fn(model, _move_item(st.item, device), st.target_ids.numel())
            loss, m = step_ctde_ccg_loss(
                logits,
                st.target_ids.to(device),
                st.mask_ids.to(device),
                logp_old_list[i].to(device),
                logp_ref_list[i].to(device),
                action_start_idx=st.action_start_idx,
                has_msg=st.has_msg,
                a_act=st.a_act,
                a_comm=st.a_comm,
                a_gate=st.a_gate,
                cfg=cfg,
                beta_act=kl_act_ctrl.beta,
                beta_gate=kl_gate_ctrl.beta,
                beta_msg=kl_msg_ctrl.beta,
                gate_token_indices=st.gate_token_indices,
                msg_token_indices=st.msg_token_indices,
                branch_token_indices=st.branch_token_indices,
                act_denom=max(1.0, tot_act_tok),
                gate_denom=max(1.0, tot_gate_tok),
                msg_denom=max(1.0, tot_msg_tok),
            )
            loss.backward()
            tot_loss += m["loss_total"]
            act_loss += m["loss_act"]
            gate_loss += m["loss_gate"]
            msg_loss += m["loss_msg"]
            kl_a_sum += m["kl_act_sum"]
            kl_g_sum += m["kl_gate_sum"]
            kl_m_sum += m["kl_msg_sum"]
            a_cnt += m["act_tokens"]
            g_cnt += m["gate_tokens"]
            m_cnt += m["msg_tokens"]

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True).item()
        )
        optimizer.step()

        kl_a = kl_a_sum / max(1.0, a_cnt)
        kl_g = kl_g_sum / max(1.0, g_cnt)
        kl_m = kl_m_sum / max(1.0, m_cnt)

        # Update three independent adaptive KL controllers
        if a_cnt > 0:
            kl_act_ctrl.update(kl_a)
        if g_cnt > 0:
            kl_gate_ctrl.update(kl_g)
        if m_cnt > 0:
            kl_msg_ctrl.update(kl_m)

        last_m = {
            "skipped": False,
            "loss_total": tot_loss,
            "loss_act": act_loss,
            "loss_gate": gate_loss,
            "loss_msg": msg_loss,
            "kl_act": kl_a,
            "kl_gate": kl_g,
            "kl_msg": kl_m,
            "beta_act": kl_act_ctrl.beta,
            "beta_gate": kl_gate_ctrl.beta,
            "beta_msg": kl_msg_ctrl.beta,
            "act_tokens": a_cnt,
            "gate_tokens": g_cnt,
            "msg_tokens": m_cnt,
            "grad_norm": grad_norm,
            "n_steps": len(steps),
            **logp_check,
        }

    return last_m


# ------------------------------------------------------------------ Other-Play Partner Pool (50/25/25) & Capped PLR Sampler (<= 0.15)

@dataclass
class PartnerSelection:
    mode: str                               # "self_play" | "historical" | "frozen_sft"
    checkpoint: str | None = None


@dataclass
class OtherPlayPartnerPool:
    """SEMA v3.1 Other-Play partner mixing pool (docs/ARCHITECTURE_V3.md Section 6.2):
      - 50% self-play (current policy)
      - 25% historical checkpoint pool
      - 25% frozen-grammar SFT partner
    Prevents degenerate seed-specific private codes and improves 3x3 cross-seed zero-shot pairing.
    """
    frozen_sft_checkpoint: str
    self_play_prob: float = 0.50
    hist_pool_prob: float = 0.25
    frozen_sft_prob: float = 0.25
    max_history: int = 16
    historical_checkpoints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        total = self.self_play_prob + self.hist_pool_prob + self.frozen_sft_prob
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Other-Play probs must sum to 1.0, got {total}")
        if min(self.self_play_prob, self.hist_pool_prob, self.frozen_sft_prob) < 0.0:
            raise ValueError("Other-Play probs must be non-negative")

    def add_checkpoint(self, ckpt_path: str) -> None:
        p = str(ckpt_path)
        if not p:
            return
        if p not in self.historical_checkpoints:
            self.historical_checkpoints.append(p)
            if len(self.historical_checkpoints) > self.max_history:
                self.historical_checkpoints.pop(0)

    def sample_partner(self, rng) -> PartnerSelection:
        u = rng.random()
        if not self.historical_checkpoints:
            # Before any historical checkpoint is saved, split hist_pool_prob proportionally or fall back to self/frozen
            p_self = self.self_play_prob + 0.5 * self.hist_pool_prob
            if u < p_self:
                return PartnerSelection(mode="self_play", checkpoint=None)
            return PartnerSelection(mode="frozen_sft", checkpoint=self.frozen_sft_checkpoint)

        if u < self.self_play_prob:
            return PartnerSelection(mode="self_play", checkpoint=None)
        if u < self.self_play_prob + self.hist_pool_prob:
            return PartnerSelection(mode="historical", checkpoint=rng.choice(self.historical_checkpoints))
        return PartnerSelection(mode="frozen_sft", checkpoint=self.frozen_sft_checkpoint)


def _project_capped_simplex(
    raw_weights: Sequence[float],
    *,
    min_prob: float = 0.01,
    max_prob: float = 0.15,
) -> list[float]:
    """Exact Euclidean projection onto the box-constrained simplex:
      `{p : lo <= p_i <= hi, sum(p_i) = 1.0}`
    via monotone bisection solving `sum_i clamp(p0_i - lam, lo, hi) = 1.0`.

    Guarantees `lo <= p_i <= hi`, `sum(p_i) == 1.0`, and order preservation (`w_i >= w_j => p_i >= p_j`)
    unconditionally for any non-negative weights (including extreme `1e6`/`1e12` outliers or sparse zeros).
    """
    n = len(raw_weights)
    if n == 0:
        return []
    lo = min(float(min_prob), 1.0 / n)
    hi = max(float(max_prob), 1.0 / n)

    w = [max(0.0, float(x)) for x in raw_weights]
    s = sum(w)
    p0 = [1.0 / n] * n if s <= 1e-12 else [x / s for x in w]

    # f(lam) = sum_i clamp(p0_i - lam, lo, hi) is continuous and monotonically non-increasing:
    #   f(min(p0) - hi) = n * hi >= 1.0
    #   f(max(p0) - lo) = n * lo <= 1.0
    lam_lo = min(p0) - hi
    lam_hi = max(p0) - lo
    for _ in range(80):
        mid = 0.5 * (lam_lo + lam_hi)
        total = sum(min(hi, max(lo, x - mid)) for x in p0)
        if total > 1.0:
            lam_lo = mid
        else:
            lam_hi = mid
    lam = 0.5 * (lam_lo + lam_hi)
    return [min(hi, max(lo, x - lam)) for x in p0]


@dataclass
class PLRLevelSampler:
    """SEMA v3.1 Prioritized Level Replay (PLR) sampler with HARD probability cap <= 0.15 per level.

    Strictly enforces zero-touch exclusion of HOLDOUT levels `{10, 13, 14, 18, 22, 25, 29, 32}`.
    Combines learning-progress score (TD/advantage magnitude EMA) with staleness bonus so no single
    easy level (e.g. L3) can ever monopolize > 15% of training rollouts.
    """
    levels: list[int] = field(default_factory=lambda: list(cs.TRAIN_LEVELS))
    ema_decay: float = 0.7
    min_prob: float = 0.01
    max_prob: float = 0.15                  # hard cap <= 0.15
    staleness_coef: float = 0.2
    temperature: float = 1.0
    score_ema: dict[int, float] = field(default_factory=dict)
    last_seen: dict[int, int] = field(default_factory=dict)
    step_count: int = 0

    def __post_init__(self) -> None:
        self.levels = [int(lv) for lv in self.levels]
        if not self.levels:
            raise ValueError("PLRLevelSampler requires non-empty train levels")
        for lv in self.levels:
            cs.assert_not_holdout(lv, allow_holdout=False)
        if self.max_prob <= 0.0 or self.max_prob > 1.0:
            raise ValueError(f"max_prob must be in (0, 1], got {self.max_prob}")
        if len(self.levels) * self.max_prob + 1e-9 < 1.0:
            raise ValueError(
                f"Cannot satisfy hard cap max_prob={self.max_prob} with only {len(self.levels)} levels "
                f"(need at least {math.ceil(1.0 / self.max_prob)} levels)"
            )
        for lv in self.levels:
            self.score_ema.setdefault(lv, 1.0)
            self.last_seen.setdefault(lv, 0)

    def update(self, level: int, learning_progress_score: float) -> None:
        lv = int(level)
        cs.assert_not_holdout(lv, allow_holdout=False)
        self.step_count += 1
        prev = self.score_ema.get(lv, 1.0)
        self.score_ema[lv] = self.ema_decay * prev + (1.0 - self.ema_decay) * max(0.0, float(learning_progress_score))
        self.last_seen[lv] = self.step_count

    def probs(self) -> dict[int, float]:
        n = len(self.levels)
        scores = [max(1e-6, self.score_ema.get(lv, 1.0)) ** (1.0 / max(1e-6, self.temperature)) for lv in self.levels]
        score_sum = sum(scores)
        p_score = [s / score_sum for s in scores]

        staleness = [max(0, self.step_count - self.last_seen.get(lv, 0)) + 1 for lv in self.levels]
        st_sum = float(sum(staleness))
        p_stale = [s / st_sum for s in staleness]

        alpha = max(0.0, min(1.0, self.staleness_coef))
        blended = [(1.0 - alpha) * ps + alpha * pt for ps, pt in zip(p_score, p_stale)]
        capped = _project_capped_simplex(blended, min_prob=self.min_prob, max_prob=self.max_prob)
        return {lv: p for lv, p in zip(self.levels, capped)}

    def sample(self, rng) -> int:
        p = self.probs()
        lvs = list(p.keys())
        weights = [p[lv] for lv in lvs]
        return rng.choices(lvs, weights=weights, k=1)[0]


# ------------------------------------------------------------------ RL-A -> RL-B guardrails & dynamic level sampler (Q57, Q58)

@dataclass
class LevelSampler:
    """Dynamic level sampler by recent within-group R_task variance (Q57).

    Zero-variance levels (all succeed or all fail identically) are downweighted, keeping a minimum floor probability.
    """
    levels: list[int]
    ema_decay: float = 0.7
    min_prob: float = 0.02
    var_ema: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for lv in self.levels:
            self.var_ema.setdefault(lv, 1.0)    # optimistic prior so every level gets sampled first

    def update(self, level: int, group_r_task_var: float) -> None:
        prev = self.var_ema.get(level, 1.0)
        self.var_ema[level] = self.ema_decay * prev + (1.0 - self.ema_decay) * max(0.0, float(group_r_task_var))

    def probs(self) -> dict[int, float]:
        n = len(self.levels)
        if n == 0:
            return {}
        floor = min(self.min_prob, 1.0 / n)
        rem = 1.0 - floor * n
        weights = [max(0.0, self.var_ema.get(lv, 1.0)) for lv in self.levels]
        s = sum(weights)
        if s <= 1e-12:
            return {lv: 1.0 / n for lv in self.levels}
        return {lv: floor + rem * (w / s) for lv, w in zip(self.levels, weights)}


def check_rl_b_guardrails(
    heldout_success: float,
    rl_a_end_heldout_success: float,
    need_rate: float,
    min_need_rate: float = 0.25,
    max_drop_pp: float = 0.05,
) -> dict:
    """RL-B safety check (Q58): rollback and halve `eps_eff` if held-out success drops > 5pp or NEED collapses."""
    drop = rl_a_end_heldout_success - heldout_success
    reasons = []
    if drop > max_drop_pp:
        reasons.append(f"heldout_drop_{drop:.3f}>{max_drop_pp:.3f}")
    if need_rate < min_need_rate:
        reasons.append(f"need_rate_{need_rate:.3f}<{min_need_rate:.3f}")
    return {"ok": not reasons, "rollback_and_halve_eps": bool(reasons), "reasons": reasons}


# ------------------------------------------------------------------ CLI dry-run inspector

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Inspect R_task and dual-bucket GRPO advantages on eval_sema traces.")
    ap.add_argument("--episodes", nargs="+", required=True, help="Paths to eval_sema episode JSONs (same level)")
    ap.add_argument("--stage", choices=["rl_a", "rl_b"], default="rl_b")
    ap.add_argument("--eps-eff", type=float, default=0.5)
    ap.add_argument("--t-max", type=int, default=320)
    ap.add_argument("--min-eff-r-task", type=float, default=1.0)
    a = ap.parse_args(argv)

    cfg = GRPOConfig(stage=a.stage, eps_eff=a.eps_eff, t_max=a.t_max, min_eff_r_task=a.min_eff_r_task)
    outcomes, infos = [], []
    for raw_p in a.episodes:
        p = Path(raw_p)
        ep = json.loads(p.read_text())
        sc = se.load_sidecar(int(ep["level"]))
        eid = f"{p.parent.parent.name}/{p.stem}"
        oc, info = episode_outcome_from_eval(ep, sc, cfg, episode_id=eid)
        outcomes.append(oc)
        infos.append(info)

    advs, stats = compute_group_advantages(outcomes, cfg)
    print(json.dumps({
        "config": {"stage": cfg.stage, "eps_eff": cfg.eps_eff, "t_max": cfg.t_max},
        "group_stats": stats,
        "episodes": [
            {
                "id": oc.episode_id, "level": oc.level, "success": oc.success, "r_task": oc.r_task,
                "milestones": f"{inf['milestones_hit']}/{inf['milestones_total']}",
                "comm_tokens_est": oc.comm_tokens, "cot_tokens_est": oc.cot_tokens, "n_messages": oc.n_messages,
                "bad_headers": oc.bad_headers, "false_dones": oc.false_dones,
                "a_task": round(ad.a_task, 4), "a_eff": round(ad.a_eff, 4), "eff_eligible": ad.eff_eligible,
            }
            for oc, inf, ad in zip(outcomes, infos, advs)
        ],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
