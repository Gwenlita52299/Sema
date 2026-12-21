# Analysis: zero-shot GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Runs: 20261130-220111 (12_02–12_05) + 20261130-224154 (12_01 rerun; first attempt was an infra error, game port held by a stale process).

Setup: official GameScaling GameWorld connector (`qwen_3_vl_sft`), both roles = same 0.8B-S3 weights,
no communication, 100 steps/task, paused clock, served on M5 MPS (bf16, transformers).
Wall-clock ≈ 8 min per task (≈ 2.5 s per agent call).

## Outcome

| task | level | target (FB / WG diamonds) | peak FB | peak WG | score (best) | deaths (agent-steps dead) | status |
|---|---|---|---|---|---|---|---|
| 12_01 | 1 | 1 / 1 | 0 | 0 | 0 / 2 | WG ×1 | fail |
| 12_02 | 1 | 3 / 4 | 0 | 0 | 0 / 7 | WG ×1 | fail |
| 12_03 | 2 | 8 / 8 | 2 | 4 | 4 / 16 | WG ×2 | fail |
| 12_04 | 3 | 10 / 10 | 3 | 3 | 6 / 20 | FB + WG, 7 dead steps | fail |
| 12_05 | 4 | 6 / 6 | 0 | 3 | 3 / 12 | WG ×1 | fail |

**Success 0/5.** Mean progress 0.16 (0, 0, 0.25, 0.30, 0.25). Deaths respawn the character and reset its diamond count, so the
end-of-episode counts are lower than the peaks; the GameWorld score is the best total reached.

## Per-role behaviour (from `agent_*/interactions.jsonl`)

| task | Watergirl: key presses / legal / other-role keys / empty slots | Fireboy: key presses / legal / other-role keys / empty slots |
|---|---|---|
| 12_01 | 372 / 372 / 0 / 314 of 600 | 307 / 1 / 0 / 287 of 594 (306× `Alt`) |
| 12_02 | 765 / 605 / 0 / 99 of 600 | 13 / 0 / 0 / 581 of 594 |
| 12_03 | 475 / 382 / 36 / 244 of 600 | 371 / 144 / 191 (`s`) / 251 of 594 |
| 12_04 | 592 / 580 / 12 / 157 of 600 | 468 / 462 / 0 / 250 of 594 |
| 12_05 | 383 / 346 / 0 / 356 of 600 | 0 / 0 / 0 / 594 of 594 |

Observations:

1. **Fireboy is often inert (3/5 tasks).** In 12_02 and 12_05 the Fireboy agent emits (almost) only empty key slots;
   in 12_01 it presses `Alt` 306 times (1 legal key in 100 steps). Its distance to the door never changes in
   any of the three. Only 12_04 has a Fireboy that plays normally.
2. **Role confusion / cross-control.** Each agent sometimes presses the *other* character's keys
   (Watergirl agent: `ArrowDown`, `ArrowRight`; Fireboy agent: `s` ×191 in 12_03). The harness marks
   these key-timeline actions valid and executes them in the shared browser page, so an agent can
   move its partner (e.g. Watergirl's `ArrowRight` in 12_04 moves Fireboy). The WASD→arrow remap only
   rewrites `w/a/d` for Fireboy; `s` has no legal arrow counterpart (`ArrowDown` is not legal) and passes through.
   Off-vocabulary keys also appear (`q`, `Tab`, `Space`).
3. **No reasoning.** With the `<think>` prefill the model closes the think block immediately in
   ~all steps (3 non-empty thinks in ~1000 calls). All outputs contained a well-formed action window.
4. **Watergirl dominates progress**: diamonds come mostly from Watergirl (`w`/`a` jumping-left patterns),
   and she is also the one who dies (lava).

## Implications for SEMA

- The zero-shot baseline is essentially floor-level (0 successes); a skill stage (SFT on demos →
  milestone RL) before communication training is needed, as planned.
- Role grounding is a prerequisite: constrain per-role sampling/execution (Watergirl WASD only,
  Fireboy arrows only) — otherwise "communication" effects are confounded with cross-control.
  This matches the planned per-role action mask; it should be applied at eval time as well.
- The inert-Fireboy failure is not an output-format problem (every call parsed; `SFT_WASD_REMAP`
  already maps Fireboy's `w/a/d` to arrows) — the model outputs empty slots or non-game keys (`Alt`) as Fireboy.
  Worth checking next: replays (`replay.mp4`) for whether Fireboy is visually identified, and a
  role-swap control (same level, prompts swapped) to separate "which character" from "which keys".
