# SEMA action interface test: role-relative WASD + per-role action mask

Question: does SEMA's planned action interface — **both roles emit W/A/D, the env maps Fireboy's keys to
arrows, and each role's sampling is masked to its legal keys** — remove the zero-shot action-format failures
(inert Fireboy, cross-control, junk keys), and does it change task outcomes?

## Design

GameScaling-0.8B-S3 zero-shot, official GameWorld connector (`qwen_3_vl_sft`), Fireboy & Watergirl 12_01–12_05,
100 steps, think on, T = 1, paused clock, shared weights, no communication. 20 episodes (4 per task),
run `wasdmask_0p8b_s3_20261201-201629`, compared with the official baseline (20 episodes) and the key-swap
control (19 episodes) from `experiments/role_swap_control/`.

| layer | wasdmask |
|---|---|
| prompt | both roles' ACTION SPACE = W/A/D (identity text unchanged: "…controlling the Fireboy character") |
| sampling | `tools/action_grammar.py` via server `--action-keys W,A,D`: free reasoning inside `<think>`; after `</think>` decoding is constrained to `<|action_start|>0 0 0 ; G ; G ; G ; G ; G ; G<|action_end|>`, G = empty or 1–4 of W/A/D (mouse fixed at 0, whitespace runs capped) |
| execution | `SEMA_ROLE_WASD=1`: Fireboy w/a/s/d → arrows, then every slot filtered to the role's legal keys |

Mask check: **3980 / 3980** model outputs conform to the grammar; 0 cross-control and 0 junk keys executed.
Cost: ≈ 13–14 min per episode vs ≈ 8 min unconstrained (≈ 1.6×; the grammar check runs in Python per token).
The server's logged median of 5.4 s per call includes waiting for the other agent's call (one shared lock).

## Results — per role (unit = one role in one episode)

**Inert** = fewer than 50 own-character key presses in 100 steps.

| role · condition | n | inert | own presses / ep (median) | empty 33 ms slots | junk / ep | partner / ep | peak gems / ep | dead steps / ep |
|---|---|---|---|---|---|---|---|---|
| Fireboy · baseline (arrows) | 20 | 9 | 148 | 65% | 30.0 | 13.5 | 1.10 | 0.90 |
| Fireboy · keyswap (WASD) | 19 | 1 | 426 | 51% | 23.4 | 6.0 | 1.37 | 1.05 |
| **Fireboy · wasdmask** | 20 | **1** | **434** | **46%** | **0** | **0** | 1.30 | 1.70 |
| Watergirl · baseline (WASD) | 20 | 2 | 360 | 50% | 35.3 | 9.6 | 1.50 | 2.15 |
| Watergirl · keyswap (arrows) | 19 | 4 | 378 | 47% | 25.3 | 40.2 | 1.47 | 2.11 |
| **Watergirl · wasdmask** | 20 | **1** | **505** | **36%** | **0** | **0** | 1.45 | 2.10 |

Tests (Fisher exact for inert; Mann-Whitney U two-sided otherwise):

| comparison | inert | own presses | empty slots | peak gems |
|---|---|---|---|---|
| Fireboy: wasdmask vs baseline | 1/20 vs 9/20, **p = 0.008** | **p = 0.004** | **p = 0.022** | p = 0.78 |
| Fireboy: wasdmask vs keyswap | 1/20 vs 1/19, p = 1.0 | p = 0.54 | p = 0.32 | p = 0.78 |
| Watergirl: wasdmask vs baseline | 1/20 vs 2/20, p = 1.0 | **p = 0.050** | **p = 0.041** | p = 0.94 |
| Watergirl: wasdmask vs keyswap | 1/20 vs 4/19, p = 0.18 | **p = 0.042** | p = 0.13 | p = 0.86 |
| wasdmask: Fireboy vs Watergirl | 1/20 vs 1/20, p = 1.0 | p = 0.22 | p = 0.14 | — |

Inert counts by threshold (20 / 50 / 100 own presses): Fireboy baseline 7/9/9, keyswap 0/1/2, wasdmask 0/1/1;
Watergirl baseline 0/2/3, keyswap 4/4/5, wasdmask 1/1/1.

## Results — episode level

| | baseline | keyswap | wasdmask |
|---|---|---|---|
| episodes | 20 | 19 | 20 |
| successes | 0 | 0 | 0 |
| mean progress | 0.185 | 0.218 | 0.234 |
| summed score | 44 | 47 | 54 |

Mean progress per task (baseline / keyswap / wasdmask): 12_01 0.25 / 0.38 / 0.38 · 12_02 0.07 / 0.05 / 0.11 ·
12_03 0.19 / 0.31 / 0.31 · 12_04 0.25 / 0.25 / 0.31 · 12_05 0.17 / 0.06 / 0.06.
Task-adjusted OLS vs baseline: wasdmask +0.049 (p = 0.27), keyswap +0.026 (p = 0.56). wasdmask vs baseline
MWU p = 0.34.

## Reading

1. **The interface does what it was designed to do.** Fireboy goes from inert in 9/20 episodes to 1/20
   (p = 0.008), cross-control and junk keys go to exactly 0, and the two roles become statistically
   indistinguishable (1/20 vs 1/20 inert). Fireboy's gain matches the key-swap control, so it comes from the
   WASD vocabulary; the mask adds the guarantees (0 junk / 0 cross-control) on top.
2. **The mask also makes Watergirl more active.** Own presses rise (median 360 → 505, p = 0.05) and empty slots
   fall (50% → 36%, p = 0.04): probability mass that previously went to junk keys (`Alt`, `Tab`, `q`, `S`…)
   or arrows now lands on legal keys.
3. **Not a skill fix.** 0/59 successes across all conditions; progress rises slightly (0.185 → 0.234, +0.05
   task-adjusted) but not significantly, and gems per role do not change. More activity also means slightly
   more deaths for Fireboy (0.9 → 1.7 dead steps / ep, n.s.).
4. **12_05 looks cooperation-gated.** Across all 12 episodes of 12_05 (all three conditions) Fireboy moved at most
   80 px and never collected a gem — including episodes with 400–500 own key presses: he appears to be confined
   at the start of level 4 until something on Watergirl's side changes (to confirm on the replay).
   The lower 12_05 progress in keyswap / wasdmask comes from Watergirl collecting fewer gems, not from Fireboy interference. This level is a natural first test
   case for communication (a "help request" situation).

## Recommendation for SEMA

- **Adopt role-relative WASD + per-role sampling mask as the default action interface** for SEMA's skill and
  communication stages. This amends the design consensus, which planned per-role masks on each role's *native*
  keys (Watergirl WASD, Fireboy arrows): masking Fireboy to arrows would keep him in the vocabulary that makes
  him inert. Keep the identical mask on action tokens during RL so train- and eval-time action spaces match.
- Keep the official-protocol baseline as the reported zero-shot number; report the wasdmask numbers as the
  starting point of SEMA's own interface.
- Performance: move the grammar check to a precomputed token-level state machine (or run on vLLM with guided
  decoding on the GPU box) before large batch runs — the Python per-token check makes episodes ≈ 1.6× slower.
- Next experimental question is skill (SFT on demos → milestone RL), not action format; 12_05 is a candidate
  level for the first communication probes.
