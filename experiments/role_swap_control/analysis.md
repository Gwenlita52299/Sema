# Role-swap (key-swap) control: why is Fireboy inert?

Question: in the zero-shot baseline, Fireboy often produced no usable actions. Is that about the
**character** (the model does not ground "Fireboy") or the **key vocabulary** (arrow keys)?

## Design

GameScaling-0.8B-S3 zero-shot, official GameWorld connector (`qwen_3_vl_sft`), Fireboy & Watergirl tasks
12_01–12_05, 100 steps, think on, T=1, paused clock, both roles share the weights, no communication.

| condition | Watergirl prompt | Fireboy prompt | key mapping at execution |
|---|---|---|---|
| baseline (official) | W/A/D | Up/Left/Right | official `SFT_WASD_REMAP` |
| keyswap | Up/Left/Right | W/A/D | `SEMA_KEY_SWAP=1`: w↔ArrowUp, a↔ArrowLeft, s↔ArrowDown, d↔ArrowRight |

Character identity text ("You are … controlling the Fireboy character") is unchanged; in both conditions an
agent's prompted keys move its own character. Episodes: baseline 20 (4 per task: runs `20261130-220111`,
`-224154`, `-235818`), keyswap 19 (`20261130-230156`, `20261201-084100`; one 12_02 episode lost to a
game-port collision — infra, excluded). Unit of analysis = one role in one episode.

**Inert** = fewer than 50 own-character key presses in 100 steps (< 1 per 2 steps). Conclusions hold for
thresholds 20 / 50 / 100 (pooled Fisher p = 0.0004 / 0.010 / 0.033).

## Results

| role · prompted keys | n | inert | own-character presses / episode (median) | empty 33 ms slots | partner keys / ep | peak gems / ep | dead steps / ep |
|---|---|---|---|---|---|---|---|
| Watergirl · WASD (baseline) | 20 | 2 (10%) | 360 | 50% | 9.6 | 1.50 | 2.15 |
| Watergirl · arrows (keyswap) | 19 | 4 (21%) | 378 | 47% | 40.2 | 1.47 | 2.11 |
| Fireboy · arrows (baseline) | 20 | **9 (45%)** | **148** | 65% | 13.5 | 1.10 | 0.90 |
| Fireboy · WASD (keyswap) | 19 | **1 (5%)** | **426** | 51% | 6.0 | 1.37 | 1.05 |

Tests (inert: Fisher exact; own presses: Mann-Whitney U, two-sided):

| comparison | inert | p (Fisher) | p (MWU, own presses) |
|---|---|---|---|
| Fireboy: arrows vs WASD | 9/20 vs 1/19 | **0.008** | **0.012** |
| Watergirl: arrows vs WASD | 4/19 vs 2/20 | 0.41 | 0.90 |
| pooled: arrows vs WASD | 13/39 vs 3/39 | **0.010** | 0.067 |
| arrows: Fireboy vs Watergirl | 9/20 vs 4/19 | 0.18 | 0.11 |
| WASD: Fireboy vs Watergirl | 1/19 vs 2/20 | 1.00 | 0.36 |

Interaction (logit inert ~ arrows × fireboy): arrows:fireboy coef +1.8, p = 0.21; OLS on log own presses with
task fixed effects: −1.16, p = 0.14 — direction consistent, not significant.

Episode level:

| | baseline (20) | keyswap (19) |
|---|---|---|
| successes | 0 | 0 |
| mean progress | 0.185 | 0.218 (MWU p = 0.52) |
| summed score | 44 | 47 |

Per task mean progress, baseline → keyswap: 12_01 0.25 → 0.38, 12_02 0.07 → 0.05, 12_03 0.19 → 0.31,
12_04 0.25 → 0.25, 12_05 0.17 → 0.06.

## Reading

1. **Fireboy's inertness is caused by the arrow-key prompt, not by the character.** Told W/A/D, Fireboy is
   inert in 1/19 episodes instead of 9/20 (p = 0.008) and presses ~3× more own keys. With WASD, Fireboy and
   Watergirl are indistinguishable (1/19 vs 2/20). The model grounds "you are Fireboy" fine.
2. **Arrow keys are a risk factor, not a hard failure.** Watergirl told arrows is not significantly worse than
   with WASD (4/19 vs 2/20, p = 0.41). Pooled over roles, arrow-prompted agents go inert 13/39 vs 3/39
   (p = 0.01). Fireboy looks more sensitive to arrows than Watergirl (45% vs 21%), but the interaction is not
   significant at this n.
3. Arrow-prompted agents press more of the *other* (WASD-side) keys on average (26.5 vs 7.8 per episode), i.e.
   the WASD prior leaks through — but this is driven by a few episodes and not significant (MWU p = 0.36).
4. **No task-level effect.** 0/39 successes; progress and score do not differ. Making Fireboy act does not
   by itself make the pair solve levels — the 0.8B model lacks the skill, as the baseline already showed.
5. The first single-episode round over-stated Watergirl's arrow problem (1/5 inert) and was right about Fireboy;
   with 4 episodes per cell the Fireboy effect is clear and the Watergirl effect vanishes.

## Implications for SEMA

- **Adopt a role-relative WASD action space for both agents** in SEMA's environment interface: both policies
  emit W/A/(S)/D; the env maps Fireboy's keys to arrows. This removes the main cause of Fireboy inertness and
  makes both roles use the model's native vocabulary (no extra skill needed to "learn arrows").
- Combine with the planned per-role action mask (sample only the role's legal keys) so cross-control and junk
  keys (`Alt`, `Tab`, `q`, …) are impossible by construction.
- Report the official-protocol baseline separately (GameWorld's prompts use arrows for Fireboy).
- Task success stays at 0 either way → the skill stage (SFT on demos → milestone RL) is still required before
  communication experiments.
