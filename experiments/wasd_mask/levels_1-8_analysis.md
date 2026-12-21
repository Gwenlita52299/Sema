# Zero-shot GameScaling-0.8B-S3, levels 1–8, SEMA action interface (wasdmask)

Levels 5–8 run `wasdmask_0p8b_s3_20261202-193053` (16 episodes) added to levels 1–4 run
`wasdmask_0p8b_s3_20261201-201629` (20 episodes). Same setup as `analysis.md`: both roles emit W/A/D under the
sampling-time action grammar, Fireboy mapped to arrows, 100 steps, think on, T = 1, paused clock, deaths
respawn (death-ends-episode not implemented yet), no communication, 4 episodes per task.

Levels 5–8 use SEMA-defined tasks 12_06–12_09 (`configs/gameworld/tasks/`; the official release stops at
12_05 = level 4). Targets = all role diamonds in the level file: L5 7/7, L6 8/8, L8 4/5 (Fireboy/Watergirl);
L7 has no role diamonds, so 12_08 has no score target and succeeds only if the level is completed.
Checks: game state reported the requested level at every step; 3184 / 3184 outputs matched the grammar.

## Results

**0 / 36 successes over levels 1–8.** Per task (means over 4 episodes; door gain = how much closer to its exit
a character ever got, px, median):

| task | level | score / target | progress | gems FB / WG | dead steps FB / WG | door gain FB / WG |
|---|---|---|---|---|---|---|
| 12_01 | 1 | 0.75 / 2 | 0.38 | 0.75 / 0 | 2.0 / 2.5 | 466 / 329 |
| 12_02 | 1 | 0.75 / 7 | 0.11 | 0.75 / 0 | 1.0 / 2.0 | 467 / 330 |
| 12_03 | 2 | 5.0 / 16 | 0.31 | 2.25 / 3.0 | 1.75 / 3.0 | 112 / 111 |
| 12_04 | 3 | 6.25 / 20 | 0.31 | 2.75 / 3.5 | 3.75 / 3.0 | 209 / 200 |
| 12_05 | 4 | 0.75 / 12 | 0.06 | 0 / 0.75 | 0 / 0 | 0.5 / 365 |
| 12_06 | 5 | 0 / 14 | 0 | 0 / 0 | 0 / 0 | 144 / 194 |
| 12_07 | 6 | 0 / 16 | 0 | 0 / 0 | 3.5 / 6.5 | 75 / 62 |
| 12_08 | 7 | – (complete level) | – | – | 0 / 0.25 | 123 / 106 |
| 12_09 | 8 | 1.5 / 9 | 0.17 | 1.0 / 0.75 | 1.0 / 1.0 | 264 / 240 |

| block | episodes | with ≥ 1 gem | gems / episode | mean progress (excl. L7) |
|---|---|---|---|---|
| levels 1–4 | 20 | 15 | 2.75 | 0.234 |
| levels 5–8 | 16 | 4 | 0.44 | 0.056 |

Per role, the interface behaves the same on the harder levels: inert (< 50 own presses) 0/16 for both roles on
levels 5–8 vs 1/20 each on levels 1–4; own presses per episode (median) Fireboy 404 vs 435 (MWU p = 0.74),
Watergirl 428 vs 505 (p = 0.39); empty slots 45% / 39% vs 46% / 36%; 0 cross-control, 0 junk keys.

## Reading

1. **Agents stay active; skill collapses.** Activity and action validity are unchanged from levels 1–4, but gems
   drop from 2.75 to 0.44 per episode and only level 8 yields any. The failure on levels 5–8 is game skill,
   not the action interface.
2. **Level 5 looks mechanism-gated.** Both characters stop at the same point in all 4 episodes (Fireboy door gain
   144 px in 3/4, Watergirl 192–196 px in 4/4, moved ≤ 210 px, no deaths). The level has 3 levers, 3 moving
   platforms and a pulley; the consistent stop is what an unsolved lever/platform gate would produce
   (hypothesis — check `replay.mp4`). Like 12_05 (level 4), a natural probe level for help-request messages.
3. **Level 6 is a hazard level.** No mechanisms in the level file; agents die repeatedly near the start
   (3.5 / 6.5 dead steps per episode) and never get past ~75 px. Communication cannot help much here; this is
   pure platforming skill.
4. **Level 7 (no gems) is never completed**; door gains are small except one Watergirl run (500 px).

## Implications for SEMA

- The zero-shot baseline for 0.8B-S3 is complete on levels 1–8 (2B-S3 deferred): floor performance, 0 / 36.
  Stage 0 skill training is a prerequisite for any communication experiment.
- Levels split into types that matter for SEMA's design: **mechanism-gated** (L4, L5 — where a partner's action
  unblocks you; candidate levels for NEED/DO messages) vs **hazard platforming** (L6 — skill only). The planned
  stuck-point sidecar should record this type per stuck point.
- Demo recording for Stage 0 should cover the gate mechanics of L4–L5 and the hazard routes of L6, since those
  are where zero-shot play stops.
