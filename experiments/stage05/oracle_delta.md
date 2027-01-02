# Stage 0.5: Teachers and Delta J_oracle (`strict-v3.3`)

- Mech I is a description since 2026-12-31: no threshold, no result. Its metric: Active-Budget Win Rate `J_mech1 = I[win & (T - tau) <= B_L]` (`tau in {0, 80}`, fixed `H_L`).
- Primary Mech II metric: Paired Win Rate on one fog-separated group `g*` (`configs/mech2_groups.json`), whose operator does not see its gates.
- `strong no-comm`: per-level winner of `{no_comm_gru, no_comm_mlp}` on disjoint selection seeds; `cut`: zero-delivery counterfactual.

## Gates (`ARCHITECTURE_V3 §7`)

| gate | result |
|---|---|
| teacher wins >= 90% on every training level (nominal) | PASS |
| teacher mean win rate >= 90% (nominal) | PASS |
| levels 1-8 all won | PASS |
| Delta J over max(no-comm, 50%) on the frozen real-conflict levels, mech2 (>= 4 levels, >= +25%, CI above 0) | FAIL |
| Zero orphan messages (strict-v3.3 orphan_rate == 0.0) | PASS |
| Equal family training budgets & seeds | PASS |
| Silent controls low chatter (<= 0.5 msgs/ep) | PASS |

Final test seeds opened once, 2027-01-02T11:46:14+00:00, commit `9044349`, 128 pairs per level and mechanism; cut short and continued: no.

Levels chosen beforehand as real conflicts (`conflict_set.json`). Delta J = stronger family with a channel - max(stronger family without one, 50%). The number of levels (6 -> 4) and this baseline were changed on 2026-12-31 (UTC), after a pilot on five levels had been seen and before the final test seeds were opened. `plain` is the computation used before, without the 50%; it decides nothing.

| mechanism | levels | delta J | 95% CI | result | plain delta J | 95% CI | would be |
|---|---|--:|---|---|--:|---|---|
| mech2 | 5: [15, 17, 21, 27, 31] | +0.252 | [-0.128, +0.467] | FAIL | +0.359 | [+0.176, +0.471] | PASS |

| level | with channel | without | delta J | plain |
|--:|---|---|--:|--:|
| 15 | oracle_comm 0.000 | no_comm_gru 0.000 | -0.500 | +0.000 |
| 17 | oracle_comm_gru 0.949 | no_comm_gru 0.496 | +0.449 | +0.453 |
| 21 | oracle_comm_gru 0.988 | no_comm_mlp 0.539 | +0.449 | +0.449 |
| 27 | oracle_comm 0.988 | no_comm_gru 0.500 | +0.488 | +0.488 |
| 31 | oracle_comm_gru 0.871 | no_comm_gru 0.465 | +0.371 | +0.406 |

Only levels on which both teachers win >= 90% of the undisturbed games, decides nothing: 5 [15, 17, 21, 27, 31], delta J +0.252 [-0.128, +0.467].

Not to be used to produce data (undisturbed games won < 90%): L8 oracle_comm_gru 0.805; L19 no_comm_gru 0.883; L23 oracle_comm_gru 0.898; L28 no_comm_gru 0.867; L31 oracle_comm 0.898.

- **Protocol Orphan Audit**: `0 / 332675` (`orphan_rate = 0.0000%`)
- **4-Family Fairness Audit**: `PASS`
- **PPO gradient steps, all levels** (same env steps and KL stop rule; not forced equal): `{'oracle_comm': 514022, 'no_comm_gru': 366797, 'oracle_comm_gru': 359677, 'no_comm_mlp': 523467}`

## Tiered Summary (Paired Bootstrap 95% CIs)

| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |
|---|--:|--:|--:|--:|---|--:|--:|--:|
| none · cooperative | 20 | 0.964 | 0.973 | -0.009 | [-0.025, +0.007] | 0.897 | 24.42 | 0.0% |
| none · controls | 4 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech1 · structural_conflict | 16 | 0.562 | 0.586 | -0.025 | [-0.158, +0.065] | 0.305 | 24.99 | 0.0% |
| mech1 · latch_only | 4 | 0.802 | 0.510 | +0.292 | [+0.223, +0.354] | 0.188 | 10.06 | 0.0% |
| mech1 · cooperative | 20 | 0.610 | 0.571 | +0.038 | [-0.078, +0.132] | 0.281 | 22.01 | 0.0% |
| mech1 · controls | 4 | 0.900 | 1.000 | -0.100 | [-0.294, +0.000] | 0.900 | 0.00 | 0.0% |
| mech2 · structural_conflict | 19 | 0.729 | 0.595 | +0.134 | [+0.046, +0.233] | 0.438 | 31.45 | 0.0% |
| mech2 · no_fog_group | 1 | 0.984 | 1.000 | -0.016 | [-0.039, +0.000] | 0.984 | 17.66 | 0.0% |
| mech2 · cooperative | 20 | 0.742 | 0.615 | +0.127 | [+0.042, +0.220] | 0.465 | 30.76 | 0.0% |
| mech2 · controls | 4 | 0.996 | 1.000 | -0.004 | [-0.016, +0.000] | 0.996 | 0.00 | 0.0% |

## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)

| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mech1 · structural_conflict | 16 | 0.562 | 0.586 | -0.025 | 0.657 | 0.716 | -11.1 | -26.4 | 0.625 | 0.674 |
| mech1 · latch_only | 4 | 0.802 | 0.510 | +0.292 | 0.933 | 0.811 | -43.1 | -9.8 | 0.881 | 0.640 |
| mech1 · cooperative | 20 | 0.610 | 0.571 | +0.038 | 0.712 | 0.735 | -18.7 | -22.5 | 0.676 | 0.668 |
| mech1 · controls | 4 | 0.900 | 1.000 | -0.100 | 0.997 | 1.000 | -14.4 | -19.8 | 0.967 | 1.000 |

## Per-Level Breakdown

Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds). `时限不足`: B_L < P90 of `view`.

| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech1, fixed H | ΔJ mech2 | msgs (m1/m2) |
|--:|---|--:|---|---|---|--:|--:|--:|--:|
| 1 | m1,m2,时限不足 | 270 | 0.97 / 0.93* / 0.98 / 0.97* / 0.48 | 0.82 / 0.89* / 0.44 / 0.88* / 0.25 | 0.84 / 0.95* / 0.95* / 0.92 / 0.77 | +0.02 | +0.02 | +0.00 | 21.1/20.1 |
| 2 | m1,m2 | 189 | 0.97 / 0.92* / 0.98* / 0.91 / 0.94 | 0.32 / 0.52* / 0.65* / 0.49 / 0.52 | 0.85* / 0.68 / 0.78* / 0.41 / 0.68 | -0.13 | -0.21 | +0.07 | 26.6/29.0 |
| 3 | ctrl | 118 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 0.99* / 0.99 / 0.99 / 1.00* / 0.99 | 0.98* / 1.00 / 0.98 / 1.00* / 0.98 | -0.01 | -0.01 | -0.02 | 0.0/0.0 |
| 4 | m1,m2 | 220 | 0.99* / 0.97 / 1.00 / 0.98* / 0.98 | 0.96* / 0.99 / 0.52 / 0.77* / 0.13 | 0.91 / 0.91* / 0.85 / 0.98* / 0.71 | +0.19 | +0.09 | -0.06 | 18.0/13.1 |
| 5 | m1,no-fog | 142 | 1.00 / 0.99* / 1.00 / 0.98* / 0.92 | 0.00 / 0.46* / 0.09 / 0.25* / 0.00 | 0.88 / 0.98* / 0.91 / 1.00* / 0.98 | +0.21 | -0.08 | -0.02 | 16.8/17.7 |
| 6 | ctrl | 148 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | +0.00 | 0.0/0.0 |
| 7 | m1,m2 | 182 | 1.00 / 0.98* / 0.95 / 1.00* / 0.98 | 0.83 / 0.99* / 0.75 / 0.98* / 0.92 | 0.99* / 0.99 / 0.99 / 1.00* / 0.99 | +0.01 | +0.00 | -0.01 | 17.3/16.2 |
| 8 | m1,m2,时限不足 | 370 | 0.98* / 0.80 / 1.00 / 0.95* / 0.99 | 0.00* / 0.71 / 0.00 / 0.87* / 0.00 | 0.00 / 0.51* / 0.00 / 0.48* / 0.48 | -0.87 | -0.96 | +0.02 | 23.0/47.1 |
| 9 | latch,m2 | 220 | 0.98 / 0.97* / 0.99 / 1.00* / 0.99 | 0.96 / 0.84* / 0.50 / 0.48* / 0.44 | 0.51* / 0.49 / 0.50 / 0.50* / 0.52 | +0.36 | +0.04 | +0.01 | 2.4/2.7 |
| 11 | m1,m2 | 248 | 1.00 / 1.00* / 1.00 / 1.00* / 0.98 | 0.30 / 0.50* / 0.18 / 0.45* / 0.00 | 0.47 / 0.49* / 0.35 / 0.48* / 0.07 | +0.05 | -0.03 | +0.00 | 28.8/58.5 |
| 12 | ctrl | 64 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | +0.00 | 0.0/0.0 |
| 15 | m1,m2 | 543 | 0.98* / 0.99 / 0.96* / 0.98 / 0.90 | 0.00* / 0.00 / 0.00* / 0.00 / 0.00 | 0.00* / 0.00 / 0.00 / 0.00* / 0.00 | +0.00 | +0.00 | +0.00 | 37.9/102.6 |
| 16 | latch,m2 | 449 | 0.98* / 0.95 / 0.98* / 0.98 / 0.80 | 0.88* / 0.85 / 0.57* / 0.01 / 0.29 | 0.97* / 0.96 / 0.58* / 0.50 / 0.02 | +0.31 | +0.32 | +0.39 | 7.3/20.6 |
| 17 | latch,m2 | 234 | 0.98 / 0.98* / 0.98 / 0.98* / 0.98 | 0.00 / 0.61* / 0.00 / 0.32* / 0.02 | 0.45 / 0.95* / 0.48 / 0.50* / 0.48 | +0.29 | +0.06 | +0.45 | 14.1/33.2 |
| 19 | m1,m2 | 318 | 0.99 / 0.91* / 0.94* / 0.88 / 0.85 | 0.00 / 0.00* / 0.00* / 0.00 / 0.00 | 0.00 / 0.07* / 0.00 / 0.03* / 0.00 | +0.00 | +0.00 | +0.05 | 30.2/70.9 |
| 20 | m1,m2 | 178 | 0.98* / 1.00 / 0.99* / 0.98 / 0.99 | 0.97* / 0.97 / 0.98* / 0.99 / 0.95 | 1.00 / 1.00* / 0.98 / 1.00* / 1.00 | -0.01 | -0.02 | +0.00 | 31.3/21.3 |
| 21 | m1,m2 | 148 | 0.94 / 0.95* / 1.00 / 1.00* / 0.90 | 0.96 / 0.96* / 0.95 / 0.95* / 0.99 | 0.94 / 0.99* / 0.54* / 0.48 / 0.49 | +0.02 | +0.00 | +0.45 | 8.1/16.6 |
| 23 | m1,m2 | 426 | 0.96* / 0.90 / 0.94* / 0.95 / 0.93 | 0.00* / 0.00 / 0.00* / 0.00 / 0.00 | 0.40* / 0.29 / 0.49* / 0.38 / 0.00 | +0.00 | +0.00 | -0.09 | 46.4/16.1 |
| 24 | m1,m2 | 243 | 0.98 / 0.91* / 0.95 / 0.95* / 0.88 | 0.03 / 0.09* / 0.00 / 0.04* / 0.04 | 0.27 / 0.52* / 0.30 / 0.53* / 0.48 | +0.04 | +0.24 | -0.01 | 29.1/9.2 |
| 26 | ctrl | 103 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 0.61* / 0.86 / 0.61 / 1.00* / 0.61 | 1.00* / 0.97 / 1.00 / 1.00* / 1.00 | -0.39 | +0.00 | +0.00 | 0.0/0.0 |
| 27 | m1,m2 | 261 | 0.94 / 0.98* / 1.00 / 0.98* / 0.55 | 0.79 / 0.91* / 0.40 / 0.82* / 0.29 | 0.99* / 0.99 / 0.50 / 0.50* / 0.49 | +0.10 | -0.02 | +0.49 | 19.4/23.8 |
| 28 | latch,m2 | 243 | 0.91* / 0.96 / 0.95* / 0.87 / 0.91 | 0.87* / 0.89 / 0.66* / 0.75 / 0.00 | 0.88 / 0.94* / 0.43 / 0.52* / 0.30 | +0.20 | +0.07 | +0.43 | 16.4/27.1 |
| 30 | m1,m2 | 205 | 0.96 / 0.99* / 0.99 / 0.99* / 0.98 | 0.56 / 0.93* / 0.15 / 0.98* / 0.80 | 0.24 / 0.95* / 0.65 / 0.99* / 0.55 | -0.05 | -0.02 | -0.04 | 26.1/14.7 |
| 31 | m1,m2 | 276 | 0.90 / 0.98* / 0.96 / 0.92* / 0.98 | 0.54 / 0.80* / 0.61 / 0.77* / 0.00 | 0.53 / 0.87* / 0.43 / 0.46* / 0.29 | +0.03 | +0.05 | +0.41 | 19.8/54.6 |
