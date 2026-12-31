# Stage 0.5: Teachers and Delta J_oracle (`strict-v3.3`)

- Mech I is a description since 2026-12-31: no threshold, no result. Its metric: Active-Budget Win Rate `J_mech1 = I[win & (T - tau) <= B_L]` (`tau in {0, 80}`, fixed `H_L`).
- Primary Mech II metric: Paired Win Rate on one fog-separated group `g*` (`configs/mech2_groups.json`), whose operator does not see its gates.
- `strong no-comm`: per-level winner of `{no_comm_gru, no_comm_mlp}` on disjoint selection seeds; `cut`: zero-delivery counterfactual.

## Gates (`ARCHITECTURE_V3 §7`)

| gate | result |
|---|---|
| teacher wins >= 90% on every training level (nominal) | FAIL |
| teacher mean win rate >= 90% (nominal) | PASS |
| levels 1-8 all won | FAIL |
| Delta J over max(no-comm, 50%) on the frozen real-conflict levels, mech2 (>= 4 levels, >= +25%, CI above 0) | FAIL |
| Zero orphan messages (strict-v3.3 orphan_rate == 0.0) | PASS |
| Equal family training budgets & seeds | PASS |
| Silent controls low chatter (<= 0.5 msgs/ep) | PASS |

Final test seeds opened once, 2026-12-31T23:06:39+00:00, commit `c66884b`, 128 pairs per level and mechanism; cut short and continued: 2026-12-31T23:07:46+00:00. Report made again from the same games on 2026-12-31T23:47:33+00:00, commit `379b4d2`.

Levels chosen beforehand as real conflicts (`conflict_set.json`). Delta J = stronger family with a channel - max(stronger family without one, 50%). The number of levels (6 -> 4) and this baseline were changed on 2026-12-31 (UTC), after a pilot on five levels had been seen and before the final test seeds were opened. `plain` is the computation used before, without the 50%; it decides nothing.

| mechanism | levels | delta J | 95% CI | result | plain delta J | 95% CI | would be |
|---|---|--:|---|---|--:|---|---|
| mech2 | 5: [15, 17, 21, 27, 31] | +0.253 | [-0.113, +0.470] | FAIL | +0.369 | [+0.191, +0.494] | PASS |

| level | with channel | without | delta J | plain |
|--:|---|---|--:|--:|
| 15 | oracle_comm_gru 0.035 | no_comm_gru 0.004 | -0.465 | +0.031 |
| 17 | oracle_comm_gru 0.988 | no_comm_gru 0.488 | +0.488 | +0.500 |
| 21 | oracle_comm_gru 0.965 | no_comm_gru 0.605 | +0.359 | +0.359 |
| 27 | oracle_comm_gru 0.992 | no_comm_gru 0.477 | +0.492 | +0.516 |
| 31 | oracle_comm_gru 0.891 | no_comm_mlp 0.453 | +0.391 | +0.438 |

Only levels on which both teachers win >= 90% of the undisturbed games, decides nothing: 2 [21, 27], delta J +0.426 [+0.332, +0.496].

Not to be used to produce data (undisturbed games won < 90%): L1 no_comm_gru 0.773, oracle_comm_gru 0.617, oracle_comm_gru cut 0.633; L2 no_comm_gru 0.891, oracle_comm_gru 0.836, oracle_comm_gru cut 0.852, no_comm_mlp 0.797; L8 oracle_comm 0.781, oracle_comm cut 0.781, no_comm_gru 0.000, oracle_comm_gru 0.633, oracle_comm_gru cut 0.516, no_comm_mlp 0.883; L9 oracle_comm_gru cut 0.000; L15 no_comm_gru 0.023, oracle_comm_gru 0.000, oracle_comm_gru cut 0.000; L16 oracle_comm_gru cut 0.867; L17 oracle_comm_gru 0.844, oracle_comm_gru cut 0.445; L19 no_comm_gru 0.617, oracle_comm_gru 0.586, oracle_comm_gru cut 0.547; L21 oracle_comm_gru cut 0.828; L23 oracle_comm 0.859, oracle_comm cut 0.867, no_comm_gru 0.859, oracle_comm_gru 0.867, oracle_comm_gru cut 0.680; L24 oracle_comm 0.844, oracle_comm cut 0.867, no_comm_gru 0.883, oracle_comm_gru 0.898, oracle_comm_gru cut 0.844; L27 oracle_comm_gru cut 0.820; L28 oracle_comm 0.883, oracle_comm cut 0.883, no_comm_gru 0.852, oracle_comm_gru 0.891, oracle_comm_gru cut 0.750, no_comm_mlp 0.898; L30 oracle_comm cut 0.867, oracle_comm_gru cut 0.867; L31 oracle_comm 0.828, oracle_comm cut 0.844, no_comm_gru 0.898, oracle_comm_gru 0.797, oracle_comm_gru cut 0.742.

- **Protocol Orphan Audit**: `0 / 363283` (`orphan_rate = 0.0000%`)
- **4-Family Fairness Audit**: `PASS`
- **PPO gradient steps, all levels** (same env steps and KL stop rule; not forced equal): `{'oracle_comm': 249222, 'no_comm_gru': 175492, 'oracle_comm_gru': 172283, 'no_comm_mlp': 255498}`

## Tiered Summary (Paired Bootstrap 95% CIs)

| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |
|---|--:|--:|--:|--:|---|--:|--:|--:|
| none · cooperative | 20 | 0.932 | 0.948 | -0.017 | [-0.052, +0.012] | 0.867 | 31.39 | 0.0% |
| none · controls | 4 | 0.990 | 1.000 | -0.010 | [-0.033, +0.000] | 0.990 | 0.00 | 0.0% |
| mech1 · structural_conflict | 16 | 0.411 | 0.420 | -0.009 | [-0.174, +0.164] | 0.282 | 30.76 | 0.0% |
| mech1 · latch_only | 4 | 0.256 | 0.202 | +0.054 | [-0.096, +0.264] | 0.001 | 15.49 | 0.0% |
| mech1 · cooperative | 20 | 0.380 | 0.376 | +0.004 | [-0.131, +0.143] | 0.226 | 27.71 | 0.0% |
| mech1 · controls | 4 | 0.884 | 0.988 | -0.104 | [-0.319, +0.004] | 0.884 | 0.00 | 0.0% |
| mech2 · structural_conflict | 19 | 0.654 | 0.577 | +0.077 | [-0.020, +0.182] | 0.473 | 28.32 | 0.0% |
| mech2 · no_fog_group | 1 | 0.969 | 0.961 | +0.008 | [-0.031, +0.047] | 0.977 | 12.86 | 0.0% |
| mech2 · cooperative | 20 | 0.670 | 0.596 | +0.073 | [-0.024, +0.170] | 0.498 | 27.55 | 0.0% |
| mech2 · controls | 4 | 0.979 | 1.000 | -0.021 | [-0.066, +0.000] | 0.979 | 0.00 | 0.0% |

## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)

| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mech1 · structural_conflict | 16 | 0.411 | 0.420 | -0.009 | 0.490 | 0.540 | +7.8 | -9.5 | 0.453 | 0.496 |
| mech1 · latch_only | 4 | 0.256 | 0.202 | +0.054 | 0.296 | 0.488 | +56.5 | +42.2 | 0.272 | 0.369 |
| mech1 · cooperative | 20 | 0.380 | 0.376 | +0.004 | 0.451 | 0.529 | +19.3 | +1.5 | 0.417 | 0.471 |
| mech1 · controls | 4 | 0.884 | 0.988 | -0.104 | 0.967 | 0.990 | -2.4 | -15.1 | 0.929 | 0.989 |

## Per-Level Breakdown

Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds). `时限不足`: B_L < P90 of `view`.

| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech1, fixed H | ΔJ mech2 | msgs (m1/m2) |
|--:|---|--:|---|---|---|--:|--:|--:|--:|
| 1 | m1,m2,时限不足 | 270 | 0.91* / 0.62 / 0.98* / 0.77 / 0.98 | 0.02* / 0.09 / 0.27* / 0.13 / 0.02 | 0.66 / 0.91* / 0.85 / 0.95* / 0.46 | -0.24 | -0.32 | -0.03 | 27.8/19.9 |
| 2 | m1,m2 | 189 | 0.95* / 0.84 / 0.80 / 0.89* / 0.96 | 0.02* / 0.52 / 0.61 / 0.61* / 0.00 | 0.36 / 0.68* / 0.67* / 0.66 / 0.63 | -0.59 | -0.54 | +0.00 | 30.7/28.1 |
| 3 | ctrl | 118 | 1.00* / 0.99 / 1.00 / 1.00* / 1.00 | 1.00* / 0.99 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | +0.00 | 0.0/0.0 |
| 4 | m1,m2 | 220 | 0.94 / 0.98* / 1.00 / 0.98* / 1.00 | 0.89 / 0.97* / 0.18 / 0.76* / 0.40 | 0.82 / 0.88* / 0.76 / 0.94* / 0.85 | +0.21 | +0.03 | -0.06 | 13.5/11.6 |
| 5 | m1,no-fog | 142 | 0.97* / 0.94 / 0.96 / 0.96* / 0.96 | 0.00* / 0.00 / 0.00 / 0.00* / 0.00 | 0.97* / 0.97 / 0.96 / 0.96* / 0.98 | +0.00 | +0.00 | +0.01 | 7.3/12.9 |
| 6 | ctrl | 148 | 0.96* / 1.00 / 0.96 / 1.00* / 0.96 | 0.54* / 0.00 / 0.54 / 0.96* / 0.54 | 0.91* / 0.00 / 0.91 / 1.00* / 0.91 | -0.42 | -0.09 | -0.09 | 0.0/0.0 |
| 7 | m1,m2 | 182 | 0.99 / 0.98* / 0.99 / 0.91* / 0.98 | 0.83 / 0.97* / 0.61 / 0.95* / 0.93 | 0.99 / 1.00* / 1.00* / 0.99 / 1.00 | +0.02 | +0.00 | +0.00 | 16.4/13.7 |
| 8 | m1,m2,时限不足 | 370 | 0.78 / 0.63* / 0.88* / 0.00 / 0.52 | 0.00 / 0.83* / 0.00* / 0.91 / 0.62 | 0.00 / 0.50* / 0.00 / 0.62* / 0.61 | +0.83 | +0.93 | -0.12 | 23.9/24.7 |
| 9 | latch,m2 | 220 | 1.00 / 0.99* / 0.98 / 0.95* / 0.00 | 0.96 / 1.00* / 0.71 / 0.64* / 0.00 | 0.49* / 0.00 / 0.50 / 0.48* / 0.48 | +0.36 | +0.03 | +0.00 | 4.6/2.5 |
| 11 | m1,m2 | 248 | 0.97 / 1.00* / 0.99 / 0.99* / 0.99 | 0.03 / 0.44* / 0.30 / 0.25* / 0.00 | 0.48* / 0.46 / 0.46 / 0.50* / 0.46 | +0.18 | -0.22 | -0.02 | 49.8/33.2 |
| 12 | ctrl | 64 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | +0.00 | 0.0/0.0 |
| 15 | m1,m2 | 543 | 0.96* / 0.00 / 0.97* / 0.02 / 0.95 | 0.00* / 0.00 / 0.00* / 0.00 / 0.00 | 0.00 / 0.04* / 0.00 / 0.00* / 0.00 | +0.00 | +0.00 | +0.03 | 86.5/119.4 |
| 16 | latch,m2 | 449 | 0.98* / 0.91 / 0.98 / 0.97* / 0.95 | 0.00* / 0.22 / 0.02 / 0.03* / 0.00 | 0.46 / 0.53* / 0.46 / 0.48* / 0.42 | -0.02 | -0.07 | +0.05 | 20.4/28.8 |
| 17 | latch,m2 | 234 | 0.98* / 0.84 / 0.96 / 0.96* / 0.97 | 0.00* / 0.88 / 0.00 / 0.14* / 0.00 | 0.80 / 0.99* / 0.35 / 0.49* / 0.38 | -0.13 | -0.79 | +0.50 | 16.8/28.9 |
| 19 | m1,m2 | 318 | 0.95* / 0.59 / 0.94* / 0.62 / 0.95 | 0.00* / 0.00 / 0.00* / 0.00 / 0.00 | 0.00 / 0.25* / 0.00 / 0.29* / 0.00 | +0.00 | +0.00 | -0.03 | 28.0/14.1 |
| 20 | m1,m2 | 178 | 0.99* / 0.99 / 0.99 / 1.00* / 1.00 | 0.71* / 1.00 / 0.94 / 0.98* / 0.95 | 0.97 / 1.00* / 1.00* / 0.99 / 0.99 | -0.27 | -0.05 | +0.00 | 48.0/23.6 |
| 21 | m1,m2 | 148 | 1.00* / 0.94 / 0.99 / 1.00* / 1.00 | 0.96* / 0.96 / 0.94 / 0.99* / 0.89 | 0.97 / 0.96* / 0.51 / 0.61* / 0.49 | -0.02 | -0.00 | +0.36 | 7.7/19.3 |
| 23 | m1,m2 | 426 | 0.86* / 0.87 / 0.95* / 0.86 / 0.87 | 0.00* / 0.00 / 0.00* / 0.03 / 0.00 | 0.20 / 0.39* / 0.14* / 0.03 / 0.39 | +0.00 | +0.00 | +0.25 | 41.5/45.4 |
| 24 | m1,m2 | 243 | 0.84 / 0.90* / 0.95* / 0.88 / 0.84 | 0.00 / 0.03* / 0.03* / 0.59 / 0.02 | 0.49* / 0.33 / 0.39 / 0.92* / 0.13 | +0.00 | +0.03 | -0.43 | 30.6/17.5 |
| 26 | ctrl | 103 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 0.99* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | +0.00 | 0.0/0.0 |
| 27 | m1,m2 | 261 | 0.95 / 0.95* / 0.95* / 0.98 / 0.82 | 0.02 / 0.81* / 0.53* / 0.40 / 0.22 | 0.50 / 0.99* / 0.49 / 0.48* / 0.50 | +0.28 | -0.01 | +0.52 | 18.4/26.1 |
| 28 | latch,m2 | 243 | 0.88* / 0.89 / 0.90* / 0.85 / 0.88 | 0.02* / 0.00 / 0.00* / 0.00 / 0.00 | 0.47* / 0.38 / 0.47 / 0.47* / 0.47 | +0.02 | +0.06 | +0.00 | 20.2/28.6 |
| 30 | m1,m2 | 205 | 0.93* / 0.98 / 1.00 / 0.95* / 0.87 | 0.02* / 0.00 / 0.21 / 0.69* / 0.00 | 0.50* / 0.05 / 0.40 / 0.49* / 0.36 | -0.68 | -0.82 | +0.00 | 32.7/24.1 |
| 31 | m1,m2 | 276 | 0.83* / 0.80 / 0.92 / 0.90* / 0.84 | 0.80* / 0.86 / 0.66 / 0.66* / 0.45 | 0.47 / 0.89* / 0.45* / 0.43 / 0.35 | +0.14 | +0.17 | +0.44 | 29.4/28.7 |
