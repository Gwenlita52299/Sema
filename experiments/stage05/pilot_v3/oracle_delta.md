# Stage 0.5: Teachers and Delta J_oracle (`strict-v3`)

- Primary Mech I metric: Active-Budget Win Rate `J_mech1 = I[win & (T - tau) <= B_L]` (`tau in {0, 80}`, fixed `H_L`).
- Primary Mech II metric: Paired Win Rate on single maximally fog-separated group `g*` (`min_dist > 192px` at `R = 6`).
- `strong no-comm`: per-level winner of `{no_comm_gru, no_comm_mlp}` on disjoint selection seeds; `cut`: zero-delivery counterfactual.

## Gates (`ARCHITECTURE_V3 §7`)

| gate | result |
|---|---|
| teacher wins >= 90% on every training level (nominal) | FAIL |
| teacher mean win rate >= 90% (nominal) | FAIL |
| levels 1-8 all won | FAIL |
| Delta J_oracle >= +25% mech1 (structural active-budget) | FAIL |
| Delta J_oracle >= +25% mech2 (structural fog-separated) | FAIL |
| Zero orphan messages (strict-v3 orphan_rate == 0.0) | PASS |
| Equal family training budgets & seeds | PASS |
| Silent controls low chatter (<= 0.5 msgs/ep) | FAIL |

- **Protocol Orphan Audit**: `0 / 12328` (`orphan_rate = 0.0000%`)
- **4-Family Fairness Audit**: `PASS`

## Tiered Summary (Paired Bootstrap 95% CIs)

| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |
|---|--:|--:|--:|--:|---|--:|--:|--:|
| none · cooperative | 7 | 0.906 | 0.960 | -0.054 | [-0.134, +0.009] | 0.835 | 8.33 | 0.0% |
| none · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech1 · structural_conflict | 4 | 0.945 | 0.730 | +0.215 | [-0.016, +0.566] | 0.637 | 20.13 | 0.0% |
| mech1 · latch_only | 3 | 0.911 | 0.859 | +0.052 | [-0.052, +0.146] | 0.646 | 6.59 | 0.0% |
| mech1 · cooperative | 7 | 0.931 | 0.786 | +0.145 | [+0.002, +0.364] | 0.641 | 14.33 | 0.0% |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech2 · structural_conflict | 7 | 0.799 | 0.759 | +0.040 | [-0.056, +0.167] | 0.676 | 9.02 | 0.0% |
| mech2 · cooperative | 7 | 0.799 | 0.759 | +0.040 | [-0.056, +0.167] | 0.676 | 9.02 | 0.0% |
| mech2 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |

## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)

| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mech1 · structural_conflict | 4 | 0.945 | 0.730 | +0.215 | 0.965 | 0.801 | -37.1 | -29.4 | 0.955 | 0.759 |
| mech1 · latch_only | 3 | 0.911 | 0.859 | +0.052 | 0.953 | 0.901 | -52.3 | -55.3 | 0.935 | 0.872 |
| mech1 · cooperative | 7 | 0.931 | 0.786 | +0.145 | 0.960 | 0.844 | -43.6 | -40.5 | 0.946 | 0.807 |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | 1.000 | 1.000 | -114.0 | -114.2 | 1.000 | 1.000 |

## Per-Level Breakdown

Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds).

| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech2 | msgs (m1/m2) |
|--:|---|--:|---|---|---|--:|--:|--:|
| 1 | m1,m2 | 252 | 0.94* / 0.31 / 0.94* / 0.22 / 0.38 | 0.92* / 0.77 / 0.19* / 0.44 / 0.02 | 1.00* / 0.88 / 0.64* / 0.94 / 0.33 | +0.73 | +0.36 | 19.5/9.0 |
| 3 | ctrl | 219 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | 0.0/0.0 |
| 4 | m1,m2 | 183 | 1.00 / 0.97* / 1.00 / 1.00* / 0.97 | 0.48 / 0.92* / 0.12 / 0.77* / 0.69 | 0.69 / 0.83* / 0.81 / 0.97* / 0.84 | +0.16 | -0.14 | 23.3/11.9 |
| 9 | latch,m2 | 221 | 0.91 / 1.00* / 0.88 / 0.97* / 0.91 | 0.97 / 1.00* / 0.53 / 0.86* / 0.20 | 0.50 / 0.48* / 0.47 / 0.48* / 0.41 | +0.14 | +0.00 | 2.1/2.6 |
| 17 | latch,m2 | 309 | 0.97 / 0.91* / 0.97 / 0.94* / 0.97 | 0.81 / 0.98* / 0.98 / 0.94* / 0.94 | 0.42 / 0.55* / 0.53 / 0.50* / 0.39 | +0.05 | +0.05 | 11.6/13.4 |
| 21 | m1,m2 | 154 | 0.97 / 0.94* / 1.00 / 1.00* / 0.94 | 0.95 / 0.97* / 0.97 / 0.98* / 0.98 | 0.97 / 0.95* / 0.89 / 0.94* / 0.98 | -0.02 | +0.02 | 26.2/12.0 |
| 24 | m1,m2 | 272 | 0.75* / 0.88 / 0.78 / 0.97* / 0.84 | 0.97* / 0.88 / 0.92 / 0.98* / 0.86 | 0.92* / 0.95 / 0.83 / 0.94* / 0.91 | -0.02 | -0.02 | 11.5/8.7 |
| 28 | latch,m2 | 240 | 0.84* / 0.75 / 0.94 / 0.91* / 0.84 | 0.75* / 0.75 / 0.69 / 0.78* / 0.80 | 0.86* / 0.86 / 0.72 / 0.84* / 0.88 | -0.03 | +0.02 | 6.1/5.7 |
