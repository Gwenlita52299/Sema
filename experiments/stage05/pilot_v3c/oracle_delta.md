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

- **Protocol Orphan Audit**: `0 / 38662` (`orphan_rate = 0.0000%`)
- **4-Family Fairness Audit**: `PASS`

## Tiered Summary (Paired Bootstrap 95% CIs)

| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |
|---|--:|--:|--:|--:|---|--:|--:|--:|
| none · cooperative | 6 | 0.943 | 0.911 | +0.031 | [-0.047, +0.130] | 0.932 | 16.57 | 0.0% |
| none · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech1 · structural_conflict | 3 | 0.667 | 0.615 | +0.052 | [-0.125, +0.260] | 0.396 | 74.20 | 0.0% |
| mech1 · latch_only | 3 | 0.802 | 0.953 | -0.151 | [-0.240, -0.062] | 0.833 | 34.45 | 0.0% |
| mech1 · cooperative | 6 | 0.734 | 0.784 | -0.049 | [-0.169, +0.102] | 0.615 | 54.33 | 0.0% |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech2 · structural_conflict | 6 | 0.664 | 0.701 | -0.036 | [-0.096, +0.023] | 0.555 | 38.07 | 0.0% |
| mech2 · cooperative | 6 | 0.664 | 0.701 | -0.036 | [-0.096, +0.023] | 0.555 | 38.07 | 0.0% |
| mech2 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |

## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)

| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mech1 · structural_conflict | 3 | 0.667 | 0.615 | +0.052 | 0.823 | 0.797 | -13.5 | -8.2 | 0.783 | 0.740 |
| mech1 · latch_only | 3 | 0.802 | 0.953 | -0.151 | 0.906 | 0.974 | -45.6 | -58.4 | 0.874 | 0.949 |
| mech1 · cooperative | 6 | 0.734 | 0.784 | -0.049 | 0.865 | 0.885 | -29.6 | -33.3 | 0.828 | 0.844 |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | 1.000 | 1.000 | -38.0 | -35.9 | 1.000 | 0.998 |

## Per-Level Breakdown

Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds).

| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech2 | msgs (m1/m2) |
|--:|---|--:|---|---|---|--:|--:|--:|
| 1 | m1,m2 | 252 | 0.94* / 0.81 / 0.94* / 0.81 / 0.78 | 0.50* / 0.00 / 0.23* / 0.00 / 0.05 | 0.78* / 0.20 / 0.83* / 0.36 / 0.38 | +0.27 | -0.05 | 66.8/34.0 |
| 3 | ctrl | 143 | 1.00* / 0.97 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 0.97 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | 0.0/0.0 |
| 4 | m1,m2 | 137 | 1.00 / 0.97* / 1.00 / 1.00* / 1.00 | 0.50 / 0.66* / 0.31 / 0.64* / 0.25 | 0.84 / 0.78* / 0.80 / 0.91* / 0.73 | +0.02 | -0.12 | 62.7/15.2 |
| 9 | latch,m2 | 171 | 0.94* / 0.94 / 0.97 / 1.00* / 0.97 | 0.78* / 0.97 / 0.77 / 0.98* / 0.75 | 0.56* / 0.45 / 0.50 / 0.50* / 0.56 | -0.20 | +0.06 | 1.7/5.9 |
| 17 | latch,m2 | 257 | 0.97* / 0.78 / 0.78 / 0.84* / 0.91 | 0.83* / 0.91 / 0.89 / 0.92* / 0.86 | 0.48* / 0.45 / 0.44 / 0.48* / 0.42 | -0.09 | +0.00 | 87.2/126.0 |
| 21 | m1,m2 | 154 | 0.97* / 0.88 / 0.88 / 1.00* / 1.00 | 0.84* / 1.00 / 0.91 / 0.97* / 0.89 | 0.94* / 0.88 / 0.94 / 1.00* / 0.81 | -0.12 | -0.06 | 93.1/25.3 |
| 28 | latch,m2 | 240 | 0.81 / 0.88* / 0.69* / 0.91 / 0.94 | 0.83 / 0.80* / 0.95* / 0.83 / 0.89 | 0.36 / 0.44* / 0.48* / 0.48 / 0.42 | -0.16 | -0.05 | 14.4/22.0 |
