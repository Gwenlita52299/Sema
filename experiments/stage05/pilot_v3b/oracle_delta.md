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

- **Protocol Orphan Audit**: `0 / 39131` (`orphan_rate = 0.0000%`)
- **4-Family Fairness Audit**: `PASS`

## Tiered Summary (Paired Bootstrap 95% CIs)

| set | levels | oracle | strong no-comm | ΔJ_oracle | 95% CI | oracle cut | msgs/ep | orphan% |
|---|--:|--:|--:|--:|---|--:|--:|--:|
| none · cooperative | 6 | 0.870 | 0.932 | -0.062 | [-0.286, +0.099] | 0.844 | 17.09 | 0.0% |
| none · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech1 · structural_conflict | 3 | 0.766 | 0.568 | +0.198 | [-0.125, +0.682] | 0.411 | 78.02 | 0.0% |
| mech1 · latch_only | 3 | 0.781 | 0.927 | -0.146 | [-0.234, -0.057] | 0.823 | 35.02 | 0.0% |
| mech1 · cooperative | 6 | 0.773 | 0.747 | +0.026 | [-0.164, +0.318] | 0.617 | 56.52 | 0.0% |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |
| mech2 · structural_conflict | 6 | 0.695 | 0.682 | +0.013 | [-0.083, +0.148] | 0.576 | 36.84 | 0.0% |
| mech2 · cooperative | 6 | 0.695 | 0.682 | +0.013 | [-0.083, +0.148] | 0.576 | 36.84 | 0.0% |
| mech2 · controls | 1 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 | 0.00 | 0.0% |

## Mech I Dual Reporting (Active-Budget vs Raw `H_L` vs Excess Wait vs `J_speed`)

| subset | levels | active J_orc | active J_nc | ΔJ_active | raw H_L orc | raw H_L nc | excess wait orc | excess wait nc | J_speed orc | J_speed nc |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mech1 · structural_conflict | 3 | 0.766 | 0.568 | +0.198 | 0.896 | 0.698 | -19.5 | -4.7 | 0.862 | 0.647 |
| mech1 · latch_only | 3 | 0.781 | 0.927 | -0.146 | 0.922 | 0.964 | -39.6 | -58.7 | 0.883 | 0.951 |
| mech1 · cooperative | 6 | 0.773 | 0.747 | +0.026 | 0.909 | 0.831 | -29.5 | -31.7 | 0.873 | 0.799 |
| mech1 · controls | 1 | 1.000 | 1.000 | +0.000 | 1.000 | 1.000 | -38.0 | -35.9 | 1.000 | 0.998 |

## Per-Level Breakdown

Format: `oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut` (`*` = chosen on selection seeds).

| level | tags | B_L | nominal | mech1 (active) | mech2 | ΔJ mech1 | ΔJ mech2 | msgs (m1/m2) |
|--:|---|--:|---|---|---|--:|--:|--:|
| 1 | m1,m2 | 252 | 0.75 / 0.38* / 0.94* / 0.22 / 0.22 | 0.14 / 0.80* / 0.09* / 0.66 / 0.09 | 0.86 / 0.97* / 0.66* / 0.89 / 0.48 | +0.70 | +0.31 | 78.2/22.4 |
| 3 | ctrl | 143 | 1.00* / 0.97 / 1.00 / 1.00* / 1.00 | 1.00* / 1.00 / 0.97 / 1.00* / 1.00 | 1.00* / 1.00 / 1.00 / 1.00* / 1.00 | +0.00 | +0.00 | 0.0/0.0 |
| 4 | m1,m2 | 137 | 1.00 / 0.97* / 1.00 / 1.00* / 1.00 | 0.50 / 0.66* / 0.31 / 0.64* / 0.25 | 0.84 / 0.78* / 0.80 / 0.91* / 0.73 | +0.02 | -0.12 | 62.7/15.2 |
| 9 | latch,m2 | 171 | 0.97* / 0.91 / 1.00* / 1.00 / 0.97 | 0.78* / 0.88 / 0.95* / 0.95 / 0.69 | 0.50* / 0.47 / 0.56* / 0.48 / 0.50 | -0.17 | -0.06 | 2.5/11.5 |
| 17 | latch,m2 | 257 | 0.97* / 0.78 / 0.78 / 0.84* / 0.91 | 0.83* / 0.91 / 0.89 / 0.92* / 0.86 | 0.48* / 0.45 / 0.44 / 0.48* / 0.42 | -0.09 | +0.00 | 87.2/126.0 |
| 21 | m1,m2 | 154 | 0.97* / 0.88 / 0.88 / 1.00* / 1.00 | 0.84* / 1.00 / 0.91 / 0.97* / 0.89 | 0.94* / 0.88 / 0.94 / 1.00* / 0.81 | -0.12 | -0.06 | 93.1/25.3 |
| 28 | latch,m2 | 240 | 0.78 / 0.97* / 0.81* / 0.81 / 0.97 | 0.84 / 0.73* / 0.91* / 0.83 / 0.92 | 0.38 / 0.50* / 0.48* / 0.47 / 0.50 | -0.17 | +0.02 | 15.4/20.5 |
