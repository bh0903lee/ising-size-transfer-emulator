# stage_order: AR4-RF5 stage order (L = 128, N13 data set 0 reference)

E_m2_phase = mean over record phases of |log <m2>_pred - log <m2>_ref| on the window-mean phase curves (N13 definition).

Reference: studies/drive_structure/OUT (LOCK d6a7d9ce8961ca4d, truth completed 2026-11-30 23:03:38 UTC); this study's lock e249c8376efb173a created 2026-12-14 10:25:56 UTC.
Disclosure: the reference (N13 data set 0 truth) was generated and published before these predictions were made and locked; it is reused unchanged (user decision 2026-12-13).

Orders (plan notation, colour ID = label + 1): AR4-RF5-o1243 = 1243, AR4-RF5-o1423 = 1423; A = AR4-RF5-retrain (order 1234), AR1 = AR1-RF5; seeds [1, 2, 3].

Binding: this study's lock e249c8376efb173a666f605ec9b49661613570cc13eb135f21cb360fc40e79bf; sto_score.json sha256 490797bbdd68a1e1dfd063c18122616c05d8cbc6f85fa2d6402d22d8e256f94a; nll_rank.json sha256 d01b97d02c8b708f7fded439e6ba8cd88eceeeda0a0410876fc32a2515dfb160.

## Selected checkpoints (contract-only selection; locked selection records)

| model | lr | iters | expansion | final edge flags | extension |
|---|---|---|---|---|---|
| AR4-RF5-o1243_s1 | 0.005 | 4000 | [[0.005, 8000], [0.02, 4000]] | - | none (not part of this study) |
| AR4-RF5-o1243_s2 | 0.005 | 4000 | [[0.005, 8000], [0.02, 4000]] | - | none (not part of this study) |
| AR4-RF5-o1243_s3 | 0.005 | 8000 | [[0.005, 8000], [0.02, 4000]] | iters_max | none (not part of this study) |
| AR4-RF5-o1423_s1 | 0.005 | 8000 | [[0.005, 8000], [0.02, 4000]] | iters_max | none (not part of this study) |
| AR4-RF5-o1423_s2 | 0.005 | 2000 | [[0.02, 2000]] | - | none (not part of this study) |
| AR4-RF5-o1423_s3 | 0.005 | 4000 | [[0.005, 8000], [0.02, 4000]] | - | none (not part of this study) |
| AR4-RF5-retrain_s1 | 0.002 | 4000 | [[0.002, 8000]] | - | N13 -ext arm triggered=True (4/6 seeds on iters_max); A = the base model |
| AR4-RF5-retrain_s2 | 0.005 | 4000 | [[0.005, 8000], [0.02, 4000]] | - | N13 -ext arm triggered=True (4/6 seeds on iters_max); A = the base model |
| AR4-RF5-retrain_s3 | 0.005 | 8000 | [[0.005, 8000], [0.02, 4000]] | iters_max | N13 -ext arm triggered=True (4/6 seeds on iters_max); A = the base model |

## P = 200 (reference periodic-stationary: True)

| unit | E_m2_phase (95%) | r (95%) | window m2 ratio (95%) | eligible |
|---|---|---|---|---|
| AR4-RF5-o1243_s1 | +0.027 [+0.018, +0.036] | -0.049 [-0.082, -0.016] | +0.992 [+0.959, +1.025] | no (model) |
| AR4-RF5-o1243_s2 | +0.030 [+0.019, +0.040] | -0.055 [-0.090, -0.020] | +0.997 [+0.961, +1.033] | yes |
| AR4-RF5-o1243_s3 | +0.041 [+0.022, +0.061] | -0.096 [-0.127, -0.065] | +0.952 [+0.921, +0.982] | no (model) |
| AR4-RF5-o1423_s1 | +0.017 [+0.005, +0.029] | -0.030 [-0.063, +0.002] | +0.993 [+0.962, +1.025] | yes |
| AR4-RF5-o1423_s2 | +0.034 [+0.024, +0.043] | -0.054 [-0.088, -0.020] | +0.999 [+0.964, +1.034] | yes |
| AR4-RF5-o1423_s3 | +0.041 [+0.035, +0.047] | -0.093 [-0.126, -0.060] | +0.982 [+0.949, +1.016] | yes |
| AR4-RF5-retrain_s1 | +0.039 [+0.031, +0.046] | -0.083 [-0.119, -0.048] | +0.988 [+0.952, +1.024] | yes |
| AR4-RF5-retrain_s2 | +0.028 [+0.020, +0.036] | -0.052 [-0.086, -0.018] | +0.992 [+0.957, +1.027] | yes |
| AR4-RF5-retrain_s3 | +0.051 [+0.023, +0.078] | -0.102 [-0.134, -0.069] | +0.939 [+0.906, +0.972] | yes |
| AR1-RF5_s1 | +3.302 [+3.276, +3.329] | +2.289 [+2.196, +2.382] | +24.858 [+24.193, +25.524] | yes |
| AR1-RF5_s2 | +3.240 [+3.214, +3.266] | +4.954 [+4.791, +5.117] | +23.806 [+23.186, +24.425] | yes |
| AR1-RF5_s3 | +3.241 [+3.216, +3.266] | +5.093 [+4.932, +5.253] | +23.834 [+23.238, +24.430] | yes |

| contrast | metric | seed mean, bootstrap 95% | seed t 95% | same sign | steady-state seeds (mean) |
|---|---|---|---|---|---|
| AR4-RF5-o1243_minus_A | E_m2_phase | -0.007 [-0.017, +0.004] | -0.007 [-0.025, +0.012] | no | [2] +0.002 [-0.011, +0.014] |
| AR4-RF5-o1243_minus_A | abs_r | -0.012 [-0.034, +0.009] | -0.012 [-0.061, +0.037] | no | [2] +0.003 [-0.034, +0.040] |
| AR4-RF5-o1243_minus_A | r | +0.012 [-0.009, +0.034] | +0.012 [-0.037, +0.061] | no | [2] -0.003 [-0.040, +0.034] |
| AR4-RF5-o1243_minus_A | m2_ratio | +0.007 [-0.015, +0.029] | +0.007 [-0.005, +0.019] | yes | [2] +0.005 [-0.033, +0.043] |
| AR4-RF5-o1423_minus_A | E_m2_phase | -0.009 [-0.020, +0.003] | -0.009 [-0.044, +0.026] | no | [1, 2, 3] -0.009 [-0.020, +0.003] |
| AR4-RF5-o1423_minus_A | abs_r | -0.020 [-0.039, -0.000] | -0.020 [-0.092, +0.053] | no | [1, 2, 3] -0.020 [-0.039, -0.000] |
| AR4-RF5-o1423_minus_A | r | +0.020 [+0.000, +0.040] | +0.020 [-0.053, +0.092] | no | [1, 2, 3] +0.020 [+0.000, +0.040] |
| AR4-RF5-o1423_minus_A | m2_ratio | +0.019 [-0.002, +0.039] | +0.019 [-0.035, +0.072] | yes | [1, 2, 3] +0.019 [-0.002, +0.039] |

| gap ratio (X - A) / (AR1 - A) | metric | units | seeds num / den | conditional on the nets (95%) | seed level (95%, bounded Fieller) | interval status | denominator (95%, nets) | gap resolved |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | [-0.01, +0.01] | bounded | +3.222 [+3.190, +3.254] | yes |
| AR4-RF5-o1243 | E_m2_phase | steady state (both-sides eligible) | [2] (1) / [1, 2, 3] (3) | +0.00 [-0.00, +0.01] | - | no seed-level interval: unequal_seed_sets | +3.222 [+3.190, +3.254] | no |
| AR4-RF5-o1243 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | [-0.70, +0.01] | bounded | +4.033 [+3.878, +4.187] | yes |
| AR4-RF5-o1243 | abs_r | steady state (both-sides eligible) | [2] (1) / [1, 2, 3] (3) | +0.00 [-0.01, +0.01] | - | no seed-level interval: unequal_seed_sets | +4.033 [+3.878, +4.187] | no |
| AR4-RF5-o1423 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | [-0.01, +0.01] | bounded | +3.222 [+3.190, +3.254] | yes |
| AR4-RF5-o1423 | E_m2_phase | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | [-0.01, +0.01] | bounded | +3.222 [+3.190, +3.254] | yes |
| AR4-RF5-o1423 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, -0.00] | [-1.06, +0.01] | bounded | +4.033 [+3.878, +4.187] | yes |
| AR4-RF5-o1423 | abs_r | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, -0.00] | [-1.06, +0.01] | bounded | +4.033 [+3.878, +4.187] | yes |

Seed-level interval: paired moment covariance + bounded Fieller (nominal 95%, crs_post). When the denominator seed-mean difference AR1 - A is not separated from 0 relative to its seed-level spread, the Fieller set is unbounded or disjoint and no interval is reported (status column). Steady-state rows use only the units whose run and reference are periodic-stationary; they are conditional on that selection.

Sk anisotropy rows are descriptive: seed means (t 95%) over the record windows of ALL completed units (both-sides eligibility not applied).

| Sk anisotropy, log(model/ref) | k1_axis_log_ratio | k1_diag_log_ratio | k2_axis_log_ratio | k2_diag_log_ratio | k3_axis_log_ratio | k3_diag_log_ratio | k4_axis_log_ratio | k4_diag_log_ratio |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 seed mean (all completed units) | -0.024 [-0.033, -0.016] | -0.009 [-0.036, +0.018] | -0.012 [-0.050, +0.026] | -0.021 [-0.032, -0.009] | -0.019 [-0.047, +0.008] | -0.012 [-0.034, +0.011] | -0.016 [-0.045, +0.012] | -0.008 [-0.036, +0.019] |
| AR4-RF5-o1243 minus A | -0.022 [-0.048, +0.004] | +0.012 [-0.062, +0.087] | +0.001 [-0.034, +0.035] | +0.008 [-0.001, +0.018] | -0.002 [-0.009, +0.004] | +0.002 [-0.009, +0.014] | +0.002 [-0.005, +0.009] | -0.004 [-0.033, +0.025] |
| AR4-RF5-o1423 seed mean (all completed units) | +0.006 [-0.010, +0.022] | -0.022 [-0.027, -0.017] | -0.002 [-0.026, +0.023] | -0.017 [-0.049, +0.014] | -0.000 [-0.020, +0.020] | -0.008 [-0.054, +0.039] | +0.004 [-0.029, +0.036] | -0.002 [-0.021, +0.017] |
| AR4-RF5-o1423 minus A | +0.008 [-0.016, +0.032] | -0.001 [-0.058, +0.056] | +0.011 [-0.011, +0.033] | +0.012 [-0.010, +0.034] | +0.017 [-0.032, +0.065] | +0.006 [-0.034, +0.047] | +0.022 [-0.033, +0.078] | +0.002 [-0.007, +0.011] |
| AR4-RF5-retrain seed mean (all completed units) | -0.002 [-0.020, +0.016] | -0.021 [-0.076, +0.034] | -0.013 [-0.021, -0.005] | -0.029 [-0.044, -0.014] | -0.017 [-0.048, +0.014] | -0.014 [-0.041, +0.013] | -0.019 [-0.043, +0.006] | -0.004 [-0.031, +0.023] |
| AR1-RF5 seed mean (all completed units) | -0.230 [-0.941, +0.481] | -0.038 [-0.143, +0.068] | -0.105 [-0.488, +0.279] | -0.008 [-0.026, +0.010] | -0.087 [-0.393, +0.218] | -0.004 [-0.010, +0.002] | -0.062 [-0.199, +0.074] | +0.002 [-0.018, +0.022] |

## P = 400 (reference periodic-stationary: True)

| unit | E_m2_phase (95%) | r (95%) | window m2 ratio (95%) | eligible |
|---|---|---|---|---|
| AR4-RF5-o1243_s1 | +0.047 [+0.036, +0.058] | -0.055 [-0.083, -0.026] | +0.967 [+0.939, +0.994] | yes |
| AR4-RF5-o1243_s2 | +0.055 [+0.041, +0.069] | -0.072 [-0.100, -0.044] | +0.946 [+0.919, +0.973] | yes |
| AR4-RF5-o1243_s3 | +0.068 [+0.050, +0.087] | -0.099 [-0.128, -0.071] | +0.920 [+0.893, +0.947] | yes |
| AR4-RF5-o1423_s1 | +0.047 [+0.029, +0.065] | -0.060 [-0.089, -0.031] | +0.946 [+0.919, +0.972] | yes |
| AR4-RF5-o1423_s2 | +0.064 [+0.050, +0.078] | -0.095 [-0.123, -0.068] | +0.937 [+0.912, +0.963] | yes |
| AR4-RF5-o1423_s3 | +0.067 [+0.055, +0.079] | -0.103 [-0.131, -0.076] | +0.939 [+0.913, +0.965] | yes |
| AR4-RF5-retrain_s1 | +0.067 [+0.055, +0.079] | -0.095 [-0.122, -0.068] | +0.940 [+0.914, +0.966] | yes |
| AR4-RF5-retrain_s2 | +0.051 [+0.039, +0.064] | -0.067 [-0.095, -0.038] | +0.952 [+0.926, +0.978] | yes |
| AR4-RF5-retrain_s3 | +0.054 [+0.039, +0.069] | -0.079 [-0.107, -0.051] | +0.939 [+0.913, +0.965] | yes |
| AR1-RF5_s1 | +3.368 [+3.347, +3.390] | +0.776 [+0.732, +0.820] | +23.626 [+23.102, +24.150] | yes |
| AR1-RF5_s2 | +3.274 [+3.254, +3.294] | +3.351 [+3.255, +3.447] | +22.216 [+21.758, +22.673] | yes |
| AR1-RF5_s3 | +3.270 [+3.249, +3.290] | +3.506 [+3.402, +3.610] | +22.118 [+21.645, +22.591] | yes |

| contrast | metric | seed mean, bootstrap 95% | seed t 95% | same sign | steady-state seeds (mean) |
|---|---|---|---|---|---|
| AR4-RF5-o1243_minus_A | E_m2_phase | -0.000 [-0.009, +0.008] | -0.000 [-0.044, +0.043] | no | [1, 2, 3] -0.000 [-0.009, +0.008] |
| AR4-RF5-o1243_minus_A | abs_r | -0.005 [-0.021, +0.011] | -0.005 [-0.084, +0.075] | no | [1, 2, 3] -0.005 [-0.021, +0.011] |
| AR4-RF5-o1243_minus_A | r | +0.005 [-0.011, +0.021] | +0.005 [-0.075, +0.084] | no | [1, 2, 3] +0.005 [-0.011, +0.021] |
| AR4-RF5-o1243_minus_A | m2_ratio | +0.000 [-0.015, +0.016] | +0.000 [-0.058, +0.059] | no | [1, 2, 3] +0.000 [-0.015, +0.016] |
| AR4-RF5-o1423_minus_A | E_m2_phase | +0.002 [-0.006, +0.010] | +0.002 [-0.046, +0.050] | no | [1, 2, 3] +0.002 [-0.006, +0.010] |
| AR4-RF5-o1423_minus_A | abs_r | +0.006 [-0.011, +0.023] | +0.006 [-0.083, +0.095] | no | [1, 2, 3] +0.006 [-0.011, +0.023] |
| AR4-RF5-o1423_minus_A | r | -0.006 [-0.023, +0.011] | -0.006 [-0.095, +0.083] | no | [1, 2, 3] -0.006 [-0.023, +0.011] |
| AR4-RF5-o1423_minus_A | m2_ratio | -0.003 [-0.019, +0.012] | -0.003 [-0.029, +0.023] | no | [1, 2, 3] -0.003 [-0.019, +0.012] |

| gap ratio (X - A) / (AR1 - A) | metric | units | seeds num / den | conditional on the nets (95%) | seed level (95%, bounded Fieller) | interval status | denominator (95%, nets) | gap resolved |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.00, +0.00] | [-0.01, +0.01] | bounded | +3.247 [+3.218, +3.275] | yes |
| AR4-RF5-o1243 | E_m2_phase | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.00, +0.00] | [-0.01, +0.01] | bounded | +3.247 [+3.218, +3.275] | yes |
| AR4-RF5-o1243 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | - | no bounded Fieller interval: unbounded/disjoint or unresolved ratio set; denominator seed-level 95% [-1.382, +6.310] includes 0 | +2.464 [+2.367, +2.561] | no |
| AR4-RF5-o1243 | abs_r | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | -0.00 [-0.01, +0.00] | - | no bounded Fieller interval: unbounded/disjoint or unresolved ratio set; denominator seed-level 95% [-1.382, +6.310] includes 0 | +2.464 [+2.367, +2.561] | no |
| AR4-RF5-o1423 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.00] | [-0.01, +0.02] | bounded | +3.247 [+3.218, +3.275] | yes |
| AR4-RF5-o1423 | E_m2_phase | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.00] | [-0.01, +0.02] | bounded | +3.247 [+3.218, +3.275] | yes |
| AR4-RF5-o1423 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.01] | - | no bounded Fieller interval: unbounded/disjoint or unresolved ratio set; denominator seed-level 95% [-1.382, +6.310] includes 0 | +2.464 [+2.367, +2.561] | no |
| AR4-RF5-o1423 | abs_r | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.01] | - | no bounded Fieller interval: unbounded/disjoint or unresolved ratio set; denominator seed-level 95% [-1.382, +6.310] includes 0 | +2.464 [+2.367, +2.561] | no |

Seed-level interval: paired moment covariance + bounded Fieller (nominal 95%, crs_post). When the denominator seed-mean difference AR1 - A is not separated from 0 relative to its seed-level spread, the Fieller set is unbounded or disjoint and no interval is reported (status column). Steady-state rows use only the units whose run and reference are periodic-stationary; they are conditional on that selection.

Sk anisotropy rows are descriptive: seed means (t 95%) over the record windows of ALL completed units (both-sides eligibility not applied).

| Sk anisotropy, log(model/ref) | k1_axis_log_ratio | k1_diag_log_ratio | k2_axis_log_ratio | k2_diag_log_ratio | k3_axis_log_ratio | k3_diag_log_ratio | k4_axis_log_ratio | k4_diag_log_ratio |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 seed mean (all completed units) | -0.014 [-0.025, -0.003] | +0.003 [-0.024, +0.030] | -0.017 [-0.028, -0.007] | +0.007 [-0.029, +0.042] | -0.021 [-0.069, +0.027] | -0.004 [-0.024, +0.016] | -0.024 [-0.064, +0.016] | -0.013 [-0.031, +0.005] |
| AR4-RF5-o1243 minus A | -0.001 [-0.043, +0.040] | +0.004 [-0.003, +0.011] | +0.003 [-0.021, +0.026] | +0.006 [-0.046, +0.058] | +0.007 [-0.020, +0.034] | +0.000 [-0.017, +0.017] | -0.003 [-0.016, +0.011] | -0.004 [-0.015, +0.008] |
| AR4-RF5-o1423 seed mean (all completed units) | -0.007 [-0.028, +0.014] | +0.001 [-0.037, +0.039] | -0.005 [-0.040, +0.030] | +0.002 [-0.036, +0.040] | -0.008 [-0.033, +0.017] | +0.002 [-0.045, +0.049] | -0.004 [-0.044, +0.037] | -0.011 [-0.041, +0.019] |
| AR4-RF5-o1423 minus A | +0.005 [-0.027, +0.038] | +0.001 [-0.045, +0.048] | +0.015 [-0.050, +0.079] | +0.002 [-0.042, +0.045] | +0.020 [-0.040, +0.081] | +0.006 [-0.015, +0.027] | +0.018 [-0.069, +0.104] | -0.001 [-0.011, +0.008] |
| AR4-RF5-retrain seed mean (all completed units) | -0.013 [-0.048, +0.023] | -0.001 [-0.027, +0.026] | -0.020 [-0.052, +0.013] | +0.000 [-0.024, +0.025] | -0.028 [-0.064, +0.008] | -0.004 [-0.030, +0.022] | -0.021 [-0.068, +0.025] | -0.010 [-0.030, +0.011] |
| AR1-RF5 seed mean (all completed units) | +0.045 [-0.068, +0.159] | +0.002 [-0.027, +0.032] | -0.001 [-0.068, +0.067] | +0.011 [-0.021, +0.043] | -0.016 [-0.128, +0.096] | +0.008 [-0.027, +0.042] | -0.021 [-0.050, +0.008] | -0.007 [-0.029, +0.015] |

## P = 1600 (reference periodic-stationary: True)

| unit | E_m2_phase (95%) | r (95%) | window m2 ratio (95%) | eligible |
|---|---|---|---|---|
| AR4-RF5-o1243_s1 | +0.076 [+0.057, +0.095] | -0.091 [-0.118, -0.065] | +0.906 [+0.880, +0.931] | yes |
| AR4-RF5-o1243_s2 | +0.087 [+0.069, +0.105] | -0.108 [-0.133, -0.083] | +0.890 [+0.867, +0.914] | yes |
| AR4-RF5-o1243_s3 | +0.092 [+0.073, +0.111] | -0.130 [-0.153, -0.107] | +0.879 [+0.856, +0.902] | yes |
| AR4-RF5-o1423_s1 | +0.080 [+0.061, +0.100] | -0.093 [-0.118, -0.067] | +0.904 [+0.880, +0.929] | yes |
| AR4-RF5-o1423_s2 | +0.107 [+0.088, +0.126] | -0.133 [-0.159, -0.106] | +0.869 [+0.844, +0.894] | yes |
| AR4-RF5-o1423_s3 | +0.091 [+0.075, +0.108] | -0.123 [-0.148, -0.099] | +0.887 [+0.863, +0.910] | yes |
| AR4-RF5-retrain_s1 | +0.081 [+0.064, +0.098] | -0.104 [-0.130, -0.078] | +0.902 [+0.877, +0.927] | yes |
| AR4-RF5-retrain_s2 | +0.067 [+0.050, +0.085] | -0.092 [-0.118, -0.066] | +0.914 [+0.889, +0.939] | yes |
| AR4-RF5-retrain_s3 | +0.096 [+0.077, +0.115] | -0.132 [-0.156, -0.108] | +0.875 [+0.852, +0.897] | yes |
| AR1-RF5_s1 | +2.952 [+2.935, +2.968] | -0.689 [-0.696, -0.681] | +10.412 [+10.202, +10.622] | yes |
| AR1-RF5_s2 | +2.724 [+2.709, +2.740] | +1.027 [+0.984, +1.070] | +8.985 [+8.812, +9.158] | yes |
| AR1-RF5_s3 | +2.712 [+2.696, +2.727] | +1.117 [+1.073, +1.161] | +8.900 [+8.728, +9.072] | yes |

| contrast | metric | seed mean, bootstrap 95% | seed t 95% | same sign | steady-state seeds (mean) |
|---|---|---|---|---|---|
| AR4-RF5-o1243_minus_A | E_m2_phase | +0.004 [-0.007, +0.014] | +0.004 [-0.031, +0.038] | no | [1, 2, 3] +0.004 [-0.007, +0.014] |
| AR4-RF5-o1243_minus_A | abs_r | +0.001 [-0.015, +0.016] | +0.001 [-0.035, +0.036] | no | [1, 2, 3] +0.001 [-0.015, +0.016] |
| AR4-RF5-o1243_minus_A | r | -0.001 [-0.016, +0.015] | -0.001 [-0.036, +0.035] | no | [1, 2, 3] -0.001 [-0.016, +0.015] |
| AR4-RF5-o1243_minus_A | m2_ratio | -0.005 [-0.020, +0.009] | -0.005 [-0.045, +0.034] | no | [1, 2, 3] -0.005 [-0.020, +0.009] |
| AR4-RF5-o1423_minus_A | E_m2_phase | +0.012 [+0.001, +0.022] | +0.012 [-0.049, +0.072] | no | [1, 2, 3] +0.012 [+0.001, +0.022] |
| AR4-RF5-o1423_minus_A | abs_r | +0.007 [-0.008, +0.022] | +0.007 [-0.065, +0.079] | no | [1, 2, 3] +0.007 [-0.008, +0.022] |
| AR4-RF5-o1423_minus_A | r | -0.007 [-0.022, +0.008] | -0.007 [-0.079, +0.065] | no | [1, 2, 3] -0.007 [-0.022, +0.008] |
| AR4-RF5-o1423_minus_A | m2_ratio | -0.010 [-0.024, +0.004] | -0.010 [-0.086, +0.066] | no | [1, 2, 3] -0.010 [-0.024, +0.004] |

| gap ratio (X - A) / (AR1 - A) | metric | units | seeds num / den | conditional on the nets (95%) | seed level (95%, bounded Fieller) | interval status | denominator (95%, nets) | gap resolved |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.00] | [-0.01, +0.02] | bounded | +2.715 [+2.686, +2.743] | yes |
| AR4-RF5-o1243 | E_m2_phase | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.00, +0.00] | [-0.01, +0.02] | bounded | +2.715 [+2.686, +2.743] | yes |
| AR4-RF5-o1243 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.02, +0.02] | [-0.11, +0.04] | bounded | +0.835 [+0.791, +0.879] | yes |
| AR4-RF5-o1243 | abs_r | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [-0.02, +0.02] | [-0.11, +0.04] | bounded | +0.835 [+0.791, +0.879] | yes |
| AR4-RF5-o1423 | E_m2_phase | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [+0.00, +0.01] | [-0.02, +0.03] | bounded | +2.715 [+2.686, +2.743] | yes |
| AR4-RF5-o1423 | E_m2_phase | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.00 [+0.00, +0.01] | [-0.02, +0.03] | bounded | +2.715 [+2.686, +2.743] | yes |
| AR4-RF5-o1423 | abs_r | all units | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.01 [-0.01, +0.02] | [-0.15, +0.09] | bounded | +0.835 [+0.791, +0.879] | yes |
| AR4-RF5-o1423 | abs_r | steady state (both-sides eligible) | [1, 2, 3] (3) / [1, 2, 3] (3) | +0.01 [-0.01, +0.02] | [-0.15, +0.09] | bounded | +0.835 [+0.791, +0.879] | yes |

Seed-level interval: paired moment covariance + bounded Fieller (nominal 95%, crs_post). When the denominator seed-mean difference AR1 - A is not separated from 0 relative to its seed-level spread, the Fieller set is unbounded or disjoint and no interval is reported (status column). Steady-state rows use only the units whose run and reference are periodic-stationary; they are conditional on that selection.

Sk anisotropy rows are descriptive: seed means (t 95%) over the record windows of ALL completed units (both-sides eligibility not applied).

| Sk anisotropy, log(model/ref) | k1_axis_log_ratio | k1_diag_log_ratio | k2_axis_log_ratio | k2_diag_log_ratio | k3_axis_log_ratio | k3_diag_log_ratio | k4_axis_log_ratio | k4_diag_log_ratio |
|---|---|---|---|---|---|---|---|---|
| AR4-RF5-o1243 seed mean (all completed units) | -0.008 [-0.034, +0.017] | -0.038 [-0.058, -0.017] | -0.010 [-0.055, +0.034] | -0.007 [-0.037, +0.023] | -0.025 [-0.051, +0.002] | -0.001 [-0.027, +0.026] | -0.014 [-0.053, +0.025] | +0.002 [-0.018, +0.022] |
| AR4-RF5-o1243 minus A | -0.002 [-0.023, +0.018] | -0.012 [-0.016, -0.008] | +0.000 [-0.037, +0.037] | +0.001 [-0.005, +0.007] | -0.007 [-0.020, +0.007] | -0.001 [-0.008, +0.006] | -0.004 [-0.021, +0.014] | +0.002 [-0.006, +0.009] |
| AR4-RF5-o1423 seed mean (all completed units) | +0.006 [-0.038, +0.051] | -0.035 [-0.091, +0.022] | +0.001 [-0.032, +0.034] | -0.004 [-0.041, +0.032] | -0.003 [-0.046, +0.039] | -0.004 [-0.031, +0.023] | +0.005 [-0.031, +0.041] | -0.002 [-0.012, +0.009] |
| AR4-RF5-o1423 minus A | +0.012 [-0.064, +0.088] | -0.009 [-0.070, +0.052] | +0.011 [-0.080, +0.102] | +0.003 [-0.005, +0.011] | +0.015 [-0.064, +0.093] | -0.004 [-0.011, +0.002] | +0.015 [-0.057, +0.088] | -0.002 [-0.018, +0.015] |
| AR4-RF5-retrain seed mean (all completed units) | -0.006 [-0.052, +0.040] | -0.026 [-0.050, -0.002] | -0.011 [-0.074, +0.053] | -0.008 [-0.043, +0.027] | -0.018 [-0.054, +0.018] | +0.000 [-0.027, +0.027] | -0.010 [-0.049, +0.029] | -0.000 [-0.027, +0.027] |
| AR1-RF5 seed mean (all completed units) | -0.038 [-0.242, +0.167] | -0.031 [-0.075, +0.012] | -0.005 [-0.160, +0.150] | +0.002 [-0.038, +0.043] | -0.057 [-0.071, -0.043] | +0.006 [-0.025, +0.036] | -0.022 [-0.076, +0.031] | +0.006 [-0.028, +0.041] |

## Held-out teacher-forced NLL by stage rank (contract validation chains, stride 3)

| model | order | rank 1 | rank 2 | rank 3 | rank 4 | total |
|---|---|---|---|---|---|---|
| AR4-RF5-o1243_s1 | 1243 | 0.22431 | 0.21536 | 0.21504 | 0.20781 | 0.86253 |
| AR4-RF5-o1243_s2 | 1243 | 0.22431 | 0.21536 | 0.21504 | 0.20780 | 0.86251 |
| AR4-RF5-o1243_s3 | 1243 | 0.22429 | 0.21532 | 0.21497 | 0.20771 | 0.86229 |
| AR4-RF5-o1423_s1 | 1423 | 0.22428 | 0.22231 | 0.20782 | 0.20770 | 0.86210 |
| AR4-RF5-o1423_s2 | 1423 | 0.22434 | 0.22244 | 0.20801 | 0.20794 | 0.86272 |
| AR4-RF5-o1423_s3 | 1423 | 0.22431 | 0.22238 | 0.20789 | 0.20781 | 0.86240 |
| AR4-RF5-retrain_s1 | 1234 | 0.22434 | 0.21543 | 0.21515 | 0.20793 | 0.86285 |
| AR4-RF5-retrain_s2 | 1234 | 0.22431 | 0.21536 | 0.21505 | 0.20778 | 0.86250 |
| AR4-RF5-retrain_s3 | 1234 | 0.22429 | 0.21533 | 0.21498 | 0.20769 | 0.86229 |

| contrast | rank 1 | rank 2 | rank 3 | rank 4 | total (seed t 95%) |
|---|---|---|---|---|---|
| AR4-RF5-o1243_minus_A | -0.00001 [-0.00004, +0.00003] | -0.00002 [-0.00012, +0.00007] | -0.00004 [-0.00018, +0.00009] | -0.00003 [-0.00023, +0.00017] | -0.00011 [-0.00058, +0.00037] |
| AR4-RF5-o1423_minus_A | -0.00000 [-0.00013, +0.00012] | +0.00700 [+0.00673, +0.00727] | -0.00715 [-0.00755, -0.00676] | +0.00001 [-0.00052, +0.00055] | -0.00014 [-0.00147, +0.00118] |
