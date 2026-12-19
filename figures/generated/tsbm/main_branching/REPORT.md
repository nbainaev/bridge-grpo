# Main navigation experiments with Branching GRPO

Primary metrics are final SPL and normalized AUC SPL over training transitions. Both count zero for trajectories that hit an obstacle. All runs share the archived navigation DSBM, controller architecture, six paired seeds, 614,400 unique training transitions, and 320 optimizer updates. Joint variants also use 163,840 auxiliary probe transitions. Held-out evaluation uses the same archived seeds and 4,096 trajectories for final SPL.

Branching uses four independent 16-step prefixes per initial state and six 24-step continuations per prefix. Each prefix is charged once. Prefix advantages use the other independent prefixes at the same start. The AE version shifts three continuations only after all three ordinary sibling continuations fail. For navigation it imitates collision-free successes. For the joint task it imitates proposals whose return after KL exceeds the best ordinary pilot by 0.10. The shifted rollout imitation uses amplitude 2 and ordinary samples for PPO, so the joint AE comparator also differs in its treatment of shifted PPO samples. All joint branching variants use the prior experiment's scalar mode feedback with a 75% upper-mode target.

Paired 95% bootstrap intervals compare navigation methods against flat GRPO and joint methods against flat GRPO with dual feedback. Figure error bars indicate one standard error over seeds. The base DSBM and branching depth are fixed. RAM uses the archive’s rollout-based one-step estimator.

## Navigation

| Map | Method | SPL | AUC SPL | Δ AUC vs flat baseline [95% CI] | Collision | Upper terminal mass |
|---|---|---:|---:|---|---:|---:|
| zigzag | GRPO | 0.359 | 0.208 | +0.000 [+0.000, +0.000] | 13.4% | 34.4% |
| zigzag | RAM | 0.355 | 0.196 | -0.012 [-0.017, -0.006] | 14.0% | 34.3% |
| zigzag | Adjoint Matching | 0.375 | 0.196 | -0.012 [-0.025, -0.003] | 7.3% | 51.7% |
| zigzag | Adaptive exploration | 0.281 | 0.136 | -0.072 [-0.085, -0.061] | 20.9% | 43.2% |
| zigzag | Branching GRPO | 0.380 | 0.212 | +0.004 [-0.009, +0.017] | 12.3% | 8.5% |
| zigzag | Branching GRPO + AE | 0.296 | 0.145 | -0.063 [-0.081, -0.039] | 21.4% | 42.0% |
| u_trap | GRPO | 0.370 | 0.225 | +0.000 [+0.000, +0.000] | 7.8% | 51.8% |
| u_trap | RAM | 0.374 | 0.228 | +0.003 [-0.003, +0.010] | 7.3% | 59.8% |
| u_trap | Adjoint Matching | 0.385 | 0.226 | +0.001 [-0.011, +0.014] | 5.5% | 42.6% |
| u_trap | Adaptive exploration | 0.325 | 0.179 | -0.047 [-0.051, -0.042] | 12.0% | 43.6% |
| u_trap | Branching GRPO | 0.362 | 0.185 | -0.040 [-0.057, -0.018] | 15.2% | 33.4% |
| u_trap | Branching GRPO + AE | 0.323 | 0.178 | -0.047 [-0.071, -0.027] | 20.8% | 42.6% |
| deep_wall | GRPO | 0.278 | 0.105 | +0.000 [+0.000, +0.000] | 39.8% | 1.9% |
| deep_wall | RAM | 0.261 | 0.095 | -0.010 [-0.026, +0.012] | 43.8% | 1.1% |
| deep_wall | Adjoint Matching | 0.374 | 0.134 | +0.029 [-0.011, +0.079] | 20.5% | 1.3% |
| deep_wall | Adaptive exploration | 0.297 | 0.154 | +0.049 [+0.001, +0.098] | 37.2% | 1.1% |
| deep_wall | Branching GRPO | 0.038 | 0.011 | -0.094 [-0.147, -0.031] | 91.9% | 24.3% |
| deep_wall | Branching GRPO + AE | 0.107 | 0.027 | -0.078 [-0.119, -0.039] | 77.1% | 10.6% |

## Joint navigation + tilt

| Map | Method | SPL | AUC SPL | Δ AUC vs flat baseline [95% CI] | Collision | Upper terminal mass |
|---|---|---:|---:|---|---:|---:|
| zigzag | GRPO + tilt reward | 0.365 | 0.205 | +0.003 [-0.007, +0.012] | 12.6% | 45.4% |
| zigzag | GRPO + dual feedback | 0.358 | 0.202 | +0.000 [+0.000, +0.000] | 11.5% | 64.8% |
| zigzag | GRPO + dual feedback + AE | 0.231 | 0.124 | -0.079 [-0.086, -0.069] | 35.0% | 96.6% |
| zigzag | Branching GRPO + dual feedback | 0.325 | 0.125 | -0.077 [-0.115, -0.036] | 23.4% | 90.7% |
| zigzag | Branching GRPO + dual feedback + AE | 0.326 | 0.154 | -0.048 [-0.056, -0.038] | 15.5% | 68.3% |
| u_trap | GRPO + tilt reward | 0.376 | 0.230 | -0.000 [-0.011, +0.008] | 7.8% | 55.3% |
| u_trap | GRPO + dual feedback | 0.373 | 0.230 | +0.000 [+0.000, +0.000] | 8.5% | 65.5% |
| u_trap | GRPO + dual feedback + AE | 0.314 | 0.185 | -0.046 [-0.056, -0.035] | 19.6% | 97.4% |
| u_trap | Branching GRPO + dual feedback | 0.390 | 0.194 | -0.036 [-0.059, -0.015] | 7.4% | 99.8% |
| u_trap | Branching GRPO + dual feedback + AE | 0.344 | 0.198 | -0.032 [-0.044, -0.019] | 11.8% | 93.6% |
| deep_wall | GRPO + tilt reward | 0.000 | 0.000 | +0.000 [-0.000, +0.000] | 100.0% | 86.9% |
| deep_wall | GRPO + dual feedback | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 100.0% | 84.0% |
| deep_wall | GRPO + dual feedback + AE | 0.000 | 0.003 | +0.003 [-0.000, +0.009] | 100.0% | 81.8% |
| deep_wall | Branching GRPO + dual feedback | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 100.0% | 89.1% |
| deep_wall | Branching GRPO + dual feedback + AE | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 100.0% | 76.7% |

## Effect of adding AE within Branching GRPO

| Setting | Map | Δ SPL [95% CI] | Δ AUC SPL [95% CI] |
|---|---|---|---|
| Navigation | zigzag | -0.0846 [-0.1079, -0.0628] | -0.0668 [-0.0833, -0.0489] |
| Navigation | u_trap | -0.0393 [-0.0688, -0.0083] | -0.0073 [-0.0396, +0.0251] |
| Navigation | deep_wall | +0.0697 [-0.0310, +0.1482] | +0.0162 [-0.0120, +0.0411] |
| Joint navigation + tilt | zigzag | +0.0011 [-0.0414, +0.0467] | +0.0290 [-0.0090, +0.0630] |
| Joint navigation + tilt | u_trap | -0.0463 [-0.0699, -0.0289] | +0.0036 [-0.0137, +0.0219] |
| Joint navigation + tilt | deep_wall | +0.0001 [-0.0000, +0.0002] | +0.0002 [+0.0000, +0.0003] |
