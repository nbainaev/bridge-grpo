# Main navigation experiments at three times the training budget

These 198 runs restart from the same frozen archived DSBM and controller initialization as the short runs. All methods use six paired seeds, 1,843,200 unique training transitions and 960 optimizer updates. Joint variants also use 491,520 auxiliary probe transitions. Final SPL uses the same held-out split and 4,096 trajectory evaluations. Short runs retain their own normalized AUC through 614,400 transitions, while the long AUC covers the full extended budget.

RAM uses the archived rollout-based one-step estimator. Branching depth, reward, optimizer settings, controller architecture and evaluation criteria are shared with the short experiments. The longer runs keep the 75% upper-mode target for the joint task. Paired 95% bootstrap intervals compare the change in final SPL from short to long training. Figure error bars show one standard error over seeds.

## Navigation

| Map | Method | SPL, short → long | SPL change [95% CI] | AUC SPL, long | Collision | Upper terminal mass |
|---|---|---:|---|---:|---:|---:|
| zigzag | GRPO | 0.359 → 0.418 | +0.058 [+0.042, +0.074] | 0.337 | 7.5% | 34.6% |
| zigzag | RAM | 0.355 → 0.423 | +0.068 [+0.052, +0.083] | 0.333 | 6.4% | 34.6% |
| zigzag | Adjoint Matching | 0.375 → 0.443 | +0.068 [+0.060, +0.075] | 0.350 | 0.7% | 49.9% |
| zigzag | Adaptive exploration | 0.281 → 0.390 | +0.108 [+0.087, +0.125] | 0.277 | 8.2% | 43.3% |
| zigzag | Branching GRPO | 0.380 → 0.418 | +0.038 [+0.016, +0.058] | 0.345 | 8.4% | 8.7% |
| zigzag | Branching GRPO + AE | 0.296 → 0.396 | +0.101 [+0.076, +0.123] | 0.290 | 8.1% | 43.3% |
| u_trap | GRPO | 0.370 → 0.423 | +0.052 [+0.047, +0.061] | 0.342 | 4.4% | 52.2% |
| u_trap | RAM | 0.374 → 0.426 | +0.052 [+0.042, +0.062] | 0.346 | 4.6% | 60.3% |
| u_trap | Adjoint Matching | 0.385 → 0.444 | +0.059 [+0.048, +0.072] | 0.359 | 0.3% | 42.9% |
| u_trap | Adaptive exploration | 0.325 → 0.404 | +0.080 [+0.063, +0.095] | 0.306 | 4.3% | 43.7% |
| u_trap | Branching GRPO | 0.362 → 0.432 | +0.070 [+0.045, +0.094] | 0.337 | 4.3% | 34.2% |
| u_trap | Branching GRPO + AE | 0.323 → 0.400 | +0.077 [+0.054, +0.101] | 0.307 | 7.8% | 43.1% |
| deep_wall | GRPO | 0.278 → 0.476 | +0.198 [+0.130, +0.293] | 0.311 | 5.7% | 0.3% |
| deep_wall | RAM | 0.261 → 0.491 | +0.230 [+0.176, +0.282] | 0.315 | 4.3% | 0.1% |
| deep_wall | Adjoint Matching | 0.374 → 0.493 | +0.119 [+0.094, +0.140] | 0.350 | 0.7% | 0.2% |
| deep_wall | Adaptive exploration | 0.297 → 0.472 | +0.175 [+0.154, +0.193] | 0.325 | 8.2% | 0.1% |
| deep_wall | Branching GRPO | 0.038 → 0.476 | +0.438 [+0.399, +0.463] | 0.198 | 8.3% | 0.0% |
| deep_wall | Branching GRPO + AE | 0.107 → 0.445 | +0.337 [+0.302, +0.376] | 0.218 | 12.2% | 0.1% |

## Joint navigation + tilt

| Map | Method | SPL, short → long | SPL change [95% CI] | AUC SPL, long | Collision | Upper terminal mass |
|---|---|---:|---|---:|---:|---:|
| zigzag | GRPO + tilt reward | 0.365 → 0.424 | +0.059 [+0.050, +0.069] | 0.336 | 5.4% | 46.4% |
| zigzag | GRPO + dual feedback | 0.358 → 0.420 | +0.062 [+0.051, +0.075] | 0.329 | 6.3% | 99.7% |
| zigzag | GRPO + dual feedback + AE | 0.231 → 0.339 | +0.108 [+0.077, +0.134] | 0.215 | 20.0% | 88.7% |
| zigzag | Branching GRPO + dual feedback | 0.325 → 0.424 | +0.099 [+0.075, +0.134] | 0.296 | 8.0% | 56.5% |
| zigzag | Branching GRPO + dual feedback + AE | 0.326 → 0.394 | +0.068 [+0.031, +0.111] | 0.295 | 8.5% | 92.4% |
| u_trap | GRPO + tilt reward | 0.376 → 0.424 | +0.048 [+0.041, +0.055] | 0.344 | 4.3% | 55.4% |
| u_trap | GRPO + dual feedback | 0.373 → 0.418 | +0.046 [+0.041, +0.051] | 0.336 | 4.0% | 99.7% |
| u_trap | GRPO + dual feedback + AE | 0.314 → 0.351 | +0.037 [+0.024, +0.051] | 0.271 | 16.6% | 82.9% |
| u_trap | Branching GRPO + dual feedback | 0.390 → 0.431 | +0.040 [+0.035, +0.045] | 0.338 | 4.5% | 99.9% |
| u_trap | Branching GRPO + dual feedback + AE | 0.344 → 0.395 | +0.051 [+0.039, +0.068] | 0.301 | 3.9% | 98.8% |
| deep_wall | GRPO + tilt reward | 0.000 → 0.000 | +0.000 [+0.000, +0.000] | 0.000 | 100.0% | 99.3% |
| deep_wall | GRPO + dual feedback | 0.000 → 0.001 | +0.001 [+0.000, +0.001] | 0.000 | 99.9% | 64.3% |
| deep_wall | GRPO + dual feedback + AE | 0.000 → 0.014 | +0.014 [+0.004, +0.026] | 0.008 | 96.1% | 79.1% |
| deep_wall | Branching GRPO + dual feedback | 0.000 → 0.074 | +0.074 [+0.021, +0.144] | 0.018 | 81.5% | 93.2% |
| deep_wall | Branching GRPO + dual feedback + AE | 0.000 → 0.001 | +0.001 [+0.000, +0.001] | 0.001 | 99.8% | 76.2% |
