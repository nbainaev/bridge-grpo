# Diagnosing the EA deficit in navigation

## Material Passport

- Origin Skill — ARS experiment-agent
- Origin Mode — code experiment
- Origin Date — 2026-12-19
- Verification Status — all 108 matched runs completed and validated
- Version Label — code_plan_v1
- Upstream Dependencies — bridges.zip, report.md, and figures/generated/tsbm/REPORT.md

## Question

Why does the archived adaptive-exploration controller lower AUC SPL on Zigzag and U-trap while improving it on Deep Wall? Isolate the rollout proposal, the treatment of successful shifted trajectories, and the amplitude.

## Matched protocol

Use the archived terminal reward and frozen DSBM, 12 groups per batch, an eight-pilot plus eight-retry layout, 40 Euler steps, 80 batches, and four Adam updates per batch. This gives 614,400 training transitions and 320 optimizer steps per arm. Pair the six control seeds 42–44 and 1042–1044. Evaluate paired unshifted walks with seeds 1001 along training and 2002 at the end. Use the archived visibility-graph SPL convention for Zigzag and U-trap and the archived lower-wall path reference for Deep Wall.

| Arm | Shift amplitude | Auxiliary training |
| --- | ---: | --- |
| GRPO | 0 | Off |
| Archived EA | 4 | Mean over collision-free goal-reaching shifted paths |
| EA, no auxiliary | 4 | Off |
| EA, importance-weighted auxiliary | 4 | Multiply elite regression by the same mixture importance weight used by the policy loss |
| EA, batch-normalized auxiliary | 4 | Divide the elite regression sum by all batch transitions |
| EA, smaller perturbation | 2 | Archived elite mean |

A shift is eligible only after all eight pilot paths fail. A randomly oriented set of four directions acts over the first 55% of the bridge. All shifted retry samples retain deterministic-mixture importance weights in the PPO objective. Learners start from the same zero-initialized controller and use the same clipping and optimizer settings.

## Mechanism checks

- Reuse the exact starting state and Brownian noise for a diagnostic unshifted replay of shifted trajectories. Record paired success rescues and losses, terminal reward difference, and collided-segment difference. Extra replays are for diagnostics and excluded from training budgets and timing.
- Record shifted and elite importance weights and retry-group effective sample size. At amplitude 4 the shifted proposal alone incurs 4.4 nats of Gaussian path KL relative to the old drift. At amplitude 2 the corresponding cost is 1.1 nats.
- Measure the norm ratio and cosine between policy and auxiliary gradients on the first update of sampled batches. Rare elite samples retain a full mean-normalized auxiliary loss in the archived arm.
- Use paired seed-level differences and paired bootstrap intervals. Treat the six-seed intervals as exploratory. The bridge pretraining seed is fixed.

## Compute and outputs

Use up to 20 single-threaded workers on the old CPU server. Validate archive parity on Deep Wall before launching the matrix. Each run writes an atomic JSON record, including SPL, success, collisions, reward, realized KL, per-update rollout diagnostics, paired replay probes, and training CPU/wall time.
