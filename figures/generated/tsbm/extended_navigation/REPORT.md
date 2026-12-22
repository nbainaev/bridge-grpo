# 2D navigation with a threefold training budget

## Material Passport

- Origin Skill — ARS experiment-agent
- Origin Mode — matched training and checkpoint visualization
- Origin Date — 2026-12-19
- Verification Status — 180 original runs, 81 additional runs, and media verified
- Version Label — exp_result_v1
- Upstream Dependencies — archived terminal navigation DSBM and the earlier [AE ablation](../../../../experiments/obstacle_navigation/report.md)

## Result

Ten methods were run on three maps with six paired seeds. The frozen DSBM, terminal reward, 40-step horizon, and held-out seeds stayed fixed. The budget increased from 80 to 240 batches, or from 614,400 to 1,843,200 simulated transitions and from 320 to 960 optimizer updates. All 108 shared flat-policy runs matched their earlier 80-batch held-out SPL exactly. The branching arms reconstruct the 16-step split with four prefixes and six continuations. Each realized transition is counted once.

| Map | GRPO SPL at 80 | GRPO SPL at 240 | Highest final mean SPL | Collision-free success of the highest-SPL method |
| --- | ---: | ---: | --- | ---: |
| Zigzag | 0.3730 | 0.4255 | Adjoint Matching, 0.4464 | 89.9% |
| U-trap | 0.3754 | 0.4235 | Adjoint Matching, 0.4417 | 93.9% |
| Deep Wall | 0.2918 | 0.4848 | Adjoint Matching, 0.4975 | 90.8% |

All 30 map-method mean SPLs increased. The GRPO gains were +0.0525, +0.0482, and +0.1929, with paired bootstrap 95% intervals of [0.0416, 0.0632], [0.0426, 0.0535], and [0.1626, 0.2263]. Adjoint Matching uses the archived differentiable reward surrogate. The six seeds share one pretrained bridge. [Original six-seed results](extended_summary.csv)

For the highest-SPL methods, successful trajectories achieved 47–55% of shortest-path efficiency. Their mean successful path lengths were 7.73 on Zigzag, 7.74 on U-trap, and 8.19 on Deep Wall.

## 15-seed comparison

The learning-curves graph now uses 15 paired controller seeds per map and method for GRPO, Adjoint Matching, and RAM. It combines the original six seeds with nine new seeds (45–53). All 81 new runs reused the same frozen DSBM, 240-batch budget, trainer, and held-out evaluation. The graph shades one standard error across the 15 seeds.

| Map | GRPO final SPL | Adjoint Matching final SPL | RAM final SPL |
| --- | ---: | ---: | ---: |
| Zigzag | 0.4235 | 0.4460 | 0.4237 |
| U-trap | 0.4243 | 0.4431 | 0.4315 |
| Deep Wall | 0.4809 | 0.4958 | 0.4888 |

[15-seed results](extended_summary_15_seeds.csv) · [Learning curves](extended_learning_curves.png)

## Particle transport

The panels and animation use the same 768 particles and Brownian increments at all three stages. The untrained forward network is reconstructed from the archive’s initialization seed. The middle panel loads the frozen pretrained bridge. The final panel uses GRPO seed 42 after 240 batches on each map. Colored particles identify the starting mode and gray particles have collided. Panels use a common view of the navigation arena.

In the Deep Wall visualization, the frozen bridge ended 78.9% of particles inside a goal disk and zero reached it collision-free. After GRPO fine-tuning, 89.2% reached a goal without collision. Both groups use the same drawing sample. [Before and after](bridge_before_after.png) · [Vector PDF](bridge_before_after.pdf) · [Zigzag GIF](zigzag_diffusion.gif) · [U-trap GIF](u_trap_diffusion.gif) · [Deep Wall GIF](../../../../assets/deep_wall_diffusion.gif)

Training ran on the old CPU server with 20 workers. Independent figures were rendered locally in parallel. SSH host-key verification blocked access to the second server. The old server retains the full controller checkpoints,.
