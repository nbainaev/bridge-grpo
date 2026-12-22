# MNIST15: completed terminal-reward adaptation pilot

## Status and scope

Completed: 24 main runs (eight methods × three controller seeds) and three separately budgeted 400-update oracle runs. All attempts completed without recorded numerical failures. All runs share **one supplied pretrained base**; uncertainty intervals are exploratory run-seed intervals conditional on that base, fixed evaluators/reference and recorded runtime allocation. They do not measure between-base variation.

The task is **1→7 with a high mean-ink-mass threshold**. The frozen base is a third-party SB-Flow implementation/checkpoint supplied in `vendor/mnist_sb_light`, upstream commit `0e4649ccd86083e480e32466d1af4073a0cb6593`. It is not an official DSBM checkpoint. The base, scaler and evaluator weights are frozen during adaptation.

## Main results

Values below are the three-seed means; see `results/summary15.json` for full SDs, intervals, individual runs and paired analysis.

| Method | Hard terminal success | Reward-query AUC | Path KL | SW1 to real subtype ↓ |
|---|---:|---:|---:|---:|
| GRPO-LOO (60 updates) | 4.51% | 4.47% | 0.4571 | 0.23565 |
| EA-GRPO (60 updates) | 5.38% | 4.99% | 3.4392 | 0.23617 |
| Privileged GT matching (60 updates) | 7.55% | not defined on the same reward-query axis | 221.735 | 0.22848 |
| Privileged GT matching (400 updates) | 13.80% | separate budget; not directly comparable | see raw aggregate | 0.2130 |

EA-GRPO exceeds GRPO-LOO by 0.87 percentage points in final hard success and by 0.52 percentage points in normalized reward-query AUC. The paired three-seed AUC difference is 0.00521 (95% exploratory interval 0.00197–0.00844) conditional on the single base. However, EA-GRPO's path KL is about 7.5× GRPO-LOO's and its SW1 to the real subtype is slightly worse (0.23617 vs 0.23565). This is **not successful target-distribution matching** and does not establish a general advantage across independently pretrained bases.

The 60-update privileged GT baseline obtains 7.55% hard success. It receives real FIT target examples and performs one-sided supervised Brownian-bridge matching; it is not a black-box baseline, not a full alternating DSBM solve, and not a guaranteed upper bound. Three separately budgeted 400-update oracle runs reach 13.80 ± 5.49% hard success, with substantial seed variation.

## Interpretation and caveats

- The target attribute is mean ink mass. It is a proxy for ink area/intensity, **not a pure stroke-thickness measurement**; extra strokes or digit-shape changes can also increase it.
- A shared deterministic terminal map is frozen across methods. It is part of the deployed sampler protocol and should not be mistaken for an RL-learned final step.
- The RL objective is fixed-source conditional reward adaptation. A higher terminal reward does not prove that the desired global endpoint marginal has been matched.
- The GT oracle is privileged: it sees selected real FIT target images and true labels, uses one-sided matching, and has additional target information. Keep it separate from reward-only comparisons.
- Earlier scratch development accessed and monitored TEST, as disclosed in `audit15_claims.md` and related audit records. The final protocol does not retroactively restore a pristine untouched test set.
- Three controller seeds on one base are a feasibility pilot, not independent replication over base pretraining.

## Figures

- `learning_rl15.png`, `learning15.png`: learning trajectories.
- `base_quality.png`: frozen-base quality diagnostics.
- `difference15.png`, `translations15.png`, `ink_variation15.png`: output and attribute diagnostics.

## Reproduction and provenance

The complete scientific implementation, original per-run JSON, configs, weights, evaluation references, plots, audit trail and protocol documents are retained in this directory. The experiment-specific executed environment is documented in `environment15.json`; dependencies are listed in `requirements.txt`. The top-level `bridge-grpo` lockfile is for Bridge13/14 and is not claimed to be a complete lock for this historical MNIST15 script set.

Useful entry points:
- `findings15.md` and `mnist15.md`: detailed scientific findings.
- `report_protocol15.md` and `methods15.md`: methods and protocol.
- `audit15.md`, `audit15_claims.md`, `audit_runtime15.md`, `audit15_update.md`: limitations and audit trail.
- `results/summary15.json` / `.csv`: aggregate metrics.
- `results/main/`: all 24 main run records and trained controller weights.
- `results/oracle_long/`: three long-oracle run records and weights.
- `configs/`: exact main, oracle, runtime-amended and smoke configs.

No additional research runs were launched during repository integration.
