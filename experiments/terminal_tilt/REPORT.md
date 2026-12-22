# Terminal-reward tilt

The single-base and multi-base studies compared GRPO and exploration variants
on an endpoint-only 2D tilt. Each study evaluated against the actual frozen
bridge’s tilted endpoint distribution. Lower sliced Wasserstein-1 AUC indicates
faster distribution matching. The single-base and multi-base studies use
different frozen bases and protocols, so compare scores within a row.

| Study | Design | GRPO-LOO SW1 AUC | EA-GRPO SW1 AUC |
|---|---|---:|---:|
| Single frozen base | 72 tuning runs and 70 main runs | 0.473 | 0.158 |
| Multiple pretrained bases | 3 bases × 10 controller seeds × 7 methods, with 209 completed main attempts | 0.1837 | 0.1084 |

The single-base result improved AUC, with similar final SW1. The multi-base
cluster confidence interval for the AUC improvement included zero. The
rollout-based RAM adaptation showed large finite outliers in the multi-base
study. These runs are separate from the paper’s numerical-gap experiments.

[Archived 4→2 tilt curves](../../figures/generated/tsbm/tsbm_tilt.pdf) ·
[Branching and exploration follow-up](../../figures/generated/tsbm/branching/REPORT.md)
