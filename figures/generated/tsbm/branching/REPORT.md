# Branching and adaptive exploration on archived TSBM

Eight methods across six paired seeds used the archived frozen 4→2 DSBM, its scalar TSBM corrector and the same 4,546-parameter controller. Each run used 576,000 unique training transitions, 600 Adam updates and six corrector stages. Flat batches use 12 starts by eight trajectories. Branching batches use the same 12 starts, two independent 16-step prefixes per start and six 24-step continuations per prefix. The prefix advantage uses the other independent root at that start. Adaptive runs use ordinary pilot continuations for their prefix updates.

AE imitation uses bounded coherent drift if every ordinary pilot fails and imitates successful shifted continuations. Path IS uses the conditional suffix likelihood ratio. The smaller shift reduces path divergence. The reward-gated variant also reduces the shift and imitates proposals only when their corrected return less shifted KL exceeds the best pilot by 0.10. Reported CIs bootstrap paired differences across six seeds. Negative AUC differences favor the listed variant. Timing excludes held-out evaluation and reflects concurrent runs.

Branching GRPO minus flat GRPO AUC difference +0.0465 with paired 95% CI [-0.0653, +0.1674].

| Method | SW1 AUC | Final SW1 | Final upper mass | Δ AUC vs GRPO, paired 95% CI | Early trigger | Early novel success | Early successful IS weight | Early IS ESS |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| flat_grpo | 0.482 | 0.121 | 98.8% | +0.000 [+0.000, +0.000] | 0.0% | 0.0% | 0.000 | 0.0% |
| flat_ae | 0.211 | 0.120 | 99.3% | -0.271 [-0.332, -0.210] | 17.3% | 19.1% | 0.261 | 10.0% |
| flat_gate | 0.331 | 0.116 | 99.1% | -0.151 [-0.219, -0.100] | 44.1% | 6.3% | 0.544 | 34.1% |
| branch_grpo | 0.529 | 0.120 | 99.6% | +0.000 [+0.000, +0.000] | 0.0% | 0.0% | 0.000 | 0.0% |
| branch_ae | 0.168 | 0.125 | 99.9% | -0.361 [-0.439, -0.281] | 18.9% | 11.9% | 0.271 | 4.5% |
| branch_is | 0.536 | 0.128 | 99.5% | +0.007 [-0.084, +0.103] | 48.1% | 5.6% | 0.160 | 2.9% |
| branch_is_low | 0.501 | 0.126 | 99.5% | -0.028 [-0.102, +0.032] | 48.2% | 1.9% | 0.691 | 32.6% |
| branch_gate | 0.400 | 0.133 | 98.2% | -0.129 [-0.201, -0.059] | 46.7% | 2.9% | 0.686 | 33.1% |

The early diagnostics cover the first 25 batches. Success and ESS are conditional on shifted proposals. The figure bands show ±1 standard error across seeds. The tested branching schedule is fixed at step 16 and the bridge checkpoint is fixed across all runs.

## Fixed-policy proposal replay

Both shift sizes used the same starts, prefix noise, pilot outcomes and exploration directions over 128 batches with a zero controller. No parameter updates were made. ESS is computed over shifted proposals.

| Shift amplitude | Shifted proposals | Positive terminal reward | Mean IS weight of positive proposals | IS ESS fraction |
|---|---:|---:|---:|---:|
| 3 | 4326 | 4.4% | 0.070 | 1.1% |
| 1.5 | 4326 | 1.1% | 0.451 | 29.3% |

## Direct comparison with flat AE

Branching AE minus flat AE AUC -0.043, paired 95% CI [-0.057, -0.030].
Branching AE minus Branching GRPO final SW1 +0.004, paired 95% CI [-0.004, +0.014].
