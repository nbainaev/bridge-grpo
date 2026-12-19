# Why adaptive exploration loses on 2D navigation

## Material Passport

- Origin Skill — ARS experiment-agent
- Origin Mode — code experiment and diagnostic analysis
- Origin Date — 2026-12-19
- Verification Status — all 108 runs completed and checked against the manifest
- Version Label — exp_result_v1
- Upstream Dependencies — archived terminal navigation bridge, [experiment protocol](plan.md), and [prior navigation benchmarks](../../figures/generated/tsbm/main_branching/REPORT.md)

## The auxiliary loss explains most of the flat AE deficit

The shifted rollouts produced more collision-free successes when the underlying policy was still poor. At the first update, paired shifted and unshifted rollouts used identical Brownian noise. On Zigzag, success went from 1.6% to 13.1%, and on U-trap, from 5.1% to 20.6%. The same examples therefore support using the proposals for exploration. The main loss came from how the archived update used the resulting successes.

The auxiliary objective averages over successful shifted trajectories only. Its influence can stay large even when there are very few such trajectories. On Zigzag and U-trap, the median auxiliary gradient norm was 2.90× and 1.49× the policy gradient norm among sampled batches with elites. Mean importance weights for such elite trajectories were 0.30 and 0.22, respectively. Applying those weights to imitation reduced the deficit, and normalizing the auxiliary loss across all batch transitions gave almost the same performance as removing imitation.

| Map | GRPO | Archived EA | EA without imitation | EA with IS-weighted imitation | EA with batch-normalized imitation | EA with half-sized shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zigzag | 0.228 | 0.142 | 0.207 | 0.186 | 0.207 | 0.172 |
| U-trap | 0.247 | 0.193 | 0.241 | 0.220 | 0.241 | 0.216 |
| Deep Wall | 0.098 | 0.147 | 0.090 | 0.139 | 0.093 | 0.139 |

Values are mean AUC SPL across six paired seeds. Each run used 614,400 training transitions and 320 optimizer updates. Larger values are better. [Per-method estimates and paired intervals](summary.csv)

Turning off imitation while retaining the same proposals and importance weights increased AUC SPL by **0.065 [0.054, 0.078]** on Zigzag and **0.047 [0.035, 0.062]** on U-trap. This recovered **75%** and **89%** of their respective gaps to GRPO. Final collision rates fell from 19.7% to 14.8% on Zigzag and from 12.2% to 8.1% on U-trap. The remaining Zigzag AUC gap for shifted rollouts alone was 0.021 [0.003, 0.040] below GRPO.

Deep Wall showed the opposite effect. Removing imitation reduced AUC by **0.057 [0.032, 0.081]**, and the archived AE arm led GRPO on AUC by **0.049 [0.030, 0.070]**. At the first update, shifted replay increased collision-free success from 0.4% to 3.3%. In sampled late batches it reduced success from 38.5% to 16.7% across 96 paired trajectories. Temporary shifts and imitation helped discover a route early, as measured by learning-curve AUC. The final SPL point estimate was 0.285 for archived EA and 0.292 for GRPO. This motivates conditioning the amount of imitation on whether the current policy still needs exploratory help.

## Branching adds a separate failure mode

At the fixed 16-step split, failed pilot groups already contained a collision in their shared prefix in **56.1%** of cases on Zigzag, **63.8%** on U-trap, and **44.7%** on Deep Wall. Every continuation of one of these prefixes receives zero SPL regardless of its later behavior. At depth 8, the rates were 8.0%, 11.5%, and 0.5%, respectively. The probe froze the original DSBM, used 12,288 prefixes per depth and map, and paired the retry noise with and without a continuation drift. These percentages describe trigger eligibility under the frozen starting policy. [Branch probe records](results/branch_probe.json)

The prior trained branching benchmark measured the effect of adding AE to the same branching backbone. On Zigzag it reduced AUC by 0.067. On U-trap the difference was −0.007, with an interval spanning zero. On Deep Wall it improved the point estimate by 0.016, while both branching arms remained well behind flat GRPO. A collision-free-prefix gate would prevent spending exploration on already-disqualified paths. The effect of that gate on trained branching performance remains unmeasured. [Matched branching benchmark](../../figures/generated/tsbm/main_branching/REPORT.md)

## Reproducibility

The 108 training runs used 20 single-threaded workers on the old CPU server. The parity check matched archived Deep Wall GRPO and EA training tensors and held-out metrics before launch. The new server was unavailable to this session because SSH host-key verification failed. Paired bootstrap intervals use six controller seeds and one fixed DSBM checkpoint. The flat ablation uses the archived trainer and may produce different absolute values from the earlier benchmark. Its effects are computed within the new matched matrix. The branch probe is a fixed-policy diagnostic rather than a trained branch-depth ablation. [Run manifest](results/manifest.json) · [Raw runs](results/) · [Ablation source](diagnose.py) · [Branch probe source](branch_probe.py)
