# Reward-gated exploration on the archived bridge

The 126 new runs use six paired control seeds, the original navigation DSBM, 614,400 training transitions and 320 updates per run. Previous GRPO and archived EA scores use identical base weights, evaluation seeds, network architecture and training budgets. The task-family comparison uses one frozen DSBM training seed.

## Navigation ablation

Each group uses 12 unshifted rollouts and four proposal slots. Archived EA perturbs the four slots after an unsuccessful pilot group and imitates collision-free successes. Reward gating instead accepts a shifted trajectory if its terminal reward minus KL cost exceeds the best unshifted return in its group by 0.10. The cost uses the shifted drift. The PPO term retains exact mixture importance weights. Amplitude and triggering are varied separately. A value of 1 in the importance-weight column indicates equal density under the old policy and the proposal mixture.

| Map | Method | SPL | AUC SPL | AUC change vs GRPO, paired 95% CI | Trigger rate | Elite rate among shifted | Mean elite IS weight | Mean reward shift vs ordinary retry |
|---|---|---:|---:|---|---:|---:|---:|---:|
| zigzag | gate4 | 0.291 | 0.143 | -0.065 [-0.075, -0.056] | 27.2% | 11.2% | 0.267 | +1.070 |
| deep_wall | gate4_always | 0.222 | 0.120 | +0.015 [-0.027, +0.056] | 100.0% | 4.6% | 0.316 | -3.003 |
| deep_wall | gate4 | 0.285 | 0.138 | +0.033 [-0.008, +0.076] | 32.2% | 12.2% | 0.242 | +0.266 |
| u_trap | gate4 | 0.335 | 0.189 | -0.036 [-0.044, -0.026] | 14.2% | 15.5% | 0.286 | +2.151 |
| deep_wall | gate2 | 0.306 | 0.142 | +0.037 [-0.009, +0.087] | 37.6% | 9.0% | 0.697 | +0.424 |
| u_trap | gate4_always | 0.274 | 0.170 | -0.055 [-0.060, -0.052] | 100.0% | 3.0% | 0.450 | +0.269 |
| zigzag | gate2_always | 0.247 | 0.135 | -0.073 [-0.080, -0.068] | 100.0% | 4.9% | 0.896 | -0.085 |
| u_trap | gate2 | 0.360 | 0.213 | -0.012 [-0.017, -0.007] | 12.3% | 12.1% | 0.723 | +1.007 |
| deep_wall | gate2_always | 0.237 | 0.123 | +0.018 [-0.019, +0.059] | 100.0% | 5.3% | 0.824 | -0.457 |
| u_trap | gate2_always | 0.304 | 0.188 | -0.037 [-0.040, -0.034] | 100.0% | 4.4% | 0.946 | +0.073 |
| zigzag | gate2 | 0.328 | 0.170 | -0.039 [-0.049, -0.030] | 25.4% | 8.5% | 0.708 | +0.254 |
| zigzag | gate4_always | 0.216 | 0.116 | -0.092 [-0.109, -0.077] | 100.0% | 4.4% | 0.385 | +0.138 |

## Joint navigation and terminal tilt

The environment keeps the same collision and length penalties and adds log(3) for the upper side. The two target components retain their original centres and widths and have nominal masses 25% lower and 75% upper. The dual variant uses fresh evaluation-free training probes to update a scalar terminal potential controlling upper-mode mass. All joint variants consume an equal 163,840 additional probe transitions. This feedback targets the two masses. Sliced Wasserstein-1 independently checks the full terminal distribution. Upper mass includes all endpoints assigned to the upper component. Goal capture reports the fraction inside either goal disk.

| Map | Method | SPL | AUC SPL | Upper mass | Mean absolute mode error | SW1 | Goal capture | Median train CPU s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| u_trap | joint_dual | 0.373 | 0.230 | 65.5% | 0.248 | 0.195 | 83.5% | 14.64 |
| u_trap | joint_gate | 0.314 | 0.185 | 97.4% | 0.224 | 0.208 | 81.3% | 14.78 |
| zigzag | joint_gate | 0.231 | 0.124 | 96.6% | 0.216 | 0.236 | 76.8% | 14.57 |
| deep_wall | joint_gate | 0.000 | 0.003 | 81.8% | 0.072 | 0.093 | 81.8% | 14.71 |
| zigzag | joint_grpo | 0.365 | 0.205 | 45.4% | 0.296 | 0.237 | 83.3% | 14.61 |
| deep_wall | joint_dual | 0.000 | 0.000 | 84.0% | 0.090 | 0.099 | 84.7% | 14.69 |
| u_trap | joint_grpo | 0.376 | 0.230 | 55.3% | 0.278 | 0.233 | 83.0% | 14.85 |
| zigzag | joint_dual | 0.358 | 0.202 | 64.8% | 0.263 | 0.221 | 82.6% | 15.20 |
| deep_wall | joint_grpo | 0.000 | 0.000 | 86.9% | 0.119 | 0.128 | 84.4% | 14.67 |

Figure error bars indicate ±1 standard error across six seeds. Paired bootstrap CIs for the ablation are exploratory. The joint feedback limits one terminal statistic and is a distinct implementation from the archive's finite-basis TSBM corrector.
