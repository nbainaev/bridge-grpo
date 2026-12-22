# Bridge14: preregistered working protocol

Date: 2026-12-22. Written before any held-out controller runs.

Main question: does early EA exploration transfer across independently trained
DSBM checkpoints, and can it be followed by exactly ordinary GRPO without losing
the learning-speed benefit? A separate validation-only diagnostic isolates the
extra advantage bonus from shifted sampling and the 4+4 baseline.

Six algorithm families receive 12 configurations × two validation seeds on the
legacy checkpoint only. The validation and main horizons are both300 batches.
Selection uses normalized SW1 AUC against the frozen model's actual exponential
tilt. All settings are fixed before evaluating the three new bases.

Main test: seeds401,402,403 for pretraining; controller seeds201–210 nested within
each base. Seven methods: DPOK, Flow-GRPO objective adapter, RAM-local, GRPO-LOO,
fixedEA, AM with a differentiable sigmoid oracle, and EA→GRPO. Last method inherits
fixedEA optimizer settings; fullEA on batches1–25, linear taper26–49, ordinary
GRPO from50 onward including common LOO8 baseline, one vectorized rollout, and no
shifted innovation. Adam and corrector states are retained. Earlier exploration
remains a biased surrogate. Main path budget:300×12×8=28,800 scored rollouts.

Every base has its own generated calibration and initial corrector, fingerprinted
65,536-sample val/test reference pools. Primary target is actual frozen terminal
law times exp(R); ideal finite-tilt GMM is a separate diagnostic. No target data
or endpoint geometry is available to black-box updates. Task reward only at
endpoint: -5*I(y2<=0). KL is a separate regularizer. AM alone has smooth reward
gradient access and therefore a different training oracle/objective.

Statistics: report each of three base-level means, grand mean over equally
weighted bases, and paired differences averaged within base. Controller-only
intervals must not be presented as population uncertainty over pretraining.
Exploratory hierarchical bootstrap can be displayed but3 outer seeds remain a
limitation. Primary metric AUC SW1 vs reward queries; finalSW1, last-third SW1,
pathKL, mass balance, trigger fraction, optimizer updates and transitions are
secondary. Evaluation and shared setup costs are separated from training.

Mechanism diagnostic, legacy validation only: eight new controller seeds41–48,
EAfull / EAdrift-only / zero-shift zero-bonus split4+4 / optimizer-matched GRPO /
EA→GRPO. All use fixedEA's selected LR/epochs and no extra tuning. These are
labelled ablations and never passed off as published baselines. Their conclusions
do not change the precommitted main test.

Pretraining: alternating DSBM Markovian projections, identical protocol across
three random seeds;30 stages×400 updates/direction, pair pool8192, validation
selection of checkpoint stage based only on forward/reverse marginal fit.
This changes training length/calibration from bridge13, so new results are not
an isolated pretraining-seed perturbation of its checkpoint.

## Numerical-failure handling, fixed before held-out runs

Expanded validation revealed three numerical failures in RAM settings. A failed
trial is retained as a structured result with its seed, config, batch and partial
query/update counts. A configuration with a failure in either validation seed is
ineligible for selection. Failed attempts are not replaced with successful seeds.
The three failures were rerun once to recover structured diagnostics after the
initial runner stopped without saving their partial state; reruns are not new
independent scientific trials and add diagnostic compute.

If a selected method fails in the held-out phase, retain that failure and do not
retune on test. Report failure counts before finite-run accuracy. Any mean formed
from completed runs must be labelled conditional on completion and cannot support
an unconditional superiority claim. Nonfinite outcomes have no finite SW1; no
arbitrary numeric penalty or silent exclusion is allowed. Complete-pair effects
are explicitly conditional if either method has failed runs.
