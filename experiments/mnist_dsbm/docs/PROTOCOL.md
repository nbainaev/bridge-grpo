# MNIST DSBM research protocol

## Status and scope

This delivery contains an independently implemented training and evaluation
pipeline, experiment configurations, and bounded software tests. **The research
experiments described below have not been run as part of this delivery.** A
synthetic smoke pass can establish that a command, checkpoint, or gradient path
works; it cannot establish image quality, DSBM convergence, or a method ranking.
Smoke artifacts are marked `test_only` and must not pass a research quality gate.

The new reference is trained from scratch. No drift weights, scaler, or sampler
from the previous small Schrödinger Bridge Flow checkpoint are reused. The old
pilot motivates the checks below, but its results are not results for this
package. In particular, changing the noise coefficient of those old weights
would not constitute DSBM pretraining.

## 1. Data access and information boundaries

The supplied offline MNIST archive contains all examples of digits 1, 7, and 9,
and fixed smaller samples of other digits. It is not the full ten-class MNIST
training set. Preserve the archive's original sample identifiers and hashes.
Split the original TRAIN archive into stratified FIT and VAL using the declared
split seed. The original TEST archive is reserved for final evaluation. FIT and
VAL membership must be reproducible and disjoint by original identifier.

| Component | Permitted data | Selection and stopping |
|---|---|---|
| Pixel preprocessing | Fixed transform; statistics, if any, from FIT only | Frozen before model comparison |
| Reward classifier | FIT images and labels | VAL, then frozen |
| Independent evaluation classifier | FIT images and labels, different initialization/architecture | VAL, then frozen |
| Unconditional base bridge | FIT source and FIT full target class distribution | VAL base-quality gate |
| Binary-reward RL controller | FIT source samples, frozen base and terminal evaluator | Fixed budget; declared VAL protocol |
| Privileged AM | Same sources and base, plus a differentiable terminal proxy | Separate privileged track |
| Privileged supervised matching | FIT source and real FIT target subtype samples | Separate privileged track |
| Final report | TEST sources and real TEST references | Evaluation only |

The RL optimizer does not receive a target image loader. It may query the
frozen evaluator on generated terminal outputs. Training the evaluator and
base used target information earlier; that shared preparation cost and
information are acknowledged. The claim is that **fine-tuning receives scalar
feedback without target examples**, not that no target images ever existed.

Do not tune the task, select a bridge, choose an attribute threshold, select a
checkpoint, or stop training based on TEST. Previous research in this workspace
has already inspected the supplied TEST archive; this package enforces a fresh
procedural separation, but cannot make the archive historically unseen to the
researcher. Any later benchmark intended as a definitive result should use a
new reserved evaluation set or disclose this history.

## 2. What counts as DSBM pretraining

The algorithmic reference is [Shi et al., *Diffusion Schrödinger Bridge
Matching*, Algorithm 1](https://arxiv.org/html/2303.16852v3#S4), with the
[authors' repository](https://github.com/yuyang-shi/dsbm-pytorch) as a reference
for the distinction between IMF and IPF initialization. Our initial endpoint
coupling is independent, so the intended algorithm is **DSBM-IMF**.

For each complete cycle, train the backward drift against Brownian bridges
from the current endpoint coupling; simulate that drift from real target
samples to refresh endpoint pairs. Then train the forward drift on Brownian
bridges built from those pairs; simulate from real source samples to refresh
the next coupling. Retain the identity of each anchoring endpoint. An endpoint
cache is held fixed within its declared refresh interval, and its generation
must be detached from subsequent matching gradients. A pair of independently
trained transport networks, or a single independent-pair matching pass, is
not by itself a complete alternating DSBM procedure.

The implementation uses elapsed time from zero to one in each direction.
Backward training therefore swaps the endpoint roles. Do not both swap roles
and reverse the elapsed-time argument a second time. Intermediate states for
matching are newly sampled from the Brownian bridge conditional on cached
endpoints; earlier rollout interiors are not substituted for that reciprocal
projection.

For a constant diffusion coefficient and normalized duration one, the common
reference and discretization contract is

\[
X_t=(1-t)x_0+t x_1+\sigma\sqrt{t(1-t)}\,\xi,
\qquad
X_{k+1}=X_k+h b(X_k,t_k)+\sigma\sqrt h\,\epsilon_k.
\]

The Brownian forward regression target is
\((x_1-X_t)/(1-t)\); the backward elapsed-time version uses swapped
endpoints. Endpoint time truncation or loss weighting must be declared in the
configuration and recorded with the checkpoint. They are numerical choices,
not evidence that the finite learned process satisfies exact endpoint
constraints. Both drifts start from fresh CNN initialization.

The shipped implementation samples matching times uniformly from the EM left
grid `k / steps`, including zero and excluding one. It therefore trains a
finite-grid approximation, with final matching time `1 - 1 / steps`; it does
not silently substitute a continuous-time integral. `loss_weighting="none"`
uses coordinate-mean squared drift error divided by `sigma**2`.

All sampler steps, including the final one, have variance
\(\sigma^2h I\). There is no deterministic final drift step and no state
clipping inside the Gaussian dynamics. Clipping is an output decoding choice;
its frequency and magnitude remain observable quality diagnostics. Changing
the number of EM steps refines a fixed diffusion coefficient, rather than
changing the effective diffusion as in the old sampler.

Finite CNN fitting, endpoint caches, and EM simulation introduce errors.
The package implements the algorithm; a short run must not be described as a
converged Schrödinger bridge without endpoint and discretization evidence.
Resumption is supported only at the documented checkpoint boundaries, with
model, optimizer, RNG, coupling, and completed-work metadata restored as
required by that boundary.

## 3. Task family and frozen reward

The configuration family separates the base transport from its adaptation:

| Base transport | Fine-tuning event | Purpose |
|---|---|---|
| 1 → 7 | Target class and high ink mass | Primary visually simple attribute task |
| 1 → 7 | Target class and fixed slant criterion | Attribute change beyond total intensity |
| 7 → 9 | Target class and high ink mass | Different source/target geometry |
| 1 → balanced mixture of 7 and 9 | Class 9 | Categorical redistribution after broad pretraining |

Use only task configurations actually present in `configs/`; the table is a
protocol family rather than a claim that every combination has run. The
1 → 7 ink, rare-ink, and slant tasks reuse the same base checkpoint. The mixture task's base
must use its declared fixed balanced target sampling, not the empirical class
imbalance of the supplied archive. Balanced pools remain exactly balanced
under a size limit; when the limit is not divisible by the number of classes,
the returned count is rounded down to the nearest complete balanced group.

The binary reward has the form

\[
R(y)=\mathbf1\{\arg\max C_R(y)\in\mathcal C\}
      \mathbf1\{a(y)\ge\tau\},\qquad y=d(X_1).
\]

The second indicator is omitted for a class-only task. Class membership uses
the frozen classifier's argmax; a confidence threshold is not part of this
criterion. `C_R` is frozen;
`d` is the declared pixel decoding map; `a` is deterministic. Ink mass means
mean pixel intensity. It is not a pure stroke-thickness measurement: larger
digits, background intensity, or artifacts can increase it. A slant task must
declare its coordinate orientation, intensity weighting, and treatment of
nearly empty images. Here the coordinates `(u,v)` span [-1,1], with `v`
increasing down the image. Intensity-weighted centered moments define
`slant = -cov(u,v) / (var(v) + 1e-4)`, with total intensity bounded below by
`1e-6` only in the moment denominator. A positive value means the upper part
leans right relative to the lower part; a blank image has slant zero. The
slant task uses the predeclared threshold `0.15`.

A fixed threshold is declared before the run. The config mode
`attribute.threshold_mode="base_quantile"` is calibrated once using
**uncontrolled base generations from VAL sources**,
then frozen and bound to the task, base, evaluator, and preprocessing hashes.
Calibration is not repeated for each method or seed. Nominal and rare-success
tasks have predetermined quantiles `0.80` and `0.97`; do not move a threshold after
seeing TEST or a favored method's outcome. A quantile among class-valid
generations is not the same as the unconditional success probability. Record
the exact calibration population and the measured unconditional probability.
The implementation takes the quantile among generations whose frozen reward
classifier predicts the requested target class, with at least the configured
`min_accepted` examples.

All black-box methods receive the hard reward under `no_grad` only at the
terminal image. There are no intermediate task rewards and no gradient through
the binary criterion. An explicit path-KL regularizer is recorded separately
from the task reward. Nonfinite paths or evaluator outputs are numerical
failures, not silently converted into ordinary low-reward examples.

## 4. Gate the base before comparing fine-tuning algorithms

The default planned VAL gates require class accuracy at least 0.90 and no
more than 0.05 below the corresponding real-data classifier accuracy. Feature
SW1 must be no larger than the maximum of three times the declared real-real
reference and 0.05. Mean absolute clipping distortion must be at most 0.02 in
decoded pixel units. Class-mixture total variation must be at most `0.10`,
each quality record must have at least `256` examples, and evaluator accuracy
must be at least `0.95`. These are predeclared engineering admission thresholds,
not statistically derived guarantees or achieved scores. The actual configured
values, sample counts, uncertainty, and real-real reference must be saved.

Apply the relevant gate to **both forward and reverse transport** using VAL,
and check the frozen evaluator's own adequacy on real VAL. The evaluator
minimum applies to its overall accuracy and every reported per-class
accuracy; the required sample count is checked independently. A forward class
score alone does not establish a good bridge. Also inspect fixed image grids,
class confusion, mode proportions, attribute histograms, feature diversity,
clipping mass, and numerical failures. A synthetic test may exercise gate
logic with fabricated metric records, but those records are not base-quality
measurements.

Research commands must fail closed on a failed or missing gate, nonfinite
metrics, mismatched model/evaluator/task/data hashes, or `test_only` artifacts.
Do not silently bypass a failed gate to produce an attractive RL table. If the
base fails, report it and spend the next declared budget on base preparation.
A latent DSBM or a larger CNN can be a separate follow-up, with its own
representation, preparation cost, and quality gate; it is not an invisible
substitution within a comparison.

## 5. Control objective, likelihoods, and what the tilt means

The base and both evaluators are frozen. Every method gets the same small
residual CNN architecture, initialization law, source distribution, and
sampler. In this package, controller output is a diffusion-scaled **drift**:

\[
X_{k+1}=X_k+h b_0(X_k,t_k)+\sigma h v_\theta(X_k,t_k)
             +\sigma\sqrt h\,\epsilon_k.
\]

At a transition sampled by the old controller, with
\(\Delta v=v_\theta-v_{\rm old}\), the exact conditional expressions are

\[
\log\rho_k=\sqrt h\,\epsilon_k^\top\Delta v
                    -\frac h2\|\Delta v\|^2,
\qquad
\mathrm{KL}_k=\frac h2\|v_\theta\|^2.
\]

The coordinate norm sums all pixels. Hiding a division by image dimension
would change the effective temperature. These units differ from the old
pilot's per-step innovation shift. A copied RAM or AM target therefore needs
an explicit unit conversion, not merely a renamed variable.

The basic objective is

\[
\max_{P:\,\mathrm{Law}_P(X_0)=\mu}\;\mathbb E_P R(X_1)
                         -\beta\,\mathrm{KL}(P\Vert P_{\rm base}),
\]

where the constraint fixes the starting marginal to `mu`. With an
unrestricted conditional path family, the optimizer has density

\[
\frac{dP^*}{dP_{\rm base}}
 =\frac{\exp\{R(X_1)/\beta\}}{Z(X_0)},
\qquad
Z(x)=\mathbb E_{P_{\rm base}}[e^{R(X_1)/\beta}\mid X_0=x].
\]

This preserves the source distribution. A global endpoint tilt instead uses
a single normalizer; lifting it naively to paths changes the source marginal
in proportion to `Z(x)`. Consequently a fixed-source reward controller is not
automatically an exact two-marginal image TSBM solver. This package does not
assert that the earlier 2D image-corrector formula applies to CNN drifts.
Distance to a reweighted base-output distribution may be a diagnostic, with
importance-weight ESS reported, but is not proof of an achieved global tilt.

## 6. Comparators and privilege levels

`GRPO-LOO`, `EA-GRPO`, and `EA→GRPO` are research variants of this project.
Published-method adapters must be labeled as adapters, with their actual
objectives and deviations documented in [RL.md](RL.md). In particular:

- DPOK supplies a policy-gradient and KL comparison; a local KL surrogate is
  not silently equated with the full derivative of path-occupancy KL.
- Flow-GRPO contributes group-standardized advantage and clipped policy
  updates. This reference is already an SDE, so its original ODE-to-SDE
  conversion is not reproduced by renaming the model.
- RAM-local denotes the local finite-step estimator, not the full analytic
  noising construction or every guarantee of the original RAM paper.
- AM receives a differentiable terminal proxy through the frozen reward
  classifier. It is separately privileged and is still evaluated with the
  same hard reward and independent evaluator.
- Supervised matching sees actual FIT target subtype images. It is a
  ground-truth privileged comparator, not black-box RL.

For the supervised comparator, select the real FIT target label and apply
the **same frozen attribute criterion**. Record any additional frozen reward
classifier filter explicitly. Never recalibrate its threshold on privileged
images or substitute TEST examples. Use the same frozen base and residual
controller when comparing parameter-limited fine-tuning. Matching against
independent real endpoint pairs is supervised bridge matching; call it
alternating DSBM only if it actually performs the alternating coupling updates.

Each EA pilot/proposal terminal score counts toward the query budget. An
exploration bonus is an algorithmic modification, not a new task reward from
the environment. If biased proposal sampling or reward modification is used,
disclose it and do not claim an unbiased gradient of the unchanged objective.
No method may drop difficult source groups to improve its reported rate.

## 7. Budgets, rare events, and reporting

Pair methods by the same frozen base seed and controller seed, but vary those
two sources of uncertainty separately. A study with several controllers on a
single base measures controller variability conditional on that base, not
pretraining uncertainty. Repeated evaluation rollouts do not create additional
independent model seeds.

Before final runs, declare the number of tuning configurations, VAL samples,
reward calls, and selection rule for every method. Equal default hyperparameter
values are not automatically fair tuning. Report all declared seeds and
failures, including outliers. Do not replace a failed seed without retaining
the failure in the report.

Keep separate ledgers for fresh terminal reward queries, smooth privileged
queries, oracle target samples, optimizer updates, sampled transitions,
base/controller/evaluator calls, wall time, and peak memory where available.
The same query budget can entail different costs. PPO reuse does not create
new queries but does create optimizer work; multiple epochs are needed to
exercise clipping away from a fresh policy ratio of one. Shared preparation
and tuning costs are reported outside each fine-tuning run, rather than
disappearing from the resource account.

For binary rewards and group size `G`, measure per-source success estimates,
all-failure and all-success groups, mixed-reward groups, advantage norms, and
gradient norms. The probability of a mixed group at source success `p` is
`1 - p**G - (1-p)**G`. Substituting a pooled `p` can overstate information when
success is concentrated in a few source styles. Report how many sources and
independent continuations support the diagnostic. A zero-reward group does
not acquire task information merely because its advantage normalization was
changed.

Final evaluation includes target-class accuracy, frozen-evaluator success,
independent-classifier/attribute success, feature-distribution distance to
real TEST subtype images, diversity, clipping diagnostics, and fixed
source→translation grids. SW1 uses fixed projections and feature statistics
defined without TEST fitting. Each projected empirical 1D Wasserstein distance
is integrated exactly, including unequal generated/reference sample counts;
the mean over a finite set of directions estimates sliced W1. If KID is added,
report its estimator and subset
sizes rather than calling classifier-feature KID an ImageNet FID.

Report complete learning curves and normalized trapezoidal AUC over the
declared fresh reward-query interval, including the baseline at zero queries.
Only compare AUC values over the same interval and evaluation schedule. Keep
evaluation-only queries separate from training queries, and disclose both.
AM's extra gradients and the oracle's real examples prevent interpreting
their query-axis curves as equal-information comparisons. Report endpoint
scores as well as AUC; a fast early improvement need not persist.

## 8. Required software checks before research execution

The suite should verify matching direction and anchoring, Brownian variance,
all-step EM noise, analytic Gaussian log-ratio/KL, frozen-base gradients,
zero-initialized controller identity, checkpoint round-trip/resume, terminal
reward detachment, oracle split restrictions, accounting, and gate failure
cases. Config and CLI checks must not launch full training runs.

A bounded synthetic end-to-end pass may make a few updates solely to test
these interfaces. Its outputs live in temporary or explicitly test-only
locations and cannot be selected as a research checkpoint. The final testing
report states the exact commands, counts, failures, and limitations; no
accuracy, efficiency, or algorithm-superiority claim is inferred from those
checks.
