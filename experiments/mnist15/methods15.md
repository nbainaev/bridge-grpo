# MNIST15: mathematical specification and implementation boundaries

This document describes the executed CPU pilot. Numerical results are reported
separately. The supplied checkpoint is a small independent reproduction of
*Schrödinger Bridge Flow for Unpaired Data Translation*, not an official DSBM
checkpoint. No base-model pretraining or base-parameter update is performed.

## 1. Data, task and frozen evaluators

The supplied offline MNIST TRAIN data are stratified into 80% FIT and 20%
validation using seed 1501. The split contains 18,525 FIT and 4,631 validation
examples across ten classes. All digit 1, 7 and 9 examples are supplied; the
other classes are fixed subsamples. The original MNIST TEST archive is used
only for evaluation by the current controlled experiment.

Two distinct classifiers are fitted on FIT: a reward CNN and an independent
evaluation CNN. Each has a fixed eight-epoch training budget; validation macro
accuracy selects its checkpoint. The independent model has a different
architecture and seed, but shares the dataset and is not statistically
independent of every possible data bias. Its 64-dimensional penultimate
features are used for distribution evaluation. Both networks are frozen for
all controller runs. AM may differentiate through the frozen reward network
with respect to its input; black-box methods may not.

The selected leg is digit **1 → 7**, chosen using generated validation outputs
and independent-classifier target accuracy. The fixed attribute is mean ink:

\[
I(y)=\frac1{1024}\sum_{j=1}^{1024}y_j,\qquad
\tau=0.1549670696258545.
\]

Here \(y\) is the decoded, clipped 32×32 grayscale image in [0,1]. Mean ink
measures average intensity/ink mass. It is not a pure estimate of stroke width:
larger digits, additional lines or background intensity can increase it.
Independent class accuracy, distribution distances and image grids are needed
to interpret any improvement in this attribute.

The hard terminal score is

\[
R(y)=\mathbf1\{\arg\max_c C_R(y)_c=7\}
      \mathbf1\{I(y)\ge\tau\}.
\]

The threshold was selected on frozen-model validation generations to produce
approximately 5% initial success. Target TRAIN images were not used to set it.
The same fixed threshold and reward classifier are used throughout training,
evaluation and selection of the privileged real-target subset. No intermediate
task reward is generated. The hard scoring function executes under
`torch.no_grad()`.

An earlier discarded scratch session inspected TEST outputs and monitored a
discarded classifier on TEST. The fresh classifiers, task choice and all
current controller settings use FIT/validation; the final configuration was
locked before TEST reference construction, except for a later CPU-only thread-allocation amendment in `runtime_amendment.json` (no algorithm/data/reward change). This does not retroactively make
TEST pristine to the researcher. That earlier exposure remains a limitation.
The current FIT/validation split also does not imply that the supplied legacy
base had never encountered those TRAIN examples during its original training.

## 2. Actual discrete base and controller

Raw pixels are resized by PIL bilinear interpolation to 32×32 and transformed
by the archived per-pixel affine scaler. Let \(x\in\mathbb R^{1024}\) denote
this normalized state and \(d(x)\) the inverse affine transform followed by
clipping to [0,1]. Clipping is used for decoding/scoring, not inside the
stochastic state evolution. Thus the transition likelihood below remains a
Gaussian likelihood on the unbounded normalized state.

The forward drift \(b_0(x,t)\) and its stage/time embedding are frozen. There
are 84,529 parameters per direction including the embedding. The backward
direction is loaded correctly and audited, but is not trained or used to
construct the controller updates in this one-leg experiment.

Let \(N=30\), \(K=N-1=29\), \(h=1/30\), and \(\epsilon=10\). For the
first K steps, the supplied upstream sampler has

\[
m_k(x)=x+h b_0(x,t_k),\qquad
s=\sqrt\epsilon\,h,\qquad q=s^2=\epsilon h^2=1/90.
\]

The controlled transitions are

\[
X_{k+1}=m_k(X_k)+s\,u_\theta(X_k,t_k)+s\,\xi_k,
\quad \xi_k\sim\mathcal N(0,I),\quad k=0,\ldots,K-1.
\]

The final step is the same frozen deterministic map for every method:

\[
X_N=m_{N-1}(X_{N-1}).
\]

There is **no final noise and no final controller output**. The learnable
controller is a three-layer CNN with channel counts 2→12→12→1, 3×3 kernels,
two SiLU activations, and a time plane concatenated to the normalized image
divided by 10. Its output is unbounded and has 1,645 parameters. The final
convolution is initialized to zero, so the initial controlled law equals the
supplied base law. Hidden-layer initialization varies with controller seed.

Controller outputs are in units of one transition noise standard deviation.
The equivalent drift perturbation is \((s/h)u_\theta=\sqrt\epsilon u_\theta\).
This differs from the previous 2D experiment's continuous-control convention.

### Standard Euler–Maruyama diagnostic

Standard EM would have \(s_{EM}=\sqrt{\epsilon h}\), variance 1/3 per step,
and noise on all 30 steps. Its nonfinal variance is 30 times the upstream
variance. The supplied adapter's `euler` flag still suppresses final noise,
so `prepare15.py` implements the all-step standard-EM diagnostic separately.
That diagnostic uses the same fixed weights and is not used for RL training.
Changing only the sampler does not create a properly trained DSBM checkpoint.
The upstream training interpolation itself used Brownian noise with
diffusivity 10, which is not the sampler's effective diffusivity \(q/h=1/3\).

Changing N while keeping the upstream epsilon fixed changes q/h; it changes
the process rather than merely refining a discretization of one fixed SDE.

## 3. Exact Gaussian likelihood and KL for this sampler

At a transition sampled using the old controller, define

\[
e_k=\frac{X_{k+1}-m_k(X_k)}s-u_{old}(X_k,t_k),\qquad
\Delta u_k=u_\theta(X_k,t_k)-u_{old}(X_k,t_k).
\]

The exact conditional log-density ratio is

\[
\log\rho_k=e_k^\top\Delta u_k-\tfrac12\|\Delta u_k\|_2^2.
\]

The conditional KL to the frozen Gaussian transition is

\[
c_k(\theta)=\tfrac12\|u_\theta(X_k,t_k)\|_2^2.
\]

Both expressions **sum all 1,024 pixel coordinates**. No division by image
dimension is hidden in these formulas. The path KL is the expectation of the
sum of these costs over the 29 stochastic steps. The identical final
deterministic kernel cancels in the path likelihood ratio and contributes zero
conditional KL. There is no division by a fictitious final variance. If that
map were changed by the controller, these Dirac transition kernels would not
in general admit the same likelihood calculation.

The basic fixed-source control objective is

\[
J(\theta)=\mathbb E_{P_\theta}[R(d(X_N))]
          -\beta\,\mathbb E_{P_\theta}\sum_{k=0}^{K-1}c_k(\theta),
\qquad \beta=0.02.
\]

KL is an explicit regularizer, not an intermediate task reward. For methods
using suffix returns, the detached value at sampled step k is

\[
V_{i,k}=R_i-\beta\sum_{j=k+1}^{K-1}c_{i,j}(old).
\]

The current cost is handled explicitly in the surrogate; it is not also added
to this suffix. All eight selected times in a batch are sampled uniformly
without replacement from the 29 stochastic steps. Losses average over times
and trajectories. For the corresponding full summed policy-gradient objective,
this time average introduces a common constant factor 1/K; it does not replace
the path KL by a pixel-averaged or shortened-horizon KL.

## 4. Fixed source is not automatic global marginal tilting

Source examples are sampled from the unchanged empirical FIT digit-1 law.
Every sampled source group and every generated endpoint is retained. EA
branches within groups; it does not reweight or reject initial states. This
preserves the input distribution, but is distinct from preserving the visual
content of each input. A centroid-shift diagnostic is not a guarantee of
semantic content preservation, and an independent-pair oracle does not impose
such a pointwise guarantee.

Let \(P_0\) be the joint frozen path law with source marginal \(\mu\). Over
arbitrary conditional path laws with this fixed source, the unrestricted
optimizer of reward minus path KL is

\[
\frac{dP^*}{dP_0}(\tau)
=\frac{\exp(R(d(X_N))/\beta)}{Z(X_0)},\qquad
Z(x)=\mathbb E_{P_0}[\exp(R(d(X_N))/\beta)\mid X_0=x].
\]

Its terminal marginal generally differs from the **global** marginal tilt

\[
\nu_0^R(dy)=\frac{\exp(R(y)/\beta)}{Z}\nu_0(dy).
\]

The conditional normalizer Z(X0) is essential. A global path tilt without it
would also change the source marginal in proportion to Z(x). Restricting the
controller to a small Gaussian mean-shift CNN gives further approximation
error even relative to the conditional optimum above.

**No image-space TSBM corrector is implemented in this pilot.** The 2D potential
regression formula is not transplanted to this learned nonlinear image bridge.
Distance to the global tilted frozen output is a diagnostic, not proof of an
achieved TSBM marginal. Distance to the actual real target subtype is evaluated
separately. This study is conditional reward adaptation of a supplied bridge;
it is not a completed two-marginal image TSBM solver.

## 5. Learning algorithms

For a group of G values, the leave-one-out operator is

\[
\operatorname{LOO}_G(v_i)
=v_i-\frac1{G-1}\sum_{j\ne i}v_j
=\frac G{G-1}(v_i-\bar v).
\]

All ordinary groups have eight trajectories from the same source. Sampled
states, old controls, returns and matching targets are detached. Base-model
parameters never receive an update. A gradient through the base with respect
to a state, used by RAM and AM, is not a gradient through the hard reward.

### DPOK adapter

The practical on-policy surrogate uses \(A_i=\operatorname{LOO}_8(R_i)\):

\[
L_{DPOK}=\mathbb E_{sample}\left[-A_i\log\pi_\theta(X_{k+1}|X_k)
                                      +\beta c_k(\theta)\right].
\]

The implementation centers log density by subtracting the detached old-policy
log density; this preserves its gradient and avoids an irrelevant large
Gaussian constant. It uses log density rather than its exponential. This
practical surrogate omits the state-occupancy derivative of future KL. It is
an adaptation of DPOK's algorithmic core, not an author-code reproduction of
its text-to-image experiments.

### Flow-GRPO objective adapter

The advantage is the standardized terminal reward within each source group:

\[
A_i=\frac{R_i-\bar R}{\operatorname{sd}_{population}(R)+10^{-4}}.
\]

The minimized objective is

\[
L_{PPO}=\mathbb E_{sample}\left[
-\min\{\rho_k A_i,\operatorname{clip}(\rho_k,0.8,1.2)A_i\}
+\beta c_k(\theta)\right].
\]

The already stochastic bridge does not need the paper's ODE-to-SDE conversion.
Group standardization changes the task-signal scale relative to KL, so sharing
the numeric beta does not establish an identical raw-reward temperature across
this method and unnormalized methods.

There is **one optimizer update per fresh batch** in this pilot. At that
gradient evaluation the old and current policies coincide and rho starts at
one, up to numerical precision. PPO clipping is consequently inactive; this
pilot does not test the benefit of multiple PPO epochs or trust-region reuse.
It mainly contrasts the advantage definitions and the additional matching
algorithms under a common small update budget.

### GRPO-LOO research adapter

GRPO-LOO uses the same clipped surrogate and explicit current-step KL, with

\[
A_{i,k}=\operatorname{LOO}_8(V_{i,k}).
\]

It does not standardize by group standard deviation. This is the project's
research adaptation, not an assertion that it is the unchanged Flow-GRPO
algorithm. At zero initial control and equal binary rewards in a group, all
task advantages vanish. A low marginal success rate and a low fraction of
mixed-reward groups are distinct diagnostics: success may be almost determined
by the source style even when several percent of all outputs are successful.

### RAM-local adapter

Let \(J_k=D_x m_k(X_k)\). The local target from Appendix C.6 of *Reinforce
Adjoint Matching*, expressed in this pilot's whitened controller units, is

\[
T^{RAM}_{i,k}=\operatorname{stopgrad}\left[
J_k^\top e_{i,k}\,\frac{\operatorname{LOO}_8(V_{i,k})}{\beta}\right],
\qquad
L_{RAM}=\tfrac12\mathbb E_{sample}\|u_\theta-T^{RAM}\|^2.
\]

The state-space adjoint estimator has a factor 1/s, which cancels when converted
to the whitened control target. There is no additional 1/sqrt(h) multiplier.
The Jacobian-vector product is computed by autograd through the frozen map;
the full 1024×1024 Jacobian is not formed. LOO is an added variance reduction
choice. This is the published local finite-step approximation, not the paper's
main analytic-noising image RAM or a claim of an exact discrete optimum.

### Privileged Adjoint Matching

Only AM sees a differentiable terminal proxy:

\[
R_s(y)=\operatorname{softmax}(C_R(y))_7\,
       \operatorname{sigmoid}\!\left(\frac{I(y)-\tau}{0.015}\right).
\]

For the current-state lean-adjoint discretization,

\[
a_N=\nabla_{X_N}R_s(d(X_N))/\beta,\qquad
a_k=J_k^\top a_{k+1},\qquad
T^{AM}_k=\operatorname{stopgrad}(s a_k),\quad k<K.
\]

The backward recursion includes the frozen deterministic final map before
constructing earlier targets. AM regresses the controller to these targets
with the same half squared-norm loss as RAM. Using s*a[k+1] would be a different
finite-step convention; this implementation uses the current-state target.
The adjoint differentiates the frozen base map, not the learned controller's
Jacobian. This matches the lean construction, and does not establish the
paper's original memoryless-schedule guarantees for this checkpoint.

AM's training objective and information access differ from hard-reward RL.
Each of its training paths is hard-scored for shared diagnostics and separately
smooth-scored with a gradient for learning. Those two resources are counted
separately. AUC against AM's hard-score count is a diagnostic comparison, not
evidence that AM learned from the binary oracle alone.

### EA-GRPO and EA → GRPO

Four pilot trajectories are drawn from the ordinary current policy. If all
four fail for a source, its four proposals receive a smooth random shift:

\[
a_{i,k}=6w_b\,d_i\,
\sin\!\left(\pi\frac{k+1/2}{K}\right),\qquad \|d_i\|_2=1.
\]

The direction d is generated by bilinear interpolation of a random 4×4 field
to 32×32, then normalized over pixels. It is not pointed toward the goal.
Proposals evolve with noise innovation \(\xi+a\). All pilot and proposal
endpoints are retained, and exactly eight hard scores are obtained per source.

Pilot advantages use LOO4. Proposal advantages use the mean pilot value as
baseline and add the bonus only to successful shifted proposals:

\[
A^{pilot}_{i,k}=\operatorname{LOO}_4(V^{pilot}_{i,k}),\qquad
A^{proposal}_{i,k}=V^{proposal}_{i,k}-\bar V^{pilot}_k
                 +w_b\,\mathbf1\{\text{pilots all failed}\}\,R_i.
\]

The innovation used to evaluate a policy ratio at a shifted proposal is
\(e=\xi+a\), without a further sqrt(h) factor in whitened units. This gives
the ratio of the two unshifted policy densities at that sampled transition.
It **does not** correct the exploratory behavior distribution. No full behavior
importance weight is used, so EA is a biased exploration surrogate. The
terminal bonus also changes the learning signal. Its outputs are evaluated
using the ordinary unshifted learned policy, with the original hard reward.

For fixed EA, w=1. The warm-start schedule at optimizer batch b is

\[
w_b=\begin{cases}
1,&b\le10,\\
(20-b)/10,&10<b<20,\\
0,&b\ge20.
\end{cases}
\]

Starting at batch 20 the **entire** branch is ordinary GRPO-LOO8: one ordinary
group rollout, no shifted proposals and no 4+4 baseline. Adam state is retained.
Turning off only the bonus would not implement this switch. The switch does
not retrospectively remove bias from earlier updates.

The learned controller's KL and the auxiliary proposal-shift energy are logged
separately. The latter is not silently folded into the former. The initial
one-batch smoke process used denominator N=30; before main the denominator
was aligned to K=29 to match the separately fixed proposal diagnostic. This
pre-main smoke variant is recorded and is not included in the main comparison.

## 6. Privileged ground-truth matching

The real target pool contains **471 FIT images** with true label 7 that also
pass the same frozen class-and-ink criterion. Source and target images are
drawn independently, with replacement. This oracle receives real target
pixels and labels that the RL optimizers never receive.

It trains the same unbounded 1,645-parameter controller on a one-sided
Brownian-bridge matching objective. For an independent pair (x0,y), sample

\[
t=k/N,\quad k\in\{0,\ldots,N-2\},\qquad
X_t=(1-t)x_0+t y+\sqrt{D t(1-t)}\,\xi,\qquad
D=q/h=1/3.
\]

The regression target in whitened controller units is

\[
u^*=\frac hs\left[\frac{y-X_t}{1-t}-b_0(X_t,t)\right],\qquad
L_{GT}=\mathbb E\frac1{1024}\|u_\theta(X_t,t)-u^*\|^2.
\]

The oracle uses one random-time matching point per source-target pair, 32 pairs
per update, and the same Adam learning rate and 60-update main budget. It is
ordinary supervised bridge matching under an independent coupling. It is not
an alternating DSBM/IPF solve and does not guarantee its optimal coupling.
The interpolation matches the stochastic-step diffusivity but not the entire
pretrained reference law or the common frozen final map. Together with limited
controller capacity, this prevents treating its result as a guaranteed upper
bound on every possible use of target data.

The oracle has **zero training reward queries**, 1,920 target-image exposures
in the 60-update comparison, and additional classifier calls during target
subset preparation. Reward-query AUC is therefore null. Update-axis and
training-time-axis AUC are defined. A separately labeled 400-update extension,
if present, has a different update/data budget and must remain outside the
matched 60-update ranking.

## 7. Evaluation and uncertainty

Main learning curves are assessed at updates 0, 20, 40 and 60 on 128 held-out
source inputs with fixed evaluation randomness per controller seed. Final
assessment uses 384 inputs and a distinct fixed random seed. Evaluation
outputs, reference pools and true TEST targets are not passed to optimizers.

The reported endpoint metrics include hard reward, reward-classifier class
accuracy, independent class accuracy, attribute pass rate, independent
class-and-attribute success, mean ink, independent target-class confidence,
feature spread, centroid shift, raw normalized endpoint RMS and path KL.
The pretrained base's clipping/range statistics are also audited. These
quantities and image grids are complementary checks; a classifier score alone
does not certify realism or exclude reward exploitation.

Let f(y) be the independent CNN's 64-dimensional feature vector. Its mean and
standard deviation are fitted on 4,096 FIT examples, with each standard
deviation floored at 0.05. Ninety-six fixed random unit projection vectors are
also generated from a fixed TRAIN-side seed. For projected standardized
features \(z_l(y)\), the main SW1 metric is

\[
\operatorname{SW1}_{96}(\hat\nu,\hat\eta)
=\frac1{96}\sum_{l=1}^{96}
W_1\big((z_l)_\#\hat\nu,(z_l)_\#\hat\eta\big).
\]

Each 1D empirical W1 is evaluated by `scipy.stats.wasserstein_distance`,
including exact empirical weights for the reference. The old
`projected_quantiles` helper in `evaluation15.py` is unused by main assessment.
This is an exact calculation of each finite-sample 1D distance, not an exact
population image-space Wasserstein distance. Initial leg calibration used its
own approximate feature-distance helper as a secondary criterion; its primary
selection criterion was independent class accuracy.

Three references are evaluated separately:

1. The reweighted **actual frozen-generator** output distribution, with
   \(w_i\propto\exp(R(y_i)/\beta)\).
2. The real held-out target-digit subset satisfying the same hard criterion.
3. The full real held-out target-digit distribution.

The global reference uses 1,024 validation or 2,048 TEST frozen generations.
At beta=0.02 the weight ratio between successful and unsuccessful outputs is
exp(50), so the tilt is practically hard conditioning on success. Its effective
sample size \(1/\sum_i w_i^2\) is essential for interpreting uncertainty: a
2,048-output pool need not provide 2,048 effective tilted examples. Repeated
source draws and nearly deterministic outputs can reduce effective diversity
further. Seed intervals do not include all reference Monte Carlo uncertainty.

AUC is a normalized trapezoidal area over the recorded curve. Hard-score query
counts exclude evaluation and shared setup. An update AUC and a training-time
AUC are recorded as additional resource axes. Oracle query AUC is undefined;
AM's hard scores are diagnostics. Curves with different x-axis resources must
not be presented as automatically compute matched.

Three controller seeds at **one frozen base** measure conditional seed
variation. They are not three independently pretrained bridges. Finite outliers
remain in all means; numerical failures remain as attempts with separate
completion counts. Their undefined final metrics are not imputed and seeds are
not replaced. Report every run and observed ranges; three-seed intervals are
exploratory, not strong generalization evidence.

## 8. Fixed pilot budget

| Item | Main setting |
|---|---|
| Frozen base checkpoints | 1 |
| Controller seeds | 2101, 2102, 2103 |
| Methods | 7 reward/matching adapters plus GT matching |
| Controller parameters | 1,645, identical architecture |
| Updates per run | 60, one epoch per fresh batch |
| Paths per RL/AM batch | 4 source groups × 8 paths = 32 |
| Hard terminal scores per RL/AM run | 1,920; AM uses them for diagnostics |
| Stochastic steps per path | 29, plus one common deterministic final map |
| Optimization times per RL/AM batch | 8 uniformly selected common step indices |
| Optimizer | Adam, learning rate 0.001, gradient norm clip 1 |
| KL coefficient | 0.02 |
| Hardware scheduling | CPU, 3 workers; seed2101 uses 2 threads, seeds2102/2103 use 1 thread (documented CPU-only runtime amendment) |

There is no optimizer hyperparameter search in this small pilot. Equal scored
paths, capacity and update count do not give equal wall time: RAM needs base
VJPs; AM needs a full lean-adjoint recursion and reward gradients; GT matching
uses target images and random-time regression without a training rollout.
Per-run accounting distinguishes training, evaluation and setup time; concurrent
process timings are actual workload measurements, not isolated hardware speed
benchmarks. Base hashes are checked before and after each run.

## 9. Provenance and primary sources

The two checkpoint files, upstream model/network source, README and MIT license
were byte-matched against commit
`0e4649ccd86083e480e32466d1af4073a0cb6593`; details are in
`results/upstream_commit_verification.json`. The reconstructed scaler has no
upstream equivalent; its manifest hash and numerical construction were audited.
The original license remains in `vendor/mnist_sb_light/upstream/LICENSE`.

- [Independent SB-Flow implementation, pinned commit](https://github.com/1257813194/Schrodinger-Bridge-Flow-PyTorch/tree/0e4649ccd86083e480e32466d1af4073a0cb6593).
- [Schrödinger Bridge Flow for Unpaired Data Translation, NeurIPS 2024](https://arxiv.org/abs/2409.09347).
- [DPOK, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html).
- [Flow-GRPO, equations 4–6](https://arxiv.org/html/2505.05470v1).
- [Reinforce Adjoint Matching, Appendix C.6](https://arxiv.org/html/2605.10759v2).
- [Adjoint Matching, lean-adjoint equations](https://arxiv.org/html/2409.08861v5).
- [DSBM, Diffusion Schrödinger Bridge Matching](https://arxiv.org/abs/2303.16852), for the distinct alternating bridge-matching framework.

Published algorithm cores, project-specific adapters and privileged comparisons
are explicitly distinguished. No claim is made to reproduce the original
papers' image-generation benchmarks or their theoretical assumptions exactly.
