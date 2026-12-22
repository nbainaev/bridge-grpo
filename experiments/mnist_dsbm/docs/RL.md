# Terminal-reward fine-tuning: implementation and limitations

The reference DSBM is trained from scratch, then frozen. Every fine-tuning
arm trains the same small residual CNN. This package does not import the
earlier lightweight SB-Flow checkpoint. Bounded synthetic tests establish
execution and invariants; they do not establish MNIST image quality.

## Process and objective

For frozen drift \(b_0\), controller \(v_\theta\), \(N\) steps, \(h=1/N\):

\[
X_{k+1}=X_k+h b_0(X_k,t_k)+\sigma h v_\theta(X_k,t_k)
                 +\sigma\sqrt h\,\epsilon_k,
\qquad \epsilon_k\sim\mathcal N(0,I),\quad t_k=kh.
\]

Every step, including the final one, has variance \(q=\sigma^2h\). The CNN
outputs a control in **diffusion drift units**; its normalized Gaussian
mean shift is \(u_k=\sqrt h\,v_k\). Consequently,

\[
c_k=D_{\rm KL}(p_\theta(\cdot\mid X_k)\Vert p_0(\cdot\mid X_k))
      =\frac h2\lVert v_\theta(X_k,t_k)\rVert^2.
\]

Norms and transition densities sum **all image coordinates**, not average
pixels. For a stored transition with old innovation \(\epsilon\) and
\(\Delta v=v_\theta-v_{\rm old}\), the exact Gaussian log ratio is

\[
\log\rho_k=\sqrt h\,\epsilon_k^\top\Delta v_k
                 -\frac h2\lVert\Delta v_k\rVert^2.
\]

This is standard EM accounting, unlike the old sampler with noise
proportional to \(h\) and a deterministic final step. Sampling never clips
hidden states. A decoder such as `((x + 1) / 2).clamp(0, 1)` acts only when
an evaluator or visualization needs pixels.

The reference control objective is

\[
\max_\theta\;\mathbb E_{P_\theta}
       [R(X_N)-\beta\sum_{k=0}^{N-1}c_k].
\]

`hard_reward` returns one binary terminal score per image. The call,
decoder, and score are detached from autograd. No intermediate task score
is queried. The KL is a separate regularizer. A zero-reward batch can
still reduce an existing control through KL, but cannot acquire an
invented task gradient.

## Provenance

| Config | Origin | Implemented comparison |
|---|---|---|
| `grpo_loo` | Project group-relative variant | LOO return with future KL costs |
| `ea_grpo` | Project exploration heuristic | Four pilots, four conditional proposals, terminal success bonus |
| `ea_then_grpo` | Project schedule | EA fades and switches fully to ordinary GRPO-LOO |
| `dpok` | DPOK published objective, adapted | Unclipped action-level importance surrogate and local KL |
| `flow_grpo` | Flow-GRPO published objective, adapted | Standardized group reward, clipped ratios and local KL |
| `ram_local` | RAM local variant in Appendix C.6 | Reference-map VJP and a local regression target |
| `am` | Adjoint Matching, privileged adaptation | Smooth terminal gradient and lean adjoint |
| `gt_matching` | Privileged supervised Brownian matching | Real FIT subtype targets, same frozen base and residual CNN |

Published-method names refer to adapters to this common DSBM process.
They do not assert reproduction of a paper's pretrained network, sampler,
dataset, learning-rate search, or full experimental pipeline.

## GRPO-LOO

For each source, sample G independent trajectories. Write

\[
V_{ik}=R_i-\beta\sum_{j>k}c_{ij},\qquad
A_{ik}=V_{ik}-\frac1{G-1}\sum_{\ell\ne i}V_{\ell k}.
\]

The current cost is excluded from the return because its direct derivative
is included separately. The clipped update minimizes

\[
L=\mathbb E_{i,k}[-\min\{\rho_{ik}A_{ik},
\operatorname{clip}(\rho_{ik},1-\eta,1+\eta)A_{ik}\}+\beta c_{ik}(\theta)].
\]

States, old controls, rewards and advantages are detached. A uniform time
subset is sampled once per fresh batch and reused across epochs. The time
average preserves relative policy/KL scaling for a fixed grid. Later
epochs use a per-state PPO surrogate, not exact reweighting of the entire
changed path law.

## EA-GRPO and EA→GRPO

Every source receives four ordinary pilots and four more paths. If all
pilot scores are zero, proposal innovations are shifted:

\[
\widetilde\epsilon_{ik}=\epsilon_{ik}
+a w\sin\!\left(\pi\frac{k+1/2}{N}\right)d_i,
\qquad\lVert d_i\rVert_2=1.
\]

Directions are bilinearly interpolated random coarse spatial fields,
without target examples or reward gradients. The pilot advantages use a
four-member LOO baseline. Proposal advantages use the pilot mean:

\[
A^{\rm proposal}_{ik}=V_{ik}-\overline V^{\rm pilot}_k
      +\lambda w\mathbf1\{\text{all pilots failed}\}R_i.
\]

The bonus depends only on terminal success. No source is discarded or
resampled based on success. All eight endpoint calls are charged.
Computing the correct `p_new/p_old` at an observed shifted transition does
not make the proposal distribution on-policy. No full behavior importance
weights are applied: EA is explicitly a **biased exploration heuristic**,
not an unbiased estimator of the original objective.

For `ea_then_grpo`, w stays one through `ea_anneal_start`, decreases
linearly, and is zero at `ea_anneal_end`. At that boundary **both** sampler
and baseline switch to ordinary eight-member GRPO-LOO. There is no
remaining four-plus-four baseline. With no success and zero current
control, EA also has no terminal task signal; broader exploration is a
proposal mechanism, not guaranteed learning.

## DPOK adaptation

[DPOK](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html)
motivates online policy optimization with a pretrained-model KL
regularizer. Our common-DSBM adapter uses \(A_i=\operatorname{LOO}(R_i)\):

\[
L_{\rm DPOK-adapter}=\mathbb E_{i,k}[-\rho_{ik}A_i+\beta c_{ik}(\theta)].
\]

At the first epoch, the ratio gradient equals the ordinary score-function
gradient. Later reused-batch epochs use unclipped action-level importance
weighting. This is a declared adaptation, not full trajectory importance
correction; it differs from the earlier pilot's repeated `logp*advantage`
surrogate. It retains only local KL, unlike GRPO-LOO's future-KL return.
Equal numeric beta therefore does not make these estimators equivalent.

## Flow-GRPO adaptation

[Flow-GRPO, Section 4.1](https://arxiv.org/html/2505.05470v1) supplies the
group-standardized advantage and clipped objective. Here

\[
A_i=\frac{R_i-\overline R}{\operatorname{std}_{\rm population}(R)+10^{-4}},
\]

with the same clipped loss and local analytic KL. The paper's ODE-to-SDE
conversion is not applied to an already stochastic DSBM. Training and
evaluation use the common EM grid; no denoising-reduction schedule is
silently imported. Standardization changes effective reward-to-KL
scaling, so future comparisons need declared hyperparameters and
sensitivity checks, not just equal numeric beta.

## RAM-local adaptation

[Reinforce Adjoint Matching, Appendix C.6, local variant](https://arxiv.org/html/2605.10759v2)
gives a reference-step-map VJP estimator. For forward-time EM, define
\(J_k=D_x[x+h b_0(x,t_k)]\). Our target and loss are

\[
\widehat v^{\rm RAM}_{ik}
 =\frac{A_{ik}}{\beta\sqrt h}J_k^\top\epsilon_{ik},\qquad
L_{\rm RAM}=\mathbb E_{i,k}\frac{\beta h}{2}
 \lVert v_\theta(X_{ik},t_k)-\operatorname{stopgrad}(\widehat v^{\rm RAM}_{ik})\rVert^2.
\]

The factor \(1/\sqrt h\) is essential in these control units; sigma
cancels. Advantages use the same exclusive future-KL return as GRPO-LOO.
Input VJPs pass through the frozen base, without base parameter gradients
or terminal reward gradients. This local finite-step estimator is distinct
from RAM's principal endpoint-noising algorithm and its full-horizon
Malliavin estimator. No fixed-point theorem is claimed for arbitrary
finite-step CNN training with group baselines.

## Privileged AM

[Adjoint Matching, Section 5.2](https://arxiv.org/html/2409.08861v5)
motivates the lean adjoint, which omits control derivatives from the
adjoint recursion. We use the explicit current-state discretization

\[
a_N=\nabla_{X_N}R_s(\operatorname{decode}(X_N))/\beta,
\qquad a_k=J_k^\top a_{k+1},\qquad
\widehat v_k^{\rm AM}=\sigma a_k,
\]

and the same beta*h/2 regression loss. All stochastic steps are included.
The target uses \(a_k\), not \(a_{k+1}\): this is a discretization of
continuous AM, not an exact finite-step Bellman solution. `smooth_reward`
is an explicitly supplied proxy for the same class/attribute criterion.
Classifier parameters stay frozen but its input gradient is privileged
information. A clipped decoder can have zero derivatives outside the
pixel range. Hard scores are diagnostics, never the gradient source.
Hard and smooth evaluator calls are counted separately.

## Real-target oracle

`MatchingOracle` receives encoded FIT sources and real targets of the
same locked subtype. Partition validation, original sample indices and
fixed criterion belong to the dataset/task layer. The trainer rejects a
non-FIT partition and fingerprints the tensor contents so a different
same-sized pool cannot silently resume a checkpoint.

For independent real endpoints x0,y, time \(t=k/N<1\) and Gaussian z:

\[
X_t=(1-t)x_0+ty+\sigma\sqrt{t(1-t)}z,\quad
b_{\rm BB}=\frac{y-X_t}{1-t},\quad
v_{\rm target}=\frac{b_{\rm BB}-b_0(X_t,t)}{\sigma}.
\]

The same CNN minimizes half the mean squared residual error. Reusing the
same pairs across epochs matches optimizer update count, but not data or
computation costs. Report real target sample exposures and matching
points. This is one-sided supervised matching of the same checkpoint,
not a second alternating DSBM solver or guaranteed performance upper
bound. With no training reward queries, oracle learning AUC over that
query axis is undefined; show an update, exposure or time axis separately.

## Source preservation and endpoint tilt

For fixed source distribution mu, unrestricted exact path-space KL
optimization would have the conditional solution

\[
\frac{dQ^*}{dP_0}(\tau)
 =\frac{\exp(R(X_N)/\beta)}{Z(X_0)},\quad
Z(x_0)=\mathbb E_{P_0}[\exp(R(X_N)/\beta)\mid X_0=x_0].
\]

It preserves \(Q_0=\mu\). Unconditional path tilting instead uses one
normalizer and generally changes the source marginal to a density
proportional to \(\mu(x_0)Z(x_0)\). Preserving the source does not
automatically produce the global endpoint density
\(p_1^*(y)\propto p_1^0(y)e^{R(y)/\beta}\).

This package retains all sampled sources and makes **no claim of exact
global endpoint tilting or an implemented image TSBM corrector**. Matching
both a fixed source and a prescribed globally tilted target needs an
additional bridge/marginal-balancing construction and validation. A 2D
formula is not assumed to transfer to image space. Finite-grid Gaussian
mean-control transitions are also a restricted family: even the
unconstrained conditional solution need not be representable at finite N.

## Budget, numerical failures, and interface

For B sources, G paths per source, M fresh batches and E optimization
epochs, hard training calls total **B×G×M** while optimizer updates total
**E×M**. Reward results are cached across epochs. E defaults to four so
the PPO ratio can change before discarding a batch. Tests verify active
clipping, not only the presence of a clipping expression.

`Finetuner.collect_batch` generates and scores a fresh batch;
`optimize_batch` reuses it without calling the hard evaluator again.
`train_batch` combines them. Counters track transitions, base forward
examples, base VJPs, controller examples, hard/smooth evaluator calls,
optimizer updates and training time. Evaluation has its own counter.
Checkpoints bind config, frozen-base hash, optimizer, RNG states and
progress. The surrounding workflow also saves source-sampling RNG and
dataset/task manifests.

Nonfinite states, losses, ratios or gradients raise explicit errors.
There is no automatic deletion of bad seeds, process-state clipping or
undocumented likelihood-ratio truncation. An orchestrator should retain
the failed-run record and last checkpoint. Every seed and outlier remains
in comparisons; successful smoke tests establish execution, not accuracy.

Report success, independent class/attribute quality, feature SW1/KID,
source-wise outcomes, normalized AUC over a common evaluator-query
interval, final metrics, wall time and compute counters. Equal queries and
parameter counts do not equate RAM/AM's input-gradient cost with policy
gradient cost. Oracle and privileged AM belong in clearly identified
comparisons because they receive additional information.

## Bounded checks included

`tests/test_rl.py` uses synthetic 3×3 to 6×6 states, scalar reference drifts
or a tiny residual CNN. It checks every method for two optimizer epochs;
detached binary rewards and immutable base weights; query accounting;
actual four-epoch PPO clipping; zero-reward behavior; EA source retention
and complete annealing switch; RAM's reference VJP and 1/sqrt(h) scale;
AM's current-state adjoint through all steps; exact next-batch resume;
oracle Brownian targets and FIT-content provenance; and output serialization.
These are tests, not research experiments or a trained MNIST checkpoint.
