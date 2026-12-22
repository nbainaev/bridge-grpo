# MNIST15 mathematical and protocol audit

This document audits the supplied adapter and specifies an honest discrete
control experiment. It does not certify the supplied weights as an official
DSBM checkpoint or as an exact implementation of the cited continuous bridge.

## 1. Provenance and source-code observations

The archive's three SHA256 entries match the actual checkpoint/scaler files.
The browsing service initially could not retrieve the commit URLs, but a later
read-only HTTPS fetch through the execution runtime succeeded. The two small
checkpoint files, `sb/model.py`, `sb/networks.py`, README, and MIT LICENSE all
match the bytes at commit `0e4649ccd86083e480e32466d1af4073a0cb6593` exactly.
Hashes, sizes, and exact URLs are recorded in
`results/upstream_commit_verification.json`. The reconstructed scaler has no
upstream equivalent; its archived manifest and numerical round-trip were checked.

The vendored upstream `finetuning_load` loads `v_fore_copy` into both directions.
The CPU adapter correctly loads `v_back_copy` into the backward network. The
checks compare the loaded backward tensors with the archived backward state.
There are 84,529 parameters per direction including the time/stage embedding.

The upstream one-leg sampler is

\[
X_{k+1}=X_k+h b_k(X_k)+\sqrt{\epsilon}\,h\,\xi_k,
\qquad k=0,\ldots,N-2,
\]

followed by a noiseless final step. At N=30 and epsilon=10, its stochastic
transition variance per coordinate is 1/90, whereas standard Euler-Maruyama
would use 1/3. These differ by a factor of 30. The adapter's `euler` flag changes
the nonfinal variance but also suppresses the final noise: it is not standard
EM on all 30 steps. A standard-EM diagnostic must explicitly add noise on the
last step too, and must be reported as a different sampler/endpoint law.

Changing only the sampler variance does not turn these already trained weights
into a properly trained DSBM. The upstream training interpolation uses Brownian
bridge noise at epsilon=10, inconsistent with the inference variance above.

## 2. A valid discrete likelihood and KL

Use the frozen step map m_k(x)=x+h b_k(x), noise standard deviation s, and a
whitened mean-shift controller u:

\[
X_{k+1}=m_k(X_k)+s u_\theta(X_k,t_k)+s\xi_k.
\]

For upstream sampling s=sqrt(epsilon)*h. For standard EM s=sqrt(epsilon*h).
Controller outputs therefore have units of a transition standard deviation.
The equivalent drift correction is (s/h)u. Do not mix this convention with the
continuous control convention b+sigma*u used in the previous 2D experiment.

At a stored old-policy transition, let

\[
e_k=(X_{k+1}-m_k(X_k))/s-u_{old}(X_k,t_k),\quad
\delta_k=u_\theta(X_k,t_k)-u_{old}(X_k,t_k).
\]

Then the exact conditional Gaussian formulas are

\[
\log\rho_k=e_k^\top\delta_k-\tfrac12\|\delta_k\|^2,
\qquad
\operatorname{KL}(\pi_\theta(\cdot|X_k)\|\pi_0(\cdot|X_k))
=\tfrac12\|u_\theta(X_k,t_k)\|^2.
\]

Both expressions sum over all 1024 image coordinates. Dividing by the number
of pixels changes the effective regularization coefficient and the policy ratio;
it must not be silently presented as the same objective. A mean over sampled
timesteps is a loss normalization, whereas the path KL itself is the sum.

For the upstream experiment, train the controller only on the first N-1
stochastic steps and retain exactly the same frozen final map for every method.
The shared deterministic kernel contributes zero conditional KL and cancels in
the path likelihood ratio. Do not invent a positive final variance to divide by.
If the deterministic map changes with the controller, the two Dirac transition
kernels need not be mutually absolutely continuous and this calculation fails.

The task objective used by the basic fixed-source experiment is

\[
J(\theta)=\mathbb E[R(X_N)]-
\frac{\beta}{2}\mathbb E\sum_{k=0}^{N-2}\|u_\theta(X_k,t_k)\|^2.
\]

The reward is issued only at X_N. KL suffixes in an advantage are a regularizer,
not extra task rewards. In a score-function update with an explicit current-step
KL derivative, use R minus subsequent-step costs to avoid double counting the
current cost.

## 3. Published algorithm adaptations and their boundaries

**DPOK.** Use its practical on-policy reward-weighted likelihood plus explicit
conditional KL surrogate. If the state-distribution derivative of future KL is
omitted, document that choice. DPOK is an algorithmic adapter here, not a
reproduction of its text-to-image experiments.

**Flow-GRPO.** Normalize the terminal rewards within each group of trajectories
from the same source, use the clipped Gaussian ratio, and a separately specified
KL coefficient. An ODE-to-SDE conversion is unnecessary for this already
stochastic chain. Group normalization changes the relative scale of task reward
and KL; it is not generally the same raw-reward temperature as unnormalized LOO.

**RAM-local.** The relevant published method is the local estimator in
Appendix C.6 of *Reinforce Adjoint Matching*, not the main analytic-noising image
algorithm. Let V_k=R/beta minus the sum of future .5||u||² costs and
J_k=Dm_k(X_k). The paper's local adjoint estimator is V_k J_k^T e_k/s. In
whitened controller units, the regression target becomes

\[
T_k^{RAM}=\operatorname{stopgrad}\left[
J_k^T e_k\,\operatorname{LOO}(V_k)\right].
\]

The s factors cancel. There is no remaining 1/s or 1/sqrt(h) multiplier.
J_k^T e_k is one vector-Jacobian product through the frozen reference map;
no full image Jacobian needs to be materialized. LOO is an additional variance
reduction choice. The estimator retains the finite-step approximation of the
published local construction; exactness for arbitrary discrete policies is not
claimed. It still requires rollout and reference-model VJPs.

**AM privileged.** Use a fixed smooth proxy for the class-and-attribute criterion
and expose its derivative only to AM. A lean current-state discretization is

\[
a_N=\nabla R_{smooth}(X_N)/\beta,\quad
a_k=J_k^T a_{k+1},\quad
T_k^{AM}=s a_k,\qquad k<N-1.
\]

The recursion must include J_{N-1}, the noiseless final map, before constructing
the earlier targets. The adjoints and regression targets are detached. This
matches the current-grid-state convention of the lean AM equations. Using
s*a_{k+1} is a different explicit discretization; it should be identified if
used. Neither finite-step variant establishes the original paper's memoryless
schedule guarantee for this checkpoint. The AM comparator has a different,
smooth reward oracle and extra gradient information.

**EA variants.** If shifted proposals have mean m+s(u_old+a), the innovation
relative to the old unshifted policy is e+a. Using that innovation in the PPO
ratio is algebraically correct for the ratio of the two unshifted policy
densities at the proposal. It does not correct the off-policy sampling law.
Without behavior importance weights, this remains a biased exploratory
surrogate. The bonus is additional terminal learning signal, not an unchanged
optimization objective. EA-to-GRPO must switch sampling and group baselines as
well as setting the bonus to zero.

## 4. Fixed source and the global-tilt limitation

Let P0 be the frozen joint law of source and output, with source marginal mu.
With arbitrary conditional path laws and fixed source marginal, the optimizer
of reward minus path KL has the form

\[
\frac{dP^*}{dP_0}(\tau)
=\frac{\exp(R(X_N)/\beta)}{Z(X_0)},\quad
Z(x)=\mathbb E_{P_0}[\exp(R(X_N)/\beta)|X_0=x].
\]

Consequently its endpoint distribution is generally different from the global
tilt proportional to exp(R(y)/beta)*nu0(y). A global path tilt without the
conditional denominator also changes the source marginal in proportion to Z(x).
The Gaussian-controller family can add further approximation error.

This is especially relevant here: a nearly deterministic translation can make
success depend strongly on the input digit's style. Merely sampling source
examples uniformly does preserve the input distribution, but does not prove
the desired endpoint marginal is achieved.

For this CPU feasibility pilot, it is preferable to omit an unvalidated image
corrector and state the actual objective above than to copy the 2D formula
grad H approximately (X0-XN)/sigma². That formula depends on the reference
structure and must not be applied blindly to a learned nonlinear image bridge.
Report distances to both (i) the reweighted frozen-generation distribution and
(ii) the real target-attribute subset, and describe this as conditional
reward adaptation of the supplied bridge. It is not a completed TSBM study.

A later explicit two-marginal formulation could use target samples generated
from the frozen model and scalar weights from the black-box reward, together
with an independently validated endpoint potential or constrained solver.
That requires its own accuracy/variance study. No such solver is implemented
or claimed in this audit.

## 5. Ground-truth oracle and data separation

The ground-truth comparator must use only MNIST TRAIN targets satisfying the
same fixed class/attribute criterion. It may receive their labels and pixels;
RL must not receive those target examples. Keep the same frozen checkpoint,
controller architecture, source sampler and inference discretization.

A simple legitimate oracle is supervised bridge-matching adaptation: couple
TRAIN source and target-subset examples under an explicitly stated pairing,
sample Brownian bridge interpolants, regress the augmented drift to the
conditional endpoint drift. If the interpolation variance is chosen to mimic
upstream inference, state the effective epsilon=epsilon_original/N and the
remaining deterministic-final discrepancy. If using the original pretraining
interpolation epsilon=10, state its mismatch to inference. Independent pairing
is bridge matching under that coupling, not convergence of iterative DSBM.

Do not call an unpaired pixel-MSE or feature-MMD oracle 'DSBM'. Such objectives
can be reported as separate supervised matching methods if explicitly named.
The oracle has target-data information and extra target reads; it should not be
ranked as a black-box method with zero data cost. Reward-query AUC for oracle
training is undefined if reward is never queried for training: plot its progress
against updates/compute and disclose the terminal evaluation cost separately.

Task direction, attribute threshold, smooth-proxy temperature, all step sizes
and budgets must be fixed from TRAIN-derived validation before final test.
The earlier scratch process evaluated and monitored test; discard those fitted
models for this controlled pilot and disclose the earlier exposure. A newly
locked protocol does not retroactively restore a perfectly untouched test set.

## 6. Sources

- [Schrödinger Bridge Flow, 2024](https://arxiv.org/abs/2409.09347).
- [Supplied independent implementation and commit](https://github.com/1257813194/Schrodinger-Bridge-Flow-PyTorch/tree/0e4649ccd86083e480e32466d1af4073a0cb6593).
- [DPOK, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html).
- [Flow-GRPO, equations 4–6](https://arxiv.org/html/2505.05470v1).
- [Reinforce Adjoint Matching, Appendix C.6 local variant](https://arxiv.org/html/2605.10759v2).
- [Adjoint Matching, lean adjoint equations 37–42](https://arxiv.org/html/2409.08861v5).

`checks15.py` tests the archived hashes, backward loader, actual sampler
variances, final-map derivative, Gaussian ratio and KL, RAM unit conversion,
and a finite-state counterexample to automatic global-tilt matching. It uses
TRAIN inputs only and never optimizes the bridge.
