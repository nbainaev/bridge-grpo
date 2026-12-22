# Bridge14: mathematics and implementation boundaries

## Task

The source is a four-component Gaussian mixture with uniform component weights,
standard deviation0.19 and centers(-2.6,-1.2),(-1.4,-1.2),(-2.6,1.2),(-1.4,1.2).
A pretrained forward DSBM maps this source toward the corresponding four modes
on the right half-plane. Its actual output density is denoted nu_b. Training data
for that target are available during DSBM pretraining only. During fine-tuning,
optimizers can sample source inputs, run the base model and query the endpoint
score. They cannot consume target mixture coordinates or evaluation references.

The task score is R(y)=-5*1[y_2<=0], beta=1. The target marginal is

\[
\nu_b^R(dy)=Z_b^{-1}\exp(R(y)/\beta)\nu_b(dy).
\]

Equal scores on both upper modes preserve their relative masses. A binary oracle
does not imply an exact50/50 target when the pretrained masses differ. Finite-5
also leaves nonzero lower mass. The ideal finite-tilt GMM is evaluated separately.

## Sampler and KL

For40 steps of length h=1/40 and sigma=.75,

\[
X_{n+1}=X_n+h[b_b(X_n,t_n)+\sigma u_\theta(X_n,t_n)]
             +\sigma\sqrt h\epsilon_n.
\]

The frozen base is a width128 two-hidden-layer SiLU network with output divided
by1-t+.08. The trainable residual controller is a width64 two-hidden-layer SiLU
network,4546 parameters, initially zero output. All methods use this controller.

The discrete conditional Gaussian KL is c_n=h||u_n||^2/2. For states sampled from
u_old and d_n=sqrt(h)*(u_theta-u_old), the step likelihood ratio is

\[
\log\rho_n=\epsilon_n^\top d_n-\tfrac12\|d_n\|^2.
\]

No task reward is issued at an intermediate step. The KL is a separate
regularizer; its future suffix can appear in the policy-gradient return.

## Approximate TSBM corrector

Scalar potential H_a(y)=phi(y)^T a uses25 features: five degree<=2 polynomials and
20 softplus ridge features. Center and scale are calibrated from8192 frozen-model
generations, not from target data. A4096-path frozen sample gives H_0. Every25
batches,1024 fresh controlled paths fit

\[
a=\arg\min_a E\|\nabla H_a(Y)-(X_0-Y)/\sigma^2\|^2
                          +10^{-3}\|a\|^2.
\]

The effective terminal return is

\[
\widetilde R=R(X_N)+\beta[H_0(X_N)-H_a(X_N)].
\]

This is a finite-dimensional scalar approximation to TSBM correction. It is not
a proof that the exact marginal constraint is achieved. Calibration, correction
and evaluation costs are reported separately from scored training rollouts.

## Published algorithm cores, adapted to the same sampler

Let V_n=R_tilde-beta*sum_{k>n}c_k and LOO(v_i)=G/(G-1)*(v_i-mean(v)).

- **DPOK:** on-policy reward-weighted log likelihood plus explicit current-step
  KL; advantage is LOO(R_tilde), one Adam update per batch. This uses the practical
  DPOK surrogate, which does not include the full occupancy derivative of KL.
- **Flow-GRPO objective:** within-source group-standardized advantage
  A=(R_tilde-mean(R_tilde))/(std(R_tilde)+1e-4), PPO ratio clipped to[.8,1.2], and
  explicit KL with separately tuned scale. The ODE-to-SDE conversion used in the
  original image paper is not needed for this already stochastic bridge. Group
  normalization changes the effective raw-reward temperature, including that of
  the learned correction; this adapter is not an author-code replication.
- **RAM-local:** the published AppendixC.6 local target, in forward coordinates,

\[
T_n=\frac{(I+hDb_b)^\top\epsilon_n\operatorname{LOO}(V_n)}{\beta\sqrt h}.
\]

  The controller regresses to the detached target. LOO is our variance reduction.
  This is the local finite-step approximation, not the main analytic-noising
  image RAM. Its O(h) discrepancy is retained and documented by the checks.
- **AM:** lean-adjoint matching with privileged smooth terminal score
  R_k(y)=-5*sigmoid(-k*y_2). The derivative of R_k/beta+H_0-H_a is propagated through
  the frozen drift Jacobians. AM has a different training oracle/objective and
  additional gradient access. Each training path is hard-scored for diagnostics
  and separately smooth-scored for learning.

## Research variants

**GRPO-LOO** uses the PPO surrogate with A_in=LOO(V_in), no group standardization,
and explicit current-step KL. It is an adaptation, not unchanged Flow-GRPO.

**Fixed EA:**4 pilot paths are sampled from the current controller. If all four
fail,4 additional paths use a random unit-direction drift perturbation
a_n=3*sin(pi*(n+.5)/N)*direction. Directions are not pointed at the goal. Pilot
advantages use LOO4; proposal advantages subtract the pilot mean. Successful
shifted paths receive an extra bonus5. Their ratio innovation is
epsilon_old=epsilon+sqrt(h)*a, but no full behavior importance weight is applied.
The resulting exploratory surrogate is biased. If exploration never triggers,
the4+4 baseline still differs from ordinary LOO8.

**EA→GRPO:** both amplitude and bonus use multiplier

\[
w_k=\begin{cases}
1,&k\le25,\\
(50-k)/25,&25<k<50,\\
0,&k\ge50.
\end{cases}
\]

From batch50 the entire sampling and advantage branch is ordinary GRPO-LOO8,
with no exploratory noise shift. Adam and corrector states are retained. Earlier
biased updates are not retrospectively corrected; exact convergence is not
claimed. Setting cutoff0 has been checked to reproduce ordinary GRPO exactly,
including weights, correction, evaluation curves and task-query counts.

## Sources

- DPOK: https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html
- Flow-GRPO: https://arxiv.org/html/2505.05470v1 (Eq4–6 and AppendixB.2).
- RAM: https://arxiv.org/html/2605.10759v2 (AppendixC.6).
- AM: https://arxiv.org/abs/2409.08861
- TSBM: https://arxiv.org/html/2609.34642v1 (relative-control formulation).

Experimental selection, budgets and hierarchical uncertainty are specified in
design.md. Published methods and our adaptations/ablations are kept explicit.
