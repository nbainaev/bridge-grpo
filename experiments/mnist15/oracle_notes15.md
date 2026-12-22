# Privileged real-target baseline for MNIST15

## Information and capacity

The oracle uses only the FIT portion of the provided MNIST TRAIN split. Sources
have the selected source digit label. Targets have the true selected target
label and the same fixed mean-ink threshold as the terminal evaluator. The
optional frozen reward-classifier argmax filter makes every target also pass
the exact RL class criterion. Selection counts and this option must be reported.
No validation or test target is used for an update. The target images are
privileged information unavailable to RL.

The pretrained forward drift, time embedding, scaler and deterministic final
transition remain frozen. Only the exact residual CNN shared with RL is trained.
Thus capacity is matched. The training algorithm is one-sided supervised
Brownian-bridge matching with independent endpoint pairs. It does not alternate
forward/backward DSBM projections and is not described as an exact DSBM solve.

## Objective and actual noise convention

Write the deployed stochastic transitions as

\[
X_{k+1}=X_k+h b_0(X_k,t_k)+s u_\theta(X_k,t_k)+s\epsilon_k.
\]

For the upstream sampler, \(h=1/N\), \(s=\sqrt{\epsilon}\,h\),
\(q=s^2=\epsilon h^2\). The associated stochastic-step reference diffusivity is
\(D=q/h=\epsilon h\), **not** \(\epsilon\). With the pilot settings this gives
\(N=30\), \(\epsilon=10\), \(D=1/3\).

For an independent real FIT pair \((x_0,y)\), draw

\[
t=k/N,\quad k\sim\operatorname{Uniform}\{0,\ldots,N-2\},\qquad
X_t=(1-t)x_0+t y+\sqrt{D t(1-t)}\,\xi.
\]

The Brownian bridge drift toward the observed target is
\(v^*(X_t,t,y)=(y-X_t)/(1-t)\). The residual regression target is

\[
u^*=\frac{h}{s}\,[v^*(X_t,t,y)-b_0(X_t,t)],\qquad
L_{\rm GT-BM}=\mathbb E\frac1d\|u_\theta(X_t,t)-u^*\|^2.
\]

Both the target and frozen base evaluation are detached. This update uses no
task reward and no reward gradient. It uses a full target image as a supervised
label, which contains substantially more information than one binary score.

The last transition has zero conditional noise, and the controller is disabled
there. The common frozen final map can cause a discrepancy between the matching
interpolation and the deployed endpoint law. Matching the stochastic-step
diffusivity does not make the entire Brownian interpolation equal to the
pretrained bridge law. The empirical endpoint metrics quantify the resulting
quality; this oracle is not a guaranteed upper bound on achievable performance.

## Budget accounting

Each call to `GTBridgeMatching.step` performs exactly one Adam update on one
random-time matching batch. Record real target-image exposures, source-image
exposures, matching points, classifier calls used for oracle setup, evaluation
calls and elapsed time. The oracle has zero training reward queries. It must not
be assigned the RL reward-query budget merely to draw a visually aligned curve.
Compare it at the same update count and report those different resources.
An AUC versus training task queries is undefined for the zero-query oracle;
its update- or time-axis curve and endpoint quality are appropriate comparisons.

## Source of the matching primitive

Brownian-bridge conditional-drift regression is the bridge-matching primitive
used in the supplied SB-Flow reproduction (`upstream/sb/model.py`, `run_base`
and `Interp_t`). This adapter changes its reference diffusivity to match the
actual stochastic transition variance used in the pilot and restricts learning
to the common residual controller. Its independent coupling and constrained
capacity must remain explicit when comparing against published DSBM results.

Paper context: [Schrödinger Bridge Flow for Unpaired Data Translation]
(https://arxiv.org/abs/2409.09347). The checkpoint is an independent reproduction,
not an official checkpoint from that paper or from DSBM.
