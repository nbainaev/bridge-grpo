# MNIST15 implementation review

## Verified before the main training runs

- `core15.rollout` preserves B,G,K,D layout: shape [B,G,31,1024], controls
  [B,G,29,1024], and initial states exactly repeat the supplied source images.
- Every stochastic transition equals reference_map + actual_SD*(u+noise).
  The final transition is exactly the same frozen reference map without control
  or noise. A synthetic B=2,G=3 test has zero equation/layout error.
- The controller has 1,645 trainable parameters and unbounded output.
- RAM target unit conversion matches the frozen-reference VJP in float64;
  maximum absolute discrepancy is 8.53e-14 in a synthetic linear map.
- AM sweeps through the final deterministic map and uses current-state adjoints,
  as documented. It does not differentiate the hard terminal task reward.
  The current-state AM target matches the analytic linear-map adjoint to
  5.96e-19. These implementation checks are reproducible with `checks15.py`.
- Evaluation references use validation/test samples only in evaluation. They
  separately represent the true target digit, true target subtype, and global
  reward tilt of the frozen output distribution. The latter is explicitly a
  diagnostic rather than a guaranteed fixed-source RL optimum.
- Reference weights use stable softmax and record effective sample size and the
  number of positive frozen generations. At beta=.02 the reference is almost
  hard conditioning; the positive sample count limits its precision.

## Fresh upstream verification

The exact commit was retrieved through read-only HTTPS using the execution
runtime after the browser retrieval failed. Both 1.3 MB checkpoint files,
the two source files, README, and MIT LICENSE match upstream bytes exactly.
See `results/upstream_commit_verification.json`. No alternative or large model
checkpoint was downloaded. The earlier limited-provenance paragraph in the
initial audit has been updated accordingly.

## Trainer review before main

No blocking mathematical or tensor-layout issue was found in `train15.py`.

- States, old controls, innovations, and advantages all flatten in B,G,T order;
  local times expand in that same order. AM returns [B*G,T,D], which flattens
  identically. RAM consumes those same states, times, innovations and advantages.
- EA concatenates pilot and proposal trajectories along G. Shifted proposals
  use innovation epsilon+shift relative to the old unshifted policy. Pilot
  advantages use LOO4; proposal advantages subtract the pilot mean. This is the
  documented biased surrogate, not an importance-corrected update.
- The unnormalized return is R minus beta times future control costs. RAM
  divides it by beta once. Policy-gradient objectives add current-step KL
  explicitly, with a sum over image coordinates.
- DPOK's centered log density differs from the true log density by a term
  constant in current parameters, so its gradient is correct for the declared
  practical surrogate. With one optimizer step per fresh batch, PPO clipping
  is inactive at the evaluation point; this pilot does not test the benefit of
  multiple PPO epochs or trust-region clipping.
- The losses average uniformly sampled timesteps. For the unnormalized
  score-function objective this introduces a constant factor 1/29 relative to
  the full timestep sum, preserving the reward/KL ratio. Do not describe the
  implementation as explicitly rescaling gradients by 29.
- Source, Gaussian noise, selected-time, and EA-direction RNGs are separate.
  The same source RNG and frozen source pool are used by all RL methods.
- All relevant scientific evaluation fields, including raw endpoint RMS,
  pass `finite_tree` before they enter the trace; a nonfinite value becomes
  a recorded failure. Infinite gradient-clipping norms fail before optimizer
  update. The frozen base is checked for unexpected gradients and identical
  state hashes before and after the run.
- Oracle training queries and target-example exposures are separate; oracle
  reward-query AUC is undefined, and AM's hard-score AUC is labelled diagnostic.

One metadata wording correction was requested from the trainer owner before
main: `task_reward_policy` must describe AM's privileged smooth terminal
reward gradients explicitly. The initial generic string incorrectly said
that every method had no reward gradients. This does not require changing any
optimizer or rerunning a trained model.

The visual attribute is **mean ink mass**, not a direct measurement of stroke
width. Report that exact criterion; an increase in ink mass can include
background changes and should be interpreted alongside image quality and the
independent classifier.
