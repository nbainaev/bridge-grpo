# Discontinuous terminal ball reward

R(x) = 1{||x - (2,2)|| <= 0.5}. This is a new task, using the same pretrained bridge. Open bridge_grpo_ball_reward.ipynb to reproduce the experiment. comparison.csv and results/ contain the completed pilot. Maximize J = reward - KL (equivalently minimize loss = -J); hit_rate is empirical probability of success. The AM comparator uses a smooth surrogate, evaluated on the true hard indicator. See ../baseline_suite/README.md for the common caveats.
