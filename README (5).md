# Additional baseline experiments

Extract this archive into the existing bridge-grpo repository root. It contains only additions to experiments/, not the repository itself. No original files are replaced.

- 01_smooth_am_vs_grpo/baseline_pilot: existing smooth task.
- 02_step_bridge_grpo/baseline_pilot: existing discontinuous step task.
- 08_ball_reward_baselines: additional hard epsilon-ball terminal reward.
- baseline_suite: shared self-contained notebook, tables and interpretation.

Open the notebooks in Jupyter or Colab; NumPy, SciPy, pandas and matplotlib are used. The notebooks contain runnable code and the pretrained bridge weights. Their default outputs document the completed runs; use the run switches in the notebooks to repeat or change the experiment.

These are reduced-budget pilots, not full runs of the original plans: seed 42, 25 iterations, B=32, G=8, 40 transitions per trajectory, 4096 evaluation trajectories, 120-point grid resolution. The checkpoint/geometry matches the supplied archive (ring radius 3, target centers +/-2). The extra methods are adaptations/proxies on this bridge, not verified reproductions of the original published implementations. Times are local measured training times; objective J (higher is better) and loss=-J are evaluation metrics, not directly comparable optimizer training losses. The numerical Doob baseline is a grid reference. Confidence intervals are evaluation-sample intervals, not variability over training seeds. Do not treat these pilot rankings as definitive. The combined CSV aligns common columns across three tasks, leaving task-specific fields blank when absent. Results from older repository runs are not merged because protocols differ.
