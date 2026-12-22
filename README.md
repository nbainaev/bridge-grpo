<h1 align="center">Bridge-GRPO</h1>

<p align="center"><strong>Fine-tuning pretrained diffusion bridges without reward gradients</strong></p>

<p align="center">
  Azamat Muliukov · Nikita Bainaev-Mangilev · Anastasia Murzina · Dmitry Egorov · Salavat Alyukov
</p>

<p align="center">
  <a href="paper.pdf"><strong>Read the paper</strong></a> ·
  <a href="#results">Results</a> ·
  <a href="#experiment-reports">Experiment reports</a> ·
  <a href="#getting-started">Getting started</a>
</p>

[![Visual abstract showing forward and backward bridge pretraining, then controller fine-tuning on rollouts from the same cat sketch using binary rewards](assets/bridge_visual_abstract.png)](assets/bridge_visual_abstract.png)

*Panel A shows how alternating forward and backward fitting learns a bridge from unpaired samples. Panel B freezes that bridge and trains a controller by comparing terminal rewards across rollouts from the same input. The cat sequences illustrate the process with Brownian-bridge pixel interpolations.*

A diffusion bridge transports samples from one distribution to another. Once it is pretrained, you may want its outputs to satisfy an extra criterion, such as a minimum ink intensity or a collision-free route. Bridge-GRPO adapts the bridge using scores computed after each rollout. A binary threshold, a simulator, or any other evaluator that returns a scalar can supply the learning signal.

## How Bridge-GRPO works

1. **Freeze the bridge and add a controller.** The controller learns an additive correction to the pretrained drift at each diffusion step.
2. **Compare rollouts from the same input.** For each starting point, sample several trajectories. Score each one and subtract a KL penalty for deviating from the frozen bridge. A leave-one-out baseline compares each return with the other returns in its group.
3. **Update the controller.** Use the group-relative advantages in a clipped policy-ratio objective. The rollout scores and Gaussian transition likelihoods are sufficient for the update.

For endpoint-only rewards, the KL-regularized optimum reweights the frozen bridge’s endpoint distribution **conditional on each input**. An endpoint with reward `R` receives weight proportional to `exp(R / β)`, where `β` sets the strength of the KL penalty. This gives the 2D experiments a numerical target for evaluating how far fine-tuning gets. [Method and objective in the paper](paper.pdf)

## Results

### 2D terminal tilt · How close do we get to the optimum?

| Terminal reward | Bridge-GRPO | Adjoint Matching | RAM |
| :--- | ---: | ---: | ---: |
| Smooth | **97.0%** | 96.5% | 91.1% |
| Hard step | **77.1%** | 75.1% | 67.8% |

Each value is the mean fraction of the KL-regularized objective gap closed between the frozen bridge and the numerical optimum. Adjoint Matching used a smooth training surrogate for the hard step, and RAM used the paper’s endpoint adaptation. With four times the training iterations, Bridge-GRPO reached **86.5%** on the hard step, below the prespecified **90%** target. [Evaluation protocol and seed variation](paper.pdf)

### EA-GRPO vs. published baselines on terminal tilt

The multi-base study evaluates a binary endpoint reward on **three independently pretrained bridges**, with ten controller seeds per bridge. DPOK, Flow-GRPO, and RAM use adaptations of their published objectives within the same sampler and corrector. Adjoint Matching has access to a smooth reward oracle.

| Method | Completed | Mean SW1 AUC ↓ | Median SW1 AUC ↓ | Median final SW1 ↓ | Median training time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DPOK | 30/30 | 0.3931 | 0.3912 | 0.2175 | 10.0 s |
| Flow-GRPO | 30/30 | 0.4909 | 0.4865 | 0.4346 | 19.8 s |
| RAM | 29/30 | 51.8600 | 0.1693 | 0.0464 | 34.9 s |
| GRPO-LOO | 30/30 | 0.1837 | 0.1766 | 0.0468 | 33.9 s |
| **EA-GRPO** | 30/30 | 0.1084 | 0.1069 | 0.0333 | 13.8 s |
| EA → GRPO | 30/30 | 0.1086 | 0.1088 | 0.0318 | 11.2 s |
| Adjoint Matching (smooth oracle) | 30/30 | 0.4402 | 0.4292 | 0.0485 | 26.8 s |

EA-GRPO's mean AUC was **41% lower** than GRPO-LOO's and was lower in **all 30 paired runs**. The 95% interval across the three pretrained bases included zero. RAM's mean was dominated by extreme finite outliers, and one run failed. In the single-base study, EA-GRPO also had lower mean AUC than GRPO-LOO (**0.158 vs. 0.473**) and RAM (**0.158 vs. 0.448**). Lower SW1 AUC indicates faster matching of the tilted endpoint distribution over the reward-query budget.

Training time is median elapsed wall-clock time on CPU among completed runs and excludes evaluation. Optimizer updates per batch varied by method. The archive contains no process CPU-time or peak-memory measurements for these studies. [Study report](experiments/terminal_tilt/REPORT.md) · [Single-base data](experiments/terminal_tilt/single-base-summary.csv) · [Multi-base data](experiments/terminal_tilt/multi-base-summary.csv)

### Obstacle navigation · Reaching a goal efficiently

A frozen bridge carries particles toward a goal without accounting for walls. The controller receives a score after the rollout that combines goal arrival, obstacle crossings, and rounded path length. **SPL** rewards collision-free arrivals in proportion to shortest-path efficiency. **AUC SPL** measures SPL across training and captures how quickly the policy improves.

![Deep Wall animation comparing an untrained diffusion, the frozen pretrained bridge, and the Bridge-GRPO controller](assets/deep_wall_diffusion.gif)

*Deep Wall. All three stages use the same starting particles and sampling noise. The fine-tuned panel uses the Bridge-GRPO checkpoint at 240 training batches.*

[Archived navigation report](figures/generated/tsbm/extended_navigation/REPORT.md) · [Learning curves](figures/generated/tsbm/extended_navigation/extended_learning_curves.png) · [Static comparison on all three maps](figures/generated/tsbm/extended_navigation/bridge_before_after.pdf)

## Experiment reports

| Study | Question | Report |
| :--- | :--- | :--- |
| Terminal tilt | Does adaptive exploration improve endpoint distribution matching across pretrained bases? | [Single-base and multi-base results](experiments/terminal_tilt/REPORT.md) |
| Adaptive exploration in navigation | Can shifted rollouts discover high-reward paths, and how should the policy learn from them? | [Proposal and imitation ablations](experiments/obstacle_navigation/report.md) |
| Branching GRPO and joint tilt + navigation | What happens when rollouts share prefixes and the controller must also steer the endpoint distribution? | [Matched final SPL and AUC SPL](figures/generated/tsbm/main_branching/REPORT.md) · [Longer-budget comparison](figures/generated/tsbm/main_long/REPORT.md) |
| Push-T | How could the bridge controller adapt action chunks for a manipulation task? | [Experiment plan](experiments/push_t/plan.md) · [Colab notebook](notebooks/PushT_TSBM_Colab.ipynb) |

**What adaptive exploration found.** Early shifted rollouts found more collision-free paths. In the shorter-budget navigation ablation, removing the auxiliary imitation loss recovered **75%** of the AUC SPL gap on Zigzag and **89%** on U-trap. On Deep Wall, the archived exploration variant improved AUC SPL over GRPO despite a slightly lower final SPL. The effect depended on the map and on how the update weighted the successful proposals. [Adaptive exploration diagnosis](experiments/obstacle_navigation/report.md)

See the [experiment index](experiments/README.md) for study scope and status.

## Getting started

The package uses Python 3.12 or 3.13 and a locked [uv](https://docs.astral.sh/uv/) environment. From the repository root:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked python -m bridge_grpo plan --experiment 01_smooth_am_vs_grpo
```

The `plan` command resolves the configuration matrix and lists runs without training. Some legacy matrix entries are placeholders. Rerunning the archived studies also requires their experiment-specific runners, model checkpoints, and data. The reports document their settings and evaluation protocols.

| Path | Contents |
| :--- | :--- |
| [`src/bridge_grpo/`](src/bridge_grpo/) | Python package, experiment CLI, rewards, and metrics |
| [`configs/`](configs/) | Bridge, method, reward, and experiment configurations |
| [`experiments/`](experiments/) | Study reports and Push-T protocol |
| [`figures/`](figures/) | Plots, learning curves, and supplementary experiment results |
| [`assets/`](assets/) | README illustrations and animations |
| [`paper.pdf`](paper.pdf) | SAPFIR AI Intensive research paper draft |
