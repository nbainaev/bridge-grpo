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

### Obstacle navigation · Reaching a goal efficiently

A frozen bridge carries particles toward a goal without accounting for walls. The controller receives a score after the rollout that combines goal arrival, obstacle crossings, and rounded path length. **SPL** rewards collision-free arrivals in proportion to shortest-path efficiency. **AUC SPL** measures SPL across training and captures how quickly the policy improves.

![Deep Wall animation comparing an untrained diffusion, the frozen pretrained bridge, and the Bridge-GRPO controller](assets/deep_wall_diffusion.gif)

*Deep Wall. All three stages use the same starting particles and sampling noise. The fine-tuned panel uses the Bridge-GRPO checkpoint at 240 training batches.*

#### EA-GRPO and baseline comparison

Each cell shows **final SPL / AUC SPL**. All methods use the same frozen navigation bridge, six paired controller seeds, and 1,843,200 training transitions per run. Adjoint Matching trains on a differentiable reward surrogate. The RAM baseline uses our one-step adaptation of the published method. [Full benchmark and protocol](figures/generated/tsbm/main_long/REPORT.md) · [Navigation comparison plot](figures/generated/tsbm/main_long/main_navigation_spl.pdf)

| Method | Zigzag | U-trap | Deep Wall |
| :--- | ---: | ---: | ---: |
| Adjoint Matching | **0.443 / 0.350** | **0.444 / 0.359** | **0.493 / 0.350** |
| RAM | 0.423 / 0.333 | 0.426 / 0.346 | 0.491 / 0.315 |
| GRPO | 0.418 / 0.337 | 0.423 / 0.342 | 0.476 / 0.311 |
| **EA-GRPO** | 0.390 / 0.277 | 0.404 / 0.306 | 0.472 / 0.325 |
| Branching GRPO | 0.418 / 0.345 | 0.432 / 0.337 | 0.476 / 0.198 |
| Branching GRPO + AE | 0.396 / 0.290 | 0.400 / 0.307 | 0.445 / 0.218 |

On Deep Wall, EA-GRPO had higher AUC SPL than GRPO and RAM, with slightly lower final SPL. On Zigzag and U-trap, EA-GRPO trailed both baselines on both metrics. Adjoint Matching led on all three maps. The joint tilt and navigation experiments also track how often trajectories end in the desired mode. [Joint results and terminal mode mass](figures/generated/tsbm/main_long/REPORT.md#joint-navigation--tilt)

#### CPU usage

| Method | Zigzag | U-trap | Deep Wall |
| :--- | ---: | ---: | ---: |
| Adjoint Matching | 65.1 s | 66.6 s | 67.9 s |
| RAM | 54.8 s | 55.3 s | 55.9 s |
| GRPO | 42.8 s | 43.4 s | 43.8 s |
| **EA-GRPO** | 43.5 s | 43.2 s | 43.3 s |
| Branching GRPO | 40.2 s | 40.0 s | 40.8 s |
| Branching GRPO + AE | 41.8 s | 41.5 s | 42.2 s |

These are median CPU seconds per run over the same six seeds and training budget as the SPL comparison. EA-GRPO stayed within one CPU second of GRPO on all three maps. Peak memory was not recorded in the benchmark summary. [Archived CPU and wall-clock timings](figures/generated/tsbm/main_long/summary.csv)

The separate 15-seed comparison extends the GRPO, Adjoint Matching, and RAM learning curves. [Extended navigation report](figures/generated/tsbm/extended_navigation/REPORT.md) · [Learning curves](figures/generated/tsbm/extended_navigation/extended_learning_curves.png) · [Static comparison on all three maps](figures/generated/tsbm/extended_navigation/bridge_before_after.pdf)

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
