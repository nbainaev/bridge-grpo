# Bridge-GRPO

Fine-tuning pretrained diffusion bridges using terminal rewards without reward gradients.

**[Read the paper](paper.pdf)**

![Illustration of adapting a pretrained bridge from cat sketches to generated cats](assets/cat_bridge_motivation.png)

*Concept illustration. The paper evaluates two-dimensional bridges, obstacle navigation, and MNIST.*

## What the paper studies

Bridge-GRPO freezes a pretrained bridge and trains a small controller using group-relative policy updates and a KL penalty. The paper compares it with Adjoint Matching and a reward-based RAM adaptation. It tests smooth and hard terminal rewards against a numerical reference, then examines digit translation and obstacle navigation.

## Experiment reports

| Experiment | Report |
|---|---|
| Obstacle navigation | [Adaptive exploration diagnosis](experiments/obstacle_navigation/report.md) · [Extended SPL results](figures/generated/tsbm/extended_navigation/REPORT.md) |
| Terminal tilt | [Single-base and multi-base studies](experiments/terminal_tilt/REPORT.md) |
| MNIST ink adaptation | [Separate 1→7 feasibility study](experiments/mnist15/REPORT.md) |
| Push-T | [Planned experiment](experiments/push_t/plan.md) |

The MNIST ink-adaptation study is separate from the paper’s 2→3 experiment. See the [experiment index](experiments/README.md) for the scope of each report.

![Representative Deep Wall diffusion trajectories](assets/deep_wall_diffusion.gif)

## Source code

The main Python package is in [`src/bridge_grpo`](src/bridge_grpo/) and the configuration files are in [`configs`](configs/). The package metadata and dependency lock are included. Archived study runners, training data, and model weights are separate research inputs. The published reports can be read independently.
