# Independent DSBM pretraining for bridge14

Three independent runs (seeds 401, 402, 403) use the same archived 2D DSBM
model family. These are independent implementations/checkpoints, not a
reproduction from an original-author repository.

## Fixed protocol

- Four isotropic Gaussian source modes and four target modes, each with
  weight 1/4 and component standard deviation 0.19.
- Width-128 two-hidden-layer SiLU forward and reverse networks; drift output
  divided by `1-t+0.08`, exactly as in the archived checkpoint family.
- Brownian reference sigma 0.75; 40 Euler steps in each generated coupling.
- 30 alternating forward/backward Markovian projection stages, 400 Adam
  updates per direction/stage, batch 256, coupling pool 8192.
- Training endpoint draws use equal numbers from each mode and random
  Gaussian draws inside the mode. They are shuffled. This stratification
  reduces finite-pool imbalance; it does not change the intended marginals.
- Adam learning rate is 0.001 through stage20 and decreases linearly to
  0.00025 over stages21–30. Optimizer state persists across stages.
- All methods later receive each selected checkpoint unchanged.

For paired endpoints `(x0,x1)` and uniform `t`, train the Markovian drift on
Brownian-bridge samples:

```
x = (1-t) x0 + t x1 + sigma sqrt(t(1-t)) epsilon
loss = mean || (1-t) f(x,t) - (x1-x) ||²
```

Fresh forward trajectories from the source provide reverse training pairs;
fresh reverse trajectories from the target provide the next forward pairs.
The initialization pairs independent source and target draws. Brownian
motion is the reference process, not the final learned bridge.

## Selection and separation from RL

Among stages10–30, select the checkpoint minimizing the arithmetic mean of
forward and reverse validation SW1. The validation has4096 samples per
direction, fixed seed24680,32 fixed projection directions. Its random stream
does not alter the training random stream. This rule was set before the runs.

After selection, evaluate the selected checkpoint on32768 independently
sampled endpoints per direction using seed97531. This test evaluation never
changes which checkpoint is selected. Neither downstream RL rewards nor
controller performance are used in pretraining or checkpoint selection.
Source and target samples are available here during pretraining; the later
fine-tuning phase may only sample the saved model and query its terminal
oracle.

## Files

- `seed401/base.pt`, etc.: validation-selected forward/reverse weights, same
  state-dict format as the archived `base.pt` (`f` and `r` keys).
- `final.pt`: weights after the last stage, saved separately.
- `config.json`, `trace.json`, `pretraining.json`: full setup, aggregate stage
  metrics, selection, final independent metrics and wall time.
- `summary.json`: compact results for all three seeds.
- `pretrain14.py`: complete script. CPU threads1.

The raw generated endpoint pools are not saved. The console log is an
intermediate work file and should be excluded from a no-raw-results archive.

Run from this directory or another working directory:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python pretrain14.py --seeds 401 402 403
```

The chosen checkpoints still approximate finite-step DSBMs; they do not have
exact endpoint marginals. Downstream evaluation should therefore continue
to distinguish the actual frozen-model tilt from the ideal GMM tilt.
