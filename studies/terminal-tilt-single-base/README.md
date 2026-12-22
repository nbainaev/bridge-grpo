# Terminal tilt with a single frozen base

Archived study ID: `bridge13`.


Start with `bridge13.md` (Russian report). `bridge13.png` shows the 70 held-out
runs; `results/summary.csv` and `results/summary.json` contain aggregate metrics.

## Scope

One archived, independently implemented 20-stage DSBM checkpoint; six controller
methods and a no-corrector diagnostic, ten controller seeds each. Seventy-two
validation runs select hyperparameters. DPOK, Flow-GRPO and RAM-local use
published algorithmic cores adapted to the same approximate scalar TSBM
corrector. This is not a reproduction of their original image experiments.
AM has a privileged smooth-reward oracle. EA is an explicitly biased surrogate.
All task feedback in the new experiment is terminal. KL is a separate regularizer.

The actual checkpoint is imbalanced. Its hard reward tilt is approximately
0.29/0.39/43.59/55.73%, not exactly 0/0/50/50. Both actual and ideal targets are
evaluated separately. No target dataset is used by the fine-tuning losses.

## Files

- `core.py`: frozen sampler, binary reward interface, conservative corrector,
  RAM-local and lean adjoint target.
- `train.py`: controller updates; `run_study.py`: validation/main runs.
- `evaluation.py`: independent weighted frozen-model targets and CondSNIS.
- `diagnose_conditional.py`: conditional versus global tilt diagnostic.
- `checks.py`: analytic Gaussian gradient, likelihood, KL and corrector checks.
- `summarize.py`, `make_report.py`: aggregated analysis and report generation.
- `configs/`: every tuning/main configuration.
- `results/`: per-run aggregate traces/diagnostics and summary statistics.
- `models/base.pt`: immutable reference; `models/context.json`: shared corrector.
- `results/main/*.pt`: learned controller weights and corrector coefficients.
- `sources/`: literature verification and unchanged historical pretraining code.

The historical `sources/legacy_pretraining.py` includes old navigation utilities;
they are NOT part of this terminal-only study. Pretraining was not rerun here.
The included checkpoint is the reference for reproducing the current results.

## Reproduce

Python 3.12; versions are pinned in `requirements.txt` and recorded in
`environment.json`. For CPU PyTorch, install it from the official CPU index,
then install the remaining requirements in your isolated environment.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python checks.py
python train.py --context
python evaluation.py --prepare
python run_study.py --phase tune --workers 3
python run_study.py --phase main --workers 3
python evaluation.py --snis
python diagnose_conditional.py
python summarize.py
python make_report.py
```

Existing result JSON files are skipped. To rerun training, move `results/tune`
and `results/main` aside in a working copy. Preserve the supplied frozen model.
If replacing it for a new study, invalidate the old context and evaluation
caches; do not compare against the old reference.

## Exclusions and uncertainty

No raw trajectories, endpoint pools, reference caches, Monte Carlo samples,
console logs or bytecode are included. `evaluation.py --prepare` regenerates
the excluded caches. JSON learning traces are aggregate scalar metrics.
Model weight files contain parameters, not sampled rollouts.

Intervals are 95% Student-t across ten controller seeds, conditional on one
pretrained checkpoint and fixed reference samples. Training-query budgets
exclude common initialization and evaluation costs; all are documented in
the report. Tuning used 75 batches versus 150 in the main study.
