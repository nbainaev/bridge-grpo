# Terminal tilt across three pretrained bases

Archived study ID: `bridge14`.


The report is bridge14.md. The mathematical implementation is described in
methods.md and the design fixed before held-out training is in design.md.

This is an independently implemented 2D research study. DPOK, Flow-GRPO objective,
RAM-local and AM are adaptations of published algorithm cores, not runs of
original image-generation repositories. EA and its warm-start schedule are our
research variants. Terminal task reward is nondifferentiable except for the
explicitly privileged AM comparator.

## Reproduce fine-tuning from saved checkpoints

Use the saved bases/legacy and bases/401–403 model files. They and the scalar
calibration contexts are included. Large reference caches are intentionally not
archived; reconstruct them from each frozen model before any training.

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python evaluation.py --prepare --base-id legacy
python run_study.py --phase prepare --workers 2
python checks.py
python check_schedule.py
python run_study.py --phase tune --workers 3
python run_study.py --phase main --workers 6
python run_study.py --phase mechanism --workers 2
python summarize.py
python make_report.py
```

Runs resume from existing JSON only when the saved config matches. To recompute
all model training, use a fresh extraction and move results/tune, results/main
and results/mechanism to a separate backup directory before running. Never mix
old output JSON with changed configs. Main model files are required for valid
resume. The report's means are over 3 base seeds; 30 controller runs are not 30
independent pretrained models.

## Reproduce pretraining

```bash
python pretrain_work/pretrain14.py --seeds 401 402 403
```

This writes checkpoints inside pretrain_work/seedNNN. To evaluate genuinely
retrained bases, start with fresh bases/401–403 directories before preparation;
prepare does not overwrite existing saved bases. The legacy checkpoint is the
exact carried-forward study13 model, included as an artifact; this script does
not recreate its historical training. The archive retains selected and final
new pretraining weights, configs and stage-level summaries.

Changing a checkpoint, source law, reward, noise or step discretization requires
new calibration/context and evaluation references. environment.json records the
hashes of base/context/reference metadata used in this completed study. Keep N40
and sigma.75 for this protocol. The new base pretraining rule uses30stages×400
updates/direction with validation-only stage selection; see the pretraining code
and per-seed config and pretraining.json files in pretrain_work.

## Vectorization checks and isolated timing

The main training results use the sequential sampler. The optimized sampler is
an independently checked implementation and its timing is an isolated CPU
microbenchmark. Run the benchmark after other training processes have stopped:

```bash
python vectorization.py --check
python vectorization.py --benchmark --groups 12 --blocks 24 --batches-per-block 4
```

Both implementations score exactly the retained endpoints. Speculative sampling
uses extra SDE transitions when exploration triggers. It is not necessarily
faster during cold start; the benchmark reports cold and trained controllers.

## Numerical failures and recovery provenance

All 394 unique controller configurations/seeds have a JSON record. Tuning has
141 completed trainings and 3 numerical failures; main has 209 completions and
1 numerical failure; mechanism diagnostics have 40 completions. A failure is
never replaced by a new seed. Undefined final error is not assigned a fabricated
penalty. All finite outliers remain in the primary mean; medians are descriptive
only. Completion rates are reported alongside conditional accuracy metrics.

One completed GRPO run has an infinite norm reported by gradient clipping but
finite scientific metrics. The infinite norm can affect clipping and updates,
so this is a numerical-stability warning, not merely a display issue. The saved
reading is explicitly null with a matching warning. A repeated execution
recovered its JSON serialization; clipping and optimizer behavior were not
changed. Three original tuning failures were also rerun to recover structured
failure records. These extra executions are recorded in recovery_provenance.json
and are not independent replications.

## Contents and exclusions

Included: all source code, configs, model parameters, aggregate JSON/CSV results,
pretraining traces, mathematical checks, report, figure and file-hash manifest.
Excluded: endpoint reference pools, raw trajectories/innovations, `.npz`/`.npy`
caches, console logs and Python caches. Per-batch scalar diagnostics are
aggregate statistics, not raw samples. AM's additional smooth evaluations and
gradient access are separate from the common scored-path budget.
