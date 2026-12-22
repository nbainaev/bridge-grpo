# MNIST15 — terminal-reward adaptation of a small pretrained bridge

This is a CPU feasibility study of adapting a frozen image-translation bridge
when its original target examples are unavailable to the RL optimizer. The
MNIST task is **1 → 7 with high mean ink**, using a frozen binary terminal
evaluator. It is a small analogue of adapting a pretrained sketch-to-image
model toward a preferred visual subtype using scores rather than new paired
training data.

The base comes from the supplied `mnist_sb_light.zip`; it is **an independent
SB-Flow reproduction, not an official DSBM checkpoint**. Its inference noise
differs from standard Euler–Maruyama and from its training interpolation. The
experiment models the actual discrete sampler explicitly. No base pretraining
is performed, and neither its weights nor its scaler are updated.

The pilot compares published algorithm adapters DPOK, Flow-GRPO and RAM-local;
the project's GRPO-LOO, EA-GRPO and EA → GRPO variants; privileged smooth-reward
Adjoint Matching; and a privileged real-target bridge-matching oracle. Every
method trains the same 1,645-parameter residual CNN over the same base.

**Scope:** this is fixed-source conditional reward adaptation. There is no
unvalidated image-space TSBM corrector and no claim that the global terminal
tilt constraint is solved. The actual global frozen-output tilt and a real
held-out target subtype are evaluated separately. The limited checkpoint
quality, three controller seeds and the imperfect evaluators constrain the
conclusions.

## Observed results

All 24 main attempts and all three separately budgeted longer oracle runs
completed; no numerical failures were recorded. Three controller seeds share
one frozen base. Values below are final mean ± sample SD on 384 matched test
inputs per seed.

| Method / budget | Binary terminal success | Independent class-and-attribute success | Feature SW1 to real subtype ↓ |
|---|---:|---:|---:|
| Frozen base | 4.43 ± 0.78% | 3.39 ± 0.45% | 0.2350 |
| GRPO-LOO, 60 updates | 4.51 ± 0.66% | 3.56 ± 0.54% | 0.2356 |
| EA-GRPO, 60 updates | 5.38 ± 0.91% | 4.43 ± 0.78% | 0.2362 |
| Privileged GT matching, 60 updates | 7.55 ± 0.45% | 6.16 ± 0.66% | 0.2285 |
| Privileged GT matching, 400 updates | 13.80 ± 5.49% | 11.46 ± 5.03% | 0.2130 |

EA's paired gain over GRPO is +0.87 percentage points in final hard success
and +0.52 points in normalized reward-query AUC. Its path KL is much larger
(3.44 versus 0.46), and feature distance to real subtype does not improve.
On the diagnostic scale `reward - 0.02 * path_KL`, EA is worse. This is a
small exploration signal, not evidence of successful distribution adaptation
or a general ranking of published methods. The longer oracle uses real FIT
targets, a different objective and a separate budget; its seed range is
8.59–19.53% hard success. See the full report for every baseline and every seed.

The main worker pool took 89.07 minutes under changing shared CPU load, with
slow two-thread outliers preserved. Once workers stopped, standalone
8-path × 30-step inference with the residual CNN took a median 0.197 seconds
on two threads. These measure different workloads; full training speed is
not inferred from the inference microbenchmark.

## Read the study

- [mnist15.md](mnist15.md): complete Russian report, findings and all numerical
  results, including the separately budgeted longer oracle.
- [methods15.md](methods15.md): complete mathematical definition, algorithm
  adapters, objectives, discretization and information-access boundaries.
- [audit15.md](audit15.md) and [audit15_update.md](audit15_update.md): provenance,
  likelihood, KL, adjoint and implementation checks.
- [oracle_notes15.md](oracle_notes15.md): privileged real-target matching.
- `task_config.json`, `design15.json`, `configs/main/`: fixed task and run settings.
- `results/summary15.json` and accompanying CSV: aggregate metrics and individual
  run accounting, generated after completion by `analyze15.py`.
- `results/main/`: controller checkpoints, learning curves, scalar diagnostics,
  costs and any structured failure records. The separate numerical report
  discusses their interpretation and limitations.

### Base-quality diagnostic

![Frozen base outputs and the separately evaluated standard-EM sampler](base_quality.png)

`base_quality.png` uses validation inputs. The standard-EM rows are a distinct
sampler diagnostic. The selected upstream 1 → 7 leg is used for all main runs;
the standard-EM sampler is not substituted during RL training.

### Learning curves

![Main learning curves, completion counts and privileged comparisons](learning15.png)

Curve ranges represent observed controller-seed variation at one frozen base.
They do not measure variation across independently pretrained models. The GT
oracle has no training reward-query AUC; its curve belongs on update/time axes.

## Fixed experimental design

| Setting | Value |
|---|---|
| Frozen base | Supplied refined forward SB-Flow drift and original time embedding |
| Direction | 1 → 7, selected on TRAIN-derived validation |
| Image size | 32×32 grayscale |
| Main sampler | 29 Gaussian steps and one common deterministic final map |
| Noise variance per stochastic step | `eps * dt**2 = 1/90` |
| Trainable controller | Unbounded 2→12→12→1 CNN, 1,645 parameters |
| Initial controller | Zero final layer; initial policy equals frozen base |
| Hard terminal reward | Frozen reward classifier predicts 7 and mean ink ≥ 0.1549670696258545 |
| Intermediate task reward | None |
| Controller seeds | 2101, 2102, 2103 |
| Main attempts | 8 methods × 3 seeds = 24 |
| Main optimization | Adam, LR 0.001, 60 updates, one update per fresh batch |
| RL/AM batch | 4 source inputs × 8 paths = 32 scored endpoints |
| Main hard-score budget | 1,920 per RL/AM run; AM hard scores are diagnostics |
| KL coefficient | 0.02 |
| Learning-curve evaluation | 128 examples at updates 0, 20, 40, 60 |
| Final evaluation | 384 examples with separate fixed randomness |
| Execution | CPU, three workers; seed2101: two PyTorch threads, seeds2102/2103: one thread |

No optimizer hyperparameter search is claimed. With one update per fresh
batch, PPO clipping is inactive at the old-policy gradient evaluation. This
pilot therefore does not test the original methods' full multi-epoch PPO
training recipes. Equal updates and scored paths also do not imply equal
compute: RAM and AM require additional base-model derivatives.

EA uses random smooth unit-norm image directions, amplitude 6 and a terminal
success bonus of 1 after four failed pilots. The warm-start version uses full
EA through update 10, tapers it on updates 11–19, and switches the entire
sampling/advantage branch to ordinary GRPO at update 20. The exploratory
surrogate is biased because full behavior importance weights are absent.

## Reproduce from the included checkpoints

[Prepare the MNIST dataset](#local-dataset) before running evaluation or training commands.

Run commands from this directory. The supplied bridge, frozen reward/evaluation
classifiers, feature normalization, task configuration and controller configs
are included. The runtime package versions are recorded in `environment15.json`:
Python 3.12.16, CPU PyTorch 2.16.0, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0.
Matplotlib is used for plots and tqdm for the vendored code. Use a compatible
CPU environment; no network access is required once those dependencies exist.

Large **generated** reference caches are deliberately omitted from the archive.
Rebuild them from the included frozen models before running or evaluating:

```bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
python checks15.py
python evaluation15.py --split val --n 1024
python evaluation15.py --split test --n 2048
python run15.py --workers 3
python analyze15.py --evaluate-base
python oracle_long15.py
python analyze15.py
python report15.py
python plots15.py
python finish15.py --include-oracle-long
python benchmark15.py
python assemble15.py
python package15.py
```

`oracle_long15.py` is the separately declared 400-update, 12,800-target-exposure
diagnostic. It is not part of the 60-update matched ranking and can be omitted
if only the main study is reproduced; in that case call `finish15.py` without
the longer-oracle flag. The included final report must not be relabeled as
new results after a fresh run without updating its interpretation.

Run `benchmark15.py` after all training/evaluation workers finish. It makes no
reward queries and measures repeated inference at one and two PyTorch threads.
Its standalone timings are a hardware diagnostic, not measurements of full
RL updates. `package15.py` validates archive contents and writes `mnist.zip`.

`run15.py` reads `configs/main/*.json` and writes `results/main/`. Existing
completed or failed records are resumed without rerunning that seed when the
canonical config and fixed-task hash match; completed records require their
controller checkpoint. To perform a fresh reproduction, use a separate copy
of the study and move its saved `results/main` directory to a separate backup
before running. For a fresh long-oracle reproduction, also back up
`results/oracle_long` so its completed records are not reused. Preserve the
original records and compare the new run explicitly.
Do not silently remove failed seeds or replace them with successful seeds.

Run `finish15.py` only after all 24 main attempts finish. It reuses the already
computed 3×384 matched frozen-base metrics in `results/frozen_base_final.json`
without repeating those full evaluations. It renders `translations15.png`
and `difference15.png` from the first 12 inputs of seed 2101's fixed final
evaluation selection, replaying the complete first batch of 32 to preserve
the noise tensor and convolution batch shape. The difference figure uses one
shared linear color scale. The real TEST subtype row is unpaired. Failed
methods stay visible as failed rows; no images are selected for quality.
`results/translation_grid.json` records source IDs, noise/checkpoint hashes,
and inverse-scaled endpoint clipping fractions for those 12 examples only;
these small-sample diagnostics are not population quality metrics. No generated
image or trajectory arrays are retained. If the separately labeled longer GT
run exists, use `python finish15.py --include-oracle-long` to add it explicitly.

A single configured attempt can be run with:

```bash
python train15.py --config configs/main/ea_anneal_s2101.json --out results/main/ea_anneal_s2101.json
```

The standalone first-proposal diagnostic uses validation only:

```bash
python probe15.py
```

The initial one-batch validation smoke is retained in `results/smoke/`. Its
first implementation used a sine envelope denominator of N=30; main uses K=29
to match the fixed proposal diagnostic. This pre-main difference is recorded
in `results/smoke_summary.json`; smoke results are not part of the main ranking.

### Optional evaluator reconstruction

Saved evaluator checkpoints are enough for reproduction; fitting them again
is optional. `prepare15.py` trains only the small evaluators and performs
calibration, never the base bridge. In a separate fresh study copy:

```bash
python prepare15.py --phase classifiers
python prepare15.py --phase calibrate
python prepare15.py --phase test_classifiers
```

Classifier checkpoints are selected using validation macro accuracy over a
fixed eight-epoch budget. Calibration selects the leg and threshold on
TRAIN-derived validation. The test-classifier command is evaluation after the
task is locked. If any evaluator, threshold, checkpoint, scaler, source law,
sampler or temperature changes, rebuild references and treat that as a new
experiment; do not combine its outputs with this study's records.

### Runtime amendment

Before any seed2102/2103 run began, a FIT-only timing probe found nearly equal wall-time but about2.49× less process CPU time with one PyTorch thread. Fixed-noise outputs on eight FIT inputs agreed exactly. All methods retain two threads for seed2101 and use one thread for seeds2102/2103. Algorithms, code, queries, updates and all non-thread config fields remain unchanged. The original configs and hashes are retained under `configs/runtime_original/` and the initial lock files. This is a runtime allocation decision, not reward-based tuning; it does not prove bitwise identical entire training under different thread counts. See `results/thread_probe.json`, `results/thread_compatibility.json`, and `runtime_amendment.json`.

## Ground-truth target-data oracle

`gt_matching` uses 471 real **FIT** target images with true class 7 satisfying
the exact same frozen class/mean-ink criterion. It regresses the common
controller toward Brownian-bridge conditional drifts using independent real
source/target pairs. The reference diffusivity is `q/dt = 1/3`, matching the
stochastic-step noise convention; the deterministic final-map discrepancy
remains explicit.

This is one-sided target-data bridge matching, not an alternating DSBM solve
or a guaranteed upper bound. Its 60-update main run has 1,920 target-image
exposures and **zero training reward queries**. Evaluation scores and target
subset preparation costs are counted separately. Its query-axis AUC is null.
A separately labeled 400-update oracle extension, if supplied, is a different
resource budget and must remain outside the matched 60-update ranking.

`oracle_long_design_lock.json` records that extension's initial design. Its
thread-only exception is covered by the same runtime amendment as main.
The longer run starts again from the zero controller with the same seed;
its first 60 updates do not count as another independent replica. Its own
evaluation grid is 0/100/200/300/400, while the 60-update point comes from main.

## Metrics and data separation

The main feature metric averages exact empirical 1D Wasserstein distances
along 96 fixed projections of 64 standardized independent-classifier features.
Feature normalization and projection directions are established on FIT only.
The three reference distributions are the globally reweighted frozen output,
the real held-out target subtype, and the full real target class.

At beta 0.02 the global tilt is nearly hard conditioning; the effective sample
size of the weighted reference is reported. A small successful subset can
make distribution estimates noisy even when the unweighted pool is large.
Mean ink may be increased by artifacts, so hard reward, independent class and
subtype success, feature distances, raw-state diagnostics and image grids
should be read together.

RL optimization receives FIT source examples, the frozen base/scaler and
binary generated-endpoint scores. It receives no target image samples or
evaluation feature/reference arrays. AM receives the additional smooth
terminal oracle and its gradient. GT matching receives real FIT target images.
The independent evaluator and all TEST targets are evaluation-only in the
current implementation.

Earlier discarded scratch work did inspect TEST outputs and monitor a
discarded classifier on TEST. Fresh evaluators and all current choices use
FIT/validation, and algorithm/data settings were locked before TEST reference creation. A later CPU-only thread-allocation amendment is documented in `runtime_amendment.json`; it used no reward outcomes.
The previous researcher exposure is disclosed rather than describing TEST as
never seen. Finite outliers remain in statistics; numerical failures are
retained with their partial curves and explicit completion counts.

The main matched budgets are distinct from shared preparation and exploratory
diagnostics. Pre-main reference/exploration jobs were interrupted and restarted;
those events are disclosed in `results/infrastructure_notes.json`. The saved
per-run counters describe the actual main attempts, not an exact accounting
of every operation in the earlier scratch sessions.

## Provenance, license and archive contents

The upstream repository is
[1257813194/Schrodinger-Bridge-Flow-PyTorch](https://github.com/1257813194/Schrodinger-Bridge-Flow-PyTorch/tree/0e4649ccd86083e480e32466d1af4073a0cb6593),
commit `0e4649ccd86083e480e32466d1af4073a0cb6593`, MIT licensed. Its model source,
network source, README, LICENSE and both small weight files were byte-verified
against that exact commit. See `results/upstream_commit_verification.json`.
The scaler was reconstructed before this handoff; its archived SHA256 and
numerical construction are checked separately. The backward-loader bug in the
upstream implementation is corrected by the supplied CPU adapter.

The original license is retained at `vendor/mnist_sb_light/upstream/LICENSE`.
Dataset source and licensing/attribution notes are preserved in
`vendor/mnist_sb_light/README.md`; the upstream code license does not replace
those dataset notes.

## Local dataset

This checkout contains code, configs, weights, scalar traces, figures, and reports. The raw MNIST arrays and generated reference caches are excluded. Before running a data-dependent command, restore the original subset from the v2 handoff with [the setup script](../../README.md#mnist-data-setup). It writes verified data to the ignored `vendor/mnist_sb_light/data/` directory. Reading the report and aggregate results requires no dataset.

### Primary references

- [Schrödinger Bridge Flow for Unpaired Data Translation](https://arxiv.org/abs/2409.09347).
- [DPOK](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html).
- [Flow-GRPO](https://arxiv.org/html/2505.05470v1).
- [Reinforce Adjoint Matching, local Appendix C.6 variant](https://arxiv.org/html/2605.10759v2).
- [Adjoint Matching](https://arxiv.org/html/2409.08861v5).
- [Diffusion Schrödinger Bridge Matching](https://arxiv.org/abs/2303.16852), a distinct framework not reproduced as an official checkpoint here.
