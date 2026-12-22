# Integration validation — bridge-grpo-v2

Historical validation of the incoming handoff before the repository reorganization. The current checkout provides the MNIST arrays through optional local setup.

Date: 2026-12-22. No scientific pretraining, RL sweep, or experiment rerun was launched during this integration.

## Inputs and preservation

- Base: `bridge-grpo-final.zip` (the latest GitHub-ready package, including its genuine root `uv.lock`, Bridge13/14 records, checkpoints, and Bridge14 paired-rollout GIF).
- Completed experiment: `mnist.zip` (MNIST15, third-party SB-Flow checkpoint, all original configs, run records, weights, data, figures and audit documents).
- Prepared project: `dsbm.zip` (standalone DSBM-IMF package with its own `pyproject.toml`, `uv.lock`, data and tests).

The two MNIST projects remain separate: MNIST15 is completed on one supplied SB-Flow base; `experiments/mnist_dsbm/` is DSBM-IMF-from-scratch and **NOT RUN / PREPARED ONLY**. No result or checkpoint was transferred between them. The original DSBM test report was preserved; its README checksum entry was refreshed after adding the explicit status/launch plan.

## Checks performed in this integration

| Check | Result | Notes |
|---|---|---|
| Root `uv lock --check` | PASS | `uv 0.10.0`; 28 packages resolved without changing the lock |
| Root `pytest -q` | PASS | 2/2 tests |
| Root CPU smoke | PASS | Executed with `PYTHONPATH=src`; returned `CPU smoke OK` |
| Root aggregate figure regeneration | PASS | Rebuilt Bridge13/14 figures from archived aggregate JSON |
| DSBM `scripts/check.py` | PASS | Package/config static checks |
| DSBM unit/integration suite | PASS | 117/117 tests, run with `python -m unittest discover -s tests -v` |
| DSBM bounded MNIST smoke | PASS | 19/19 checks; `test_only=true`; no research result inferred |
| DSBM suite dry-run plan | PASS | 3 pretrains, 5 tasks, 7 finetune recipes, 1 oracle recipe enumerated; `experiments_executed=false` |
| DSBM `SHA256SUMS` | PASS | All listed package files match after updating the README entry |
| MNIST15 vendored SB-Flow `SHA256SUMS` | PASS | All vendored upstream files, weights and offline data match |
| Root and DSBM lockfiles | PRESENT | Both genuine lockfiles retained byte-for-byte from supplied packages |
| Bridge14 GIF | PRESENT | `figures/assets/bridge14_paired_rollout.gif` |
| ZIP integrity | PASS | All entries tested after packaging |

## Checks blocked by this environment

- Root `uv sync --locked` was attempted but could not download `typing-extensions==4.16.0` from PyPI because DNS/network access is unavailable. The root lock itself passes `uv lock --check`.
- The DSBM project pins Python 3.12 (`.python-version`). This environment only has Python 3.13.5; `uv lock --check` attempted to download CPython 3.12.12 and failed on DNS. The supplied DSBM `uv.lock` was retained and its complete `SHA256SUMS` manifest passes. A DSBM locked sync was not attempted after the interpreter download failure.
- The root's `uv run --locked` route was therefore not fully exercised in this offline environment. The root smoke and tests were run directly against the source tree instead.

The earlier `bridge-grpo-final.zip` validation record is retained in `VALIDATION.md`; this file records the additional integration checks and the current environment-specific limitations. Do not interpret software tests as evidence of DSBM base quality, fine-tuning effectiveness, or full-training runtime.
