# Build and validation record

Validation was attempted in the available container on 2026-12-22 (Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, Matplotlib 3.10.8, pytest 9.0.2).

| Check | Result |
|---|---|
| CPU checkpoint rollout smoke (`PYTHONPATH=src python scripts/smoke.py`) | Passed; output shape `(3, 2, 41, 2)`, finite states and terminal binary rewards |
| Pytest smoke tests | Passed: 2 tests |
| Regenerate Bridge13/14 plots from archived `summary.json` | Passed; `bridge13_auc.png`, `bridge14_auc.png`, `bridge14_outliers.png` generated |
| Inspect all supplied weights | Passed; all 290 `.pt` files from both archives loaded without errors and tensor structures/hashes inventoried in `provenance/weight_inventory.json` |
| Inspect representative frozen and trained checkpoints | Passed; retained tensor keys/shapes and configs inspected; SHA256 provenance manifest retained |
| `uv lock` | **Not completed**: PyPI DNS/network unavailable in the build environment; uv could not resolve/download package metadata |
| `uv lock --check` | Not runnable: no genuine `uv.lock` could be generated |
| `uv sync --locked` / `uv run --locked` | Not runnable for the same reason |

**Original builder status (superseded by independent packaging verification below):** no fabricated `uv.lock` was created. The project metadata is in `pyproject.toml`; generate and commit a real lockfile in a network-enabled environment with `uv lock`, then verify `uv lock --check`, `uv sync --locked`, and the documented commands. This is the one requested packaging requirement that could not be completed here, and the repository must not be described as fully locked until then.

## Independent packaging verification (2026-12-22)

The original builder's network failure was resolved in a separate environment. `uv` 0.13.15 generated the genuine lockfile, with Python 3.12–3.13 and pinned direct versions matching the original smoke environment: NumPy 2.3.5, PyTorch 2.10.0 (CPU index for Linux/Windows), Matplotlib 3.10.8, pytest 9.0.2.

| Check | Result |
|---|---|
| `uv lock --check` | Passed |
| `uv sync --locked` | Passed in a newly created Python 3.12.16 environment |
| `uv run --locked python scripts/smoke.py` | Passed, finite `(3, 2, 41, 2)` paths |
| `uv run --locked pytest -q` | Passed 2/2 |
| `uv run --locked python scripts/regenerate_figures.py` | Passed, three plots regenerated from archived summaries |

This validates the packaging and CPU smoke workflows, not a full rerun of the 280 main attempts. Versions differ from some archived training environments; original manifests remain in the study directories.

The Bridge13 and Bridge14 archived `results/summary.json` files match the original input archives byte for byte (SHA-256 verified). The optional paired rollout GIF was regenerated from the original frozen Base 401 and the original EA→GRPO controller (seed 201), using 128 matched inputs and noise realizations; 75/128 vs 128/128 accepted in this illustrative sample, not the aggregate study result.
