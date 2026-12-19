"""Build the portable PushT Colab notebook from the project sources."""

import argparse
import json
import textwrap
import zipfile
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--scratch", type=Path, help="Also write bootstrap cells for an attached kernel"
)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
files = [
    root / "configs/pusht.yaml",
    root / "experiments/08_pusht_bridge/requirements-colab.txt",
    *(root / "src/bridge_grpo" / filename for filename in ("__init__.py", "config.py", "io.py")),
    *sorted((root / "src/bridge_grpo/pusht").glob("*.py")),
]
archive = BytesIO()
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for file in files:
        info = zipfile.ZipInfo(file.relative_to(root).as_posix())
        bundle.writestr(info, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
payload = archive.getvalue()
digest = sha256(payload).hexdigest()


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


preflight = """import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
    check=True,
)
assert (3, 10) <= sys.version_info[:2] <= (3, 13), (
    "Select a Colab runtime with Python 3.12 or 3.13 for the pinned simulator wheels"
)
assert torch.cuda.is_available(), "Select a CUDA GPU runtime"
free, total = torch.cuda.mem_get_info()
assert free >= 6 * 2**30, f"Need 6 GiB free GPU memory, found {free / 2**30:.1f} GiB"
assert shutil.disk_usage("/content").free >= 3 * 2**30, "Need 3 GiB free disk space"
"""

bootstrap = f'''import base64
import hashlib
import io
import zipfile

encoded = """{textwrap.fill(b64encode(payload).decode("ascii"), width=96)}"""
bundle = base64.b64decode(encoded)
assert hashlib.sha256(bundle).hexdigest() == "{digest}"
PROJECT = Path("/content/bridge_grpo_pusht")
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    archive.extractall(PROJECT)

requirements = PROJECT / "experiments/08_pusht_bridge/requirements-colab.txt"
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True)
'''

runner = """# Set this to an already mounted Drive directory to persist interrupted runs if desired.
RESULTS = Path("/content/pusht_results")
CACHE = Path("/content/pusht_dataset")
ENV = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "PYTHONUNBUFFERED": "1"}

def command(profile, phase):
    return [
        sys.executable, "-m", "bridge_grpo.pusht",
        "--profile", profile, "--phase", phase, "--resume",
        "--output", str(RESULTS / profile), "--cache", str(CACHE),
    ]

def run(profile, phase, limit):
    subprocess.run(command(profile, phase), cwd=PROJECT, env=ENV, check=True, timeout=limit)
"""

smoke = 'run("smoke", "all", 1800)\n'
baseline = 'run("pilot", "pretrain", 7200)\n'
comparison = 'run("pilot", "finetune", 14400)\n'
notebook = {
    "cells": [
        markdown(
            "# PushT TSBM comparison\n\n"
            "Select **Runtime → Change runtime type → GPU**, then run from the top. "
            "The source bundle is embedded. The runner downloads the pinned public PushT "
            "demonstrations and checks CUDA before training."
        ),
        code(preflight),
        markdown(
            "## Set up the experiment\n\n"
            "The setup cell unpacks the source into the Colab runtime and installs the "
            "simulator and data dependencies. Its archive digest verifies the embedded copy."
        ),
        code(bootstrap),
        code(runner),
        markdown(
            "## Verify the pipeline\n\n"
            "Run two short DSBM passes and two controller updates per method. "
            "Use this run to catch integration errors."
        ),
        code(smoke),
        markdown(
            "## Train the shared visual DSBM baseline\n\n"
            "This phase writes one frozen checkpoint per seed. The controller phase uses "
            "that same checkpoint for every method."
        ),
        code(baseline),
        markdown(
            "## Compare the TSBM controllers\n\n"
            "This phase evaluates frozen DSBM and runs Adjoint Matching, Bridge-GRPO, branching "
            "and exploration variants, PPO, and reward-weighted regression."
        ),
        code(comparison),
        code(
            "from google.colab import files\n\n"
            'archive = shutil.make_archive("/content/pusht_results", "zip", root_dir=RESULTS)\n'
            "files.download(archive)\n"
        ),
    ],
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
(root / "notebooks/PushT_TSBM_Colab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
if args.scratch:
    args.scratch.mkdir(parents=True, exist_ok=True)
    (args.scratch / "colab_setup.py").write_text(preflight + "\n" + bootstrap + "\n" + runner)
    (args.scratch / "colab_preflight.py").write_text(preflight)
