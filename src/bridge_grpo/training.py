"""Dispatch to the archived terminal-tilt training implementations."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SINGLE_BASE = "terminal-tilt-single-base"
MULTI_BASE = "terminal-tilt-multi-base"
STUDY_PHASES = {
    SINGLE_BASE: ("tune", "select", "main"),
    MULTI_BASE: ("prepare", "tune", "select", "main", "mechanism"),
}
_ARCHIVE_ALIASES = {"bridge13": SINGLE_BASE, "bridge14": MULTI_BASE}


def study_name(series: str) -> str:
    name = _ARCHIVE_ALIASES.get(series, series)
    if name not in STUDY_PHASES:
        raise ValueError(f"Unknown terminal-tilt study: {series}")
    return name


def run_study(series: str, phase: str, workers: int = 1) -> int:
    name = study_name(series)
    if phase not in STUDY_PHASES[name]:
        raise ValueError(f"Unsupported phase for {name}: {phase}")
    study = ROOT / "studies" / name
    cmd = [sys.executable, str(study / "run_study.py"), "--phase", phase]
    if name == MULTI_BASE:
        cmd.extend(["--workers", str(workers)])
    return subprocess.call(cmd, cwd=study)
