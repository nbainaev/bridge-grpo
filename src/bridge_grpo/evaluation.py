"""Read-only access to archived aggregate metrics and uncertainty fields."""
import json

from .training import ROOT, SINGLE_BASE, study_name


def load_summary(series: str):
    return json.loads((ROOT / "results" / study_name(series) / "summary.json").read_text())


def methods(series: str):
    summary = load_summary(series)
    return summary["methods"] if study_name(series) == SINGLE_BASE else summary["main"]["per_method"]
