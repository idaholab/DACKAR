"""Backtest Stage D's analog retrieval on the Millbrook Unit 2 history.

Each outage's emergent jobs (RF-18 to RF-22, 24 jobs) are estimated from the
outages before it only, and Stage D's P50/P80/P90 are compared with the actual
durations (see dackar.outage.evaluation.analog_backtest for the metrics).
Descriptions go through the ingestion ComponentIdRemover first, as in the
pipeline.

Run from the repository root::

    PYTHONPATH=src python examples/outage/millbrook_u2/backtest_analogs.py

The history is synthetic and templated, and 24 queries is small (one job moves a
coverage figure by about 5 points), so the table shows how to compare settings
rather than which setting is best; rerun it on plant history before changing
defaults.
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from dackar.outage.evaluation import backtest_analogs
from dackar.outage.outage_uncertainty.preprocessing.cleaners import ComponentIdRemover
from dackar.outage.stages.stage_d_analogs import (
    HistoricalAnalogConfig,
    build_analog_retriever,
)

HERE = Path(__file__).resolve().parent
DATASET_FILE = HERE / "millbrook_u2_dataset.json"

CLEAN = ComponentIdRemover().transform


def backtest_records() -> List[Dict[str, Any]]:
    """All Unit 2 activities plus the RF-22 ground truth, labelled with the
    component and task family of their component (as Stage A would resolve)."""
    d = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    comps = {c["component_id"]: c for c in d["components"]}
    records = []
    for a in d["activities"] + d["rf22_ground_truth"]:
        comp = comps.get(a["component_id"], {})
        records.append({
            **a,
            "component_family": comp.get("component_family"),
            "task_family": comp.get("task_family"),
            "discipline": a["discipline"].lower(),
            "plant_id": d["metadata"]["plant_id"],
        })
    return records


def run(lexical: str = "jaccard", threshold: float = 0.60,
        quantile_method: str = "weibull", use_labels: bool = True) -> Dict[str, Any]:
    """One backtest; returns ``{"rows": ..., "summary": ...}``."""
    config = HistoricalAnalogConfig(
        similarity_threshold=threshold, quantile_method=quantile_method)
    return backtest_analogs(
        backtest_records(),
        build=lambda history: build_analog_retriever(history, config, lexical=lexical),
        use_labels=use_labels,
        clean=CLEAN,
    )


def main() -> None:
    logging.disable(logging.WARNING)
    cols = ("n_no_analogs", "coverage_p80", "coverage_p90", "pinball_p80",
            "median_abs_pct_error_p50", "analog_precision", "mean_analogs")
    heads = ("no analog", "P80 cov", "P90 cov", "pinball80", "P50 err", "precision", "analogs")
    print(f"{'labels':7} {'lexical':8} {'quantile':9} {'thresh':>6} | "
          + " ".join(f"{h:>9}" for h in heads))
    for labels, lexical, quantile, threshold in itertools.product(
            (True, False), ("jaccard", "bm25"), ("hazen", "weibull"), (0.35, 0.45, 0.60)):
        s = run(lexical, threshold, quantile, labels)["summary"]
        cells = " ".join(f"{'-' if s[c] is None else s[c]:>9}" for c in cols)
        print(f"{'yes' if labels else 'no':7} {lexical:8} {quantile:9} {threshold:6.2f} | {cells}")
    print(f"\n{run()['summary']['n_queries']} emergent jobs estimated from earlier outages; "
          "coverage targets 0.80 / 0.90.")


if __name__ == "__main__":
    main()
