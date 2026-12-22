"""Run the analysis methods for one plant (phase 4).

Reads the ingested records from ``<run>/ingest/``, loads the plant profile, and runs the methods in
order (``runner.py``). With ``--stores`` the methods write through the protocol (Neo4j when
``NEO4J_URI`` is set, Chroma in ``<run>/chroma``); without it they run analysis-only and write
findings files under ``<run>/analysis/``.

Run:  python -m dackar.knowledge_platform.pipeline.analyze <run_dir> <profile.yaml> [--stores] [--only A3,A4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import pandas as pd

from .methods import ALL
from .profile import load_profile
from .runner import Context, run_methods


# Repetitive columns that no method groups on are read as categories, to save memory. Columns that
# methods group on (site, unit) stay plain strings: a groupby over a category column also returns
# combinations that never occur, which silently changes results. ``author`` is never read (methods
# do not use it, and it is a personnel id).
CATEGORY_COLS = {"entry_type", "position", "source_file", "log_name", "shift"}
SKIP_COLS = {"author"}


def load_records(run_dir: str) -> dict:
    """
    The ingested records, per record type, from the ingest report's outputs.

    Sources of the same type are concatenated. ``SKIP_COLS`` are not read, and ``CATEGORY_COLS`` are
    read as categories.

    Args:
        run_dir: str, the run folder (``ingest/ingest_report.json`` and the parquet files it names)

    Returns:
        records: dict, record type to a pd.DataFrame of its records
    """
    import pyarrow.parquet as pq
    rep = json.load(open(os.path.join(run_dir, "ingest", "ingest_report.json"), encoding="utf-8"))
    parts: dict = {}
    for s in rep["sources"]:
        if "output" in s:
            path = os.path.join(run_dir, "ingest", s["output"])
            cols = [c for c in pq.ParquetFile(path).schema_arrow.names if c not in SKIP_COLS]
            parts.setdefault(s["type"], []).append(pd.read_parquet(path, columns=cols))
    # a plant can have several sources of one type (an equipment list plus model-only nodes; two
    # topology files): they are concatenated, never one replacing another
    out = {}
    for t, frames in parts.items():
        df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        for c in CATEGORY_COLS & set(df.columns):
            df[c] = df[c].astype("category")
        out[t] = df
    return out


def analyze(run_dir: str, profile_path: str, stores: bool = False, only: List[str] | None = None,
            run_id: str | None = None, stop_at=None) -> Context:
    """
    Load the records and profile, then run every method in order (``run_methods``).

    Without stores, each method's findings are also written to ``<run_dir>/analysis/<code>.json``.

    Args:
        run_dir: str, the run folder
        profile_path: str or None, the plant profile file; None for the default profile
        stores: bool, optional, True to write through the protocol (``make_platform``)
        only: list, optional, the method codes to run; all when not given
        run_id: str, optional, the run id; ``analyze-<date>-<time>`` when not given
        stop_at: callable, optional, ``stop_at(method, findings)`` returning True to stop after a
            method marked for review

    Returns:
        ctx: Context, the run, with its findings and in-memory data
    """
    run_id = run_id or time.strftime("analyze-%Y%m%d-%H%M%S")
    profile = load_profile(profile_path)
    platform = None
    if stores:
        from .load import make_platform
        platform = make_platform(run_dir, run_id)
    ctx = Context(run_dir=run_dir, run_id=run_id, profile=profile, records=load_records(run_dir), platform=platform)
    run_methods(ALL, ctx, only=only, stop_at=stop_at)
    if platform is None:
        out = os.path.join(run_dir, "analysis")
        os.makedirs(out, exist_ok=True)
        for code, f in ctx.findings.items():
            with open(os.path.join(out, f"{code}.json"), "w", encoding="utf-8") as fh:
                json.dump(f, fh, indent=2, default=str)
    return ctx


def main(argv: List[str]) -> int:
    """
    Command line: ``<run_dir> <profile.yaml> [--stores] [--only A3,A4]``.

    Args:
        argv: list, the command-line arguments

    Returns:
        code: int, 0
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("profile")
    ap.add_argument("--stores", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    analyze(a.run_dir, a.profile, stores=a.stores, only=a.only.split(",") if a.only else None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
