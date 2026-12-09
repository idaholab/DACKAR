"""Method runner (phase 4): run the analysis methods in order, each only when its needs are met.

A method (``methods/``) declares (rule §2f-4, cross_project_analysis.md):
- ``needs``: what must be present: record types (``"type:operator_log"``), record fields
  (``"field:date"``), profile keys (``"profile:patterns.problem"``) and other methods' outputs
  (``"method:A3"``);
- ``produces``: the names of its findings (``ctx.findings[...]``);
- ``producer``: method name and version, written on every graph write it makes (the envelope).

The runner checks each method's needs, runs it or skips it with the reason, saves a counts-only
findings file per method (``save_artifact``) and writes ``run_log.json``. Review points (rule §2f-3)
are methods whose ``review`` flag is set: after each, ``stop_at(method, findings)`` decides whether the
run stops there (``run.py`` stops until a person approves; a rerun resumes).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .profile import Profile


@dataclass
class Context:
    """What methods share within one run."""
    run_dir: str
    run_id: str
    profile: Profile
    records: Dict[str, pd.DataFrame]                 # contract type -> canonical records (ingest output)
    platform: Any = None                             # protocol.Platform, or None for analysis-only runs
    findings: Dict[str, Any] = field(default_factory=dict)
    data: Dict[str, Any] = field(default_factory=dict)   # large per-record outputs, kept in memory

    def frame(self, type_: str) -> pd.DataFrame:
        return self.records[type_]


@dataclass
class Method:
    code: str
    name: str
    producer: str
    needs: List[str]
    produces: List[str]
    run: Callable[[Context], Dict[str, Any]]
    review: bool = False


def missing_needs(m: Method, ctx: Context, done: set) -> List[str]:
    out = []
    for need in m.needs:
        kind, _, what = need.partition(":")
        if kind == "type" and what not in ctx.records:
            out.append(f"no {what} records")
        elif kind == "field":
            t, _, f = what.rpartition(".")
            frames = [ctx.records[t]] if t else list(ctx.records.values())
            if not any(f in df.columns and df[f].notna().any() for df in frames):
                out.append(f"no '{f}' values")
        elif kind == "profile" and ctx.profile.get_path(what) is None:
            out.append(f"profile has no {what}")
        elif kind == "method" and what not in done:
            out.append(f"needs {what}, which did not run")
        elif kind == "graph" and ctx.platform is None:
            out.append("no stores (analysis-only run)")
    return out


def run_methods(methods: List[Method], ctx: Context, only: Optional[List[str]] = None,
                stop_at: Optional[Callable[[Method, Dict[str, Any]], bool]] = None) -> Dict[str, Any]:
    log = {"run_id": ctx.run_id, "methods": []}
    done: set = set()
    for m in methods:
        if only and m.code not in only:
            continue
        miss = missing_needs(m, ctx, done)
        entry: Dict[str, Any] = {"code": m.code, "name": m.name, "producer": m.producer}
        if miss:
            entry.update(status="skipped", reason="; ".join(miss))
            log["methods"].append(entry)
            print(f"  {m.code:4} {m.name:28} SKIPPED: {entry['reason']}", flush=True)
            continue
        t0 = time.time()
        out = m.run(ctx) or {}
        done.add(m.code)
        ctx.findings[m.code] = out
        entry.update(status="ran", seconds=round(time.time() - t0, 1),
                     summary={k: v for k, v in out.items() if isinstance(v, (int, float, str))})
        log["methods"].append(entry)
        if ctx.platform is not None:
            ctx.platform.save_artifact(f"findings/{m.code}_{m.producer}.json", out)
        print(f"  {m.code:4} {m.name:28} ran in {entry['seconds']}s  {entry['summary']}", flush=True)
        if m.review and stop_at is not None and stop_at(m, out):
            entry["review_point"] = True
            break
    path = os.path.join(ctx.run_dir, "run_log.json")
    with open(path, "w") as fh:
        json.dump(log, fh, indent=2, default=str)
    return log
