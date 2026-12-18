"""Method runner (phase 4): run the analysis methods in order, each only when its needs are met.

A method (``methods/``) declares what it needs, and is skipped with the reason when that is
missing:

- ``needs``: what must be present: record types (``"type:operator_log"``), record fields
  (``"field:date"``), profile keys (``"profile:patterns.problem"``) and other methods' outputs
  (``"method:A3"``);
- ``produces``: the names of its findings (``ctx.findings[...]``);
- ``producer``: method name and version, written on every graph write it makes (the envelope).

The runner checks each method's needs, runs it or skips it with the reason, saves a counts-only
findings file per method (``save_artifact``) and writes ``run_log.json``. Review points are methods
whose ``review`` flag is set: after each, ``stop_at(method, findings)`` decides whether the run stops
there (``run.py`` stops and writes what is under review; a rerun resumes once a person approves it).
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
    """
    What methods share within one run.

    Args:
        run_dir: str, the run folder
        run_id: str, the run, written on every derived value
        profile: Profile, the plant profile
        records: dict, contract record type to its canonical records (the ingest output)
        platform: Platform, optional, the stores behind the protocol; None for analysis-only runs
        findings: dict, optional, method code to its findings (counts, saved per method)
        data: dict, optional, large per-record outputs that methods pass on in memory
    """
    run_dir: str
    run_id: str
    profile: Profile
    records: Dict[str, pd.DataFrame]                 # contract type -> canonical records (ingest output)
    platform: Any = None                             # protocol.Platform, or None for analysis-only runs
    findings: Dict[str, Any] = field(default_factory=dict)
    data: Dict[str, Any] = field(default_factory=dict)   # large per-record outputs, kept in memory

    def frame(self, type_: str) -> pd.DataFrame:
        """
        The canonical records of one type.

        Args:
            type_: str, the contract record type (for example ``operator_log``)

        Returns:
            records: pd.DataFrame, the records of that type (a KeyError when there are none)
        """
        return self.records[type_]


@dataclass
class Method:
    """
    One analysis method, as the runner sees it.

    Args:
        code: str, its code (``A1``, ``A3``, ...), the key of its findings
        name: str, a short name, for the run log
        producer: str, its name and version, written on every graph write it makes (the envelope)
        needs: list, what must be present (``type:``, ``field:``, ``profile:``, ``method:`` or
            ``graph:`` entries)
        produces: list, the names of its findings
        run: callable, ``run(ctx)`` returning its findings dict (or None, read as empty)
        review: bool, optional, True when the run may stop for review after it
    """
    code: str
    name: str
    producer: str
    needs: List[str]
    produces: List[str]
    run: Callable[[Context], Dict[str, Any]]
    review: bool = False


def missing_needs(m: Method, ctx: Context, done: set) -> List[str]:
    """
    The needs of a method that are not met, each as a reason to skip it.

    ``type:<t>`` needs records of type ``t``; ``field:<t>.<f>`` (or ``field:<f>`` for any type)
    needs at least one value in column ``f``; ``profile:<path>`` needs the profile key;
    ``method:<code>`` needs that method to have run; ``graph:...`` needs the stores.

    Args:
        m: Method, the method
        ctx: Context, the run
        done: set, the codes of the methods that ran so far

    Returns:
        missing: list, one plain-words reason per unmet need, empty when the method can run
    """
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
    """
    Run the methods in order, each only when its needs are met, and write ``run_log.json``.

    Each method's findings go into ``ctx.findings`` and, with stores, into a findings file
    (``findings/<code>_<producer>.json``). After a method marked for review, the run stops when
    ``stop_at`` returns True.

    Args:
        methods: list, the methods, in run order
        ctx: Context, the run
        only: list, optional, the method codes to run; all when not given
        stop_at: callable, optional, ``stop_at(method, findings)`` returning True to stop after a
            method marked for review

    Returns:
        log: dict, ``run_id`` and ``methods`` (per method: ``code``, ``name``, ``producer``,
            ``status`` (``ran`` or ``skipped``) and its ``reason``, or ``seconds`` and ``summary``,
            and ``review_point`` when the run stopped there)
    """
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
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2, default=str)
    return log
