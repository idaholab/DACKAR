"""Run one plant end to end: check, ingest, load, analyze, present, stopping at each review point.

A plant folder holds ``manifest.yaml``, ``profile.yaml`` (optional; the default profile otherwise) and
the git-ignored ``run/`` folder. One command runs the five steps in order:

1. **check** the manifest against the contract (stops on any failed source);
2. **ingest** the files into canonical records; skipped when the manifest, the contract and the files
   (path, size, time) are unchanged since the last ingest;
3. **load** the records into Neo4j and Chroma; only when ``NEO4J_URI`` is set (else the analysis runs
   without stores); skipped when the ingest and the profile settings load reads are unchanged;
4. **analyze**: every method in order (``runner.py``);
5. **present**: the dashboard, built from this run's findings, in ``run/artifacts/dashboard.html``.

**Review points** (rule §2f-3): after the ingest report, and after each method marked for review
(A1, A3, A4, A5, A9, A10). At each, the command prints what to review and stops. The person adjusts
the profile if needed, then runs the command again with ``--approve <point>`` (``ingest``, ``A1``,
...). The output under review is written to ``run/review/<point>.json``. An approval covers that output: it is kept in ``run/state.json`` as a fingerprint
of that output, so a later change (a profile edit, new data) stops the run there again.

Resuming: ingest and load are skipped when unchanged. The analysis always reruns from its first
method, since methods pass large tables to each other in memory; its expensive parts (NER,
embeddings, cause extraction, name drafts) are cached in ``run/cache`` and are not redone.
Delete ``run/state.json`` to forget every approval and redo every step.

Run:  python -m dackar.knowledge_platform.pipeline.run <plant_dir> [--approve POINT]
Exit: 0 when the page is built, 3 when stopped at a review point, 1 when the manifest check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .contract import CONTRACT_PATH, _source_files, check_manifest, load_manifest, report as check_report
from .profile import load_profile

STOPPED = 3
# keys that change from one run to the next with the same inputs: write counts, cache hits, timings
VOLATILE = {"generated", "seconds", "graph", "from_cache", "llm_used", "review_file"}
# profile sections the load reads (node codes, which texts are embedded and with what model)
LOAD_KEYS = ("codes", "embeddings", "problem_filter", "patterns", "text")


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def fingerprint(x: Any) -> str:
    return hashlib.sha1(json.dumps(_strip(x), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_stats(manifest: Dict[str, Any], env: Dict[str, str]) -> List[Any]:
    out = []
    for src in manifest.get("sources", []):
        for f in _source_files(src, manifest, env):
            st = os.stat(f) if os.path.exists(f) else None
            out.append([f, st.st_size if st else None, int(st.st_mtime) if st else None])
    return out


class Plant:
    def __init__(self, plant_dir: str):
        self.dir = plant_dir
        self.manifest = os.path.join(plant_dir, "manifest.yaml")
        prof = os.path.join(plant_dir, "profile.yaml")
        self.profile = prof if os.path.exists(prof) else None
        self.run_dir = os.path.join(plant_dir, "run")
        self.state_path = os.path.join(self.run_dir, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        self.state.setdefault("steps", {})
        self.state.setdefault("approved", {})

    def save(self) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with open(self.state_path, "w") as fh:
            json.dump(self.state, fh, indent=2)

    def approve(self, point: str) -> None:
        """Approve what the person was last shown at ``point``."""
        pending = self.state.get("pending") or {}
        if pending.get("point") != point:
            raise SystemExit(f"nothing to approve at '{point}': the run is waiting at "
                             f"'{pending.get('point', 'no review point')}'")
        self.state["approved"][point] = self.state.pop("pending")["fingerprint"]
        self.save()
        print(f"approved: {point}")

    def review(self, point: str, output: Any, what: str) -> bool:
        """True when ``point`` is approved at this output; else record it as pending and say what to review."""
        fp = fingerprint(output)
        if self.state["approved"].get(point) == fp:
            return True
        changed = point in self.state["approved"]
        self.state["pending"] = {"point": point, "fingerprint": fp}
        self.save()
        path = os.path.join(self.run_dir, "review", f"{point}.json")      # what the person approves
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(output, fh, indent=2, default=str)
        print(f"\nREVIEW POINT {point}" + (" (its output changed since it was approved)" if changed else ""))
        print(what)
        print(f"  in full: {path}")
        print(f"When it looks right (after any profile edit, rerun first to see the new output), run:\n"
              f"  python -m dackar.knowledge_platform.pipeline.run {self.dir} --approve {point}")
        return False


def _review_text(out: Dict[str, Any]) -> str:
    counts = {k: v for k, v in out.items() if isinstance(v, (int, float, str)) and k not in VOLATILE}
    extra = f"\n  review file: {out['review_file']}" if out.get("review_file") else ""
    return f"  {counts}{extra}"


def run_plant(plant_dir: str, approve: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> int:
    from . import ingest as I
    from .analyze import analyze
    from .present import present
    env = dict(os.environ) if env is None else env
    pl = Plant(plant_dir)
    if approve:
        pl.approve(approve)
    # 1. check
    manifest = load_manifest(pl.manifest)
    checks = check_manifest(manifest, env=env)
    print(check_report(checks))
    if not all(c.ok for c in checks):
        return 1
    # 2. ingest
    fp = fingerprint([open(pl.manifest).read(), open(CONTRACT_PATH).read(), _file_stats(manifest, env)])
    report_path = os.path.join(pl.run_dir, "ingest", "ingest_report.json")
    if pl.state["steps"].get("ingest") == fp and os.path.exists(report_path):
        print("ingest: unchanged, skipped")
        rep = json.load(open(report_path))
    else:
        rep = I.ingest(pl.manifest, pl.run_dir, env=env)
        print(I.summary(rep))
        pl.state["steps"]["ingest"] = fp
        pl.save()
    if not pl.review("ingest", rep, "  the ingest report above"):
        return STOPPED
    # 3. load
    stores = bool(env.get("NEO4J_URI"))
    if stores:
        from .load import load
        prof = load_profile(pl.profile)
        lfp = fingerprint([fp, {k: prof.get(k) for k in LOAD_KEYS}, env.get("NEO4J_URI"), env.get("NEO4J_DATABASE")])
        if pl.state["steps"].get("load") == lfp:
            print("load: unchanged, skipped")
        else:
            out = load(pl.run_dir, profile_path=pl.profile)
            print(f"load: {out['graph_nodes']} graph nodes, {out['content_entries']:,} texts")
            pl.state["steps"]["load"] = lfp
            pl.save()
    else:
        print("load: skipped, NEO4J_URI is not set (the analysis runs without stores)")
    # 4. analyze, stopping at the first review point not yet approved at its current output
    stopped: List[str] = []

    def stop_at(m, out):
        if pl.review(m.code, out, _review_text(out)):
            return False
        stopped.append(m.code)
        return True
    ctx = analyze(pl.run_dir, pl.profile, stores=stores, stop_at=stop_at)
    if stopped:
        return STOPPED
    # 5. present
    res = present(pl.run_dir, pl.profile, findings=ctx.findings)
    print(f"page: {res['out']} ({res['bytes']:,} bytes); panels skipped: "
          f"{[p['panel'] for p in res['panels_skipped']] or 'none'}")
    if res["samples_missing_text"]:
        print(f"  {res['samples_missing_text']} sample entries have no text: not in the content store (run/chroma)")
    pl.state.pop("pending", None)
    pl.save()
    return 0


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plant_dir")
    ap.add_argument("--approve", default=None, metavar="POINT",
                    help="approve the review point the run is waiting at (ingest, A1, A3, ...)")
    a = ap.parse_args(argv)
    return run_plant(a.plant_dir, a.approve)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
