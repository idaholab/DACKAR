"""Load ingested records into the platform's stores through the protocol (phase 3).

Reads the ingest output (``<run>/ingest/*.parquet``) and calls ``persist_many``: one graph node per
record (no text) and one content entry per distinct text, embedded with the local Ollama model.

``--content-scope`` limits which records' texts are embedded and stored now. Phase 3 uses
``problem`` (the eSOMS problem entries: about 28,000 distinct texts, minutes); ``all`` embeds every
distinct text (390,000 for eSOMS, about 45 minutes). Graph nodes are written for every record either
way. The scope only defers embedding; a later run with a wider scope adds the rest, and texts
already in Chroma are never embedded twice.

Stores:
- graph: Neo4j when ``NEO4J_URI`` is set (``NEO4J_USER``, ``NEO4J_PASSWORD``, ``NEO4J_DATABASE``),
  else the in-memory stand-in (nothing persists; a dry run of the gate and the journal);
- content: Chroma in ``<run>/chroma``.

Run:  python -m dackar.knowledge_platform.pipeline.load <run_dir> [--content-scope problem|all|none]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from ..protocol import Platform, ingest_envelope
from ..protocol.stores import ChromaContent, InMemoryContent, InMemoryGraph, Neo4jGraph

from .nodes import LABEL_FOR_TYPE, TEXT_TYPES, node_rows, structural_edges
EMBED_MODEL = "nomic-embed-text"


def ollama_embedder(model: str = EMBED_MODEL, url: str = "http://localhost:11434/api/embed",
                    batch: int = 128, retries: int = 3, pause: float = 5.0) -> Callable[[List[str]], np.ndarray]:
    """Embed through the local Ollama server, resilient as in the eSOMS recurrence notebook (rc08):
    retry a failed batch with a growing pause; if it still fails, embed one text at a time; a text
    that cannot be embedded gets a zero vector (cosine 0 with everything, so it matches nothing).
    ``embed.failed`` counts those texts."""
    import urllib.error

    def _post(chunk):
        req = urllib.request.Request(url, data=json.dumps({"model": model, "input": chunk, "truncate": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]

    def _batch(chunk):
        for attempt in range(retries):
            try:
                return _post(chunk)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(pause * (attempt + 1))
        out = []
        for t in chunk:
            try:
                out.extend(_post([t]))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                out.append(None)
                embed.failed += 1
        return out

    def embed(texts: List[str]) -> np.ndarray:
        out = []
        for s in range(0, len(texts), batch):
            out.extend(_batch(texts[s:s + batch]))
        dim = next((len(v) for v in out if v is not None), 768)
        v = np.asarray([np.zeros(dim) if x is None else x for x in out], dtype="float32")
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)

    embed.failed = 0
    return embed


def problem_mask(df: pd.DataFrame, profile) -> pd.Series:
    """Records whose (site, text) the profile's problem filter keeps (method A3), for the
    ``problem`` content scope. Uses the method itself, not a notebook."""
    from .methods.core import _a3
    from .runner import Context
    ctx = Context(run_dir="", run_id="scope", profile=profile, records={"operator_log": df})
    _a3(ctx)
    keep = set(zip(ctx.data["problem_units"]["site"], ctx.data["problem_units"]["text"]))
    return pd.Series([(s, t) in keep for s, t in zip(df["site"], df["text"])], index=df.index)


def make_platform(run_dir: str, run_id: str, embed: Optional[Callable] = None,
                  embed_model: str = EMBED_MODEL) -> Platform:
    if os.environ.get("NEO4J_URI"):
        graph = Neo4jGraph(os.environ["NEO4J_URI"], os.environ.get("NEO4J_USER", "neo4j"),
                           os.environ.get("NEO4J_PASSWORD", ""), os.environ.get("NEO4J_DATABASE"))
    else:
        graph = InMemoryGraph()
    content = ChromaContent(os.path.join(run_dir, "chroma"), "platform_text", embed_model=embed_model)
    plat = Platform(graph, content, run_dir, run_id=run_id, embed=embed)
    if isinstance(graph, Neo4jGraph):
        graph.pk = plat.pk
        graph.apply_constraints(plat.schema)
    return plat


STREAM_ROWS = 50_000          # a source larger than this is read and persisted in pieces of this size


def _chunks(t: str, by_type: dict, paths: dict):
    """Records of one type, whole when small, else in pieces (each file read by row groups)."""
    if t in by_type:
        yield pd.concat(by_type[t], ignore_index=True)
        return
    import pyarrow.parquet as pq
    for path in paths[t]:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(batch_size=STREAM_ROWS):
            yield batch.to_pandas()


def load(run_dir: str, content_scope: Optional[str] = None, run_id: Optional[str] = None,
         profile_path: Optional[str] = None) -> dict:
    """Persist every ingested source: nodes (one per canonical concept), then structural relations,
    then text into Chroma (``content_scope``: ``all``, ``problem`` or ``none``; default from the profile's
    ``embeddings.scope``)."""
    from .profile import load_profile
    from ..protocol import Envelope
    run_id = run_id or time.strftime("load-%Y%m%d-%H%M%S")
    profile = load_profile(profile_path)
    scope = content_scope or profile.get_path("embeddings.scope", "problem")
    codes = profile.get("codes") or {}
    rep = json.load(open(os.path.join(run_dir, "ingest", "ingest_report.json")))
    embed = ollama_embedder(profile.get_path("embeddings.model", EMBED_MODEL))
    plat = make_platform(run_dir, run_id, embed=embed, embed_model=profile.get_path("embeddings.model", EMBED_MODEL))
    pending = plat.replay()                               # finish anything an earlier run left open
    out = {"run_id": run_id, "graph": type(plat.graph).__name__, "replayed": pending, "scope": scope, "sources": []}
    by_type: dict = {}
    paths: dict = {}
    for src in rep["sources"]:
        if "skipped" in src:
            out["sources"].append({"type": src.get("type"), "skipped": src["skipped"]})
            continue
        path = os.path.join(run_dir, "ingest", src["output"])
        paths.setdefault(src["type"], []).append(path)
        if src["rows"] <= STREAM_ROWS:                     # small sources are read whole; large ones stream
            by_type.setdefault(src["type"], []).append(pd.read_parquet(path))
    # 1. nodes, structural types first so text records can link to them later
    order = [t for t in ("system", "equipment_master", "monitored_variable", "sensor_anomaly") if t in paths] + \
            [t for t in paths if t in TEXT_TYPES]
    for t in order:
        label = LABEL_FOR_TYPE[t]
        t0 = time.time()
        res = {"nodes": 0, "content": 0, "embedded_now": 0, "batches": 0}
        stats: dict = {}
        for df in _chunks(t, by_type, paths):
            rows, st = node_rows(t, df, codes)
            # a record missing a field its node type requires (for example a log entry with no date)
            # stays in the ingest records but is not written to the graph; it is counted, never guessed
            req = [f for f in plat.required_fields(label) if f in rows.columns]
            bad = rows[req].isna().any(axis=1) if req else pd.Series(False, index=rows.index)
            if bad.any():
                st["set_aside_missing_required"] = int(bad.sum())
                rows = rows[~bad]
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
            if "text" in rows:
                if scope == "none":
                    rows = rows.drop(columns=["text"])
                elif scope == "problem" and t == "operator_log":
                    rows = rows.assign(text=rows["text"].where(problem_mask(df, profile)))
            fields = [c for c in rows.columns if c not in ("text", "has_text")]
            r = plat.persist_many(label, rows, ingest_envelope(run_id), node_fields=fields, progress=True)
            for k in res:
                res[k] += r[k]
            del rows, df
        res.update({"type": t, "label": label, "seconds": round(time.time() - t0, 1), **stats})
        out["sources"].append(res)
        print(f"  {t:18} -> {label:19} {res['nodes']:>9,} nodes, {res['content']:>8,} texts, "
              f"{res['embedded_now']:>8,} embedded now ({res['seconds']}s)", flush=True)
    # 2. structural relations stated by the records
    env = Envelope("ingest-v1", run_id, "deterministic", "source_record")
    out["relations"] = []
    for rel, fl, tl, pairs in structural_edges(by_type, codes):
        if not pairs:
            continue
        r = plat.assert_relations(rel, fl, tl, pairs, env)
        out["relations"].append({"relation": rel, "from": fl, "to": tl, **r})
        print(f"  relation {rel:26} {fl} -> {tl}: {r['edges']:,} edges", flush=True)
    out["graph_nodes"] = plat.graph.count()
    out["content_entries"] = plat.content.count()
    out["journal"] = plat.journal.stats()
    out["texts_not_embedded"] = embed.failed             # zero vectors; re-embed them later
    plat.save_artifact("load_report.json", out)
    return out


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--content-scope", choices=["problem", "all", "none"], default=None)
    a = ap.parse_args(argv)
    print(json.dumps(load(a.run_dir, a.content_scope, profile_path=a.profile), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
