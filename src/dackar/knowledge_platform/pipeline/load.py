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

LABEL_FOR_TYPE = {"operator_log": "log_entry"}          # contract type -> graph label (others: phase 6)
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


def problem_mask(df: pd.DataFrame) -> pd.Series:
    """The eSOMS problem filter (recurrence notebook, cells rc01-rc05), applied to ingested records.

    Reuses the notebook's own code so the scope matches the 28,430 entries exactly; this becomes
    method A3 with its word lists in the plant profile (phase 4).
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "RCA", "diagrams", "esoms"))
    import build_esoms_dashboard as b
    rc = b._run("esoms_recurrence.ipynb", ["rc01", "rc03", "rc05"])
    keep = set(zip(rc["E"]["site"], rc["E"]["text"]))
    return pd.Series([(s, t) in keep for s, t in zip(df["site"], df["text"])], index=df.index)


def make_platform(run_dir: str, run_id: str, embed: Optional[Callable] = None) -> Platform:
    if os.environ.get("NEO4J_URI"):
        graph = Neo4jGraph(os.environ["NEO4J_URI"], os.environ.get("NEO4J_USER", "neo4j"),
                           os.environ.get("NEO4J_PASSWORD", ""), os.environ.get("NEO4J_DATABASE"))
    else:
        graph = InMemoryGraph()
    content = ChromaContent(os.path.join(run_dir, "chroma"), "platform_text", embed_model=EMBED_MODEL)
    plat = Platform(graph, content, run_dir, run_id=run_id, embed=embed)
    if isinstance(graph, Neo4jGraph):
        graph.pk = plat.pk
        graph.apply_constraints(plat.schema)
    return plat


def load(run_dir: str, content_scope: str = "problem", run_id: Optional[str] = None) -> dict:
    run_id = run_id or time.strftime("load-%Y%m%d-%H%M%S")
    rep = json.load(open(os.path.join(run_dir, "ingest", "ingest_report.json")))
    embed = ollama_embedder()
    plat = make_platform(run_dir, run_id, embed=embed)
    pending = plat.replay()                               # finish anything an earlier run left open
    out = {"run_id": run_id, "graph": type(plat.graph).__name__, "replayed": pending, "sources": []}
    for src in rep["sources"]:
        label = LABEL_FOR_TYPE.get(src.get("type"))
        if "skipped" in src or label is None:
            out["sources"].append({"type": src.get("type"), "skipped": "no graph label yet" if label is None else src["skipped"]})
            continue
        df = pd.read_parquet(os.path.join(run_dir, "ingest", src["output"]))
        t0 = time.time()
        node_fields = [c for c in df.columns if c not in ("text", "author") and not c.startswith("attr.")]
        if content_scope == "none":
            df = df.drop(columns=["text"])
        elif content_scope == "problem":
            m = problem_mask(df)
            df = df.assign(text=df["text"].where(m))     # text kept only for records in scope
        res = plat.persist_many(label, df, ingest_envelope(run_id), node_fields=node_fields, progress=True)
        res.update({"type": src["type"], "label": label, "seconds": round(time.time() - t0, 1)})
        out["sources"].append(res)
    out["graph_nodes"] = plat.graph.count()
    out["content_entries"] = plat.content.count()
    out["journal"] = plat.journal.stats()
    out["texts_not_embedded"] = embed.failed             # zero vectors; re-embed them later
    plat.save_artifact("load_report.json", out)
    return out


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--content-scope", choices=["problem", "all", "none"], default="problem")
    a = ap.parse_args(argv)
    print(json.dumps(load(a.run_dir, a.content_scope), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
