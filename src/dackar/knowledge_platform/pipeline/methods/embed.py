"""A8 embeddings: put the operator-log texts into Chroma through the protocol.

Re-persists the log entries with their text (``persist_many``), so content goes through the one
write path and the journal; graph nodes are upserted again unchanged. Texts already in Chroma are
never embedded twice (the protocol checks by text hash), so widening the scope only embeds the new
ones. Scope (``embeddings.scope`` in the profile): ``problem`` (A3's entries) or ``all``.
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from ..runner import Context, Method
from .core import LOG


def _a8(ctx: Context) -> Dict[str, Any]:
    """
    A8: embed the operator-log texts into the content store (Chroma) through the protocol.

    Re-persists the log entries with ``persist_many`` and an ingest envelope (producer
    ``ingest-v1``, the same as the load), so their texts reach the content store through the one
    write path and the journal; the graph nodes are upserted again unchanged. With scope
    ``problem``, only the texts of A3's problem entries (``ctx.data["problem_units"]``) are kept;
    the other entries are persisted without text. Entries missing a field the graph requires for
    ``log_entry`` are set aside, as the load does. The node fields are every column except
    ``text``, ``author`` and the ``attr.`` columns. Sets ``ctx.platform.embed`` to an Ollama
    embedder. Puts nothing in ``ctx.data``.

    Profile keys read: ``embeddings.scope`` (default ``problem``) and ``embeddings.model``
    (default ``nomic-embed-text``).

    Args:
        ctx: Context, the run context; needs ``ctx.platform`` (the stores)

    Returns:
        findings: dict, ``scope``, ``content_before`` and ``content_after`` (content store counts),
            ``embedded_now`` (texts embedded in this run), ``texts_not_embedded`` (texts the
            embedder failed on) and ``set_aside_missing_required`` (entries set aside)
    """
    from ...protocol import Envelope
    from ..load import ollama_embedder
    scope = ctx.profile.get_path("embeddings.scope", "problem")
    df = ctx.frame(LOG)
    if scope == "problem":
        keep = set(zip(ctx.data["problem_units"]["site"], ctx.data["problem_units"]["text"]))
        df = df.assign(text=df["text"].where([(s, t) in keep for s, t in zip(df["site"], df["text"])]))
    before = ctx.platform.content.count()
    embed = ollama_embedder(ctx.profile.get_path("embeddings.model", "nomic-embed-text"))
    ctx.platform.embed = embed
    node_fields = [c for c in df.columns if c not in ("text", "author") and not c.startswith("attr.")]
    # records the load set aside (missing a field the graph requires) are set aside here too
    req = [f for f in ctx.platform.required_fields("log_entry") if f in df.columns]
    bad = df[req].isna().any(axis=1) if req else pd.Series(False, index=df.index)
    df = df[~bad]
    env = Envelope("ingest-v1", ctx.run_id, "deterministic", "source_record")   # same producer as the load
    res = ctx.platform.persist_many("log_entry", df, env, node_fields=node_fields, progress=True)
    return {"scope": scope, "content_before": before, "content_after": ctx.platform.content.count(),
            "embedded_now": res["embedded_now"], "texts_not_embedded": embed.failed,
            "set_aside_missing_required": int(bad.sum())}


A8_embeddings = Method("A8", "embeddings", "embed-nomic-v1",
                       ["type:operator_log", "graph:stores", "profile:embeddings.model"], ["vectors"], _a8)
