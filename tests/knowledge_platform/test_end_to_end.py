"""End to end on a small synthetic plant: ingest, then every method, with no plant data and no code
outside the repository. The embedding model and the language model are replaced by stand-ins; NER
runs on DACKAR's own keyword library (skipped when the spaCy model is not installed)."""
import importlib.util

import numpy as np
import pandas as pd
import pytest
import yaml

from dackar.knowledge_platform.pipeline import ingest as I
from dackar.knowledge_platform.pipeline.analyze import analyze

needs_spacy_model = pytest.mark.skipif(importlib.util.find_spec("en_core_web_lg") is None,
                                       reason="spaCy model en_core_web_lg not installed")


def _vectors(texts, model, mask_tags, cache_dir, **k):
    vocab = sorted({w for t in texts for w in t.split()})
    V = np.array([[t.split().count(w) for w in vocab] for t in texts], dtype="float32")
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def _synthetic_plant(tmp_path, monkeypatch):
    """A small plant (manifest.yaml and profile.yaml in ``tmp_path``) with model stand-ins."""
    from dackar.knowledge_platform.nlp import causal
    from dackar.knowledge_platform.pipeline.methods import grouping
    monkeypatch.setattr(grouping, "vectors", _vectors)
    monkeypatch.setattr(causal, "build_llm", lambda model=None: None)
    days = pd.date_range("2020-01-01", periods=24, freq="15D")
    rows = []
    for i, d in enumerate(days):            # two problems that recur every month, plus routine lines
        rows.append({"when": d, "site": "A", "txt": "PUMP P-101 TRIPPED ON HIGH VIBRATION WO 123456" if i % 2
                     else "FAN F-2 LEAK FOUND DUE TO WORN SEAL", "n": i})
        rows.append({"when": d, "site": "A", "txt": f"ROUTINE ROUND {i} COMPLETED", "n": i})
    pd.DataFrame(rows).to_parquet(tmp_path / "log.parquet")
    manifest = {"plant": "synth", "contract_version": "0.1", "data_root": str(tmp_path), "sources": [
        {"file": "log.parquet", "type": "operator_log", "source_type": "synth", "attributes": ["n"],
         "columns": {"date": "when", "site": "site", "text": "txt"},
         "identity": {"rule": "content_hash", "hash_fields": ["all"], "tiebreak": "row_order"}}]}
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    prof = {"plant": "synth", "recurrence": {"embed_model": "x", "similarity": 0.9, "min_gap_days": 7, "top_k": 5},
            "threads": {"patterns": {"date": {"pattern": r"\b\d{4}-\d{2}-\d{2}\b"}, "time": {"pattern": r"\b\d{1,2}:\d{2}\b"},
                                     "wo": {"pattern": r"\bWO\s*(\d{6,12})\b"}, "event": {"pattern": r"\bTRIPPED\b"},
                                     "not_event": {"pattern": r"\bTRIP TEST\b"}, "planned": {"pattern": r"\bPLANNED\b"},
                                     "tag": {"pattern": r"\b[A-Z]-\d+\b"}, "noun": {"pattern": r"\bPUMP\b"}}}}
    (tmp_path / "profile.yaml").write_text(yaml.safe_dump(prof))
    return prof


@needs_spacy_model
def test_every_method_runs_on_a_synthetic_plant(tmp_path, monkeypatch):
    _synthetic_plant(tmp_path, monkeypatch)
    I.ingest(str(tmp_path / "manifest.yaml"), str(tmp_path / "run"), env={})
    ctx = analyze(str(tmp_path / "run"), str(tmp_path / "profile.yaml"))
    F = ctx.findings
    assert {"A1", "A3", "A4", "A5", "A6", "A7", "A9", "A10", "A11", "A12"} <= set(F)
    assert F["A3"]["kept"] == 2 and F["A7"]["threads"] == 1 and F["A4"]["entities"] > 0
    # the two problem texts recur every month, but each is one distinct text: no link, no issue
    assert F["A9"]["issues"] == 0 and F["A10"]["chosen"] == 0 and F["A11"]["read"] == 0
    log = {m["code"]: m for m in __import__("json").load(open(tmp_path / "run" / "run_log.json"))["methods"]}
    assert log["A13"]["status"] == "skipped" and "no sensor_anomaly records" in log["A13"]["reason"]
    assert log["A1b"]["status"] == "skipped"


@needs_spacy_model
@pytest.mark.usefixtures("chromadb_required")
def test_one_command_stops_at_each_review_point_and_resumes(tmp_path, monkeypatch, capsys):
    from dackar.knowledge_platform.pipeline.run import STOPPED, run_plant
    prof = _synthetic_plant(tmp_path, monkeypatch)
    plant, run = str(tmp_path), tmp_path / "run"
    assert run_plant(plant, env={}) == STOPPED                    # first stop: the ingest report
    assert (run / "review" / "ingest.json").exists()
    with pytest.raises(SystemExit):                               # only the point it waits at can be approved
        run_plant(plant, approve="A1", env={})
    points = ["ingest"]
    while True:
        code = run_plant(plant, approve=points[-1], env={})
        if code == 0:
            break
        assert code == STOPPED
        points.append(__import__("json").load(open(run / "state.json"))["pending"]["point"])
    assert points == ["ingest", "A1", "A3", "A4", "A5", "A9", "A10"]
    assert (run / "artifacts" / "dashboard.html").exists()
    capsys.readouterr()
    assert run_plant(plant, env={}) == 0                           # all approved, nothing changed: no stop
    assert "ingest: unchanged, skipped" in capsys.readouterr().out
    # a profile edit that changes what the filter keeps (a longer minimum text) stops the run at A3 again
    prof["text"] = {"min_chars": 40}
    (tmp_path / "profile.yaml").write_text(yaml.safe_dump(prof))
    assert run_plant(plant, env={}) == STOPPED
    assert __import__("json").load(open(run / "state.json"))["pending"]["point"] == "A3"
