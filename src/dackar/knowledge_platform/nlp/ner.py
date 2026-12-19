"""DACKAR's rule-based named-entity recognition for the platform.

Builds the classic OPM entity ruler from DACKAR's keyword library (one ``entity_ruler`` carrying every
tag, lemma patterns, statistical ``ner`` removed), followed by DACKAR's ``normEntities`` and
``aliasResolver`` components and the ``conjecture_entity`` pipe for hedging. Failure-mode labels emit
their lemma, so inflected forms ("leaked", "leaking") collapse to one entity.

Text is lowercased before matching: the ruler's lemma patterns miss words written in capitals.

Results are cached per plant run (``<run>/cache/ner_<key>.parquet``), keyed by the exact texts, so a
rerun over the same entries reads the cache.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

REPO = Path(__file__).resolve().parents[4]
LIBRARY_XLSX = str(REPO / "data" / "tag_keywords_lists.xlsx")
MODEL = "en_core_web_lg"
LEMMATIZE_LABELS = {"fail_type_v", "fail_type_n", "deg_mech"}


def library_tag_keywords(xlsx: str = LIBRARY_XLSX) -> dict:
    """
    The keywords of each OPM tag in DACKAR's entity keyword library.

    Args:
        xlsx: str, optional, path of the keyword library workbook

    Returns:
        tag_keywords: dict, ``{OPM tag: [keyword, ...]}``
    """
    from dackar.utils.tagKeywordListReader import entityLibrary
    tagkw: dict = {}
    for p in entityLibrary(xlsx).patternCreator():
        tagkw.setdefault(p["label"], []).append(p["pattern"])
    return tagkw


def build_nlp(xlsx: str = LIBRARY_XLSX, model: str = MODEL, conjecture: bool = True):
    """
    The OPM ruler pipeline, plus DACKAR's hedging pipe when ``conjecture``.

    Loads the spaCy model, removes its statistical ``ner``, adds an ``entity_ruler`` with lemma
    patterns for every tag in the keyword library (after the lemmatizer, so the patterns work), then
    ``normEntities`` and ``aliasResolver``, and last ``conjecture_entity`` when asked.

    Args:
        xlsx: str, optional, path of the keyword library workbook
        model: str, optional, the spaCy model to load
        conjecture: bool, optional, whether to add the hedging pipe

    Returns:
        nlp: spacy.language.Language, the pipeline
    """
    import spacy
    from dackar.utils.nlp.nlp_utils import generatePatternList
    import dackar.pipelines.CustomPipelineComponents  # noqa: F401  registers normEntities, aliasResolver
    nlp = spacy.load(model)
    if "ner" in nlp.pipe_names:
        nlp.remove_pipe("ner")                     # rule-based OPM labels only
    patterns = []
    for tag, kws in library_tag_keywords(xlsx).items():
        patterns.extend(generatePatternList(kws, label=tag, id=tag, nlp=nlp, attr="LEMMA"))
    ruler = nlp.add_pipe("entity_ruler")           # after the lemmatizer, so LEMMA patterns work
    ruler.add_patterns(patterns)
    nlp.add_pipe("normEntities")
    nlp.add_pipe("aliasResolver")
    if conjecture:
        import dackar.pipelines.ConjectureEntity  # noqa: F401  registers conjecture_entity
        nlp.add_pipe("conjecture_entity")         # after the OPM ruler; does not overwrite its spans
    return nlp


def surface(span, label: str) -> str:
    """
    The emitted text of an entity: token lemmas for failure-mode labels, else the span text.

    Args:
        span: spacy.tokens.Span, the entity span
        label: str, the entity label; labels in ``LEMMATIZE_LABELS`` emit their lemmas

    Returns:
        text: str, the space-joined lemmas (when not empty), else the span text
    """
    if label in LEMMATIZE_LABELS:
        lemma = " ".join(t.lemma_ for t in span).strip()
        if lemma:
            return lemma
    return str(span)


def cache_key(texts: List[str]) -> str:
    """
    Cache key for a list of texts: the same texts in the same order give the same key.

    Args:
        texts: list, the texts

    Returns:
        key: str, the first 8 hex digits of the md5 of the newline-joined texts
    """
    return hashlib.md5("\n".join(texts).encode()).hexdigest()[:8]


def run_ner(texts: List[str], cache_dir: Optional[str] = None, batch_size: int = 256, nlp=None) -> pd.DataFrame:
    """
    Entities found in a list of texts, one row per entity.

    Texts are lowercased before matching. When ``cache_dir`` is given, the result is read from
    ``ner_<key>.parquet`` there if it exists, else computed and saved there.

    Args:
        texts: list, the texts
        cache_dir: str, optional, the run's cache folder; None means no cache
        batch_size: int, optional, texts per spaCy batch
        nlp: spacy.language.Language, optional, a pipeline to use; None builds one with ``build_nlp``

    Returns:
        entities: pd.DataFrame, columns ``doc`` (int, position of the text in ``texts``), ``entity``
            (str, lowercase, lemmas for failure-mode labels) and ``label`` (str, the OPM tag)
    """
    path = os.path.join(cache_dir, f"ner_{cache_key(texts)}.parquet") if cache_dir else None
    if path and os.path.exists(path):
        return pd.read_parquet(path)
    nlp = nlp or build_nlp()
    rows = []
    t0 = time.time()
    for i, doc in enumerate(nlp.pipe((t.lower() for t in texts), batch_size=batch_size)):
        for ent in doc.ents:
            rows.append((i, surface(ent, ent.label_).strip().lower(), ent.label_))
        if (i + 1) % 5000 == 0:
            print(f"  NER {i + 1:,}/{len(texts):,}  {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=["doc", "entity", "label"])
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        out.to_parquet(path)
    return out
