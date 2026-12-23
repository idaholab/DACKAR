"""
BM25 lexical similarity for outage activity descriptions.

Token overlap (Jaccard) treats every shared word alike, so two work orders that
share "pump" and "replace" look as similar as two that share "impeller" and
"packing".  BM25 weights each shared term by how rare it is in the history
(inverse document frequency), saturates repeated terms, and corrects for
description length.

Scale.  Raw BM25 is unbounded and depends on the query, so it cannot feed the
weighted similarity sum or the analog threshold directly.  The score is divided
by the query's **self-score** — the BM25 of the query against itself as if it
were a document of the history — and clamped to [0, 1]:

* an identical description scores 1.0;
* a description sharing only common words scores low;
* query words never seen in the history lower the score (nothing can match
  them), which is the right direction for an unfamiliar job.

Dividing by the best candidate's score instead would make the top candidate
score 1.0 however poor it is, silently defeating the similarity threshold and
the zero-analog rule — hence the self-score.

The corpus statistics (document frequencies, average length) come from the
historical index: :meth:`BM25Model.fit` is called by
:meth:`HistoricalActivityIndex.build` through the prescorer, and
:meth:`BM25Model.add` by ``upsert``.  One model is shared by the prescorer and
the full similarity engine (see ``build_analog_retriever`` in Stage D).

No third-party dependency: the formula is the standard Okapi BM25 with the
non-negative IDF ``log(1 + (N - df + 0.5) / (df + 0.5))`` used by Lucene.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Optional

from dackar.outage.outage_uncertainty.domain.activity import ActivityCase

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words that carry no job content.  Kept short on purpose: in work
# order text, words like "found", "during" or "per" are common enough that BM25's
# IDF already gives them little weight.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "the", "to", "was", "were", "with",
})


def tokenize(text: Optional[str], stopwords: Optional[frozenset] = None) -> list[str]:
    """Lower-case word tokens, without stop words, 1-character tokens, or any
    token containing a digit.

    Digit-bearing tokens are mostly identifiers and numbers (``001a``,
    ``02170`` from a CR reference, ``13`` from "TS 3.4.13"): they are not job
    vocabulary, the context scorer already compares components, and — because
    every query carries fresh ones — they would inflate the self-score and
    depress every normalized score.  The rule also drops ratings that are job
    vocabulary, such as "480V" or "4kV"; text similarity then relies on the
    words around them.

    Args:
        text: A description; None or empty gives no tokens.
        stopwords: Words to drop; defaults to a short list of function words.

    Returns:
        The tokens in order, with repeats.
    """
    if not text:
        return []
    stop = _STOPWORDS if stopwords is None else stopwords
    return [
        t for t in _TOKEN_RE.findall(text.lower())
        if len(t) > 1 and t not in stop and not any(c.isdigit() for c in t)
    ]


def _activity_text(activity: ActivityCase) -> str:
    return (
        getattr(activity, "cleaned_description", None)
        or getattr(activity, "raw_description", None)
        or ""
    )


class BM25Model:
    """Okapi BM25 over a growing corpus of activity descriptions.

    Args:
        k1: Term-frequency saturation (standard 1.2).
        b: Length normalization (standard 0.75).
        stopwords: Words :func:`tokenize` drops; default a short list of
            function words.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75,
                 stopwords: Optional[Iterable[str]] = None) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0; got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1]; got {b}")
        self.k1 = k1
        self.b = b
        self.stopwords = _STOPWORDS if stopwords is None else frozenset(
            w.lower() for w in stopwords)
        self._docs: dict[str, Counter] = {}
        self._lengths: dict[str, int] = {}
        self._df: Counter = Counter()
        self._total_length = 0
        # Corpus version and the last query's tokens and self-score: the
        # engine scores one query against many candidates in a row.
        self._version = 0
        self._query_cache: Optional[tuple] = None

    # ── Corpus ──────────────────────────────────────────────────────────────

    @property
    def n_docs(self) -> int:
        """Number of documents in the corpus."""
        return len(self._docs)

    @property
    def avg_length(self) -> float:
        """Mean document length in tokens (0 for an empty corpus)."""
        return self._total_length / self.n_docs if self.n_docs else 0.0

    def fit(self, documents: Iterable[tuple[str, str]]) -> "BM25Model":
        """Replace the corpus.

        Args:
            documents: ``(doc_id, text)`` pairs.

        Returns:
            The model, for chaining.
        """
        self._docs.clear()
        self._lengths.clear()
        self._df.clear()
        self._total_length = 0
        for doc_id, text in documents:
            self.add(doc_id, text)
        return self

    def add(self, doc_id: str, text: str) -> None:
        """Add one document, or replace the one with the same ``doc_id``.

        Args:
            doc_id: Document id.
            text: Its description.
        """
        if doc_id in self._docs:
            self._remove(doc_id)
        self._version += 1
        tokens = tokenize(text, self.stopwords)
        tf = Counter(tokens)
        self._docs[doc_id] = tf
        self._lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)
        self._df.update(tf.keys())

    def _remove(self, doc_id: str) -> None:
        self._version += 1
        tf = self._docs.pop(doc_id)
        self._total_length -= self._lengths.pop(doc_id)
        self._df.subtract(tf.keys())
        for term in tf:
            if self._df[term] <= 0:
                del self._df[term]

    # ── Scoring ─────────────────────────────────────────────────────────────

    def idf(self, term: str) -> float:
        """Non-negative inverse document frequency of ``term`` in the corpus.

        Args:
            term: A token.

        Returns:
            ``log(1 + (N - df + 0.5) / (df + 0.5))``; highest for a term no
            document contains.
        """
        n, df = self.n_docs, self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _query(self, query_text: str) -> tuple[set[str], float]:
        """The query's terms and self-score, cached for the current corpus."""
        cache = self._query_cache
        if cache is not None and cache[0] == query_text and cache[1] == self._version:
            return cache[2], cache[3]
        q_tokens = tokenize(query_text, self.stopwords)
        q_terms = set(q_tokens)
        self_score = (self._raw(q_terms, Counter(q_tokens), len(q_tokens))
                      if q_tokens else 0.0)
        self._query_cache = (query_text, self._version, q_terms, self_score)
        return q_terms, self_score

    def _raw(self, query_terms: set[str], tf: Counter, length: int) -> float:
        if not query_terms or not tf:
            return 0.0
        avg = self.avg_length or float(length) or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * length / avg)
        total = 0.0
        for term in query_terms:
            f = tf.get(term, 0)
            if f:
                total += self.idf(term) * f * (self.k1 + 1.0) / (f + norm)
        return total

    def similarity(self, query_text: str, doc_text: str,
                   doc_id: Optional[str] = None) -> float:
        """Self-normalized BM25 of ``doc_text`` for ``query_text``.

        Args:
            query_text: The query description.
            doc_text: The candidate's description, tokenized on the fly when
                ``doc_id`` is not in the corpus.
            doc_id: The candidate's id; when it is in the corpus its stored
                term counts are used.

        Returns:
            A score in [0, 1]: 1.0 for a description identical to the query,
            0.0 when the query has no usable tokens.
        """
        q_terms, self_score = self._query(query_text)
        if self_score <= 0.0:
            return 0.0
        if doc_id is not None and doc_id in self._docs:
            tf, length = self._docs[doc_id], self._lengths[doc_id]
        else:
            d_tokens = tokenize(doc_text, self.stopwords)
            tf, length = Counter(d_tokens), len(d_tokens)
        return min(1.0, self._raw(q_terms, tf, length) / self_score)


class BM25LexicalScorer:
    """Lexical scorer with the ``score(query, candidate)`` interface of
    :class:`LexicalSimilarityScorer`, backed by a shared :class:`BM25Model`.

    ``fit`` / ``add`` take activities, so the scorer can be fitted by
    :class:`HistoricalActivityIndex` (through the prescorer) or directly.

    Args:
        model: The BM25 model to use (for its ``k1``, ``b`` and stop words);
            a default :class:`BM25Model` when None.
    """

    def __init__(self, model: Optional[BM25Model] = None) -> None:
        self.model = model or BM25Model()

    def fit(self, activities: Iterable[ActivityCase]) -> "BM25LexicalScorer":
        """Replace the model's corpus with ``activities``.

        Args:
            activities: The history the scorer compares against.

        Returns:
            The scorer, for chaining.
        """
        self.model.fit((a.activity_id, _activity_text(a)) for a in activities)
        return self

    def add(self, activity: ActivityCase) -> None:
        """Add one activity to the model's corpus, or replace the one with its id.

        Args:
            activity: The past activity to add.
        """
        self.model.add(activity.activity_id, _activity_text(activity))

    def score(self, query: ActivityCase, candidate: ActivityCase) -> float:
        """Self-normalized BM25 of ``candidate`` for ``query``.

        Args:
            query: The emergent activity.
            candidate: A past activity in the corpus.

        Returns:
            The BM25 score divided by the query's score against itself, in
            [0, 1].
        """
        return self.model.similarity(
            _activity_text(query),
            _activity_text(candidate),
            doc_id=getattr(candidate, "activity_id", None),
        )
