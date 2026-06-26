"""BM25 base substance scorer for the Redrob ranker.

This is the dominant term in the final score. It reads each candidate's
career narrative (built in ingest.py) and measures how strongly that text
matches a query vocabulary derived from the job description.

Design decisions, all traceable to the data reconnaissance:

* The query targets OUTCOMES and SYSTEMS ('recommendation system',
  'ranking', 'retrieval'), not framework names ('LangChain', 'Pinecone').
  The dataset's keyword-stuffer trap rewards framework presence; reading
  for outcomes is what distinguishes a real builder from a stuffer.

* It scores narrative text only. Title, company, and the skills array are
  all decoupled from real work by design, so they are deliberately ignored
  here.

* Tokenization is pure stdlib (lowercase + regex word split). BM25's term
  saturation handles common words acceptably without a stopword list; that
  is a later refinement, not a starting need.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from rank_bm25 import BM25Okapi

from ingest import Candidate

# --------------------------------------------------------------------------- #
# Query vocabulary (JD-derived, outcome-oriented)
# --------------------------------------------------------------------------- #
# Grouped only for readability; flattened into one query for BM25. Multi-word
# phrases are split into tokens at query-build time so they match the same
# tokenization applied to candidate narratives.
JD_QUERY_TERMS: tuple[str, ...] = (
    # Core IR / ranking outcomes
    "recommendation system", "ranking", "learning to rank", "retrieval",
    "search relevance", "candidate matching", "information retrieval",
    "semantic search", "vector search", "hybrid search", "embeddings",
    "nearest neighbor", "relevance tuning", "query understanding",
    # Production ML signals
    "production", "deployed", "deployment", "latency", "throughput",
    "scale", "pipeline", "feature engineering", "model serving",
    "online inference", "experimentation",
    # Evaluation awareness
    "a/b testing", "offline evaluation", "ndcg", "mrr", "precision recall",
    "click through rate", "engagement metrics",
    # Domain
    "nlp", "natural language processing", "machine learning",
    "deep learning", "recommender", "personalization", "search engine",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split into alphanumeric word tokens (pure stdlib)."""
    return _TOKEN_RE.findall(text.lower())


def build_query_tokens(terms: Iterable[str] = JD_QUERY_TERMS) -> list[str]:
    """Flatten the JD phrase list into a single tokenized query."""
    tokens: list[str] = []
    for term in terms:
        tokens.extend(tokenize(term))
    return tokens


# --------------------------------------------------------------------------- #
# Scorer
# --------------------------------------------------------------------------- #
@dataclass
class ScoredCandidate:
    """A candidate paired with its base substance score."""

    candidate: Candidate
    base_score: float


class SubstanceScorer:
    """BM25 scorer over candidate career narratives.

    Usage:
        scorer = SubstanceScorer(candidates)
        scored = scorer.score_all()

    BM25 needs the whole corpus to compute document-frequency statistics,
    so this holds the candidate list. For the streaming production ranker
    we still materialize the corpus tokens (one tokenized narrative per
    candidate, not the raw records), which is well within the memory budget.
    """

    def __init__(self, candidates: Sequence[Candidate]) -> None:
        self._candidates = list(candidates)
        self._corpus_tokens = [tokenize(c.narrative) for c in self._candidates]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        self._query_tokens = build_query_tokens()

    def score_all(self) -> list[ScoredCandidate]:
        """Return every candidate paired with its BM25 base score."""
        scores = self._bm25.get_scores(self._query_tokens)
        return [
            ScoredCandidate(candidate=cand, base_score=float(score))
            for cand, score in zip(self._candidates, scores)
        ]