"""End-to-end ranking pipeline: stream -> score -> gate -> modify -> rank -> emit.

This is where the architecture from CLAUDE.md is assembled into one pass:

    1. stream + parse candidates (constant memory)
    2. BM25 base substance score over narratives
    3. normalize base into [0,1] across the pool
    4. disqualifier gate (graded, description-derived)  -> tier
    5. fit x behavioral soft modifiers                  -> tie-break term
    6. tiered lexicographic encoding into one final score
    7. deterministic sort, take top N, generate reasoning
    8. self-check the output contract before it leaves this module

The tiered encoding (see config) guarantees clean-tier real builders rank
above any penalized profile, base substance orders within a tier, and the soft
modifiers only separate near-ties — protecting the top-10 / top-50 ordering
that 80% of the grade rides on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from config import (
    BASE_WEIGHT,
    DISQ_GATE_TO_TIER,
    SCORE_DECIMALS,
    SOFT_MAX,
    SOFT_MIN,
    SOFT_WEIGHT,
    TIER_STEP,
)
from disqualifiers import DisqualifierResult, evaluate
from ingest import Candidate, stream_candidates
from modifiers import behavioral_modifier, fit_modifier, parse_iso_date
from reasoning import build_reasoning
from score import ScoredCandidate, SubstanceScorer

# Fallback recency anchor if the pool somehow carries no parseable dates. Fixed
# (not date.today()) to keep the pipeline deterministic.
_ANCHOR_FALLBACK = date(1970, 1, 1)


@dataclass
class RankedRow:
    """One output row, matching the submission CSV schema."""

    candidate_id: str
    rank: int
    score: float
    reasoning: str


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _recency_anchor(candidates: list[Candidate]) -> date:
    """The pool's freshest last_active date, used as the recency reference.

    Data-driven and deterministic: recency is measured relative to the most
    recently active candidate, so no wall-clock 'today' leaks non-determinism
    into the ranking.
    """
    dates = [
        parsed
        for c in candidates
        if c.behavioral is not None
        for parsed in (parse_iso_date(c.behavioral.last_active_date),)
        if parsed is not None
    ]
    return max(dates) if dates else _ANCHOR_FALLBACK


def _normalize_base(scored: list[ScoredCandidate]) -> list[float]:
    """Min-max normalize BM25 base scores into [0,1] across the pool."""
    values = [s.base_score for s in scored]
    low, high = min(values), max(values)
    span = high - low
    if span <= 0:
        return [0.0 for _ in values]
    return [(v - low) / span for v in values]


def _encode_final(base_norm: float, gate: float, soft: float) -> float:
    """Tiered lexicographic encoding of one candidate's final score.

    tier (from the disqualifier gate) dominates; base substance orders within
    the tier; the soft modifier only separates near-ties.
    """
    tier = DISQ_GATE_TO_TIER.get(round(gate, 2), max(DISQ_GATE_TO_TIER.values()))
    soft_norm = _clamp01((soft - SOFT_MIN) / (SOFT_MAX - SOFT_MIN))
    return TIER_STEP * tier + BASE_WEIGHT * base_norm + SOFT_WEIGHT * soft_norm


@dataclass
class _Composite:
    """Internal: a candidate with everything needed to rank and explain it."""

    candidate: Candidate
    disq: DisqualifierResult
    final_score: float


def _score_pool(candidates: list[Candidate]) -> list[_Composite]:
    """Run BM25, gates, and modifiers over the whole pool; encode final scores."""
    scorer = SubstanceScorer(candidates)
    scored = scorer.score_all()
    base_norms = _normalize_base(scored)
    anchor = _recency_anchor(candidates)

    composites: list[_Composite] = []
    for scored_candidate, base_norm in zip(scored, base_norms):
        candidate = scored_candidate.candidate
        disq = evaluate(candidate)
        soft = fit_modifier(candidate) * behavioral_modifier(candidate, anchor)
        final_score = _encode_final(base_norm, disq.gate, soft)
        composites.append(_Composite(candidate, disq, final_score))
    return composites


def _rank_and_explain(composites: list[_Composite], top_n: int) -> list[RankedRow]:
    """Sort deterministically, take the top N, and attach reasoning strings."""
    # (score desc, candidate_id asc): id ascending is the last-resort tie-break.
    composites.sort(key=lambda c: (-c.final_score, c.candidate.candidate_id))
    rows: list[RankedRow] = []
    for rank, comp in enumerate(composites[:top_n], start=1):
        rows.append(
            RankedRow(
                candidate_id=comp.candidate.candidate_id,
                rank=rank,
                score=round(comp.final_score, SCORE_DECIMALS),
                reasoning=build_reasoning(comp.candidate, comp.disq),
            )
        )
    return rows


def _self_check(rows: list[RankedRow], top_n: int) -> None:
    """Enforce the submission contract before rows leave the pipeline.

    A cheap internal pre-flight so we never emit a CSV the (organizer-provided)
    validate_submission.py would reject. Raises on any violation.
    """
    if len(rows) != top_n:
        raise ValueError(f"expected {top_n} rows, produced {len(rows)}")
    if [r.rank for r in rows] != list(range(1, top_n + 1)):
        raise ValueError("ranks are not the contiguous sequence 1..N")
    if len({r.candidate_id for r in rows}) != len(rows):
        raise ValueError("duplicate candidate_id in output")
    scores = [r.score for r in rows]
    if any(earlier < later for earlier, later in zip(scores, scores[1:])):
        raise ValueError("scores are not non-increasing")


def run_pipeline(candidates_path: Path, top_n: int = 100) -> list[RankedRow]:
    """Rank the pool at `candidates_path` and return the top-N rows, validated."""
    candidates = list(stream_candidates(candidates_path))
    composites = _score_pool(candidates)
    rows = _rank_and_explain(composites, top_n)
    _self_check(rows, top_n)
    return rows
