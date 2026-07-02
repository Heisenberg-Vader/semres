"""Disqualifier gate: description-derived penalties.

This is the Phase-2 answer to the open problem BM25 alone cannot solve:
keyword-dense "LLMs, RAG, Vector Search" profiles score at the very top on
substance, and BM25 cannot tell genuine depth from framework-shine. The gate
reads the *description text* for the JD's explicit "do not want" signals and
down-weights — never deletes — the profiles that match them.

Every disqualifier is the same shape: a trigger signal present AND its
counter-signal absent. That structure is deliberate — it is what rescues a
real builder who happens to use some of the trigger vocabulary (a genuine ML
engineer who also mentions "client" once is not services-only, because they
also say "in production" and "deployed").

Severity is graded and multiplicative (0.35 / 0.50 / 0.70), mirroring the
strength of the JD's own wording, and the gate returns the single most severe
triggered penalty. All thresholds and bands live in config.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import (
    CONSULTING_MIN_HITS,
    CONSULTING_TERMS,
    CV_SPEECH_MIN_HITS,
    CV_SPEECH_TERMS,
    DISQ_CV_SPEECH_NO_NLP,
    DISQ_JOB_HOPPING,
    DISQ_LANGCHAIN_RECENT,
    DISQ_RESEARCH_ONLY,
    DISQ_SERVICES_ONLY,
    JOB_HOP_MAX_MEAN_TENURE_MONTHS,
    JOB_HOP_MIN_ROLES,
    LLM_RECENT_TERMS,
    ML_DEPTH_TERMS,
    NLP_IR_TERMS,
    PRODUCT_BUILD_TERMS,
    RESEARCH_MIN_HITS,
    RESEARCH_TERMS,
)
from ingest import Candidate

# Stable flag identifiers. reasoning.py maps these to human phrasing, so the
# names are the contract between the gate and the reasoning generator.
FLAG_SERVICES_ONLY = "services_only"
FLAG_RESEARCH_ONLY = "research_only"
FLAG_LANGCHAIN_RECENT = "langchain_recent"
FLAG_CV_SPEECH_NO_NLP = "cv_speech_no_nlp"
FLAG_JOB_HOPPING = "job_hopping"


@dataclass
class DisqualifierResult:
    """Outcome of the gate for one candidate.

    `gate` is the multiplier applied to the score (1.0 = clean). `flags` lists
    every triggered disqualifier, most severe first, so reasoning can cite the
    dominant concern.
    """

    gate: float = 1.0
    flags: list[str] = field(default_factory=list)

    @property
    def primary_flag(self) -> str | None:
        """The most severe triggered flag, or None if the candidate is clean."""
        return self.flags[0] if self.flags else None


def _count_present(text: str, terms: frozenset[str]) -> int:
    """Number of distinct terms from `terms` occurring as substrings of `text`.

    Substring matching (on already-lowercased text) is used so multi-word
    phrases like "computer vision" match without depending on tokenization.
    """
    return sum(1 for term in terms if term in text)


def _has_any(text: str, terms: frozenset[str]) -> bool:
    """True if any term appears as a substring of `text`."""
    return any(term in text for term in terms)


# --------------------------------------------------------------------------- #
# Individual detectors. Each returns (triggered, multiplier, flag).
# --------------------------------------------------------------------------- #
def _detect_services_only(text: str) -> tuple[bool, float, str]:
    """Services/consulting delivery language, no product-build language."""
    triggered = (
        _count_present(text, CONSULTING_TERMS) >= CONSULTING_MIN_HITS
        and not _has_any(text, PRODUCT_BUILD_TERMS)
    )
    return triggered, DISQ_SERVICES_ONLY, FLAG_SERVICES_ONLY


def _detect_research_only(text: str) -> tuple[bool, float, str]:
    """Research/academic language, no production/deployment language."""
    triggered = (
        _count_present(text, RESEARCH_TERMS) >= RESEARCH_MIN_HITS
        and not _has_any(text, PRODUCT_BUILD_TERMS)
    )
    return triggered, DISQ_RESEARCH_ONLY, FLAG_RESEARCH_ONLY


def _detect_langchain_recent(text: str) -> tuple[bool, float, str]:
    """LLM/framework language present, but no pre-LLM ML depth underneath."""
    triggered = (
        _has_any(text, LLM_RECENT_TERMS)
        and not _has_any(text, ML_DEPTH_TERMS)
    )
    return triggered, DISQ_LANGCHAIN_RECENT, FLAG_LANGCHAIN_RECENT


def _detect_cv_speech_no_nlp(text: str) -> tuple[bool, float, str]:
    """Computer-vision/speech/robotics language, no NLP/IR exposure."""
    triggered = (
        _count_present(text, CV_SPEECH_TERMS) >= CV_SPEECH_MIN_HITS
        and not _has_any(text, NLP_IR_TERMS)
    )
    return triggered, DISQ_CV_SPEECH_NO_NLP, FLAG_CV_SPEECH_NO_NLP


def _detect_job_hopping(candidate: Candidate) -> tuple[bool, float, str]:
    """Low mean tenure across several roles (a pattern, not one short stint).

    Structural, not textual: it reads the career history, not the narrative.
    """
    triggered = (
        len(candidate.roles) >= JOB_HOP_MIN_ROLES
        and candidate.mean_tenure_months < JOB_HOP_MAX_MEAN_TENURE_MONTHS
    )
    return triggered, DISQ_JOB_HOPPING, FLAG_JOB_HOPPING


def evaluate(candidate: Candidate) -> DisqualifierResult:
    """Run every disqualifier and return the graded gate for one candidate.

    The gate is the single most severe triggered multiplier (a candidate is
    placed in the tier of their worst concern, mirroring how a recruiter
    rejects on the biggest red flag). All triggered flags are still recorded,
    most severe first, so reasoning can name the dominant one.
    """
    text = candidate.narrative.lower()

    outcomes = [
        _detect_services_only(text),
        _detect_research_only(text),
        _detect_langchain_recent(text),
        _detect_cv_speech_no_nlp(text),
        _detect_job_hopping(candidate),
    ]

    triggered = [(mult, flag) for ok, mult, flag in outcomes if ok]
    if not triggered:
        return DisqualifierResult()

    # Most severe (lowest multiplier) first: sets both the gate and flag order.
    triggered.sort(key=lambda pair: pair[0])
    gate = triggered[0][0]
    flags = [flag for _, flag in triggered]
    return DisqualifierResult(gate=gate, flags=flags)
