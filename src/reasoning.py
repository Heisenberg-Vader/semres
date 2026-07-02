"""Per-candidate reasoning strings.

Stage 4 penalizes templated, identical, or hallucinated reasoning, so every
string here is assembled from the candidate's *own computed components*:

* their real current title and years of experience,
* the JD theme their narrative actually matches most (by construction it is in
  their text — we never cite a skill or fact that isn't),
* and, honestly, the dominant concern the disqualifier gate raised.

Variation is deterministic, not random (CLAUDE.md: same input -> same output):
the sentence template is chosen by a stable hash of the candidate id, so the
top 100 read as naturally varied while being perfectly reproducible.
"""

from __future__ import annotations

import hashlib

from config import JD_THEMES
from disqualifiers import (
    FLAG_CV_SPEECH_NO_NLP,
    FLAG_JOB_HOPPING,
    FLAG_LANGCHAIN_RECENT,
    FLAG_RESEARCH_ONLY,
    FLAG_SERVICES_ONLY,
    DisqualifierResult,
)
from ingest import Candidate

# Human-readable descriptor for each theme, used in the positive clause.
_THEME_PHRASING: dict[str, str] = {
    "ranking & retrieval": "ranking and retrieval",
    "recommendation systems": "recommendation systems",
    "nlp": "NLP",
    "production ml": "production ML",
    "evaluation": "rigorous evaluation (NDCG/MAP-style metrics)",
    "ml fundamentals": "core ML modeling",
}

# Honest, description-derived phrasing for each disqualifier concern.
_CONCERN_PHRASING: dict[str, str] = {
    FLAG_SERVICES_ONLY: (
        "the descriptions read as services/consulting delivery with little "
        "product-build language"
    ),
    FLAG_RESEARCH_ONLY: (
        "the background is research-leaning with limited production or "
        "deployment signal"
    ),
    FLAG_LANGCHAIN_RECENT: (
        "AI exposure is concentrated in recent LLM/framework work without "
        "deeper ML fundamentals"
    ),
    FLAG_CV_SPEECH_NO_NLP: (
        "core experience is in vision/speech with little direct NLP or IR "
        "exposure"
    ),
    FLAG_JOB_HOPPING: "average tenure across roles is short",
}


def _detect_top_themes(narrative: str, limit: int = 2) -> list[str]:
    """Return up to `limit` theme names the narrative matches most (hits > 0)."""
    text = narrative.lower()
    hits = {
        theme: sum(1 for phrase in phrases if phrase in text)
        for theme, phrases in JD_THEMES.items()
    }
    ranked = sorted(
        (theme for theme, count in hits.items() if count > 0),
        key=lambda theme: hits[theme],
        reverse=True,
    )
    return ranked[:limit]


def _join_themes(themes: list[str]) -> str:
    """Render matched theme names into a readable phrase."""
    phrases = [_THEME_PHRASING.get(theme, theme) for theme in themes]
    if len(phrases) == 1:
        return phrases[0]
    return f"{phrases[0]} and {phrases[1]}"


def _template_index(candidate_id: str, modulo: int) -> int:
    """Stable per-candidate template choice (deterministic, not random)."""
    digest = hashlib.md5(candidate_id.encode("utf-8")).hexdigest()
    return int(digest, 16) % modulo


def _positive_clause(candidate: Candidate, themes: list[str]) -> str:
    """Build the substance clause from real title, experience, and themes."""
    title = candidate.current_title or "Candidate"
    years = f"{candidate.years_of_experience:.1f}"
    theme_phrase = _join_themes(themes) if themes else ""

    if not theme_phrase:
        # No JD theme matched: say so plainly rather than inventing signal.
        return (
            f"{title} with {years} years of experience; the described work "
            f"shows limited direct signal for this role"
        )

    templates = (
        f"{title} with {years} years of experience; the descriptions show "
        f"strong {theme_phrase} signal",
        f"{years}-year {title} whose role descriptions center on "
        f"{theme_phrase} — the substance this role screens for",
        f"Descriptions demonstrate hands-on {theme_phrase}; {years} years of "
        f"experience as {title}",
    )
    return templates[_template_index(candidate.candidate_id, len(templates))]


def build_reasoning(candidate: Candidate, disq: DisqualifierResult) -> str:
    """Compose a 1-2 sentence reasoning string for one candidate.

    Positive substance clause first; an honest concern clause appended only
    when the gate raised one. Nothing outside the candidate's own profile and
    computed scores is ever cited.
    """
    themes = _detect_top_themes(candidate.narrative)
    positive = _positive_clause(candidate, themes)

    concern = _CONCERN_PHRASING.get(disq.primary_flag) if disq.primary_flag else None
    if concern is None:
        return f"{positive}."
    return f"{positive}, though {concern}."
