"""Candidate ingestion for the Redrob ranker.

Streams the candidate pool one record at a time (constant memory) and
extracts, defensively, only the fields the scorer needs. Every field
access tolerates missing or null values: honeypots and malformed records
must never crash a full pass over 100k candidates.

The central output is the `Candidate` dataclass. Its `narrative` field is
the concatenation the BM25 scorer reads — career descriptions plus summary
and headline — because the reconnaissance established that the description
text is the only non-adversarial signal in the data (title, company, and
the skills list are all decoupled from real work by design).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Role:
    """A single position from a candidate's career history."""

    company: str
    title: str
    description: str
    duration_months: int
    is_current: bool


@dataclass
class Behavioral:
    """The behavioral signals used by the availability modifier.

    Sentinel handling: github_activity_score uses -1 to mean 'no GitHub
    linked' and offer_acceptance_rate uses -1 to mean 'no history'. These
    are preserved as-is here; the scorer is responsible for treating them
    as 'absent' rather than as numeric scores.
    """

    recruiter_response_rate: float
    last_active_date: str | None
    open_to_work_flag: bool
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    notice_period_days: int
    github_activity_score: float
    willing_to_relocate: bool


@dataclass
class Candidate:
    """Everything the scorer needs from one candidate, cleanly typed."""

    candidate_id: str
    current_title: str
    years_of_experience: float
    location: str = ""
    country: str = ""
    roles: list[Role] = field(default_factory=list)
    behavioral: Behavioral | None = None

    # Cached text the BM25 scorer reads. Built once at ingest time.
    narrative: str = ""

    @property
    def total_tenure_months(self) -> int:
        return sum(role.duration_months for role in self.roles)

    @property
    def mean_tenure_months(self) -> float:
        return self.total_tenure_months / len(self.roles) if self.roles else 0.0


# --------------------------------------------------------------------------- #
# Defensive extraction helpers
# --------------------------------------------------------------------------- #
def _as_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any) -> bool:
    return bool(value)


def _extract_roles(raw_history: Any) -> list[Role]:
    roles: list[Role] = []
    if not isinstance(raw_history, list):
        return roles
    for raw in raw_history:
        if not isinstance(raw, dict):
            continue
        roles.append(
            Role(
                company=_as_str(raw.get("company")),
                title=_as_str(raw.get("title")),
                description=_as_str(raw.get("description")),
                duration_months=_as_int(raw.get("duration_months")),
                is_current=_as_bool(raw.get("is_current")),
            )
        )
    return roles


def _extract_behavioral(raw_signals: Any) -> Behavioral | None:
    if not isinstance(raw_signals, dict):
        return None
    return Behavioral(
        recruiter_response_rate=_as_float(raw_signals.get("recruiter_response_rate")),
        last_active_date=raw_signals.get("last_active_date"),
        open_to_work_flag=_as_bool(raw_signals.get("open_to_work_flag")),
        saved_by_recruiters_30d=_as_int(raw_signals.get("saved_by_recruiters_30d")),
        interview_completion_rate=_as_float(raw_signals.get("interview_completion_rate")),
        notice_period_days=_as_int(raw_signals.get("notice_period_days")),
        github_activity_score=_as_float(raw_signals.get("github_activity_score"), default=-1.0),
        willing_to_relocate=_as_bool(raw_signals.get("willing_to_relocate")),
    )


def _build_narrative(profile: dict[str, Any], roles: list[Role]) -> str:
    """Concatenate the text the BM25 scorer reads.

    Order: headline, summary, then every role description. This is the
    full career narrative — the only reliable signal per reconnaissance.
    """
    parts: list[str] = [
        _as_str(profile.get("headline")),
        _as_str(profile.get("summary")),
    ]
    parts.extend(role.description for role in roles)
    return "\n".join(part for part in parts if part)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def parse_candidate(raw: dict[str, Any]) -> Candidate:
    """Turn one raw candidate dict into a clean `Candidate`.

    Never raises on missing/null fields; absent data becomes empty or
    zero values so a single malformed record cannot abort a full pass.
    """
    profile = raw.get("profile") or {}
    roles = _extract_roles(raw.get("career_history"))
    return Candidate(
        candidate_id=_as_str(raw.get("candidate_id")),
        current_title=_as_str(profile.get("current_title")),
        years_of_experience=_as_float(profile.get("years_of_experience")),
        location=_as_str(profile.get("location")),
        country=_as_str(profile.get("country")),
        roles=roles,
        behavioral=_extract_behavioral(raw.get("redrob_signals")),
        narrative=_build_narrative(profile, roles),
    )


def stream_candidates(path: Path) -> Iterator[Candidate]:
    """Yield parsed `Candidate` objects from a JSONL[.gz] pool, one at a time."""
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield parse_candidate(json.loads(line))