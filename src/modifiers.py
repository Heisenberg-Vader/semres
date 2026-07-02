"""Soft modifiers: fit and behavioral.

These are deliberately weak. In the tiered encoding they occupy the smallest
term, so they can only separate candidates of near-identical substance — they
nudge neighbors, they never float a weak profile over a strong one. That is
the design choice: substance dominates, availability breaks ties.

* Fit (0.90-1.10x) rewards the JD's stated preferences: the 5-9 year sweet
  spot, a short notice period, and target-city / willing-to-relocate.
* Behavioral (0.50-1.05x, floored) rewards being reachable and active now:
  recruiter responsiveness, recency, open-to-work, recruiter saves, and — only
  when present — GitHub activity. A quiet-but-strong builder is floored, not
  buried.

All thresholds, weights, and bounds live in config.py.
"""

from __future__ import annotations

from datetime import date

from config import (
    BEHAVIORAL_MULTIPLIER_CEIL,
    BEHAVIORAL_MULTIPLIER_FLOOR,
    BEHAVIORAL_WEIGHTS,
    EXPERIENCE_NEAR_MAX,
    EXPERIENCE_NEAR_MIN,
    EXPERIENCE_SWEET_MAX,
    EXPERIENCE_SWEET_MIN,
    FIT_BONUS_EXPERIENCE_SWEET,
    FIT_BONUS_LOCATION,
    FIT_BONUS_NOTICE,
    FIT_MULTIPLIER_MAX,
    FIT_MULTIPLIER_MIN,
    FIT_PENALTY_EXPERIENCE_FAR,
    GITHUB_ACTIVITY_CAP,
    NOTICE_PERIOD_CUTOFF_DAYS,
    RECENCY_HALFLIFE_DAYS,
    SAVED_BY_RECRUITERS_CAP,
    TARGET_CITIES,
)
from ingest import Behavioral, Candidate


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _clamp(value: float, low: float, high: float) -> float:
    """Clamp `value` into [low, high]."""
    return max(low, min(high, value))


def parse_iso_date(value: str | None) -> date | None:
    """Parse an ISO date defensively; return None on anything malformed."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Fit modifier
# --------------------------------------------------------------------------- #
def _experience_adjustment(years: float) -> float:
    """Reward the 5-9 sweet spot, penalize the far tails, stay neutral between."""
    if EXPERIENCE_SWEET_MIN <= years <= EXPERIENCE_SWEET_MAX:
        return FIT_BONUS_EXPERIENCE_SWEET
    if years < EXPERIENCE_NEAR_MIN or years > EXPERIENCE_NEAR_MAX:
        return FIT_PENALTY_EXPERIENCE_FAR
    return 0.0


def _location_adjustment(candidate: Candidate) -> float:
    """Reward a target-city match or an explicit willingness to relocate.

    TARGET_CITIES is empty until the hiring city is known (see config), so in
    practice this rewards willing_to_relocate — the only justifiable location
    signal we have without fabricating a target city.
    """
    behavioral = candidate.behavioral
    if behavioral is not None and behavioral.willing_to_relocate:
        return FIT_BONUS_LOCATION
    if TARGET_CITIES and candidate.location.lower() in TARGET_CITIES:
        return FIT_BONUS_LOCATION
    return 0.0


def _notice_adjustment(behavioral: Behavioral | None) -> float:
    """Reward a notice period within the JD's preferred cutoff."""
    if behavioral is None:
        return 0.0
    if 0 <= behavioral.notice_period_days <= NOTICE_PERIOD_CUTOFF_DAYS:
        return FIT_BONUS_NOTICE
    return 0.0


def fit_modifier(candidate: Candidate) -> float:
    """Combine the fit adjustments into a bounded [0.90, 1.10] multiplier."""
    adjustment = (
        _experience_adjustment(candidate.years_of_experience)
        + _location_adjustment(candidate)
        + _notice_adjustment(candidate.behavioral)
    )
    return _clamp(1.0 + adjustment, FIT_MULTIPLIER_MIN, FIT_MULTIPLIER_MAX)


# --------------------------------------------------------------------------- #
# Behavioral modifier
# --------------------------------------------------------------------------- #
def _recency_score(last_active: date | None, anchor: date) -> float:
    """Exponential-decay recency in [0,1] vs the pool's freshest activity.

    Missing dates get a neutral 0.5 rather than a penalty: absence of a date
    is not evidence of inactivity.
    """
    if last_active is None:
        return 0.5
    days_stale = max(0, (anchor - last_active).days)
    return 0.5 ** (days_stale / RECENCY_HALFLIFE_DAYS)


def _github_score(github_activity_score: float) -> float | None:
    """GitHub sub-score in [0,1], or None when absent.

    A value of -1 means 'no GitHub linked' (>50% of the pool). Returning None
    signals 'absent' so the combiner drops the weight rather than scoring a 0 —
    absence must never be treated as a low numeric score.
    """
    if github_activity_score < 0:
        return None
    return _clamp(github_activity_score / GITHUB_ACTIVITY_CAP, 0.0, 1.0)


def _behavioral_subscores(behavioral: Behavioral, anchor: date) -> dict[str, float]:
    """Map each raw behavioral signal onto [0,1]. Absent GitHub is omitted."""
    subscores = {
        "recruiter_response_rate": _clamp(behavioral.recruiter_response_rate, 0.0, 1.0),
        "recency": _recency_score(parse_iso_date(behavioral.last_active_date), anchor),
        "open_to_work": 1.0 if behavioral.open_to_work_flag else 0.0,
        "saved_by_recruiters": _clamp(
            behavioral.saved_by_recruiters_30d / SAVED_BY_RECRUITERS_CAP, 0.0, 1.0
        ),
    }
    github = _github_score(behavioral.github_activity_score)
    if github is not None:
        subscores["github_activity"] = github
    return subscores


def behavioral_modifier(candidate: Candidate, anchor: date) -> float:
    """Combine behavioral sub-scores into a floored [0.50, 1.05] multiplier.

    Weights come from config and are renormalized over whichever sub-scores are
    present, so dropping the GitHub weight (when absent) reweights the rest
    rather than dragging the total down.
    """
    behavioral = candidate.behavioral
    if behavioral is None:
        return BEHAVIORAL_MULTIPLIER_FLOOR

    subscores = _behavioral_subscores(behavioral, anchor)
    total_weight = sum(BEHAVIORAL_WEIGHTS[name] for name in subscores)
    if total_weight <= 0:
        return BEHAVIORAL_MULTIPLIER_FLOOR

    combined = sum(BEHAVIORAL_WEIGHTS[name] * value for name, value in subscores.items())
    normalized = combined / total_weight  # in [0,1]

    span = BEHAVIORAL_MULTIPLIER_CEIL - BEHAVIORAL_MULTIPLIER_FLOOR
    return BEHAVIORAL_MULTIPLIER_FLOOR + normalized * span
