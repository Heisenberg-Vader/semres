#!/usr/bin/env python3
"""Phase 0 reconnaissance for the Redrob candidate-ranking pipeline.

Streams the candidate pool once and reports the distributions used to
calibrate scoring thresholds: title and company frequencies, experience
spread, career-text coverage, behavioral-signal ranges, and a cheap
impossible-timeline check for honeypot smell-testing.

The single-pass, constant-memory design mirrors the production ranker so
that what we learn here transfers directly to the scoring stage.

Usage:
    python recon.py data/candidates.jsonl
    python recon.py data/candidates.jsonl --top-titles 30 --top-companies 40
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterator, Sequence

logger = logging.getLogger("recon")

# Tenure summed across roles beyond this multiple of stated experience is
# treated as a likely-impossible timeline (a cheap first honeypot signal).
IMPOSSIBLE_TENURE_FACTOR = 1.5


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def stream_candidates(path: Path) -> Iterator[dict[str, Any]]:
    """Yield one candidate record per non-blank line.

    Transparently handles gzipped (``.gz``) and plain JSONL inputs so the
    same recon works on either form of the released pool.
    """
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile. Returns ``None`` for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    index = round(pct / 100 * (len(ordered) - 1))
    index = max(0, min(len(ordered) - 1, index))
    return ordered[index]


@dataclass
class NumericSummary:
    """Five-number summary of a numeric field."""

    name: str
    minimum: float
    p10: float
    median: float
    p90: float
    maximum: float

    @classmethod
    def from_values(cls, name: str, values: Sequence[float]) -> "NumericSummary | None":
        clean = [v for v in values if v is not None]
        if not clean:
            return None
        return cls(
            name=name,
            minimum=min(clean),
            p10=percentile(clean, 10),
            median=median(clean),
            p90=percentile(clean, 90),
            maximum=max(clean),
        )

    def render(self) -> str:
        return (
            f"  {self.name}: min={self.minimum:.2f}  p10={self.p10:.2f}  "
            f"median={self.median:.2f}  p90={self.p90:.2f}  max={self.maximum:.2f}"
        )


# --------------------------------------------------------------------------- #
# Accumulator
# --------------------------------------------------------------------------- #
@dataclass
class ReconStats:
    """Running totals accumulated over a single pass of the pool."""

    total: int = 0

    titles: Counter = field(default_factory=Counter)
    companies: Counter = field(default_factory=Counter)
    industries: Counter = field(default_factory=Counter)
    company_sizes: Counter = field(default_factory=Counter)

    years_experience: list[float] = field(default_factory=list)
    career_lengths: list[int] = field(default_factory=list)
    empty_career: int = 0
    no_description: int = 0

    recruiter_response_rate: list[float] = field(default_factory=list)
    profile_completeness: list[float] = field(default_factory=list)
    github_activity: list[float] = field(default_factory=list)
    notice_period_days: list[int] = field(default_factory=list)
    saved_by_recruiters: list[int] = field(default_factory=list)
    open_to_work: int = 0

    impossible_timeline_ids: list[str] = field(default_factory=list)

    def observe(self, candidate: dict[str, Any]) -> None:
        """Fold a single candidate record into the running totals."""
        self.total += 1
        self._observe_profile(candidate.get("profile") or {})
        total_months = self._observe_career(candidate.get("career_history") or [])
        self._observe_signals(candidate.get("redrob_signals") or {})
        self._check_timeline(candidate, total_months)

    def _observe_profile(self, profile: dict[str, Any]) -> None:
        self.titles[profile.get("current_title", "(missing)")] += 1
        self.industries[profile.get("current_industry", "(missing)")] += 1
        self.company_sizes[profile.get("current_company_size", "(missing)")] += 1
        yoe = profile.get("years_of_experience")
        if yoe is not None:
            self.years_experience.append(yoe)

    def _observe_career(self, history: list[dict[str, Any]]) -> int:
        """Accumulate company/description stats; return summed tenure in months."""
        self.career_lengths.append(len(history))
        if not history:
            self.empty_career += 1

        description_chars = 0
        total_months = 0
        for role in history:
            self.companies[role.get("company", "(missing)")] += 1
            description_chars += len(role.get("description") or "")
            total_months += role.get("duration_months") or 0

        if description_chars == 0:
            self.no_description += 1
        return total_months

    def _observe_signals(self, signals: dict[str, Any]) -> None:
        self._append_if_present(signals, "recruiter_response_rate", self.recruiter_response_rate)
        self._append_if_present(signals, "profile_completeness_score", self.profile_completeness)
        self._append_if_present(signals, "github_activity_score", self.github_activity)
        self._append_if_present(signals, "notice_period_days", self.notice_period_days)
        self._append_if_present(signals, "saved_by_recruiters_30d", self.saved_by_recruiters)
        if signals.get("open_to_work_flag"):
            self.open_to_work += 1

    @staticmethod
    def _append_if_present(source: dict[str, Any], key: str, target: list) -> None:
        value = source.get(key)
        if value is not None:
            target.append(value)

    def _check_timeline(self, candidate: dict[str, Any], total_months: int) -> None:
        """Flag profiles whose summed tenure dwarfs their stated experience."""
        profile = candidate.get("profile") or {}
        years = profile.get("years_of_experience")
        if years is None:
            return
        if total_months > (years + 1) * 12 * IMPOSSIBLE_TENURE_FACTOR:
            self.impossible_timeline_ids.append(candidate.get("candidate_id", "(unknown)"))


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _print_counter(label: str, counter: Counter, top_n: int) -> None:
    print(f"\n{label}:")
    for name, count in counter.most_common(top_n):
        print(f"  {count:6d}  {name}")


def _print_share(label: str, count: int, total: int) -> None:
    share = (count / total * 100) if total else 0.0
    print(f"  {label}: {count:,} ({share:.1f}%)")


def print_report(stats: ReconStats, *, top_titles: int, top_companies: int) -> None:
    """Render the full recon summary to stdout."""
    rule = "=" * 70
    print(f"\n{rule}\nRECON SUMMARY  -  {stats.total:,} candidates\n{rule}")

    _print_counter(f"Top {top_titles} current titles", stats.titles, top_titles)
    _print_counter(
        f"Top {top_companies} companies (all career history)",
        stats.companies,
        top_companies,
    )
    _print_counter("Top 15 current industries", stats.industries, 15)
    _print_counter("Company-size distribution (current role)", stats.company_sizes, 12)

    print("\nExperience & career structure:")
    structure_summaries = [
        NumericSummary.from_values("years_of_experience", stats.years_experience),
        NumericSummary.from_values(
            "career_history length", [float(x) for x in stats.career_lengths]
        ),
    ]
    for summary in filter(None, structure_summaries):
        print(summary.render())
    _print_share("candidates with empty career_history", stats.empty_career, stats.total)
    _print_share("candidates with no description text", stats.no_description, stats.total)

    print("\nBehavioral signals:")
    signal_summaries = [
        NumericSummary.from_values("recruiter_response_rate", stats.recruiter_response_rate),
        NumericSummary.from_values("profile_completeness_score", stats.profile_completeness),
        NumericSummary.from_values("github_activity_score", stats.github_activity),
        NumericSummary.from_values(
            "notice_period_days", [float(x) for x in stats.notice_period_days]
        ),
        NumericSummary.from_values(
            "saved_by_recruiters_30d", [float(x) for x in stats.saved_by_recruiters]
        ),
    ]
    for summary in filter(None, signal_summaries):
        print(summary.render())
    _print_share("open_to_work_flag = true", stats.open_to_work, stats.total)

    print("\nImpossible-timeline smell test (tenure >> stated experience):")
    flagged = stats.impossible_timeline_ids
    print(f"  flagged: {len(flagged):,}")
    for candidate_id in flagged[:20]:
        print(f"    {candidate_id}")
    if len(flagged) > 20:
        print(f"    ... and {len(flagged) - 20:,} more")

    print(f"\n{rule}\nDone. Use these distributions to set scoring thresholds.\n{rule}\n")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_recon(path: Path) -> ReconStats:
    """Stream the pool once and return the accumulated statistics."""
    stats = ReconStats()
    for candidate in stream_candidates(path):
        stats.observe(candidate)
        if stats.total % 10_000 == 0:
            logger.info("processed %s candidates", f"{stats.total:,}")
    logger.info("finished: %s candidates", f"{stats.total:,}")
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recon pass over the Redrob candidate pool.")
    parser.add_argument("candidates", type=Path, help="Path to candidates.jsonl[.gz]")
    parser.add_argument("--top-titles", type=int, default=25, help="How many titles to list")
    parser.add_argument("--top-companies", type=int, default=30, help="How many companies to list")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    args = parse_args(argv)

    if not args.candidates.exists():
        logger.error("file not found: %s", args.candidates)
        return 1

    stats = run_recon(args.candidates)
    print_report(stats, top_titles=args.top_titles, top_companies=args.top_companies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())