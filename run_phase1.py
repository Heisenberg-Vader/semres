#!/usr/bin/env python3
"""Throwaway driver to eyeball the Phase 1 BM25 base scorer on the full pool.

Streams candidates, scores them by narrative substance, and prints the
top and bottom of the ranking so we can confirm the Tier-5 sleepers
surface and the decoys sink — before any disqualifiers are added.

Usage:
    python run_phase1.py data/candidates.jsonl
    python run_phase1.py data/candidates.jsonl --top 30
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingest import stream_candidates          # noqa: E402
from score import SubstanceScorer              # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--bottom", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    candidates = list(stream_candidates(args.candidates))
    t_ingest = time.perf_counter() - t0
    print(f"Ingested {len(candidates):,} candidates in {t_ingest:.1f}s")

    t0 = time.perf_counter()
    scorer = SubstanceScorer(candidates)
    scored = scorer.score_all()
    t_score = time.perf_counter() - t0
    print(f"Scored {len(scored):,} candidates in {t_score:.1f}s")
    print(f"Total Phase 1 time: {t_ingest + t_score:.1f}s\n")

    scored.sort(key=lambda s: s.base_score, reverse=True)

    print(f"TOP {args.top} by BM25 base score:")
    print(f"{'score':>8}  {'yoe':>5}  {'title':<30}  narrative")
    for s in scored[: args.top]:
        c = s.candidate
        snippet = c.narrative[:60].replace("\n", " ")
        print(f"{s.base_score:8.3f}  {c.years_of_experience:5.1f}  {c.current_title:<30.30}  {snippet}")

    print(f"\nBOTTOM {args.bottom} by BM25 base score:")
    for s in scored[-args.bottom:]:
        c = s.candidate
        snippet = c.narrative[:60].replace("\n", " ")
        print(f"{s.base_score:8.3f}  {c.years_of_experience:5.1f}  {c.current_title:<30.30}  {snippet}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())