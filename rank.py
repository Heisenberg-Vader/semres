#!/usr/bin/env python3
"""CLI entry point: rank a candidate pool into a submission CSV.

    python rank.py data/candidates.jsonl -o submission.csv

Runs the full pipeline (stream -> score -> gate -> modify -> rank) and writes
the top 100 as UTF-8 CSV with the exact header the organizers require:

    candidate_id,rank,score,reasoning

The pipeline self-checks the contract before this script writes anything, so a
failure surfaces as a non-zero exit rather than a malformed file.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import RankedRow, run_pipeline  # noqa: E402

CSV_HEADER = ("candidate_id", "rank", "score", "reasoning")


def write_submission(rows: list[RankedRow], output_path: Path) -> None:
    """Write ranked rows as UTF-8 CSV with the exact required header."""
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for row in rows:
            writer.writerow([row.candidate_id, row.rank, row.score, row.reasoning])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank candidates into a submission CSV.")
    parser.add_argument("candidates", type=Path, help="Path to candidates.jsonl[.gz]")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("submission.csv"),
        help="Output CSV path (default: submission.csv)",
    )
    parser.add_argument(
        "--top", type=int, default=100, help="How many candidates to rank (default: 100)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.candidates.exists():
        print(f"error: file not found: {args.candidates}", file=sys.stderr)
        return 1

    start = time.perf_counter()
    rows = run_pipeline(args.candidates, top_n=args.top)
    write_submission(rows, args.output)
    elapsed = time.perf_counter() - start

    print(f"Wrote {len(rows)} ranked candidates to {args.output} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
