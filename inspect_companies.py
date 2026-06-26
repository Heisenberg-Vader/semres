"""Inspect how company names relate to actual role descriptions.

Purpose: decide whether the high-frequency company names carry real signal
or are decoys, by sampling real career descriptions per company bucket.

Usage:
    python inspect_companies.py data/candidates.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Iterator

FICTIONAL = {
    "Pied Piper", "Hooli", "Initech", "Globex Inc", "Acme Corp",
    "Wayne Enterprises", "Stark Industries", "Dunder Mifflin",
}
REAL_SERVICES = {
    "Infosys", "Wipro", "TCS", "Cognizant", "Accenture", "Capgemini",
    "Tech Mahindra", "HCL", "Mindtree", "Mphasis",
}
REAL_PRODUCT = {
    "Swiggy", "Razorpay", "CRED", "Zomato", "Flipkart", "Meesho",
    "Nykaa", "Ola", "Zoho", "InMobi", "BYJU'S", "PolicyBazaar",
}


def stream(path: Path) -> Iterator[dict[str, Any]]:
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def bucket(company: str) -> str:
    if company in FICTIONAL:
        return "FICTIONAL"
    if company in REAL_SERVICES:
        return "SERVICES"
    if company in REAL_PRODUCT:
        return "PRODUCT"
    return "OTHER"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--per-bucket", type=int, default=3)
    args = parser.parse_args()

    examples: dict[str, list[str]] = {"FICTIONAL": [], "SERVICES": [], "PRODUCT": []}

    for candidate in stream(args.candidates):
        for role in candidate.get("career_history", []) or []:
            if not role.get("is_current"):
                continue
            b = bucket(role.get("company", ""))
            if b in examples and len(examples[b]) < args.per_bucket:
                title = candidate.get("profile", {}).get("current_title", "?")
                desc = (role.get("description") or "")[:300]
                examples[b].append(
                    f"  {candidate.get('candidate_id')} | title='{title}' | company='{role.get('company')}'\n"
                    f"    DESC: {desc}"
                )
        if all(len(v) >= args.per_bucket for v in examples.values()):
            break

    for b, items in examples.items():
        print("=" * 70)
        print(f"BUCKET: {b}")
        print("=" * 70)
        for item in items:
            print(item)
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())