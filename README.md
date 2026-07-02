# Redrob Candidate Ranker

Rank the top 100 candidates from a 100,000-candidate pool against a fixed
NLP/IR/ranking-engineer job description, best-fit first, each with a short
reasoning string. Output is a UTF-8 CSV: `candidate_id,rank,score,reasoning`.

## The one insight everything is built on

**Every "easy" field in this dataset is an adversarial decoy. Only the
career-history *description* text carries reliable signal.** Verified on the
full 100k:

- `current_title` is decoupled from real work (a "Marketing Manager" whose
  descriptions are mechanical engineering).
- `company` is decoupled and misleading (a real ML engineer at a services firm;
  a consultant at a product company). **Company name is ignored entirely.**
- the `skills` array is a keyword-stuffer trap.

So the scorer reads the concatenated narrative (headline + summary + every role
description) and **nothing else** feeds the base score. This is the core
defensible design choice.

## How a score is built

```
final = tier(disqualifier)   ·   base substance   ·   fit · behavioral
        └── primary key ──┘      └── orders ────┘     └── tie-breaks ──┘
```

Combined via a **tiered lexicographic encoding** (see `src/config.py`):

```
final = TIER_STEP·tier_rank + BASE_WEIGHT·base_norm + SOFT_WEIGHT·soft_norm
```

Because `BASE_WEIGHT + SOFT_WEIGHT < TIER_STEP`, a candidate can never climb out
of their disqualifier tier on substance alone. Within a tier, base substance
orders; the soft term only separates near-ties; `candidate_id` ascending is the
last-resort tie-break. This protects the top-10 / top-50 ordering that 80% of
the grade rides on, and guarantees meaningfully-different candidates never
collide on a score.

### 1. Base substance — BM25 (`src/score.py`)

`BM25Okapi` over each candidate's narrative, queried with a JD-derived
**outcome** vocabulary (ranking, retrieval, recommendation systems, NDCG, MRR,
production ML…) — **not** framework names. Reading for outcomes is what
distinguishes a real builder from a stuffer. The vocabulary lives in
`config.JD_THEMES`.

### 2. Disqualifier gate — graded, multiplicative (`src/disqualifiers.py`)

Reads the *description text* for the JD's stated "do not want" profiles. Each
gate is `signal present AND counter-signal absent`, so a real builder who uses
some trigger vocabulary is rescued by their product-build / ML-depth / NLP
language. Penalties are graded and **never zero** — a flawed-but-strong profile
can still surface. Severity mirrors the JD's own wording strength, in three
**disjoint** bands so retuning can never invert the ordering:

| Gate | Band | Why |
|------|------|-----|
| services / consulting-only | **0.35×** | JD states it flatly |
| research-only (no production) | **0.35×** | JD states it flatly |
| LangChain-recent (no ML depth) | **0.50×** | JD hedges ("probably won't") |
| CV / speech, no NLP/IR | **0.50×** | JD hedges ("re-learning fundamentals") |
| job-hopping (low mean tenure) | **0.70×** | mildest; inferred, not a JD phrase |

The gate applies the single **most severe** triggered penalty (a candidate sits
in the tier of their worst concern, as a recruiter rejects on the biggest red
flag).

### 3. Soft modifiers — tie-breakers only (`src/modifiers.py`)

- **Fit** (0.90–1.10×): the 5–9-year sweet spot (pool median 6.8, so it
  discriminates), notice period ≤30 days, target-city / willing-to-relocate.
- **Behavioral** (0.50–1.05×, floored): recruiter responsiveness, recency of
  activity, open-to-work, recruiter saves, and GitHub activity *only when
  present* (`-1` means "no GitHub", treated as absent — never as a low score).

Both are deliberately weak: they nudge neighbors, they cannot float a weak
profile over a strong one.

### 4. Reasoning (`src/reasoning.py`)

Each string is assembled from the candidate's own computed components — real
title, years of experience, the JD theme their text actually matched, and the
honest concern the gate raised. It never cites a skill or fact outside the
profile. Template choice varies by a stable hash of the candidate id, so the
output is naturally varied *and* perfectly reproducible.

## Running it

```bash
# Local (Python 3.12, virtualenv with rank-bm25 installed):
python rank.py data/candidates.jsonl -o outputs/submission.csv

# Docker (mount the pool; it is not baked into the image):
docker build -t redrob-ranker .
docker run --rm \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/outputs:/app/outputs" \
  redrob-ranker
```

Measured on the full 100k pool: **~37 s wall-clock, ~2.7 GB peak RAM** (limits:
5 min, 16 GB). Deterministic: same input → byte-identical output.

The `validate_submission.py` pre-flight is organizer-provided. Until it is in
place, the pipeline self-checks the same contract (`pipeline._self_check`) — 100
rows, contiguous ranks 1–100, non-increasing scores, unique ids — and refuses to
write a non-conforming file.

## Repository layout

```
src/
  config.py         all domain data + thresholds (logic reads config, never hardcodes)
  ingest.py         streaming, constant-memory, typed Candidate
  score.py          BM25 base substance scorer
  disqualifiers.py  description-derived graded penalties
  modifiers.py      fit + behavioral soft tie-breakers
  reasoning.py      per-candidate reasoning strings
  pipeline.py       wires it all: stream → score → gate → modify → rank → emit
rank.py             CLI entry point → submission.csv
Dockerfile          python:3.12 base, one-command reproducible run
submission_metadata.yaml
```

**Diagnostics (not part of the product):** `recon.py`, `inspect_companies.py`,
and `run_phase1.py` document the reconnaissance and phase-by-phase validation
that justify the design. They are excluded from the Docker image.

## Known calibration notes (honest, for defense)

- The JD's **hiring city is not given** anywhere in the challenge inputs, so
  `config.TARGET_CITIES` is intentionally empty rather than fabricated; the
  location signal comes from `willing_to_relocate`. Set the list if the city
  becomes known.
- `langchain_recent` currently fires on ~⅓ of the pool. This is plausible for an
  adversarial LLM-shine dataset, but it is the gate most at risk of
  false-positives; its keyword sets (`LLM_RECENT_TERMS`, `ML_DEPTH_TERMS`) are
  the first place to tune. Because the top-100 is entirely clean-tier, this does
  not affect current output — but it is the honest first thing to revisit.

## Productionization path (not built)

The fully-general version derives the outcome vocabulary and the disqualifier
sets **from the JD text itself** rather than hand-curating them in `config.py`,
so the same pipeline retargets to any role by swapping the JD. The tiered
encoding, defensive ingestion, and determinism all carry over unchanged.
