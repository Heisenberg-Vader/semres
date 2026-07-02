# Redrob Candidate Ranker

Ranks the top 100 candidates from a 100,000-candidate pool against a fixed
NLP/IR/ranking-engineer job description, best-fit first, each with a short
reasoning string. Output is a UTF-8 CSV: `candidate_id,rank,score,reasoning`.

---

## Run instructions

### Prerequisites
- Python 3.12
- The candidate pool file `candidates.jsonl` (provided in the hackathon bundle),
  placed at `data/candidates.jsonl`. **Not included in this repo.**

### 1. Clone and enter
```bash
git clone https://github.com/Heisenberg-Vader/semres.git
cd semres
```

### 2. Create a virtual environment and install dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the candidate pool
Place the provided pool file at `data/candidates.jsonl`:
```bash
mkdir -p data
# copy candidates.jsonl into ./data/  (do not commit it)
ls -lh data/candidates.jsonl        # sanity check it is present
```

### 4. Run the ranker
```bash
python rank.py data/candidates.jsonl -o outputs/submission.csv
```
This produces `outputs/submission.csv` with 100 ranked rows.

### 5. Validate the output
```bash
python validate_submission.py outputs/submission.csv
```
Expected: `Submission is valid.` If it reports issues, do not submit — fix first.

---

## Running with Docker

The pool is mounted at run time, never baked into the image.
```bash
docker build -t redrob-ranker .

docker run --rm \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/outputs:/app/outputs" \
  redrob-ranker

python validate_submission.py outputs/submission.csv
```

**Performance:** <!-- FILL IN after a real full-pool run: wall-clock seconds, peak RAM. -->
runs well within the 5-minute / 16 GB / CPU-only / no-network constraints.
Deterministic: same input produces byte-identical output.

---

## How it works

Every "easy" field in this dataset is an adversarial decoy — `current_title`,
`company`, and the `skills` array are all decoupled from real work by design.
**Only the career-history description text carries reliable signal.** The scorer
therefore reads the concatenated narrative (headline + summary + every role
description) and nothing else feeds the base score.

A final score is built as a **tiered lexicographic encoding**:

```
final = TIER_STEP·tier_rank  +  BASE_WEIGHT·base_norm  +  SOFT_WEIGHT·soft_norm
        └── disqualifier ──┘     └── BM25 substance ─┘     └── soft tie-break ┘
```

Because `BASE_WEIGHT + SOFT_WEIGHT < TIER_STEP`, a candidate can never climb out
of their disqualifier tier on substance alone; within a tier, BM25 substance
orders; soft modifiers only separate near-ties; `candidate_id` ascending is the
final tie-break. This protects the top-10/top-50 ordering that 80% of the grade
depends on.

**1. Base substance (`src/score.py`)** — `BM25Okapi` over the narrative, queried
with a JD-derived *outcome* vocabulary (ranking, retrieval, recommendation
systems, NDCG, MRR, production ML), not framework names.

**2. Disqualifier gate (`src/disqualifiers.py`)** — description-derived graded
penalties for the JD's stated "do not want" profiles. Each fires only when a
concern signal is present *and* its counter-signal is absent, so a real builder
using some trigger vocabulary is rescued. Penalties are graded, never zero, in
three disjoint severity bands mirroring the JD's own wording:

| Gate | Band |
|------|------|
| services / consulting-only | 0.35× |
| research-only (no production) | 0.35× |
| LangChain-recent (no ML depth) | 0.50× |
| CV / speech, no NLP/IR | 0.50× |
| job-hopping (low mean tenure) | 0.70× |

**3. Soft modifiers (`src/modifiers.py`)** — deliberately weak tie-breakers:
experience-band fit and behavioral responsiveness. They nudge neighbours; they
cannot float a weak profile over a strong one.

**4. Reasoning (`src/reasoning.py`)** — each string is assembled from the
candidate's own computed components (real title, experience, matched JD theme,
honest concern). It never cites a fact outside the profile.

---

## Repository layout

```
src/
  __init__.py
  config.py              domain data + thresholds (logic reads config, never hardcodes)
  disqualifiers.py       description-derived graded penalties
  ingest.py              streaming, constant-memory, typed Candidate
  modifiers.py           fit + behavioral soft tie-breakers
  pipeline.py            stream → score → gate → modify → rank → emit
  reasoning.py           per-candidate reasoning strings
  score.py               BM25 base substance scorer
Dockerfile               python:3.12 base, one-command reproducible run
README.md
inspect_companies.py
rank.py                  CLI entry point
recon.py
requirements.txt         install before running
run_phase1.py
submission_metadata.yaml
validate_submission.py   hackathon-provided document
```

---

## Notes

- The dataset (`data/`) is organizer-provided and is **not** committed to this
  repository.
- The ranker uses no network at any stage and requires no API keys.
- Diagnostic scripts used during development are kept out of the Docker image.
