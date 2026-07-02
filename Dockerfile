# Reproducible ranking environment for the Redrob challenge.
#
# CPU-only, no network needed at run time, well under the 5-minute / 16 GB
# budget (full 100k pass measured at ~37s, ~2.7 GB peak). The candidate pool is
# NOT baked into the image (it is large and gitignored); mount it at run time.
#
# Build:
#   docker build -t redrob-ranker .
#
# Run (mount the data dir and collect the output):
#   docker run --rm \
#     -v "$PWD/data:/app/data:ro" \
#     -v "$PWD/outputs:/app/outputs" \
#     redrob-ranker
#
# That single command produces outputs/submission.csv.

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so the layer caches independently of source edits.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code only (data is mounted, not copied).
COPY src/ ./src/
COPY rank.py ./

# Deterministic hashing for the reasoning template selection and any set/dict
# ordering, so the same pool always yields byte-identical output.
ENV PYTHONHASHSEED=0

# Default command: rank the mounted pool into outputs/submission.csv.
ENTRYPOINT ["python", "rank.py"]
CMD ["data/candidates.jsonl", "-o", "outputs/submission.csv"]
