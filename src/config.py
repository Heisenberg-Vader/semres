"""Central domain configuration for the Redrob ranker.

Every domain assumption — the JD-derived vocabulary, the disqualifier
keyword sets, the multiplier bands, the fit thresholds, and the behavioral
weights — lives here, deliberately separated from scoring *logic*. The rule
we follow (from CLAUDE.md) is: logic reads config; logic never hardcodes a
threshold. When a Stage-5 interviewer asks "why this number?", the answer is
in this file, next to a comment that traces it to the job description or the
data reconnaissance.

Nothing in this module imports scoring code, so it can be read top-to-bottom
as a plain statement of "what we believe about this role and this pool".
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# 1. JD outcome vocabulary (grouped by theme)
# --------------------------------------------------------------------------- #
# The base BM25 scorer reads for OUTCOMES and SYSTEMS, not framework names,
# because the pool's keyword-stuffer trap rewards framework presence. The
# groups double as reasoning themes: the group a candidate matches most is
# the phrase we surface in their reasoning string ("strong ranking/retrieval
# signal"), so the labels are human-readable on purpose.
#
# To retune the role, edit these groups — this is the single place the notion
# of "what good looks like" is expressed.
JD_THEMES: dict[str, tuple[str, ...]] = {
    "ranking & retrieval": (
        "ranking", "learning to rank", "retrieval", "search relevance",
        "information retrieval", "semantic search", "vector search",
        "hybrid search", "nearest neighbor", "relevance tuning",
        "query understanding", "reranking",
    ),
    "recommendation systems": (
        "recommendation system", "recommender", "personalization",
        "candidate matching", "collaborative filtering", "matching engine",
    ),
    "nlp": (
        "nlp", "natural language processing", "language model", "embeddings",
        "text classification", "named entity", "question answering",
        "transformer", "tokenization",
    ),
    "production ml": (
        "production", "deployed", "deployment", "latency", "throughput",
        "model serving", "online inference", "pipeline", "scale",
        "monitoring", "shipped",
    ),
    "evaluation": (
        "ndcg", "mrr", "map", "precision recall", "offline evaluation",
        "a/b testing", "click through rate", "engagement metrics",
        "relevance judgments",
    ),
    "ml fundamentals": (
        "machine learning", "deep learning", "feature engineering",
        "model training", "classification", "regression", "experimentation",
        "hyperparameter",
    ),
}

# Flattened phrase list handed to the BM25 query builder. Grouping above is for
# readability and reasoning; BM25 itself sees one bag of query terms.
JD_QUERY_TERMS: tuple[str, ...] = tuple(
    term for terms in JD_THEMES.values() for term in terms
)


# --------------------------------------------------------------------------- #
# 2. Disqualifier keyword sets (description-derived)
# --------------------------------------------------------------------------- #
# These detect the JD's "things we explicitly do NOT want" from *description
# language*, never from title or company name (both are decoys per recon).
# Each disqualifier is a "signal present AND counter-signal absent" test; the
# counter-signal sets below are what rescue a genuine builder who happens to
# use some of the trigger vocabulary.

# Consulting / services delivery language. Presence WITHOUT product-build
# language marks a services-only career.
CONSULTING_TERMS: frozenset[str] = frozenset({
    "client", "clients", "engagement", "stakeholder", "deliverable",
    "deliverables", "statement of work", "billable", "consulting",
    "consultant", "client requirements", "service delivery",
    "managed services", "staff augmentation", "onsite", "offshore",
    "sla", "ticket", "on behalf of the client", "client's",
})

# Product-build / ownership language. Its presence rescues a candidate from
# the services-only and research-only gates: it is the counter-signal.
PRODUCT_BUILD_TERMS: frozenset[str] = frozenset({
    "our product", "our platform", "in production", "deployed", "launched",
    "shipped", "owned", "end to end", "end-to-end", "roadmap", "users",
    "customers", "scaled to", "a/b test", "we built", "built and deployed",
    "went live", "serving", "production system", "real users",
})

# Research / academic language. Presence WITHOUT production/deployment marks a
# research-only profile.
RESEARCH_TERMS: frozenset[str] = frozenset({
    "published", "publication", "paper", "papers", "arxiv", "novel approach",
    "state of the art", "sota", "benchmark", "thesis", "dissertation",
    "phd research", "conference", "neurips", "icml", "acl", "emnlp", "cvpr",
    "citations", "peer-reviewed", "peer reviewed", "research group",
})

# LLM / framework-recent language. Presence WITHOUT pre-LLM ML depth marks a
# LangChain-only-recent profile (AI shine with no fundamentals underneath).
LLM_RECENT_TERMS: frozenset[str] = frozenset({
    "langchain", "llamaindex", "rag", "retrieval augmented", "vector store",
    "pinecone", "chromadb", "prompt engineering", "prompt template",
    "openai api", "gpt-4", "gpt-3.5", "llm application", "chatbot",
    "agentic", "few-shot prompt",
})

# Pre-LLM ML depth. Its presence rescues a candidate from the LangChain-recent
# gate: it shows fundamentals underneath the LLM shine.
ML_DEPTH_TERMS: frozenset[str] = frozenset({
    "feature engineering", "model training", "trained a model", "gradient",
    "loss function", "cross validation", "hyperparameter", "regression",
    "classification model", "xgboost", "random forest", "neural network",
    "backpropagation", "embedding model", "fine-tuned", "trained on",
    "offline evaluation", "precision recall",
})

# Computer-vision / speech / robotics language. Presence WITHOUT any NLP/IR
# exposure marks a wrong-domain profile.
CV_SPEECH_TERMS: frozenset[str] = frozenset({
    "computer vision", "image classification", "object detection",
    "segmentation", "opencv", "speech recognition", "asr",
    "text to speech", "text-to-speech", "tts", "robotics", "slam", "lidar",
    "pose estimation", "optical flow", "point cloud", "autonomous driving",
})

# NLP / IR exposure. Its presence rescues a candidate from the CV/speech gate.
NLP_IR_TERMS: frozenset[str] = frozenset({
    "nlp", "natural language", "text", "retrieval", "search", "ranking",
    "recommendation", "embeddings", "language model", "information retrieval",
    "semantic", "query", "relevance",
})


# --------------------------------------------------------------------------- #
# 3. Disqualifier multiplier bands (graded, disjoint, JD-wording-ordered)
# --------------------------------------------------------------------------- #
# Multiplicative and graded, NOT hard zeros: a penalized candidate is
# down-weighted, not deleted, so a genuinely strong-but-flawed profile can
# still surface if nothing cleaner exists. Severity mirrors the strength of
# the JD's own "do not want" wording. The three bands are disjoint
# (0.35 / 0.50 / 0.70) so no retuning can invert the severity ordering.

# 0.35x — HEAVIEST. The JD states these flatly and unhedged.
DISQ_SERVICES_ONLY: float = 0.35   # JD: "we will not move forward" (services delivery).
DISQ_RESEARCH_ONLY: float = 0.35   # JD: "we are explicit about this" (research w/o production).

# 0.50x — MODERATE. The JD hedges these.
DISQ_LANGCHAIN_RECENT: float = 0.50  # JD: "we probably won't" (LLM-shine, no ML depth).
DISQ_CV_SPEECH_NO_NLP: float = 0.50  # JD: "you'd be re-learning fundamentals" (wrong domain).

# 0.70x — MILDEST. A soft concern, not a stated exclusion.
DISQ_JOB_HOPPING: float = 0.70       # inferred from tenure, not a JD phrase; lightest touch.

# Detection thresholds. A single stray keyword should not trip a gate, and a
# junior with one short stint is not a job-hopper.
CONSULTING_MIN_HITS: int = 2        # need >=2 consulting cues before we call it services-only.
RESEARCH_MIN_HITS: int = 2          # same guard for research language.
CV_SPEECH_MIN_HITS: int = 2         # same guard for wrong-domain language.
JOB_HOP_MAX_MEAN_TENURE_MONTHS: float = 15.0  # < ~1.25 yr average tenure ...
JOB_HOP_MIN_ROLES: int = 3          # ... across >=3 roles (a pattern, not one short stint).


# --------------------------------------------------------------------------- #
# 4. Fit thresholds (soft) and bounds
# --------------------------------------------------------------------------- #
# Fit is a tie-breaker only: it nudges candidates of similar substance, it
# cannot float a weak profile over a strong one. Hence the tight bounds.
FIT_MULTIPLIER_MIN: float = 0.90
FIT_MULTIPLIER_MAX: float = 1.10

# Experience sweet spot. Pool median YoE is 6.8 (p10 2.2, p90 13.0), so a
# 5-9 band genuinely discriminates rather than matching everyone.
EXPERIENCE_SWEET_MIN: float = 5.0
EXPERIENCE_SWEET_MAX: float = 9.0
EXPERIENCE_NEAR_MIN: float = 3.0    # "adjacent" band: neutral, neither rewarded nor penalized.
EXPERIENCE_NEAR_MAX: float = 12.0

FIT_BONUS_EXPERIENCE_SWEET: float = 0.08   # inside 5-9.
FIT_PENALTY_EXPERIENCE_FAR: float = -0.08  # outside 3-12.
FIT_BONUS_NOTICE: float = 0.03             # notice period within the cutoff below.
FIT_BONUS_LOCATION: float = 0.03           # in a target city, or willing to relocate.

# Notice period the JD prefers; only ~p10 of the pool meets it, so it is a
# real differentiator among otherwise-similar candidates.
NOTICE_PERIOD_CUTOFF_DAYS: int = 30

# Target hiring cities. The challenge JD's hiring location is NOT given in the
# repo, so this is intentionally EMPTY: hardcoding a city we cannot justify
# would be fabrication. The mechanism is live — set this list to the hiring
# city (lowercased) if it becomes known. Until then, `willing_to_relocate`
# carries the location signal on its own.
TARGET_CITIES: frozenset[str] = frozenset()


# --------------------------------------------------------------------------- #
# 5. Behavioral weights and floor
# --------------------------------------------------------------------------- #
# Behavioral is bounded and floored: availability/engagement can down-weight a
# candidate but never delete them, and can only lift them modestly. A great
# builder who is quiet on the platform must not be buried.
BEHAVIORAL_MULTIPLIER_FLOOR: float = 0.50   # hard floor: never worse than half.
BEHAVIORAL_MULTIPLIER_CEIL: float = 1.05    # small upside only.

# Relative weights of the behavioral sub-signals (sum need not be 1; they are
# normalized when combined). Recruiter response and recency dominate because
# they most directly reflect "reachable and active right now".
BEHAVIORAL_WEIGHTS: dict[str, float] = {
    "recruiter_response_rate": 0.35,   # median 0.44; higher = more responsive.
    "recency": 0.30,                   # days since last_active, vs the pool's freshest.
    "open_to_work": 0.15,              # explicit availability flag (35% of pool).
    "saved_by_recruiters": 0.12,       # social proof from other recruiters.
    "github_activity": 0.08,           # ONLY when present; -1 means "no GitHub", treated as absent.
}

# saved_by_recruiters_30d is long-tailed; cap it so a few outliers don't
# dominate the sub-score. GitHub activity is likewise capped.
SAVED_BY_RECRUITERS_CAP: int = 10
GITHUB_ACTIVITY_CAP: float = 20.0
RECENCY_HALFLIFE_DAYS: float = 180.0   # activity older than ~6 months decays toward 0.


# --------------------------------------------------------------------------- #
# 6. Tiered lexicographic encoding
# --------------------------------------------------------------------------- #
# The final score is a single float, but it encodes a strict priority order so
# meaningfully different candidates never collide:
#
#   final = TIER_STEP*tier_rank + BASE_WEIGHT*base_norm + SOFT_WEIGHT*soft_norm
#
# Because BASE_WEIGHT + SOFT_WEIGHT < TIER_STEP, a candidate can never climb
# out of their disqualifier tier on substance alone: clean-tier real builders
# always rank above any penalized profile. Within a tier, base substance
# orders; the soft term (fit x behavioral, normalized) only separates near
# ties. candidate_id ascending is the final, last-resort tie-break.
TIER_STEP: float = 1.00
BASE_WEIGHT: float = 0.90    # base_norm in [0,1] -> contributes [0, 0.90] < TIER_STEP.
SOFT_WEIGHT: float = 0.09    # soft_norm in [0,1] -> contributes [0, 0.09]; pure tie-break band.

# Disqualifier gate value -> tier rank (higher rank = higher tier). Derived
# from the disjoint bands above; clean (1.00) is the top tier.
DISQ_GATE_TO_TIER: dict[float, int] = {
    0.35: 0,   # heaviest disqualifier -> lowest tier.
    0.50: 1,
    0.70: 2,
    1.00: 3,   # clean -> top tier.
}

# Analytic bounds for the soft term (fit x behavioral), used to normalize it
# into [0,1] deterministically, independent of the pool.
SOFT_MIN: float = FIT_MULTIPLIER_MIN * BEHAVIORAL_MULTIPLIER_FLOOR   # 0.90 * 0.50
SOFT_MAX: float = FIT_MULTIPLIER_MAX * BEHAVIORAL_MULTIPLIER_CEIL    # 1.10 * 1.05

# CSV score precision. Enough digits that the encoded order is preserved
# exactly when re-read as text.
SCORE_DECIMALS: int = 6
