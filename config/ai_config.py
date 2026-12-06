"""Tunable parameters of the AI pipeline, in one place.

Only values someone may want to tune live here (models, limits, thresholds).
Logic-bound constants (e.g. PromptGuard's SUSPICIOUS_PATTERNS) stay in their modules.
"""

# --- Models (AI/openaiclient.py) ---
CHAT_MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"

# --- Step 1: PromptGuard (AI/promptguard.py) ---
# Longer requests are rejected before any LLM call.
MAX_INPUT_LENGTH = 4000

# --- Step 3: PolicyMatcher (AI/policymatcher.py) ---
# Nearest chunks fetched from each policy collection.
N_RESULTS = 5
# Cheap pre-filter before the LLM: fragments below this cosine similarity are dropped
# without asking the model. Kept low on purpose (text-embedding-3-small rarely goes
# above ~0.6 even for good matches) - it only removes obvious noise. Tune on real data.
MIN_SIMILARITY = 0.2
# Fragments the LLM scores below this (0-100) do not go to the reply prompt.
MIN_RELEVANCE = 50

# --- Document ingestion: DocumentNormalizer (AI/documentnormalizer.py) ---
# Lines sent to the LLM in one heading-detection window.
WINDOW_LINES = 300
# Longest heading label kept as written; longer ones are cut.
MAX_LABEL_CHARS = 120
