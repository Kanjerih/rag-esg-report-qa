"""
single source of truth for paths, model names, and tunable knobs.
learned this pattern from the fraud detection project -- scattering
these values across files makes them impossible to change confidently.
"""
import os
from pathlib import Path

# --- paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
INDEX_DIR = ROOT_DIR / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_PATH = INDEX_DIR / "chunks.json"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"

# --- chunking ---
CHUNK_SIZE_WORDS = 250
CHUNK_OVERLAP_WORDS = 50

# --- embeddings ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- retrieval ---
DEFAULT_TOP_K = 5
BALANCED_K_PER_SOURCE = 2

# known companies in this dataset -- mapping recognizable words in a
# question to a distinctive substring of the actual filename. update
# this whenever a new report is added to data/raw/
COMPANY_ALIASES = {
    "sasol": "SASOL",
    "tongaat": "2021ESG",
    "absa": "Absa",
    "clicks": "Clicks",
    "implats": "ESG-spreads",
    "zimplats": "ESG-spreads",
    "pick n pay": "picknpay",
    "picknpay": "picknpay",
    "distell": "DISTELL",
}

# --- generation ---
ANTHROPIC_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 500
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")  # set this in your environment, never hardcode it
