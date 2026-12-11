"""Central settings. Every tunable number lives here so it is easy to explain and change."""
import os

from dotenv import load_dotenv

# Read variables from a local .env file (never committed) into the environment.
load_dotenv()

# ---- Upload validation -------------------------------------------------------
MAX_FILE_MB = 20          # reject very large uploads (memory / abuse protection)
MAX_PAGES = 300           # reject absurdly long PDFs

# ---- Chunking ----------------------------------------------------------------
# We approximate tokens with words: 1 English word ~= 1.3 tokens.
# 380 words ~= 500 tokens, which also fits the embedding model's 512-token limit.
CHUNK_WORDS = 380
OVERLAP_WORDS = 60        # ~80 tokens shared between neighbouring chunks

# ---- Embeddings ----------------------------------------------------------------
# bge-small-en-v1.5: small (~130 MB), runs on CPU, accepts 512 tokens per input.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# bge models are trained to put this instruction before *queries* (not passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- Retrieval -----------------------------------------------------------------
TOP_K = 4                 # how many passages we send to Gemini at most
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.55"))  # below this = "not relevant"

# ---- LLM -----------------------------------------------------------------------
# Which LLM answers the question: "gemini" (cloud, default) or "ollama" (local Llama).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_TIMEOUT = 180      # seconds; a local model on CPU can be slow
USE_OLLAMA = LLM_PROVIDER == "ollama"
ACTIVE_MODEL = f"ollama/{OLLAMA_MODEL}" if USE_OLLAMA else GEMINI_MODEL
NOT_FOUND = "Not found in document."


def get_api_key() -> str | None:
    """Return the Gemini key from the environment, or None. Never print or log it."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None
