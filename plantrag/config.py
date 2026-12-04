"""Paths and constants in one place.

Everything is relative to the project folder, so the same code runs on Colab (project folder on Drive)
and on a normal PC. Override with environment variables if you keep the data elsewhere:
  PLANTATION_DATA  folder holding raw/, parsed/, parsed_clean/, chunks/, chroma/   (default: <project>/data)
  GOLDEN_SET       path to the golden-set CSV                                     (default: eval/golden_set_v2.csv)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PLANTATION_DATA", ROOT / "data"))
RAW, PARSED, CLEAN, CHUNKS, CHROMA = (DATA / d for d in ("raw", "parsed", "parsed_clean", "chunks", "chroma"))
EVAL = ROOT / "eval"
GOLDEN = Path(os.environ.get("GOLDEN_SET", EVAL / "golden_set_v2.csv"))

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_CHUNK = 1200
POOL = 100          # how many results each retriever keeps
KS = (1, 3, 5, 10)  # the k values we report recall at

# the answer-writing model (Gemini free tier) and where its replies are saved; data/ is not in git
LLM_MODEL = os.environ.get("PLANTATION_LLM", "gemini-3.5-flash-lite")
LLM_CACHE = DATA / "llm_cache"

# company ids used everywhere (file names, chunk ids, golden-set evidence) and the names a question may use
ALIASES = {
    "klk_2025": ["klk", "kuala lumpur kepong"],
    "ioi_2025": ["ioi"],
    "sdguthrie_2025": ["sd guthrie", "sime darby plantation"],
}
