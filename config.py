import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

# Disable tqdm and huggingface progress bars to prevent Windows stderr flush errors inside Streamlit
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Patch sys.stderr.flush and sys.stdout.flush to suppress Windows OSError: [Errno 22]
def _make_safe_flush(stream):
    if stream is None:
        return lambda: None
    orig_flush = getattr(stream, "flush", None)
    def safe_flush():
        try:
            if orig_flush:
                orig_flush()
        except Exception:
            pass
    return safe_flush

if hasattr(sys, "stderr") and sys.stderr is not None:
    sys.stderr.flush = _make_safe_flush(sys.stderr)

if hasattr(sys, "stdout") and sys.stdout is not None:
    sys.stdout.flush = _make_safe_flush(sys.stdout)

# Patch tqdm status_printer to prevent any stream flushing attempt
try:
    import tqdm
    import tqdm.std
    tqdm.std.tqdm.status_printer = staticmethod(lambda file: lambda s: None)
except Exception:
    pass

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "policies"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
INDEXES_DIR = STORAGE_DIR / "indexes"

# Ensure necessary directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
INDEXES_DIR.mkdir(parents=True, exist_ok=True)

# LLM Configuration (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/compound-mini")

# Embedding & Reranker Model Configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Retrieval Parameters
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", "10"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "10"))
RRF_TOP_K = int(os.getenv("RRF_TOP_K", "20"))
FINAL_CONTEXT_K = int(os.getenv("FINAL_CONTEXT_K", "5"))

# Confidence Threshold for Reranker (Score below which context is deemed low confidence)
RERANKER_THRESHOLD = float(os.getenv("RERANKER_THRESHOLD", "-12.0"))

# Document Processing & Chunking Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Conversation Memory Configuration
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))
