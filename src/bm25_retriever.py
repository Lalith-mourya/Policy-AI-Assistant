import re
import pickle
import logging
from typing import List, Tuple
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.schemas import PolicyChunk
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def tokenize_text(text: str) -> List[str]:
    """
    Lowercases and splits text into word tokens using regex.
    Preserves numbers, hyphenated policy terms (e.g. L3, WFH, Grade-B).
    """
    return re.findall(r"\b\w+(?:-\w+)*\b", text.lower())


class BM25Retriever:
    """
    Lexical BM25 retriever built using rank_bm25.
    Operates over the exact same PolicyChunk items as ChromaDB.
    """

    def __init__(self, index_file: Path = config.INDEXES_DIR / "bm25.pkl"):
        self.index_file = Path(index_file)
        self.bm25: BM25Okapi = None
        self.chunks: List[PolicyChunk] = []

    def build_index(self, chunks: List[PolicyChunk]) -> None:
        """
        Tokenizes all chunks and builds BM25 index.
        """
        self.chunks = chunks
        if not chunks:
            self.bm25 = None
            logger.warning("No chunks provided to build BM25 index.")
            return

        corpus_tokens = [tokenize_text(chunk.content) for chunk in chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        # Save to disk
        self.save_index()
        logger.info(f"Successfully built BM25 index over {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = config.BM25_TOP_K) -> List[Tuple[PolicyChunk, float]]:
        """
        Performs BM25 search for given query.
        Returns list of (PolicyChunk, bm25_score) tuples sorted by relevance score descending.
        """
        if not self.bm25 or not self.chunks:
            logger.warning("BM25 index is empty.")
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Pair chunks with scores
        chunk_scores = list(zip(self.chunks, scores))
        # Filter out 0 scores if desired, or sort all
        sorted_results = sorted(chunk_scores, key=lambda x: x[1], reverse=True)

        return sorted_results[:top_k]

    def save_index(self) -> None:
        """Saves BM25 index state and chunk list to pickle file."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_file, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)

    def load_index(self) -> bool:
        """Loads BM25 index state from disk if available."""
        if not self.index_file.exists():
            return False
        try:
            with open(self.index_file, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data.get("bm25")
                self.chunks = data.get("chunks", [])
            logger.info(f"Loaded BM25 index with {len(self.chunks)} chunks.")
            return True
        except Exception as e:
            logger.error(f"Error loading BM25 index: {e}")
            return False

    def clear(self) -> None:
        """Clears the in-memory and on-disk BM25 index."""
        self.bm25 = None
        self.chunks = []
        if self.index_file.exists():
            try:
                self.index_file.unlink()
            except Exception as e:
                logger.error(f"Error removing BM25 index file: {e}")
