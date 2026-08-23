import os
import sys
import logging
from typing import List
from sentence_transformers import CrossEncoder
from src.schemas import RetrievalResult
import config

os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from transformers.utils import logging as tf_logging
    tf_logging.disable_progress_bar()
except Exception:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DummyStream:
    """Safe no-op stream to catch tqdm and transformers progress bar output on Windows inside Streamlit."""
    def write(self, *args, **kwargs):
        pass
    def flush(self, *args, **kwargs):
        pass
    def isatty(self, *args, **kwargs):
        return False


_reranker_instance = None


def get_reranker_model(model_name: str = config.RERANKER_MODEL) -> CrossEncoder:
    """Returns a cached CrossEncoder instance safely suppressing stream flush errors."""
    global _reranker_instance
    if _reranker_instance is None:
        logger.info(f"Loading CrossEncoder reranker model: {model_name}")
        old_stderr = sys.stderr
        old_stdout = sys.stdout
        sys.stderr = DummyStream()
        sys.stdout = DummyStream()
        try:
            _reranker_instance = CrossEncoder(model_name)
        finally:
            sys.stderr = old_stderr
            sys.stdout = old_stdout
    return _reranker_instance


class Reranker:
    """Reranks candidate chunks using a Cross-Encoder model."""

    def __init__(self, model_name: str = config.RERANKER_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = get_reranker_model(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: int = config.FINAL_CONTEXT_K,
    ) -> List[RetrievalResult]:
        """
        Scores and ranks candidate chunks against the query.
        Returns top_k RetrievalResult objects sorted by reranker score descending.
        """
        if not candidates:
            return []

        # Prepare (query, chunk_content) pairs
        pairs = [(query, res.chunk.content) for res in candidates]

        # Predict relevance scores with Stream redirection safety
        old_stderr = sys.stderr
        old_stdout = sys.stdout
        sys.stderr = DummyStream()
        sys.stdout = DummyStream()
        try:
            scores = self.model.predict(pairs, show_progress_bar=False)
        finally:
            sys.stderr = old_stderr
            sys.stdout = old_stdout

        # Attach reranker scores
        reranked_candidates = []
        for res, score in zip(candidates, scores):
            reranked_candidates.append(
                RetrievalResult(
                    chunk=res.chunk,
                    score=float(score),
                    rank=0,
                    retriever_type="reranker",
                )
            )

        # Sort descending by score
        reranked_candidates.sort(key=lambda x: x.score, reverse=True)

        # Assign final ranks
        final_results = []
        for rank, res in enumerate(reranked_candidates[:top_k], start=1):
            res.rank = rank
            final_results.append(res)

        logger.info(
            f"Reranked {len(candidates)} candidates down to top {len(final_results)} chunks. "
            f"Top score: {final_results[0].score:.4f} if results else N/A"
        )
        return final_results
