import logging
from typing import List
from src.schemas import RetrievalResult
from src.vector_store import PolicyVectorStore
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorRetriever:
    """Wrapper around PolicyVectorStore returning structured RetrievalResult items."""

    def __init__(self, vector_store: PolicyVectorStore):
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = config.VECTOR_TOP_K) -> List[RetrievalResult]:
        """
        Retrieves top_k chunks using semantic vector search.
        """
        results = self.vector_store.search(query=query, top_k=top_k)
        retrieval_results = []
        for rank, (chunk, score) in enumerate(results, start=1):
            retrieval_results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    retriever_type="vector",
                )
            )
        logger.info(f"Vector search retrieved {len(retrieval_results)} results for query: '{query}'")
        return retrieval_results
