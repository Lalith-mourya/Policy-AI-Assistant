import logging
from typing import List, Dict, Any
from src.schemas import RetrievalResult
from src.bm25_retriever import BM25Retriever
from src.vector_retriever import VectorRetriever
from src.rrf import reciprocal_rank_fusion
from src.reranker import Reranker
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Coordinates Hybrid Retrieval Pipeline:
    Query -> BM25 + Vector -> RRF -> Reranker -> Top 5 Chunks
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        reranker: Reranker = None,
    ):
        self.bm25_retriever = bm25_retriever
        self.vector_retriever = vector_retriever
        self.reranker = reranker or Reranker()

    def retrieve(self, query: str) -> Dict[str, Any]:
        """
        Executes hybrid retrieval flow for final standalone query.

        Returns dictionary containing:
        - 'final_chunks': List[RetrievalResult] (Top K reranked chunks)
        - 'bm25_results': List[RetrievalResult]
        - 'vector_results': List[RetrievalResult]
        - 'rrf_results': List[RetrievalResult]
        - 'reranked_results': List[RetrievalResult]
        """
        logger.info(f"Starting hybrid retrieval for query: '{query}'")

        # 1. BM25 Retrieval
        bm25_tuples = self.bm25_retriever.search(query, top_k=config.BM25_TOP_K)
        bm25_results = []
        for rank, (chunk, score) in enumerate(bm25_tuples, start=1):
            bm25_results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(score),
                    rank=rank,
                    retriever_type="BM25",
                )
            )

        # 2. Vector Search Retrieval
        vector_results = self.vector_retriever.retrieve(query, top_k=config.VECTOR_TOP_K)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_results = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            vector_results=vector_results,
            top_k=config.RRF_TOP_K,
        )

        # 4. Reranking
        reranked_results = self.reranker.rerank(
            query=query,
            candidates=rrf_results,
            top_k=config.FINAL_CONTEXT_K,
        )

        return {
            "final_chunks": reranked_results,
            "bm25_results": bm25_results,
            "vector_results": vector_results,
            "rrf_results": rrf_results,
            "reranked_results": reranked_results,
        }
