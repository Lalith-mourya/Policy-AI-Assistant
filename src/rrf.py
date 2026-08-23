import logging
from typing import List, Dict
from src.schemas import RetrievalResult, PolicyChunk
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    bm25_results: List[RetrievalResult],
    vector_results: List[RetrievalResult],
    rrf_k: int = 60,
    top_k: int = config.RRF_TOP_K,
) -> List[RetrievalResult]:
    """
    Combines ranked retrieval lists from BM25 and Vector search using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_Score(d) = sum_{r in Retrievers} (1 / (rrf_k + rank_r(d)))

    Args:
        bm25_results: Ranked results from BM25 retriever (1-indexed ranks).
        vector_results: Ranked results from Vector retriever (1-indexed ranks).
        rrf_k: Smoothing constant added to rank in the denominator (default 60).
        top_k: Number of combined candidates to return.

    Returns:
        List of RetrievalResult objects ordered by RRF score descending.
    """
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, PolicyChunk] = {}

    # Accumulate scores from BM25 results
    for res in bm25_results:
        cid = res.chunk.chunk_id
        chunk_map[cid] = res.chunk
        rank = res.rank
        score = 1.0 / (rrf_k + rank)
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

    # Accumulate scores from Vector results
    for res in vector_results:
        cid = res.chunk.chunk_id
        chunk_map[cid] = res.chunk
        rank = res.rank
        score = 1.0 / (rrf_k + rank)
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

    # Sort chunks by accumulated RRF score descending
    sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    rrf_results = []
    for rank, cid in enumerate(sorted_chunk_ids[:top_k], start=1):
        rrf_results.append(
            RetrievalResult(
                chunk=chunk_map[cid],
                score=rrf_scores[cid],
                rank=rank,
                retriever_type="RRF",
            )
        )

    logger.info(
        f"RRF combined {len(bm25_results)} BM25 results and {len(vector_results)} Vector results "
        f"into top {len(rrf_results)} candidates."
    )
    return rrf_results
