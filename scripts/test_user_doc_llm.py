import sys
import os
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.document_loader import load_document
from src.chunker import chunk_documents
from src.vector_store import PolicyVectorStore
from src.bm25_retriever import BM25Retriever
from src.vector_retriever import VectorRetriever
from src.hybrid_retriever import HybridRetriever
from src.query_rewriter import QueryRewriter
from src.generator import GroundedAnswerGenerator


def test_user_document_rag():
    print("=" * 60)
    print("  TESTING USER INPUT DOCUMENT WITH RAG & LLM RESPONSE")
    print("=" * 60)

    doc_path = config.DATA_DIR / "acme_leave_policy.txt"
    print(f"\n[1] Loading user document from: {doc_path.name}")
    docs = load_document(str(doc_path))
    print(f"    -> Extracted {len(docs)} document segment.")

    print("\n[2] Chunking text into PolicyChunks...")
    chunks = chunk_documents(docs)
    print(f"    -> Created {len(chunks)} chunk(s).")
    for i, c in enumerate(chunks, 1):
        print(f"       Chunk #{i}: ID={c.chunk_id}, Source={c.source}, Length={len(c.content)} chars")

    print("\n[3] Building Vector Embeddings (ChromaDB) & BM25 Index...")
    vector_store = PolicyVectorStore()
    vector_store.index_chunks(chunks)

    bm25 = BM25Retriever()
    bm25.build_index(chunks)

    vector_retriever = VectorRetriever(vector_store)
    hybrid_retriever = HybridRetriever(bm25, vector_retriever)

    # Test Query 1: Direct Query
    test_query_1 = "How many days of annual leave and sick leave are full-time employees entitled to?"
    print(f"\n[4] Executing Hybrid Retrieval & Cross-Encoder Reranking for Query 1:\n    '{test_query_1}'")
    retrieval_output = hybrid_retriever.retrieve(test_query_1)
    reranked = retrieval_output["final_chunks"]

    print(f"    -> Top Reranked Candidate Chunks (Count: {len(reranked)}):")
    for rank, res in enumerate(reranked, 1):
        print(f"       #{rank} [Reranker Score: {res.score:.4f}] {res.chunk.source} (Page {res.chunk.page})")

    # Query Rewriter Test
    query_rewriter = QueryRewriter()
    history = "User: How many days of annual leave are full-time employees entitled to?\nAssistant: Full-time employees receive 20 working days of annual leave."
    rewritten_q, needs_rw = query_rewriter.rewrite_query_if_needed("What about contractors?", history)
    print(f"\n[5] Testing Query Rewriter:")
    print(f"    History: {history}")
    print(f"    Current Query: 'What about contractors?'")
    print(f"    Rewritten Standalone Query: '{rewritten_q}' (needs_rewrite={needs_rw})")

    # LLM Answer Generation
    print("\n[6] Generating Grounded Answer with Groq LLM...")
    generator = GroundedAnswerGenerator()
    answer_res = generator.generate_answer(test_query_1, reranked)

    print("\n" + "=" * 60)
    print("  LLM RESPONSE OUTPUT FROM GROQ:")
    print("=" * 60)
    # Print answer safely for windows terminal encoding
    safe_answer = answer_res["answer"].encode("ascii", "replace").decode()
    print(safe_answer)
    print("\n  RETRIEVED CITATIONS:")
    for cite in answer_res["citations"]:
        safe_cite = str(cite).encode("ascii", "replace").decode()
        print(f"   - {safe_cite}")
    print("=" * 60)


if __name__ == "__main__":
    test_user_document_rag()
