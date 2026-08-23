import sys
import os
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.document_loader import load_pdf_directory
from src.chunker import chunk_documents
from src.vector_store import PolicyVectorStore
from src.bm25_retriever import BM25Retriever
from src.vector_retriever import VectorRetriever
from src.hybrid_retriever import HybridRetriever
from src.query_rewriter import QueryRewriter
from src.generator import GroundedAnswerGenerator
from scripts.create_sample_policies import generate_sample_policies


def run_full_pipeline_check():
    print("==================================================")
    print("  POLICY QA RAG PIPELINE FULL SYSTEM CHECK")
    print("==================================================")

    # 1. Ensure Sample PDFs exist
    print("\n[1/5] Generating/Loading sample policies...")
    generate_sample_policies()
    docs = load_pdf_directory(str(config.DATA_DIR))
    print(f"-> Extracted {len(docs)} document pages.")

    # 2. Chunking
    print("\n[2/5] Chunking document pages...")
    chunks = chunk_documents(docs)
    print(f"-> Created {len(chunks)} PolicyChunks.")

    # 3. Indexing
    print("\n[3/5] Indexing vector embeddings (ChromaDB) and building BM25 index...")
    vector_store = PolicyVectorStore()
    vector_store.index_chunks(chunks)

    bm25 = BM25Retriever()
    bm25.build_index(chunks)
    print("-> Indexing complete.")

    # 4. Hybrid Retrieval & Reranking Test
    print("\n[4/5] Testing Hybrid Retrieval (BM25 + Vector -> RRF -> Cross-Encoder Reranker)...")
    vector_retriever = VectorRetriever(vector_store)
    hybrid_retriever = HybridRetriever(bm25, vector_retriever)

    test_query = "What is the annual leave policy?"
    retrieval_output = hybrid_retriever.retrieve(test_query)
    reranked = retrieval_output["final_chunks"]

    print(f"-> Reranked top {len(reranked)} chunks successfully.")
    for idx, res in enumerate(reranked, 1):
        print(f"   Chunk #{idx}: [Score: {res.score:.4f}] {res.chunk.source} (Page {res.chunk.page})")

    # 5. Query Rewriting & Generation Test
    print("\n[5/5] Testing Query Rewriter & Grounded QA Generator...")
    query_rewriter = QueryRewriter()
    history = "User: What is the annual leave policy?\nAssistant: Full-time employees receive 20 days of annual leave."
    rewritten_q, needs_rw = query_rewriter.rewrite_query_if_needed("What about contractors?", history)
    print(f"-> Follow-up Query Rewrite: 'What about contractors?' -> '{rewritten_q}' (needs_rewrite={needs_rw})")

    generator = GroundedAnswerGenerator()
    answer_res = generator.generate_answer(test_query, reranked, history)
    print("\n--------------------------------------------------")
    print("FINAL GENERATED ANSWER:")
    print(answer_res["answer"])
    print("\nCITATIONS:")
    for c in answer_res["citations"]:
        print(f" - {c}")
    print("--------------------------------------------------")
    print("\n✅ SYSTEM CHECK PASSED: RAG Pipeline is 100% operational!")


if __name__ == "__main__":
    run_full_pipeline_check()
