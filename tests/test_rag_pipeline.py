import unittest
import os
from pathlib import Path

from src.document_loader import load_pdf_directory
from src.chunker import chunk_documents
from src.vector_store import PolicyVectorStore
from src.bm25_retriever import BM25Retriever
from src.vector_retriever import VectorRetriever
from src.hybrid_retriever import HybridRetriever
from src.memory import ConversationMemory
from src.query_rewriter import QueryRewriter
from src.generator import GroundedAnswerGenerator
from scripts.create_sample_policies import generate_sample_policies
import config


class TestRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Ensure sample policies exist and index them once for all tests."""
        generate_sample_policies()

        docs = load_pdf_directory(str(config.DATA_DIR))
        cls.chunks = chunk_documents(docs)

        cls.vector_store = PolicyVectorStore()
        cls.vector_store.index_chunks(cls.chunks)

        cls.bm25_retriever = BM25Retriever()
        cls.bm25_retriever.build_index(cls.chunks)

        cls.vector_retriever = VectorRetriever(cls.vector_store)
        cls.hybrid_retriever = HybridRetriever(cls.bm25_retriever, cls.vector_retriever)
        cls.query_rewriter = QueryRewriter()
        cls.generator = GroundedAnswerGenerator()

    def test_01_direct_query(self):
        """Test 1 — Direct Query: 'What is the annual leave policy?'"""
        query = "What is the annual leave policy?"
        retrieval_res = self.hybrid_retriever.retrieve(query)
        top_chunks = retrieval_res["final_chunks"]

        self.assertTrue(len(top_chunks) > 0)
        sources = [res.chunk.source for res in top_chunks]
        self.assertIn("employee_leave_policy.pdf", sources)

        if config.GROQ_API_KEY:
            gen_res = self.generator.generate_answer(query, top_chunks)
            self.assertFalse(gen_res["low_confidence"])
            self.assertIn("20", gen_res["answer"])

    def test_02_self_contained_query_no_rewrite(self):
        """Test 4 & Section 38 — Self-contained Query: 'What is the travel reimbursement policy?' should NOT rewrite."""
        query = "What is the travel reimbursement policy?"
        history_str = "User: Hello\nAssistant: How can I help you today?"

        rewritten_query, needs_rewrite = self.query_rewriter.rewrite_query_if_needed(query, history_str)

        self.assertFalse(needs_rewrite)
        self.assertEqual(rewritten_query.strip(), query.strip())

    def test_03_followup_query_rewrite(self):
        """Test 2 — Follow-up Query: 'What about contractors?' after leave policy question."""
        if not config.GROQ_API_KEY:
            self.skipTest("GROQ_API_KEY not configured for LLM tests.")

        history_str = "User: What is the annual leave policy?\nAssistant: Employees receive 20 days of annual leave per year."
        current_query = "What about contractors?"

        rewritten_query, needs_rewrite = self.query_rewriter.rewrite_query_if_needed(current_query, history_str)

        self.assertTrue(needs_rewrite)
        self.assertIn("contractor", rewritten_query.lower())
        self.assertIn("leave", rewritten_query.lower())

    def test_04_pronoun_context_rewrite(self):
        """Test 3 — Follow-up with pronoun: 'Does that apply during probation?' after remote work question."""
        if not config.GROQ_API_KEY:
            self.skipTest("GROQ_API_KEY not configured for LLM tests.")

        history_str = "User: How many days can employees work remotely?\nAssistant: Full-time employees can work remotely up to 3 days per week."
        current_query = "Does that apply during probation?"

        rewritten_query, needs_rewrite = self.query_rewriter.rewrite_query_if_needed(current_query, history_str)

        self.assertTrue(needs_rewrite)
        self.assertIn("remote", rewritten_query.lower())
        self.assertIn("probation", rewritten_query.lower())

    def test_05_exact_keyword_retrieval(self):
        """Test 5 & Section 39 — Exact Keyword Retrieval: 'What is the reimbursement limit for meals?'"""
        query = "What is the reimbursement limit for meals?"
        retrieval_res = self.hybrid_retriever.retrieve(query)
        top_chunks = retrieval_res["final_chunks"]

        self.assertTrue(len(top_chunks) > 0)
        sources = [res.chunk.source for res in top_chunks]
        self.assertIn("expense_policy.pdf", sources)

    def test_06_semantic_retrieval(self):
        """Test 6 & Section 40 — Semantic Retrieval: 'Can employees work from home during their initial employment period?'"""
        query = "Can employees work from home during their initial employment period?"
        retrieval_res = self.hybrid_retriever.retrieve(query)
        top_chunks = retrieval_res["final_chunks"]

        self.assertTrue(len(top_chunks) > 0)
        # Should retrieve remote work policy which mentions probation period
        retrieved_texts = " ".join([res.chunk.content for res in top_chunks])
        self.assertIn("probation", retrieved_texts.lower())

    def test_07_no_answer_insufficient_context(self):
        """Test 7 & Section 41 — No-Answer Test: 'What is the company's cryptocurrency investment policy?'"""
        query = "What is the company's cryptocurrency investment policy?"
        retrieval_res = self.hybrid_retriever.retrieve(query)
        top_chunks = retrieval_res["final_chunks"]

        gen_res = self.generator.generate_answer(query, top_chunks)

        # Either reranker scores are below threshold or LLM identifies missing evidence
        self.assertTrue(
            gen_res["low_confidence"]
            or "sufficient information" in gen_res["answer"].lower()
            or "could not find" in gen_res["answer"].lower()
        )

    def test_08_policy_conflict_detection(self):
        """Test 8 & Section 42 — Conflict Test: 'How many days per week can employees work remotely?'"""
        query = "How many days per week can employees work remotely?"
        retrieval_res = self.hybrid_retriever.retrieve(query)
        top_chunks = retrieval_res["final_chunks"]

        # Should retrieve both remote_work_policy.pdf (3 days) and hr_policy_addendum.pdf (2 days)
        sources = [res.chunk.source for res in top_chunks]
        self.assertIn("remote_work_policy.pdf", sources)
        self.assertIn("hr_policy_addendum.pdf", sources)

        if config.GROQ_API_KEY:
            gen_res = self.generator.generate_answer(query, top_chunks)
            answer_lower = gen_res["answer"].lower()
            # Should mention conflict or cite both 3 days and 2 days
            self.assertTrue("conflict" in answer_lower or ("3" in answer_lower and "2" in answer_lower))

    def test_09_txt_file_loading(self):
        """Test loading and indexing plain .txt policy files."""
        txt_path = config.DATA_DIR / "sample_policy.txt"
        txt_path.write_text("Security Policy: All employees must enable Two-Factor Authentication (2FA).", encoding="utf-8")

        try:
            from src.document_loader import load_document
            docs = load_document(str(txt_path))
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["source"], "sample_policy.txt")
            self.assertEqual(docs[0].metadata["page"], 1)
            self.assertIn("Two-Factor Authentication", docs[0].page_content)
        finally:
            if txt_path.exists():
                txt_path.unlink()


if __name__ == "__main__":
    unittest.main()

