# Conversational Company Policy RAG System

An interview-ready, production-grade **Conversational Company Policy RAG (Retrieval-Augmented Generation) System** built with Streamlit, LangChain, ChromaDB, BM25, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and Groq-hosted LLMs.

---

## 1. Project Overview

The **Conversational Company Policy RAG System** enables employees and HR managers to upload company policy documents in **PDF** or **TXT** formats (e.g., Leave Policy, Remote Work Policy, Expense & Travel Policy) and converse with them naturally.

The system features:
- **Hybrid Retrieval**: Combines exact lexical term matching (BM25) with dense semantic search (ChromaDB).
- **Reciprocal Rank Fusion (RRF)**: Merges sparse and dense search rankings seamlessly.
- **Cross-Encoder Reranking**: Re-scores candidate chunks for optimal precision before context construction.
- **Context-Aware Query Rewriting**: Detects context-dependent follow-up queries (e.g., *"What about contractors?"*) and rewrites them into standalone retrieval queries.
- **Grounded Answer Generation & Citations**: Answers are strictly grounded in policy context with exact document name and page number citations.
- **Safety & Refusal Mechanisms**: Refuses to hallucinate policies when evidence is insufficient and surfaces policy conflicts across documents.

---

## 2. Problem Statement

In enterprise environments, company policies are scattered across long, dense PDF documents. Employees frequently face challenges:
1. **Time-consuming Search**: Manually scanning dozens of pages for specific rules (e.g., meal reimbursement limits, probation restrictions).
2. **Exact vs. Semantic Terminology Mismatch**: Keyword search misses semantic equivalents (e.g., searching *"work from home"* when the policy uses *"remote work"*), while vector search alone can fail on exact policy codes, grade levels, or section numbers (e.g., *"Grade B"*, *"L3"*, *"Section 4.2"*).
3. **Conversational Disconnect**: Standard search engines fail when users ask follow-up questions referencing previous answers (e.g., *"Does that apply during probation?"*).
4. **Hallucination Risk**: Off-the-shelf LLMs risk inventing company policies or fabricating page numbers.

---

## 3. Solution

This application implements a complete multi-stage RAG architecture that bridges keyword precision, semantic intelligence, conversational memory, and strict citation grounding.

```text
                                COMPANY POLICY PDFs
                                         │
                                         ▼
                                  PyPDFLoader
                                         │
                                         ▼
                                Text Extraction
                                         │
                                         ▼
                         RecursiveCharacterTextSplitter
                                         │
                                         ▼
                                  Document Chunks
                                         │
                                ┌────────┴────────┐
                                ▼                 ▼
                           BM25 Index        Embedding Model
                                │                 │
                                │                 ▼
                                │             Vector DB
                                │                 │
                                └────────┬────────┘
                                         │
                                         │
                                   USER QUERY
                                         │
                                         ▼
                            Conversation History
                                         │
                                         ▼
                              Query Understanding
                                         │
                                ┌────────┴────────┐
                                │                 │
                           Self-contained?    Context-dependent?
                                │                 │
                                │                 ▼
                                │          Query Rewriter
                                │                 │
                                │                 ▼
                                └────────┬────────┘
                                         │
                                         ▼
                                   Final Query
                                         │
                                ┌────────┴────────┐
                                ▼                 ▼
                              BM25            Vector Search
                                │                 │
                                └────────┬────────┘
                                         ▼
                                        RRF
                                         │
                                         ▼
                                 Top 15–20 Candidates
                                         │
                                         ▼
                                     Reranker
                                         │
                                         ▼
                                     Top 5 Chunks
                                         │
                                         ▼
                              Context Construction
                                         │
                                         ▼
                                     Groq LLM
                                         │
                                         ▼
                                Grounded Answer
                                         │
                                         ▼
                                Source Citations
                                         │
                                         ▼
                             Conversation History
```

---

## 4. Why Architecture & Design Decisions Were Made

### Why Hybrid Retrieval?
- **BM25 (Lexical Retrieval)**: Captures exact company terminology, code designations, section numbers, acronyms, and numeric boundaries (e.g., `Grade B`, `WFH`, `Section 4.2`, `15 days`).
- **Vector Search (Semantic Retrieval)**: Captures conceptual meaning, synonyms, and phrasing variations (e.g., mapping *"initial employment period"* to *"probation period"*).
- **Combination**: Neither vector nor lexical search alone is sufficient for enterprise policy documents. Hybrid retrieval guarantees high recall.

### Why Reciprocal Rank Fusion (RRF)?
RRF combines rankings from different retrieval strategies without needing score normalization:
\[
\text{RRF Score}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
\]
RRF ensures that chunks appearing near the top of *either* BM25 or Vector search receive elevated priority.

### Why Reranking?
Initial hybrid retrieval prioritizes **recall** (fetching 15–20 candidates). A Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) performs full self-attention over the `(Query, Candidate Chunk)` pairs, optimizing for **precision** and passing only the top 5 most relevant chunks to the LLM.

### Why Query Rewriting?
In human conversation, follow-up questions often lack explicit subjects (e.g., *"What about contractors?"* or *"Does that apply during probation?"*). Passing these incomplete queries directly to a vector database leads to retrieval failure. The Query Rewriter uses the conversation history to resolve pronouns and implicit subjects into a standalone query **before** retrieval occurs.

### Why Source Citations?
To ensure traceability, auditability, and user trust, every answer cites the exact document source and page number extracted directly from document chunk metadata rather than relying on the LLM to invent them.

---

## 5. Technical Stack

- **Frontend**: Streamlit
- **RAG Framework**: LangChain (current stable APIs)
- **Vector DB**: ChromaDB (persistent local storage)
- **Lexical Index**: `rank_bm25` (BM25Okapi)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face)
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (Hugging Face)
- **LLM Provider**: Groq (`llama-3.3-70b-versatile`)
- **PDF Extraction**: `PyPDFLoader` (`pypdf`)

---

## 6. Installation & Setup

### Prerequisites
- Python 3.11 or 3.12 (Python 3.14 compatible)
- Free Groq API Key ([https://console.groq.com/](https://console.groq.com/))

### Installation

1. Clone or navigate to the project directory:
   ```bash
   cd c:\Users\lalit\Desktop\PolicyQA
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure Environment Variables:
   Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   Set your `GROQ_API_KEY`:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

4. Generate Sample Policy PDFs:
   ```bash
   python scripts/create_sample_policies.py
   ```

---

## 7. Running the Application & Tests

### Run Automated Integration Tests
```bash
python -m unittest tests/test_rag_pipeline.py
```

### Launch Streamlit Web UI
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 8. Verified Test Scenarios

The system has been verified against 8 comprehensive test scenarios:
1. **Direct Query**: *"What is the annual leave policy?"* -> Retrieves leave policy chunks & generates grounded answer.
2. **Follow-up Query Rewriting**: *"What about contractors?"* -> Rewrites to *"What is the annual leave policy for contractors?"*.
3. **Pronoun Resolution**: *"Does that apply during probation?"* -> Resolves *"that"* to remote work policy.
4. **Self-Contained Query**: *"What is the travel reimbursement policy?"* -> Verified `needs_rewrite = False`.
5. **Exact Keyword Retrieval**: *"What is the reimbursement limit for meals?"* -> BM25 retrieves $50 / 5,000 INR meal limit.
6. **Semantic Retrieval**: *"Can employees work from home during their initial employment period?"* -> Maps to probation remote work rules.
7. **No-Answer Refusal**: *"What is the company's cryptocurrency investment policy?"* -> Safely returns insufficient context refusal.
8. **Policy Conflict Surface**: *"How many days per week can employees work remotely?"* -> Surfaces conflict between Remote Work Policy (3 days) and HR Addendum (2 days) with dual citations.

---

## 9. Limitations

- **Document Parsing**: Complex multi-column PDFs or scanned images without OCR may lose layout context.
- **Reranker Score Calibration**: Fixed score thresholds may require domain-specific tuning based on document density.
- **LLM Hallucination Risk**: While strict grounding prompts minimize ungrounded claims, LLM outputs should be verified against cited pages.
- **Query Rewrite Intent Shift**: In rare edge cases, query rewriting could slightly alter user nuance if history is ambiguous.

---

## 10. Future Improvements

- **RAG Evaluation**: Integration of Ragas or TruLens for automated faithfulness and context precision scoring.
- **Policy Versioning**: Tracking document revision dates and active policy effective dates.
- **Enterprise Storage**: Migrating from local ChromaDB to PostgreSQL with `pgvector`.
- **Role-Based Access Control (RBAC)**: Restricting document access based on user role/grade.
- **Admin Dashboard**: Analytics on frequently queried policies and ungrounded question frequency.
