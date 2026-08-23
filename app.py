import os
import sys

# 1. Disable tqdm, HuggingFace, and Tokenizer progress bars before any module import
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 2. Monkey-patch tqdm across all submodules to never flush or touch stream handles
try:
    import tqdm
    import tqdm.std
    import tqdm.auto
    import tqdm.asyncio
    _safe_sp = staticmethod(lambda file: lambda s: None)
    tqdm.std.tqdm.status_printer = _safe_sp
    tqdm.auto.tqdm.status_printer = _safe_sp
    tqdm.asyncio.tqdm.status_printer = _safe_sp
    tqdm.tqdm.status_printer = _safe_sp
except Exception:
    pass

# 3. Disable transformers progress bar
try:
    from transformers.utils import logging as tf_logging
    tf_logging.disable_progress_bar()
except Exception:
    pass

import importlib
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root directory is first on sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
importlib.reload(config)

import streamlit as st

# Force reload of core modules to avoid stale bytecode caches in active Streamlit sessions
import src.document_loader as doc_loader_module
import src.reranker as reranker_module
import src.prompts as prompts_module
import src.generator as generator_module
import src.query_rewriter as query_rewriter_module
importlib.reload(doc_loader_module)
importlib.reload(reranker_module)
importlib.reload(prompts_module)
importlib.reload(generator_module)
importlib.reload(query_rewriter_module)

from src.document_loader import load_document, load_pdf_directory
from src.chunker import chunk_documents
from src.vector_store import PolicyVectorStore
from src.bm25_retriever import BM25Retriever
from src.vector_retriever import VectorRetriever
from src.hybrid_retriever import HybridRetriever
from src.reranker import get_reranker_model, Reranker
from src.memory import ConversationMemory
from src.query_rewriter import QueryRewriter
from src.generator import GroundedAnswerGenerator
from src.schemas import PolicyChunk

# Streamlit Page Setup (No favicon / emoji)
st.set_page_config(
    page_title="Company Policy AI Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Company Policy Assistant")
st.caption("Professional AI assistant for quick, accurate policy answers.")

# Cache Cross-Encoder Reranker model using Streamlit cache_resource
@st.cache_resource(show_spinner="Loading Cross-Encoder Reranker model...")
def load_cached_reranker():
    model = get_reranker_model(config.RERANKER_MODEL)
    reranker = Reranker(config.RERANKER_MODEL)
    reranker._model = model
    return reranker

# Initialize Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = PolicyVectorStore()

if "bm25_retriever" not in st.session_state:
    bm25 = BM25Retriever()
    bm25.load_index()
    st.session_state.bm25_retriever = bm25

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()

if "chat_display_history" not in st.session_state:
    st.session_state.chat_display_history = []

if "indexed_docs_count" not in st.session_state:
    st.session_state.indexed_docs_count = 0

if "indexed_chunks_count" not in st.session_state:
    st.session_state.indexed_chunks_count = st.session_state.bm25_retriever.bm25.corpus_size if st.session_state.bm25_retriever.bm25 else 0


def process_uploaded_files(uploaded_files):
    """Saves uploaded files temporarily, extracts text, chunks, and updates indexes."""
    all_docs = []
    temp_paths = []

    for uploaded_file in uploaded_files:
        temp_path = config.DATA_DIR / uploaded_file.name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        temp_paths.append(temp_path)

        docs = load_document(str(temp_path))
        all_docs.extend(docs)

    if not all_docs:
        st.sidebar.error("No valid text extracted from uploaded files.")
        return

    # Chunking
    chunks: List[PolicyChunk] = chunk_documents(all_docs)

    # Index into Vector Store & BM25
    with st.spinner("Indexing vector embeddings and building BM25 index..."):
        st.session_state.vector_store.index_chunks(chunks)
        st.session_state.bm25_retriever.build_index(chunks)

    st.session_state.indexed_docs_count = len(uploaded_files)
    st.session_state.indexed_chunks_count = len(chunks)

    st.sidebar.success(f"Indexed {len(uploaded_files)} file(s) into {len(chunks)} policy chunks!")


def load_default_sample_policies():
    """Loads sample policies from data/policies if available."""
    default_docs = load_pdf_directory(str(config.DATA_DIR))
    if default_docs:
        chunks = chunk_documents(default_docs)
        st.session_state.vector_store.index_chunks(chunks)
        st.session_state.bm25_retriever.build_index(chunks)
        supported_files = list(config.DATA_DIR.glob("*.pdf")) + list(config.DATA_DIR.glob("*.txt"))
        st.session_state.indexed_docs_count = len(supported_files)
        st.session_state.indexed_chunks_count = len(chunks)
        st.sidebar.info(f"Loaded {st.session_state.indexed_docs_count} sample policy documents ({len(chunks)} chunks).")


# --- SIDEBAR UI ---
with st.sidebar:
    st.header("Policy Settings")

    # Groq API Key input / check
    groq_key = st.text_input("Groq API Key", value=config.GROQ_API_KEY, type="password")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        config.GROQ_API_KEY = groq_key

    # Groq Model Selection
    model_options = [
        "groq/compound-mini",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.6-27b",
        "llama-3.3-70b-versatile",
    ]
    current_default_index = 0
    if config.GROQ_MODEL in model_options:
        current_default_index = model_options.index(config.GROQ_MODEL)

    selected_model = st.selectbox("Groq Model", options=model_options, index=current_default_index)
    config.GROQ_MODEL = selected_model
    os.environ["GROQ_MODEL"] = selected_model

    if not config.GROQ_API_KEY:
        st.warning("GROQ_API_KEY is missing. LLM generation and query rewriting require a valid key.")

    st.subheader("Document Upload")
    uploaded_files = st.file_uploader(
        "Upload Policy Files (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload company policy documents in PDF or TXT format.",
    )

    if st.button("Process Policies", use_container_width=True):
        if uploaded_files:
            process_uploaded_files(uploaded_files)
        else:
            st.info("No new files uploaded. Attempting to load sample policy directory...")
            load_default_sample_policies()

    st.markdown("---")
    st.subheader("System Status")
    st.write(f"**Documents Loaded:** {st.session_state.indexed_docs_count}")
    st.write(f"**Chunks Indexed:** {st.session_state.indexed_chunks_count}")

    st.markdown("---")
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.chat_display_history.clear()
        st.rerun()

# Auto-load sample policies if index is empty and files exist
supported_sample_files = list(config.DATA_DIR.glob("*.pdf")) + list(config.DATA_DIR.glob("*.txt"))
if st.session_state.indexed_chunks_count == 0 and supported_sample_files:
    load_default_sample_policies()


# --- MAIN CHAT INTERFACE ---
# Render Chat History
for chat in st.session_state.chat_display_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

        # Render Expandable Debug Panel (contains citations & retrieval breakdown)
        if chat.get("debug_info"):
            debug = chat["debug_info"]
            with st.expander("Retrieval Details"):
                if chat.get("sources"):
                    st.markdown("**Referenced Sources:**")
                    for src in chat["sources"]:
                        st.markdown(f"- `{src}`")
                    st.markdown("---")

                st.markdown(f"**Original Query:** `{debug.get('original_query')}`")
                st.markdown(f"**Needs Rewrite:** `{debug.get('needs_rewrite')}`")
                st.markdown(f"**Final Retrieval Query:** `{debug.get('final_query')}`")

                col1, col2 = st.columns(2)
                with col1:
                    st.caption("Top BM25 Results")
                    for res in debug.get("bm25_results", [])[:3]:
                        st.text(f"[{res.score:.2f}] {res.chunk.source} (p.{res.chunk.page}): {res.chunk.content[:80]}...")

                with col2:
                    st.caption("Top Vector Results")
                    for res in debug.get("vector_results", [])[:3]:
                        st.text(f"[{res.score:.2f}] {res.chunk.source} (p.{res.chunk.page}): {res.chunk.content[:80]}...")

                st.caption("Top Reranked Chunks (Fed to LLM)")
                for res in debug.get("reranked_results", []):
                    st.markdown(f"- **[Score: {res.score:.4f}]** `{res.chunk.source}` (Page {res.chunk.page}) — *{res.chunk.content[:120]}...*")


# Handle User Input
user_query = st.chat_input("Ask a question about company policies...")

if user_query:
    # 1. Display User Message
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Query Rewriting Stage
    active_groq_key = os.getenv("GROQ_API_KEY") or config.GROQ_API_KEY
    active_groq_model = selected_model or os.getenv("GROQ_MODEL") or config.GROQ_MODEL
    query_rewriter = QueryRewriter(api_key=active_groq_key, model_name=active_groq_model)
    history_str = st.session_state.memory.get_recent_history_str()

    with st.spinner("Analyzing query intent and context..."):
        final_query, needs_rewrite = query_rewriter.rewrite_query_if_needed(user_query, history_str)

    # 3. Hybrid Retrieval Stage (BM25 + Vector -> RRF -> Reranker)
    vector_retriever = VectorRetriever(st.session_state.vector_store)
    cached_reranker = load_cached_reranker()
    hybrid_retriever = HybridRetriever(st.session_state.bm25_retriever, vector_retriever, reranker=cached_reranker)

    with st.spinner("Searching policies..."):
        retrieval_output = hybrid_retriever.retrieve(final_query)

    reranked_chunks = retrieval_output["final_chunks"]

    # 4. LLM Answer Generation Stage
    generator = GroundedAnswerGenerator(api_key=active_groq_key, model_name=active_groq_model)
    with st.spinner("Generating answer..."):
        gen_output = generator.generate_answer(
            query=final_query,
            reranked_chunks=reranked_chunks,
            history_str=history_str,
        )

    answer_text = gen_output["answer"]
    citations = gen_output["citations"]
    citation_strs = [str(c) for c in citations]

    # Save turn to Conversation Memory
    st.session_state.memory.add_user_message(user_query)
    st.session_state.memory.add_assistant_message(
        content=answer_text,
        rewritten_query=final_query,
        needs_rewrite=needs_rewrite,
        sources=citation_strs,
    )

    debug_data = {
        "original_query": user_query,
        "needs_rewrite": needs_rewrite,
        "final_query": final_query,
        "bm25_results": retrieval_output["bm25_results"],
        "vector_results": retrieval_output["vector_results"],
        "rrf_results": retrieval_output["rrf_results"],
        "reranked_results": retrieval_output["reranked_results"],
    }

    # Record in display history
    st.session_state.chat_display_history.append({"role": "user", "content": user_query})
    st.session_state.chat_display_history.append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": citation_strs,
            "debug_info": debug_data,
        }
    )

    st.rerun()
