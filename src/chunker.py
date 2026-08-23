import logging
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.schemas import PolicyChunk
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def chunk_documents(
    documents: List[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[PolicyChunk]:
    """
    Splits LangChain Documents into PolicyChunks using RecursiveCharacterTextSplitter.
    Preserves source and page metadata and assigns unique chunk IDs.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    policy_chunks: List[PolicyChunk] = []

    # Track chunk counts per document-page combination for deterministic chunk IDs
    chunk_counter = {}

    for doc in documents:
        source = doc.metadata.get("source", "unknown_policy.pdf")
        page = doc.metadata.get("page", 1)
        section = doc.metadata.get("section", None)

        split_texts = splitter.split_text(doc.page_content)

        for text in split_texts:
            key = f"{source}_p{page}"
            count = chunk_counter.get(key, 0)
            chunk_counter[key] = count + 1

            chunk_id = f"{key}_c{count}"

            policy_chunk = PolicyChunk(
                chunk_id=chunk_id,
                source=source,
                page=page,
                content=text,
                section=section,
            )
            policy_chunks.append(policy_chunk)

    logger.info(
        f"Chunked {len(documents)} document pages into {len(policy_chunks)} chunks "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})."
    )
    return policy_chunks
