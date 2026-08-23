import logging
import shutil
from typing import List, Tuple
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.schemas import PolicyChunk
from src.embeddings import get_embedding_model
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PolicyVectorStore:
    """Manages persistent ChromaDB vector store for policy chunks."""

    def __init__(self, persist_directory: Path = config.CHROMA_DIR):
        self.persist_directory = Path(persist_directory)
        self.embeddings = get_embedding_model()
        self.collection_name = "company_policies"
        self._vector_store = None

    def _get_vector_store(self) -> Chroma:
        """Returns or initializes the Chroma vector store."""
        if self._vector_store is None:
            self._vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory),
            )
        return self._vector_store

    def index_chunks(self, chunks: List[PolicyChunk]) -> None:
        """
        Indexes a list of PolicyChunks into ChromaDB.
        Overwrites existing collection if re-indexing.
        """
        self.clear()
        if not chunks:
            logger.warning("No chunks provided for vector store indexing.")
            return

        documents = []
        ids = []

        for chunk in chunks:
            doc = Document(
                page_content=chunk.content,
                metadata=chunk.to_metadata(),
            )
            documents.append(doc)
            ids.append(chunk.chunk_id)

        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            ids=ids,
            collection_name=self.collection_name,
            persist_directory=str(self.persist_directory),
        )
        self._vector_store = vector_store
        logger.info(f"Successfully indexed {len(chunks)} chunks into ChromaDB.")

    def search(self, query: str, top_k: int = config.VECTOR_TOP_K) -> List[Tuple[PolicyChunk, float]]:
        """
        Performs similarity search with relevance scores.
        Returns list of (PolicyChunk, similarity_score) tuples.
        """
        vs = self._get_vector_store()
        results = vs.similarity_search_with_score(query, k=top_k)

        chunk_results = []
        for doc, score in results:
            meta = doc.metadata
            chunk = PolicyChunk(
                chunk_id=meta.get("chunk_id", ""),
                source=meta.get("source", "unknown"),
                page=meta.get("page", 1),
                content=doc.page_content,
                section=meta.get("section"),
            )
            chunk_results.append((chunk, float(score)))

        return chunk_results

    def clear(self) -> None:
        """Clears the persistent Chroma vector database."""
        if self._vector_store is not None:
            try:
                # Delete collection via Chroma client API
                self._vector_store._client.delete_collection(self.collection_name)
                logger.info(f"Deleted Chroma collection '{self.collection_name}' via API.")
            except Exception as e:
                logger.warning(f"Could not delete collection via API: {e}")
            self._vector_store = None

        if self.persist_directory.exists():
            try:
                shutil.rmtree(self.persist_directory, ignore_errors=True)
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                logger.info("Cleared Chroma vector store persistence directory.")
            except Exception as e:
                logger.warning(f"Note on directory clearing: {e}")

    def get_count(self) -> int:
        """Returns total number of chunks stored in vector database."""
        try:
            vs = self._get_vector_store()
            return vs._collection.count()
        except Exception:
            return 0
