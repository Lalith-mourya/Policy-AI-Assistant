from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


@dataclass
class PolicyChunk:
    """Represents a chunk of text extracted from a policy document."""
    chunk_id: str
    source: str
    page: int
    content: str
    section: Optional[str] = None

    def to_metadata(self) -> Dict[str, Any]:
        """Convert chunk metadata for vector store storage."""
        meta = {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
        }
        if self.section:
            meta["section"] = self.section
        return meta


@dataclass
class RetrievalResult:
    """Represents a chunk returned from a retriever with relevance score."""
    chunk: PolicyChunk
    score: float = 0.0
    rank: int = 0
    retriever_type: str = "hybrid"


class QueryRewriteResponse(BaseModel):
    """Structured output schema for query rewriter LLM."""
    needs_rewrite: bool = Field(
        description="True if current query depends on previous conversation history and needs rewriting."
    )
    rewritten_query: str = Field(
        description="The standalone query incorporating full context if rewritten, or original query if self-contained."
    )


@dataclass
class SourceCitation:
    """Citation details for grounded policy answers."""
    source: str
    page: int
    section: Optional[str] = None

    def __str__(self) -> str:
        sec_str = f" (Section: {self.section})" if self.section else ""
        return f"{self.source} — Page {self.page}{sec_str}"


@dataclass
class ChatMessage:
    """Represents a single turn in the chat interface."""
    role: str  # 'user' or 'assistant'
    content: str
    rewritten_query: Optional[str] = None
    needs_rewrite: bool = False
    sources: List[SourceCitation] = field(default_factory=list)
    debug_info: Optional[Dict[str, Any]] = None
