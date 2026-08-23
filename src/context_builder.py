from typing import List, Tuple
from src.schemas import RetrievalResult, SourceCitation


def build_context(reranked_chunks: List[RetrievalResult]) -> Tuple[str, List[SourceCitation]]:
    """
    Constructs a clean formatted context string for the LLM and extracts unique source citations.

    Returns:
        Tuple[context_text, citations_list]
    """
    if not reranked_chunks:
        return "No relevant policy documents found.", []

    context_blocks = []
    citations = []
    seen_citations = set()

    for idx, res in enumerate(reranked_chunks, start=1):
        chunk = res.chunk
        source = chunk.source
        page = chunk.page
        section = chunk.section

        header = f"--- DOCUMENT {idx}: {source} (Page {page}) ---"
        if section:
            header += f" [Section: {section}]"

        block = f"{header}\n{chunk.content}\n"
        context_blocks.append(block)

        # Unique citation tracking
        citation_key = (source, page, section)
        if citation_key not in seen_citations:
            seen_citations.add(citation_key)
            citations.append(SourceCitation(source=source, page=page, section=section))

    full_context = "\n".join(context_blocks)
    return full_context, citations
