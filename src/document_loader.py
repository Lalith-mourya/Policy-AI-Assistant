import os
import logging
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a single PDF document using PyPDFLoader and preserve metadata.
    Page numbers are normalized to 1-indexed.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"PDF file not found at {file_path}")

    try:
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        filename = path.name

        cleaned_docs = []
        for doc in docs:
            content = doc.page_content.strip()
            if not content:
                continue

            raw_page = doc.metadata.get("page", 0)
            page_num = raw_page + 1 if isinstance(raw_page, int) else 1

            doc.metadata["source"] = filename
            doc.metadata["page"] = page_num
            cleaned_docs.append(Document(page_content=content, metadata=doc.metadata))

        logger.info(f"Loaded {len(cleaned_docs)} pages from {filename}")
        return cleaned_docs
    except Exception as e:
        logger.error(f"Error loading PDF {file_path}: {e}")
        raise ValueError(f"Failed to extract text from PDF {file_path}: {str(e)}")


def load_text_file(file_path: str) -> List[Document]:
    """
    Load a single .txt document and assign source and page=1 metadata.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"Text file not found at {file_path}")

    try:
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        filename = path.name

        cleaned_docs = []
        for doc in docs:
            content = doc.page_content.strip()
            if not content:
                continue

            doc.metadata["source"] = filename
            doc.metadata["page"] = 1
            cleaned_docs.append(Document(page_content=content, metadata=doc.metadata))

        logger.info(f"Loaded text file {filename}")
        return cleaned_docs
    except Exception as e:
        logger.error(f"Error loading text file {file_path}: {e}")
        raise ValueError(f"Failed to load text file {file_path}: {str(e)}")


def load_document(file_path: str) -> List[Document]:
    """
    Routes document loading based on file extension (.pdf or .txt).
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_text_file(file_path)
    else:
        logger.warning(f"Unsupported file format: {ext}. Skipping.")
        return []


def load_pdf_directory(directory_path: str) -> List[Document]:
    """
    Load all PDF and TXT policy files in a given directory.
    """
    dir_path = Path(directory_path)
    if not dir_path.exists():
        logger.warning(f"Directory does not exist: {directory_path}")
        return []

    all_docs = []
    supported_files = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.txt"))
    logger.info(f"Found {len(supported_files)} policy files in {directory_path}")

    for doc_file in supported_files:
        docs = load_document(str(doc_file))
        all_docs.extend(docs)

    return all_docs
