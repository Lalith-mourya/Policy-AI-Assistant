import os
import sys
import logging
from langchain_community.embeddings import HuggingFaceEmbeddings
import config

os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DummyStream:
    """Safe no-op stream to catch tqdm and transformers progress bar output on Windows inside Streamlit."""
    def write(self, *args, **kwargs):
        pass
    def flush(self, *args, **kwargs):
        pass
    def isatty(self, *args, **kwargs):
        return False


_embedding_instance = None


def get_embedding_model(model_name: str = config.EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Returns a cached HuggingFaceEmbeddings instance for sentence-transformers.
    """
    global _embedding_instance
    if _embedding_instance is None:
        logger.info(f"Loading embedding model: {model_name}")
        old_stderr = sys.stderr
        old_stdout = sys.stdout
        sys.stderr = DummyStream()
        sys.stdout = DummyStream()
        try:
            _embedding_instance = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
                show_progress=False,
            )
        finally:
            sys.stderr = old_stderr
            sys.stdout = old_stdout
    return _embedding_instance
