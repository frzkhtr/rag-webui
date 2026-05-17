"""
Thin wrapper around RAGpipeline that:
  - Sets env-var placeholders before import (pipeline.py reads them at class-definition time)
  - Keeps one RAGpipeline instance per user in memory
  - Exposes setup_retriever() so the webui can call it after initialize_collection()
"""
import os
import sys

# Must be set before importing pipeline, because EmbeddingManager and RAGpipeline
# use os.environ[...] as default parameter values (evaluated at import time).
os.environ.setdefault("OPENROUTER_API_KEY", "placeholder")
os.environ.setdefault("CHROMA_API_KEY", "placeholder")

# Add parent directory so pipeline.py is importable from webui/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import RAGpipeline  # noqa: E402

# user_id → RAGpipeline instance
_sessions: dict[int, RAGpipeline] = {}


def create_session(user_id: int, config: dict) -> RAGpipeline:
    """Instantiate RAGpipeline with user config and cache it."""
    # ChatOpenRouter inside RAGpipeline reads OPENROUTER_API_KEY from the environment.
    api_key = config.get("openai_api_key", "")
    if api_key:
        os.environ["OPENROUTER_API_KEY"] = api_key
    chroma_key = config.get("chroma_api_key", "")
    os.environ["CHROMA_API_KEY"] = chroma_key

    rag = RAGpipeline(
        llm_model=config.get("llm_model", "openrouter/auto"),
        model=config.get("model", "text-embedding-3-small"),
        openai_api_key=api_key,
        openai_api_base=config.get("openai_api_base", "https://openrouter.ai/api/v1"),
        chroma_host=config.get("chroma_host", "chromadb"),
        chroma_port=int(config.get("chroma_port", 8000)),
        chroma_api_key=chroma_key,
        batch_size=int(config.get("batch_size", 800)),
        chunk_size=int(config.get("chunk_size", 1500)),
        chunk_overlap=int(config.get("chunk_overlap", 300)),
        score_threshold=float(config.get("score_threshold", 0.4)),
    )
    _sessions[user_id] = rag
    return rag


def get_session(user_id: int) -> RAGpipeline | None:
    return _sessions.get(user_id)


def remove_session(user_id: int) -> None:
    _sessions.pop(user_id, None)


def setup_retriever(rag: RAGpipeline) -> None:
    """
    RAGpipeline.initialize_collection() creates the vector store but does not
    build self.retriever.  Call this right after initialize_collection().
    """
    rag.retriever = rag.embedding_manager.vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": rag.score_threshold},
    )
