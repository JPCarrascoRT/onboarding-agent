"""Chroma vector store factory.

A module-level cache (keyed on ``(chroma_path, collection_name)``) ensures
all callers share the same ``Chroma`` instance.  This prevents stale handles:
after ``reset_vectorstore`` tears down the old collection, it evicts the
cached instance so the next ``get_vectorstore`` call creates a fresh one.
"""

from __future__ import annotations

import logging

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

from onboarding_rag.config import Settings
from onboarding_rag.retrieval.embeddings import get_embedder

logger = logging.getLogger(__name__)

_cache: dict[tuple[str, str], Chroma] = {}


def get_vectorstore(settings: Settings) -> Chroma:
    """Return (or create) the persistent Chroma collection singleton."""
    key = (str(settings.chroma_path), settings.chroma_collection)
    if key not in _cache:
        embedder = get_embedder(settings)
        _cache[key] = Chroma(
            collection_name=settings.chroma_collection,
            persist_directory=str(settings.chroma_path),
            embedding_function=embedder,
        )
    return _cache[key]


def get_retriever(settings: Settings) -> VectorStoreRetriever:
    """Return a retriever that fetches the top-``retrieve_k`` candidates."""
    vs = get_vectorstore(settings)
    return vs.as_retriever(search_kwargs={"k": settings.retrieve_k})


def reset_vectorstore(settings: Settings) -> None:
    """Delete all documents and evict the cached instance.

    The next ``get_vectorstore`` call will open a fresh collection so no caller
    is left holding a stale handle to a deleted collection.
    """
    key = (str(settings.chroma_path), settings.chroma_collection)
    vs = _cache.pop(key, None) or Chroma(
        collection_name=settings.chroma_collection,
        persist_directory=str(settings.chroma_path),
        embedding_function=get_embedder(settings),
    )

    try:
        count = vs._collection.count()
    except Exception:
        count = 0

    if count:
        logger.info(
            "Resetting Chroma collection '%s' (%d documents)",
            settings.chroma_collection,
            count,
        )
        vs.delete_collection()
    else:
        logger.info("Chroma collection '%s' is already empty", settings.chroma_collection)
