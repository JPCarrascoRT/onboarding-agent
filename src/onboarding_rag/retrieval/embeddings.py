"""BGE-M3 embedding factory.

Uses a module-level dict keyed on model name so clearing ``get_settings``
cache (e.g. in tests or after an admin token change) does NOT trigger a
2.3 GB model re-download.  The embedder is loaded once per unique model name
for the lifetime of the process.
"""

from __future__ import annotations

import logging

from langchain_huggingface import HuggingFaceEmbeddings

from onboarding_rag.config import Settings

logger = logging.getLogger(__name__)

_cache: dict[str, HuggingFaceEmbeddings] = {}


def get_embedder(settings: Settings) -> HuggingFaceEmbeddings:
    """Return the process-wide BGE-M3 embedder singleton.

    The first call downloads the model weights (~2.3 GB) and caches them to
    ``~/.cache/huggingface/``.  Subsequent calls return the already-loaded
    instance immediately.
    """
    key = settings.embedding_model
    if key not in _cache:
        logger.info("Loading embedding model %s (first call may download weights)", key)
        _cache[key] = HuggingFaceEmbeddings(
            model_name=key,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _cache[key]
