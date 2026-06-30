"""bge-reranker-v2-m3 cross-encoder reranker factory.

Uses a module-level dict keyed on model name — same rationale as
:mod:`onboarding_rag.retrieval.embeddings`.
"""

from __future__ import annotations

import logging

from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from onboarding_rag.config import Settings

logger = logging.getLogger(__name__)

_cache: dict[str, CrossEncoderReranker] = {}


def get_reranker(settings: Settings) -> CrossEncoderReranker:
    """Return the process-wide bge-reranker-v2-m3 singleton."""
    key = f"{settings.reranker_model}::top_n={settings.rerank_top_n}"
    if key not in _cache:
        logger.info("Loading reranker model %s (first call may download weights)", key)
        encoder = HuggingFaceCrossEncoder(
            model_name=settings.reranker_model,
            model_kwargs={"device": settings.reranker_device, "max_length": 8192},
        )
        _cache[key] = CrossEncoderReranker(model=encoder, top_n=settings.rerank_top_n)
    return _cache[key]
