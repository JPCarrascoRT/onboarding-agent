"""FastAPI lifespan and dependency helpers.

All heavy singletons (embedding model, reranker, Chroma) are warmed up during
the FastAPI lifespan so the first request is not slow.  Dependency functions
then return the already-cached instances.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from onboarding_rag.config import Settings, get_settings
from onboarding_rag.retrieval.embeddings import get_embedder
from onboarding_rag.retrieval.reranker import get_reranker
from onboarding_rag.retrieval.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)


def _warm_up(cfg: Settings) -> None:
    """Load all heavy singletons synchronously (called from a thread)."""
    logger.info("Warming up embedding model…")
    get_embedder(cfg)
    logger.info("Warming up reranker model…")
    get_reranker(cfg)
    logger.info("Opening Chroma collection…")
    get_vectorstore(cfg)
    logger.info("All singletons ready.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Warm up cached singletons at startup without blocking the event loop.

    Model loading can take 30+ seconds; running it in a thread ensures the
    event loop stays responsive to signals (e.g. SIGTERM during deploy).
    """
    cfg = get_settings()
    await asyncio.to_thread(_warm_up, cfg)
    yield


def get_chroma_doc_count() -> int:
    cfg = get_settings()
    vs = get_vectorstore(cfg)
    try:
        return vs._collection.count()
    except Exception:
        return -1


def verify_admin(request: Request) -> None:
    """Raise 401/503 if the request is not properly authenticated.

    Order: check Bearer header first (always 401 for missing/wrong auth),
    then confirm ADMIN_TOKEN is configured server-side (503 if not).
    Uses ``hmac.compare_digest`` to prevent timing-based token guessing.
    """
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required.")
    token = auth[len("Bearer ") :]
    cfg = get_settings()
    if cfg.admin_token is None:
        raise HTTPException(status_code=503, detail="ADMIN_TOKEN is not configured.")
    if not hmac.compare_digest(token, cfg.admin_token.get_secret_value()):
        raise HTTPException(status_code=401, detail="Invalid admin token.")
