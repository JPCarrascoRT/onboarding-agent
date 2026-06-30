"""FastAPI application.

Start with::

    uvicorn onboarding_rag.api.main:app --reload --port 8000

Endpoints
---------
POST /chat            Synchronous Q&A.
POST /chat/stream     SSE-streamed tokens + final sources event.
GET  /health          Liveness check + Chroma document count.
POST /admin/ingest    Trigger full or incremental ingestion (admin only).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator

import anthropic as anthropic_sdk
from fastapi import FastAPI, Request, status
from fastapi.responses import StreamingResponse

from onboarding_rag.api.dependencies import (
    get_chroma_doc_count,
    lifespan,
    verify_admin,
)
from onboarding_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    Source,
)
from onboarding_rag.config import get_settings
from onboarding_rag.graph.graph import app as rag_app
from onboarding_rag.graph.nodes import NO_ANSWER_FALLBACK, extract_sources
from onboarding_rag.graph.nodes import guard as guard_node
from onboarding_rag.graph.nodes import rerank as rerank_node
from onboarding_rag.graph.nodes import retrieve as retrieve_node
from onboarding_rag.graph.state import RagState
from onboarding_rag.ingestion.pipeline import ingest
from onboarding_rag.logging import configure_logging
from onboarding_rag.prompts.rag_prompt import SYSTEM_PROMPT, build_user_prompt

configure_logging()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Onboarding RAG",
    version="0.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# POST /chat                                                                   #
# --------------------------------------------------------------------------- #


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Synchronous Q&A: retrieve → rerank → generate, return full response."""
    t0 = time.monotonic()
    state = await rag_app.ainvoke({"query": request.query})
    latency_ms = int((time.monotonic() - t0) * 1000)
    return ChatResponse(
        answer=state["answer"],
        sources=[Source(**s) for s in state["sources"]],
        latency_ms=latency_ms,
    )


# --------------------------------------------------------------------------- #
# POST /chat/stream                                                             #
# --------------------------------------------------------------------------- #


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """SSE stream: token events while generating, then a final sources event."""
    empty_state: RagState = {
        "query": request.query,
        "candidates": [],
        "reranked": [],
        "answer": "",
        "sources": [],
    }

    state = dict(empty_state)
    state.update(await asyncio.to_thread(guard_node, state))  # type: ignore[arg-type]
    if not state.get("answer"):
        state.update(await asyncio.to_thread(retrieve_node, state))  # type: ignore[arg-type]
        state.update(await asyncio.to_thread(rerank_node, state))  # type: ignore[arg-type]
    docs = state.get("reranked", [])
    short_circuit_answer = state.get("answer") or None

    return StreamingResponse(
        _async_sse_stream(request.query, docs, short_circuit_answer),  # type: ignore[arg-type]
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _async_sse_stream(
    query: str,
    docs: list,  # type: ignore[type-arg]
    short_circuit_answer: str | None = None,
) -> AsyncGenerator[str, None]:
    """Async generator yielding SSE-formatted strings via AsyncAnthropic."""
    cfg = get_settings()

    if not docs:
        message = short_circuit_answer or NO_ANSWER_FALLBACK
        yield f"data: {json.dumps({'type': 'token', 'content': message})}\n\n"
        yield f"data: {json.dumps({'type': 'sources', 'sources': []})}\n\n"
        yield "data: [DONE]\n\n"
        return

    api_key = cfg.anthropic_api_key.get_secret_value() if cfg.anthropic_api_key else None
    client = anthropic_sdk.AsyncAnthropic(api_key=api_key, max_retries=3)
    user_prompt = build_user_prompt(query, docs)

    try:
        async with client.messages.stream(
            model=cfg.anthropic_model,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"
    except Exception as exc:
        logger.error("Streaming generation failed: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'message': 'Generation failed'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    raw_sources = extract_sources(docs)
    serialised = [
        {"title": s["title"], "url": s["url"], "section": s["section"]} for s in raw_sources
    ]
    yield f"data: {json.dumps({'type': 'sources', 'sources': serialised})}\n\n"
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------- #
# GET /health                                                                  #
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness check plus Chroma document count."""
    return HealthResponse(status="ok", chroma_documents=get_chroma_doc_count())


# --------------------------------------------------------------------------- #
# POST /admin/ingest                                                           #
# --------------------------------------------------------------------------- #


@app.post(
    "/admin/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
)
async def admin_ingest(request: Request, body: IngestRequest | None = None) -> IngestResponse:
    """Trigger full or incremental Confluence ingestion (admin token required)."""
    verify_admin(request)
    payload = body or IngestRequest()

    result = await asyncio.to_thread(ingest, incremental=payload.incremental)
    return IngestResponse(
        spaces_processed=result.spaces_processed,
        pages_processed=result.pages_processed,
        chunks_stored=result.chunks_stored,
        pages_failed=result.pages_failed,
        total_pages_discovered=result.total_pages_discovered,
    )
