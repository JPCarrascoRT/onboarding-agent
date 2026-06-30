"""Pydantic request / response schemas for the REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation_id: str | None = None  # reserved for future multi-turn support; currently no-op


class Source(BaseModel):
    title: str
    url: str
    section: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    chroma_documents: int


class IngestRequest(BaseModel):
    incremental: bool = False


class IngestResponse(BaseModel):
    spaces_processed: int
    pages_processed: int
    chunks_stored: int
    pages_failed: int
    total_pages_discovered: int
