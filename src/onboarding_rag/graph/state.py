"""LangGraph state schema for the RAG pipeline."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document


class SourceDict(TypedDict):
    title: str
    url: str
    section: str


class RagState(TypedDict):
    """Shared state threaded through every graph node.

    ``query``
        The raw user question.
    ``candidates``
        Top-k documents returned by dense vector retrieval (default k=50).
    ``reranked``
        Documents re-scored by the cross-encoder and trimmed to top-n (default n=5).
    ``answer``
        The final natural-language answer produced by the LLM.
    ``sources``
        Structured citation metadata corresponding to the inline [N] markers
        in ``answer``.
    """

    query: str
    candidates: list[Document]
    reranked: list[Document]
    answer: str
    sources: list[SourceDict]
