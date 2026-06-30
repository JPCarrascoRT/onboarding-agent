"""LangGraph pipeline assembly.

Compiles the ``retrieve → rerank → generate`` graph and exposes a module-level
``app`` that callers invoke as::

    from onboarding_rag.graph.graph import app

    result = app.invoke({"query": "How do I request GitHub access?"})
    print(result["answer"])
    print(result["sources"])

The compiled graph is a module-level singleton — importing this module once
builds and compiles the graph.  The heavy model weights (BGE-M3, reranker) are
loaded lazily on the first ``app.invoke()`` call.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from onboarding_rag.graph.nodes import (
    generate,
    guard,
    rerank,
    retrieve,
    route_after_guard,
    route_after_rerank,
)
from onboarding_rag.graph.state import RagState


def _build() -> StateGraph:  # type: ignore[type-arg]
    builder: StateGraph = StateGraph(RagState)  # type: ignore[type-arg]
    builder.add_node("guard", guard)
    builder.add_node("retrieve", retrieve)
    builder.add_node("rerank", rerank)
    builder.add_node("generate", generate)
    builder.add_edge(START, "guard")
    builder.add_conditional_edges("guard", route_after_guard)
    builder.add_edge("retrieve", "rerank")
    builder.add_conditional_edges("rerank", route_after_rerank)
    builder.add_edge("generate", END)
    return builder


app = _build().compile()
