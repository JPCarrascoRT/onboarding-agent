"""LangGraph node functions for the RAG pipeline.

Each node is a pure function that accepts the current :class:`RagState` and
returns a partial state update (a dict with only the keys it modifies).

Singletons (retriever, reranker, LLM client) are initialised lazily on first
call via module-level caches so the heavy model weights are loaded once.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

import anthropic
from langchain_core.documents import Document

from onboarding_rag.config import get_settings
from onboarding_rag.graph.state import RagState, SourceDict
from onboarding_rag.prompts.rag_prompt import SYSTEM_PROMPT, build_user_prompt
from onboarding_rag.retrieval.reranker import get_reranker
from onboarding_rag.retrieval.vectorstore import get_retriever

logger = logging.getLogger(__name__)

# Module-level Anthropic client cache — keyed on API key to survive settings rotations.
_anthropic_clients: dict[str | None, anthropic.Anthropic] = {}


def _get_client(api_key: Any) -> anthropic.Anthropic:
    secret: str | None = api_key.get_secret_value() if api_key is not None else None
    if secret is None:
        # No key configured — don't cache; the call will fail regardless.
        return anthropic.Anthropic(api_key=None, max_retries=3)
    if secret not in _anthropic_clients:
        _anthropic_clients[secret] = anthropic.Anthropic(api_key=secret, max_retries=3)
    return _anthropic_clients[secret]


# Shared fallback used both here and in the SSE streaming endpoint.
NO_ANSWER_FALLBACK = (
    "I could not find relevant information in the available Confluence "
    "documentation. You may want to ask your manager or check directly "
    "with the relevant team."
)

OUT_OF_SCOPE_RESPONSE = (
    "I can only answer questions related to company onboarding, processes, "
    "tools, and policies. Please ask me something specific about your "
    "first weeks at the organization."
)

# Minimal classifier prompt. Kept short on purpose: max_tokens=4, one-word
# answer — a single Haiku call costs a fraction of a cent and ~300 ms, far more
# robust than pattern matching and immune to spelling variations ("Hiiii", typos).
_SCOPE_CLASSIFIER_SYSTEM = (
    "You are a gatekeeper for a company onboarding assistant. Decide whether "
    "the user's message is a genuine question that could be answered from an "
    "internal company knowledge base — onboarding, processes, tools, system "
    "access, policies, teams, or responsibilities.\n\n"
    "Reply with EXACTLY one word and nothing else:\n"
    "  RELEVANT — a real company/onboarding question worth searching for.\n"
    "  OTHER — a greeting, small talk, test input, or anything off-topic.\n\n"
    "Examples:\n"
    "  'How do I request GitHub access?' -> RELEVANT\n"
    "  'Who owns incident response?' -> RELEVANT\n"
    "  'Hi! How are you?' -> OTHER\n"
    "  'write me a poem' -> OTHER\n"
    "  'what is the capital of France?' -> OTHER"
)


# --------------------------------------------------------------------------- #
# Node: guard                                                                  #
# --------------------------------------------------------------------------- #


def guard(state: RagState) -> dict[str, Any]:
    """Pre-retrieval scope check via a cheap Haiku classifier.

    Short-circuits the pipeline (no retrieval, no rerank, no full LLM answer)
    when the query is off-topic. Fails *open*: if the classifier call errors,
    the query is allowed through so a transient API issue never blocks a
    legitimate question.
    """
    cfg = get_settings()
    query = state["query"]
    try:
        if not _classify_in_scope(query, cfg.anthropic_api_key, cfg.anthropic_model):
            logger.info("Query classified OTHER — short-circuiting: %r", query[:80])
            return {"answer": OUT_OF_SCOPE_RESPONSE, "sources": []}
    except Exception as exc:
        # Fail open — a classifier error must never block a legitimate question.
        logger.warning("Scope classifier failed (%s) — allowing query through", exc)
    return {}


def _classify_in_scope(query: str, api_key: Any, model: str) -> bool:
    """Return True if Haiku judges the query in scope for the knowledge base."""
    client = _get_client(api_key)
    message = client.messages.create(
        model=model,
        max_tokens=4,
        system=_SCOPE_CLASSIFIER_SYSTEM,
        messages=[{"role": "user", "content": query}],
    )
    content = message.content[0]
    verdict = content.text.strip().upper() if content.type == "text" else ""
    logger.info("Scope verdict for %r: %s", query[:60], verdict or "<none>")
    return verdict.startswith("RELEVANT")


def route_after_guard(state: RagState) -> Literal["retrieve", "__end__"]:
    """Route to retrieval if the guard passed, otherwise end immediately."""
    return "__end__" if state.get("answer") else "retrieve"


def route_after_rerank(state: RagState) -> Literal["generate", "__end__"]:
    """Skip generation if the relevance gate already set a fallback answer."""
    return "__end__" if state.get("answer") else "generate"


# --------------------------------------------------------------------------- #
# Node: retrieve                                                               #
# --------------------------------------------------------------------------- #


def retrieve(state: RagState) -> dict[str, list[Document]]:
    """Dense vector retrieval — returns top-k candidate documents."""
    cfg = get_settings()
    retriever = get_retriever(cfg)
    query = state["query"]
    logger.info("Retrieving candidates for: %r", query[:80])
    candidates = retriever.invoke(query)
    logger.info("Retrieved %d candidates", len(candidates))
    return {"candidates": candidates}


# --------------------------------------------------------------------------- #
# Node: rerank                                                                 #
# --------------------------------------------------------------------------- #


def rerank(state: RagState) -> dict[str, Any]:
    """Cross-encoder reranking — trims candidates to top-n.

    Also acts as a *relevance gate*: if even the best-scoring document falls
    below ``rerank_score_threshold``, the question is treated as out of scope
    and the pipeline short-circuits (no LLM call). This catches arbitrary
    off-topic questions that the greeting guard cannot enumerate.
    """
    cfg = get_settings()
    reranker = get_reranker(cfg)
    candidates = state["candidates"]
    query = state["query"]

    if not candidates:
        return {"reranked": [], "answer": NO_ANSWER_FALLBACK, "sources": []}

    reranked = list(reranker.compress_documents(candidates, query))
    logger.info("Reranked %d candidates → %d", len(candidates), len(reranked))

    pairs = [(query, doc.page_content) for doc in reranked]
    scores = reranker.model.score(pairs) if pairs else []
    top_score = max(scores) if len(scores) else float("-inf")
    logger.info(
        "Top relevance score: %.3f (threshold %.3f)",
        top_score,
        cfg.rerank_score_threshold,
    )

    if top_score < cfg.rerank_score_threshold:
        logger.info("Below relevance threshold — skipping LLM, returning fallback")
        return {"reranked": [], "answer": NO_ANSWER_FALLBACK, "sources": []}

    return {"reranked": reranked}


# --------------------------------------------------------------------------- #
# Node: generate                                                               #
# --------------------------------------------------------------------------- #


def generate(state: RagState) -> dict[str, Any]:
    """Call Haiku 4.5 with cached system prompt, return answer + sources."""
    cfg = get_settings()
    docs = state["reranked"]
    query = state["query"]

    if not docs:
        return {"answer": NO_ANSWER_FALLBACK, "sources": []}

    user_prompt = build_user_prompt(query, docs)
    answer = _call_llm(user_prompt, cfg.anthropic_api_key, cfg.anthropic_model)
    sources = extract_sources(docs) if re.search(r"\[\d+\]", answer) else []
    return {"answer": answer, "sources": sources}


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _call_llm(user_prompt: str, api_key: Any, model: str) -> str:
    client = _get_client(api_key)
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_prompt}],
    )
    usage = message.usage
    logger.info(
        "LLM usage — input: %d, output: %d",
        usage.input_tokens,
        usage.output_tokens,
    )
    content = message.content[0]
    if content.type == "text":
        return content.text.strip()
    return ""


def extract_sources(docs: list[Document]) -> list[SourceDict]:
    """Return a deduplicated SourceDict list for the reranked docs.

    The LLM's ``[1]``, ``[2]`` … citations refer to 1-based positions in the
    doc list it was shown.  Returning all docs preserves that mapping.
    Same-page chunks (same URL+section) are deduplicated to avoid showing
    repeated entries in the UI — first occurrence wins.
    """
    seen: set[tuple[str, str]] = set()
    sources: list[SourceDict] = []
    for doc in docs:
        meta = doc.metadata
        url = str(meta.get("url", ""))
        section = str(meta.get("section_heading", "") or "")
        key = (url, section)
        if key in seen:
            continue
        seen.add(key)
        title = str(meta.get("page_title", "") or "Untitled")
        sources.append(SourceDict(title=title, url=url, section=section))
    return sources
