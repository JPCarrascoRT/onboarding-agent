"""Evaluation runner.

Scores the RAG pipeline on two metrics:

retrieval@5
    For each question, checks whether at least one expected source URL
    appears in the top-5 reranked documents.  Target: >= 0.70.

faithfulness
    For each question, asks Haiku 4.5 whether the answer is grounded in
    the provided context documents.  Target: >= 0.85.

Run before and after every retrieval-layer change to track regression.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import cast

import anthropic
from langchain_core.documents import Document

from onboarding_rag.config import Settings, get_settings
from onboarding_rag.eval.dataset import EvalItem
from onboarding_rag.graph.nodes import generate as generate_node
from onboarding_rag.graph.nodes import rerank as rerank_node
from onboarding_rag.graph.nodes import retrieve as retrieve_node
from onboarding_rag.graph.state import RagState

logger = logging.getLogger(__name__)

_FAITHFULNESS_PROMPT = """\
You are a factual accuracy evaluator.

Your task: decide whether the AI answer below is *faithful* to the provided
context, meaning every factual claim in the answer is supported by the context.

Context documents:
{context}

Question: {question}

AI answer: {answer}

Rules:
- Faithful = the answer only makes claims that are directly supported by the
  context above.
- Not faithful = the answer introduces facts, names, steps, or details that
  do not appear in the context (hallucination or fabrication).
- An answer that correctly says "I could not find information" is faithful.

Respond with a JSON object and nothing else:
{{"faithful": true/false, "reason": "<one sentence>"}}
"""


@dataclass
class ItemResult:
    item: EvalItem
    reranked_urls: list[str]
    answer: str
    retrieval_hit: bool  # True when >= 1 expected URL in reranked
    faithfulness: float | None  # 1.0 faithful, 0.0 not, None if scoring failed


@dataclass
class EvalReport:
    total: int
    retrieval_at_5: float  # fraction of items where retrieval_hit is True
    faithfulness: float  # mean over items where faithfulness is not None
    results: list[ItemResult] = field(default_factory=list)

    def passed(self, r_threshold: float = 0.70, f_threshold: float = 0.85) -> bool:
        return self.retrieval_at_5 >= r_threshold and self.faithfulness >= f_threshold


def run_eval(
    dataset: list[EvalItem],
    *,
    settings: Settings | None = None,
    skip_faithfulness: bool = False,
) -> EvalReport:
    """Score every item in *dataset* and return an :class:`EvalReport`.

    Parameters
    ----------
    dataset:
        List of :class:`~onboarding_rag.eval.dataset.EvalItem` to evaluate.
    settings:
        If ``None`` the singleton from ``get_settings()`` is used.
    skip_faithfulness:
        Set to ``True`` to skip the LLM faithfulness judge (faster, no API cost).
    """
    if not dataset:
        return EvalReport(total=0, retrieval_at_5=0.0, faithfulness=0.0)

    cfg = settings or get_settings()
    results: list[ItemResult] = []

    for idx, item in enumerate(dataset, 1):
        logger.info("[%d/%d] %s", idx, len(dataset), item.question[:60])

        empty: RagState = {
            "query": item.question,
            "candidates": [],
            "reranked": [],
            "answer": "",
            "sources": [],
        }

        state = dict(empty)
        state.update(retrieve_node(state))  # type: ignore[arg-type]
        state.update(rerank_node(state))  # type: ignore[arg-type]

        reranked: list[Document] = cast(list[Document], state.get("reranked") or [])
        reranked_urls = [str(d.metadata.get("url", "")) for d in reranked]

        # retrieval@5
        hit = _score_retrieval(item.expected_source_urls, reranked_urls)

        # generate answer
        answer = _generate_answer(state, cfg)  # type: ignore[arg-type]

        # faithfulness
        faith: float | None = None
        if not skip_faithfulness:
            faith = _score_faithfulness(item.question, answer, reranked, cfg)

        results.append(
            ItemResult(
                item=item,
                reranked_urls=reranked_urls,
                answer=answer,
                retrieval_hit=hit,
                faithfulness=faith,
            )
        )

    retrieval_at_5 = sum(r.retrieval_hit for r in results) / len(results)
    faith_scores = [r.faithfulness for r in results if r.faithfulness is not None]
    faithfulness = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0

    return EvalReport(
        total=len(results),
        retrieval_at_5=retrieval_at_5,
        faithfulness=faithfulness,
        results=results,
    )


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _score_retrieval(expected_urls: list[str], reranked_urls: list[str]) -> bool:
    """Return True if any expected URL matches any reranked URL.

    Matching rules:
    - Compare after stripping trailing slash and URL fragment (``#section``).
    - An expected URL also matches if a reranked URL starts with it followed
      by ``/`` (sub-page match) or ``#`` (section anchor match).
    """
    if not expected_urls:
        return False
    for expected in expected_urls:
        exp = expected.lower().rstrip("/").split("#")[0]
        for got in reranked_urls:
            base = got.lower().rstrip("/").split("#")[0]
            if base == exp or base.startswith(exp + "/"):
                return True
    return False


def _generate_answer(state: RagState, cfg: Settings) -> str:
    result = generate_node(state)
    return str(result.get("answer", ""))


def _score_faithfulness(
    question: str,
    answer: str,
    context_docs: list[Document],
    cfg: Settings,
) -> float | None:
    if not cfg.anthropic_api_key:
        logger.warning("ANTHROPIC_API_KEY not set; skipping faithfulness scoring.")
        return None

    context = "\n\n".join(f"[{i}] {d.page_content[:500]}" for i, d in enumerate(context_docs, 1))
    prompt = _FAITHFULNESS_PROMPT.format(context=context, question=question, answer=answer)

    try:
        client = anthropic.Anthropic(api_key=cfg.anthropic_api_key.get_secret_value())
        msg = client.messages.create(
            model=cfg.anthropic_model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0]
        if raw.type != "text":
            return None
        data = json.loads(raw.text.strip())
        return 1.0 if data.get("faithful") else 0.0
    except Exception:
        logger.warning("Faithfulness scoring failed for question: %s", question[:60], exc_info=True)
        return None
