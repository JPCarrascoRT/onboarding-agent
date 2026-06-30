"""Tests for the LangGraph RAG pipeline.

All external services (Anthropic, Chroma, cross-encoder) are mocked so tests
run without network access or model downloads.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from onboarding_rag.graph.graph import app
from onboarding_rag.graph.nodes import extract_sources, generate, guard, rerank, retrieve
from onboarding_rag.graph.state import RagState, SourceDict
from onboarding_rag.prompts.rag_prompt import SYSTEM_PROMPT, build_user_prompt

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_DOC_1 = Document(
    page_content="Submit a ticket in the IT Jira project.",
    metadata={
        "page_id": "1",
        "page_title": "IT Access Guide",
        "section_heading": "GitHub Access",
        "url": "https://example.atlassian.net/wiki/spaces/IT/pages/1",
        "space_key": "IT",
        "content_type": "text",
        "is_atomic": False,
        "chunk_index": 0,
        "last_modified": "",
        "author": "",
        "labels": "",
        "parent_id": None,
        "parent_section_text": "",
        "section_anchor": "",
    },
)

_DOC_2 = Document(
    page_content="Access is provisioned within one business day.",
    metadata={
        "page_id": "2",
        "page_title": "IT SLAs",
        "section_heading": "Provisioning Times",
        "url": "https://example.atlassian.net/wiki/spaces/IT/pages/2",
        "space_key": "IT",
        "content_type": "text",
        "is_atomic": False,
        "chunk_index": 0,
        "last_modified": "",
        "author": "",
        "labels": "",
        "parent_id": None,
        "parent_section_text": "",
        "section_anchor": "",
    },
)

_BASE_STATE: RagState = {
    "query": "How do I get GitHub access?",
    "candidates": [],
    "reranked": [],
    "answer": "",
    "sources": [],
}


def _text_response(text: str) -> Any:
    """Build a mock Anthropic message whose single text block is ``text``."""
    content = MagicMock()
    content.type = "text"
    content.text = text
    msg = MagicMock()
    msg.content = [content]
    return msg


# ---------------------------------------------------------------------------
# guard node (pre-retrieval scope check)
# ---------------------------------------------------------------------------


class TestGuardNode:
    def _mock_verdict(self, verdict: str) -> Any:
        content = MagicMock()
        content.type = "text"
        content.text = verdict
        msg = MagicMock()
        msg.content = [content]
        return msg

    def test_blocks_when_classifier_says_other(self) -> None:
        with patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.return_value = self._mock_verdict("OTHER")
            result = guard({**_BASE_STATE, "query": "Hiiii how are you?"})  # type: ignore[arg-type]

        assert "onboarding" in result["answer"].lower()
        assert result["sources"] == []

    def test_passes_when_classifier_says_relevant(self) -> None:
        with patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.return_value = self._mock_verdict("RELEVANT")
            result = guard({**_BASE_STATE, "query": "How do I get GitHub access?"})  # type: ignore[arg-type]

        # Empty dict → no short-circuit, pipeline continues to retrieve.
        assert result == {}

    def test_fails_open_when_classifier_errors(self) -> None:
        # A classifier API error must never block a legitimate question.
        with patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.side_effect = RuntimeError("api down")
            result = guard({**_BASE_STATE, "query": "How do I get GitHub access?"})  # type: ignore[arg-type]

        assert result == {}


# ---------------------------------------------------------------------------
# retrieve node
# ---------------------------------------------------------------------------


class TestRetrieveNode:
    def test_returns_candidates_from_retriever(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [_DOC_1, _DOC_2]

        with patch(
            "onboarding_rag.graph.nodes.get_retriever",
            return_value=mock_retriever,
        ):
            state = dict(_BASE_STATE)
            result = retrieve(state)  # type: ignore[arg-type]

        assert result["candidates"] == [_DOC_1, _DOC_2]
        mock_retriever.invoke.assert_called_once_with("How do I get GitHub access?")

    def test_returns_empty_list_when_no_results(self) -> None:
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []

        with patch("onboarding_rag.graph.nodes.get_retriever", return_value=mock_retriever):
            result = retrieve(dict(_BASE_STATE))  # type: ignore[arg-type]

        assert result["candidates"] == []


# ---------------------------------------------------------------------------
# rerank node
# ---------------------------------------------------------------------------


class TestRerankNode:
    def test_reranks_candidates(self) -> None:
        mock_reranker = MagicMock()
        mock_reranker.compress_documents.return_value = [_DOC_1]
        mock_reranker.model.score.return_value = [5.0]  # above threshold

        state = {**_BASE_STATE, "candidates": [_DOC_1, _DOC_2]}
        with patch("onboarding_rag.graph.nodes.get_reranker", return_value=mock_reranker):
            result = rerank(state)  # type: ignore[arg-type]

        assert result["reranked"] == [_DOC_1]
        mock_reranker.compress_documents.assert_called_once_with(
            [_DOC_1, _DOC_2], "How do I get GitHub access?"
        )

    def test_empty_candidates_returns_fallback(self) -> None:
        mock_reranker = MagicMock()
        state = {**_BASE_STATE, "candidates": []}
        with patch("onboarding_rag.graph.nodes.get_reranker", return_value=mock_reranker):
            result = rerank(state)  # type: ignore[arg-type]

        assert result["reranked"] == []
        assert "could not find" in result["answer"].lower()
        mock_reranker.compress_documents.assert_not_called()

    def test_below_threshold_short_circuits_with_fallback(self) -> None:
        # Off-topic question: docs are retrieved but score below threshold.
        mock_reranker = MagicMock()
        mock_reranker.compress_documents.return_value = [_DOC_1]
        mock_reranker.model.score.return_value = [-7.5]  # below threshold (0.0)

        state = {**_BASE_STATE, "candidates": [_DOC_1, _DOC_2]}
        with patch("onboarding_rag.graph.nodes.get_reranker", return_value=mock_reranker):
            result = rerank(state)  # type: ignore[arg-type]

        # No relevant docs survive → fallback answer, LLM never reached.
        assert result["reranked"] == []
        assert "could not find" in result["answer"].lower()
        assert result["sources"] == []


# ---------------------------------------------------------------------------
# generate node
# ---------------------------------------------------------------------------


class TestGenerateNode:
    def _make_llm_response(self, text: str) -> Any:
        content = MagicMock()
        content.type = "text"
        content.text = text
        msg = MagicMock()
        msg.content = [content]
        return msg

    def test_returns_answer_and_sources(self) -> None:
        answer_text = "Submit a ticket [1]. Access takes one day [2]."
        state = {**_BASE_STATE, "reranked": [_DOC_1, _DOC_2]}

        with patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls:
            mock_client = mock_cls.return_value
            mock_client.messages.create.return_value = self._make_llm_response(answer_text)
            result = generate(state)  # type: ignore[arg-type]

        assert result["answer"] == answer_text
        assert len(result["sources"]) == 2
        assert result["sources"][0]["title"] == "IT Access Guide"
        assert result["sources"][1]["title"] == "IT SLAs"

    def test_no_docs_returns_fallback(self) -> None:
        state = {**_BASE_STATE, "reranked": []}
        result = generate(state)  # type: ignore[arg-type]

        assert "could not find" in result["answer"].lower()
        assert result["sources"] == []

    def test_all_reranked_docs_returned_as_sources(self) -> None:
        # All docs are returned regardless of which are cited; [N] indices stay valid.
        answer_text = "Submit a ticket [1]."  # only cites doc 1
        state = {**_BASE_STATE, "reranked": [_DOC_1, _DOC_2]}

        with patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls:
            mock_client = mock_cls.return_value
            mock_client.messages.create.return_value = self._make_llm_response(answer_text)
            result = generate(state)  # type: ignore[arg-type]

        assert len(result["sources"]) == 2
        assert result["sources"][0]["title"] == "IT Access Guide"
        assert result["sources"][1]["title"] == "IT SLAs"


# ---------------------------------------------------------------------------
# extract_sources helper
# ---------------------------------------------------------------------------


class TestExtractSources:
    def test_returns_unique_url_section_pairs(self) -> None:
        sources = extract_sources([_DOC_1, _DOC_2])
        assert len(sources) == 2  # different URLs

    def test_deduplicates_same_url_and_section(self) -> None:
        # Two chunks from the same page+section → one source entry.
        sources = extract_sources([_DOC_1, _DOC_1])
        assert len(sources) == 1

    def test_empty_docs_returns_empty(self) -> None:
        sources = extract_sources([])
        assert sources == []

    def test_source_fields_populated(self) -> None:
        sources = extract_sources([_DOC_1])
        assert sources[0] == SourceDict(
            title="IT Access Guide",
            url="https://example.atlassian.net/wiki/spaces/IT/pages/1",
            section="GitHub Access",
        )


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------


class TestBuildUserPrompt:
    def test_includes_document_number_and_title(self) -> None:
        prompt = build_user_prompt("What is the process?", [_DOC_1])
        assert "[1] IT Access Guide" in prompt
        assert "Submit a ticket" in prompt

    def test_includes_question(self) -> None:
        prompt = build_user_prompt("What is the process?", [_DOC_1])
        assert "What is the process?" in prompt

    def test_includes_source_url(self) -> None:
        prompt = build_user_prompt("Q", [_DOC_1])
        assert "https://example.atlassian.net" in prompt

    def test_section_heading_appended_when_present(self) -> None:
        prompt = build_user_prompt("Q", [_DOC_1])
        assert "GitHub Access" in prompt

    def test_multiple_docs_all_numbered(self) -> None:
        prompt = build_user_prompt("Q", [_DOC_1, _DOC_2])
        assert "[1]" in prompt
        assert "[2]" in prompt


class TestSystemPrompt:
    def test_exceeds_cache_threshold(self) -> None:
        # Anthropic requires >1 024 tokens for caching; 1 token ~ 4 chars
        assert len(SYSTEM_PROMPT) > 4096, (
            f"System prompt is only {len(SYSTEM_PROMPT)} chars "
            f"(~{len(SYSTEM_PROMPT) // 4} tokens) — must exceed ~1 024 tokens for caching"
        )

    def test_contains_citation_instructions(self) -> None:
        assert "[1]" in SYSTEM_PROMPT
        assert "citation" in SYSTEM_PROMPT.lower()

    def test_contains_grounding_rule(self) -> None:
        assert "do not invent" in SYSTEM_PROMPT.lower()


# ---------------------------------------------------------------------------
# Full graph smoke test
# ---------------------------------------------------------------------------


class TestGraphSmoke:
    def test_graph_runs_end_to_end_with_mocks(self) -> None:

        answer_text = "Submit a Jira ticket [1]."

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [_DOC_1]

        mock_reranker = MagicMock()
        mock_reranker.compress_documents.return_value = [_DOC_1]
        mock_reranker.model.score.return_value = [5.0]  # above threshold

        with (
            patch("onboarding_rag.graph.nodes.get_retriever", return_value=mock_retriever),
            patch("onboarding_rag.graph.nodes.get_reranker", return_value=mock_reranker),
            patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls,
        ):
            # 1st create() = guard classifier, 2nd = answer generation.
            mock_cls.return_value.messages.create.side_effect = [
                _text_response("RELEVANT"),
                _text_response(answer_text),
            ]
            result = app.invoke({"query": "How do I get GitHub access?"})

        assert result["answer"] == answer_text
        assert len(result["sources"]) == 1  # only _DOC_1 was reranked
        assert result["sources"][0]["title"] == "IT Access Guide"

    def test_graph_compiles_without_error(self) -> None:

        assert app is not None

    @pytest.mark.parametrize("key", ["query", "candidates", "reranked", "answer", "sources"])
    def test_graph_output_has_all_state_keys(self, key: str) -> None:

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [_DOC_1]
        mock_reranker = MagicMock()
        mock_reranker.compress_documents.return_value = [_DOC_1]
        mock_reranker.model.score.return_value = [5.0]  # above threshold

        with (
            patch("onboarding_rag.graph.nodes.get_retriever", return_value=mock_retriever),
            patch("onboarding_rag.graph.nodes.get_reranker", return_value=mock_reranker),
            patch("onboarding_rag.graph.nodes.anthropic.Anthropic") as mock_cls,
        ):
            # 1st create() = guard classifier, 2nd = answer generation.
            mock_cls.return_value.messages.create.side_effect = [
                _text_response("RELEVANT"),
                _text_response("Answer [1]."),
            ]
            result = app.invoke({"query": "How do I get GitHub access?"})

        assert key in result
