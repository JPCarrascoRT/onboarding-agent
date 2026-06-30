"""Tests for the FastAPI endpoints.

All heavy dependencies (LangGraph app, Chroma, Anthropic) are mocked so
tests run without network access, model downloads, or a real vector store.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from onboarding_rag.api.main import app
from onboarding_rag.config import get_settings
from onboarding_rag.ingestion.pipeline import IngestResult

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

_DOC = Document(
    page_content="Submit a Jira ticket for access.",
    metadata={
        "page_id": "1",
        "page_title": "IT Guide",
        "section_heading": "Access Requests",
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

_GRAPH_RESULT: dict[str, Any] = {
    "query": "How do I get access?",
    "candidates": [_DOC],
    "reranked": [_DOC],
    "answer": "Submit a Jira ticket [1].",
    "sources": [
        {
            "title": "IT Guide",
            "url": "https://example.atlassian.net/wiki/spaces/IT/pages/1",
            "section": "Access Requests",
        }
    ],
}


@pytest.fixture()
def client() -> TestClient:
    """TestClient with lifespan disabled to avoid loading real models."""
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------------------


class TestChatEndpoint:
    def test_returns_answer_and_sources(self, client: TestClient) -> None:
        with patch("onboarding_rag.api.main.rag_app") as mock_app:
            mock_app.ainvoke = AsyncMock(return_value=_GRAPH_RESULT)
            resp = client.post("/chat", json={"query": "How do I get access?"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "Submit a Jira ticket [1]."
        assert len(body["sources"]) == 1
        assert body["sources"][0]["title"] == "IT Guide"
        assert "latency_ms" in body

    def test_empty_query_rejected(self, client: TestClient) -> None:
        resp = client.post("/chat", json={"query": ""})
        assert resp.status_code == 422

    def test_missing_query_rejected(self, client: TestClient) -> None:
        resp = client.post("/chat", json={})
        assert resp.status_code == 422

    def test_optional_conversation_id_accepted(self, client: TestClient) -> None:
        with patch("onboarding_rag.api.main.rag_app") as mock_app:
            mock_app.ainvoke = AsyncMock(return_value=_GRAPH_RESULT)
            resp = client.post("/chat", json={"query": "test", "conversation_id": "abc-123"})
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /chat/stream
# ---------------------------------------------------------------------------


class TestChatStreamEndpoint:
    def _mock_retrieve(self, _state: Any) -> dict[str, Any]:
        return {"candidates": [_DOC]}

    def _mock_rerank(self, _state: Any) -> dict[str, Any]:
        return {"reranked": [_DOC]}

    def _make_async_stream(self, tokens: list[str]) -> Any:
        """Build an async context-manager mock for AsyncAnthropic.messages.stream."""

        async def _aiter() -> Any:
            for t in tokens:
                yield t

        mock_stream = MagicMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_stream)
        mock_stream.__aexit__ = AsyncMock(return_value=False)
        mock_stream.text_stream = _aiter()
        return mock_stream

    def test_streams_tokens_then_sources(self, client: TestClient) -> None:
        tokens = ["Submit ", "a ", "ticket ", "[1]."]
        mock_stream = self._make_async_stream(tokens)

        with (
            patch("onboarding_rag.api.main.retrieve_node", side_effect=self._mock_retrieve),
            patch("onboarding_rag.api.main.rerank_node", side_effect=self._mock_rerank),
            patch("onboarding_rag.api.main.anthropic_sdk.AsyncAnthropic") as mock_cls,
        ):
            mock_cls.return_value.messages.stream.return_value = mock_stream
            resp = client.post("/chat/stream", json={"query": "How do I get access?"})

        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        data_lines = [ln for ln in resp.text.split("\n") if ln.startswith("data:")]
        events = [ln[len("data: ") :] for ln in data_lines]

        token_events = [e for e in events if '"type": "token"' in e]
        source_events = [e for e in events if '"type": "sources"' in e]

        assert len(token_events) == len(tokens)
        assert len(source_events) == 1
        assert events[-1] == "[DONE]"

    def test_empty_reranked_returns_fallback(self, client: TestClient) -> None:
        with (
            patch("onboarding_rag.api.main.retrieve_node", return_value={"candidates": []}),
            patch("onboarding_rag.api.main.rerank_node", return_value={"reranked": []}),
        ):
            resp = client.post("/chat/stream", json={"query": "unknown"})

        assert resp.status_code == 200
        data_lines = [ln for ln in resp.text.split("\n") if ln.startswith("data:")]
        full = " ".join(data_lines)
        assert "could not find" in full.lower()


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_returns_ok_and_doc_count(self, client: TestClient) -> None:
        with patch("onboarding_rag.api.main.get_chroma_doc_count", return_value=1234):
            resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["chroma_documents"] == 1234


# ---------------------------------------------------------------------------
# POST /admin/ingest
# ---------------------------------------------------------------------------


class TestAdminIngestEndpoint:
    def test_requires_bearer_token(self, client: TestClient) -> None:
        resp = client.post("/admin/ingest")
        assert resp.status_code == 401

    def test_rejects_wrong_token(self, client: TestClient) -> None:
        resp = client.post("/admin/ingest", headers={"Authorization": "Bearer wrong-token"})
        assert resp.status_code == 401

    def test_accepts_correct_token_and_returns_result(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ADMIN_TOKEN", "test-token")
        get_settings.cache_clear()

        mock_result = IngestResult(
            spaces_processed=3,
            pages_processed=50,
            chunks_stored=200,
            pages_failed=0,
            total_pages_discovered=50,
        )

        with patch("onboarding_rag.api.main.ingest", return_value=mock_result):
            resp = client.post(
                "/admin/ingest",
                headers={"Authorization": "Bearer test-token"},
                json={"incremental": False},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["spaces_processed"] == 3
        assert body["chunks_stored"] == 200

    def test_incremental_flag_forwarded(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ADMIN_TOKEN", "tok")
        get_settings.cache_clear()

        mock_result = IngestResult(0, 0, 0, 0, 0)

        with patch("onboarding_rag.api.main.ingest", return_value=mock_result) as mock_ingest:
            client.post(
                "/admin/ingest",
                headers={"Authorization": "Bearer tok"},
                json={"incremental": True},
            )

        mock_ingest.assert_called_once_with(incremental=True)
