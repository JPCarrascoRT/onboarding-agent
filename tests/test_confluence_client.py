"""Tests for the Confluence client wrapper.

The underlying ``atlassian.Confluence`` SDK is replaced with a ``unittest.mock``
so these tests never make a real network call.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from requests.exceptions import HTTPError
from requests.models import Response

from onboarding_rag.config import Settings
from onboarding_rag.ingestion.confluence import (
    ConfluenceClient,
    DiscoveryResult,
    SpaceInfo,
)


def _settings() -> Settings:
    # pydantic coerces these string fields to HttpUrl / SecretStr at runtime —
    # the arg-type ignores acknowledge that mypy cannot see the validators.
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        confluence_url="https://example.atlassian.net/wiki",  # type: ignore[arg-type]
        confluence_username="user",
        confluence_api_token="secret",  # type: ignore[arg-type]
    )


def _http_error(status: int) -> HTTPError:
    resp = Response()
    resp.status_code = status
    return HTTPError(f"status {status}", response=resp)


@pytest.fixture()
def client_and_sdk() -> tuple[ConfluenceClient, MagicMock]:
    client = ConfluenceClient(_settings())
    sdk = MagicMock()
    client._client = sdk  # bypass the lazy constructor
    return client, sdk


class TestRetry:
    def test_retries_on_429_then_succeeds(
        self,
        client_and_sdk: tuple[ConfluenceClient, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client, _ = client_and_sdk
        monkeypatch.setattr("time.sleep", lambda _s: None)  # no delays in tests

        attempts: list[int] = []

        def flaky() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise _http_error(429)
            return "ok"

        result = client._with_retry("test_op", flaky)
        assert result == "ok"
        assert len(attempts) == 3

    def test_retries_on_5xx(
        self,
        client_and_sdk: tuple[ConfluenceClient, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client, _ = client_and_sdk
        monkeypatch.setattr("time.sleep", lambda _s: None)
        attempts: list[int] = []

        def flaky() -> str:
            attempts.append(1)
            if len(attempts) < 2:
                raise _http_error(503)
            return "ok"

        assert client._with_retry("test_op", flaky) == "ok"

    def test_non_retryable_raises_immediately(
        self,
        client_and_sdk: tuple[ConfluenceClient, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client, _ = client_and_sdk
        monkeypatch.setattr("time.sleep", lambda _s: None)
        attempts: list[int] = []

        def fn() -> None:
            attempts.append(1)
            raise _http_error(401)

        with pytest.raises(HTTPError):
            client._with_retry("test_op", fn)
        assert len(attempts) == 1  # no retry

    def test_max_retries_exhausted_raises(
        self,
        client_and_sdk: tuple[ConfluenceClient, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client, _ = client_and_sdk
        monkeypatch.setattr("time.sleep", lambda _s: None)

        def always_429() -> None:
            raise _http_error(429)

        with pytest.raises(HTTPError):
            client._with_retry("test_op", always_429)


class TestListSpaces:
    def test_yields_normalised_space_info(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        sdk.get_all_spaces.return_value = {
            "results": [
                {"key": "ENG", "name": "Engineering", "type": "global", "status": "current"},
                {"key": "HR", "name": "People", "type": "global", "status": "current"},
            ]
        }

        spaces = list(client.list_spaces())
        assert spaces == [
            SpaceInfo(key="ENG", name="Engineering", type="global", status="current"),
            SpaceInfo(key="HR", name="People", type="global", status="current"),
        ]

    def test_paginates_until_short_batch(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        full = [
            {"key": f"S{i}", "name": f"Space {i}", "type": "global", "status": "current"}
            for i in range(100)
        ]
        short = [{"key": "TAIL", "name": "Tail", "type": "global", "status": "current"}]
        sdk.get_all_spaces.side_effect = [{"results": full}, {"results": short}]

        spaces = list(client.list_spaces())
        assert len(spaces) == 101
        assert sdk.get_all_spaces.call_count == 2


class TestIterPages:
    def test_yields_all_pages_across_batches(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        full = [{"id": str(i)} for i in range(100)]
        short = [{"id": "100"}, {"id": "101"}]
        sdk.get_all_pages_from_space.side_effect = [full, short]

        pages = list(client.iter_pages("ENG"))
        assert len(pages) == 102
        assert sdk.get_all_pages_from_space.call_count == 2

    def test_empty_space_returns_no_pages(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        sdk.get_all_pages_from_space.return_value = []
        assert list(client.iter_pages("EMPTY")) == []


class TestGetPage:
    def test_returns_page_with_expansion(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        page: dict[str, Any] = {
            "id": "42",
            "title": "Hello",
            "body": {"storage": {"value": "<p>hi</p>"}},
        }
        sdk.get_page_by_id.return_value = page

        result = client.get_page("42")
        assert result is page
        sdk.get_page_by_id.assert_called_once()
        _, kwargs = sdk.get_page_by_id.call_args
        assert kwargs["page_id"] == "42"
        assert "body.storage" in kwargs["expand"]


class TestCountPages:
    def test_returns_total_size(self, client_and_sdk: tuple[ConfluenceClient, MagicMock]) -> None:
        client, sdk = client_and_sdk
        sdk.cql.return_value = {"totalSize": 7, "results": []}
        assert client.count_pages("ENG") == 7

    def test_missing_total_size_defaults_to_zero(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        sdk.cql.return_value = {}
        assert client.count_pages("ENG") == 0


class TestDiscover:
    def test_combines_spaces_and_counts(
        self, client_and_sdk: tuple[ConfluenceClient, MagicMock]
    ) -> None:
        client, sdk = client_and_sdk
        sdk.get_all_spaces.return_value = {
            "results": [
                {"key": "ENG", "name": "Engineering", "type": "global", "status": "current"},
                {"key": "HR", "name": "People", "type": "global", "status": "current"},
            ]
        }
        sdk.cql.side_effect = [
            {"totalSize": 12},
            {"totalSize": 4},
        ]

        report = client.discover()
        assert report == [
            DiscoveryResult(
                space=SpaceInfo(key="ENG", name="Engineering", type="global", status="current"),
                page_count=12,
            ),
            DiscoveryResult(
                space=SpaceInfo(key="HR", name="People", type="global", status="current"),
                page_count=4,
            ),
        ]


class TestIsCloud:
    def test_atlassian_net_is_cloud(self) -> None:
        assert ConfluenceClient._is_cloud("https://example.atlassian.net/wiki") is True

    def test_self_hosted_is_not_cloud(self) -> None:
        assert ConfluenceClient._is_cloud("https://confluence.example.com") is False
