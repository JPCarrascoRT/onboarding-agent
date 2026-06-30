"""Tests for onboarding_rag.config."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from onboarding_rag.config import Settings, _csv_to_list, get_settings


def _make(**overrides: object) -> Settings:
    """Build a Settings instance with the minimum required fields, ignoring .env."""
    base: dict[str, object] = {
        "confluence_url": "https://example.atlassian.net/wiki",
        "confluence_username": "user",
        "confluence_api_token": "secret",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg,arg-type]


class TestCsvToList:
    def test_empty_string_returns_empty(self) -> None:
        assert _csv_to_list("") == []

    def test_none_returns_empty(self) -> None:
        assert _csv_to_list(None) == []

    def test_single_value(self) -> None:
        assert _csv_to_list("ENG") == ["ENG"]

    def test_multiple_values_with_whitespace(self) -> None:
        assert _csv_to_list("ENG, HR ,  ONBOARD") == ["ENG", "HR", "ONBOARD"]

    def test_drops_empty_segments(self) -> None:
        assert _csv_to_list("A,,B,") == ["A", "B"]

    def test_passthrough_list(self) -> None:
        assert _csv_to_list(["A", "B"]) == ["A", "B"]


class TestSettings:
    def test_missing_confluence_fields_raises(self) -> None:
        with pytest.raises(ValidationError):
            Settings(_env_file=None)  # type: ignore[call-arg]

    def test_defaults_populate(self) -> None:
        s = _make()
        assert s.confluence_max_pages == 2000
        assert s.embedding_model == "BAAI/bge-m3"
        assert s.reranker_model == "BAAI/bge-reranker-v2-m3"
        assert s.retrieve_k == 50
        assert s.rerank_top_n == 5
        assert s.api_port == 8000

    def test_optional_anthropic_key_defaults_to_none(self) -> None:
        s = _make()
        assert s.anthropic_api_key is None

    def test_secret_token_is_secretstr(self) -> None:
        s = _make()
        assert isinstance(s.confluence_api_token, SecretStr)
        assert s.confluence_api_token.get_secret_value() == "secret"

    def test_base_url_strips_trailing_slash(self) -> None:
        s = _make(confluence_url="https://example.atlassian.net/wiki/")
        assert s.confluence_base_url == "https://example.atlassian.net/wiki"

    def test_csv_env_parses_to_list(self) -> None:
        s = _make(confluence_include_spaces="ENG, HR")
        assert s.confluence_include_spaces == ("ENG", "HR")

    def test_max_pages_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            _make(confluence_max_pages=0)

    def test_frozen_settings_are_immutable(self) -> None:
        s = _make()
        with pytest.raises(ValidationError):
            s.confluence_max_pages = 1


class TestGetSettings:
    def test_get_settings_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Reset the lru_cache so this test is hermetic.
        get_settings.cache_clear()
        monkeypatch.setenv("CONFLUENCE_URL", "https://example.atlassian.net/wiki")
        monkeypatch.setenv("CONFLUENCE_USERNAME", "user")
        monkeypatch.setenv("CONFLUENCE_API_TOKEN", "secret")
        a = get_settings()
        b = get_settings()
        assert a is b
        get_settings.cache_clear()
