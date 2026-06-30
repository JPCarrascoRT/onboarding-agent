"""Typed application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import (
    Field,
    HttpUrl,
    SecretStr,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def _csv_to_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


class Settings(BaseSettings):
    """Application settings.

    Fields required for P1 (Confluence connectivity) are non-optional and
    will raise a clear validation error at load time if missing. Fields used
    by later phases (Anthropic, admin token) are optional and default to
    None so the P1 connection test can run before those credentials exist.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
        env_ignore_empty=True,
    )

    # --- Anthropic (used from P4 onward) ----------------------------------
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-4-5"

    # --- Confluence — required for ingestion ------------------------------
    confluence_url: HttpUrl
    confluence_username: str = Field(min_length=1)
    confluence_api_token: SecretStr

    confluence_include_spaces: tuple[str, ...] = Field(default_factory=tuple)
    confluence_exclude_spaces: tuple[str, ...] = Field(default_factory=tuple)
    confluence_max_pages: int = Field(default=2000, ge=1)

    # --- Storage (used from P3 onward) ------------------------------------
    chroma_path: Path = Path("./chroma_db")
    chroma_collection: str = "confluence"
    image_caption_cache: Path = Path("./cache/image_captions.json")
    image_caption_min_dimension: int = Field(default=100, ge=1)

    # --- Models (used from P3 onward) -------------------------------------
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"
    retrieve_k: int = Field(default=50, ge=1)
    rerank_top_n: int = Field(default=5, ge=1)
    # Minimum cross-encoder relevance score (raw logit) for the best reranked
    # document. If even the top document scores below this, the question is
    # treated as out of scope and the LLM call is skipped entirely.
    # bge-reranker-v2-m3 emits raw logits: relevant pairs trend positive,
    # irrelevant ones strongly negative. Tune against your own corpus.
    rerank_score_threshold: float = 0.0

    # --- API (used from P5 onward) ----------------------------------------
    api_port: int = Field(default=8000, ge=1, le=65535)
    admin_token: SecretStr | None = None

    @field_validator(
        "confluence_include_spaces",
        "confluence_exclude_spaces",
        mode="before",
    )
    @classmethod
    def _normalize_csv(cls, value: Any) -> tuple[str, ...]:
        return tuple(_csv_to_list(value))

    @property
    def confluence_base_url(self) -> str:
        """Confluence URL as a string with no trailing slash."""
        return str(self.confluence_url).rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide singleton Settings instance.

    Cached so repeated calls don't re-read the env file. Use this instead of
    instantiating Settings() directly outside of tests.
    """
    return Settings()  # type: ignore[call-arg]
