"""Thin retrying wrapper around ``atlassian-python-api``'s Confluence client.

Exposes the four operations the ingestion pipeline needs:

* :meth:`ConfluenceClient.list_spaces` — iterate accessible spaces.
* :meth:`ConfluenceClient.iter_pages`  — paginate every page in a space.
* :meth:`ConfluenceClient.get_page`    — fetch one page (with body.storage).
* :meth:`ConfluenceClient.discover`    — combine the above into a discovery report.

Retry behaviour: any ``429`` (rate-limited) or ``5xx`` response triggers
exponential backoff up to ``_MAX_RETRIES`` attempts. Any other HTTP error
propagates immediately so callers can react (e.g. ``401`` on bad credentials).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from atlassian import Confluence
from requests.exceptions import HTTPError

from onboarding_rag.config import Settings

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Page-size constants — the plan caps at 100/page for read APIs.
_SPACE_PAGE_SIZE = 100
_PAGE_PAGE_SIZE = 100

# Retry constants.
_MAX_RETRIES = 5
_BASE_DELAY_S = 1.0
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

# Confluence fields we always request when loading a page.
_PAGE_EXPAND = "body.storage,version,space,ancestors,metadata.labels"


@dataclass(frozen=True)
class SpaceInfo:
    """Minimal view of a Confluence space."""

    key: str
    name: str
    type: str  # "global" or "personal"
    status: str  # "current" or "archived"


@dataclass(frozen=True)
class DiscoveryResult:
    """A space plus the count of pages currently inside it."""

    space: SpaceInfo
    page_count: int


class ConfluenceClient:
    """Confluence client with retries and paginating iterators.

    Construct from a :class:`onboarding_rag.config.Settings` instance — the
    underlying ``Confluence`` SDK object is created lazily on first use so
    bad credentials only fail at the actual call site.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Confluence | None = None

    @property
    def raw(self) -> Confluence:
        """The underlying SDK client. Lazy so credentials are validated lazily."""
        if self._client is None:
            self._client = Confluence(
                url=self._settings.confluence_base_url,
                username=self._settings.confluence_username,
                password=self._settings.confluence_api_token.get_secret_value(),
                cloud=self._is_cloud(self._settings.confluence_base_url),
            )
        return self._client

    @staticmethod
    def _is_cloud(url: str) -> bool:
        """Heuristic — Atlassian Cloud instances always live on ``*.atlassian.net``."""
        return ".atlassian.net" in url

    # ------------------------------------------------------------------ retry
    def _with_retry(
        self,
        op: str,
        fn: Callable[..., _T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        last_exc: HTTPError | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                return fn(*args, **kwargs)
            except HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status not in _RETRYABLE_STATUSES:
                    raise
                last_exc = exc
                if attempt == _MAX_RETRIES - 1:
                    break
                delay = _BASE_DELAY_S * (2**attempt)
                if exc.response is not None:
                    retry_after = exc.response.headers.get("Retry-After")
                    if retry_after:
                        delay = max(delay, float(retry_after))
                logger.warning(
                    "Confluence %s on %s — backing off %.1fs (attempt %d/%d)",
                    status,
                    op,
                    delay,
                    attempt + 1,
                    _MAX_RETRIES,
                )
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------ public
    def list_spaces(
        self,
        *,
        space_type: str = "global",
        status: str = "current",
    ) -> Iterator[SpaceInfo]:
        """Yield every space matching ``space_type`` and ``status``.

        Defaults skip personal user-home spaces and archived spaces — both are
        usually noise for onboarding content.
        """
        start = 0
        while True:
            batch = self._with_retry(
                "list_spaces",
                self.raw.get_all_spaces,
                start=start,
                limit=_SPACE_PAGE_SIZE,
                space_type=space_type,
                space_status=status,
            )
            results = self._results(batch)
            for raw_space in results:
                yield SpaceInfo(
                    key=raw_space["key"],
                    name=raw_space.get("name", raw_space["key"]),
                    type=raw_space.get("type", space_type),
                    status=raw_space.get("status", status),
                )
            if len(results) < _SPACE_PAGE_SIZE:
                return
            start += _SPACE_PAGE_SIZE

    def iter_pages(self, space_key: str) -> Iterator[Mapping[str, Any]]:
        """Yield every page in ``space_key`` with body.storage expanded."""
        start = 0
        while True:
            batch = self._with_retry(
                "iter_pages",
                self.raw.get_all_pages_from_space,
                space=space_key,
                start=start,
                limit=_PAGE_PAGE_SIZE,
                expand=_PAGE_EXPAND,
            )
            # _results normalises both dict ({"results": [...]}) and list responses.
            results = self._results(batch)
            if not results:
                return
            yield from results
            if len(results) < _PAGE_PAGE_SIZE:
                return
            start += _PAGE_PAGE_SIZE

    def get_page(self, page_id: str) -> Mapping[str, Any]:
        """Fetch a single page by ID with body.storage expanded."""
        return cast(
            Mapping[str, Any],
            self._with_retry(
                "get_page",
                self.raw.get_page_by_id,
                page_id=page_id,
                expand=_PAGE_EXPAND,
            ),
        )

    def count_pages(self, space_key: str) -> int:
        """Cheap page-count via CQL ``totalSize``."""
        cql = f'space="{space_key}" AND type=page'
        batch = self._with_retry(
            "count_pages",
            self.raw.cql,
            cql=cql,
            limit=0,
        )
        return int(batch.get("totalSize", 0))

    def discover(
        self,
        *,
        space_type: str = "global",
        status: str = "current",
    ) -> list[DiscoveryResult]:
        """Enumerate all matching spaces with their page counts.

        Used by ``--list-spaces`` and the dry-run mode of the ingestion CLI.
        """
        report: list[DiscoveryResult] = []
        for space in self.list_spaces(space_type=space_type, status=status):
            count = self.count_pages(space.key)
            logger.info("discovered space %s (%s): %d pages", space.key, space.name, count)
            report.append(DiscoveryResult(space=space, page_count=count))
        return report

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _results(payload: Mapping[str, Any] | list[Any]) -> list[Mapping[str, Any]]:
        """Normalise the ``{results: [...]}`` / bare-list responses Atlassian returns."""
        if isinstance(payload, list):
            return payload
        return list(payload.get("results", []))
