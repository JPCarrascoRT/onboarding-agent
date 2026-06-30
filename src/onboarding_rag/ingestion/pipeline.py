"""End-to-end Confluence ingestion pipeline.

Orchestrates:
  ConfluenceClient → ConfluenceParser → chunker → Chroma

Public entry point: :func:`ingest`.  The CLI in ``scripts/ingest.py`` is a
thin wrapper around this function.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from onboarding_rag.config import Settings, get_settings
from onboarding_rag.ingestion.chunker import chunk_page
from onboarding_rag.ingestion.confluence import _PAGE_EXPAND, ConfluenceClient, DiscoveryResult
from onboarding_rag.ingestion.image_captioner import ImageCaptioner
from onboarding_rag.ingestion.parser import ConfluenceParser
from onboarding_rag.retrieval.vectorstore import get_vectorstore, reset_vectorstore

logger = logging.getLogger(__name__)

_LAST_INGEST_FILE = ".last_ingest.json"


@dataclass(frozen=True)
class IngestResult:
    spaces_processed: int
    pages_processed: int
    chunks_stored: int
    pages_failed: int
    total_pages_discovered: int


def ingest(
    *,
    settings: Settings | None = None,
    include_spaces: list[str] | None = None,
    exclude_spaces: list[str] | None = None,
    incremental: bool = False,
    max_pages: int | None = None,
    dry_run: bool = False,
    show_progress: bool = True,
) -> IngestResult:
    """Run the full ingestion pipeline.

    Parameters
    ----------
    settings:
        If ``None``, loaded from ``.env`` via ``get_settings()``.
    include_spaces:
        Whitelist of space keys. ``None`` means all discovered spaces.
    exclude_spaces:
        Blacklist of space keys applied after discovery.
    incremental:
        Only process pages modified since the last successful ingest.
    max_pages:
        Override ``settings.confluence_max_pages``.
    dry_run:
        Discover and count pages, but skip parsing / embedding / storing.
    """
    cfg = settings or get_settings()
    client = ConfluenceClient(cfg)
    parser = ConfluenceParser(captioner=ImageCaptioner(cfg))

    # Fall back to .env values when not supplied explicitly (API callers omit these).
    effective_include = (
        include_spaces
        if include_spaces is not None
        else (list(cfg.confluence_include_spaces) or None)
    )
    effective_exclude = (
        exclude_spaces
        if exclude_spaces is not None
        else (list(cfg.confluence_exclude_spaces) or None)
    )

    # ------------------------------------------------------------------ discover
    logger.info("Discovering Confluence spaces…")
    discovered = _discover_and_filter(client, effective_include, effective_exclude, show_progress)
    total_pages = sum(d.page_count for d in discovered)
    cap = max_pages or cfg.confluence_max_pages

    if total_pages > cap:
        raise RuntimeError(
            f"Discovered {total_pages} pages across {len(discovered)} spaces, "
            f"which exceeds the safety cap of {cap}. "
            f"Raise CONFLUENCE_MAX_PAGES or add spaces to CONFLUENCE_EXCLUDE_SPACES."
        )

    logger.info(
        "Ingestion plan: %d space(s), ~%d page(s) total%s",
        len(discovered),
        total_pages,
        " [DRY RUN]" if dry_run else "",
    )

    if dry_run:
        _print_dry_run(discovered, total_pages)
        return IngestResult(
            spaces_processed=0,
            pages_processed=0,
            chunks_stored=0,
            pages_failed=0,
            total_pages_discovered=total_pages,
        )

    # ------------------------------------------------------------------ prepare store
    since: datetime | None = None
    if incremental:
        since = _load_last_ingest_ts(cfg)
        if since:
            logger.info("Incremental mode: processing pages modified after %s", since.isoformat())
        else:
            logger.info("No previous ingest timestamp found; running full ingest")
    else:
        reset_vectorstore(cfg)

    vectorstore = get_vectorstore(cfg)

    # ------------------------------------------------------------------ ingest
    run_ts = datetime.now(tz=UTC)
    pages_processed, chunks_stored, pages_failed = _run_ingest_loop(
        discovered=discovered,
        client=client,
        parser=parser,
        cfg=cfg,
        vectorstore=vectorstore,
        incremental=incremental,
        since=since,
        total_pages=total_pages,
        show_progress=show_progress,
    )

    if pages_failed:
        logger.warning(
            "%d page(s) failed during ingest. The timestamp is still saved, but those "
            "pages will NOT be retried automatically on the next --incremental run. "
            "Run a full ingest (without --incremental) to pick them up.",
            pages_failed,
        )
    _save_last_ingest_ts(cfg, run_ts)

    return IngestResult(
        spaces_processed=len(discovered),
        pages_processed=pages_processed,
        chunks_stored=chunks_stored,
        pages_failed=pages_failed,
        total_pages_discovered=total_pages,
    )


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _run_ingest_loop(
    *,
    discovered: list[DiscoveryResult],
    client: ConfluenceClient,
    parser: ConfluenceParser,
    cfg: Settings,
    vectorstore: Any,
    incremental: bool,
    since: datetime | None,
    total_pages: int,
    show_progress: bool,
) -> tuple[int, int, int]:
    """Iterate every space and page; return (pages_processed, chunks_stored, pages_failed)."""
    pages_processed = chunks_stored = pages_failed = 0
    _expand = _PAGE_EXPAND  # same fields as ConfluenceClient.iter_pages to keep metadata consistent

    with tqdm(
        # Use None (indeterminate) for incremental runs — far fewer pages than total_pages.
        total=None if since else total_pages,
        unit="page",
        disable=not show_progress,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
    ) as pbar:
        for space_idx, discovery in enumerate(discovered, 1):
            space_key = discovery.space.key
            pbar.set_description(f"[{space_idx}/{len(discovered)}] {space_key}")

            pages = (
                list(_cql_all_pages(client, _build_cql(space_key, since), _expand))
                if since
                else list(client.iter_pages(space_key))
            )

            for page in pages:
                page_id = str(page.get("id", ""))
                title = str(page.get("title", ""))
                try:
                    html = page.get("body", {}).get("storage", {}).get("value", "")
                    if html:
                        markdown = parser.parse(html, page_id=page_id)
                        meta = _extract_page_metadata(page, cfg)
                        chunks = chunk_page(markdown, **meta)
                        if chunks:
                            if incremental:
                                _delete_page_chunks(vectorstore, page_id)
                            vectorstore.add_documents(chunks)
                            chunks_stored += len(chunks)
                        pages_processed += 1
                except Exception:
                    pages_failed += 1
                    logger.warning("Failed to process page %s (%s)", page_id, title, exc_info=True)
                finally:
                    pbar.update(1)
                    pbar.set_postfix(chunks=chunks_stored, failed=pages_failed, refresh=False)

    return pages_processed, chunks_stored, pages_failed


def _discover_and_filter(
    client: ConfluenceClient,
    include: list[str] | None,
    exclude: list[str] | None,
    show_progress: bool = True,
) -> list[DiscoveryResult]:
    include_set = {k.upper() for k in include} if include else None
    exclude_set = {k.upper() for k in exclude} if exclude else None

    results: list[DiscoveryResult] = []
    with tqdm(
        desc="Discovering spaces",
        unit="space",
        disable=not show_progress,
    ) as pbar:
        for space in client.list_spaces():
            pbar.set_postfix(key=space.key, refresh=False)
            if include_set and space.key.upper() not in include_set:
                pbar.update(1)
                continue
            if exclude_set and space.key.upper() in exclude_set:
                pbar.update(1)
                continue
            count = client.count_pages(space.key)
            results.append(DiscoveryResult(space=space, page_count=count))
            pbar.update(1)

    return results


def _extract_page_metadata(page: Mapping[str, Any], cfg: Settings) -> dict[str, Any]:
    space_key = page.get("space", {}).get("key", "")
    page_id = str(page.get("id", ""))
    links = page.get("_links", {})
    web_ui = str(links.get("webui", ""))
    if web_ui:
        url = f"{cfg.confluence_base_url}{web_ui}"
    else:
        url = f"{cfg.confluence_base_url}/spaces/{space_key}/pages/{page_id}"

    version = page.get("version", {})
    last_modified = str(version.get("when", ""))
    author = str(version.get("by", {}).get("displayName", ""))

    raw_labels = page.get("metadata", {}).get("labels", {}).get("results", [])
    labels = [str(lbl.get("name", "")) for lbl in raw_labels if lbl.get("name")]

    ancestors = page.get("ancestors", [])
    parent_id = str(ancestors[-1]["id"]) if ancestors and ancestors[-1].get("id") else None

    return {
        "page_id": page_id,
        "page_title": str(page.get("title", "") or ""),
        "space_key": space_key,
        "url": url,
        "last_modified": last_modified,
        "author": author,
        "labels": labels,
        "parent_id": parent_id,
    }


_SAFE_SPACE_KEY_RE = re.compile(r"^[A-Z0-9_~]+$", re.IGNORECASE)
_CQL_PAGE_SIZE = 100


def _validate_space_key(space_key: str) -> None:
    if not _SAFE_SPACE_KEY_RE.match(space_key):
        raise ValueError(f"Invalid space key: {space_key!r}")


def _build_cql(space_key: str, since: datetime | None) -> str:
    _validate_space_key(space_key)
    base = f'space="{space_key}" AND type=page'
    if since:
        ts = since.strftime("%Y-%m-%d %H:%M")
        base += f' AND lastmodified > "{ts}"'
    return base


def _cql_all_pages(client: ConfluenceClient, cql: str, expand: str) -> Iterator[Mapping[str, Any]]:
    """Paginate through all CQL results with retry, yielding one page dict at a time."""
    start = 0
    while True:
        payload = client._with_retry(
            "cql_all_pages",
            client.raw.cql,
            cql=cql,
            start=start,
            limit=_CQL_PAGE_SIZE,
            expand=expand,
        )
        results: list[Mapping[str, Any]] = payload.get("results", [])
        yield from results
        if len(results) < _CQL_PAGE_SIZE:
            break
        start += _CQL_PAGE_SIZE


def _delete_page_chunks(vectorstore: Any, page_id: str) -> None:
    try:
        vectorstore._collection.delete(where={"page_id": page_id})
    except Exception:
        logger.warning("Could not delete existing chunks for page %s", page_id, exc_info=True)


def _ts_file(cfg: Settings) -> Path:
    return Path(cfg.chroma_path) / _LAST_INGEST_FILE


def _load_last_ingest_ts(cfg: Settings) -> datetime | None:
    path = _ts_file(cfg)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        recorded_model = data.get("embedding_model")
        if recorded_model and recorded_model != cfg.embedding_model:
            logger.warning(
                "Embedding model changed (%s → %s); ignoring last-ingest timestamp "
                "and forcing full re-ingest to avoid a mixed-model index.",
                recorded_model,
                cfg.embedding_model,
            )
            return None
        return datetime.fromisoformat(data["last_ingest"])
    except (OSError, json.JSONDecodeError, KeyError, ValueError):
        return None


def _save_last_ingest_ts(cfg: Settings, ts: datetime) -> None:
    path = _ts_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        {
            "last_ingest": ts.isoformat(),
            "embedding_model": cfg.embedding_model,
        }
    )
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".ingest_ts_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        Path(tmp_path).replace(path)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def _print_dry_run(discovered: list[DiscoveryResult], total: int) -> None:
    print(f"\n{'Space':<16} {'Name':<40} {'Pages':>6}")
    print("-" * 65)
    for d in discovered:
        print(f"{d.space.key:<16} {d.space.name:<40} {d.page_count:>6}")
    print("-" * 65)
    print(f"{'TOTAL':<57} {total:>6}")
