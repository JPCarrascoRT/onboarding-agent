"""P1 acceptance test: verify Confluence connectivity end-to-end.

Run this once you have populated ``.env`` with real credentials. The script
exercises the three pieces of the Confluence client that downstream phases
depend on:

1. ``list_spaces``  — proves auth works and the URL is reachable.
2. ``count_pages``  — proves CQL search works for that token.
3. ``get_page``     — proves we can read ``body.storage`` for at least one page.

Exit codes:
    0  All three checks passed.
    1  Configuration error (missing or malformed .env values).
    2  Confluence connectivity / auth failure.
    3  Permission failure (token authenticated but cannot see any pages).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError

from onboarding_rag.config import Settings, get_settings
from onboarding_rag.ingestion.confluence import ConfluenceClient
from onboarding_rag.logging import configure_logging

logger = logging.getLogger("test_confluence")

_BODY_PREVIEW_CHARS = 240


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--page-id",
        help="Fetch this specific page ID instead of the first page of the first space.",
    )
    parser.add_argument(
        "--max-spaces-shown",
        type=int,
        default=5,
        help="Cap the number of spaces printed (the full list is still enumerated). Default: 5.",
    )
    return parser.parse_args()


def _print_header(title: str) -> None:
    print()
    print(f"  {title}")
    print(f"  {'-' * len(title)}")


def _load_settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as exc:
        print("Configuration error — .env is missing required Confluence fields:", file=sys.stderr)
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"])
            print(f"  - {loc}: {err['msg']}", file=sys.stderr)
        print(
            "\nCopy .env.example to .env and fill in CONFLUENCE_URL / "
            "CONFLUENCE_USERNAME / CONFLUENCE_API_TOKEN.",
            file=sys.stderr,
        )
        sys.exit(1)


def _check_spaces(client: ConfluenceClient, limit_shown: int) -> list[Any]:
    _print_header("1. list_spaces — auth + URL reachable")
    try:
        spaces = list(client.list_spaces())
    except HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        print(f"  FAILED  Confluence returned HTTP {status}", file=sys.stderr)
        if status == 401:
            print(
                "          Bad credentials — check CONFLUENCE_USERNAME / CONFLUENCE_API_TOKEN.",
                file=sys.stderr,
            )
        elif status == 404:
            print("          URL not found — check CONFLUENCE_URL.", file=sys.stderr)
        sys.exit(2)
    except RequestsConnectionError as exc:
        print(f"  FAILED  Connection error: {exc}", file=sys.stderr)
        print("          Check CONFLUENCE_URL and that your network can reach it.", file=sys.stderr)
        sys.exit(2)

    if not spaces:
        print("  FAILED  Authenticated, but the token sees zero global spaces.", file=sys.stderr)
        sys.exit(3)

    shown = min(limit_shown, len(spaces))
    print(f"  OK      Found {len(spaces)} global space(s). Showing first {shown}:")
    for space in spaces[:limit_shown]:
        print(f"            {space.key:<12} {space.name}")
    return spaces


def _check_count(client: ConfluenceClient, space_key: str) -> int:
    _print_header(f"2. count_pages — CQL search works (space={space_key})")
    count = client.count_pages(space_key)
    print(f"  OK      {count} page(s) in {space_key}.")
    return count


def _check_get_page(
    client: ConfluenceClient,
    spaces: list[Any],
    explicit_page_id: str | None,
) -> Mapping[str, Any]:
    _print_header("3. get_page — body.storage readable")

    page: Mapping[str, Any] | None
    if explicit_page_id:
        page = client.get_page(explicit_page_id)
    else:
        page = _first_page_anywhere(client, spaces)
    if page is None:
        print("  FAILED  No pages found in any visible space.", file=sys.stderr)
        sys.exit(3)

    title = page.get("title", "<no title>")
    body = page.get("body", {}).get("storage", {}).get("value", "") or ""
    print(f"  OK      Page id={page.get('id')!r} title={title!r}")
    print(f"          body.storage length: {len(body)} chars")
    if body:
        preview = body[:_BODY_PREVIEW_CHARS].replace("\n", " ")
        if len(body) > _BODY_PREVIEW_CHARS:
            preview += "…"
        print(f"          preview: {preview}")
    return page


def _first_page_anywhere(client: ConfluenceClient, spaces: list[Any]) -> Mapping[str, Any] | None:
    """Walk spaces in order; return the first page we can find."""
    for space in spaces:
        for page in client.iter_pages(space.key):
            return page
    return None


def main() -> int:
    configure_logging()
    args = _parse_args()

    settings = _load_settings()
    print(f"Confluence base URL: {settings.confluence_base_url}")
    print(f"Confluence user:     {settings.confluence_username}")

    client = ConfluenceClient(settings)

    spaces = _check_spaces(client, args.max_spaces_shown)
    _check_count(client, spaces[0].key)
    _check_get_page(client, spaces, args.page_id)

    _print_header("All checks passed — P1 connectivity verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
