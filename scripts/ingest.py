"""Confluence ingestion CLI.

Usage examples
--------------
# Discover all spaces and page counts (no ingestion)
uv run python scripts/ingest.py --list-spaces

# Count pages without embedding anything
uv run python scripts/ingest.py --dry-run

# Full ingest (clears existing index first)
uv run python scripts/ingest.py

# Ingest only specific spaces
uv run python scripts/ingest.py --include-spaces ENG,HR

# Re-embed only pages changed since last run
uv run python scripts/ingest.py --incremental

# Override safety cap
uv run python scripts/ingest.py --max-pages 5000
"""

from __future__ import annotations

import argparse
import sys

from onboarding_rag.config import get_settings
from onboarding_rag.ingestion.confluence import ConfluenceClient
from onboarding_rag.ingestion.pipeline import ingest
from onboarding_rag.logging import configure_logging


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest Confluence into the Chroma vector store.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-spaces",
        action="store_true",
        help="Print all accessible spaces with page counts and exit.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and count pages without embedding anything.",
    )
    mode.add_argument(
        "--incremental",
        action="store_true",
        help="Only process pages modified since the last successful ingest.",
    )
    p.add_argument(
        "--include-spaces",
        metavar="KEYS",
        help="Comma-separated space keys to ingest (default: all).",
    )
    p.add_argument(
        "--exclude-spaces",
        metavar="KEYS",
        help="Comma-separated space keys to skip.",
    )
    p.add_argument(
        "--max-pages",
        type=int,
        help="Override CONFLUENCE_MAX_PAGES safety cap.",
    )
    return p.parse_args()


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> int:
    configure_logging()
    args = _parse_args()
    settings = get_settings()

    if args.list_spaces:
        client = ConfluenceClient(settings)
        print(f"\n{'Key':<16} {'Name':<40} {'Pages':>6}")
        print("-" * 65)
        total = 0
        for d in client.discover():
            print(f"{d.space.key:<16} {d.space.name:<40} {d.page_count:>6}")
            total += d.page_count
        print("-" * 65)
        print(f"{'TOTAL':<57} {total:>6}\n")
        return 0

    # CLI args take priority; fall back to .env values when not specified.
    include = _csv(args.include_spaces) or (list(settings.confluence_include_spaces) or None)
    exclude = _csv(args.exclude_spaces) or (list(settings.confluence_exclude_spaces) or None)

    try:
        result = ingest(
            settings=settings,
            include_spaces=include,
            exclude_spaces=exclude,
            incremental=args.incremental,
            max_pages=args.max_pages,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        print(
            f"\nDone. Spaces: {result.spaces_processed} | "
            f"Pages: {result.pages_processed} | "
            f"Chunks: {result.chunks_stored} | "
            f"Failed: {result.pages_failed}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
