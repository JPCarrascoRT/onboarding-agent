"""Tests for the Confluence Markdown chunker."""

from __future__ import annotations

from onboarding_rag.ingestion.chunker import (
    _detect_content_type,
    _is_atomic,
    _slugify,
    chunk_page,
)

# Shared minimal metadata passed to all chunk_page calls.
_META = dict(
    page_id="1",
    page_title="Test Page",
    space_key="TST",
    url="https://example.atlassian.net/wiki/spaces/TST/pages/1",
    last_modified="2026-01-01T00:00:00Z",
    author="Alice",
    labels=["onboarding"],
    parent_id=None,
)


class TestDetectContentType:
    def test_plain_text(self) -> None:
        assert _detect_content_type("Just some text.") == "text"

    def test_fenced_code(self) -> None:
        assert _detect_content_type("```python\nx = 1\n```") == "code"

    def test_table(self) -> None:
        assert _detect_content_type("| A | B |\n|---|---|\n| 1 | 2 |") == "table"

    def test_image_caption(self) -> None:
        assert _detect_content_type("[Image: Architecture diagram]") == "image_caption"

    def test_mixed_code_and_table(self) -> None:
        text = "```python\nx=1\n```\n| A | B |\n|---|---|\n"
        assert _detect_content_type(text) == "mixed"


class TestIsAtomic:
    def test_table_always_atomic(self) -> None:
        assert _is_atomic("| A | B |\n|---|---|\n| 1 | 2 |", "table") is True

    def test_mixed_always_atomic(self) -> None:
        assert _is_atomic("some mixed content", "mixed") is True

    def test_large_code_is_atomic(self) -> None:
        big_code = "x = 1\n" * 100  # well over 400 chars
        text = f"```python\n{big_code}\n```"
        assert _is_atomic(text, "code") is True

    def test_small_code_not_atomic(self) -> None:
        assert _is_atomic("```python\nx = 1\n```", "code") is False

    def test_plain_text_not_atomic(self) -> None:
        assert _is_atomic("Just prose.", "text") is False


class TestSlugify:
    def test_lowercase_spaces_to_dashes(self) -> None:
        assert _slugify("Hello World") == "hello-world"

    def test_strips_special_chars(self) -> None:
        assert _slugify("Setup & Config!") == "setup-config"

    def test_empty_string(self) -> None:
        assert _slugify("") == ""


class TestChunkPage:
    def test_empty_markdown_returns_no_docs(self) -> None:
        assert chunk_page("", **_META) == []

    def test_whitespace_only_returns_no_docs(self) -> None:
        assert chunk_page("   \n\n   ", **_META) == []

    def test_chunk_index_is_sequential(self) -> None:
        md = "# Intro\nSome text.\n## Setup\nMore text.\n"
        docs = chunk_page(md, **_META)
        indices = [d.metadata["chunk_index"] for d in docs]
        assert indices == list(range(len(docs)))

    def test_metadata_propagated_to_all_chunks(self) -> None:
        md = "# Title\nContent here.\n"
        docs = chunk_page(md, **_META)
        for doc in docs:
            assert doc.metadata["page_id"] == "1"
            assert doc.metadata["page_title"] == "Test Page"
            assert doc.metadata["space_key"] == "TST"
            assert doc.metadata["labels"] == "onboarding"

    def test_section_heading_extracted(self) -> None:
        md = "# Overview\nIntro text.\n## Details\nDetail text.\n"
        docs = chunk_page(md, **_META)
        headings = {d.metadata["section_heading"] for d in docs}
        assert "Overview" in headings
        assert "Details" in headings

    def test_table_chunk_is_atomic(self) -> None:
        md = "# Data\n| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n"
        docs = chunk_page(md, **_META)
        table_docs = [d for d in docs if d.metadata["content_type"] == "table"]
        assert table_docs, "Expected at least one table chunk"
        assert all(d.metadata["is_atomic"] for d in table_docs)

    def test_large_code_chunk_is_atomic(self) -> None:
        big_code = "x = 1\n" * 100
        md = f"# Code\n```python\n{big_code}\n```\n"
        docs = chunk_page(md, **_META)
        code_docs = [d for d in docs if d.metadata["content_type"] == "code"]
        assert code_docs, "Expected at least one code chunk"
        assert all(d.metadata["is_atomic"] for d in code_docs)

    def test_plain_text_section_not_atomic(self) -> None:
        md = "# Intro\nThis is just plain text.\n"
        docs = chunk_page(md, **_META)
        assert all(not d.metadata["is_atomic"] for d in docs)

    def test_long_text_split_into_multiple_chunks(self) -> None:
        # Generate a section > 2000 chars that has no tables or code.
        long_prose = "This is a sentence about onboarding. " * 80
        md = f"# Big Section\n{long_prose}\n"
        docs = chunk_page(md, **_META)
        assert len(docs) > 1

    def test_parent_section_text_stored(self) -> None:
        md = "# Intro\nSome text.\n"
        docs = chunk_page(md, **_META)
        for doc in docs:
            assert "parent_section_text" in doc.metadata

    def test_parent_id_none_when_no_ancestors(self) -> None:
        md = "# Title\nContent.\n"
        docs = chunk_page(md, **_META)
        for doc in docs:
            assert doc.metadata["parent_id"] is None
