"""Split parsed Confluence Markdown into LangChain Documents.

Strategy
--------
1. Split by Markdown headers (H1-H3) using :class:`MarkdownHeaderTextSplitter`.
2. Detect the content type of each section (text, code, table, image_caption,
   mixed).
3. Sections that contain a table are always kept atomic — splitting a Markdown
   table destroys its structure.
4. Code blocks over ``_CODE_ATOMIC_CHARS`` characters are kept atomic — splitting
   mid-function destroys executability cues.
5. Large text-only sections are further split with
   :class:`RecursiveCharacterTextSplitter`.

Each emitted :class:`~langchain_core.documents.Document` carries the full
metadata schema expected by the retrieval layer.
"""

from __future__ import annotations

import logging
import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

_CHAR_CHUNK_SIZE = 2000  # ≈ 500 tokens for English prose
_CHAR_CHUNK_OVERLAP = 200  # ≈ 50 tokens
_CODE_ATOMIC_CHARS = 400  # ~100 tokens — keep large code blocks unsplit
# BGE-M3 has an 8192-token context window; warn when a chunk approaches it.
# 24 000 chars ≈ 6 000 tokens — leaves headroom and flags oversized tables/code.
_ATOMIC_WARN_CHARS = 24_000

_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=_HEADERS_TO_SPLIT_ON,
    strip_headers=False,
)
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=_CHAR_CHUNK_SIZE,
    chunk_overlap=_CHAR_CHUNK_OVERLAP,
)


def chunk_page(
    markdown: str,
    *,
    page_id: str,
    page_title: str,
    space_key: str,
    url: str,
    last_modified: str,
    author: str,
    labels: list[str],
    parent_id: str | None,
) -> list[Document]:
    """Split page Markdown into Documents with the full metadata schema.

    Parameters
    ----------
    markdown:
        Clean Markdown output from :class:`~onboarding_rag.ingestion.parser.ConfluenceParser`.
    page_id, page_title, space_key, url, last_modified, author, labels, parent_id:
        Page-level metadata forwarded from the Confluence API response.
    """
    if not markdown.strip():
        return []

    base_meta: dict[str, object] = {
        "page_id": page_id,
        "page_title": page_title,
        "space_key": space_key,
        "url": url,
        "last_modified": last_modified,
        "author": author,
        "labels": ",".join(labels),  # Chroma metadata must be scalar
        "parent_id": parent_id,
    }

    sections = _HEADER_SPLITTER.split_text(markdown)
    docs: list[Document] = []

    for section in sections:
        heading = _extract_heading(section.metadata)
        anchor = _slugify(heading)
        content_type = _detect_content_type(section.page_content)
        atomic = _is_atomic(section.page_content, content_type)

        section_meta = {
            **base_meta,
            "section_heading": heading,
            "section_anchor": anchor,
            "content_type": content_type,
            "is_atomic": atomic,
            "parent_section_text": section.page_content[:500],
        }

        if atomic:
            if len(section.page_content) > _ATOMIC_WARN_CHARS:
                logger.warning(
                    "Atomic chunk for '%s' is %d chars (~%d tokens) — "
                    "may exceed BGE-M3's 8192-token context and be silently truncated.",
                    heading or "unknown section",
                    len(section.page_content),
                    len(section.page_content) // 4,
                )
            docs.append(Document(page_content=section.page_content, metadata=section_meta))
        else:
            sub_texts = _TEXT_SPLITTER.split_text(section.page_content)
            for sub in sub_texts:
                docs.append(
                    Document(
                        page_content=sub,
                        metadata={
                            **section_meta,
                            "content_type": _detect_content_type(sub),
                            "is_atomic": False,
                        },
                    )
                )

    for idx, doc in enumerate(docs):
        doc.metadata["chunk_index"] = idx

    return docs


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _extract_heading(metadata: dict[str, str]) -> str:
    for key in ("h3", "h2", "h1"):
        if key in metadata:
            return metadata[key]
    return ""


def _slugify(text: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[\s]+", "-", slug).strip("-")


def _detect_content_type(text: str) -> str:
    has_code = "```" in text
    has_table = bool(re.search(r"^\|.+\|", text, re.MULTILINE))
    has_image = "[Image:" in text

    count = sum([has_code, has_table, has_image])
    if count > 1:
        return "mixed"
    if has_code:
        return "code"
    if has_table:
        return "table"
    if has_image:
        return "image_caption"
    return "text"


def _is_atomic(text: str, content_type: str) -> bool:
    if content_type in ("table", "mixed"):
        return True
    if content_type == "code":
        blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
        return sum(len(b) for b in blocks) > _CODE_ATOMIC_CHARS
    return False
