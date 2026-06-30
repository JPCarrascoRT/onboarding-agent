"""Convert Confluence ``body.storage`` XHTML to clean Markdown.

Two-pass approach:
1. Preprocess the BeautifulSoup tree in-place: dispatch Confluence-specific
   macros and elements to dedicated handlers that replace them with standard
   HTML (or inert text) that markdownify understands.
2. Run markdownify on the resulting tree to produce Markdown.

The dispatcher is intentionally table-driven: adding support for a new macro
type means adding one entry to ``_MACRO_HANDLERS`` and writing a method.
"""

from __future__ import annotations

import logging
import re

import markdownify as md_lib
from bs4 import BeautifulSoup, NavigableString, Tag

from onboarding_rag.ingestion.image_captioner import ImageCaptioner

logger = logging.getLogger(__name__)

# Confluence macro names we handle explicitly.
_PANEL_MACROS = frozenset({"info", "note", "warning", "panel", "tip"})


class _MarkdownConverter(md_lib.MarkdownConverter):  # type: ignore[misc]
    """Extends markdownify to emit fenced code blocks with a language hint.

    The standard markdownify ``<pre><code>`` handler discards the language.
    We store it in a ``data-lang`` attribute during preprocessing so we can
    re-attach it here.
    """

    def convert_pre(
        self,
        el: Tag,
        text: str,
        convert_as_inline: bool,
    ) -> str:
        code = el.find("code")
        lang = ""
        if isinstance(code, Tag):
            lang = str(code.get("data-lang", "") or "")
        return f"\n```{lang}\n{text.strip()}\n```\n"


def _md(soup: BeautifulSoup) -> str:
    converter: md_lib.MarkdownConverter = _MarkdownConverter(
        heading_style=md_lib.ATX,
        bullets="-",
    )
    return str(converter.convert(str(soup)))


class ConfluenceParser:
    """Converts Confluence ``body.storage`` XHTML to clean Markdown.

    Parameters
    ----------
    captioner:
        Optional :class:`~onboarding_rag.ingestion.image_captioner.ImageCaptioner`.
        When absent, images fall back to alt text or filename.
    """

    def __init__(self, captioner: ImageCaptioner | None = None) -> None:
        self._captioner = captioner

    # ------------------------------------------------------------------ public

    def parse(self, html: str, page_id: str = "") -> str:
        """Convert ``body.storage`` XML to Markdown.

        Parameters
        ----------
        html:
            The raw ``body.storage`` XHTML string from the Confluence API.
        page_id:
            The Confluence page ID; forwarded to the image captioner so it can
            fetch attachment bytes in P3.
        """
        soup = BeautifulSoup(html, "html.parser")
        self._preprocess_macros(soup)
        self._preprocess_images(soup, page_id)
        self._preprocess_links(soup)
        self._preprocess_misc(soup)
        return _clean(_md(soup))

    # ------------------------------------------------------------------ macro dispatch

    def _preprocess_macros(self, soup: BeautifulSoup) -> None:
        for macro in list(soup.find_all("ac:structured-macro")):
            if not isinstance(macro, Tag):
                continue
            name = str(macro.get("ac:name", ""))
            if name == "toc":
                self._handle_toc(macro)
            elif name == "code":
                self._handle_code(macro)
            elif name in _PANEL_MACROS:
                self._handle_panel(macro, name)
            elif name == "expand":
                self._handle_expand(macro)
            elif name == "jira":
                self._handle_jira(macro)
            else:
                self._handle_unknown(macro)

    def _handle_toc(self, macro: Tag) -> None:
        macro.decompose()

    def _handle_code(self, macro: Tag) -> None:
        lang_tag = macro.find("ac:parameter", {"ac:name": "language"})
        lang = lang_tag.get_text(strip=True) if isinstance(lang_tag, Tag) else ""

        body_tag = macro.find("ac:plain-text-body")
        code = ""
        if isinstance(body_tag, Tag):
            # body.storage wraps code in a CDATA section; bs4 surfaces it as a
            # CData NavigableString whose string value is the raw code.
            for child in body_tag.children:
                code += str(child)

        # Build tags programmatically to avoid attribute-injection via lang!r.
        tmp = BeautifulSoup("", "html.parser")
        new_pre = tmp.new_tag("pre")
        code_tag = tmp.new_tag("code")
        code_tag["data-lang"] = lang
        code_tag.append(NavigableString(code))
        new_pre.append(code_tag)
        macro.replace_with(new_pre)

    def _handle_panel(self, macro: Tag, name: str) -> None:
        label = name.upper()
        body_tag = macro.find("ac:rich-text-body")
        inner_html = body_tag.decode_contents() if isinstance(body_tag, Tag) else ""
        doc = BeautifulSoup(
            f"<blockquote><p><strong>[{label}]</strong></p>{inner_html}</blockquote>",
            "html.parser",
        )
        # Extract the <blockquote> tag — replace_with on a BS4 document object
        # (not a Tag) produces unexpected wrapper elements.
        blockquote = doc.find("blockquote")
        assert isinstance(blockquote, Tag)
        macro.replace_with(blockquote)

    def _handle_expand(self, macro: Tag) -> None:
        body_tag = macro.find("ac:rich-text-body")
        if isinstance(body_tag, Tag):
            macro.replace_with(body_tag)
        else:
            macro.decompose()

    def _handle_jira(self, macro: Tag) -> None:
        key_tag = macro.find("ac:parameter", {"ac:name": "key"})
        key = key_tag.get_text(strip=True) if isinstance(key_tag, Tag) else "UNKNOWN"
        macro.replace_with(NavigableString(f"[Jira: {key}]"))

    def _handle_unknown(self, macro: Tag) -> None:
        body_tag = macro.find("ac:rich-text-body") or macro.find("ac:plain-text-body")
        if isinstance(body_tag, Tag):
            macro.replace_with(body_tag)
        else:
            macro.decompose()

    # ------------------------------------------------------------------ images

    def _preprocess_images(self, soup: BeautifulSoup, page_id: str) -> None:
        for img in list(soup.find_all("ac:image")):
            if not isinstance(img, Tag):
                continue
            caption = self._get_caption(img, page_id)
            img.replace_with(NavigableString(f"[Image: {caption}]"))

    def _get_caption(self, img: Tag, page_id: str) -> str:
        width = _int_attr(img, "ac:original-width")
        height = _int_attr(img, "ac:original-height")
        alt = str(img.get("ac:alt", ""))

        attachment = img.find("ri:attachment")
        filename = ""
        if isinstance(attachment, Tag):
            filename = str(attachment.get("ri:filename", ""))

        if self._captioner:
            return self._captioner.caption(
                filename=filename,
                width=width,
                height=height,
                alt=alt,
            )
        return alt or filename or "image"

    # ------------------------------------------------------------------ links

    def _preprocess_links(self, soup: BeautifulSoup) -> None:
        for link in list(soup.find_all("ac:link")):
            if not isinstance(link, Tag):
                continue

            # User mention — no useful text to extract without an API call.
            if link.find("ri:user"):
                link.decompose()
                continue

            body_tag = link.find("ac:plain-text-link-body") or link.find("ac:link-body")
            link_text = body_tag.get_text(strip=True) if isinstance(body_tag, Tag) else ""

            page_ref = link.find("ri:page")
            if isinstance(page_ref, Tag):
                title = str(page_ref.get("ri:content-title", link_text or "page"))
                text = link_text or title
                link.replace_with(NavigableString(f"[{text}]"))
            elif link_text:
                link.replace_with(NavigableString(f"[{link_text}]"))
            else:
                link.decompose()

    # ------------------------------------------------------------------ misc elements

    def _preprocess_misc(self, soup: BeautifulSoup) -> None:
        # ac:emoticon → emoji fallback character, or strip if no fallback.
        for el in list(soup.find_all("ac:emoticon")):
            if not isinstance(el, Tag):
                continue
            fallback = str(el.get("ac:emoji-fallback", ""))
            if fallback:
                el.replace_with(NavigableString(fallback))
            else:
                el.decompose()

        # ac:placeholder → strip (template text, not real content).
        for el in list(soup.find_all("ac:placeholder")):
            el.decompose()

        # <time datetime="YYYY-MM-DD"/> → the date string.
        for el in list(soup.find_all("time")):
            if not isinstance(el, Tag):
                continue
            dt = str(el.get("datetime", ""))
            if dt:
                el.replace_with(NavigableString(dt))
            else:
                el.decompose()

        # ac:inline-comment-marker → unwrap (keep inner text).
        for el in list(soup.find_all("ac:inline-comment-marker")):
            if isinstance(el, Tag):
                el.unwrap()


# ------------------------------------------------------------------ helpers


def _int_attr(tag: Tag, attr: str) -> int:
    try:
        return int(str(tag.get(attr, 0)))
    except (ValueError, TypeError):
        return 0


def _clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
