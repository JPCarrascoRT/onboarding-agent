"""Tests for the Confluence body.storage parser.

Unit tests use synthetic HTML snippets that cover each handler in isolation.
Fixture smoke tests load real Confluence pages and assert that parsing produces
non-empty, well-structured Markdown without crashing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from onboarding_rag.ingestion.parser import ConfluenceParser

FIXTURES_DIR = Path(__file__).parent / "fixtures"

parser = ConfluenceParser()  # shared, stateless


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def parse(html: str) -> str:
    return parser.parse(html)


# --------------------------------------------------------------------------- #
# TOC macro                                                                    #
# --------------------------------------------------------------------------- #


class TestTocMacro:
    def test_toc_is_stripped(self) -> None:
        html = """
        <h1>Intro</h1>
        <ac:structured-macro ac:name="toc">
          <ac:parameter ac:name="maxLevel">3</ac:parameter>
        </ac:structured-macro>
        <p>Body text.</p>
        """
        result = parse(html)
        assert "toc" not in result.lower()
        assert "Body text." in result

    def test_toc_leaves_surrounding_content(self) -> None:
        html = '<p>Before</p><ac:structured-macro ac:name="toc"/><p>After</p>'
        result = parse(html)
        assert "Before" in result
        assert "After" in result


# --------------------------------------------------------------------------- #
# Code macro                                                                   #
# --------------------------------------------------------------------------- #


class TestCodeMacro:
    def test_code_becomes_fenced_block(self) -> None:
        html = """
        <ac:structured-macro ac:name="code">
          <ac:parameter ac:name="language">python</ac:parameter>
          <ac:plain-text-body><![CDATA[def hello():
    return 42]]></ac:plain-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "```python" in result
        assert "def hello():" in result
        assert "return 42" in result

    def test_code_without_language(self) -> None:
        html = """
        <ac:structured-macro ac:name="code">
          <ac:plain-text-body><![CDATA[SELECT * FROM users;]]></ac:plain-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "```" in result
        assert "SELECT * FROM users;" in result

    def test_code_preserves_indentation(self) -> None:
        html = """
        <ac:structured-macro ac:name="code">
          <ac:parameter ac:name="language">python</ac:parameter>
          <ac:plain-text-body><![CDATA[if True:
    x = 1
    y = 2]]></ac:plain-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "    x = 1" in result


# --------------------------------------------------------------------------- #
# Panel macros (info / note / warning / panel / tip)                           #
# --------------------------------------------------------------------------- #


class TestPanelMacros:
    @pytest.mark.parametrize("macro_name", ["info", "note", "warning", "panel", "tip"])
    def test_panel_becomes_blockquote_with_label(self, macro_name: str) -> None:
        html = f"""
        <ac:structured-macro ac:name="{macro_name}">
          <ac:rich-text-body><p>Important content here.</p></ac:rich-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert ">" in result  # blockquote marker
        assert f"[{macro_name.upper()}]" in result
        assert "Important content here." in result

    def test_warning_preserves_inner_html(self) -> None:
        html = """
        <ac:structured-macro ac:name="warning">
          <ac:rich-text-body>
            <p><strong>Critical:</strong> Do not delete.</p>
          </ac:rich-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "Critical" in result
        assert "Do not delete" in result


# --------------------------------------------------------------------------- #
# Expand macro                                                                 #
# --------------------------------------------------------------------------- #


class TestExpandMacro:
    def test_expand_inlines_body(self) -> None:
        html = """
        <ac:structured-macro ac:name="expand">
          <ac:parameter ac:name="title">Click to expand</ac:parameter>
          <ac:rich-text-body><p>Hidden content here.</p></ac:rich-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "Hidden content here." in result

    def test_expand_without_body_is_removed(self) -> None:
        html = '<ac:structured-macro ac:name="expand"/>'
        result = parse(html)
        assert result == ""


# --------------------------------------------------------------------------- #
# Jira macro                                                                   #
# --------------------------------------------------------------------------- #


class TestJiraMacro:
    def test_jira_becomes_placeholder(self) -> None:
        html = """
        <p>See ticket <ac:structured-macro ac:name="jira">
          <ac:parameter ac:name="key">ENG-123</ac:parameter>
          <ac:parameter ac:name="serverId">abc</ac:parameter>
        </ac:structured-macro> for details.</p>
        """
        result = parse(html)
        assert "[Jira: ENG-123]" in result

    def test_jira_missing_key_uses_unknown(self) -> None:
        html = '<ac:structured-macro ac:name="jira"/>'
        result = parse(html)
        assert "[Jira: UNKNOWN]" in result


# --------------------------------------------------------------------------- #
# Unknown macro                                                                #
# --------------------------------------------------------------------------- #


class TestUnknownMacro:
    def test_unknown_macro_with_body_inlines_content(self) -> None:
        html = """
        <ac:structured-macro ac:name="some-future-macro">
          <ac:rich-text-body><p>Inner text survives.</p></ac:rich-text-body>
        </ac:structured-macro>
        """
        result = parse(html)
        assert "Inner text survives." in result

    def test_unknown_macro_without_body_is_removed(self) -> None:
        html = '<ac:structured-macro ac:name="no-body-macro"/>'
        result = parse(html)
        assert result == ""


# --------------------------------------------------------------------------- #
# Images                                                                       #
# --------------------------------------------------------------------------- #


class TestImages:
    def test_image_with_alt_uses_alt(self) -> None:
        html = """
        <ac:image ac:alt="Architecture diagram" ac:original-width="800" ac:original-height="600">
          <ri:attachment ri:filename="arch.png"/>
        </ac:image>
        """
        result = parse(html)
        assert "[Image: Architecture diagram]" in result

    def test_image_without_alt_uses_filename(self) -> None:
        html = """
        <ac:image ac:original-width="800" ac:original-height="600">
          <ri:attachment ri:filename="schema.png"/>
        </ac:image>
        """
        result = parse(html)
        assert "[Image: schema.png]" in result

    def test_icon_sized_image_uses_filename(self) -> None:
        html = """
        <ac:image ac:original-width="16" ac:original-height="16">
          <ri:attachment ri:filename="icon.png"/>
        </ac:image>
        """
        result = parse(html)
        assert "[Image:" in result


# --------------------------------------------------------------------------- #
# Links                                                                        #
# --------------------------------------------------------------------------- #


class TestLinks:
    def test_page_link_with_body_uses_body_text(self) -> None:
        html = """
        <ac:link>
          <ri:page ri:content-title="Setup Guide" ri:version-at-save="3"/>
          <ac:plain-text-link-body>click here</ac:plain-text-link-body>
        </ac:link>
        """
        result = parse(html)
        assert "[click here]" in result

    def test_page_link_without_body_uses_title(self) -> None:
        html = """
        <ac:link>
          <ri:page ri:content-title="Onboarding Checklist" ri:version-at-save="1"/>
        </ac:link>
        """
        result = parse(html)
        assert "[Onboarding Checklist]" in result

    def test_user_mention_is_removed(self) -> None:
        html = """
        <p>Assigned to <ac:link><ri:user ri:account-id="abc123"/></ac:link>.</p>
        """
        result = parse(html)
        assert "account-id" not in result


# --------------------------------------------------------------------------- #
# Misc elements                                                                #
# --------------------------------------------------------------------------- #


class TestMiscElements:
    def test_emoticon_uses_fallback_emoji(self) -> None:
        html = '<p><ac:emoticon ac:name="blue-star" ac:emoji-fallback="⭐"/> Title</p>'
        result = parse(html)
        assert "⭐" in result

    def test_placeholder_is_stripped(self) -> None:
        html = "<p><ac:placeholder>Add meeting participants here</ac:placeholder></p>"
        result = parse(html)
        assert "placeholder" not in result.lower()
        assert "Add meeting participants here" not in result

    def test_time_element_becomes_date_string(self) -> None:
        html = '<p>Meeting on <time datetime="2026-05-01"/>.</p>'
        result = parse(html)
        assert "2026-05-01" in result

    def test_table_converts_to_markdown(self) -> None:
        html = """
        <table>
          <tr><th>Name</th><th>Role</th></tr>
          <tr><td>Alice</td><td>Engineer</td></tr>
        </table>
        """
        result = parse(html)
        assert "|" in result
        assert "Name" in result
        assert "Alice" in result


# --------------------------------------------------------------------------- #
# Fixture smoke tests (real Confluence pages)                                  #
# --------------------------------------------------------------------------- #


def _fixture_ids() -> list[str]:
    return [f.stem for f in FIXTURES_DIR.glob("*.json")]


@pytest.mark.parametrize("fixture_id", _fixture_ids())
def test_fixture_parses_to_non_empty_markdown(fixture_id: str) -> None:
    data = json.loads((FIXTURES_DIR / f"{fixture_id}.json").read_text(encoding="utf-8"))
    html = data.get("body_storage", "")
    result = parser.parse(html, page_id=data.get("id", ""))
    assert len(result) > 10, f"Fixture {fixture_id} ({data['title']}) produced nearly empty output"
    assert "<ac:" not in result, f"Fixture {fixture_id} has unprocessed ac: tags in output"
    assert "<ri:" not in result, f"Fixture {fixture_id} has unprocessed ri: tags in output"
