"""Tests for the evaluation harness."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from onboarding_rag.eval.dataset import EvalItem
from onboarding_rag.eval.runner import (
    EvalReport,
    _score_faithfulness,
    _score_retrieval,
    run_eval,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_URL_A = "https://example.atlassian.net/wiki/spaces/IT/pages/1"
_URL_B = "https://example.atlassian.net/wiki/spaces/HR/pages/2"

_DOC_A = Document(
    page_content="Submit a Jira ticket for GitHub access.",
    metadata={"url": _URL_A, "page_title": "IT Guide", "section_heading": "Access"},
)
_DOC_B = Document(
    page_content="The onboarding buddy program pairs you with a mentor.",
    metadata={"url": _URL_B, "page_title": "HR Guide", "section_heading": "Buddy"},
)

_ITEM_WITH_URL = EvalItem(
    question="How do I get GitHub access?",
    expected_source_urls=[_URL_A],
    notes="IT access",
)
_ITEM_NO_URL = EvalItem(
    question="What is the onboarding buddy program?",
    expected_source_urls=[],
)


# ---------------------------------------------------------------------------
# _score_retrieval
# ---------------------------------------------------------------------------


class TestScoreRetrieval:
    def test_hit_when_expected_url_in_reranked(self) -> None:
        assert _score_retrieval([_URL_A], [_URL_A, _URL_B]) is True

    def test_miss_when_no_expected_url_in_reranked(self) -> None:
        assert _score_retrieval([_URL_A], [_URL_B]) is False

    def test_partial_url_match_counts_as_hit(self) -> None:
        # A page-level URL should match even if the reranked URL has a fragment
        base = "https://example.atlassian.net/wiki/spaces/IT/pages/1"
        full = "https://example.atlassian.net/wiki/spaces/IT/pages/1#section"
        assert _score_retrieval([base], [full]) is True

    def test_empty_expected_urls_returns_false(self) -> None:
        assert _score_retrieval([], [_URL_A]) is False

    def test_empty_reranked_returns_false(self) -> None:
        assert _score_retrieval([_URL_A], []) is False

    def test_multiple_expected_urls_any_match_counts(self) -> None:
        assert _score_retrieval([_URL_A, _URL_B], [_URL_B]) is True


# ---------------------------------------------------------------------------
# _score_faithfulness
# ---------------------------------------------------------------------------


class TestScoreFaithfulness:
    def _mock_settings(self) -> Any:
        cfg = MagicMock()
        cfg.anthropic_api_key = MagicMock()
        cfg.anthropic_api_key.get_secret_value.return_value = "sk-test"
        cfg.anthropic_model = "claude-haiku-4-5"
        return cfg

    def _make_llm_response(self, text: str) -> Any:
        content = MagicMock()
        content.type = "text"
        content.text = text
        msg = MagicMock()
        msg.content = [content]
        return msg

    def test_faithful_response_returns_1(self) -> None:
        cfg = self._mock_settings()
        with patch("onboarding_rag.eval.runner.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.return_value = self._make_llm_response(
                '{"faithful": true, "reason": "answer matches context"}'
            )
            score = _score_faithfulness("Q?", "A.", [_DOC_A], cfg)
        assert score == 1.0

    def test_unfaithful_response_returns_0(self) -> None:
        cfg = self._mock_settings()
        with patch("onboarding_rag.eval.runner.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.return_value = self._make_llm_response(
                '{"faithful": false, "reason": "answer contains hallucination"}'
            )
            score = _score_faithfulness("Q?", "A.", [_DOC_A], cfg)
        assert score == 0.0

    def test_missing_api_key_returns_none(self) -> None:
        cfg = MagicMock()
        cfg.anthropic_api_key = None
        score = _score_faithfulness("Q?", "A.", [_DOC_A], cfg)
        assert score is None

    def test_llm_error_returns_none(self) -> None:
        cfg = self._mock_settings()
        with patch("onboarding_rag.eval.runner.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.side_effect = RuntimeError("API error")
            score = _score_faithfulness("Q?", "A.", [_DOC_A], cfg)
        assert score is None

    def test_malformed_json_returns_none(self) -> None:
        cfg = self._mock_settings()
        with patch("onboarding_rag.eval.runner.anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.return_value = self._make_llm_response(
                "not valid json"
            )
            score = _score_faithfulness("Q?", "A.", [_DOC_A], cfg)
        assert score is None


# ---------------------------------------------------------------------------
# run_eval
# ---------------------------------------------------------------------------


class TestRunEval:
    def _patch_nodes(self, reranked: list[Document], answer: str) -> tuple[Any, Any, Any]:
        """Return context managers for retrieve, rerank, and generate mocks."""
        mock_retrieve = patch(
            "onboarding_rag.eval.runner.retrieve_node",
            return_value={"candidates": reranked},
        )
        mock_rerank = patch(
            "onboarding_rag.eval.runner.rerank_node",
            return_value={"reranked": reranked},
        )
        mock_generate = patch(
            "onboarding_rag.eval.runner._generate_answer",
            return_value=answer,
        )
        return mock_retrieve, mock_rerank, mock_generate

    def test_empty_dataset_returns_zero_report(self) -> None:
        report = run_eval([])
        assert report.total == 0
        assert report.retrieval_at_5 == 0.0
        assert report.faithfulness == 0.0

    def test_perfect_retrieval_score(self) -> None:
        r, rr, g = self._patch_nodes([_DOC_A], "Answer [1].")
        with (
            r,
            rr,
            g,
            patch("onboarding_rag.eval.runner._score_faithfulness", return_value=1.0),
        ):
            report = run_eval([_ITEM_WITH_URL])

        assert report.retrieval_at_5 == 1.0
        assert report.total == 1
        assert report.results[0].retrieval_hit is True

    def test_zero_retrieval_score_on_miss(self) -> None:
        r, rr, g = self._patch_nodes([_DOC_B], "Answer.")  # DOC_B URL != expected
        with (
            r,
            rr,
            g,
            patch("onboarding_rag.eval.runner._score_faithfulness", return_value=1.0),
        ):
            report = run_eval([_ITEM_WITH_URL])

        assert report.retrieval_at_5 == 0.0
        assert report.results[0].retrieval_hit is False

    def test_faithfulness_skipped_when_flag_set(self) -> None:
        r, rr, g = self._patch_nodes([_DOC_A], "Answer [1].")
        with r, rr, g:
            report = run_eval([_ITEM_WITH_URL], skip_faithfulness=True)

        assert all(res.faithfulness is None for res in report.results)

    def test_aggregate_retrieval_score_averaged(self) -> None:
        items = [_ITEM_WITH_URL, _ITEM_WITH_URL]
        # First item hits (DOC_A), second misses (DOC_B)
        retrieve_returns = iter([{"candidates": [_DOC_A]}, {"candidates": [_DOC_B]}])
        rerank_returns = iter([{"reranked": [_DOC_A]}, {"reranked": [_DOC_B]}])

        with (
            patch("onboarding_rag.eval.runner.retrieve_node", side_effect=retrieve_returns),
            patch("onboarding_rag.eval.runner.rerank_node", side_effect=rerank_returns),
            patch("onboarding_rag.eval.runner._generate_answer", return_value="Answer."),
            patch("onboarding_rag.eval.runner._score_faithfulness", return_value=1.0),
        ):
            report = run_eval(items)

        assert report.total == 2
        assert report.retrieval_at_5 == 0.5  # 1 hit out of 2

    def test_faithfulness_none_excluded_from_mean(self) -> None:
        items = [_ITEM_WITH_URL, _ITEM_WITH_URL]
        retrieve_returns = iter([{"candidates": [_DOC_A]}, {"candidates": [_DOC_A]}])
        rerank_returns = iter([{"reranked": [_DOC_A]}, {"reranked": [_DOC_A]}])
        faith_returns = iter([1.0, None])  # second item scoring failed

        with (
            patch("onboarding_rag.eval.runner.retrieve_node", side_effect=retrieve_returns),
            patch("onboarding_rag.eval.runner.rerank_node", side_effect=rerank_returns),
            patch("onboarding_rag.eval.runner._generate_answer", return_value="Answer."),
            patch("onboarding_rag.eval.runner._score_faithfulness", side_effect=faith_returns),
        ):
            report = run_eval(items)

        # Mean is 1.0 / 1 scored item (None excluded)
        assert report.faithfulness == 1.0


# ---------------------------------------------------------------------------
# EvalReport.passed
# ---------------------------------------------------------------------------


class TestEvalReportPassed:
    def test_passes_when_both_above_threshold(self) -> None:
        r = EvalReport(total=10, retrieval_at_5=0.80, faithfulness=0.90)
        assert r.passed(0.70, 0.85) is True

    def test_fails_when_retrieval_below_threshold(self) -> None:
        r = EvalReport(total=10, retrieval_at_5=0.60, faithfulness=0.90)
        assert r.passed(0.70, 0.85) is False

    def test_fails_when_faithfulness_below_threshold(self) -> None:
        r = EvalReport(total=10, retrieval_at_5=0.80, faithfulness=0.80)
        assert r.passed(0.70, 0.85) is False

    def test_fails_when_both_below_threshold(self) -> None:
        r = EvalReport(total=10, retrieval_at_5=0.50, faithfulness=0.50)
        assert r.passed(0.70, 0.85) is False
