"""Evaluation CLI.

Run the eval harness against the current Chroma index and print scores.

Usage
-----
    uv run python scripts/eval.py                    # full eval with faithfulness
    uv run python scripts/eval.py --skip-faithfulness  # retrieval@5 only (no API cost)
    uv run python scripts/eval.py --fail-below 0.7 0.85  # exit 1 if scores are below

The dataset lives in ``src/onboarding_rag/eval/dataset.py``.
Populate it with real questions before running.

Exit codes
----------
    0   All scores at or above thresholds (or no thresholds set).
    1   One or more scores below thresholds.
    2   Dataset is empty — nothing to evaluate.
"""

from __future__ import annotations

import argparse
import sys

from onboarding_rag.eval.dataset import DATASET
from onboarding_rag.eval.runner import EvalReport, ItemResult, run_eval
from onboarding_rag.logging import configure_logging

_R_TARGET = 0.70
_F_TARGET = 0.85


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--skip-faithfulness",
        action="store_true",
        help="Skip the LLM faithfulness judge (no Anthropic API calls).",
    )
    p.add_argument(
        "--fail-below",
        nargs=2,
        type=float,
        metavar=("RETRIEVAL", "FAITHFULNESS"),
        help="Exit 1 if retrieval@5 < RETRIEVAL or faithfulness < FAITHFULNESS.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-question results.",
    )
    return p.parse_args()


def _bar(score: float, width: int = 20) -> str:
    filled = round(score * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] {score:.2%}"


def _print_report(report: EvalReport, verbose: bool) -> None:
    print()
    print("=" * 52)
    print("  Onboarding RAG — Evaluation Report")
    print("=" * 52)
    print(f"  Questions evaluated : {report.total}")
    print(f"  Retrieval@5         : {_bar(report.retrieval_at_5)}")
    print(f"  Faithfulness        : {_bar(report.faithfulness)}")
    print(f"  Targets             : R@5 >= {_R_TARGET:.0%}  |  Faith >= {_F_TARGET:.0%}")
    status = "PASS" if report.passed(_R_TARGET, _F_TARGET) else "FAIL"
    print(f"  Overall             : {status}")
    print("=" * 52)

    if verbose or not report.passed(_R_TARGET, _F_TARGET):
        misses = [r for r in report.results if not r.retrieval_hit]
        unfaithful = [r for r in report.results if r.faithfulness == 0.0]

        if misses:
            print(f"\n  Retrieval misses ({len(misses)}):")
            for r in misses:
                _print_item(r, "miss")

        if unfaithful:
            print(f"\n  Faithfulness failures ({len(unfaithful)}):")
            for r in unfaithful:
                _print_item(r, "unfaithful")

    if verbose:
        hits = [r for r in report.results if r.retrieval_hit]
        print(f"\n  Retrieval hits ({len(hits)}):")
        for r in hits:
            _print_item(r, "hit")

    print()


def _print_item(result: ItemResult, tag: str) -> None:
    q = result.item.question[:70]
    note = f"  [{result.item.notes}]" if result.item.notes else ""
    print(f"    [{tag}] {q}{note}")
    if tag == "miss" and result.item.expected_source_urls:
        print(f"           expected : {result.item.expected_source_urls[0]}")
        if result.reranked_urls:
            print(f"           got      : {result.reranked_urls[0]}")


def main() -> int:
    configure_logging()
    args = _parse_args()

    if not DATASET:
        print(
            "\nDataset is empty.\n"
            "Add questions to src/onboarding_rag/eval/dataset.py before running eval.\n"
        )
        return 2

    print(f"Running eval on {len(DATASET)} question(s)…")
    report = run_eval(
        DATASET,
        skip_faithfulness=args.skip_faithfulness,
    )

    _print_report(report, verbose=args.verbose)

    if args.fail_below:
        r_thresh, f_thresh = args.fail_below
        if not report.passed(r_thresh, f_thresh):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
