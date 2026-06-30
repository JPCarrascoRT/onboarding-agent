"""Evaluation dataset — hand-curated Q&A pairs for the onboarding RAG.

HOW TO ADD QUESTIONS
--------------------
1. Find a real Confluence page that contains the answer to an onboarding
   question a new hire would actually ask.
2. Copy the canonical page URL (the full ``https://...atlassian.net/...`` link).
3. Add an :class:`EvalItem` to the :data:`DATASET` list below.

The ``retrieval@5`` metric requires at least one ``expected_source_url`` to
appear in the top-5 reranked documents.  One URL per question is usually
sufficient; add more if the question is answered across multiple pages.

Target scores after first full ingest:
  - ``retrieval@5 >= 0.70``  — if lower, the parser or chunker is the bottleneck
  - ``faithfulness >= 0.85`` — if lower, the prompt or context window needs tuning
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalItem:
    """A single evaluation question with the ground-truth source(s)."""

    question: str
    expected_source_urls: list[str] = field(default_factory=list)
    notes: str = ""


# ---------------------------------------------------------------------------
# Dataset — replace the placeholder entries with real questions.
# ---------------------------------------------------------------------------
#
# Example entry:
#
#   EvalItem(
#       question="How do I request access to the GitHub organisation?",
#       expected_source_urls=[
#           "https://raintreeinc.atlassian.net/wiki/spaces/IT/pages/12345",
#       ],
#       notes="IT access request flow — onboarding day 1",
#   ),
#
# Run ``python scripts/eval.py`` after populating the dataset and after every
# retrieval-layer change to track regression.

DATASET: list[EvalItem] = []
