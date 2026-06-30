"""Centralised logging setup.

Stdlib logging only — no extra dependency. A single ``configure_logging`` call
at the top of any entry point (CLI script, FastAPI app) wires the root logger
with a consistent format.
"""

from __future__ import annotations

import logging
import os
import sys

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S"

# Sentinel attribute on handlers we install — lets us be idempotent regardless
# of unrelated handlers (e.g. pytest's LogCaptureHandler) that may already be
# attached to the root logger.
_OWN_HANDLER_FLAG = "_onboarding_rag_handler"


def _has_own_handler(root: logging.Logger) -> bool:
    return any(getattr(h, _OWN_HANDLER_FLAG, False) for h in root.handlers)


def configure_logging(level: int | str | None = None) -> None:
    """Configure the root logger.

    ``level`` falls back to the ``LOG_LEVEL`` env var, then ``INFO``. Calling
    this more than once is safe; subsequent calls only adjust the level on
    the existing handler.
    """
    resolved = level if level is not None else os.environ.get("LOG_LEVEL", "INFO")

    root = logging.getLogger()
    if _has_own_handler(root):
        root.setLevel(resolved)
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt=_DATEFMT))
    setattr(handler, _OWN_HANDLER_FLAG, True)
    root.addHandler(handler)
    root.setLevel(resolved)
