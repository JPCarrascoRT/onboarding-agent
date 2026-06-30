"""Tests for the centralised logging helper."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from onboarding_rag.logging import _OWN_HANDLER_FLAG, configure_logging


def _own_handlers(root: logging.Logger) -> list[logging.Handler]:
    return [h for h in root.handlers if getattr(h, _OWN_HANDLER_FLAG, False)]


@pytest.fixture(autouse=True)
def _strip_own_handlers() -> Iterator[None]:
    """Remove only handlers we own so unrelated pytest capture handlers survive."""
    root = logging.getLogger()
    saved_level = root.level
    root.handlers = [h for h in root.handlers if not getattr(h, _OWN_HANDLER_FLAG, False)]
    yield
    root.handlers = [h for h in root.handlers if not getattr(h, _OWN_HANDLER_FLAG, False)]
    root.setLevel(saved_level)


def test_configure_installs_exactly_one_own_handler() -> None:
    configure_logging("DEBUG")
    own = _own_handlers(logging.getLogger())
    assert len(own) == 1
    assert logging.getLogger().level == logging.DEBUG


def test_second_call_does_not_duplicate_own_handler() -> None:
    configure_logging("DEBUG")
    configure_logging("WARNING")
    own = _own_handlers(logging.getLogger())
    assert len(own) == 1
    assert logging.getLogger().level == logging.WARNING


def test_env_var_picked_up_when_level_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    configure_logging()
    assert logging.getLogger().level == logging.ERROR


def test_defaults_to_info_when_no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    configure_logging()
    assert logging.getLogger().level == logging.INFO
