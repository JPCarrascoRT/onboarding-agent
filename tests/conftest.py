"""Shared pytest fixtures.

Hermetically isolates tests from any environment variables that could leak into
``onboarding_rag.config.Settings``. Without this, a developer's locally-exported
``ANTHROPIC_API_KEY`` (or any other configured var) would silently change test
behaviour.
"""

from __future__ import annotations

import pytest

from onboarding_rag.config import Settings, get_settings

# Derived from Settings.model_fields so this list stays in sync automatically
# when new settings fields are added.
_SETTINGS_ENV_VARS = tuple(k.upper() for k in Settings.model_fields)


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all Settings-related env vars and the cached settings singleton."""
    for var in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
