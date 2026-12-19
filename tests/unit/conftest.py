"""Unit-suite only: the hypothesis profile (isolated home and no network are autouse in tests/conftest.py for every suite)."""

import pytest
from hypothesis import HealthCheck, settings

settings.register_profile(
    "unit", deadline=None, max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
settings.load_profile("unit")


@pytest.fixture(autouse=True)
def _no_background_suggest(monkeypatch):
    """Debounced background suggestion refreshes are real timer threads: off by default so they never touch another test's in-memory database."""
    monkeypatch.setenv("STRATA_FACES_AUTO_SUGGEST", "0")
    monkeypatch.setenv("STRATA_FACES_AUTO_ROTATE", "0")
