"""The client's `sound_effect`: what it sends to the role."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "client"))
import strata_models_client as sm  # noqa: E402


def test_sound_effect_submits_the_prompt_to_the_role(monkeypatch):
    seen = []
    monkeypatch.setattr(
        sm, "run", lambda role, params, app, **kw: seen.append((role, params, app, kw)) or {"path": "x.wav"}
    )
    assert sm.sound_effect("a cow", app="threedee", seconds=2, seed=3) == {"path": "x.wav"}
    assert seen == [
        ("sound-effect", dict(prompt="a cow", seconds=2, seed=3), "threedee", dict(priority="normal", model=None))
    ]
