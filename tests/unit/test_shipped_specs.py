"""Every eval spec shipped in evals/specs parses (known metrics, similarity kinds, judges), so a typo is found by the gate and not when someone opens the page."""

import pathlib
import tomllib

import pytest

from stratamodels.evals import core as C

SPECS = sorted((pathlib.Path(__file__).resolve().parents[2] / "evals" / "specs").glob("*.toml"))


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_spec_parses(path):
    spec = C.parse_spec(tomllib.loads(path.read_text(encoding="utf-8")), source=str(path))
    assert spec.name == path.stem and spec.candidates


@pytest.mark.parametrize("path", [p for p in SPECS if p.stem.startswith("review-oneshot")], ids=lambda p: p.stem)
def test_review_oneshot_presets_exist_and_name_the_context(path):
    """Every preset a one-shot review candidate names is shipped, takes the diff as {context}, and answers in the schema the metrics read."""
    from stratamodels.runtimes import llama

    spec = C.parse_spec(tomllib.loads(path.read_text(encoding="utf-8")), source=str(path))
    for c in spec.candidates:
        text, schema = llama.preset(c.params["preset"])
        assert "{context}" in text and schema["properties"]["findings"]["items"]["required"] == [
            "path",
            "line",
            "title",
            "body",
        ]
