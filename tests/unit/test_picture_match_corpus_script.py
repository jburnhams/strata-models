import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from stratamodels.evals import picture_match as pm

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("picture_match_corpus", ROOT / "scripts/evals/picture_match_corpus.py")
assert spec and spec.loader
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

NAMES = [
    f"thing{n} {w}"
    for n, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"])
]


def _svg(n: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><path fill="#{n:06x}" d="M{n} 0h9v9z"/></svg>'
    )


def _inputs(tmp_path: Path, extra_svg: str | None = None) -> tuple[Path, Path]:
    items = [
        {
            "id": n + 1,
            "name": name,
            "look": "noto",
            "category": "x",
            "heading": name,
            "subject_group": "toy",
            "status": "approved",
        }
        for n, name in enumerate(NAMES)
    ]
    svg = {str(n + 1): _svg(n + 1) for n in range(len(NAMES))}
    if extra_svg:
        svg["1"] = extra_svg
    etch = tmp_path / "etch.json"
    etch.write_text(json.dumps({"items": items, "svg": svg}))
    tax = tmp_path / "concepts.csv"
    with tax.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "subject_group", "same_as_ids"])
        w.writeheader()
        for name in NAMES:
            w.writerow({"name": name, "subject_group": "toy", "same_as_ids": ""})
    return etch, tax


def test_the_second_render_is_a_valid_flipped_drawing_that_differs_from_the_first():
    flipped = script.mirrored(_svg(5))
    assert flipped != _svg(5)
    assert "scale(-0.92 0.92)" in flipped
    pm.checked_svg(flipped)  # the eval's own SVG check accepts it


def test_only_plain_shape_svgs_are_taken_from_the_library():
    assert script.plain(_svg(3))
    assert not script.plain('<svg xmlns="http://www.w3.org/2000/svg"><linearGradient id="g"/></svg>')
    assert not script.plain('<svg xmlns="http://www.w3.org/2000/svg"><path onclick="x()" d="M0 0"/></svg>')
    assert not script.plain("<svg")


def test_the_corpus_is_built_from_the_library_with_held_out_unknowns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    etch, tax = _inputs(tmp_path)
    asked: list[list[str]] = []

    def ask(_url: str, names: list[str]):
        asked.append(names)
        return {
            n: {"other_names": [f"{n} one", f"{n} two"], "description": f"A picture of {n[::-1]}."}
            for n in names
            if n != NAMES[0]
        }

    monkeypatch.setattr(script, "ask", ask)
    out = tmp_path / "v2.jsonl"
    cache = tmp_path / "wording.json"
    argv = ["x", "--etch-json", str(etch), "--taxonomy", str(tax), "--out", str(out), "--cache", str(cache)]
    monkeypatch.setattr(sys, "argv", [*argv, "--known", "5", "--unknown", "2"])
    # unknowns must share no word with a known name: every name here is unique, so the held-out ones qualify
    script.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [r["record"] for r in rows]
    assert kinds[0] == "corpus" and kinds.count("unknown") == 2 and kinds.count("concept") <= 5
    corpus = pm.read_corpus_jsonl(out)
    pm.validate_corpus(corpus)
    known_items = [r for r in rows if r["record"] == "item" and r.get("concept_id")]
    assert {r["tags"]["kind"] for r in known_items} <= {"known_combined", "known_image"}
    assert all(r["tags"]["hard_negative"] == "visually-similar:toy" for r in known_items)
    pool = {c["label"] for c in corpus["concepts"]}
    assert not pool & {u["text"] for u in corpus["unknowns"]}  # an unknown is never in the catalogue
    assert json.loads(cache.read_text())  # the wording is saved, so a rerun asks nothing
    asked.clear()
    script.main()
    assert asked == []


def test_a_failing_model_stops_the_build_with_the_batch_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    etch, tax = _inputs(tmp_path)

    def broken(*_a: object, **_k: object):
        raise OSError("down")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", broken)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--etch-json",
            str(etch),
            "--taxonomy",
            str(tax),
            "--out",
            str(tmp_path / "o.jsonl"),
            "--known",
            "5",
            "--unknown",
            "2",
        ],
    )
    with pytest.raises(SystemExit, match="failed three times"):
        script.main()
