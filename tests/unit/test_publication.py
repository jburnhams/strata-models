"""Tests for the default-deny public evaluation atlas exporter and privacy validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from stratamodels.evals.publication.exporter import (
    ExperimentSelection,
    _item_allowed,
    _strip_paths,
    sanitize_svg,
    validate_release,
)


def test_item_prefix_allowlist_and_forbidden_prefixes():
    sel = ExperimentSelection(
        name="vectorise-plates",
        capability_id="vectorise",
        domain="Document AI",
        title="Vectorise",
        item_id_prefixes=("c1828-", "w1874-"),
        forbidden_item_prefixes=("hist-", "stills-", "takeout-"),
    )
    assert _item_allowed("c1828-p012-f82", sel)
    assert _item_allowed("w1874-p009-f116", sel)
    assert not _item_allowed("hist-p048-f164", sel)
    assert not _item_allowed("stills-b847219a29bd", sel)
    assert not _item_allowed("other-item", sel)


def test_sanitize_svg_removes_scripts_handlers_and_remote_refs():
    dirty = (
        '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)">'
        "<script>fetch('https://evil.example')</script>"
        "<foreignObject><div>bad</div></foreignObject>"
        '<a href="javascript:alert(2)"><path d="M0 0 L10 10" onclick="x()"/></a>'
        '<image href="https://evil.example/a.png"/>'
        "</svg>"
    )
    clean = sanitize_svg(dirty)
    assert "<script" not in clean.lower()
    assert "foreignobject" not in clean.lower()
    assert "onload=" not in clean.lower()
    assert "onclick=" not in clean.lower()
    assert "javascript:" not in clean.lower()
    assert "https://evil.example" not in clean
    assert '<path d="M0 0 L10 10"' in clean


def test_strip_paths_removes_filesystem_keys_and_scrubs_home_paths():
    raw = {
        "path": "/home/jburnhams/private/photo.jpg",
        "image": "/home/jburnhams/data/page.png",
        "note": "loaded from /home/jburnhams/work/secret.db",
        "text": "hello world",
    }
    cleaned = _strip_paths(raw)
    assert "path" not in cleaned
    assert "image" not in cleaned
    assert "/home/jburnhams" not in cleaned["note"]
    assert cleaned["text"] == "hello world"


def test_validate_release_catches_privacy_leaks_and_svg_scripts(tmp_path: Path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "media").mkdir()

    exp_file = tmp_path / "experiments" / "demo.json"
    exp_file.write_text(
        json.dumps({"id": "demo", "note": "/home/jburnhams/secret.txt", "examples": []}), encoding="utf-8"
    )

    bad_svg = tmp_path / "media" / "bad.svg"
    bad_svg.write_text("<svg><script>alert(1)</script></svg>", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "release_id": "test",
        "experiments": [{"id": "demo"}],
        "files": {
            "experiments/demo.json": hashlib.sha256(exp_file.read_bytes()).hexdigest(),
            "media/bad.svg": hashlib.sha256(bad_svg.read_bytes()).hexdigest(),
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report = validate_release(tmp_path)
    assert not report.ok
    assert any("home_path" in e for e in report.errors)
    assert any("svg_script" in e for e in report.errors)
