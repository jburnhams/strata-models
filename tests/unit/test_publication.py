"""Tests for the default-deny public evaluation atlas exporter and privacy validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine

from stratamodels.cli import cmd_publish
from stratamodels.db.models import Base, EvalDataset, EvalExperiment, EvalItem, EvalJudgment, EvalResult, EvalSummary
from stratamodels.evals import core as C
from stratamodels.evals.publication.exporter import (
    ExperimentSelection,
    ExportError,
    _build_architecture_snapshot,
    _connect_readonly,
    _copy_safe_media,
    _extract_transcript,
    _git_revision,
    _item_allowed,
    _public_item_id,
    _select_representative_ids,
    _strip_paths,
    export_release,
    load_selection,
    plan_release,
    sanitize_svg,
    validate_release,
)


def _make_sample_db(tmp_path: Path) -> tuple[Path, Path]:
    """Create a self-contained SQLite eval DB + sample media + selection TOML."""
    db_path = tmp_path / "eval.sqlite"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)

    media_src = tmp_path / "src_media"
    media_src.mkdir()
    img_path = media_src / "plate.png"
    Image.new("RGB", (64, 48), color=(120, 180, 210)).save(img_path)
    out_img_path = media_src / "out.png"
    Image.new("RGBA", (32, 32), color=(40, 80, 120, 255)).save(out_img_path)
    svg_path = media_src / "vec.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><script>x()</script><circle r="5"/></svg>', encoding="utf-8"
    )
    audio_path = media_src / "clip.flac"
    audio_path.write_bytes(b"fLaC-dummy-audio-bytes")

    spec = {
        "name": "image-kind",
        "role": "image-kind",
        "dataset": "demo-ds",
        "question": "Which classifier wins on public plates?",
        "baseline": "qwen",
        "metrics": ["kind_right"],
        "primary_metric": "kind_right",
        "candidates": [
            {"name": "qwen", "model": "model-a", "stages": [{"role": "resize", "model": "cpu", "into": "image"}]},
            {"name": "cand-b", "model": "model-b"},
            {"name": "secret-cand", "model": "model-secret"},
        ],
    }

    with C.session(engine) as session:
        session.add(EvalDataset(name="demo-ds", version="v1", n=12, updated_at=1_700_000_000.0))
        session.add(
            EvalExperiment(
                name="image-kind",
                question="Which classifier wins on public plates?",
                role="image-kind",
                dataset="demo-ds",
                baseline="qwen",
                spec=spec,
                updated_at=1_700_000_000.0,
            )
        )
        items = [
            EvalItem(
                dataset="demo-ds",
                item_id=f"pub-{i:03d}",
                position=i,
                input={"image": str(img_path), "prompt": "classify plate"},
                reference={"kind": "engraving" if i % 2 == 0 else "photo", "text": "Reference text"},
                tags={"kind": "engraving" if i % 2 == 0 else "photo"},
            )
            for i in range(1, 10)
        ]
        items.extend(
            [
                EvalItem(
                    dataset="demo-ds",
                    item_id="priv-keep-1",
                    position=10,
                    input={"audio": str(audio_path)},
                    reference={"kind": "photo"},
                    tags={"kind": "photo"},
                ),
                EvalItem(
                    dataset="demo-ds",
                    item_id="hist-001",
                    position=11,
                    input={"image": str(img_path)},
                    reference={"kind": "photo"},
                    tags={"kind": "photo"},
                ),
            ]
        )
        session.add_all(items)
        spec_obj = C.parse_spec(spec)
        cand_qwen = spec_obj.candidate("qwen")
        cand_b = spec_obj.candidate("cand-b")
        cand_secret = spec_obj.candidate("secret-cand")

        results = [
            EvalResult(
                key=C.result_key(
                    spec_obj,
                    cand_qwen,
                    {"id": f"pub-{i:03d}", "input": {"image": str(img_path), "prompt": "classify plate"}},
                ),
                dataset="demo-ds",
                item_id=f"pub-{i:03d}",
                role="image-kind",
                model="model-a",
                created_at=1_700_000_001.0 + i,
                output={"kind": "engraving" if i % 2 == 0 else "photo", "path": str(out_img_path), "text": "hello"},
                run_s=0.12,
            )
            for i in range(1, 10)
        ]
        results.extend(
            [
                EvalResult(
                    key=C.result_key(
                        spec_obj,
                        cand_b,
                        {"id": "pub-001", "input": {"image": str(img_path), "prompt": "classify plate"}},
                    ),
                    dataset="demo-ds",
                    item_id="pub-001",
                    role="image-kind",
                    model="model-b",
                    created_at=1_700_000_020.0,
                    output={
                        "kind": "photo",
                        "svg": str(svg_path),
                        "segments": [{"text": "seg one"}, {"text": "seg two"}],
                    },
                    run_s=0.08,
                ),
                EvalResult(
                    key=C.result_key(spec_obj, cand_qwen, {"id": "priv-keep-1", "input": {"audio": str(audio_path)}}),
                    dataset="demo-ds",
                    item_id="priv-keep-1",
                    role="image-kind",
                    model="model-a",
                    created_at=1_700_000_021.0,
                    output={"kind": "photo", "label": "photo"},
                    run_s=0.095,
                ),
                EvalResult(
                    key=C.result_key(spec_obj, cand_b, {"id": "priv-keep-1", "input": {"audio": str(audio_path)}}),
                    dataset="demo-ds",
                    item_id="priv-keep-1",
                    role="image-kind",
                    model="model-b",
                    created_at=1_700_000_022.0,
                    output={"kind": "photo"},
                    run_s=0.07,
                ),
                EvalResult(
                    key=C.result_key(
                        spec_obj,
                        cand_secret,
                        {"id": "pub-001", "input": {"image": str(img_path), "prompt": "classify plate"}},
                    ),
                    dataset="demo-ds",
                    item_id="pub-001",
                    role="image-kind",
                    model="model-secret",
                    created_at=1_700_000_023.0,
                    output={"kind": "engraving", "path": str(out_img_path)},
                    run_s=0.05,
                ),
            ]
        )
        session.add_all(results)
        session.add(
            EvalJudgment(
                experiment="image-kind",
                item_id="pub-001",
                a="qwen",
                b="cand-b",
                winner="qwen",
                rater="human",
                at=1_700_000_024.0,
                note="cleaner output",
            )
        )
        session.add(
            EvalSummary(
                experiment="image-kind",
                signature="abc123",
                computed_at=1_700_000_025.0,
                seconds=0.5,
                result={
                    "candidates": {
                        "qwen": {"accuracy": {"mean": 1.0, "n": 10}, "latency_ms": {"median": 107.5}},
                        "cand-b": {"accuracy": {"mean": 0.75, "n": 2}, "latency_ms": {"median": 75.0}},
                        "secret-cand": {"accuracy": {"mean": 1.0, "n": 1}},
                    },
                    "comparisons": {
                        "cand-b": {"delta": -0.25, "ci_low": -0.5, "ci_high": 0.0},
                        "secret-cand": {"delta": 0.0},
                    },
                    "decision": {
                        "per_candidate": {
                            "qwen": {"verdict": "adopt", "reason": "best accuracy"},
                            "cand-b": {"verdict": "reject", "reason": "lower accuracy"},
                            "secret-cand": {"verdict": "adopt"},
                        }
                    },
                    "judgments": {"pairs": 1},
                },
            )
        )
        session.commit()
    engine.dispose()

    sel_toml = tmp_path / "approved.toml"
    sel_toml.write_text(
        f"""
[release]
id = "2026-test"
title = "Test Atlas"

[[capabilities]]
id = "image-kind"
title = "Image Kind"
domain = "Vision"
task_contract = "Classify image kind"
input_type = "Image"
output_type = "Label"
roles = ["image-kind"]
primary_metrics = ["accuracy"]
evidence_note = "Public plates"

[[experiments]]
name = "image-kind"
capability_id = "image-kind"
domain = "Vision"
title = "Demo Experiment"
source_db = "{db_path.as_posix()}"
item_id_prefixes = ["pub-"]
forbidden_item_prefixes = ["hist-", "priv-"]
exclude_candidates = ["secret-cand"]
exclude_media_candidates = ["cand-b"]
max_examples = 4
featured = true
featured_summary = "qwen wins"
limitations = ["Small synthetic fixture"]

[experiments.allow_items]
"priv-keep-1" = "pub-anon-1"
""",
        encoding="utf-8",
    )
    return db_path, sel_toml


def test_item_prefix_allowlist_and_forbidden_prefixes():
    sel = ExperimentSelection(
        name="vectorise-plates",
        capability_id="vectorise",
        domain="Document AI",
        title="Vectorise",
        item_id_prefixes=("c1828-", "w1874-"),
        forbidden_item_prefixes=("hist-", "stills-", "takeout-"),
        allow_items={"takeout-123": "pub-1"},
    )
    assert _item_allowed("c1828-p012-f82", sel)
    assert _item_allowed("w1874-p009-f116", sel)
    assert _item_allowed("takeout-123", sel)
    assert _public_item_id("takeout-123", sel) == "pub-1"
    assert _public_item_id("c1828-p012-f82", sel) == "c1828-p012-f82"
    assert not _item_allowed("hist-p048-f164", sel)
    assert not _item_allowed("stills-b847219a29bd", sel)
    assert not _item_allowed("other-item", sel)


def test_sanitize_svg_removes_scripts_handlers_and_remote_refs():
    dirty = (
        '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)">'
        "<script>fetch('https://evil.example')</script>"
        "<foreignObject><div>bad</div></foreignObject>"
        '<a href="java&#x73;cript:alert(2)"><path d="M0 0 L10 10" onclick="x()"/></a>'
        '<image href="//evil.example/a.png"/>'
        '<use href="#local-ok"/>'
        "</svg>"
    )
    clean = sanitize_svg(dirty)
    assert "<script" not in clean.lower()
    assert "foreignobject" not in clean.lower()
    assert "onload=" not in clean.lower()
    assert "onclick=" not in clean.lower()
    assert "javascript:" not in clean.lower()
    assert "evil.example" not in clean
    assert "#local-ok" in clean
    assert 'd="M0 0 L10 10"' in clean


def test_strip_paths_and_extract_transcript():
    raw = {
        "path": "/home/jburnhams/private/photo.jpg",
        "image": "/home/jburnhams/data/page.png",
        "note": "loaded from /home/jburnhams/work/secret.db",
        "text": "hello world",
        "nested": [{"file": "/tmp/a.wav", "score": 0.9}],
    }
    cleaned = _strip_paths(raw)
    assert "path" not in cleaned
    assert "image" not in cleaned
    assert "/home/jburnhams" not in cleaned["note"]
    assert cleaned["text"] == "hello world"
    assert cleaned["nested"] == [{"score": 0.9}]

    assert _extract_transcript({"text": "hi"}) == "hi"
    assert _extract_transcript({"segments": [{"text": "a"}, {"text": "b"}]}) == "a b"
    assert _extract_transcript({}) is None
    assert _extract_transcript("not-a-dict") is None  # type: ignore[arg-type]


def test_copy_safe_media_variants(tmp_path: Path):
    dest = tmp_path / "out"
    assert _copy_safe_media(tmp_path / "missing.png", dest, "x") is None

    # Large CMYK raster gets resized, converted to RGB, and written as WebP.
    big = tmp_path / "big.jpg"
    Image.new("CMYK", (1500, 900)).save(big)
    name = _copy_safe_media(big, dest, "big", max_image_dim=400)
    assert name == "big.webp"
    with Image.open(dest / "big.webp") as im:
        assert max(im.size) <= 400

    # Corrupt image is omitted (never copied raw with EXIF intact).
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-real-png")
    assert _copy_safe_media(bad_img, dest, "corrupt") is None

    # SVG is sanitized.
    svg = tmp_path / "in.svg"
    svg.write_text("<svg><script>alert(1)</script><rect/></svg>", encoding="utf-8")
    assert _copy_safe_media(svg, dest, "vec") == "vec.svg"
    assert "<script" not in (dest / "vec.svg").read_text(encoding="utf-8")

    # Audio is copied verbatim.
    flac = tmp_path / "in.flac"
    flac.write_bytes(b"fLaC")
    assert _copy_safe_media(flac, dest, "clip") == "clip.flac"

    # Unsupported extension returns None.
    other = tmp_path / "in.exe"
    other.write_bytes(b"MZ")
    assert _copy_safe_media(other, dest, "exe") is None


def test_select_representative_ids_branches():
    items = [
        SimpleNamespace(item_id=f"i-{i}", reference={"kind": "a" if i % 2 == 0 else "b"}, tags={}) for i in range(6)
    ]
    assert len(_select_representative_ids(items, 10)) == 6  # type: ignore[arg-type]
    assert _select_representative_ids(items, 0) == []  # type: ignore[arg-type]
    assert len(_select_representative_ids(items, 1)) == 1  # type: ignore[arg-type]

    picked = _select_representative_ids(items, 4)  # type: ignore[arg-type]
    assert len(picked) == 4
    assert {it.reference["kind"] for it in picked} == {"a", "b"}

    single_bucket = [SimpleNamespace(item_id=f"s-{i}", reference={}, tags={}) for i in range(6)]
    evenly = _select_representative_ids(single_bucket, 3)  # type: ignore[arg-type]
    assert [it.item_id for it in evenly] == ["s-0", "s-2", "s-5"]


def test_connect_readonly_missing_and_helpers(tmp_path: Path):
    with pytest.raises(ExportError, match="does not exist"):
        _connect_readonly(str(tmp_path / "nope.sqlite"))

    repo_root = Path(__file__).resolve().parents[2]
    arch = _build_architecture_snapshot(repo_root)
    assert arch["roles"] and arch["models"]
    assert _git_revision(tmp_path) == "unknown"


def test_plan_export_validate_and_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _, sel_toml = _make_sample_db(tmp_path)
    cfg = load_selection(sel_toml)
    assert cfg.release_id == "2026-test"
    assert len(cfg.experiments) == 1

    rows = plan_release(sel_toml)
    assert rows[0]["status"] == "ready"
    assert rows[0]["total_items"] == 11
    assert rows[0]["public_items"] == 10

    out_dir = tmp_path / "release"
    manifest = export_release(sel_toml, out_dir)
    assert manifest["counts"]["experiments"] == 1
    assert manifest["counts"]["examples"] == 4

    exp_data = json.loads((out_dir / "experiments" / "image-kind.json").read_text(encoding="utf-8"))
    assert "secret-cand" not in exp_data["results"]
    assert "secret-cand" not in exp_data["comparisons"]
    assert "secret-cand" not in exp_data["decision"]["per_candidate"]
    exported_ids = {ex["item_id"] for ex in exp_data["examples"]}
    assert "hist-001" not in exported_ids
    assert exp_data["confusion_matrix"] is not None
    assert exp_data["confusion_matrix"]["accuracy"] == 1.0
    assert exp_data["candidates"][0]["steps"] == [{"role": "resize", "model": "cpu", "into": "image"}]

    report = validate_release(out_dir, selection_path=sel_toml)
    assert report.ok, report.errors

    # Failed export must preserve the existing release untouched.
    bad_sel = tmp_path / "bad.toml"
    bad_sel.write_text(
        '[[experiments]]\nname = "missing"\ncapability_id = "c"\nsource_db = "/nonexistent/db.sqlite"\n',
        encoding="utf-8",
    )
    with pytest.raises(ExportError):
        export_release(bad_sel, out_dir)
    assert (out_dir / "manifest.json").exists()

    # Test only/skip filters on export_release (and overwriting an existing out_dir).
    skipped_dir = tmp_path / "skipped"
    skipped_dir.mkdir()
    skipped_manifest = export_release(sel_toml, skipped_dir, skip=("image-kind",))
    assert skipped_manifest["counts"]["experiments"] == 0

    only_dir = tmp_path / "only"
    only_manifest = export_release(sel_toml, only_dir, only=("nonexistent",))
    assert only_manifest["counts"]["experiments"] == 0

    # Test CLI subcommands (plan, export, validate, --json).
    assert cmd_publish(SimpleNamespace(action="plan", selection=str(sel_toml), json=False)) == 0
    assert cmd_publish(SimpleNamespace(action="plan", selection=str(sel_toml), json=True)) == 0
    cli_out = tmp_path / "cli_out"
    assert (
        cmd_publish(
            SimpleNamespace(
                action="export",
                selection=str(sel_toml),
                out=str(cli_out),
                only=None,
                skip=None,
                json=False,
            )
        )
        == 0
    )
    assert (
        cmd_publish(SimpleNamespace(action="validate", target=str(cli_out), selection=str(sel_toml), json=False)) == 0
    )
    assert cmd_publish(SimpleNamespace(action="validate", target=str(cli_out), selection=str(sel_toml), json=True)) == 0
    assert cmd_publish(SimpleNamespace(action="unknown")) == 1
    assert "PASS" in capsys.readouterr().out


def test_validate_release_error_conditions(tmp_path: Path):
    assert not validate_release(tmp_path / "missing_dir").ok
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not validate_release(empty).ok

    rel = tmp_path / "bad_rel"
    (rel / "experiments").mkdir(parents=True)
    (rel / "media").mkdir()

    exp_file = rel / "experiments" / "demo.json"
    exp_file.write_text(
        json.dumps(
            {
                "id": "demo",
                "note": "/home/jburnhams/secret.txt",
                "results": {"banned-cand": {}},
                "examples": [
                    {
                        "item_id": "hist-001",
                        "input_media": "media/missing_in.webp",
                        "outputs": [
                            {"candidate": "banned-cand", "media": "media/missing_out.webp"},
                            {"candidate": "no-media-cand", "media": "media/voice.wav"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    bad_svg = rel / "media" / "bad.svg"
    bad_svg.write_text('<svg><script>alert(1)</script><a href="java&#x73;cript:x()"/></svg>', encoding="utf-8")
    stray = rel / "media" / "stray.webp"
    stray.write_bytes(b"RIFF")

    manifest = {
        "schema_version": 1,
        "release_id": "test",
        "experiments": [{"id": "demo"}, {"id": "ghost"}, {"id": "revoked-exp"}],
        "files": {
            "experiments/demo.json": hashlib.sha256(exp_file.read_bytes()).hexdigest(),
            "media/bad.svg": "0" * 64,
            "media/not_there.webp": "1" * 64,
            "../escape.txt": "2" * 64,
        },
    }
    (rel / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    sel_toml = tmp_path / "sel.toml"
    sel_toml.write_text(
        '[[experiments]]\nname = "demo"\ncapability_id = "c"\nforbidden_item_prefixes = ["hist-"]\n'
        'exclude_candidates = ["banned-cand"]\nexclude_media_candidates = ["no-media-cand"]\n'
        '[[experiments]]\nname = "ghost"\ncapability_id = "c"\n',
        encoding="utf-8",
    )

    report = validate_release(rel, selection_path=sel_toml)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "home_path" in joined
    assert "svg_script" in joined
    assert "Unsafe SVG XML" in joined
    assert "Path traversal" in joined
    assert "Missing file" in joined
    assert "Checksum mismatch" in joined
    assert "Missing experiment JSON" in joined
    assert "not allowlisted" in joined
    assert "Untracked file" in joined
    assert "Excluded candidate" in joined
    assert "Excluded media" in joined
    assert "Unreferenced media file" in joined
    assert "violates selection allowlist/forbidden prefixes" in joined
    assert "Dangling input_media" in joined
    assert "Dangling output media" in joined


def test_export_without_stored_summary_is_readonly(tmp_path: Path):
    db_path, sel_toml = _make_sample_db(tmp_path)
    # Remove stored EvalSummary to simulate a CLI-only database.
    engine = create_engine(f"sqlite:///{db_path}")
    with C.session(engine) as session:
        session.query(EvalSummary).delete()
        session.commit()
    engine.dispose()

    out_dir = tmp_path / "no_summary_out"
    manifest = export_release(sel_toml, out_dir)
    assert manifest["counts"]["experiments"] == 1
    assert validate_release(out_dir, selection_path=sel_toml).ok
