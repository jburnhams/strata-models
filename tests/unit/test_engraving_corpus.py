"""Unit tests for Phase 1 (P1) engraving corpus: determinism, leakage guards, grouped splits, crops, and rights."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from stratamodels.evals.engraving_corpus import (
    PINNED_DEV_WORK_PAGES,
    SCHEMA_VERSION,
    build_book_engraving_manifest,
    build_engraving_splits,
    canonical_manifest_hash,
    extract_native_crops,
    generate_synthetic_geometry,
    load_manifest_jsonl,
    strip_evaluator_only,
    validate_manifest_item,
    verify_no_leakage,
    write_manifest_jsonl,
)


def test_synthetic_geometry_is_deterministic_and_valid_pure_vector(tmp_path: Path):
    """Building Synthetic-Geometry twice produces identical hashes, valid pure-vector SVGs, and valid manifests."""
    items_a = generate_synthetic_geometry(tmp_path / "run_a", size=256, seed=42)
    items_b = generate_synthetic_geometry(tmp_path / "run_b", size=256, seed=42)

    assert len(items_a) == 12
    assert canonical_manifest_hash(items_a) == canonical_manifest_hash(items_b)

    for a, b in zip(items_a, items_b, strict=True):
        assert validate_manifest_item(a) == []
        assert a["source"]["image_sha256"] == b["source"]["image_sha256"]
        assert a["reference"]["svg_sha256"] == b["reference"]["svg_sha256"]
        assert a["publication"]["approved"] is True
        assert a["source"]["artwork_rights"] == "cc0_generated"

        svg_text = Path(a["reference"]["svg_path"]).read_text(encoding="utf-8")
        assert "<!DOCTYPE" not in svg_text.upper()
        assert "<image" not in svg_text.lower()
        root = ET.fromstring(svg_text)  # noqa: S314
        ids = {el.attrib.get("id") for el in root.iter() if "id" in el.attrib}
        for group_id in a["reference"]["ground_truth"]["edit_groups"]:
            assert group_id in ids, f"Missing declared edit group {group_id!r} in {a['item_id']}"

    # Round-trip JSONL persistence
    manifest_path = tmp_path / "synthetic-geometry.jsonl"
    digest = write_manifest_jsonl(manifest_path, items_a, header_comment="test")
    loaded = load_manifest_jsonl(manifest_path)
    assert len(loaded) == 12
    assert canonical_manifest_hash(loaded) == digest


def test_observation_evaluation_separation_and_sentinel_leakage(tmp_path: Path):
    """strip_evaluator_only removes all target references and verify_no_leakage catches injected sentinels."""
    items = generate_synthetic_geometry(tmp_path / "synth", size=128, seed=7)
    agent_views = [strip_evaluator_only(it) for it in items]

    for av in agent_views:
        assert "reference" not in av
        assert av["input"]["allowed_observations"] == ["source_scan", "input_ink_mask", "derived_crops"]

    assert verify_no_leakage(agent_views, items) == []

    # Inject sentinel token, target SVG path, and target SHA-256 into an agent payload and assert detection
    leaked_sentinel = copy.deepcopy(agent_views)
    leaked_sentinel[0]["debug_note"] = items[0]["reference"]["ground_truth"]["sentinel"]
    assert any("sentinel" in msg for msg in verify_no_leakage(leaked_sentinel, items))

    leaked_svg_path = copy.deepcopy(agent_views)
    leaked_svg_path[0]["input"]["hint"] = Path(items[0]["reference"]["svg_path"]).name
    assert any("svg_path" in msg for msg in verify_no_leakage(leaked_svg_path, items))

    leaked_sha = copy.deepcopy(agent_views)
    leaked_sha[0]["input"]["hash_hint"] = items[0]["reference"]["svg_sha256"]
    assert any("svg_sha256" in msg for msg in verify_no_leakage(leaked_sha, items))


def test_grouped_splits_never_straddle_pages_and_pin_punch_and_judy():
    """Multi-figure pages stay together in one split and pinned Punch & Judy pilot pages stay in dev."""
    records = []
    # Include pinned pages + 10 unpinned pages with 2 figures each
    pages = [("c1828", "p012"), ("hist", "p118")] + [("c1828", f"p{i:03d}") for i in range(30, 40)]
    for book, page in pages:
        for fig in ("1", "2"):
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "item_id": f"{book}-{page}-f{fig}",
                    "suite": "engraving-dev",
                    "split": "dev",
                    "source": {
                        "work_id": f"work-{book}",
                        "book_short": book,
                        "page_locator": page,
                        "image_sha256": "a" * 64,
                        "artwork_rights": "public_domain",
                        "scan_rights": "review_required",
                    },
                    "input": {
                        "artifact_id": f"scan:{book}-{page}-f{fig}",
                        "width_px": 512,
                        "height_px": 512,
                        "allowed_observations": ["source_scan"],
                    },
                    "reference": {"availability": "none", "evaluator_only": True},
                    "publication": {"approved": False},
                }
            )

    dev, test = build_engraving_splits(records, test_fraction=0.4)
    assert dev and test

    dev_groups = {(r["source"]["book_short"], r["source"]["page_locator"]) for r in dev}
    test_groups = {(r["source"]["book_short"], r["source"]["page_locator"]) for r in test}
    assert dev_groups.isdisjoint(test_groups)

    for pinned in (("c1828", "p012"), ("hist", "p118")):
        assert pinned in PINNED_DEV_WORK_PAGES
        assert pinned in dev_groups
        assert pinned not in test_groups

    # Determinism check
    dev2, test2 = build_engraving_splits(records, test_fraction=0.4)
    assert [x["item_id"] for x in dev] == [x["item_id"] for x in dev2]
    assert [x["item_id"] for x in test] == [x["item_id"] for x in test2]


def test_native_crops_and_book_manifest_builder(tmp_path: Path):
    """Native crops preserve 1:1 scan pixels, stay in parent split, and validate cleanly."""
    pic_dir = tmp_path / "pics"
    pic_dir.mkdir()
    # Create two 600x600 synthetic hatched engravings + a duplicate fpage scan that must be deduplicated
    for fname in ("c1828-p012-f82.png", "c1828-p012-fpage.png", "hist-p200-f99.png"):
        im = Image.new("RGB", (600, 600), (250, 248, 240))
        dr = ImageDraw.Draw(im)
        for y in range(60, 540, 10):
            dr.line([(60, y), (540, y + 12)], fill=(20, 20, 20), width=2)
        for x in range(80, 520, 14):
            dr.line([(x, 80), (x - 10, 520)], fill=(20, 20, 20), width=2)
        im.save(pic_dir / fname)

    labels_toml = tmp_path / "labels.toml"
    labels_toml.write_text(
        '[[pictures]]\nbook = "c1828"\npage = 12\nshape = 1.0\nkind = "engraving"\n\n'
        '[[pictures]]\nbook = "hist"\npage = 200\nshape = 1.0\nkind = "wood-engraving"\n',
        encoding="utf-8",
    )

    dev, test = build_book_engraving_manifest(
        pic_dir,
        labels_toml,
        crops_dir=tmp_path / "crops",
        crop_size=256,
        max_crops_per_item=2,
        test_fraction=0.5,
    )
    all_items = dev + test
    assert len(all_items) >= 4  # 2 deduplicated full images + native crops
    assert not any("fpage" in it["item_id"] for it in all_items)
    for item in all_items:
        assert validate_manifest_item(item) == []
        assert item["publication"]["approved"] is False

    # Verify crops inherited exact parent split and 1:1 dimensions
    crops = [it for it in all_items if it["labels"].get("is_crop")]
    assert len(crops) >= 2
    by_id = {it["item_id"]: it for it in all_items}
    for c in crops:
        parent = by_id[c["source"]["parent_item_id"]]
        assert c["split"] == parent["split"]
        assert c["suite"] == parent["suite"]
        assert c["input"]["width_px"] == 256
        assert c["input"]["height_px"] == 256
        assert len(c["input"]["crop_box_px"]) == 4

    # Direct extract_native_crops returns empty list when image is smaller than crop_size
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(tiny)
    assert extract_native_crops(tiny, tmp_path / "tiny_crops", all_items[0], crop_size=256) == []

    # max_crops=0 writes nothing; a negative limit is rejected
    big = pic_dir / "hist-p200-f99.png"
    zero_dir = tmp_path / "zero_crops"
    assert extract_native_crops(big, zero_dir, all_items[0], crop_size=256, max_crops=0) == []
    assert not zero_dir.exists()
    with pytest.raises(ValueError, match="max_crops"):
        extract_native_crops(big, zero_dir, all_items[0], crop_size=256, max_crops=-1)


def test_unstripped_record_is_caught_by_its_evaluator_only_key():
    """A payload that still carries the `evaluator_only` key leaks even with no path, hash or sentinel."""
    payload = {"item": {"reference": {"availability": "none", "evaluator_only": True}}}
    assert any("evaluator_only" in leak for leak in verify_no_leakage(payload, []))
    assert verify_no_leakage({"item": {"reference": {"availability": "none"}}}, []) == []
    assert any("evaluator_only" in leak for leak in verify_no_leakage([{"a": [{"evaluator_only": 1}]}], []))


def test_splits_group_by_work_id_even_when_book_short_is_missing():
    """Two records of one work and page stay together whether or not they carry `book_short`; pins use short names."""

    def rec(item_id, **src):
        return {
            "item_id": item_id,
            "source": {"work_id": "collier-cruikshank-1828-punch-and-judy", "page_locator": "p012", **src},
        }

    dev, test = build_engraving_splits([rec("a", book_short="c1828"), rec("b")], test_fraction=1.0)
    assert [r["item_id"] for r in dev] == ["a", "b"] and test == []


def test_validate_manifest_item_catches_missing_rights_and_evaluator_flag():
    """Validator rejects incomplete provenance, missing dimensions, or non-evaluator_only references."""
    bad = {
        "schema_version": 99,
        "item_id": "",
        "suite": "unknown",
        "split": "val",
        "source": {"work_id": "", "image_sha256": None, "artwork_rights": "", "scan_rights": ""},
        "input": {"artifact_id": "", "width_px": 0, "height_px": -5, "allowed_observations": []},
        "reference": {"availability": "bogus", "evaluator_only": False},
        "publication": {"approved": "yes"},
    }
    errs = validate_manifest_item(bad)
    assert len(errs) >= 10
