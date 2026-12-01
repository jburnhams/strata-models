"""Unit tests for the WP0 face-restoration oracle dataset builder (`scripts/evals/face_oracle.py`)."""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "scripts", "evals", "face_oracle.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("face_oracle", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["face_oracle"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_align_crop_and_degrade_crop_determinism_and_monotonicity():
    m = _load_module()
    # High-frequency checkerboard pattern so blur/downscale measurably lowers spatial variance
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[::4, ::4, 0] = 240
    arr[2::4, 2::4, 1] = 220
    arr[1::4, 3::4, 2] = 200
    img = Image.fromarray(arr, mode="RGB")

    crop = m.align_crop(img, [64, 64, 192, 192], size=128)
    assert crop.size == (128, 128)
    assert crop.mode == "RGB"

    d4a = m.degrade_crop(crop, 4, seed=42)
    d4b = m.degrade_crop(crop, 4, seed=42)
    assert d4a.size == (128, 128)
    assert np.array_equal(np.asarray(d4a), np.asarray(d4b))

    # x16 degrades further from the sharp crop than x4 (higher MSE on structured stripes)
    stripes = np.zeros((128, 128, 3), dtype=np.uint8)
    stripes[:, ::16, :] = 240
    stripes[:, 1::16, :] = 240
    stripes[:, 2::16, :] = 240
    stripes[:, 3::16, :] = 240
    s_img = Image.fromarray(stripes, mode="RGB")
    s4 = np.asarray(m.degrade_crop(s_img, 4, seed=42), dtype=np.float32)
    s16 = np.asarray(m.degrade_crop(s_img, 16, seed=42), dtype=np.float32)
    ref = stripes.astype(np.float32)
    assert float(np.mean((s16 - ref) ** 2)) > float(np.mean((s4 - ref) ** 2))
    with pytest.raises(ValueError, match="scale must be >= 2"):
        m.degrade_crop(crop, 1, seed=1)


def test_split_targets_and_references_is_event_disjoint():
    m = _load_module()
    day = 86400.0
    t0 = 1_700_000_000.0
    # 6 distinct days, with 2 photos on day 0 to confirm same-day faces never leak across splits
    faces = [
        {"id": 1, "image_id": 10, "taken_at": t0, "iod_px": 80.0, "det_score": 0.9},
        {"id": 2, "image_id": 11, "taken_at": t0 + 3600, "iod_px": 75.0, "det_score": 0.9},
        {"id": 3, "image_id": 12, "taken_at": t0 + 2 * day, "iod_px": 70.0, "det_score": 0.9},
        {"id": 4, "image_id": 13, "taken_at": t0 + 5 * day, "iod_px": 65.0, "det_score": 0.9},
        {"id": 5, "image_id": 14, "taken_at": t0 + 10 * day, "iod_px": 90.0, "det_score": 0.9},
        {"id": 6, "image_id": 15, "taken_at": t0 + 20 * day, "iod_px": 60.0, "det_score": 0.9},
        {"id": 7, "image_id": 16, "taken_at": t0 + 30 * day, "iod_px": 85.0, "det_score": 0.9},
    ]
    targets, refs = m.split_targets_and_references(faces, targets_per_person=2, refs_per_person=4)
    assert len(targets) == 2
    assert len(refs) == 4
    t_days = {m.day_key(f["taken_at"], f["image_id"]) for f in targets}
    r_days = {m.day_key(f["taken_at"], f["image_id"]) for f in refs}
    assert t_days.isdisjoint(r_days)
    assert {f["image_id"] for f in targets}.isdisjoint({f["image_id"] for f in refs})

    # Single day cannot be split without leakage
    t_empty, r_empty = m.split_targets_and_references(faces[:2])
    assert t_empty == [] and r_empty == []

    # filter_disjoint_references excludes same-day and same-image references for the real-VHS arm
    vhs_target = {"id": 99, "image_id": 200, "taken_at": t0 + 1800}
    disjoint = m.filter_disjoint_references(vhs_target, faces)
    assert all(m.day_key(r["taken_at"], r["image_id"]) != m.day_key(vhs_target["taken_at"], 200) for r in disjoint)
    assert [r["id"] for r in disjoint] == [3, 4, 5, 6, 7]


def test_consent_and_is_sharp_face_helpers():
    m = _load_module()
    assert m._allow_compose({"fields": {}}) is True
    assert m._allow_compose({"fields": {"consent": {"allow_compose": True}}}) is True
    assert m._allow_compose({"fields": {"consent": {"allow_compose": False}}}) is False
    assert m.is_sharp_face({"iod_px": 45.0, "width_px": 80.0}) is True
    assert m.is_sharp_face({"iod_px": 25.0, "width_px": 110.0}) is True
    assert m.is_sharp_face({"iod_px": 20.0, "width_px": 60.0}) is False
    assert m._sibling_ids(
        {
            "fields": {
                "relatives": [
                    {"identity_id": 3, "relation": "sibling"},
                    {"identity_id": 4, "relation": "parent"},
                    {"identity_id": 5, "relation": "twin"},
                ]
            }
        }
    ) == [3, 5]


def test_fetch_sharp_faces_paginates_past_first_page(tmp_path, monkeypatch):
    m = _load_module()
    p1 = tmp_path / "vhs.png"
    p2 = tmp_path / "sharp.png"
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")

    pages = {
        "/api/identities/7/faces?limit=1&offset=0": {
            "items": [{"id": 1, "image_id": 10, "box": [0, 0, 100, 100], "iod_px": 50.0, "det_score": 0.9}]
        },
        "/api/identities/7/faces?limit=1&offset=1": {
            "items": [{"id": 2, "image_id": 20, "box": [0, 0, 120, 120], "iod_px": 60.0, "det_score": 0.8}]
        },
        "/api/identities/7/faces?limit=1&offset=2": {"items": []},
        "/api/faces/images/10": {"id": 10, "path": str(p1), "tags": ["strata-reels"], "taken_at": 1000.0},
        "/api/faces/images/20": {"id": 20, "path": str(p2), "tags": ["immich"], "taken_at": 2000.0},
    }
    monkeypatch.setattr(m.sm, "request", lambda _meth, path: pages[path])
    sharp = m.fetch_sharp_faces(7, {}, min_iod=40.0, min_width=96.0, page_size=1)
    assert [f["id"] for f in sharp] == [2]

    # Custom exclude_tags drops matching footage tags as well
    pages["/api/faces/images/20"]["tags"] = ["custom-vhs"]
    assert (
        m.fetch_sharp_faces(
            7, {}, min_iod=40.0, min_width=96.0, exclude_tags=m.EXCLUDED_REF_TAGS | {"custom-vhs"}, page_size=1
        )
        == []
    )

    # transform_kps maps original landmarks into 512x512 crop coordinates
    bounds = m.crop_bounds(400, 400, [100, 100, 200, 200], pad=1.0)
    assert bounds == (100, 100, 200, 200)
    mapped = m.transform_kps([[100, 100], [200, 100], [150, 150], [125, 175], [175, 175]], bounds, size=200)
    assert mapped == [[0.0, 0.0], [200.0, 0.0], [100.0, 100.0], [50.0, 150.0], [150.0, 150.0]]
    assert m.transform_kps(None, bounds) is None
