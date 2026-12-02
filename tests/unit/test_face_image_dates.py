"""Unit + HTTP tests for bulk face image date updates (`PATCH /api/faces/images/dates`)."""

from __future__ import annotations

import datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from stratamodels.faces.api import mount
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store


def _client() -> tuple[FaceStore, TestClient]:
    fs = FaceStore(memory_store().engine)
    app = FastAPI()
    mount(app, SimpleNamespace(registry=None), store=fs)
    return fs, TestClient(app)


def _seed(fs: FaceStore) -> tuple[int, int, int, int]:
    """Seed one identity with DOB 1983-10-01 and two undated strata-reels stills."""
    ident = fs.create_identity("Alice", fields={"birth_date": "1983-10-01", "birth_precision": "day"})
    img1 = fs.save_image(
        app="strata-reels",
        ref="tape1/tr1/1.000",
        faces=[{"bbox": [10, 10, 110, 120], "det_score": 0.99, "embedding": [0.1] * 512}],
        model="buffalo_l",
        tags=["tape:1"],
        width=640,
        height=480,
    )
    img2 = fs.save_image(
        app="strata-reels",
        ref="tape1/tr2/2.000",
        faces=[{"bbox": [20, 20, 120, 130], "det_score": 0.98, "embedding": [0.2] * 512}],
        model="buffalo_l",
        tags=["tape:1"],
        width=640,
        height=480,
    )
    f1 = img1["faces"][0]["id"]
    f2 = img2["faces"][0]["id"]
    fs.assign([f1, f2], ident["id"], app="strata-reels", status="confirmed")
    return ident["id"], img1["id"], img2["id"], f1


def test_bulk_patch_image_dates_updates_implied_ages_and_clears():
    fs, client = _client()
    ident_id, img1_id, img2_id, _ = _seed(fs)

    # Initially undated -> no implied age
    before = fs.faces_of(ident_id)
    assert all(f["implied_age_years"] is None for f in before)

    ts_1989 = datetime.datetime(1989, 12, 15, tzinfo=datetime.UTC).timestamp()
    ts_1991 = datetime.datetime(1991, 12, 15, tzinfo=datetime.UTC).timestamp()

    # Bulk update one by ref, one by image_id, plus one missing ref
    r = client.patch(
        "/api/faces/images/dates",
        json={
            "app": "strata-reels",
            "items": [
                {
                    "ref": "tape1/tr1/1.000",
                    "taken_at": ts_1989,
                    "taken_precision": "month",
                    "taken_source": "human",
                    "capture_type": "video_frame",
                },
                {
                    "image_id": img2_id,
                    "taken_at": ts_1991,
                    "taken_precision": "month",
                    "taken_source": "human",
                },
                {"ref": "tape1/does-not-exist", "taken_at": ts_1989},
            ],
        },
    )
    assert r.status_code == 200
    assert r.json() == {"updated": 2, "missing": 1}

    # Image metadata updated in place
    im1 = fs.image(img1_id)
    assert im1["taken_at"] == pytest.approx(ts_1989)
    assert im1["taken_precision"] == "month"
    assert im1["taken_source"] == "human"
    assert im1["capture_type"] == "video_frame"

    # Faces now calculate implied_age_years and age_band automatically
    after = {f["image_id"]: f for f in fs.faces_of(ident_id)}
    assert after[img1_id]["implied_age_years"] == pytest.approx(6.2, abs=0.1)
    assert after[img1_id]["age_band"] == "6-12"
    assert after[img2_id]["implied_age_years"] == pytest.approx(8.2, abs=0.1)

    # Clearing dates works in bulk too
    r_clear = client.patch(
        "/api/faces/images/dates",
        json={
            "app": "strata-reels",
            "items": [
                {"ref": "tape1/tr1/1.000", "taken_at": None, "taken_precision": None, "taken_source": None},
            ],
        },
    )
    assert r_clear.status_code == 200
    assert r_clear.json() == {"updated": 1, "missing": 0}
    im1_cleared = fs.image(img1_id)
    assert im1_cleared["taken_at"] is None
    assert im1_cleared["taken_precision"] is None
    assert im1_cleared["taken_source"] is None


def test_bulk_patch_image_dates_empty_and_validation():
    _, client = _client()

    # Empty items list is a clean no-op
    r = client.patch("/api/faces/images/dates", json={"app": "strata-reels", "items": []})
    assert r.status_code == 200
    assert r.json() == {"updated": 0, "missing": 0}

    # Validation errors return 400
    for payload in [
        {"app": "", "items": [{"ref": "a"}]},
        {"app": "strata-reels", "items": [{"taken_at": 1.0}]},
        {"app": "strata-reels", "items": [{"ref": "a", "taken_precision": "decade"}]},
        {"app": "strata-reels", "items": [{"ref": "a", "taken_source": "alien"}]},
        {"app": "strata-reels", "items": [{"ref": "a", "capture_type": "polaroid"}]},
    ]:
        bad = client.patch("/api/faces/images/dates", json=payload)
        assert bad.status_code == 400
