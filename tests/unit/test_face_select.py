"""Unit tests for C4 reference selection (`src/stratamodels/faces/select.py`) and `POST /api/identities/{id}/references`."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from stratamodels.faces import api as face_api
from stratamodels.faces import select as face_select
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store


def _make_store():
    return FaceStore(memory_store().engine)


def _add_face(
    fs: FaceStore,
    ref: str,
    *,
    taken_at: float | None,
    iod: float = 60.0,
    pose: list[float] | None = None,
    capture_type: str = "born_digital",
    tags: list[str] | None = None,
    app: str = "immich",
):
    img = fs.save_image(
        app=app,
        ref=ref,
        path=f"/photos/{ref}.jpg",
        width=1000,
        height=1000,
        taken_at=taken_at,
        capture_type=capture_type,
        tags=tags or [app],
        faces=[
            {
                "bbox": [100.0, 100.0, 100.0 + iod * 2, 100.0 + iod * 2],
                "kps": [
                    [100.0 + iod * 0.5, 100.0 + iod],
                    [100.0 + iod * 1.5, 100.0 + iod],
                    [100.0 + iod, 100.0 + iod * 1.3],
                    [100.0 + iod * 0.6, 100.0 + iod * 1.7],
                    [100.0 + iod * 1.4, 100.0 + iod * 1.7],
                ],
                "pose": pose or [0.0, 0.0, 0.0],
                "det_score": 0.9,
                "embedding": [1.0] + [0.0] * 511,
            }
        ],
        model="buffalo_l",
    )
    return img["id"], img["faces"][0]["id"]


def test_select_references_consent_dedup_quality_age_and_pose():
    fs = _make_store()
    day = 86400.0
    year = 365.25 * day
    t_target = 1_700_000_000.0  # ~2023-11

    p = fs.create_identity(name="Alice", fields={"birth_date": "1990-05-10", "birth_precision": "day"})
    pid = p["id"]

    # Same-day burst: two faces on day +10, one with higher AdaFace norm -> burst collapsed to 1
    _img_b1, f_b1 = _add_face(fs, "b1", taken_at=t_target + 10 * day, iod=70.0, pose=[0.0, 0.0, 0.0])
    img_b2, f_b2 = _add_face(fs, "b2", taken_at=t_target + 10 * day + 60, iod=70.0, pose=[0.0, 0.0, 0.0])
    # Different day, diverse pose (yaw +25 deg), near in time
    img_pose, f_pose = _add_face(fs, "pose", taken_at=t_target + 30 * day, iod=70.0, pose=[25.0, 5.0, 0.0])
    # Far in time (20 years away)
    _img_far, f_far = _add_face(fs, "far", taken_at=t_target - 20 * year, iod=70.0, pose=[-20.0, 0.0, 0.0])
    # Generated image: must always be excluded
    _img_gen, f_gen = _add_face(fs, "gen", taken_at=t_target + 5 * day, iod=90.0, capture_type="generated")
    # Suggested (unverified) face: must always be excluded
    _img_sug, f_sug = _add_face(fs, "sug", taken_at=t_target + 2 * day, iod=90.0)

    fs.assign([f_b1, f_b2, f_pose, f_far, f_gen], pid, app="immich", status="confirmed")
    fs.assign([f_sug], pid, app="immich", status="suggested")
    fs.save_embeddings(
        model=face_select.DEFAULT_QUALITY_MODEL,
        items=[
            {"face_id": f_b1, "embedding": [1.0] + [0.0] * 511, "norm": 14.0},
            {"face_id": f_b2, "embedding": [1.0] + [0.0] * 511, "norm": 26.0},
            {"face_id": f_pose, "embedding": [1.0] + [0.0] * 511, "norm": 24.0},
            {"face_id": f_far, "embedding": [1.0] + [0.0] * 511, "norm": 24.0},
        ],
    )

    bundle = face_select.select_references(fs, pid, target_taken_at=t_target, k=5)
    assert bundle["allowed"] is True
    picked_ids = [r["face_id"] for r in bundle["references"]]
    # f_b2 beats f_b1 on the same day; f_gen and f_sug are excluded; near-time beats 20-year-old
    assert picked_ids == [f_b2, f_pose, f_far]
    assert sum(r["weight"] for r in bundle["references"]) == pytest.approx(1.0, abs=1e-4)

    # Filters: max_age_gap_years, exclude_image_ids, min_norm
    near_only = face_select.select_references(fs, pid, target_taken_at=t_target, max_age_gap_years=2.0)
    assert [r["face_id"] for r in near_only["references"]] == [f_b2, f_pose]
    excl = face_select.select_references(fs, pid, target_taken_at=t_target, exclude_image_ids=[img_b2, img_pose])
    assert [r["face_id"] for r in excl["references"]] == [f_b1, f_far]
    high_norm = face_select.select_references(fs, pid, target_taken_at=t_target, min_norm=25.0)
    assert [r["face_id"] for r in high_norm["references"]] == [f_b2]

    # Child age kernel decays faster than adult kernel
    assert face_select.age_kernel(5.0, is_child=True) < face_select.age_kernel(5.0, is_child=False)

    # Opt-in tag: hidden by default, but honoured when explicitly requested via `tags` (not just `include`)
    _img_priv, f_priv = _add_face(fs, "priv", taken_at=t_target + 3 * day, iod=80.0, tags=["private-optin"])
    fs.assign([f_priv], pid, app="immich", status="confirmed")
    fs.set_tag("private-optin", opt_in=True, share_named=False)
    assert f_priv not in [
        r["face_id"] for r in face_select.select_references(fs, pid, target_taken_at=t_target)["references"]
    ]
    assert [
        r["face_id"]
        for r in face_select.select_references(fs, pid, target_taken_at=t_target, tags=["private-optin"])["references"]
    ] == [f_priv]

    # Consent gate: allow_compose=False returns allowed=False and no references
    fs.update_identity(pid, fields={"consent": {"allow_compose": False}})
    denied = face_select.select_references(fs, pid, target_taken_at=t_target)
    assert denied["allowed"] is False and denied["reason"] == "consent_disallowed" and denied["references"] == []


def test_post_identity_references_route():
    app = FastAPI()
    fs = _make_store()
    face_api.mount(app, None, fs)
    client = TestClient(app)
    p = fs.create_identity(name="Bob")
    _img_id, fid = _add_face(fs, "r1", taken_at=1_700_000_000.0, iod=64.0)
    fs.assign([fid], p["id"], app="immich", status="confirmed")

    r = client.post(f"/api/identities/{p['id']}/references", json={"target_taken_at": 1_700_086_400.0, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["allowed"] is True and [x["face_id"] for x in body["references"]] == [fid]

    bad_strat = client.post(f"/api/identities/{p['id']}/references", json={"strategy": "bogus"})
    assert bad_strat.status_code == 400
    assert client.post("/api/identities/9999/references", json={}).status_code == 404
