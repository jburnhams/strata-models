"""Unit + HTTP tests for fast deterministic face crops (`GET /api/faces/crops/{id}_{px}.webp`)."""

from __future__ import annotations

import os
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from stratamodels import settings
from stratamodels.faces.api import faces_dir, mount
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store


def test_fast_crop_zero_db_cache_medium_first_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    fs = FaceStore(memory_store().engine)
    app = FastAPI()
    mount(app, SimpleNamespace(registry=None), store=fs)
    client = TestClient(app)

    # Create a red 400x400 medium WebP and a blue 800x800 original JPEG so we can tell which source was cut
    med_rel = os.path.join("faces", "medium", "m1.webp")
    med_abs = tmp_path / med_rel
    med_abs.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 400), (220, 30, 30)).save(med_abs, "WEBP")

    orig_abs = tmp_path / "orig.jpg"
    Image.new("RGB", (800, 800), (30, 30, 220)).save(orig_abs, "JPEG")

    img = fs.save_image(
        app="immich",
        ref="r1",
        path=str(orig_abs),
        medium=med_rel,
        width=800,
        height=800,
        faces=[{"bbox": [100, 100, 300, 300], "det_score": 0.99}],
        model="buffalo_l",
    )
    fid = img["faces"][0]["id"]

    # 1. Small thumbnail (px=192 <= 256) cuts from medium (red), caches to by-face/{fid}_192.webp
    r1 = client.get(f"/api/faces/crops/{fid}_192.webp")
    assert r1.status_code == 200
    assert r1.headers["cache-control"] == "public, max-age=3600, stale-while-revalidate=86400"
    fast_192 = os.path.join(faces_dir(), "crops", "by-face", f"{fid}_192.webp")
    assert os.path.isfile(fast_192)
    with Image.open(fast_192) as im:
        r_ch, _, b_ch = im.convert("RGB").getpixel((im.width // 2, im.height // 2))
        assert r_ch > b_ch  # cut from red medium copy

    # 2. Second request hits the zero-DB fast path without calling fs.image_for_face
    called = False

    def boom(_fid):
        nonlocal called
        called = True
        raise AssertionError("should not touch DB on warm cache hit")

    monkeypatch.setattr(fs, "image_for_face", boom)
    r2 = client.get(f"/api/faces/crops/{fid}_192.webp")
    assert r2.status_code == 200
    assert not called
    # Legacy /crop endpoint hits the exact same deterministic cache file too
    r3 = client.get(f"/api/faces/{fid}/crop?px=192")
    assert r3.status_code == 200
    assert not called

    # 3. Reindexing the image invalidates cached by-face crops for updated/removed faces
    monkeypatch.undo()
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    reidx = client.post(
        "/api/faces/images",
        json={
            "app": "immich",
            "ref": "r1",
            "path": str(orig_abs),
            "model": "buffalo_l",
            "faces": [{"bbox": [105, 105, 305, 305], "det_score": 0.99}],
        },
    )
    assert reidx.status_code == 200
    assert not os.path.isfile(fast_192)

    # Re-warm cache, then verify deleting the image removes its cached by-face crop file
    r4 = client.get(f"/api/faces/crops/{fid}_192.webp")
    assert r4.status_code == 200
    assert os.path.isfile(fast_192)
    rd = client.delete(f"/api/faces/images/{img['id']}")
    assert rd.status_code == 200
    assert not os.path.isfile(fast_192)
