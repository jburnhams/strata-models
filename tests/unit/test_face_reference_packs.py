"""Unit tests for target-age multi-pose reference packs (`stratamodels/faces/packs.py`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from stratamodels import settings
from stratamodels.faces import packs as face_packs


class _FakeJobStore:
    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def get(self, jid: str) -> dict | None:
        return self.jobs.get(jid)


class _FakeScheduler:
    def __init__(self):
        self.store = _FakeJobStore()
        self.submitted: list[dict] = []
        self.registry = SimpleNamespace(resolve=lambda role, model, app: SimpleNamespace(key=model or "instantid-sdxl"))

    def submit(self, role: str, params: dict, app: str, priority: str, model: str | None = None) -> dict:
        jid = f"job-{len(self.submitted) + 1}"
        job = {"id": jid, "status": "queued", "role": role, "params": params, "model": model}
        self.store.jobs[jid] = job
        self.submitted.append(job)
        return job


class _FakeFaceStore:
    def __init__(self, img_path: Path, *, allow_compose: bool = True):
        self._img_path = str(img_path)
        self._allow = allow_compose

    def identity(self, identity_id: int) -> dict:
        return {
            "id": identity_id,
            "name": "Ada",
            "fields": {"birth_date": "1985-06-15", "consent": {"allow_compose": self._allow}},
        }

    def faces_of(self, identity_id: int, status: str = "confirmed", limit: int = 500, offset: int = 0) -> list[dict]:
        return [
            {
                "id": 11,
                "image_id": 100,
                "box": [40.0, 40.0, 200.0, 220.0],
                "iod_px": 75.0,
                "det_score": 0.95,
                "implied_age_years": 34.5,
            }
        ]

    def image(self, image_id: int) -> dict:
        return {"id": image_id, "path": self._img_path, "medium": None}


def test_create_hydrate_pin_regenerate_delete_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 400), (140, 120, 110)).save(src, format="JPEG")

    fs = _FakeFaceStore(src)
    sched = _FakeScheduler()
    monkeypatch.setattr(face_packs.face_select, "select_references", lambda *_a, **_kw: {"items": [{"face_id": 11}]})

    pack = face_packs.create_pack(
        fs,
        sched,
        1,
        target_age=35.0,
        gender="woman",
        poses=["front", "left_30"],
        seed=100,
    )
    assert pack["target_age"] == 35.0
    assert pack["evidence_class"] == "synthesised"
    assert pack["pinned"] is False
    assert len(pack["slots"]) == 2
    assert len(sched.submitted) == 2
    assert sched.submitted[0]["params"]["pose"] == "front"
    assert sched.submitted[1]["params"]["pose"] == "left_30"

    # Mark first job done with a real PNG on disk and verify hydration + image lookup
    j1 = sched.submitted[0]
    portrait = Path(j1["params"]["out"]).with_name("front-portrait.png")
    Image.new("RGB", (64, 64), (10, 20, 30)).save(portrait, format="PNG")
    sched.store.jobs[j1["id"]].update(
        status="done",
        result={"path": j1["params"]["out"], "portrait_path": str(portrait), "detected_yaw": 1.2, "seconds": 25.0},
    )
    listed = face_packs.list_packs(1, sched.store)
    assert len(listed) == 1
    assert listed[0]["slots"][0]["status"] == "done"
    assert listed[0]["slots"][0]["detected_yaw"] == 1.2
    assert listed[0]["slots"][0]["portrait_url"] is not None
    assert face_packs.slot_image_path(1, pack["id"], "front", variant="portrait") == portrait

    # Pin
    pinned = face_packs.patch_pack(1, pack["id"], sched.store, pinned=True)
    assert pinned["pinned"] is True

    # Regenerate a single slot
    regen = face_packs.regenerate_slot(sched, 1, pack["id"], pose="front", seed=999)
    assert len(sched.submitted) == 3
    assert regen["slots"][0]["seed"] == 999
    assert regen["slots"][0]["status"] == "queued"

    # Delete
    assert face_packs.delete_pack(1, pack["id"]) is True
    assert face_packs.delete_pack(1, pack["id"]) is False
    assert face_packs.list_packs(1, sched.store) == []


def test_pack_validation_and_consent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 400), (140, 120, 110)).save(src, format="JPEG")
    sched = _FakeScheduler()

    with pytest.raises(ValueError, match="allow_compose"):
        face_packs.create_pack(_FakeFaceStore(src, allow_compose=False), sched, 1, target_age=35.0)
    with pytest.raises(ValueError, match="target_age"):
        face_packs.create_pack(_FakeFaceStore(src), sched, 1, target_age=0.0)
    with pytest.raises(ValueError, match="unknown pose"):
        face_packs.create_pack(_FakeFaceStore(src), sched, 1, target_age=30.0, poses=["upside_down"])
    with pytest.raises(ValueError, match="invalid pack id"):
        face_packs.patch_pack(1, "../escape", sched.store, pinned=True)
