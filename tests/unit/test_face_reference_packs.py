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
        return {"id": image_id, "path": self._img_path, "medium": None, "width": 400, "height": 400}


def test_create_hydrate_pin_regenerate_delete_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 400), (140, 120, 110)).save(src, format="JPEG")

    fs = _FakeFaceStore(src)
    sched = _FakeScheduler()
    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11}]},
    )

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

    # Regenerate a single slot (rechecks consent)
    regen = face_packs.regenerate_slot(fs, sched, 1, pack["id"], pose="front", seed=999)
    assert len(sched.submitted) == 3
    assert regen["slots"][0]["seed"] == 999
    assert regen["slots"][0]["status"] == "queued"

    # Consent revoked after pack creation blocks regeneration
    fs._allow = False
    with pytest.raises(ValueError, match="allow_compose"):
        face_packs.regenerate_slot(fs, sched, 1, pack["id"], pose="front", seed=1000)

    # Delete
    assert face_packs.delete_pack(1, pack["id"]) is True
    assert face_packs.delete_pack(1, pack["id"]) is False
    assert face_packs.list_packs(1, sched.store) == []


def test_medium_copy_scales_box_and_excludes_ineligible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    med = tmp_path / "medium.jpg"
    Image.new("RGB", (200, 200), (140, 120, 110)).save(med, format="JPEG")

    class _MedStore(_FakeFaceStore):
        def image(self, image_id: int) -> dict:
            # Original missing; medium is half width (200 vs 400)
            return {
                "id": image_id,
                "path": str(tmp_path / "gone.jpg"),
                "medium": "medium.jpg",
                "width": 400,
                "height": 400,
            }

    sched = _FakeScheduler()
    captured_boxes: list[list[float] | None] = []
    orig_crop = face_packs._save_head_crop

    def _spy(src: str, box: list[float] | None, dst: Path) -> bool:
        captured_boxes.append(box)
        return orig_crop(src, box, dst)

    monkeypatch.setattr(face_packs, "_save_head_crop", _spy)
    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11}]},
    )
    face_packs.create_pack(_MedStore(med), sched, 1, target_age=35.0, poses=["front"])
    # Original box [40, 40, 200, 220] scaled by 200/400 = 0.5 -> [20, 20, 100, 110]
    assert captured_boxes == [[20.0, 20.0, 100.0, 110.0]]

    # When selector returns no eligible references, fallback does NOT bypass eligibility
    monkeypatch.setattr(
        face_packs.face_select, "select_references", lambda *_a, **_kw: {"allowed": True, "references": []}
    )
    with pytest.raises(ValueError, match="no eligible confirmed faces"):
        face_packs.create_pack(_MedStore(med), sched, 1, target_age=35.0, poses=["front"])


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
    with pytest.raises(ValueError, match="gender"):
        face_packs.create_pack(_FakeFaceStore(src), sched, 1, target_age=30.0, gender="alien")


def test_pack_edge_cases_delete_cancel_and_slot_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    assert face_packs._parse_birth_timestamp(None) is None
    assert face_packs._parse_birth_timestamp("not-a-date") is None
    assert face_packs._parse_birth_timestamp("1990") is not None
    assert face_packs._parse_birth_timestamp("1990-05") is not None

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text("{broken", encoding="utf-8")
    assert face_packs._read_manifest(bad_dir) is None
    assert face_packs._read_manifest(tmp_path / "missing") is None
    assert face_packs._save_head_crop(str(tmp_path / "nope.jpg"), None, tmp_path / "x.jpg") is False
    # Existing crop returns True immediately
    existing = tmp_path / "exists.jpg"
    existing.write_bytes(b"jpg")
    assert face_packs._save_head_crop(str(tmp_path / "nope.jpg"), None, existing) is True

    # Big image gets downscaled to CROP_MAX_SIDE
    big = tmp_path / "big.jpg"
    Image.new("RGB", (1200, 1200), (100, 100, 100)).save(big, format="JPEG")
    dst_big = tmp_path / "big_crop.jpg"
    assert face_packs._save_head_crop(str(big), None, dst_big) is True
    assert max(Image.open(dst_big).size) <= face_packs.CROP_MAX_SIDE

    # Empty packs list when root does not exist
    sched = _FakeScheduler()
    cancelled: list[str] = []
    sched.cancel = lambda jid: cancelled.append(jid)  # type: ignore[attr-defined]
    assert face_packs.list_packs(99, sched.store) == []
    assert face_packs.delete_pack(99, "pack_000000000000", scheduler=sched) is False

    # Missing pack raises KeyError on patch, regenerate, slot_image_path
    with pytest.raises(KeyError):
        face_packs.patch_pack(99, "pack_000000000000", sched.store, pinned=True)
    with pytest.raises(KeyError):
        face_packs.regenerate_slot(_FakeFaceStore(big), sched, 99, "pack_000000000000", pose="front")
    with pytest.raises(ValueError, match="unknown pose"):
        face_packs.regenerate_slot(_FakeFaceStore(big), sched, 99, "pack_000000000000", pose="back")
    with pytest.raises(ValueError, match="unknown pose"):
        face_packs.slot_image_path(99, "pack_000000000000", "back")
    with pytest.raises(KeyError):
        face_packs.slot_image_path(99, "pack_000000000000", "front")

    # Create pack, hydrate failed job, check slot_image_path missing pose/file, and cancel jobs on delete
    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11, "weight": 0.0}]},
    )
    pack = face_packs.create_pack(_FakeFaceStore(big), sched, 1, target_age=30.0, poses=["front"])
    pid = pack["id"]
    with pytest.raises(KeyError, match="not in pack"):
        face_packs.slot_image_path(1, pid, "left_30")
    with pytest.raises(KeyError, match="not ready"):
        face_packs.slot_image_path(1, pid, "front")
    assert face_packs.delete_pack(1, pid, scheduler=sched) is True
    assert len(cancelled) == 1

    # Failed job hydration
    pack2 = face_packs.create_pack(_FakeFaceStore(big), sched, 1, target_age=31.0, poses=["front"])
    jid = pack2["slots"][0]["job_id"]
    sched.store.jobs[jid] = {"id": jid, "status": "failed", "error": "oom"}
    listed = face_packs.list_packs(1, sched.store)
    assert listed[0]["slots"][0]["status"] == "failed"
    assert listed[0]["slots"][0]["error"] == "oom"


def test_reference_packs_http_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from stratamodels.faces import api as faces_api

    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 400), (140, 120, 110)).save(src, format="JPEG")
    sched = _FakeScheduler()
    fs = _FakeFaceStore(src)
    app = FastAPI()
    faces_api.mount(app, sched, store=fs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11, "weight": 1.0}]},
    )

    with TestClient(app) as client:
        assert client.get("/api/identities/1/reference-packs").json() == {"items": []}
        assert client.post("/api/identities/1/reference-packs", json={"target_age": 0}).status_code == 400
        created = client.post("/api/identities/1/reference-packs", json={"target_age": 35, "poses": ["front"]})
        assert created.status_code == 201
        pid = created.json()["id"]

        assert client.patch(f"/api/identities/1/reference-packs/{pid}", json={"pinned": True}).json()["pinned"] is True
        assert (
            client.patch("/api/identities/1/reference-packs/pack_000000000000", json={"pinned": True}).status_code
            == 404
        )
        assert client.patch("/api/identities/1/reference-packs/bad", json={"pinned": True}).status_code == 400

        assert (
            client.post(f"/api/identities/1/reference-packs/{pid}/regenerate", json={"pose": "front"}).status_code
            == 200
        )
        assert (
            client.post(f"/api/identities/1/reference-packs/{pid}/regenerate", json={"pose": "bad"}).status_code == 400
        )
        assert (
            client.post(
                "/api/identities/1/reference-packs/pack_000000000000/regenerate", json={"pose": "front"}
            ).status_code
            == 404
        )

        # Mark portrait ready on disk and serve it
        pfile = tmp_path / "generated" / "reference-packs" / "p1" / pid / "front-portrait.png"
        Image.new("RGB", (64, 64), (10, 20, 30)).save(pfile, format="PNG")
        assert client.get(f"/api/identities/1/reference-packs/{pid}/images/front").status_code == 200
        assert client.get(f"/api/identities/1/reference-packs/{pid}/images/bad").status_code == 400
        assert client.get("/api/identities/1/reference-packs/pack_000000000000/images/front").status_code == 404

        assert client.delete(f"/api/identities/1/reference-packs/{pid}").json() == {"deleted": True}
        assert client.delete(f"/api/identities/1/reference-packs/{pid}").status_code == 404
        assert client.delete("/api/identities/1/reference-packs/bad").status_code == 400


def test_pack_running_delete_guard_pagination_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 400), (140, 120, 110)).save(src, format="JPEG")
    sched = _FakeScheduler()
    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11, "weight": 0.5}]},
    )

    # Selector returning allowed=False raises
    monkeypatch.setattr(
        face_packs.face_select, "select_references", lambda *_a, **_kw: {"allowed": False, "reason": "nope"}
    )
    with pytest.raises(ValueError, match="nope"):
        face_packs.create_pack(_FakeFaceStore(src), sched, 1, target_age=30.0, poses=["front"])

    # Pagination across >500 confirmed faces resolves face_id on page 2
    class _PagedStore(_FakeFaceStore):
        def faces_of(self, identity_id: int, status: str = "confirmed", limit: int = 500, offset: int = 0):
            if offset == 0:
                return [
                    {"id": 1000 + i, "image_id": 101, "box": [40, 40, 200, 220], "implied_age_years": 30.0}
                    for i in range(500)
                ]
            return [{"id": 11, "image_id": 101, "box": [40, 40, 200, 220], "implied_age_years": 30.0}]

    monkeypatch.setattr(
        face_packs.face_select,
        "select_references",
        lambda *_a, **_kw: {"allowed": True, "references": [{"face_id": 11, "weight": 0.5}]},
    )
    pack = face_packs.create_pack(_PagedStore(src), sched, 1, target_age=30.0, poses=["front"])
    pid = pack["id"]

    # Deleting while a slot's live job is running is rejected
    jid = pack["slots"][0]["job_id"]
    sched.store.jobs[jid] = {"id": jid, "status": "running"}
    with pytest.raises(ValueError, match="still generating"):
        face_packs.delete_pack(1, pid, scheduler=sched)

    # Regenerating a pose not yet in slots appends it; removing refs raises
    sched.store.jobs[jid] = {"id": jid, "status": "done"}
    reg = face_packs.regenerate_slot(_FakeFaceStore(src), sched, 1, pid, pose="left_30")
    assert any(s["pose"] == "left_30" for s in reg["slots"])

    refs_dir = tmp_path / "generated" / "reference-packs" / "p1" / pid / "refs"
    for p in refs_dir.iterdir():
        p.unlink()
    with pytest.raises(ValueError, match="no longer on disk"):
        face_packs.regenerate_slot(_FakeFaceStore(src), sched, 1, pid, pose="front")

    # Medium copy with missing/invalid width skips cleanly and raises when no readable refs remain
    class _BadMedStore(_FakeFaceStore):
        def image(self, image_id: int):
            return {
                "id": image_id,
                "path": str(tmp_path / "gone.jpg"),
                "medium": "missing.jpg",
                "width": 0,
                "height": 0,
            }

    with pytest.raises(ValueError, match="no readable"):
        face_packs.create_pack(_BadMedStore(src), sched, 1, target_age=30.0, poses=["front"])

    # list_packs skips non-pack directories and packs with missing/broken manifest; gender passes through
    root = tmp_path / "generated" / "reference-packs" / "p1"
    (root / "not_a_pack").mkdir(parents=True, exist_ok=True)
    (root / "pack_deadbeef0000").mkdir(parents=True, exist_ok=True)
    gpack = face_packs.create_pack(_FakeFaceStore(src), sched, 1, target_age=28.0, gender="woman", poses=["front"])
    assert gpack["gender"] == "woman"
    listed = face_packs.list_packs(1, sched.store)
    assert any(p["id"] == gpack["id"] for p in listed)
