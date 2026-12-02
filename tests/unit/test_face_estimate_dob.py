"""Unit + HTTP tests for `POST /api/identities/{id}/estimate-birth-date`."""

from __future__ import annotations

import datetime
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from stratamodels.faces.api import mount
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store


def _make_app(ages_by_call: list[float]):
    fs = FaceStore(memory_store().engine)
    app = FastAPI()
    submitted: list[dict] = []

    def submit(role, params, app_name, priority, model=None):
        idx = len(submitted)
        submitted.append({"role": role, "params": params, "app": app_name, "priority": priority, "model": model})
        age = ages_by_call[min(idx, len(ages_by_call) - 1)]
        return {
            "id": idx + 1,
            "status": "done",
            "model": model or "mivolo-v2",
            "result": {"age": age, "model": "mivolo-v2"},
        }

    sched = SimpleNamespace(
        submit=submit,
        store=SimpleNamespace(get=lambda jid: {"id": jid, "status": "done", "result": {"age": 40.0}}),
        registry=SimpleNamespace(
            resolve=lambda role, model, app_name: SimpleNamespace(key="buffalo_l", settings_hash="h1")
        ),
    )
    mount(app, sched, store=fs)
    return fs, TestClient(app), submitted


def test_estimate_birth_date_from_dated_faces_and_respects_human_dob(tmp_path):
    fs, client, submitted = _make_app([50.0, 48.0, 52.0])
    img_path = tmp_path / "vhs_frame.jpg"
    Image.new("RGB", (640, 480), (120, 120, 120)).save(img_path, "JPEG")

    reg = fs.create_identity("Reg")
    ts_1989 = datetime.datetime(1989, 12, 15, tzinfo=datetime.UTC).timestamp()
    fids = []
    for i in range(3):
        im = fs.save_image(
            app="strata-reels",
            ref=f"vhs-{i}",
            path=str(img_path),
            width=640,
            height=480,
            taken_at=ts_1989,
            faces=[{"bbox": [100, 100, 200, 200], "det_score": 0.9 - i * 0.01}],
            model="buffalo_l",
        )
        fids.append(im["faces"][0]["id"])
    fs.assign(fids, reg["id"], app="strata-reels", status="confirmed")

    # 1. Estimate DOB: median of [50, 48, 52] = 50 yrs in Dec 1989 -> birth year 1939 (circa, inferred)
    r = client.post(f"/api/identities/{reg['id']}/estimate-birth-date", json={"app": "strata-reels"})
    assert r.status_code == 200
    body = r.json()
    assert body["birth_date"] == "1939"
    assert body["birth_precision"] == "circa"
    assert body["birth_source"] == "inferred"
    assert body["n_faces"] == 3
    assert body["saved"] is True
    assert body["skipped"] is False
    assert len(submitted) == 3

    ident = fs.identity(reg["id"])
    assert ident["fields"]["birth_date"] == "1939"
    assert ident["fields"]["birth_precision"] == "circa"
    assert ident["fields"]["birth_source"] == "inferred"

    # 2. Second call reuses saved FaceAgeEstimates without submitting new face-age jobs
    r2 = client.post(f"/api/identities/{reg['id']}/estimate-birth-date", json={"app": "strata-reels"})
    assert r2.status_code == 200
    assert r2.json()["birth_date"] == "1939"
    assert len(submitted) == 3

    # 3. Once a human DOB is recorded, estimate-birth-date skips without overwriting unless force=True
    fs.update_identity(
        reg["id"],
        fields={"name": "Reg", "birth_date": "1940-05-01", "birth_precision": "day", "birth_source": "human"},
    )
    r3 = client.post(f"/api/identities/{reg['id']}/estimate-birth-date", json={"app": "strata-reels"})
    assert r3.status_code == 200
    assert r3.json()["skipped"] is True
    assert r3.json()["birth_date"] == "1940-05-01"
    assert fs.identity(reg["id"])["fields"]["birth_date"] == "1940-05-01"

    # 4. Person with no dated faces skips cleanly
    undated = fs.create_identity("Undated")
    r4 = client.post(f"/api/identities/{undated['id']}/estimate-birth-date", json={"app": "strata-reels"})
    assert r4.status_code == 200
    assert r4.json()["skipped"] is True
    assert r4.json()["n_faces"] == 0
