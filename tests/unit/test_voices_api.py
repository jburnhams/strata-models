"""HTTP API tests for the shared voice store (`stratamodels.voices.api`) over the fake scheduler."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stratamodels import gpu
from stratamodels.registry import Registry
from stratamodels.runtimes import fake
from stratamodels.server.app import create_app
from stratamodels.voices.store import EMBEDDING_DIM


def _worker(scheduler, n: int = 1) -> threading.Thread:
    def go() -> None:
        end, done = time.monotonic() + 30, 0
        while done < n and time.monotonic() < end:
            time.sleep(0.02)
            if scheduler.step() is not None:
                done += 1

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


def speaker_vec(k: int, noise: float = 0.01, seed: int = 0) -> list[float]:
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[k] = 1.0
    v = v + np.random.default_rng(seed).normal(0, noise, EMBEDDING_DIM).astype(np.float32)
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture
def registry():
    return Registry.from_dict(
        {
            "roles": {
                "echo": {"model": "small"},
                "faces": {"model": "fakeface"},
                "speaker-embedding": {"model": "fakespk"},
            },
            "models": {
                "small": {"runtime": "fake", "roles": ["echo"], "vram_gb": 2},
                "fakeface": {"runtime": "fake", "roles": ["faces"], "vram_gb": 1},
                "fakespk": {"runtime": "fake", "roles": ["speaker-embedding"], "vram_gb": 1},
            },
        }
    )


@pytest.fixture
def client(scheduler, monkeypatch):
    real = fake.run

    def run(handle, params):
        if "items" in params:
            embs = []
            for it in params["items"]:
                p = str(it.get("path", ""))
                k = 2 if "bob" in p else 1
                embs.append(speaker_vec(k, seed=len(p)))
            return {"embeddings": embs, "dim": EMBEDDING_DIM, "model": "fakespk"}
        return real(handle, params)

    monkeypatch.setattr(fake, "run", run)
    app = create_app(scheduler, gpu.History(lambda: None))
    return TestClient(app)


def test_voice_api_end_to_end(client, scheduler, tmp_path):
    alice_wav = tmp_path / "alice_take.flac"
    bob_wav = tmp_path / "bob_take.flac"
    query_wav = tmp_path / "alice_reel_S1.flac"
    for f in (alice_wav, bob_wav, query_wav):
        f.write_bytes(b"fake-audio")

    # Create shared identities via /api/identities
    alice = client.post("/api/identities", json={"name": "Alice"}).json()
    bob = client.post("/api/identities", json={"name": "Bob"}).json()

    # Index Alice via speaker-embedding job
    t1 = _worker(scheduler, 1)
    r1 = client.post(
        "/api/voices/clips",
        json={
            "app": "strata-voice",
            "ref": "take:1",
            "path": str(alice_wav),
            "clip": [0.0, 3.0],
            "duration_s": 3.0,
            "source_kind": "studio",
        },
    )
    t1.join(timeout=5)
    assert r1.status_code == 200
    c_alice = r1.json()
    assert c_alice["model"] == "fakespk"

    # Idempotent second call returns same clip (no job queued)
    r1_again = client.post(
        "/api/voices/clips",
        json={"app": "strata-voice", "ref": "take:1", "path": str(alice_wav)},
    )
    assert r1_again.status_code == 200
    assert r1_again.json()["id"] == c_alice["id"]

    # Index Bob via imported embedding
    r2 = client.post(
        "/api/voices/clips",
        json={
            "app": "strata-voice",
            "ref": "take:2",
            "path": str(bob_wav),
            "embedding": speaker_vec(2, seed=5),
            "model": "fakespk",
            "source_kind": "studio",
        },
    )
    assert r2.status_code == 200
    c_bob = r2.json()

    # Assign clips to identities
    b1 = client.post(
        "/api/voices/assign",
        json={"clip_ids": [c_alice["id"]], "identity_id": alice["id"], "app": "strata-voice"},
    )
    assert b1.status_code == 200
    batch_id = b1.json()["batch"]

    b2 = client.post(
        "/api/voices/assign",
        json={"clip_ids": [c_bob["id"]], "identity_id": bob["id"], "app": "strata-voice"},
    )
    assert b2.status_code == 200

    # Read clip & identity voices
    assert client.get(f"/api/voices/clips/{c_alice['id']}").json()["identity_id"] == alice["id"]
    iv = client.get(f"/api/identities/{alice['id']}/voices").json()
    assert [c["id"] for c in iv["items"]] == [c_alice["id"]]
    assert len(client.get("/api/voices/clips", params={"app": "strata-voice"}).json()["items"]) == 2

    # Identify by audio path (runs speaker-embedding job)
    t2 = _worker(scheduler, 1)
    ident = client.post(
        "/api/voices/identify",
        json={"app": "strata-reels", "path": str(query_wav), "k": 5},
    )
    t2.join(timeout=5)
    assert ident.status_code == 200
    matches = ident.json()["matches"]
    assert matches[0]["identity_id"] == alice["id"]
    assert matches[0]["name"] == "Alice"
    assert matches[0]["similarity"] > 0.9

    # Search by clip_id
    srch = client.post(
        "/api/voices/search",
        json={"app": "strata-reels", "clip_id": c_alice["id"], "k": 5},
    )
    assert srch.status_code == 200
    assert [h["clip"]["id"] for h in srch.json()["hits"]] == [c_bob["id"]]

    # Imported clip with an unregistered model can still be searched and identified by embedding / clip_id
    r_ext = client.post(
        "/api/voices/clips",
        json={
            "app": "external",
            "ref": "ext:1",
            "path": str(bob_wav),
            "embedding": speaker_vec(3, seed=7),
            "model": "external-unserved-model",
        },
    )
    assert r_ext.status_code == 200
    c_ext = r_ext.json()
    client.post(
        "/api/voices/assign",
        json={"clip_ids": [c_ext["id"]], "identity_id": bob["id"], "app": "external"},
    )
    ext_ident = client.post(
        "/api/voices/identify",
        json={"app": "external", "embedding": speaker_vec(3, seed=8), "model": "external-unserved-model"},
    )
    assert ext_ident.status_code == 200
    assert ext_ident.json()["matches"][0]["identity_id"] == bob["id"]
    ext_search = client.post(
        "/api/voices/search",
        json={"app": "external", "clip_id": c_ext["id"], "model": "external-unserved-model"},
    )
    assert ext_search.status_code == 200

    # Undo Alice's batch -> Alice no longer has confirmed clips
    assert client.post(f"/api/voices/batches/{batch_id}/undo").status_code == 200
    assert client.get(f"/api/identities/{alice['id']}/voices").json()["items"] == []

    # Error handling
    assert client.get("/api/voices/clips/99999").status_code == 404
    assert client.post("/api/voices/identify", json={"app": "x"}).status_code == 400
    assert client.post("/api/voices/search", json={"app": "x"}).status_code == 400
    assert client.post("/api/voices/search", json={"app": "x", "embedding": speaker_vec(1)}).status_code == 200
    assert (
        client.post("/api/voices/assign", json={"app": "x", "clip_ids": [], "identity_id": alice["id"]}).status_code
        == 400
    )
    assert client.get(f"/api/identities/{alice['id']}/voices", params={"status": "bogus"}).status_code == 400
    assert (
        client.post(
            "/api/voices/clips", json={"app": "x", "ref": "badclip", "path": str(alice_wav), "clip": [5, 2]}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/voices/clips", json={"app": "x", "ref": "badclip3", "path": str(alice_wav), "clip": [1]}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/voices/clips", json={"app": "x", "ref": "missingfile", "path": "/no/such/file.flac"}
        ).status_code
        == 400
    )
    assert client.post("/api/voices/clips", json={"app": "x", "ref": "nopath"}).status_code == 400
