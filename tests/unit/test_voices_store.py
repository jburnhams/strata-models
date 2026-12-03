"""Unit tests for the shared voice store (`stratamodels.voices.store`) on the real migrated SQLite schema."""

from __future__ import annotations

import numpy as np
import pytest

from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store
from stratamodels.voices.store import EMBEDDING_DIM, NotFound, VoiceStore


def speaker_vec(k: int, noise: float = 0.0, seed: int = 0) -> list[float]:
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[k] = 1.0
    if noise:
        v = v + np.random.default_rng(seed).normal(0, noise, EMBEDDING_DIM).astype(np.float32)
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture
def stores(clock):
    st = memory_store(clock)
    return VoiceStore(st.engine), FaceStore(st.engine, clock=clock)


def test_upsert_list_and_find_clips(stores):
    vs, _ = stores
    c1 = vs.upsert_clip(
        app="strata-voice",
        ref="take:1",
        path="/audio/take1.flac",
        clip_start=0.0,
        clip_end=4.2,
        duration_s=4.2,
        source_kind="studio",
        metadata={"session": "s1"},
        embedding=speaker_vec(1),
        model="titanet-large",
        settings_hash="h1",
    )
    assert c1["app"] == "strata-voice"
    assert c1["ref"] == "take:1"
    assert c1["source_kind"] == "studio"
    assert c1["identity_id"] is None
    assert c1["model"] == "titanet-large"

    found = vs.find_clip("strata-voice", "take:1", model="titanet-large")
    assert found is not None
    assert found[0]["id"] == c1["id"]
    assert found[1] is True

    found_other = vs.find_clip("strata-voice", "take:1", model="ecapa-voxceleb")
    assert found_other is not None
    assert found_other[1] is False

    # Updating the same (app, ref) updates metadata and embedding in place
    c1_up = vs.upsert_clip(
        app="strata-voice",
        ref="take:1",
        path="/audio/take1_v2.flac",
        duration_s=4.5,
        embedding=speaker_vec(1, 0.01, seed=2),
        model="titanet-large",
    )
    assert c1_up["id"] == c1["id"]
    assert c1_up["path"] == "/audio/take1_v2.flac"
    assert c1_up["duration_s"] == 4.5

    assert vs.get_clip(c1["id"])["id"] == c1["id"]
    assert len(vs.get_embedding(c1["id"], "titanet-large")) == EMBEDDING_DIM
    assert len(vs.list_clips(app="strata-voice")["items"]) == 1
    assert len(vs.list_clips(source_kind="studio")["items"]) == 1
    assert len(vs.list_clips(source_kind="diarized")["items"]) == 0

    with pytest.raises(NotFound):
        vs.get_clip(9999)
    with pytest.raises(NotFound):
        vs.get_embedding(c1["id"], "missing-model")
    with pytest.raises(ValueError, match="dimensions"):
        vs.upsert_clip(app="a", ref="bad", path="/x", embedding=[1.0, 2.0], model="titanet-large")
    with pytest.raises(ValueError, match="non-zero"):
        vs.upsert_clip(app="a", ref="zero", path="/x", embedding=[0.0] * EMBEDDING_DIM, model="titanet-large")


def test_assign_undo_merge_search_and_identify(stores):
    vs, fs = stores
    alice = fs.create_identity(name="Alice")
    bob = fs.create_identity(name="Bob")
    alice_dup = fs.create_identity(name="Alice Dup")

    c_a1 = vs.upsert_clip(
        app="strata-voice", ref="a1", path="/a1.flac", embedding=speaker_vec(1, 0.01, seed=1), model="titanet-large"
    )
    c_a2 = vs.upsert_clip(
        app="strata-reels", ref="a2", path="/a2.flac", embedding=speaker_vec(1, 0.01, seed=2), model="titanet-large"
    )
    c_b1 = vs.upsert_clip(
        app="strata-voice", ref="b1", path="/b1.flac", embedding=speaker_vec(2, 0.01, seed=3), model="titanet-large"
    )
    c_un = vs.upsert_clip(
        app="strata-reels", ref="u1", path="/u1.flac", embedding=speaker_vec(1, 0.02, seed=4), model="titanet-large"
    )

    b1 = vs.assign(clip_ids=[c_a1["id"]], identity_id=alice["id"], app="strata-voice")
    b2 = vs.assign(clip_ids=[c_a2["id"]], identity_id=alice_dup["id"], app="strata-reels")
    vs.assign(clip_ids=[c_b1["id"]], identity_id=bob["id"], app="strata-voice")

    # Merge alice_dup into alice -> c_a2 resolves to alice and contributes to alice's centroid
    fs.merge(alice_dup["id"], alice["id"], app="strata-reels")

    iv = vs.identity_voices(alice["id"])
    assert iv["identity_id"] == alice["id"]
    assert {c["id"] for c in iv["items"]} == {c_a1["id"], c_a2["id"]}
    assert len(vs.list_clips(identity_id=alice["id"])["items"]) == 2

    # Identify ranks Alice above Bob for speaker 1
    matches = vs.identify(vector=speaker_vec(1, 0.01, seed=9), model="titanet-large", k=5)
    assert len(matches) == 2
    assert matches[0]["identity_id"] == alice["id"]
    assert matches[0]["name"] == "Alice"
    assert matches[0]["clips"] == 2
    assert matches[0]["similarity"] > 0.95
    assert matches[1]["identity_id"] == bob["id"]
    assert matches[1]["similarity"] < 0.3

    # min_similarity filters out Bob
    filtered = vs.identify(vector=speaker_vec(1), model="titanet-large", min_similarity=0.5)
    assert [m["identity_id"] for m in filtered] == [alice["id"]]

    # Search with named=True / named=False
    named_hits = vs.search(vector=speaker_vec(1), model="titanet-large", k=5, named=True)
    assert all(h["clip"]["status"] == "confirmed" for h in named_hits)
    assert named_hits[0]["clip"]["identity_id"] == alice["id"]

    unnamed_hits = vs.search(vector=speaker_vec(1), model="titanet-large", k=5, named=False)
    assert [h["clip"]["id"] for h in unnamed_hits] == [c_un["id"]]

    # Undo b1 and b2 -> Alice has no confirmed clips left
    vs.undo(b1)
    vs.undo(b2)
    assert vs.identity_voices(alice["id"])["items"] == []
    assert vs.get_clip(c_a1["id"])["identity_id"] is None

    with pytest.raises(NotFound):
        vs.undo(99999)
    with pytest.raises(ValueError, match="invalid status"):
        vs.assign(clip_ids=[c_a1["id"]], identity_id=alice["id"], app="x", status="bogus")
    with pytest.raises(ValueError, match="requires identity_id"):
        vs.assign(clip_ids=[c_a1["id"]], identity_id=None, app="x", status="confirmed")
    with pytest.raises(ValueError, match="clip_ids must not be empty"):
        vs.assign(clip_ids=[], identity_id=alice["id"], app="x")
    with pytest.raises(NotFound):
        vs.assign(clip_ids=[99999], identity_id=alice["id"], app="x")
    with pytest.raises(NotFound):
        vs.identity_voices(99999)
    with pytest.raises(ValueError, match="invalid status"):
        vs.identity_voices(alice["id"], status="bogus")

    # Empty search / identify when no embeddings for model or no confirmed clips
    assert vs.search(vector=speaker_vec(1), model="other-model") == []
    assert vs.identify(vector=speaker_vec(1), model="other-model") == []
    assert vs.search(vector=speaker_vec(1), model="titanet-large", max_distance=0.0) == []

    # List pagination with ref, before, and updating clip fields
    c_a1_meta = vs.upsert_clip(
        app="strata-voice",
        ref="a1",
        path="/a1_new.flac",
        clip_start=1.0,
        clip_end=4.0,
        taken_at=12345.0,
        source_kind="separated",
        metadata={"k": "v"},
    )
    assert c_a1_meta["clip_start"] == 1.0
    assert len(vs.list_clips(app="strata-voice", ref="a1")["items"]) == 1
    page1 = vs.list_clips(limit=2)
    assert len(page1["items"]) == 2
    assert page1["next"] is not None
    page2 = vs.list_clips(limit=2, before=page1["next"])
    assert len(page2["items"]) == 2
    with pytest.raises(ValueError, match="model is required"):
        vs.upsert_clip(app="a", ref="nomodel", path="/x", embedding=speaker_vec(1))
