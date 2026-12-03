"""Unit + HTTP tests for the unified batch suggestion engine (`POST /api/faces/suggest`)."""

from __future__ import annotations

import datetime
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from stratamodels.faces.api import mount
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store

DIM = 512


def _unit_vec(idx: int, noise: float = 0.0, seed: int = 0) -> list[float]:
    v = np.zeros(DIM, dtype=np.float64)
    v[idx] = 1.0
    if noise:
        v = v + np.random.default_rng(seed).normal(0, noise, DIM)
    v /= np.linalg.norm(v)
    return [float(x) for x in v]


def _blend(a_idx: int, b_idx: int, w: float = 0.5) -> list[float]:
    v = np.zeros(DIM, dtype=np.float64)
    v[a_idx] = w
    v[b_idx] = 1.0 - w
    v /= np.linalg.norm(v)
    return [float(x) for x in v]


def _client() -> tuple[FaceStore, TestClient]:
    fs = FaceStore(memory_store().engine)
    app = FastAPI()
    sched = SimpleNamespace(
        registry=SimpleNamespace(
            resolve=lambda role, model, app_name: SimpleNamespace(key="buffalo_l", settings_hash="h1")
        )
    )
    mount(app, sched, store=fs)
    return fs, TestClient(app)


def test_suggest_from_confirmed_faces_respects_margin_rejection_and_age_bands():
    fs, client = _client()
    adam = fs.create_identity("Adam", fields={"birth_date": "1989-02-20", "birth_precision": "day"})
    jon = fs.create_identity("Jon", fields={"birth_date": "1983-10-01", "birth_precision": "day"})

    # Adam has 3 childhood confirmed faces (dir 0, 1995 -> age 6, band 6-12) and 3 adult confirmed faces (dir 1, 2020 -> age 31, band 20-39)
    ts_1995 = datetime.datetime(1995, 6, 1, tzinfo=datetime.UTC).timestamp()
    ts_2020 = datetime.datetime(2020, 6, 1, tzinfo=datetime.UTC).timestamp()
    adam_conf = []
    for i in range(3):
        im_c = fs.save_image(
            app="immich",
            ref=f"adam-child-{i}",
            faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(0, 0.02, seed=i)}],
            model="buffalo_l",
            taken_at=ts_1995,
        )
        adam_conf.append(im_c["faces"][0]["id"])
        im_a = fs.save_image(
            app="immich",
            ref=f"adam-adult-{i}",
            faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(1, 0.02, seed=10 + i)}],
            model="buffalo_l",
            taken_at=ts_2020,
        )
        adam_conf.append(im_a["faces"][0]["id"])
    fs.assign(adam_conf, adam["id"], app="strata-models", status="confirmed")

    # Jon has 2 confirmed faces (dir 2)
    im_jon = fs.save_image(
        app="immich",
        ref="jon-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(2)}],
        model="buffalo_l",
    )
    fs.assign([im_jon["faces"][0]["id"]], jon["id"], app="strata-models", status="confirmed")

    # One face rejected as "Not Adam" (near dir 0 mixed with dir 3)
    im_rej = fs.save_image(
        app="immich",
        ref="not-adam",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _blend(0, 3, 0.65)}],
        model="buffalo_l",
    )
    fs.assign([im_rej["faces"][0]["id"]], adam["id"], app="strata-models", status="rejected")

    # Undecided candidates:
    # 1. Clear childhood match for Adam (dir 0)
    cand_child = fs.save_image(
        app="immich",
        ref="u-child",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.9, "embedding": _unit_vec(0, 0.01, seed=99)}],
        model="buffalo_l",
    )["faces"][0]["id"]
    # 2. Clear adult match for Adam (dir 1) + second weaker face in SAME image (should only suggest closest one!)
    im_adult = fs.save_image(
        app="immich",
        ref="u-adult",
        faces=[
            {"bbox": [0, 0, 100, 100], "det_score": 0.9, "embedding": _unit_vec(1)},
            {"bbox": [200, 0, 300, 100], "det_score": 0.9, "embedding": _blend(1, 4, 0.70)},
        ],
        model="buffalo_l",
    )
    cand_adult = im_adult["faces"][0]["id"]
    # 3. Ambiguous face equidistant between Adam (dir 1) and Jon (dir 2) -> blocked by margin
    fs.save_image(
        app="immich",
        ref="u-ambig",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.9, "embedding": _blend(1, 2, 0.5)}],
        model="buffalo_l",
    )
    # 4. Face closer to rejected "not-adam" than to Adam -> blocked by rejection margin
    fs.save_image(
        app="immich",
        ref="u-near-rej",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.9, "embedding": _blend(0, 3, 0.66)}],
        model="buffalo_l",
    )
    # 5. Clear match for Jon (dir 2)
    cand_jon = fs.save_image(
        app="immich",
        ref="u-jon",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.9, "embedding": _unit_vec(2, 0.01, seed=77)}],
        model="buffalo_l",
    )["faces"][0]["id"]

    # Dry run for Adam only
    dry = client.post("/api/faces/suggest", json={"identity_id": adam["id"], "dry_run": True})
    assert dry.status_code == 200
    assert dry.json()["suggested"] == 2
    assert dry.json()["batch"] is None

    # Live run for Adam only -> suggests both childhood & adult matches, ignores Jon's face
    live_adam = client.post("/api/faces/suggest", json={"identity_id": adam["id"]})
    assert live_adam.status_code == 200
    body = live_adam.json()
    assert body["embed_suggested"] == 2
    assert body["batch"] is not None
    adam_sugs = {f["id"] for f in fs.faces_of(adam["id"], status="suggested")}
    assert adam_sugs == {cand_child, cand_adult}
    assert fs.faces_of(jon["id"], status="suggested") == []

    # Full run for everyone -> picks up Jon's face, does not duplicate Adam's
    live_all = client.post("/api/faces/suggest", json={})
    assert live_all.status_code == 200
    assert live_all.json()["embed_suggested"] == 1
    assert {f["id"] for f in fs.faces_of(jon["id"], status="suggested")} == {cand_jon}

    # Undo Adam's batch restores them to undecided
    u = client.post(f"/api/faces/batches/{body['batch']}/undo")
    assert u.status_code == 200
    assert fs.faces_of(adam["id"], status="suggested") == []


def test_suggest_missing_identity_and_unconfirmed_person():
    fs, client = _client()
    r404 = client.post("/api/faces/suggest", json={"identity_id": 9999})
    assert r404.status_code == 404

    nobody = fs.create_identity("Nobody")
    r_empty = client.post("/api/faces/suggest", json={"identity_id": nobody["id"]})
    assert r_empty.status_code == 200
    assert r_empty.json()["suggested"] == 0


def test_suggest_honors_opt_in_sharing_and_hint_dry_run_dedup():
    fs, client = _client()
    # Mark 'private' tag as opt-in with share_named=False
    fs.set_tag("private", opt_in=True, share_named=False)
    secret = fs.create_identity("Secret")
    priv_img = fs.save_image(
        app="immich",
        ref="priv-1",
        tags=["private"],
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(5)}],
        model="buffalo_l",
    )
    fs.assign([priv_img["faces"][0]["id"]], secret["id"], app="strata-models", status="confirmed")

    # Public undecided face with the exact same embedding must NOT be suggested while share_named=False
    pub_img = fs.save_image(
        app="immich",
        ref="pub-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(5)}],
        model="buffalo_l",
    )
    r_hidden = client.post("/api/faces/suggest", json={"identity_id": secret["id"]})
    assert r_hidden.status_code == 200
    assert r_hidden.json()["suggested"] == 0

    # Enabling share_named=True allows the confirmed exemplar to match public faces,
    # while a rejected face inside the unrequested opt-in tag must NOT veto public suggestions.
    fs.set_tag("private", opt_in=True, share_named=True)
    priv_rej = fs.save_image(
        app="immich",
        ref="priv-rej-1",
        tags=["private"],
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(5)}],
        model="buffalo_l",
    )
    fs.assign([priv_rej["faces"][0]["id"]], secret["id"], app="strata-models", status="rejected")
    r_shared = client.post("/api/faces/suggest", json={"identity_id": secret["id"]})
    assert r_shared.status_code == 200
    assert r_shared.json()["suggested"] == 1
    assert {f["id"] for f in fs.faces_of(secret["id"], status="suggested")} == {pub_img["faces"][0]["id"]}

    # Hint + embedding all-person dry run does not double-count, and live run returns all batches
    other = fs.create_identity("Other")
    h_imgs = []
    for i in range(11):
        im = fs.save_image(
            app="gphotos",
            ref=f"gp-{i}",
            faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(6)}],
            model="buffalo_l",
        )
        h_imgs.append(im)
    fs.assign([h_imgs[0]["faces"][0]["id"]], other["id"], app="strata-models", status="confirmed")
    fs.set_app_fields(other["id"], "gphotos", {}, app_ref="gp-other")
    fs.add_hints(
        "gphotos",
        [{"image_id": im["id"], "app_ref": "gp-other", "name": "Other"} for im in h_imgs[1:]],
    )
    dry = client.post("/api/faces/suggest", json={"dry_run": True})
    assert dry.status_code == 200
    # 10 undecided gp images counted once (by hints), NOT 20 (hints + embed)
    assert dry.json()["suggested"] == 10
    assert dry.json()["embed_suggested"] == 0

    # Shared max_per_person cap applies across hint + embedding phases
    capped = client.post("/api/faces/suggest", json={"dry_run": True, "max_per_person": 1})
    assert capped.status_code == 200
    assert capped.json()["suggested"] == 1
    assert capped.json()["embed_suggested"] == 0

    live = client.post("/api/faces/suggest", json={"dry_run": False})
    assert live.status_code == 200
    assert live.json()["suggested"] == 10
    assert len(live.json()["batches"]) >= 1
    assert live.json()["batch"] == live.json()["batches"][0]


def test_suggest_caps_per_person_skips_ignored_and_revalidates_occupied_image():
    fs, client = _client()
    alice = fs.create_identity("Alice")
    bob = fs.create_identity("Bob")

    # Confirmed faces for Alice (dir 7) and Bob (dir 8)
    a_conf = fs.save_image(
        app="immich",
        ref="alice-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(7)}],
        model="buffalo_l",
    )["faces"][0]["id"]
    b_conf = fs.save_image(
        app="immich",
        ref="bob-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(8)}],
        model="buffalo_l",
    )["faces"][0]["id"]
    fs.assign([a_conf], alice["id"], app="strata-models", status="confirmed")
    fs.assign([b_conf], bob["id"], app="strata-models", status="confirmed")

    # An ignored face (identity_id is None) should be skipped cleanly
    ign = fs.save_image(
        app="immich",
        ref="ignored-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(7)}],
        model="buffalo_l",
    )["faces"][0]["id"]
    fs.assign([ign], None, app="strata-models", status="rejected")

    # Image with Bob already confirmed alongside an undecided Alice face
    shared_im = fs.save_image(
        app="immich",
        ref="shared-1",
        faces=[
            {"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(8)},
            {"bbox": [200, 0, 300, 100], "det_score": 0.95, "embedding": _unit_vec(7, 0.01, seed=1)},
        ],
        model="buffalo_l",
    )
    fs.assign([shared_im["faces"][0]["id"]], bob["id"], app="strata-models", status="confirmed")

    # Second undecided Alice face so max_per_person=1 hits the per-person cap
    extra_im = fs.save_image(
        app="immich",
        ref="alice-extra",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(7, 0.02, seed=2)}],
        model="buffalo_l",
    )
    assert extra_im["faces"][0]["id"] > 0

    res = client.post("/api/faces/suggest", json={"identity_id": alice["id"], "max_per_person": 1})
    assert res.status_code == 200
    assert res.json()["embed_suggested"] == 1
    assert len(fs.faces_of(alice["id"], status="suggested")) == 1

    # Review endpoint also returns the remaining matching face for Alice
    rev = client.get(f"/api/identities/{alice['id']}/review", params={"limit": 10})
    assert rev.status_code == 200
    assert len(rev.json()["items"]) >= 1


def test_suggest_vetoes_conflicting_hints_and_undoes_hints_plus_embed_in_one_batch():
    fs, client = _client()
    alice = fs.create_identity("Alice")
    bob = fs.create_identity("Bob")
    fs.set_app_fields(alice["id"], "gphotos", {}, app_ref="gp-alice")

    # Confirmed faces for Alice (dir 10) and Bob (dir 11)
    a_im = fs.save_image(
        app="immich",
        ref="a-conf",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(10)}],
        model="buffalo_l",
    )
    b_im = fs.save_image(
        app="immich",
        ref="b-conf",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(11)}],
        model="buffalo_l",
    )
    fs.assign([a_im["faces"][0]["id"]], alice["id"], app="strata-models", status="confirmed")
    fs.assign([b_im["faces"][0]["id"]], bob["id"], app="strata-models", status="confirmed")

    # One rejected face for Alice (near dir 10 blended with dir 12)
    rej_im = fs.save_image(
        app="immich",
        ref="a-rej",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _blend(10, 12, 0.65)}],
        model="buffalo_l",
    )
    fs.assign([rej_im["faces"][0]["id"]], alice["id"], app="strata-models", status="rejected")

    # 10 hinted images for Alice (qualifying hint set): 9 clean Alice faces + 1 mislabeled Bob face
    hints = []
    for i in range(9):
        im = fs.save_image(
            app="gphotos",
            ref=f"gp-a-{i}",
            faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(10, 0.01, seed=i)}],
            model="buffalo_l",
        )
        hints.append({"image_id": im["id"], "app_ref": "gp-alice", "name": "Alice"})
    # Mislabeled face close enough to Alice (d≈0.32 < 0.45) to pass hint-only planning,
    # but closer to confirmed Bob (d≈0.27) so shared cross-person matching must veto it
    bad_hint_im = fs.save_image(
        app="gphotos",
        ref="gp-a-bad",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _blend(10, 11, 0.48)}],
        model="buffalo_l",
    )
    hints.append({"image_id": bad_hint_im["id"], "app_ref": "gp-alice", "name": "Alice"})
    fs.add_hints("gphotos", hints)
    hint_only = fs.propose("gphotos", "buffalo_l", dry_run=True, max_distance=0.45, margin=0.05)
    assert bad_hint_im["faces"][0]["id"] in hint_only["planned_face_ids"]

    # Also add an unhinted Bob face so BOTH hints (Alice) and embeddings (Bob) run in one refresh
    bob_u = fs.save_image(
        app="immich",
        ref="b-unhinted",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(11, 0.01, seed=55)}],
        model="buffalo_l",
    )
    assert bob_u["faces"][0]["id"] > 0

    res = client.post("/api/faces/suggest", json={"dry_run": False})
    assert res.status_code == 200
    body = res.json()
    assert body["hint_suggested"] >= 9
    assert body["embed_suggested"] >= 1
    assert len(body["batches"]) == 1
    assert body["batch"] == body["batches"][0]
    # Mislabeled Bob face must NOT be suggested for Alice
    alice_sug_ids = {f["id"] for f in fs.faces_of(alice["id"], status="suggested")}
    assert bad_hint_im["faces"][0]["id"] not in alice_sug_ids

    # One undo removes BOTH hint and embedding suggestions from the run
    u = client.post(f"/api/faces/batches/{body['batch']}/undo")
    assert u.status_code == 200
    assert fs.faces_of(alice["id"], status="suggested") == []
    assert fs.faces_of(bob["id"], status="suggested") == []


def test_suggest_hint_only_without_confirmed_centroids():
    fs, client = _client()
    hints = []
    for i in range(10):
        im = fs.save_image(
            app="gphotos",
            ref=f"gp-only-{i}",
            faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(14, 0.01, seed=i)}],
            model="buffalo_l",
        )
        hints.append({"image_id": im["id"], "app_ref": "gp-carol", "name": "Carol"})
    fs.add_hints("gphotos", hints)

    res = client.post("/api/faces/suggest", json={"dry_run": False})
    assert res.status_code == 200
    body = res.json()
    assert body["hint_suggested"] == 10
    assert body["embed_suggested"] == 0
    assert body["batch"] is not None
    assert len(body["batches"]) == 1


def test_assign_and_merge_trigger_debounced_background_suggest(monkeypatch):
    import stratamodels.faces.api as faces_api

    timers: list[object] = []

    class ImmediateTimer:
        def __init__(self, _delay, fn):
            self.fn = fn
            self.daemon = False
            self.cancelled = False
            timers.append(self)

        def cancel(self):
            self.cancelled = True

        def start(self):
            pass

    monkeypatch.setattr(faces_api.threading, "Timer", ImmediateTimer)
    monkeypatch.setenv("STRATA_FACES_AUTO_SUGGEST", "1")
    fs, client = _client()
    p1 = fs.create_identity("One")
    p2 = fs.create_identity("Two")
    im1 = fs.save_image(
        app="immich",
        ref="bg-1",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(15)}],
        model="buffalo_l",
    )
    im2 = fs.save_image(
        app="immich",
        ref="bg-2",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(15, 0.01, seed=1)}],
        model="buffalo_l",
    )
    r_assign = client.post(
        "/api/faces/assign",
        json={"face_ids": [im1["faces"][0]["id"]], "identity_id": p1["id"], "app": "strata-models"},
    )
    assert r_assign.status_code == 200
    assert len(timers) >= 1
    timers[-1].fn()
    assert {f["id"] for f in fs.faces_of(p1["id"], status="suggested")} == {im2["faces"][0]["id"]}

    r_merge = client.post(f"/api/identities/{p2['id']}/merge", json={"into": p1["id"], "app": "strata-models"})
    assert r_merge.status_code == 200
    timers[-1].fn()

    # Rapid second assign cancels the pending debounce timer; invalid status returns 400
    r_again = client.post(
        "/api/faces/assign",
        json={"face_ids": [im2["faces"][0]["id"]], "identity_id": p1["id"], "app": "strata-models"},
    )
    assert r_again.status_code == 200
    r_again2 = client.post(
        "/api/faces/assign",
        json={"face_ids": [im2["faces"][0]["id"]], "identity_id": p1["id"], "app": "strata-models"},
    )
    assert r_again2.status_code == 200
    assert getattr(timers[-2], "cancelled", False) is True
    assert (
        client.post(
            "/api/faces/assign",
            json={
                "face_ids": [im1["faces"][0]["id"]],
                "identity_id": p1["id"],
                "app": "strata-models",
                "status": "bogus",
            },
        ).status_code
        == 400
    )
    assert (
        client.post(f"/api/identities/{p1['id']}/merge", json={"into": p1["id"], "app": "strata-models"}).status_code
        == 400
    )

    # Background refresh exception is logged without crashing the timer thread
    monkeypatch.setattr(fs, "refresh_suggestions", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    timers[-1].fn()


def test_faces_api_validation_errors(monkeypatch):
    fs, client = _client()
    p1 = fs.create_identity("ValPerson")
    # Invalid identity / tag / not-same / undo / hints / propose / suggest / assign(None) paths
    assert client.post("/api/identities", json={"name": "Bad", "fields": {"birth_source": "nope"}}).status_code == 400
    assert client.post("/api/identities/not-same", json={"a": p1["id"], "b": p1["id"]}).status_code == 400
    assert client.patch(f"/api/identities/{p1['id']}", json={"fields": {"birth_source": "nope"}}).status_code == 400
    assert client.post("/api/faces/batches/99999/undo").status_code == 404
    assert client.post("/api/faces/hints", json={"app": "", "hints": []}).status_code == 400
    assert client.put("/api/faces/tags/   ", json={"opt_in": True}).status_code == 400

    # Force ValueError on propose and suggest routes
    monkeypatch.setattr(fs, "propose", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad propose")))
    assert client.post("/api/faces/propose", json={"app": "gphotos"}).status_code == 400
    monkeypatch.setattr(fs, "refresh_suggestions", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad suggest")))
    assert client.post("/api/faces/suggest", json={}).status_code == 400

    # schedule_suggest early return when identity_id is None
    im = fs.save_image(
        app="immich",
        ref="ign-bg",
        faces=[{"bbox": [0, 0, 100, 100], "det_score": 0.95, "embedding": _unit_vec(16)}],
        model="buffalo_l",
    )
    assert (
        client.post(
            "/api/faces/assign",
            json={
                "face_ids": [im["faces"][0]["id"]],
                "identity_id": None,
                "app": "strata-models",
                "status": "rejected",
            },
        ).status_code
        == 200
    )
