"""The face store's HTTP API (stratamodels.faces.api) over the fake scheduler: indexing a real picture through a `faces` job (the fake model
answers made-up faces), the kept medium copy and crops cut from it, search by face, embedding or picture, clustering, people, decisions and
their undo, merges, tags and the error codes. The store itself has its own tests (test_faces_store.py)."""

import io
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stratamodels import gpu
from stratamodels.registry import Registry
from stratamodels.runtimes import fake
from stratamodels.server.app import create_app

DIM = 512


def person(k, noise=0.01, seed=0):
    v = np.zeros(DIM)
    v[k] = 1.0
    v = v + np.random.default_rng(seed).normal(0, noise, DIM)
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture
def registry():
    """The shared fake registry plus a `faces` role on the fake runtime."""
    return Registry.from_dict(
        dict(
            roles=dict(
                echo=dict(model="small"), faces=dict(model="fakeface"), **{"image-embed": dict(model="fakeclip")}
            ),
            models=dict(
                small=dict(runtime="fake", roles=["echo"], vram_gb=2),
                fakeface=dict(runtime="fake", roles=["faces"], vram_gb=1),
                fakeclip=dict(runtime="fake", roles=["image-embed"], vram_gb=1),
            ),
        )
    )


@pytest.fixture
def client(scheduler, monkeypatch):
    """The fake model answers a faces job with two faces: person 1 on the left, person 2 on the right (the seed is the picture's name length,
    so pictures differ a little)."""
    real = fake.run

    def run(handle, params):
        if (
            "paths" in params
        ):  # image-embed: a picture turned r quarter turns carries the mark of turn (r + 3) % 4, so one turn brings it upright
            return dict(
                images=[
                    [1.0 if i == (int(p.rsplit("_", 1)[1][0]) + 3) % 4 else 0.0 for i in range(512)]
                    for p in params["paths"]
                ]
            )
        if "embedding" not in (params.get("fields") or []):
            return real(handle, params)
        if "nobody" in params["path"]:
            return dict(faces=[], width=200, height=100)
        n = len(params["path"])
        return dict(
            width=200,
            height=100,
            faces=[
                dict(bbox=[10, 10, 60, 70], det_score=0.9, kps=[[30, 30]], pose=[0, 0, 0], embedding=person(1, seed=n)),
                dict(
                    bbox=[120, 20, 180, 90], det_score=0.8, kps=[[150, 40]], pose=[0, 0, 0], embedding=person(2, seed=n)
                ),
            ],
        )

    monkeypatch.setattr(fake, "run", run)
    h = gpu.History(scheduler.probe, every_s=5)
    return TestClient(create_app(scheduler, h))


def worker(scheduler, n=1):
    """Step the scheduler on a thread until `n` jobs ran, so a request that waits for its job sees it finish (as in test_server.py)."""

    def go():
        end, done = time.monotonic() + 30, 0
        while done < n and time.monotonic() < end:
            time.sleep(0.02)
            if scheduler.step() is not None:
                done += 1

    t = threading.Thread(target=go)
    t.start()
    return t


def picture(tmp_path, name="p.jpg", w=200, h=100):
    p = tmp_path / name
    Image.new("RGB", (w, h), (120, 80, 40)).save(p)
    return str(p)


def size_of(r):
    return Image.open(io.BytesIO(r.content)).size


def index(client, scheduler, path, ref, app="bright-horizons", **kw):
    t = worker(scheduler)
    r = client.post("/api/faces/images", json=dict(app=app, ref=ref, path=path, **kw))
    t.join()
    assert r.status_code == 200, r.text
    return r.json()


def test_index_a_picture_keep_its_copy_and_cut_crops(client, scheduler, tmp_path):
    p = picture(tmp_path)
    img = index(client, scheduler, p, "r1", tags=["nursery"])
    assert (img["model"], img["width"], len(img["faces"]), img["tags"]) == (
        "fakeface",
        200,
        2,
        ["bright-horizons", "nursery"],
    )
    assert img["medium"].endswith(".webp")
    again = client.post(
        "/api/faces/images", json=dict(app="bright-horizons", ref="r1", path=p)
    ).json()  # no job: nothing steps the scheduler
    assert again["id"] == img["id"]
    assert client.get(f"/api/faces/images/{img['id']}").json()["faces"][1]["box"] == [120.0, 20.0, 180.0, 90.0]
    assert (
        client.get("/api/faces/images", params=dict(app="bright-horizons", ref="r1")).json()["items"][0]["id"]
        == img["id"]
    )
    assert [i["id"] for i in client.get("/api/faces/images", params=dict(include="nursery")).json()["items"]] == [
        img["id"]
    ]
    r = client.get(f"/api/faces/images/{img['id']}/picture")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    f1 = img["faces"][0]["id"]
    assert client.get(f"/api/faces/{f1}").json()["id"] == f1
    crop = client.get(f"/api/faces/{f1}/crop", params=dict(px=64))
    assert crop.status_code == 200 and max(size_of(crop)) == 64  # square, less what falls off the picture's edge
    os.remove(p)  # the original went away: the crop comes from the kept copy instead
    crop = client.get(f"/api/faces/{img['faces'][1]['id']}/crop", params=dict(px=48, pad=9))
    assert crop.status_code == 200 and max(size_of(crop)) == 48


def test_faces_made_elsewhere_and_bad_requests(client, tmp_path):
    made = dict(bbox=[1, 2, 30, 40], det_score=0.7, embedding=person(3))
    r = client.post(
        "/api/faces/images",
        json=dict(app="strata-360", ref="x", faces=[made], model="buffalo_l", path=str(tmp_path / "gone.jpg")),
    )
    assert r.status_code == 200 and r.json()["faces"][0]["found_by"] == "import" and r.json()["medium"] is None
    big = client.post(
        "/api/faces/images",
        json=dict(
            app="strata-360", ref="big", faces=[made], model="buffalo_l", path=picture(tmp_path, "big.jpg", 2400, 1200)
        ),
    ).json()
    assert (big["width"], big["height"]) == (2400, 1200) and big[
        "medium"
    ]  # the original's size, so a crop from the 1600 px copy scales its box
    given = client.post(
        "/api/faces/images",
        json=dict(app="strata-360", ref="w", faces=[made], model="buffalo_l", width=640, height=480),
    ).json()
    assert (given["width"], given["height"]) == (640, 480)
    assert client.get(f"/api/faces/images/{r.json()['id']}/picture").status_code == 404
    assert (
        client.get(f"/api/faces/{r.json()['faces'][0]['id']}/crop").status_code == 404
    )  # neither the picture nor a copy
    assert client.post("/api/faces/images", json=dict(app="a", ref="y", faces=[made])).status_code == 400  # no model
    assert (
        client.post("/api/faces/images", json=dict(app="a", ref="y", path=str(tmp_path / "none.jpg"))).status_code
        == 400
    )
    assert client.get("/api/faces/images/999").status_code == 404
    assert client.get("/api/faces/999").status_code == 404
    assert client.post("/api/faces/search", json=dict(app="a")).status_code == 400
    assert client.post("/api/faces/search", json=dict(app="a", path=str(tmp_path / "none.jpg"))).status_code == 400


def test_a_failed_job_is_a_422(client, scheduler, tmp_path, monkeypatch):
    def broken(handle, params):
        raise fake.RunError("cannot read that picture")

    monkeypatch.setattr(fake, "run", broken)
    t = worker(scheduler)
    r = client.post("/api/faces/images", json=dict(app="a", ref="r", path=picture(tmp_path)))
    t.join()
    assert r.status_code == 422 and "cannot read" in r.json()["detail"]


def test_search_cluster_people_decisions_and_merges(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, "p" * i + ".jpg"), f"r{i}") for i in range(1, 4)]
    lefts = [i["faces"][0]["id"] for i in imgs]
    hits = client.post("/api/faces/search", json=dict(app="a", face_id=lefts[0], k=5)).json()
    assert hits["model"] == "fakeface" and {h["face"]["id"] for h in hits["hits"][:2]} == set(lefts[1:])
    by_vec = client.post("/api/faces/search", json=dict(app="a", embedding=person(2), k=3)).json()["hits"]
    assert {h["face"]["id"] for h in by_vec} == {i["faces"][1]["id"] for i in imgs}
    t = worker(scheduler)
    by_pic = client.post("/api/faces/search", json=dict(app="a", path=picture(tmp_path, "q.jpg"), k=1)).json()["hits"]
    t.join()
    assert by_pic[0]["face"]["id"] in {
        i["faces"][1]["id"] for i in imgs
    }  # the biggest face in the picture is person 2's
    t = worker(scheduler)
    r = client.post("/api/faces/search", json=dict(app="a", path=picture(tmp_path, "nobody.jpg")))
    t.join()
    assert r.status_code == 400 and "no face" in r.json()["detail"]

    groups = client.post("/api/faces/cluster", json=dict(app="a")).json()["clusters"]
    assert sorted(g["size"] for g in groups) == [3, 3]

    ada = client.post(
        "/api/identities", json=dict(name="Ada", app="bright-horizons", app_ref="c1", app_fields=dict(room="Robins"))
    )
    assert ada.status_code == 201
    a = ada.json()["id"]
    assert client.get(f"/api/identities/{a}", params=dict(app="bright-horizons")).json()["fields"]["room"] == "Robins"
    assert client.put(f"/api/identities/{a}/apps/strata-360", json=dict(fields=dict(wearer=True))).status_code == 200
    assert client.patch(f"/api/identities/{a}", json=dict(fields=dict(born="2020"))).json()["fields"]["born"] == "2020"
    assert [i["id"] for i in client.get("/api/identities", params=dict(q="ad")).json()["items"]] == [a]
    batch = client.post("/api/faces/assign", json=dict(face_ids=lefts, identity_id=a, app="bright-horizons")).json()[
        "batch"
    ]
    assert len(client.get(f"/api/identities/{a}/faces").json()["items"]) == 3
    assert (
        client.post("/api/faces/assign", json=dict(face_ids=lefts, identity_id=a, app="x", status="maybe")).status_code
        == 400
    )
    client.post(f"/api/faces/batches/{batch}/undo")
    assert client.get(f"/api/identities/{a}/faces").json()["items"] == []
    client.post("/api/faces/assign", json=dict(face_ids=lefts, identity_id=a, app="bright-horizons"))

    b = client.post("/api/identities", json=dict(name="Ada L")).json()["id"]
    client.post(
        "/api/faces/assign", json=dict(face_ids=[imgs[0]["faces"][0]["id"]], identity_id=b, app="strata-stills")
    )
    client.post("/api/faces/assign", json=dict(face_ids=lefts[1:], identity_id=a, app="bright-horizons"))
    sugg = client.get("/api/identities/merge-suggestions").json()
    assert sugg["model"] == "fakeface"
    assert client.post("/api/identities/not-same", json=dict(a=a, b=a)).status_code == 400
    m = client.post(f"/api/identities/{b}/merge", json=dict(into=a, app="strata-models"))
    assert m.status_code == 200 and m.json()["merged"] == [b]
    assert client.post(f"/api/identities/{b}/merge", json=dict(into=a, app="strata-models")).status_code == 400
    assert client.post(f"/api/identities/{b}/unmerge").status_code == 200
    assert client.post("/api/identities/not-same", json=dict(a=a, b=b)).status_code == 200
    assert client.get("/api/identities/merge-suggestions").json()["items"] == []
    assert client.get("/api/identities/999").status_code == 404


def test_tags(client):
    assert client.put("/api/faces/tags/nursery", json=dict(opt_in=True, note="children")).json()["opt_in"] is True
    assert [t["tag"] for t in client.get("/api/faces/tags").json()["items"]] == ["nursery"]
    shared = client.put("/api/faces/tags/nursery", json=dict(opt_in=True, share_named=True)).json()
    assert (shared["opt_in"], shared["share_named"]) == (True, True)
    assert client.get("/api/faces/tags").json()["items"][0]["share_named"] is True
    assert client.put("/api/faces/tags/%20", json=dict(opt_in=True)).status_code == 400


def test_any_picture_format_and_a_photo_taken_on_its_side(client, tmp_path):
    """A HEIC (an iPhone's) and a camera raw file get a kept copy and crops; a JPEG stored on its side reports its upright size, the
    pixels its faces' boxes are in."""
    from strata_python.testing import tiny_dng, tiny_picture

    made = dict(bbox=[10, 10, 40, 40], det_score=0.9, embedding=person(4))
    heic = tiny_picture(
        tmp_path / "phone.heic", (300, 200), (90, 60, 30)
    )  # in a child: x265 lowers the encoding process's priority (macOS)
    raw = tiny_dng(tmp_path / "camera.dng", (120, 80))
    turned = tmp_path / "turned.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (300, 200)).save(turned, exif=exif.tobytes())
    for ref, path, size in (("h", str(heic), (300, 200)), ("r", raw, (120, 80)), ("t", str(turned), (200, 300))):
        img = client.post(
            "/api/faces/images", json=dict(app="strata-stills", ref=ref, path=path, faces=[made], model="buffalo_l")
        ).json()
        assert (img["width"], img["height"]) == size
        assert img["medium"].endswith(".webp")
        crop = client.get(f"/api/faces/{img['faces'][0]['id']}/crop", params=dict(px=32))
        assert crop.status_code == 200
        assert max(size_of(crop)) == 32


def test_hints_and_propose_over_http(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, f"s{i}.jpg"), f"s{i}") for i in range(10)]
    hints = [dict(image_id=i["id"], app_ref="ann", name="Ann", face_id=i["faces"][0]["id"]) for i in imgs]
    r = client.post("/api/faces/hints", json=dict(app="takeout", hints=hints, note="names"))
    assert r.status_code == 201 and r.json()["added"] == 10
    assert len(client.get("/api/faces/hints", params=dict(app="takeout", app_ref="ann")).json()["items"]) == 10
    assert (
        client.get("/api/faces/hints", params=dict(app="takeout", image_id=imgs[0]["id"])).json()["items"][0]["name"]
        == "Ann"
    )
    assert (
        client.post("/api/faces/hints", json=dict(app="takeout", hints=[dict(image_id=imgs[0]["id"])])).status_code
        == 400
    )
    dry = client.post("/api/faces/propose", json=dict(app="takeout")).json()
    assert (dry["model"], dry["dry_run"], dry["qualifying"], dry["suggested"]) == ("fakeface", True, 1, 10)
    assert client.post("/api/faces/propose", json=dict(app="takeout", min_seeds=11)).json()["qualifying"] == 0
    assert (
        client.post("/api/faces/propose", json=dict(app="takeout", bogus_param=1, max_distance="x")).status_code == 422
    )
    done = client.post("/api/faces/propose", json=dict(app="takeout", dry_run=False, groups=True, limit=100)).json()
    assert done["created"] == 1 and done["batch"] is not None
    (ann,) = client.get("/api/identities", params=dict(app="takeout", app_ref="ann")).json()["items"]
    assert len(client.get(f"/api/identities/{ann['id']}/faces", params=dict(status="suggested")).json()["items"]) == 10
    assert client.post(f"/api/faces/batches/{done['batch']}/undo").status_code == 200


def test_suggested_faces_paged_counted_and_left_out_of_groups_over_http(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, f"q{i}.jpg"), f"q{i}") for i in range(3)]
    ids = [i["faces"][0]["id"] for i in imgs]
    who = client.post("/api/identities", json=dict(name="Ann")).json()
    assert (
        client.post(
            "/api/faces/assign", json=dict(face_ids=ids, identity_id=who["id"], app="t", status="suggested")
        ).status_code
        == 200
    )
    assert client.get(f"/api/identities/{who['id']}").json()["suggested"] == 3
    page = client.get(f"/api/identities/{who['id']}/faces", params=dict(status="suggested", limit=2, offset=2)).json()[
        "items"
    ]
    assert len(page) == 1
    with_sug = client.post("/api/faces/cluster", json=dict(app="strata-models")).json()["clusters"]
    without = client.post("/api/faces/cluster", json=dict(app="strata-models", suggested=False)).json()["clusters"]
    assert set(ids) <= {f for g in with_sug for f in g["faces"]}
    assert not set(ids) & {f for g in without for f in g["faces"]}


def test_review_round_over_http(client, scheduler, tmp_path):
    imgs = [
        index(client, scheduler, picture(tmp_path, f"r{i}.jpg"), f"r{i}", tags=["video"] if i == 3 else [])
        for i in range(4)
    ]
    who = client.post("/api/identities", json=dict(name="Ann")).json()
    ids = [i["faces"][0]["id"] for i in imgs]
    client.post("/api/faces/assign", json=dict(face_ids=ids, identity_id=who["id"], app="t", status="suggested"))
    r = client.get(f"/api/identities/{who['id']}/review", params=dict(limit=2)).json()
    assert r["basis"] == "group" and len(r["items"]) == 2 and "distance" in r["items"][0]
    allr = client.get(f"/api/identities/{who['id']}/review", params=dict(limit=5000, min_likeness=0.5)).json()
    assert len(allr["items"]) == 4 and allr["counts"]["0.50"] == 4
    assert client.get("/api/identities/999/review").status_code == 404
    one = client.get(f"/api/identities/{who['id']}/review", params=dict(tag="video")).json()
    assert [i["id"] for i in one["items"]] == [ids[3]] and one["suggested"] == 1  # one source's suggestions
    people = client.get("/api/identities", params=dict(tag="video")).json()["items"]
    assert [(p["id"], p["suggested"]) for p in people] == [(who["id"], 1)]


def test_check_over_http(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, f"c{i}.jpg"), f"c{i}") for i in range(4)]
    who = client.post("/api/identities", json=dict(name="Ann")).json()
    ids = [i["faces"][0]["id"] for i in imgs]
    client.post("/api/faces/assign", json=dict(face_ids=ids, identity_id=who["id"], app="t"))
    clean = client.get(f"/api/identities/{who['id']}/check").json()
    assert clean["confirmed"] == 4 and clean["items"] == [] and clean["doubtful"] == 0
    r = client.get(f"/api/identities/{who['id']}/check", params=dict(limit=2, min_distance=-1)).json()
    assert r["confirmed"] == 4 and r["doubtful"] == 4 and len(r["items"]) == 2
    assert client.get("/api/identities/999/check").status_code == 404


def test_montage_set_over_http(client, tmp_path):
    def made(i):
        cx = 100.0
        return dict(
            bbox=[cx - 40, 20, cx + 40, 90], det_score=0.9, embedding=person(3, 0.01, i), pose=[0, 1, 0],
            kps=[[cx - 20, 45], [cx + 20, 45], [cx, 60], [cx - 14, 75], [cx + 14, 75]],
        )  # fmt: skip

    ids = []
    for i in range(4):
        r = client.post(
            "/api/faces/images",
            json=dict(app="strata-360", ref=f"m{i}", faces=[made(i)], model="buffalo_l", path=picture(tmp_path, f"m{i}.jpg", 200, 120),
                      taken_at=1_500_000_000 + i * 90_000, width=200, height=120),
        )  # fmt: skip
        assert r.status_code == 200
        ids.append(r.json()["faces"][0]["id"])
    who = client.post("/api/identities", json=dict(name="Ann")).json()
    client.post("/api/faces/assign", json=dict(face_ids=ids, identity_id=who["id"], app="t"))
    body = dict(n=2, start=1_500_000_000, end=1_500_000_000 + 4 * 90_000, iters=100)
    r = client.post(f"/api/identities/{who['id']}/montage-set", json=body)
    assert r.status_code == 200
    got = r.json()
    assert got["allowed"] is True
    assert got["n"] == 2
    assert got["pool"] == 4
    assert len(got["items"]) == 2
    for it in got["items"]:
        assert it["source"]["medium"] == f"/api/faces/images/{it['image_id']}/picture"
        assert set(it["alignment"]) == {"scale", "rotation_deg", "tx", "ty", "coverage", "native"}
        assert it["luma"] is not None  # the cached crop was read
    assert (
        client.post(f"/api/identities/{who['id']}/montage-set", json=dict(body, end=body["start"])).status_code == 400
    )
    assert client.post(f"/api/identities/{who['id']}/montage-set", json=dict(body, start="soon")).status_code == 400
    open_ended = client.post(
        f"/api/identities/{who['id']}/montage-set", json=dict(n=2, iters=100)
    ).json()  # no dates: all there is
    assert open_ended["pool"] == 4 and open_ended["range"][0] == 1_500_000_000 and len(open_ended["items"]) == 2
    assert client.post("/api/identities/999/montage-set", json=body).status_code == 404
    assert client.post(f"/api/identities/{who['id']}/montage-set", json=dict(body, n=0)).status_code == 422


def test_delete_pictures_one_or_by_tag_with_their_kept_copies(client, scheduler, tmp_path):
    from stratamodels import settings

    one = index(client, scheduler, picture(tmp_path, "a.jpg"), "r1", tags=["eval"])
    two = index(client, scheduler, picture(tmp_path, "bb.jpg", 300, 100), "r2", tags=["eval"])
    copy = os.path.join(settings.data_dir(), one["medium"])
    assert os.path.isfile(copy)
    assert client.post("/api/faces/images/delete", json={}).status_code == 400
    assert client.post("/api/faces/images/delete", json=dict(ids=[], tag="eval", dry_run=False)).json()["images"] == 0
    plan = client.post("/api/faces/images/delete", json=dict(tag="eval")).json()
    assert plan == dict(images=2, faces=4, decisions=0, confirmed=0, hints=0, deleted=False)
    r = client.delete(f"/api/faces/images/{one['id']}")
    assert r.status_code == 200 and r.json()["deleted"] and r.json()["faces"] == 2
    assert not os.path.exists(copy)
    assert client.get(f"/api/faces/images/{one['id']}").status_code == 404
    assert client.delete(f"/api/faces/images/{one['id']}").status_code == 404
    done = client.post("/api/faces/images/delete", json=dict(tag="eval", dry_run=False)).json()
    assert done["deleted"] and done["images"] == 1
    assert client.get(f"/api/faces/images/{two['id']}").status_code == 404


def test_group_tracks_answers_groups_and_refuses_a_bad_request(client):
    tracks = [
        dict(key="a", embedding=person(1, seed=1)),
        dict(key="b", embedding=person(1, seed=2)),
        dict(key="c", embedding=person(4, seed=3)),
    ]
    r = client.post("/api/faces/group-tracks", json=dict(app="strata-reels", tracks=tracks, apart=[["a", "b"]]))
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fakeface"
    assert sorted(len(g["tracks"]) for g in body["groups"]) == [1, 1, 1]  # a and b look alike, but were seen together
    assert all(g["suggested"] is None for g in body["groups"])
    assert body["hidden"] == []
    r = client.post("/api/faces/group-tracks", json=dict(app="strata-reels", tracks=[tracks[0], tracks[0]]))
    assert r.status_code == 400 and "key of its own" in r.json()["detail"]


def test_capture_metadata_and_identity_profile_routes(client):
    r = client.post(
        "/api/faces/images",
        json=dict(
            app="archive",
            ref="p:1",
            model="fakeface",
            capture_type="scan_print",
            taken_precision="year",
            taken_source="human",
            faces=[
                dict(bbox=[10, 20, 70, 90], det_score=0.95, kps=[[25, 40], [55, 40]], embedding=person(1), norm=21.0)
            ],
        ),
    )
    assert r.status_code == 200
    body = r.json()
    assert (body["capture_type"], body["taken_precision"], body["taken_source"]) == ("scan_print", "year", "human")
    assert (body["faces"][0]["width_px"], body["faces"][0]["height_px"], body["faces"][0]["iod_px"]) == (
        60.0,
        70.0,
        30.0,
    )

    bad_img = client.post(
        "/api/faces/images",
        json=dict(app="archive", ref="p:bad", model="fakeface", capture_type="unknown", faces=[]),
    )
    assert bad_img.status_code == 400

    p = client.post("/api/identities", json=dict(name="Ada", fields=dict(birth_date="1985", death_date="2024"))).json()
    assert (p["fields"]["birth_date"], p["fields"]["birth_precision"]) == ("1985", "year")
    assert (p["fields"]["death_date"], p["fields"]["death_precision"]) == ("2024", "year")

    patched = client.patch(
        f"/api/identities/{p['id']}",
        json=dict(
            fields=dict(
                birth_date="1985-06",
                birth_precision="circa",
                death_date="2024-03",
                death_precision="month",
                death_source="human",
                consent=dict(allow_compose=False),
            )
        ),
    )
    assert patched.status_code == 200
    assert patched.json()["fields"]["birth_precision"] == "circa"
    assert (patched.json()["fields"]["death_date"], patched.json()["fields"]["death_precision"]) == ("2024-03", "month")
    assert patched.json()["fields"]["death_source"] == "human"
    assert patched.json()["fields"]["consent"] == dict(allow_compose=False)

    bad_patch = client.patch(f"/api/identities/{p['id']}", json=dict(fields=dict(birth_date="1985-13")))
    assert bad_patch.status_code == 400
    bad_death = client.patch(f"/api/identities/{p['id']}", json=dict(fields=dict(death_date="1980")))
    assert bad_death.status_code == 400


def test_embeddings_upsert_and_backfill_routes(client, scheduler, tmp_path):
    p = picture(tmp_path, "f.jpg", 200, 200)
    # Import two faces under another model so `fakeface` is missing on both
    imp = client.post(
        "/api/faces/images",
        json=dict(
            app="archive",
            ref="r:emb",
            path=p,
            model="other-model",
            faces=[
                dict(bbox=[10, 10, 80, 90], det_score=0.95, embedding=person(1)),
                dict(bbox=[100, 10, 170, 90], det_score=0.95, embedding=person(2)),
            ],
        ),
    ).json()
    fid1, fid2 = imp["faces"][0]["id"], imp["faces"][1]["id"]
    who = client.post("/api/identities", json=dict(name="Ada")).json()["id"]
    client.post("/api/faces/assign", json=dict(face_ids=[fid1, fid2], identity_id=who, app="archive"))

    # Upsert one face's embedding via POST /api/faces/embeddings
    r = client.post(
        "/api/faces/embeddings",
        json=dict(model="fakeface", items=[dict(face_id=fid1, embedding=person(1), norm=23.4)], settings_hash="s1"),
    )
    assert r.status_code == 200 and r.json() == dict(model="fakeface", saved=1)

    # Dry-run backfill for role `faces` (`fakeface`) sees only fid2 pending, with next_after cursor
    dry = client.post("/api/faces/backfill-embeddings", json=dict(role="faces", model="fakeface", dry_run=True))
    assert dry.status_code == 200 and dry.json() == dict(
        model="fakeface", pending=1, saved=0, skipped=0, next_after=fid2, dry_run=True
    )
    # Cursor paging past fid2 sees nothing left
    past = client.post(
        "/api/faces/backfill-embeddings", json=dict(role="faces", model="fakeface", after=fid2, dry_run=True)
    )
    assert past.status_code == 200 and past.json() == dict(
        model="fakeface", pending=0, saved=0, skipped=0, next_after=None, dry_run=True
    )

    # Live backfill executes the job and saves the returned embedding + norm (and uses medium copy when original is gone)
    os.remove(p)
    called = []
    orig_submit = scheduler.submit

    def fake_submit(role, params, app_name, priority, model_key):
        called.append(params)
        return dict(id=999, status="done", result=dict(items=[dict(embedding=person(2), norm=19.8)]))

    scheduler.submit = fake_submit
    try:
        live = client.post("/api/faces/backfill-embeddings", json=dict(role="faces", model="fakeface", dry_run=False))
    finally:
        scheduler.submit = orig_submit
    assert live.status_code == 200 and live.json() == dict(
        model="fakeface", pending=1, saved=1, skipped=0, next_after=fid2, dry_run=False
    )
    assert len(called) == 1 and called[0]["items"][0]["path"].endswith(".webp")


def test_face_age_assertions_and_enriched_faces_of(client):
    import datetime

    t_2002 = datetime.datetime(2002, 7, 1, tzinfo=datetime.UTC).timestamp()
    img = client.post(
        "/api/faces/images",
        json=dict(
            app="archive",
            ref="p:age1",
            model="fakeface",
            taken_at=t_2002,
            taken_precision="year",
            capture_type="scan_print",
            faces=[dict(bbox=[10, 20, 70, 90], det_score=0.95, embedding=person(1))],
        ),
    ).json()
    fid = img["faces"][0]["id"]
    who = client.post(
        "/api/identities",
        json=dict(name="Ada", fields=dict(birth_date="1995-06-15", birth_precision="day")),
    ).json()["id"]
    client.post("/api/faces/assign", json=dict(face_ids=[fid], identity_id=who, app="archive"))

    # Before any assertion, faces_of exposes taken_at + implied_age_years + age_band from DOB
    items = client.get(f"/api/identities/{who}/faces").json()["items"]
    assert len(items) == 1
    f0 = items[0]
    assert f0["taken_at"] == t_2002
    assert f0["taken_precision"] == "year"
    assert f0["capture_type"] == "scan_print"
    assert 7.0 <= f0["implied_age_years"] < 7.1
    assert f0["effective_age_years"] == f0["implied_age_years"]
    assert f0["age_band"] == "6-12"
    assert f0["age_years"] is None

    # Model assertion is recorded, but human confirmation takes precedence over model
    r = client.post(
        "/api/faces/ages",
        json=dict(
            app="eval",
            items=[dict(face_id=fid, age_years=14.0, age_min=12.0, age_max=16.0, source="model", model="mivolo")],
        ),
    )
    assert r.status_code == 200 and r.json() == dict(saved=1)
    f1 = client.get(f"/api/identities/{who}/faces").json()["items"][0]
    assert (f1["age_years"], f1["age_source"], f1["age_model"]) == (14.0, "model", "mivolo")
    # DOB-implied age still takes precedence over model estimate for effective_age_years
    assert f1["effective_age_years"] == f1["implied_age_years"]
    assert f1["age_band"] == "6-12"

    # Human confirmation overrides DOB-implied age
    r = client.post(
        "/api/faces/ages",
        json=dict(app="strata-models", items=[dict(face_id=fid, age_years=15.0, source="human")]),
    )
    assert r.status_code == 200 and r.json() == dict(saved=1)
    f2 = client.get(f"/api/identities/{who}/faces").json()["items"][0]
    assert (f2["age_years"], f2["age_source"], f2["effective_age_years"], f2["age_band"]) == (
        15.0,
        "human",
        15.0,
        "13-19",
    )

    # A subsequent model estimate does not override the human confirmation
    client.post(
        "/api/faces/ages",
        json=dict(app="eval", items=[dict(face_id=fid, age_years=8.0, source="model", model="mivolo")]),
    )
    f3 = client.get(f"/api/identities/{who}/faces").json()["items"][0]
    assert (f3["age_years"], f3["age_source"], f3["age_band"]) == (15.0, "human", "13-19")

    # Clearing with age_years=None falls back to model estimate (and DOB-implied age for effective_age_years)
    client.post(
        "/api/faces/ages",
        json=dict(app="strata-models", items=[dict(face_id=fid, age_years=None, source="human")]),
    )
    f4 = client.get(f"/api/identities/{who}/faces").json()["items"][0]
    assert (f4["age_years"], f4["age_source"]) == (8.0, "model")
    assert f4["effective_age_years"] == f4["implied_age_years"]
    assert f4["age_band"] == "6-12"

    # For an undated face (no DOB-implied age), clearing a human confirmation restores the model estimate
    img_nodate = client.post(
        "/api/faces/images",
        json=dict(
            app="archive",
            ref="p:age_nodate",
            model="fakeface",
            faces=[dict(bbox=[10, 20, 70, 90], det_score=0.95, embedding=person(2))],
        ),
    ).json()
    fid_nd = img_nodate["faces"][0]["id"]
    client.post("/api/faces/assign", json=dict(face_ids=[fid_nd], identity_id=who, app="archive"))
    client.post(
        "/api/faces/ages",
        json=dict(app="eval", items=[dict(face_id=fid_nd, age_years=10.0, source="model", model="mivolo")]),
    )
    client.post(
        "/api/faces/ages",
        json=dict(app="strata-models", items=[dict(face_id=fid_nd, age_years=15.0, source="human")]),
    )
    client.post(
        "/api/faces/ages",
        json=dict(app="strata-models", items=[dict(face_id=fid_nd, age_years=None, source="human")]),
    )
    f_nd = next(f for f in client.get(f"/api/identities/{who}/faces").json()["items"] if f["id"] == fid_nd)
    assert (f_nd["age_years"], f_nd["age_source"], f_nd["effective_age_years"], f_nd["age_band"]) == (
        10.0,
        "model",
        10.0,
        "6-12",
    )

    # Validation errors
    assert (
        client.post(
            "/api/faces/ages",
            json=dict(app="strata-models", items=[dict(face_id=fid, age_years=-1.0, source="human")]),
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/faces/ages",
            json=dict(app="strata-models", items=[dict(face_id=fid, age_years=10.0, source="magic")]),
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/faces/ages",
            json=dict(app="strata-models", items=[dict(face_id=999999, age_years=10.0, source="human")]),
        ).status_code
        == 404
    )


def test_estimate_ages_route_dry_run_and_live(client, scheduler, tmp_path):
    p = picture(tmp_path, "undated.jpg")
    img = index(client, scheduler, p, "u1")
    fid = img["faces"][0]["id"]
    who = client.post("/api/identities", json=dict(name="Ada")).json()["id"]
    client.post("/api/faces/assign", json=dict(face_ids=[fid], identity_id=who, app="archive"))

    # Dry-run sees the undated confirmed face
    dry = client.post(
        "/api/faces/estimate-ages",
        json=dict(identity_id=who, role="faces", model="fakeface", dry_run=True),
    )
    assert dry.status_code == 200 and dry.json() == dict(model="fakeface", pending=1, saved=0, skipped=0, dry_run=True)

    # Live run submits batch job and records model age assertions
    orig_submit = scheduler.submit
    called = []

    def fake_submit(role, params, app_name, priority, model_key):
        called.append(params)
        return dict(id=888, status="done", result=dict(items=[dict(age=29.4, age_std=0.0)]))

    scheduler.submit = fake_submit
    try:
        live = client.post(
            "/api/faces/estimate-ages",
            json=dict(identity_id=who, role="faces", model="fakeface", dry_run=False),
        )
    finally:
        scheduler.submit = orig_submit
    assert live.status_code == 200 and live.json() == dict(
        model="fakeface", pending=1, saved=1, skipped=0, dry_run=False
    )
    assert len(called) == 1 and len(called[0]["items"]) == 1
    f = client.get(f"/api/identities/{who}/faces").json()["items"][0]
    assert (f["age_years"], f["age_source"], f["age_model"], f["age_band"]) == (29.4, "model", "fakeface", "20-39")

    # Subsequent dry-run skips the already-estimated face unless force=True
    again = client.post(
        "/api/faces/estimate-ages",
        json=dict(identity_id=who, role="faces", model="fakeface", dry_run=True),
    )
    assert again.json()["pending"] == 0
    forced = client.post(
        "/api/faces/estimate-ages",
        json=dict(face_ids=[fid], role="faces", model="fakeface", include_dated=True, force=True, dry_run=True),
    )
    assert forced.json()["pending"] == 1


def test_propose_endpoint_proposes_names_with_one_seed(client, scheduler, tmp_path):
    solo = index(client, scheduler, picture(tmp_path, "solo.jpg"), "solo")
    hint = dict(image_id=solo["id"], app_ref="bob", name="Bob", face_id=solo["faces"][0]["id"])
    assert client.post("/api/faces/hints", json=dict(app="takeout", hints=[hint], note="one photo")).status_code == 201
    assert client.post("/api/faces/propose", json=dict(app="takeout")).json()["qualifying"] == 1
    strict = client.post("/api/faces/propose", json=dict(app="takeout", min_seeds=10, min_purity=0.85)).json()
    assert strict["qualifying"] == 0


def test_identify_a_picture_by_path_and_by_upload(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, "p" * i + ".jpg"), f"r{i}") for i in range(1, 4)]
    ada = client.post("/api/identities", json=dict(name="Ada")).json()["id"]
    lefts = [i["faces"][0]["id"] for i in imgs]
    client.post("/api/faces/assign", json=dict(face_ids=lefts, identity_id=ada, app="bright-horizons"))

    t = worker(scheduler)
    r = client.post("/api/faces/identify", json=dict(app="a", path=picture(tmp_path, "q.jpg")))
    t.join()
    assert r.status_code == 200, r.text
    faces = r.json()["faces"]
    assert len(faces) == 2
    named = [f for f in faces if f["people"]]
    assert len(named) == 1 and named[0]["people"][0]["identity_id"] == ada
    assert named[0]["people"][0]["name"] == "Ada" and named[0]["people"][0]["votes"] == 3
    assert [f["people"] for f in faces if not f["people"]] == [[]]  # the other face is nobody confirmed

    t = worker(scheduler)
    up = client.post(
        "/api/faces/identify?app=faces-web",
        content=open(picture(tmp_path, "u.jpg"), "rb").read(),
        headers={"content-type": "image/jpeg"},
    )
    t.join()
    assert up.status_code == 200 and len(up.json()["faces"]) == 2

    assert client.post("/api/faces/identify", json=dict(app="a", path=str(tmp_path / "nope.jpg"))).status_code == 400
    assert client.post("/api/faces/identify", content=b"", headers={"content-type": "image/jpeg"}).status_code == 400


def test_identify_rejects_a_body_that_is_not_an_object(client):
    for body in ("null", '"x"', "[1]"):
        r = client.post("/api/faces/identify", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 400, body


def test_changes_feed_follows_decisions(client, scheduler, tmp_path):
    imgs = [index(client, scheduler, picture(tmp_path, "p" * i + ".jpg"), f"r{i}") for i in range(1, 4)]
    lefts = [i["faces"][0]["id"] for i in imgs]
    ada = client.post("/api/identities", json=dict(name="Ada")).json()["id"]
    assert client.get("/api/faces/changes").json() == dict(items=[], next=0, undone_batches=[])
    first = client.post(
        "/api/faces/assign", json=dict(face_ids=lefts[:2], identity_id=ada, app="bright-horizons")
    ).json()
    got = client.get("/api/faces/changes").json()
    assert [(c["face_id"], c["status"], c["identity_id"], c["app"], c["undone"]) for c in got["items"]] == [
        (lefts[0], "confirmed", ada, "bright-horizons", False),
        (lefts[1], "confirmed", ada, "bright-horizons", False),
    ]
    assert got["items"][0]["image_ref"] == "r1" and got["items"][0]["image_app"] == "bright-horizons"
    cursor = got["next"]
    assert client.get("/api/faces/changes", params=dict(since=cursor)).json()["items"] == []
    assert client.get("/api/faces/changes", params=dict(since=cursor)).json()["next"] == cursor

    client.post(
        "/api/faces/assign", json=dict(face_ids=lefts[2:], identity_id=ada, app="strata-stills", status="rejected")
    )
    new = client.get("/api/faces/changes", params=dict(since=cursor)).json()
    assert [(c["face_id"], c["status"]) for c in new["items"]] == [(lefts[2], "rejected")]
    only = client.get("/api/faces/changes", params=dict(app="bright-horizons", limit=1)).json()
    assert len(only["items"]) == 1 and only["next"] == only["items"][0]["id"]
    assert [c["status"] for c in client.get("/api/faces/changes", params=dict(status="rejected")).json()["items"]] == [
        "rejected"
    ]
    assert client.get("/api/faces/changes", params=dict(status="maybe")).status_code == 400

    client.post(f"/api/faces/batches/{first['batch']}/undo")
    after = client.get("/api/faces/changes", params=dict(undone_since=0)).json()
    assert after["undone_batches"] == [first["batch"]] and all(
        c["undone"] for c in after["items"] if c["batch_id"] == first["batch"]
    )


def test_together_over_http(client, scheduler, tmp_path):
    img = index(client, scheduler, picture(tmp_path, "t.jpg"), "r1")
    a, b = (client.post("/api/identities", json=dict(name=n)).json()["id"] for n in ("Ann", "Bob"))
    left, right = (f["id"] for f in img["faces"])
    client.post("/api/faces/assign", json=dict(face_ids=[left], identity_id=a, app="x"))
    client.post("/api/faces/assign", json=dict(face_ids=[right], identity_id=b, app="x"))
    assert client.get(f"/api/identities/{a}/together").json() == dict(
        of=1, items=[dict(identity_id=b, name="Bob", pictures=1)]
    )
    assert client.get("/api/identities/999/together").status_code == 404


def test_a_picture_lying_on_its_side_is_shown_upright_and_so_are_its_faces(client, scheduler, tmp_path):
    img = index(client, scheduler, picture(tmp_path), "rot")  # 200 x 100
    f1, f2 = (f["id"] for f in img["faces"])
    assert img["rotation"] is None and img["faces"][0]["rotation"] is None
    flat = client.get(f"/api/faces/images/{img['id']}/picture")
    assert size_of(flat)[0] > size_of(flat)[1]
    crop_before = client.get(f"/api/faces/{f1}/crop", params=dict(px=64))
    one = client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=1))
    assert one.status_code == 200 and one.json()["rotation"] == 1 and one.json()["rotation_source"] == "human"
    turned = client.get(f"/api/faces/images/{img['id']}/picture")
    assert size_of(turned) == (size_of(flat)[1], size_of(flat)[0])  # a quarter turn swaps the sides
    w, h = size_of(crop_before)
    after = client.get(f"/api/faces/{f1}/crop", params=dict(px=64))
    assert size_of(after) == (h, w)  # the cached crop was dropped and cut again, turned
    assert (
        client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=2, source="auto")).json()["rotation"]
        == 2 - 1
    )  # an automatic answer never replaces a person's
    assert (
        client.put(f"/api/faces/{f2}/rotation", json=dict(turns=0)).json()["rotation"] == 0
    )  # this face is upright in a turned picture
    assert client.put(f"/api/faces/{f2}/rotation", json=dict(turns=None)).json()["rotation"] is None
    assert (
        client.put(f"/api/faces/{f2}/rotation", json=dict(turns=1, source="auto")).status_code == 400
    )  # a face is turned by a person for now
    assert client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=9)).status_code == 400
    assert client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=None)).status_code == 400
    assert client.put(f"/api/faces/{f1}/rotation", json=dict(turns=7)).status_code == 400
    assert client.put("/api/faces/images/9999/rotation", json=dict(turns=1)).status_code == 404
    assert client.put("/api/faces/9999/rotation", json=dict(turns=1)).status_code == 404
    assert client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=0, source="x")).status_code == 400


def test_pictures_lying_on_their_side_are_found_by_looking_at_them_four_ways(client, scheduler, tmp_path, monkeypatch):
    from stratamodels.faces import orientation

    w = np.zeros((512, 4))
    w[:4, :4] = 10 * np.eye(4)
    toy = dict(model="fakeclip", mu=np.zeros(512), sd=np.ones(512), W=w, b=np.zeros(4))
    monkeypatch.setattr(orientation, "head", lambda: toy)
    img = index(client, scheduler, picture(tmp_path), "turn-me")
    t = worker(scheduler)
    dry = client.post("/api/faces/rotation/check", json=dict(image_ids=[img["id"]])).json()
    t.join()
    assert dry["dry_run"] and dry["looked_at"] == 1 and dry["turned"] == 1 and dry["items"][0]["turns"] == 1
    assert client.get(f"/api/faces/images/{img['id']}").json()["rotation"] is None  # a dry run stores nothing
    t = worker(scheduler)
    done = client.post("/api/faces/rotation/check", json=dict(image_ids=[img["id"]], dry_run=False)).json()
    t.join()
    assert done["turned"] == 1
    stored = client.get(f"/api/faces/images/{img['id']}").json()
    assert (stored["rotation"], stored["rotation_source"]) == (1, "auto")
    flat = client.get(f"/api/faces/images/{img['id']}/picture")
    assert size_of(flat) == (100, 200)  # turned a quarter
    client.put(f"/api/faces/images/{img['id']}/rotation", json=dict(turns=0))  # a person says it is fine
    t = worker(scheduler)
    client.post("/api/faces/rotation/check", json=dict(image_ids=[img["id"]], dry_run=False))
    t.join()
    assert client.get(f"/api/faces/images/{img['id']}").json()["rotation"] == 0  # and the automatic answer leaves it
    assert client.post("/api/faces/rotation/check", json=dict(image_ids=[999])).status_code == 404
    none = client.post(
        "/api/faces/rotation/check", json=dict(limit=5)
    ).json()  # the faces here have one landmark: no candidates
    assert none["items"] == [] and none["looked_at"] == 0 and none["next"] is None


def test_indexing_a_picture_whose_faces_all_lie_sideways_checks_it_after(client, scheduler, tmp_path, monkeypatch):
    """The background check, run inline: it waits on a job, and here waiting steps the scheduler on the same thread (the in-memory test database is not for two threads at once)."""
    import types

    from stratamodels.faces import api, orientation

    w = np.zeros((512, 4))
    w[:4, :4] = 10 * np.eye(4)
    monkeypatch.setattr(
        orientation, "head", lambda: dict(model="fakeclip", mu=np.zeros(512), sd=np.ones(512), W=w, b=np.zeros(4))
    )
    monkeypatch.setenv("STRATA_FACES_AUTO_ROTATE", "1")
    inner = fake.run

    def run(handle, params):
        if "embedding" in (params.get("fields") or []):
            side = [
                [100, 100],
                [100, 140],
                [80, 120],
                [90, 150],
                [90, 130],
            ]  # the eye line runs downwards: lying a quarter turn clockwise
            return dict(
                width=200,
                height=100,
                faces=[dict(bbox=[10, 10, 60, 70], det_score=0.9, kps=side, pose=[0, 0, 0], embedding=person(1))],
            )
        return inner(handle, params)

    monkeypatch.setattr(fake, "run", run)
    real_wait = scheduler.wait

    def wait(job_id, timeout=0.0):
        while real_wait(job_id, 0)["status"] not in ("done", "failed", "cancelled"):
            scheduler.step()
        return real_wait(job_id, 0)

    monkeypatch.setattr(scheduler, "wait", wait)

    class Now:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(
        api,
        "threading",
        types.SimpleNamespace(Thread=Now, Lock=threading.Lock, Timer=threading.Timer, get_ident=threading.get_ident),
    )
    r = client.post("/api/faces/images", json=dict(app="bright-horizons", ref="auto-turn", path=picture(tmp_path)))
    assert r.status_code == 200
    assert client.get(f"/api/faces/images/{r.json()['id']}").json()["rotation"] == 1
