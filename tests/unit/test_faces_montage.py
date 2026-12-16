"""faces/montage.py: a person's confirmed faces turned into the best N for a montage, over the store (sqlite, no GPU)."""

import datetime

import numpy as np
import pytest
from PIL import Image

from stratamodels.faces import montage as FM
from stratamodels.faces.store import FaceStore, NotFound
from stratamodels.store import memory_store


def person(k, noise=0.0, seed=0):
    v = np.zeros(512)
    v[k] = 1.0
    if noise:
        v = v + np.random.default_rng(seed).normal(0, noise, 512)
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture
def fs(clock):
    return FaceStore(memory_store(clock).engine, clock=clock)


def day(y, m=1, d=1):
    return datetime.datetime(y, m, d, tzinfo=datetime.UTC).timestamp()


def kps(cx=500.0, cy=400.0, iod=120.0):
    return [[cx - iod / 2, cy], [cx + iod / 2, cy], [cx, cy + 70], [cx - 40, cy + 120], [cx + 40, cy + 120]]


def put(fs, ref, when, *, iod=120.0, yaw=0.0, k=1, seed=0, width=1000, height=800, capture_type=None, cx=500.0):
    f = dict(
        bbox=[cx - 120, 250, cx + 120, 600],
        det_score=0.95,
        kps=kps(cx, 400.0, iod),
        pose=[0, yaw, 0],
        embedding=person(k, 0.01, seed),
    )
    return fs.save_image(
        app="a", ref=ref, faces=[f], model="buffalo_l", settings_hash="h", path=f"/none/{ref}.jpg", taken_at=when,
        capture_type=capture_type, width=width, height=height,
    )["faces"][0]["id"]  # fmt: skip


def test_parse_time_takes_numbers_and_partial_dates():
    assert FM.parse_time(1.5, "start") == 1.5
    assert FM.parse_time("1999", "start") == day(1999)
    assert FM.parse_time("1999", "end") == day(2000) - 1
    assert FM.parse_time("1999-12", "end") == day(2000) - 1
    assert FM.parse_time("1999-07-04", "end") == day(1999, 7, 5) - 1
    with pytest.raises(ValueError, match="Unix time or a date"):
        FM.parse_time("soon", "start")


def test_light_of_reads_brightness_and_warmth(tmp_path):
    warm, cold = tmp_path / "w.png", tmp_path / "c.png"
    Image.new("RGB", (40, 40), (220, 120, 60)).save(warm)
    Image.new("RGB", (40, 40), (60, 120, 220)).save(cold)
    w, c = FM.light_of(str(warm)), FM.light_of(str(cold))
    assert w is not None and c is not None
    assert w[1] > 0.4 > -0.4 > c[1]
    assert FM.light_of(str(tmp_path / "missing.png")) is None


def test_select_picks_spread_good_faces_and_explains_what_it_left_out(fs):
    who = fs.create_identity("Ann", fields=dict(birth_date="2000-01-01"))
    good = []
    for i in range(24):  # one a month for two years, every third small and turned
        poor = i % 3 == 0
        good.append(
            put(
                fs, f"p{i}", day(2010 + i // 12, i % 12 + 1, 10), iod=30 if poor else 130, yaw=40 if poor else 2, seed=i
            )
        )
    small = put(fs, "small", day(2011, 6, 20), width=0, height=0)  # no size: left out
    gen = put(fs, "gen", day(2011, 7, 20), capture_type="generated")
    fs.assign(good + [small, gen], who["id"], "t")
    out = FM.select(fs, who["id"], n=6, start="2010", end="2011", iters=600, seed=1, measure_light=False)
    assert out["allowed"] and out["found"] == 6 and out["pool"] == 24
    ids = [i["face_id"] for i in out["items"]]
    assert ids == sorted(ids, key=lambda f: next(i["taken_at"] for i in out["items"] if i["face_id"] == f))
    assert not set(ids) & {g for n, g in enumerate(good) if n % 3 == 0}  # no small turned faces
    assert out["dropped"]["reasons"] == {"the picture's size is not known": 1, "a generated picture": 1}
    a = out["items"][0]
    assert a["alignment"]["scale"] > 0 and 0 <= a["alignment"]["coverage"] <= 1
    assert a["source"]["original"] is None and a["source"]["medium"].endswith("/picture")
    assert 0 < out["score"] <= 1 and set(out["parts"]) == {"face", "ages", "alike"}
    again = FM.select(fs, who["id"], n=6, start="2010", end="2011", iters=600, seed=1, measure_light=False)
    assert [i["face_id"] for i in again["items"]] == ids  # deterministic for a seed


def test_select_reads_light_from_crops_and_keeps_to_the_range(fs, tmp_path):
    who = fs.create_identity("Bo")
    ids = [put(fs, f"q{i}", day(2015, i + 1, 5), seed=i) for i in range(8)]
    fs.assign(ids, who["id"], "t")
    crop = tmp_path / "c.png"
    Image.new("RGB", (30, 30), (200, 100, 50)).save(crop)
    seen = []

    def crop_path(face_id):
        seen.append(face_id)
        return str(crop) if face_id != ids[0] else None

    out = FM.select(fs, who["id"], n=3, start="2015-02", end="2015-06", iters=200, crop_path=crop_path)
    assert {i["face_id"] for i in out["items"]} <= set(ids[1:6])  # February to June
    assert seen and all(i["luma"] is not None for i in out["items"])
    assert out["pool"] == 5


def test_select_refuses_without_consent_and_checks_its_arguments(fs):
    who = fs.create_identity("Cy", fields=dict(consent=dict(allow_compose=False)))
    fs.assign([put(fs, "x", day(2012))], who["id"], "t")
    assert FM.select(fs, who["id"], n=3, start="2012", end="2013") == dict(
        allowed=False, n=3, items=[], pool=0, dropped=[]
    )
    with pytest.raises(ValueError, match="at least 1"):
        FM.select(fs, who["id"], n=0, start="2012", end="2013")
    with pytest.raises(ValueError, match="not after"):
        FM.select(fs, who["id"], n=1, start="2013", end="2012")
    with pytest.raises(NotFound):
        FM.select(fs, 999, n=1, start="2012", end="2013")
    empty = fs.create_identity("Di")
    assert FM.select(fs, empty["id"], n=3, start="2012", end="2013")["items"] == []


def test_date_checks_drop_a_picture_the_age_model_puts_years_away(fs):
    who = fs.create_identity("Ed", fields=dict(birth_date="2000-01-01"))
    ids = [put(fs, f"d{i}", day(2008 + i, 3, 3), seed=i) for i in range(8)]
    fs.assign(ids, who["id"], "t")
    fs.set_face_ages([dict(face_id=f, age_years=8 + i + 0.2, source="model", model="m") for i, f in enumerate(ids)])
    fs.set_face_ages(
        [dict(face_id=ids[3], age_years=30.0, source="model", model="m")]
    )  # the face looks 30, the date says 11
    out = FM.select(fs, who["id"], n=8, start="2008", end="2016", iters=50, measure_light=False)
    assert ids[3] not in {i["face_id"] for i in out["items"]}
    assert out["dropped"]["reasons"] == {"date disagrees with the face": 1}
