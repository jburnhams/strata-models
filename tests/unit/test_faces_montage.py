"""faces/montage.py: a person's confirmed faces turned into the best N for a montage, over the store (sqlite, no GPU)."""

import datetime
import math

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


def put(
    fs, ref, when, *, iod=120.0, yaw=0.0, k=1, seed=0, width=1000, height=800, capture_type=None, cx=500.0, medium=True
):
    f = dict(
        bbox=[cx - 120, 250, cx + 120, 600],
        det_score=0.95,
        kps=kps(cx, 400.0, iod),
        pose=[0, yaw, 0],
        embedding=person(k, 0.01, seed),
    )
    return fs.save_image(
        app="a", ref=ref, faces=[f], model="buffalo_l", settings_hash="h", path=f"/none/{ref}.jpg", taken_at=when,
        capture_type=capture_type, width=width, height=height, medium=f"faces/medium/{ref}.webp" if medium else None,
    )["faces"][0]["id"]  # fmt: skip


def test_parse_time_takes_numbers_and_partial_dates():
    assert FM.parse_time(1.5, "start") == 1.5
    assert FM.parse_time("1999", "start") == day(1999)
    last = lambda ts: math.nextafter(ts, -math.inf)
    assert FM.parse_time("1999", "end") == last(day(2000)) and FM.parse_time("1999", "end") > day(2000) - 1
    assert FM.parse_time("1999-12", "end") == last(day(2000))
    assert FM.parse_time("1999-07-04", "end") == last(day(1999, 7, 5))
    with pytest.raises(ValueError, match="Unix time or a date"):
        FM.parse_time("soon", "start")


def test_light_of_reads_brightness_and_warmth(tmp_path):
    warm, cold = tmp_path / "w.png", tmp_path / "c.png"
    Image.new("RGB", (40, 40), (220, 120, 60)).save(warm)
    Image.new("RGB", (40, 40), (60, 120, 220)).save(cold)
    w, c = FM.light_of(str(warm)), FM.light_of(str(cold))
    assert w is not None and c is not None
    assert w[0] == pytest.approx((0.299 * 220 + 0.587 * 120 + 0.114 * 60) / 255, abs=1e-3)
    assert c[0] == pytest.approx((0.299 * 60 + 0.587 * 120 + 0.114 * 220) / 255, abs=1e-3)
    assert w[1] == pytest.approx((220 - 60) / (220 + 60), abs=1e-3) and c[1] == pytest.approx(-w[1], abs=1e-3)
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
    assert seen and all(
        i["luma"] == pytest.approx((0.299 * 200 + 0.587 * 100 + 0.114 * 50) / 255, abs=1e-3) for i in out["items"]
    )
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


def test_select_leaves_out_pictures_with_nothing_to_show_and_never_caps_below_n(fs, monkeypatch):
    who = fs.create_identity("Fay")
    nothing = put(fs, "n", day(2014, 1, 1), medium=False)  # no original on disk and no kept copy
    ids = [put(fs, f"k{i}", day(2014, 2 + i, 1), seed=i) for i in range(6)]
    fs.assign([nothing, *ids], who["id"], "t")
    monkeypatch.setattr(FM, "SHORTLIST", 2)
    out = FM.select(fs, who["id"], n=5, start="2014", end="2015", iters=100, measure_light=False)
    assert out["found"] == 5 and nothing not in {i["face_id"] for i in out["items"]}
    assert out["dropped"]["reasons"] == {"no picture to show: neither the original nor a kept copy": 1}


def test_select_tells_how_the_kept_copy_is_scaled(fs):
    who = fs.create_identity("Gus")
    big, small = (
        put(fs, "big", day(2016, 1, 1), width=3200, height=2400),
        put(fs, "sm", day(2016, 2, 1), width=800, height=600, seed=2),
    )
    fs.assign([big, small], who["id"], "t")
    out = FM.select(fs, who["id"], n=2, start="2016", end="2017", iters=50, measure_light=False)
    scale = {i["face_id"]: i["source"]["medium_scale"] for i in out["items"]}
    assert scale == {big: 0.5, small: 1.0}


def test_dates_are_optional_and_a_scanned_childhood_picture_stretches_the_start(fs):
    who = fs.create_identity("Hal", fields=dict(birth_date="2000-01-01"))
    ids = [put(fs, f"o{i}", day(2010 + i, 6, 1), seed=i) for i in range(6)]
    scan = put(fs, "scan", day(2024, 3, 3), seed=9)  # a photo of them at three, scanned in 2024
    fs.assign([*ids, scan], who["id"], "t")
    fs.set_face_ages([dict(face_id=f, age_years=10.4 + i, source="model", model="m") for i, f in enumerate(ids)])
    fs.set_face_ages([dict(face_id=scan, age_years=3.0, source="model", model="m")])
    out = FM.select(fs, who["id"], n=4, iters=100, measure_light=False)
    assert out["range"][0] == pytest.approx(day(2003, 1, 1), abs=400 * 86400)  # three years old, by the estimated age
    assert out["range"][1] >= day(2015, 6, 1)
    by = {i["face_id"]: i["dated_by"] for i in out["items"]}
    assert (
        by.get(scan) in ("age", None)
        and out["redated"] == 1
        and "date disagrees with the face" not in out["dropped"]["reasons"]
    )
    assert scan in by  # the earliest picture is wanted to span the range
    stated = FM.select(fs, who["id"], n=4, start="2010", end="2016", iters=100, measure_light=False)
    assert stated["redated"] == 0 and scan not in {i["face_id"] for i in stated["items"]}
    forced = FM.select(fs, who["id"], n=4, end="2016", use_ages=False, iters=100, measure_light=False)
    assert forced["redated"] == 0 and forced["range"][0] == pytest.approx(day(2010, 6, 1))
    only_end = FM.select(fs, who["id"], n=2, start="2012", iters=50, measure_light=False)
    assert only_end["range"][1] >= day(2015, 6, 1) and only_end["redated"] == 0
    nobody = fs.create_identity("Ivy")
    assert FM.select(fs, nobody["id"], n=3)["items"] == []


def test_an_open_range_stays_inside_the_end_or_start_that_was_given(fs):
    who = fs.create_identity("Jo")
    ids = [put(fs, f"e{i}", day(2015 + i, 6, 1), seed=i) for i in range(4)]
    fs.assign(ids, who["id"], "t")
    before = FM.select(fs, who["id"], n=2, end="2005", iters=50, measure_light=False)
    assert (
        before["items"] == [] and before["pool"] == 0
    )  # nothing before the end: not widened to the pictures there are
    after = FM.select(fs, who["id"], n=2, start="2030", iters=50, measure_light=False)
    assert after["items"] == []
    mid = FM.select(fs, who["id"], n=2, end="2016", iters=50, measure_light=False)
    assert mid["range"][0] == day(2015, 6, 1) and {i["face_id"] for i in mid["items"]} <= set(ids[:2])


def test_a_wrongly_dated_picture_is_weighed_by_its_age_not_left_out_and_dates_come_first(fs):
    who = fs.create_identity("Kit", fields=dict(birth_date="2000-01-01"))
    early = [
        put(fs, f"c{i}", day(2003 + i, 6, 1), seed=i) for i in range(2)
    ]  # two scans of the childhood, dated by their scan day below
    later = [put(fs, f"l{i}", day(2012 + i, 6, 1), seed=10 + i) for i in range(8)]
    fs.assign([*early, *later], who["id"], "t")
    ages = [dict(face_id=f, age_years=3.5 + i, source="model", model="m") for i, f in enumerate(early)]
    ages += [dict(face_id=f, age_years=12.5 + i, source="model", model="m") for i, f in enumerate(later)]
    fs.set_face_ages(ages)
    scan = put(fs, "scan", day(2020, 1, 1), seed=33)  # really about five, but dated 2020
    fs.assign([scan], who["id"], "t")
    fs.set_face_ages([dict(face_id=scan, age_years=5.0, source="model", model="m")])
    out = FM.select(fs, who["id"], n=6, start="2000", end="2024", iters=300, measure_light=False)
    by = {i["face_id"]: i for i in out["items"]}
    assert out["redated"] == 1 and "date disagrees with the face" not in out["dropped"]["reasons"]
    assert by[scan]["dated_by"] == "age" and by[scan]["taken_at"] == pytest.approx(day(2005, 1, 1), abs=60 * 86400)
    assert {early[0], early[1]} & set(by)  # childhood is covered, not only 2012 on
    assert min(i["taken_at"] for i in out["items"]) < day(2006, 1, 1)


def test_the_eye_line_is_only_a_hint_of_which_way_up():
    assert FM.quarter_turns([(400, 300), (600, 300)]) == 0
    assert FM.quarter_turns([(500, 200), (500, 400)]) == 3  # the right eye below the left: turned a quarter clockwise
    assert FM.quarter_turns([(600, 300), (400, 300)]) == 2
    assert FM.quarter_turns([(500, 400), (500, 200)]) == 1


def test_a_pick_says_how_far_to_turn_it_upright_from_what_is_stored(fs):
    who = fs.create_identity("Lu")
    ids = [put(fs, f"r{i}", day(2010 + i, 6, 1), seed=i) for i in range(3)]
    fs.assign(ids, who["id"], "t")
    image = fs.image_for_face(ids[0])
    img_id = fs.faces_of(who["id"])[0]["image_id"]
    fs.set_rotation(img_id, 3)
    fs.set_face_rotation(ids[1], 2)
    out = {i["face_id"]: i["rotate"] for i in FM.select(fs, who["id"], n=3, iters=50, measure_light=False)["items"]}
    turned = {r["id"]: r["turn"] for r in fs.faces_of(who["id"])}
    assert sorted(out.values()) == sorted(turned.values()) and 2 in out.values() and image["turn"] in (0, 3)
