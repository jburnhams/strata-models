"""Which way up a picture is (faces/orientation.py): the eye-line candidates, the head's decision, its fit, and the store's list of pictures to look at."""

import numpy as np

from stratamodels.faces import orientation as O
from stratamodels.faces.store import FaceStore
from stratamodels.store import memory_store


def face(k, x=0):
    return dict(
        bbox=[x, 10, x + 40, 60],
        det_score=0.9,
        kps=[[1, 2]],
        pose=[0, 0, 0],
        embedding=[1.0 if i == k else 0.0 for i in range(512)],
    )


def eyes(angle_deg):
    a = np.radians(angle_deg)
    return [[100.0, 100.0], [100.0 + 40 * np.cos(a), 100.0 + 40 * np.sin(a)], [120, 130], [105, 150], [135, 150]]


def test_eye_line_says_a_quarter_turn_only_when_it_is_near_one():
    assert O.quarter_turns(eyes(0)) == 0 and O.quarter_turns(eyes(10)) == 0
    assert (
        O.quarter_turns(eyes(90)) == 3
    )  # the right eye below the left: lying a quarter turn clockwise, so a quarter turn back
    assert O.quarter_turns(eyes(180)) == 2 and O.quarter_turns(eyes(-90)) == 1
    assert O.quarter_turns(eyes(45)) is None  # a tilt, not a side


def test_a_picture_is_a_candidate_only_when_all_its_faces_agree():
    assert O.candidate_turns([dict(kps=eyes(90)), dict(kps=eyes(95))]) == 3
    assert O.candidate_turns([dict(kps=eyes(90)), dict(kps=eyes(0))]) == 0  # one upright face: the picture is upright
    assert O.candidate_turns([dict(kps=eyes(90)), dict(kps=eyes(-90))]) == 0
    assert O.candidate_turns([dict(kps=eyes(60)), dict(kps=eyes(30))]) == 0  # tilts say nothing
    assert O.candidate_turns([dict(kps=[[1, 2]]), dict(kps=None), dict()]) == 0 and O.candidate_turns([]) == 0


def test_fit_learns_which_way_up_and_decide_turns_only_with_a_margin():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 16))
    four = np.stack([base + 3 * np.eye(16)[r] for r in range(4)], 1)  # each turn leaves its own mark on the embedding
    h = O.fit(four, lam=1e-3, iters=300)
    odds = O.upright_odds(four[:, 0], h)
    assert odds.mean() > 0.8
    sideways = np.roll(
        np.asarray(four[0]), -3, axis=0
    )  # the picture as given lies 3 turns off: variant r shows turn (r + 3) % 4
    turns, gain = O.decide(sideways, h)
    assert turns == 1 and gain > 0.3 and O.confident(turns, gain)
    turns, gain = O.decide(four[1], h)
    assert (turns, round(gain, 3)) == (0, 0.0) and not O.confident(turns, gain)
    assert not O.confident(2, 0.1)


def test_the_shipped_head_loads():
    h = O.head()
    assert h["model"] == "clip-vit-b-32" and h["W"].shape == (512, 4) and h["mu"].shape == (512,)
    assert O.upright_odds(np.zeros((2, 512)), h).shape == (2,)


def test_the_store_lists_unchecked_pictures_whose_faces_all_lie_on_their_side(clock):
    fs = FaceStore(memory_store(clock).engine, clock=clock)

    def put(ref, angles, medium="m.webp"):
        faces = [dict(face(1, x=10 * i), kps=eyes(a)) for i, a in enumerate(angles)]
        return fs.save_image(
            app="a", ref=ref, faces=faces, model="m", path=f"/p/{ref}.jpg", width=10, height=10, medium=medium
        )

    side, upright, mixed, nocopy, done = (
        put("1", [90]),
        put("2", [0]),
        put("3", [90, 0]),
        put("4", [90], medium=None),
        put("5", [180, 175]),
    )
    fs.set_rotation(done["id"], 0, source="auto")
    found, last = fs.rotation_candidates()
    assert [(c["image_id"], c["turns"]) for c in found] == [(side["id"], 3)] and last == mixed[
        "id"
    ]  # the last unchecked picture with a copy
    again, _ = fs.rotation_candidates(recheck=True)
    assert {c["image_id"] for c in again} == {
        side["id"],
        done["id"],
    }  # an automatic "upright" is looked at again on request
    assert (
        fs.rotation_candidates(after=last)[0] == []
        and fs.rotation_candidates(after=0, limit=1)[0][0]["image_id"] == side["id"]
    )
    assert {c["image_id"] for c in found} == {side["id"]} and {c["image_id"] for c in again} == {
        side["id"],
        done["id"],
    }  # not the upright, mixed or copy-less pictures
    assert {upright["id"], mixed["id"], nocopy["id"]}.isdisjoint({c["image_id"] for c in found})
