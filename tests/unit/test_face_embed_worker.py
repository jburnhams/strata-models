"""workers/face_embed.py (several recognisers behind one answer shape) and the face-recognition dataset builder's picking."""

import importlib.util
import os
import random
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(path, name):
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _worker():
    return _load(os.path.join(ROOT, "src", "stratamodels", "workers", "face_embed.py"), "face_embed_worker")


def test_onnx_tensor_is_rgb_scaled_to_minus_one_one():
    w = _worker()
    bgr = np.zeros((1, 112, 112, 3), np.uint8)
    bgr[..., 0], bgr[..., 2] = 255, 0  # blue only, in BGR
    t = w.onnx_tensor(list(bgr))
    assert t.shape == (1, 3, 112, 112) and t.dtype == np.float32
    assert np.allclose(t[0, 2], 1.0) and np.allclose(t[0, 0], -1.0)  # blue lands in the last RGB plane


def test_run_answers_faces_the_metrics_read(tmp_path, monkeypatch):
    w = _worker()
    p = tmp_path / "face.png"
    Image.new("RGB", (160, 160), (20, 40, 200)).save(p)
    monkeypatch.setitem(w.M, "engine", "onnx")
    monkeypatch.setitem(w.M, "name", "fake")
    monkeypatch.setitem(w.M, "device", "cpu")
    monkeypatch.setattr(w, "embed_onnx", lambda crops: [([1.0, 0.0], None) for _ in crops])
    one = w.run({"path": str(p), "box": [30, 30, 130, 130]})
    assert one["faces"] == [dict(bbox=[30, 30, 130, 130], embedding=[1.0, 0.0])] and one["model"] == "fake"
    many = w.run({"items": [{"path": str(p), "box": [30, 30, 130, 130]}, {"path": str(p)}]})
    assert [len(i["faces"]) for i in many["items"]] == [1, 1] and "bbox" not in many["items"][1]["faces"][0]
    monkeypatch.setitem(w.M, "engine", "adaface")
    monkeypatch.setattr(w.FJ, "embed_batch", lambda crops: [([0.0, 1.0], 20.5) for _ in crops])
    ada = w.run({"path": str(p), "box": [30, 30, 130, 130]})
    assert ada["faces"][0]["norm"] == 20.5 and ada["faces"][0]["embedding"] == [0.0, 1.0]


def test_dataset_builder_keeps_one_sharp_face_per_day_over_the_bar():
    b = _load(os.path.join(ROOT, "scripts", "evals", "face_recognition_dataset.py"), "face_recognition_dataset")
    day = 1_600_000_000.0
    kps = [[1, 1]] * 5

    def f(i, image, taken, iod, det=0.9, k=kps):
        return dict(id=i, image_id=image, taken_at=taken, iod_px=iod, det_score=det, kps=k)

    faces = [
        f(1, 10, day, 30),
        f(2, 11, day + 3600, 60),  # same day, larger
        f(3, 12, day + 86400 * 3, 25),
        f(4, 13, day + 86400 * 5, 90, det=0.5),  # under the detector bar
        f(5, 14, day + 86400 * 7, 10),  # under the size bar
        f(6, 15, None, 40),
        f(7, 16, day + 86400 * 9, 40, k=[]),  # no landmarks
    ]
    got = b.pick_faces(faces, per_person=10, min_det=0.7, min_iod=20.0, rng=random.Random(1))
    assert sorted(g["id"] for g in got) == [2, 3, 6]
    assert len(b.pick_faces(faces, per_person=2, min_det=0.7, min_iod=20.0, rng=random.Random(1))) == 2
    # the harder set: no large faces, and only those a person confirmed
    small = b.pick_faces(faces, per_person=10, min_det=0.7, min_iod=20.0, rng=random.Random(1), max_iod=40)
    assert sorted(g["id"] for g in small) == [1, 3]  # face 2, the larger of its day, is out
    marked = [
        dict(f, decided_by="human" if f["id"] in (2, 3, 6) else "auto", decided_app="a" if f["id"] in (2, 3) else "b")
        for f in faces
    ]
    only = b.pick_faces(marked, per_person=10, min_det=0.7, min_iod=20.0, rng=random.Random(1), human_only=True)
    assert sorted(g["id"] for g in only) == [2, 3, 6]
    narrowed = b.pick_faces(
        marked, per_person=10, min_det=0.7, min_iod=20.0, rng=random.Random(1), decided_in=frozenset({"a"})
    )
    assert sorted(g["id"] for g in narrowed) == [2, 3]  # decided in app a only
    assert [b.iod_bin(x) for x in (None, 10, 30, 50, 120)] == [
        "iod_unknown",
        "iod_lt20",
        "iod_20_40",
        "iod_40_80",
        "iod_gt80",
    ]


def test_dataset_builder_refuses_human_only_from_a_service_that_does_not_say_who_decided(monkeypatch):
    b = _load(os.path.join(ROOT, "scripts", "evals", "face_recognition_dataset.py"), "face_recognition_dataset")

    def get(url, path):
        if path.startswith("/api/identities?"):
            return {"items": [{"id": 1, "faces": 20, "fields": {}}]}
        return {
            "items": [{"id": 5, "image_id": 1, "iod_px": 50, "det_score": 0.9, "kps": [[1, 2]], "box": [0, 0, 1, 1]}]
        }

    monkeypatch.setattr(b, "_get", get)
    kw = dict(people=1, per_person=5, min_faces=1, min_det=0.5, min_iod=10.0, seed=1)
    with pytest.raises(SystemExit, match="decided_by"):
        b.collect("http://x", human_only=True, **kw)
