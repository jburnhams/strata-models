"""Unit tests for workers/face_age.py (all three engines mocked) and F7 age eval metrics."""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

WORKERS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "src",
    "stratamodels",
    "workers",
)
if WORKERS_DIR not in sys.path:
    sys.path.insert(0, WORKERS_DIR)


def _sample_img(tmp_path, name="face.png", size=(200, 200)):
    p = str(tmp_path / name)
    Image.new("RGB", size, (150, 120, 100)).save(p)
    return p


def test_face_age_crop_align_and_tta_helpers(tmp_path):
    from protocol import ParamError

    from stratamodels.workers import face_age

    assert face_age._resolve_path(None, str(tmp_path), "a/b.pth") == os.path.join(str(tmp_path), "a/b.pth")
    abs_p = os.path.abspath(str(tmp_path / "x.pth"))
    assert face_age._resolve_path(abs_p, str(tmp_path), "a/b.pth") == abs_p

    p = _sample_img(tmp_path)
    bgr = face_age._read_bgr(p)
    assert bgr.shape == (200, 200, 3)
    with pytest.raises(ParamError):
        face_age._read_bgr(str(tmp_path / "missing.png"))

    crop = face_age._crop_box(bgr, [80, 50, 120, 90], margin=0.25)
    assert crop.shape == (60, 60, 3)
    assert face_age._crop_box(bgr, None).shape == (200, 200, 3)

    body = face_age._estimate_body_crop(bgr, [80, 50, 120, 90])
    assert body is not None and body.shape[0] > 60 and body.shape[1] > 60
    assert face_age._estimate_body_crop(bgr, None) is None

    # 5-point similarity + alignment
    kps = [[90.0, 65.0], [110.0, 65.0], [100.0, 75.0], [92.0, 85.0], [108.0, 85.0]]
    mat = face_age._estimate_similarity(kps, face_age.ARCFACE_DST)
    assert mat.shape == (2, 3)
    with pytest.raises(ValueError, match="2D points"):
        face_age._estimate_similarity([[0.0, 0.0]], [[0.0, 0.0]])
    with pytest.raises(ValueError, match="degenerate"):
        face_age._estimate_similarity([[5.0, 5.0]] * 5, face_age.ARCFACE_DST)

    aligned_kps = face_age._align_112(bgr, kps=kps, scale_jitter=0.95)
    assert aligned_kps.shape == (112, 112, 3)
    aligned_box = face_age._align_112(bgr, box=[80, 50, 120, 90])
    assert aligned_box.shape == (112, 112, 3)

    c96 = face_age._insightface_crop_96(bgr, box=[80, 50, 120, 90])
    assert c96.shape == (96, 96, 3)
    assert face_age._insightface_crop_96(bgr, box=None).shape == (96, 96, 3)

    assert len(face_age._tta_specs(1)) == 1
    assert len(face_age._tta_specs(5)) == 5
    assert len(face_age._tta_specs(99)) == 5


def test_face_age_insightface_engine_mocked(tmp_path, monkeypatch):
    from protocol import ParamError

    from stratamodels.workers import face_age

    weights = tmp_path / "genderage.onnx"
    weights.write_bytes(b"fake")

    class FakeInput:
        name = "data"

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path

        def get_inputs(self):
            return [FakeInput()]

        def run(self, _out, feeds):
            assert feeds["data"].shape == (1, 3, 96, 96)
            return [np.array([[0.1, 0.9, 0.345]], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=FakeSession))
    face_age.load(
        {"key": "insightface-genderage", "options": {"engine": "insightface", "weights": str(weights)}}, str(tmp_path)
    )
    p = _sample_img(tmp_path)
    res = face_age.run({"path": p, "box": [60, 50, 140, 130], "tta": 2})
    assert res["age"] == pytest.approx(34.5)
    assert res["gender"] == "male"
    assert res["engine"] == "insightface"
    assert len(res["ages"]) == 2

    with pytest.raises(ParamError):
        face_age.run({})
    with pytest.raises(RuntimeError, match="not found"):
        face_age.load({"options": {"engine": "insightface", "weights": str(tmp_path / "nope.onnx")}}, str(tmp_path))
    with pytest.raises(RuntimeError, match="unknown face-age engine"):
        face_age.load({"options": {"engine": "bogus"}}, str(tmp_path))


def test_face_age_fahr_and_mivolo_engines_mocked(tmp_path, monkeypatch):
    from stratamodels.workers import face_age

    class FakeTensor:
        def __init__(self, data):
            self.arr = np.asarray(data, dtype=np.float32)

        def to(self, *args, **kwargs):
            return self

        def view(self, *shape):
            return FakeTensor(self.arr.reshape(*shape))

        def __sub__(self, other):
            return FakeTensor(self.arr - other.arr)

        def __truediv__(self, other):
            return FakeTensor(self.arr / other.arr)

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def reshape(self, *shape):
            return FakeTensor(self.arr.reshape(*shape))

        def tolist(self):
            return self.arr.tolist()

        def item(self):
            return float(self.arr.reshape(-1)[0])

        def __getitem__(self, idx):
            return FakeTensor(self.arr[idx])

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = types.SimpleNamespace(
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        load=lambda p, map_location=None, weights_only=True: {"model_state_dict": {"w": 1}},
        tensor=lambda d, device=None: FakeTensor(d),
        from_numpy=lambda a: FakeTensor(a),
        inference_mode=lambda: _NoGrad(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 1. FAHR-FaceAge
    fahr_w = tmp_path / "fahr.pth"
    fahr_w.write_bytes(b"fake")

    class FakeFahrNet:
        def load_state_dict(self, state, strict=True):
            assert state == {"w": 1}

        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, pixels):
            n = pixels.arr.shape[0]
            return types.SimpleNamespace(age_output=FakeTensor([28.0 + i * 0.5 for i in range(n)]))

    monkeypatch.setattr(face_age, "_build_fahr_model", lambda: FakeFahrNet())
    face_age.load({"key": "fahr-faceage", "options": {"engine": "fahr", "weights": str(fahr_w)}}, str(tmp_path))
    p = _sample_img(tmp_path)
    res_f = face_age.run({"path": p, "box": [60, 50, 140, 130], "tta": 3})
    assert res_f["engine"] == "fahr"
    assert res_f["age"] == pytest.approx(28.5)
    assert res_f["age_std"] > 0.0

    with pytest.raises(RuntimeError, match="not found"):
        face_age.load({"options": {"engine": "fahr", "weights": str(tmp_path / "nope.pth")}}, str(tmp_path))

    # 2. MiVOLO v2
    class FakeMivoloNet:
        dtype = "fp32"

        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, faces_input=None, body_input=None):
            n = faces_input.arr.shape[0]
            return types.SimpleNamespace(
                age_output=FakeTensor([7.2 + 0.1 * i for i in range(n)]),
                gender_class_idx=FakeTensor([1]),
            )

    class FakeProc:
        def __call__(self, images=None):
            return {"pixel_values": FakeTensor(np.zeros((len(images), 3, 8, 8), dtype=np.float32))}

    fake_transformers = types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(
            from_pretrained=lambda repo, trust_remote_code=True: types.SimpleNamespace(
                gender_id2label={0: "male", 1: "female"}
            )
        ),
        AutoModelForImageClassification=types.SimpleNamespace(
            from_pretrained=lambda repo, trust_remote_code=True, torch_dtype=None: FakeMivoloNet()
        ),
        AutoImageProcessor=types.SimpleNamespace(from_pretrained=lambda repo, trust_remote_code=True: FakeProc()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    face_age.load({"key": "mivolo-v2", "options": {"engine": "mivolo", "repo": "iitolstykh/mivolo_v2"}}, str(tmp_path))
    res_m = face_age.run({"path": p, "box": [60, 50, 140, 130], "tta": 2, "use_body": True})
    assert res_m["engine"] == "mivolo"
    assert res_m["age"] == pytest.approx(7.25)
    assert res_m["gender"] == "female"

    # Batch items mode decodes each distinct path once and returns per-item results
    batch = face_age.run({"items": [{"path": p, "box": [60, 50, 140, 130]}, {"path": p, "box": [20, 20, 100, 100]}]})
    assert len(batch["items"]) == 2
    assert batch["model"] == "mivolo-v2"
    from protocol import ParamError

    with pytest.raises(ParamError):
        face_age.run({"items": [{}]})


def test_face_age_eval_metrics():
    from stratamodels.evals import metrics as M

    item = {"reference": {"age": 10.0}}
    out = {"age": 12.5, "age_std": 0.4}
    assert M.METRICS["age_mae"].score(item, out, None) == pytest.approx(2.5)
    assert M.METRICS["age_abs_bias"].dataset([item, item], [(out, None), (out, None)]) == pytest.approx(2.5)
    assert M.METRICS["age_within_3"].score(item, out, None) is True
    assert M.METRICS["age_within_5"].score(item, out, None) is True
    assert M.METRICS["age_tta_std"].score(item, out, None) == pytest.approx(0.4)

    out_far = {"age": 4.0, "age_std": 1.2}
    assert M.METRICS["age_mae"].score(item, out_far, None) == pytest.approx(6.0)
    # Signed errors +2.5 and -6.0 average to -1.75 -> |bias| = 1.75
    assert M.METRICS["age_abs_bias"].dataset([item, item], [(out, None), (out_far, None)]) == pytest.approx(1.75)
    assert M.METRICS["age_within_3"].score(item, out_far, None) is False
    assert M.METRICS["age_within_5"].score(item, out_far, None) is False

    # Failed jobs return None for mean MAE, False for binary tolerance metrics when ground truth exists,
    # and None when ground truth is absent.
    assert M.METRICS["age_mae"].score(item, None, "boom") is None
    assert M.METRICS["age_within_3"].score(item, None, "boom") is False
    assert M.METRICS["age_within_5"].score(item, None, "boom") is False
    assert M.METRICS["age_within_3"].score({}, None, "boom") is None
