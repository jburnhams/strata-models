"""Unit tests for workers/face_judge.py (AdaFace alignment, preprocessing, batching, error handling)."""

import importlib.util
import os
import sys

import numpy as np
import pytest
from PIL import Image


def _load_worker():
    workers_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "src",
        "stratamodels",
        "workers",
    )
    if workers_dir not in sys.path:
        sys.path.insert(0, workers_dir)
    spec = importlib.util.spec_from_file_location("face_judge_worker", os.path.join(workers_dir, "face_judge.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_estimate_similarity_recovers_scale_rotation_and_translation():
    w = _load_worker()
    dst = np.array(w.ARCFACE_DST, dtype=np.float64)
    # Apply a known 2x scale + 15 deg rotation + translation to construct source landmarks
    theta = np.deg2rad(15.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    src = (dst @ rot.T) * 2.0 + np.array([120.0, 80.0])
    mat = w.estimate_similarity(src, dst)
    assert mat.shape == (2, 3)
    src_h = np.hstack([src, np.ones((5, 1))])
    mapped = src_h @ mat.T
    assert np.allclose(mapped, dst, atol=1e-3)

    with pytest.raises(ValueError, match="degenerate"):
        w.estimate_similarity(np.zeros((5, 2)), dst)


def test_align_face_and_to_tensor_bgr_normalisation():
    w = _load_worker()
    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # pure blue in BGR -> +1.0 on channel 0, -1.0 on channels 1, 2
    crop_kps = w.align_face(bgr, kps=[[70, 80], [130, 80], [100, 110], [80, 140], [120, 140]])
    assert crop_kps.shape == (112, 112, 3)
    crop_box = w.align_face(bgr, box=[50, 50, 150, 150])
    assert crop_box.shape == (112, 112, 3)
    crop_full = w.align_face(bgr)
    assert crop_full.shape == (112, 112, 3)

    t = w.to_tensor([crop_box, crop_full])
    assert t.shape == (2, 3, 112, 112)
    assert t.dtype == np.float32
    assert float(t[0, 0].mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(t[0, 1].mean()) == pytest.approx(-1.0, abs=1e-5)


def test_run_validates_params_and_batches_embeddings(tmp_path, monkeypatch):
    w = _load_worker()
    p = tmp_path / "face.png"
    Image.new("RGB", (160, 160), (20, 40, 200)).save(p)

    calls = []

    def fake_embed(crops):
        calls.append(len(crops))
        return [([1.0, 0.0, 0.0, 0.0], 23.5 + i) for i in range(len(crops))]

    monkeypatch.setattr(w, "embed_batch", fake_embed)
    monkeypatch.setitem(w.M, "name", "adaface-ir101-webface12m")
    monkeypatch.setitem(w.M, "device", "cpu")
    monkeypatch.setattr(w, "BATCH", 2)

    out = w.run(
        {
            "items": [
                {"path": str(p), "kps": [[50, 60], [110, 60], [80, 90], [60, 120], [100, 120]]},
                {"path": str(p), "box": [30, 30, 130, 130]},
                {"path": str(p)},
            ]
        }
    )
    assert calls == [2, 1]
    assert out["dim"] == 4
    assert len(out["items"]) == 3
    assert out["items"][0] == {"embedding": [1.0, 0.0, 0.0, 0.0], "norm": 23.5}

    # Single-path form sent by evals/core.py::score_params
    single = w.run({"path": str(p), "box": [30, 30, 130, 130]})
    assert single["dim"] == 4 and len(single["items"]) == 1

    # Interleaved paths decode each file once and preserve original item order
    p2 = tmp_path / "b.png"
    Image.new("RGB", (160, 160), (200, 40, 20)).save(p2)
    reads = []
    real_read = w.read_bgr

    def _counting_read(path):
        reads.append(path)
        return real_read(path)

    monkeypatch.setattr(w, "read_bgr", _counting_read)
    monkeypatch.setattr(w, "embed_batch", lambda batch: [([float(c[0, 0, 0])], 1.0) for c in batch])
    interleaved = w.run({"items": [{"path": str(p)}, {"path": str(p2)}, {"path": str(p)}]})
    assert len(reads) == 2
    vals = [it["embedding"][0] for it in interleaved["items"]]
    assert vals[0] == vals[2] and vals[0] != vals[1]

    from protocol import ParamError

    for bad in [
        {"items": []},
        {},
        {"items": [{"path": str(tmp_path / "missing.png")}]},
        {"items": [{"path": str(p), "kps": [[1, 2]]}]},
        {"items": [{"path": str(p), "box": [1, 2]}]},
        {"items": [{"path": str(p)}], "extra": 1},
    ]:
        with pytest.raises(ParamError):
            w.run(bad)

    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ParamError, match="could not read"):
        w.read_bgr(str(corrupt))


def test_load_and_embed_batch_with_fake_model(tmp_path, monkeypatch):
    import types

    w = _load_worker()

    class FakeArr:
        def __init__(self, a):
            self._a = np.asarray(a, dtype=np.float32)

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._a

        def to(self, _dev):
            return self

    class FakeNet:
        def __init__(self):
            self.loaded = None

        def load_state_dict(self, state, strict=True):
            self.loaded = (state, strict)

        def eval(self):
            return self

        def to(self, _dev):
            return self

        def __call__(self, x):
            n = x._a.shape[0]
            return FakeArr([[3.0, 4.0]] * n), FakeArr([[21.5]] * n)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.load = lambda *_a, **_kw: {"state_dict": {"model.w": 1, "head.b": 2}}  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda a: FakeArr(a)  # type: ignore[attr-defined]
    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_net_mod = types.ModuleType("net")
    fake_net_mod.build_model = lambda _arch: FakeNet()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "net", fake_net_mod)

    with pytest.raises(RuntimeError, match="AdaFace repo not found"):
        w.load({"key": "adaface", "options": {}}, str(tmp_path))

    repo = tmp_path / "src" / "adaface"
    repo.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="AdaFace checkpoint not found"):
        w.load({"key": "adaface", "options": {}}, str(tmp_path))

    ckpt = tmp_path / "adaface" / "adaface_ir101_webface12m.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"stub")

    info = w.load({"key": "adaface-ir101", "options": {"arch": "ir_101"}}, str(tmp_path))
    assert info == {"device": "cpu", "arch": "ir_101"}
    out = w.embed_batch([np.zeros((112, 112, 3), dtype=np.uint8)])
    assert out[0][0] == pytest.approx([0.6, 0.8])
    assert out[0][1] == pytest.approx(21.5)
