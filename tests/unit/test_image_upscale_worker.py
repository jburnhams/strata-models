"""Unit tests for the standalone `image_upscale` venv-worker (`role = "upscale"`, `realplksr-nomos`)."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from stratamodels import registry


def _load_worker():
    workers_dir = Path(__file__).resolve().parents[2] / "src" / "stratamodels" / "workers"
    if str(workers_dir) not in sys.path:
        sys.path.insert(0, str(workers_dir))
    spec = importlib.util.spec_from_file_location("image_upscale", workers_dir / "image_upscale.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr.astype(np.float32)

    def permute(self, *dims: int) -> _FakeTensor:
        return _FakeTensor(np.transpose(self.arr, dims))

    def unsqueeze(self, axis: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self.arr, axis=axis))

    def squeeze(self, axis: int) -> _FakeTensor:
        return _FakeTensor(np.squeeze(self.arr, axis=axis))

    def to(self, _device: str) -> _FakeTensor:
        return self

    def half(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def clamp(self, lo: float, hi: float) -> _FakeTensor:
        return _FakeTensor(np.clip(self.arr, lo, hi))

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


class _FakeModel:
    def __init__(self, scale: int = 2, supports_half: bool = True) -> None:
        self.scale = scale
        self.supports_half = supports_half

    def eval(self) -> _FakeModel:
        return self

    def to(self, _device: str) -> _FakeModel:
        return self

    def half(self) -> _FakeModel:
        return self

    def __call__(self, t: _FakeTensor) -> _FakeTensor:
        # t is (1, C, H, W) -> repeat H and W by scale
        out = np.repeat(np.repeat(t.arr, self.scale, axis=2), self.scale, axis=3)
        return _FakeTensor(out)


def _install_fake_torch_spandrel(
    monkeypatch: pytest.MonkeyPatch, *, cuda: bool = True, supports_half: bool = True, scale: int = 2
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)  # type: ignore[attr-defined]
    fake_torch.no_grad = nullcontext  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]

    fake_spandrel = types.ModuleType("spandrel")

    class _Loader:
        def load_from_file(self, _path: str) -> _FakeModel:
            return _FakeModel(scale=scale, supports_half=supports_half)

    fake_spandrel.ModelLoader = _Loader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)


def test_realplksr_nomos_wired_to_image_upscale_worker() -> None:
    models = registry.Registry.load().models
    m = models["realplksr-nomos"]
    assert m.runtime == "venv-worker"
    assert "upscale" in m.roles
    assert m.options["worker"] == "image_upscale"
    assert m.options["venv"] == "video"


def test_image_upscale_worker_load_and_tiled_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_worker()
    _install_fake_torch_spandrel(monkeypatch, cuda=True, supports_half=True, scale=2)

    weights_dir = tmp_path / "spandrel"
    weights_dir.mkdir()
    weights = weights_dir / "fake.pth"
    weights.write_bytes(b"weights")

    # Missing file name & missing weights errors
    with pytest.raises(RuntimeError, match="names no spandrel weights file"):
        mod.load({"key": "bad", "options": {}}, str(tmp_path))
    with pytest.raises(RuntimeError, match="spandrel weights not found"):
        mod.load({"key": "bad", "options": {"file": "missing.pth"}}, str(tmp_path))

    info = mod.load({"key": "realplksr-nomos", "options": {"file": "fake.pth", "tile": 64, "pad": 4}}, str(tmp_path))
    assert info == {"model": "realplksr-nomos", "scale": 2, "device": "cuda", "half": True}

    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    Image.new("RGB", (80, 70), (90, 130, 170)).save(src)

    # Multi-tile upscale (80x70 with tile=64 exercises 2x2 tiles with pad=4)
    res = mod.run({"image": str(src), "out": str(dst)})
    assert res["path"] == str(dst)
    assert (res["width"], res["height"], res["scale"]) == (160, 140, 2)
    assert dst.is_file()

    # Default output in supplied `out_dir` + optional target resize
    gen_dir = tmp_path / "generated"
    res_rs: dict[str, Any] = mod.run({"image": str(src), "out_dir": str(gen_dir), "width": 100, "height": 88})
    assert (res_rs["width"], res_rs["height"]) == (100, 88)
    out_gen = Path(res_rs["path"])
    assert out_gen.parent == gen_dir
    assert out_gen.is_file()
    with Image.open(out_gen) as im:
        assert im.size == (100, 88)

    # Fallback temp file when neither out nor out_dir supplied
    res_tmp: dict[str, Any] = mod.run({"image": str(src)})
    out_tmp = Path(res_tmp["path"])
    assert out_tmp.is_file()
    out_tmp.unlink()

    # Validation errors (all reported as ParamError so model stays loaded)
    with pytest.raises(mod.ParamError, match="no such image"):
        mod.run({"image": str(tmp_path / "missing.png")})
    with pytest.raises(mod.ParamError, match="both width and height"):
        mod.run({"image": str(src), "width": 50})
    with pytest.raises(mod.ParamError, match="must be positive"):
        mod.run({"image": str(src), "width": 0, "height": 50})
    with pytest.raises(mod.ParamError, match="must be an integer"):
        mod.run({"image": str(src), "tile": None})
    with pytest.raises(mod.ParamError, match="not bool"):
        mod.run({"image": str(src), "tile": True})
