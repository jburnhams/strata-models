"""Unit tests for workers/level.py (GeoCalib mocked): the sign of the turn, the list form and the errors."""

from __future__ import annotations

import math
import os
import sys
import types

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


class _Value:
    def __init__(self, v):
        self.v = v

    def reshape(self, *_):
        return [self.v]


class _Net:
    def calibrate(self, img):
        gravity = types.SimpleNamespace(roll=_Value(math.radians(2.0)))
        return {"gravity": gravity, "roll_uncertainty": _Value(math.radians(0.5))}


def test_level_turn_is_the_roll_undone_and_bad_pictures(tmp_path, monkeypatch):
    from protocol import ParamError

    from stratamodels.workers import level

    class _Tensor:
        def to(self, device):
            return self

    def image(path):
        try:
            Image.open(path).close()
        except OSError as e:
            raise level.ParamError(str(e)) from e
        return _Tensor()

    monkeypatch.setattr(level, "_image", image)
    monkeypatch.setitem(level.M, "net", _Net())
    monkeypatch.setitem(level.M, "device", "cpu")
    p = str(tmp_path / "a.png")
    Image.new("RGB", (64, 48)).save(p)

    one = level.run({"path": p})
    assert one == {"roll": 2.0, "roll_uncertainty": 0.5, "turn": -2.0}
    many = level.run({"paths": [p, str(tmp_path / "missing.png")]})["items"]
    assert many[0] == one and "error" in many[1]
    for bad in ({}, {"paths": "a"}, {"paths": [""]}, {"paths": [p] * 501}):
        with pytest.raises(ParamError):
            level.run(bad)


def test_level_needs_its_weights(tmp_path, monkeypatch):
    from stratamodels.workers import level

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    geocalib = types.ModuleType("geocalib")
    geocalib.GeoCalib = object
    monkeypatch.setitem(sys.modules, "geocalib", geocalib)
    with pytest.raises(RuntimeError, match="setup_worker_venv.sh geocalib"):
        level.load({}, str(tmp_path))


def test_level_loads_reads_upright_and_measures(tmp_path, monkeypatch):
    from protocol import ParamError

    from stratamodels.workers import level

    class _Tensor:
        def __init__(self, a):
            self.a = a

        def permute(self, *order):
            return _Tensor(self.a.transpose(order))

        def float(self):
            return _Tensor(self.a.astype("float32"))

        def __truediv__(self, v):
            return _Tensor(self.a / v)

        def to(self, device):
            return self

    class _GeoCalib(_Net):
        def __init__(self, weights):
            self.weights = weights

        def to(self, device):
            return self

        def eval(self):
            return self

    torch = types.ModuleType("torch")
    torch.from_numpy = _Tensor
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    geocalib = types.ModuleType("geocalib")
    geocalib.GeoCalib = _GeoCalib
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "geocalib", geocalib)
    monkeypatch.setattr(level, "M", {})
    (tmp_path / "geocalib").mkdir()
    (tmp_path / "geocalib" / "pinhole.tar").write_bytes(b"w")

    assert level.load({}, str(tmp_path)) == {"device": "cpu"}
    im = Image.new("RGB", (40, 20))
    exif = im.getexif()
    exif[274] = 6  # turned a quarter by its EXIF orientation
    im.save(tmp_path / "a.jpg", exif=exif)
    assert level._image(str(tmp_path / "a.jpg")).a.shape == (3, 40, 20)
    assert level.run({"path": str(tmp_path / "a.jpg")})["turn"] == -2.0
    with pytest.raises(ParamError):
        level.run({"path": str(tmp_path / "none.jpg")})
