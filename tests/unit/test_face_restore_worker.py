"""Unit tests for the `face-restore-blind` venv-worker (`src/stratamodels/workers/face_restore.py`)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORKERS = os.path.join(ROOT, "src", "stratamodels", "workers")


def _load_worker():
    if WORKERS not in sys.path:
        sys.path.insert(0, WORKERS)
    spec = importlib.util.spec_from_file_location("face_restore_worker", os.path.join(WORKERS, "face_restore.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["face_restore_worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_classical_modes_and_param_validation(tmp_path):
    w = _load_worker()
    w.load({"name": "face-restore-lanczos", "options": {"engine": "classical"}}, str(tmp_path))

    src = tmp_path / "in.png"
    Image.new("RGB", (128, 128), (120, 80, 60)).save(src)

    for mode, expected_size in [("passthrough", (128, 128)), ("lanczos", (256, 256)), ("denoise", (256, 256))]:
        out_path = tmp_path / f"out-{mode}.png"
        res = w.run(
            {
                "path": str(src),
                "out": str(out_path),
                "mode": mode,
                "size": 256,
                "person_id": "p1",
                "scale": 4,
            }
        )
        assert res["path"] == str(out_path)
        assert res["evidence_class"] == "observed"
        assert res["evidence_mask"] is None
        assert (res["width"], res["height"]) == expected_size
        assert os.path.isfile(out_path)

    # Default out_dir path when `out` is omitted
    res_auto = w.run({"path": str(src), "out_dir": str(tmp_path / "auto")})
    assert os.path.isfile(res_auto["path"])
    assert res_auto["evidence_class"] == "observed"

    from protocol import ParamError

    for bad in [
        {},
        {"path": str(tmp_path / "missing.png")},
        {"path": str(src), "mode": "bogus"},
        {"path": str(src), "size": 4},
        {"path": str(src), "unknown_flag": 1},
    ]:
        with pytest.raises(ParamError):
            w.run(bad)

    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ParamError, match="could not read"):
        w.open_rgb(str(corrupt))


def test_codeformer_and_gfpgan_with_fake_models(tmp_path, monkeypatch):
    w = _load_worker()
    src = tmp_path / "face.png"
    Image.new("RGB", (512, 512), (40, 120, 200)).save(src)

    class FakeTensor:
        def __init__(self, a):
            self._a = np.asarray(a, dtype=np.float32)

        def to(self, _dev):
            return self

        def squeeze(self, axis=0):
            return FakeTensor(np.squeeze(self._a, axis=axis))

        def float(self):
            return self

        def cpu(self):
            return self

        def clamp(self, lo, hi):
            return FakeTensor(np.clip(self._a, lo, hi))

        def numpy(self):
            return self._a

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda d: d,
        from_numpy=lambda arr: FakeTensor(arr),
        no_grad=lambda: _NoGrad(),
        load=lambda _p, map_location="cpu": {"params_ema": {"w": 1}},
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # CodeFormer fake repo + checkpoint resolved relative to models_dir
    models_dir = tmp_path / "models"
    repo = models_dir / "src" / "codeformer"
    (repo / "basicsr" / "archs").mkdir(parents=True)
    (repo / "basicsr" / "__init__.py").write_text("")
    (repo / "basicsr" / "archs" / "__init__.py").write_text("")
    (repo / "basicsr" / "archs" / "codeformer_arch.py").write_text(
        "class CodeFormer:\n"
        "    def __init__(self, **kw): self.kw = kw\n"
        "    def load_state_dict(self, s, strict=True): self.state = (s, strict)\n"
        "    def eval(self): return self\n"
        "    def to(self, dev): return self\n"
        "    def __call__(self, x, w=0.5, adain=True):\n"
        "        self.last_w = w\n"
        "        return (x,)\n"
    )
    cf_ckpt = models_dir / "face-restore" / "codeformer.pth"
    cf_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cf_ckpt.write_bytes(b"ckpt")

    w.load(
        {
            "name": "CodeFormer",
            "options": {
                "engine": "codeformer",
                "repo": "src/codeformer",
                "checkpoint": "face-restore/codeformer.pth",
                "device": "cpu",
            },
        },
        str(models_dir),
    )
    cf_out = tmp_path / "cf.png"
    res_cf = w.run({"path": str(src), "out": str(cf_out), "w": 0.75})
    assert res_cf["evidence_class"] == "synthesised"
    assert res_cf["engine"] == "codeformer"
    assert (res_cf["width"], res_cf["height"]) == (512, 512)
    assert os.path.isfile(cf_out)

    from protocol import ParamError

    with pytest.raises(ParamError, match="must be in"):
        w.run({"path": str(src), "w": 1.5})

    # GFPGAN fake module + checkpoint resolved relative to models_dir
    class FakeGFPGANer:
        def __init__(self, **kw):
            self.kw = kw

        def enhance(self, bgr, has_aligned=True, only_center_face=True, paste_back=False, weight=0.5):
            assert has_aligned is True and paste_back is False
            return [bgr], [bgr], bgr

    monkeypatch.setitem(sys.modules, "gfpgan", types.SimpleNamespace(GFPGANer=FakeGFPGANer))
    gfp_ckpt = models_dir / "face-restore" / "GFPGANv1.4.pth"
    gfp_ckpt.write_bytes(b"ckpt")

    w.load(
        {
            "name": "GFPGAN v1.4",
            "options": {"engine": "gfpgan", "checkpoint": "face-restore/GFPGANv1.4.pth", "device": "cpu"},
        },
        str(models_dir),
    )
    gfp_out = tmp_path / "gfp.png"
    res_gfp = w.run({"path": str(src), "out": str(gfp_out), "weight": 0.4})
    assert res_gfp["evidence_class"] == "synthesised"
    assert res_gfp["engine"] == "gfpgan"
    assert (res_gfp["width"], res_gfp["height"]) == (512, 512)
    assert os.path.isfile(gfp_out)

    with pytest.raises(RuntimeError, match="unknown face-restore engine"):
        w.load({"options": {"engine": "nope"}}, str(models_dir))
