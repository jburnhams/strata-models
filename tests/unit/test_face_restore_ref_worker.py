"""Unit tests for the `face-restore-ref` venv-worker (`src/stratamodels/workers/face_restore_ref.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORKERS = os.path.join(ROOT, "src", "stratamodels", "workers")


def _load_worker():
    if WORKERS not in sys.path:
        sys.path.insert(0, WORKERS)
    spec = importlib.util.spec_from_file_location(
        "face_restore_ref_worker", os.path.join(WORKERS, "face_restore_ref.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["face_restore_ref_worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c5_blend_evidence_mask_and_c2pa_provenance(tmp_path):
    w = _load_worker()
    w.load({"name": "face-restore-c5-blend", "options": {"engine": "c5-blend"}}, str(tmp_path))

    lq = tmp_path / "lq.png"
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    Image.new("RGB", (512, 512), (90, 90, 90)).save(lq)
    Image.new("RGB", (512, 512), (160, 140, 120)).save(ref1)
    Image.new("RGB", (512, 512), (150, 130, 110)).save(ref2)

    out_png = tmp_path / "out.png"
    res = w.run(
        {
            "path": str(lq),
            "references": [
                {"path": str(ref1), "face_id": 10, "image_id": 100, "weight": 0.6},
                {"path": str(ref2), "face_id": 11, "image_id": 101, "weight": 0.4},
            ],
            "out": str(out_png),
            "max_refs": 1,
        }
    )
    assert res["path"] == str(out_png)
    assert res["evidence_class"] == "identity_supported"
    assert len(res["references_used"]) == 1
    assert os.path.isfile(res["evidence_mask"])
    assert os.path.isfile(res["provenance_path"])

    prov = json.loads(open(res["provenance_path"], encoding="utf8").read())
    assert prov["c2pa"]["action"] == "c2pa.created"
    assert len(prov["c2pa"]["ingredients"]) == 2  # degraded input + 1 ref

    # _open_ref_crop crops full-photo references around `box` instead of resizing the whole background
    full = Image.new("RGB", (400, 400), (0, 0, 0))
    for y in range(250, 350):
        for x in range(250, 350):
            full.putpixel((x, y), (200, 100, 50))
    full_path = tmp_path / "group.png"
    full.save(full_path)
    cropped = w._open_ref_crop({"path": str(full_path), "box": [250, 250, 350, 350]}, size=64, pad=1.0)
    assert cropped.size == (64, 64)
    assert cropped.getpixel((32, 32)) == (200, 100, 50)

    from protocol import ParamError

    for bad in [
        {},
        {"path": str(lq), "references": []},
        {"path": str(lq), "references": [str(tmp_path / "nope.png")]},
        {"path": str(lq), "references": [str(ref1)], "max_refs": 0},
        {"path": str(lq), "references": [str(ref1)], "bogus": 1},
    ]:
        with pytest.raises(ParamError):
            w.run(bad)


def test_ref_ldm_asset_resolution_and_inprocess_inference(tmp_path, monkeypatch):
    import contextlib

    import numpy as np

    w = _load_worker()
    models_dir = tmp_path / "models"
    repo = models_dir / "src" / "ref-ldm"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "refldm.yaml").write_text("model: {}\n")
    ckpt = models_dir / "face-restore" / "refldm.ckpt"
    vqgan = models_dir / "face-restore" / "vqgan.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")
    vqgan.write_bytes(b"vqgan")

    class FakeTensor:
        def __init__(self, a):
            self._a = np.asarray(a, dtype=np.float32)

        def __truediv__(self, other):
            return FakeTensor(self._a / other)

        def __sub__(self, other):
            return FakeTensor(self._a - other)

        def __add__(self, other):
            return FakeTensor(self._a + other)

        def __mul__(self, other):
            return FakeTensor(self._a * other)

        def unsqueeze(self, axis):
            return FakeTensor(np.expand_dims(self._a, axis=axis))

        def squeeze(self, axis=0):
            return FakeTensor(np.squeeze(self._a, axis=axis))

        def to(self, _dev):
            return self

        def detach(self):
            return self

        def clone(self):
            return FakeTensor(self._a.copy())

        def clamp(self, lo, hi):
            return FakeTensor(np.clip(self._a, lo, hi))

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._a

    class FakeNet:
        image_size = 4
        model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(out_channels=3))

        def load_state_dict(self, state, strict=False):
            self.state = (state, strict)

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def get_learned_conditioning(self, c):
            return c

        @contextlib.contextmanager
        def ema_scope(self):
            yield

        def decode_first_stage(self, _latent):
            return FakeTensor(np.zeros((1, 3, 512, 512), dtype=np.float32))

    seen_steps = []

    class FakeSampler:
        def __init__(self, net, print_tqdm=False, schedule="uniform_trailing"):
            self.net = net

        def sample(self, S=50, **_kw):
            seen_steps.append(S)
            return FakeTensor(np.zeros((1, 3, 4, 4), dtype=np.float32)), None

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda d: d,
        load=lambda _p, map_location="cpu", weights_only=False: {"k": 1},
        manual_seed=lambda _s: None,
        randn=lambda shape, device=None: FakeTensor(np.zeros(shape, dtype=np.float32)),
        from_numpy=lambda arr: FakeTensor(arr),
        cat=lambda ts, dim=-1: FakeTensor(np.concatenate([t._a for t in ts], axis=dim)),
        no_grad=lambda: contextlib.nullcontext(),
    )
    fake_cfg = types.SimpleNamespace(
        model=types.SimpleNamespace(
            params=types.SimpleNamespace(
                first_stage_config=types.SimpleNamespace(params=types.SimpleNamespace(ckpt_path="")),
                pop=lambda _k, _d=None: None,
            )
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules, "omegaconf", types.SimpleNamespace(OmegaConf=types.SimpleNamespace(load=lambda _p: fake_cfg))
    )
    monkeypatch.setitem(sys.modules, "ldm", types.ModuleType("ldm"))
    monkeypatch.setitem(sys.modules, "ldm.util", types.SimpleNamespace(instantiate_from_config=lambda _m: FakeNet()))
    monkeypatch.setitem(sys.modules, "ldm.models", types.ModuleType("ldm.models"))
    monkeypatch.setitem(sys.modules, "ldm.models.diffusion", types.ModuleType("ldm.models.diffusion"))
    monkeypatch.setitem(sys.modules, "ldm.models.diffusion.ddim", types.SimpleNamespace(DDIMSampler=FakeSampler))

    w.load(
        {
            "name": "ReF-LDM",
            "options": {
                "engine": "ref-ldm",
                "repo": "src/ref-ldm",
                "checkpoint": "face-restore/refldm.ckpt",
                "vqgan": "face-restore/vqgan.ckpt",
                "device": "cpu",
            },
        },
        str(models_dir),
    )

    lq = tmp_path / "lq.png"
    ref = tmp_path / "ref.png"
    Image.new("RGB", (512, 512), (80, 80, 80)).save(lq)
    Image.new("RGB", (512, 512), (120, 120, 120)).save(ref)

    res = w.run({"path": str(lq), "references": [str(ref)], "steps": 25, "seed": 7, "out_dir": str(tmp_path / "o")})
    assert res["engine"] == "ref-ldm"
    assert res["evidence_class"] == "identity_supported"
    assert os.path.isfile(res["path"])
    assert seen_steps == [25]


def test_ref_mode_selects_named_reference_set_and_blend_keeps_tape_pixels(tmp_path):
    w = _load_worker()
    w.load({"name": "face-restore-c5-blend", "options": {"engine": "c5-blend"}}, str(tmp_path))
    lq = tmp_path / "lq.png"
    near = tmp_path / "near.png"
    pack = tmp_path / "pack.png"
    Image.new("RGB", (512, 512), (90, 90, 90)).save(lq)
    Image.new("RGB", (512, 512), (160, 140, 120)).save(near)
    Image.new("RGB", (512, 512), (200, 100, 50)).save(pack)
    sets = {"raw_vhs": [str(near)], "pack": [str(pack), str(near)]}

    res = w.run(
        {
            "path": str(lq),
            "references": [str(near)],
            "ref_sets": sets,
            "ref_mode": "pack",
            "out": str(tmp_path / "a.png"),
        }
    )
    assert len(res["references_used"]) == 2  # the named set replaced `references`
    res = w.run(
        {
            "path": str(lq),
            "references": [str(near)],
            "ref_sets": sets,
            "ref_mode": "missing",
            "out": str(tmp_path / "b.png"),
        }
    )
    assert len(res["references_used"]) == 1  # an unknown mode falls back to `references`

    full = Image.open(w.run({"path": str(lq), "references": [str(pack)], "out": str(tmp_path / "c.png")})["path"])
    half = Image.open(
        w.run({"path": str(lq), "references": [str(pack)], "blend": 0.0, "out": str(tmp_path / "d.png")})["path"]
    )
    # blend=0 returns the (resized) degraded input untouched
    assert half.getpixel((10, 10)) == (90, 90, 90)
    assert full.getpixel((10, 10)) != (90, 90, 90)

    from protocol import ParamError

    with pytest.raises(ParamError):
        w.run({"path": str(lq), "references": [str(near)], "blend": 1.5})
    with pytest.raises(
        ParamError, match="blend"
    ):  # not a number: refused before any inference, so the model stays loaded
        w.run({"path": str(lq), "references": [str(near)], "blend": "abc"})
