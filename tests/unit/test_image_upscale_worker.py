"""Unit tests for the standalone `image_upscale` venv-worker (`role = "upscale"`, `realplksr-nomos`)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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


def test_realplksr_nomos_wired_to_image_upscale_worker() -> None:
    models = registry.Registry.load().models
    m = models["realplksr-nomos"]
    assert m.runtime == "venv-worker"
    assert "upscale" in m.roles
    assert m.options["worker"] == "image_upscale"
    assert m.options["venv"] == "video"


def test_image_upscale_worker_run_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_worker()
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    Image.new("RGB", (20, 12), (90, 130, 170)).save(src)

    mod.M.clear()
    mod.M.update(key="realplksr-nomos", desc=None, scale=4, device="cpu", use_half=False, tile=512, pad=32)

    def fake_upscale_rgb(rgb: np.ndarray, *, tile: int, pad: int) -> np.ndarray:
        h, w = rgb.shape[:2]
        return np.full((h * 4, w * 4, 3), 140, dtype=np.uint8)

    monkeypatch.setattr(mod, "_upscale_rgb", fake_upscale_rgb)

    res = mod.run({"image": str(src), "out": str(dst)})
    assert res["path"] == str(dst)
    assert (res["width"], res["height"], res["scale"]) == (80, 48, 4)
    assert dst.is_file()

    # Optional target resize downsamples cleanly
    dst_rs = tmp_path / "resized.png"
    res2 = mod.run({"image": str(src), "out": str(dst_rs), "width": 50, "height": 30})
    assert (res2["width"], res2["height"]) == (50, 30)
    with Image.open(dst_rs) as im:
        assert im.size == (50, 30)

    # Validation errors
    with pytest.raises(mod.ParamError, match="no such image"):
        mod.run({"image": str(tmp_path / "missing.png")})
    with pytest.raises(mod.ParamError, match="both width and height"):
        mod.run({"image": str(src), "width": 50})
