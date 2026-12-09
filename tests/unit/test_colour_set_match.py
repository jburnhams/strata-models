"""Tests for the colour-set-match runtime (stratamodels/runtimes/coloursetmatch.py)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stratamodels.registry import Model, Registry
from stratamodels.runtimes import RunError
from stratamodels.runtimes import coloursetmatch as S


def _model() -> Model:
    return Model(
        key="colour-set-match-classic",
        runtime="colour-set-match",
        name="n",
        roles=("colour-set-match",),
        vram_gb=0.0,
        options={"size": 64},
    )


def _img(path: Path, rgb: tuple[int, int, int], noise: int = 8) -> str:
    rng = np.random.default_rng(sum(rgb))
    base = np.full((48, 64, 3), rgb, dtype=np.int16)
    jitter = rng.integers(-noise, noise + 1, size=base.shape)
    arr = np.clip(base + jitter, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return str(path)


def test_registry_resolves_colour_set_match():
    m = Registry.load().resolve("colour-set-match")
    assert m.key == "colour-set-match-classic"
    assert m.runtime == "colour-set-match"


def test_exposure_moves_dark_and_bright_members_toward_median_with_rolloff(tmp_path: Path):
    dark = _img(tmp_path / "dark.png", (70, 70, 70))
    mid = _img(tmp_path / "mid.png", (130, 130, 130))
    bright = _img(tmp_path / "bright.png", (210, 210, 210))

    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [
                {"id": 1, "paths": [dark]},
                {"id": 2, "paths": [mid]},
                {"id": 3, "paths": [bright]},
            ],
            "exposure": 0.7,
            "match": 0.0,
            "out_dir": str(tmp_path / "out"),
        },
    )
    assert out["exposure"] == 0.7
    assert out["match"] == 0.0
    assert len(out["members"]) == 3
    m1, m2, m3 = out["members"]
    assert m1["stops"] > 0.0
    assert abs(m2["stops"]) < 0.05
    assert m3["stops"] < 0.0
    assert abs(m1["stops"]) <= S.CAP_STOPS
    assert abs(m3["stops"]) <= S.CAP_STOPS
    for m in out["members"]:
        assert os.path.isfile(m["cube"])
        table = S.read_cube(m["cube"])
        assert table.shape == (33, 33, 33, 3)
    # Brightening roll-off keeps peak white strictly <= 1.0 and below hard clip knee distortion
    t1 = S.read_cube(m1["cube"])
    assert float(t1.max()) <= 1.0
    S.unload(h)


def test_optional_mkl_set_match_pulls_warm_and_cool_members_closer(tmp_path: Path):
    warm = _img(tmp_path / "warm.png", (180, 130, 95))
    cool = _img(tmp_path / "cool.png", (95, 130, 180))
    neutral = _img(tmp_path / "mid.png", (135, 135, 135))

    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [
                {"id": "w", "paths": [warm]},
                {"id": "c", "paths": [cool]},
                {"id": "n", "paths": [neutral]},
            ],
            "exposure": 0.0,
            "match": 0.5,
            "out_dir": str(tmp_path / "out"),
        },
    )
    mw, mc, _ = out["members"]
    # Warm member shifts toward cooler (-b), cool member shifts toward warmer (+b)
    assert mw["shift"]["b"] < 0.0
    assert mc["shift"]["b"] > 0.0
    # Luma is kept by mkl keep
    assert abs(mw["shift"]["L"]) < 0.5
    assert abs(mc["shift"]["L"]) < 0.5


def test_base_cube_composition_applies_shared_look_after_match(tmp_path: Path):
    a = _img(tmp_path / "a.png", (120, 120, 120))
    b = _img(tmp_path / "b.png", (140, 140, 140))

    # A simple greyscale-ish base cube: swaps all channels to their mean
    t = np.linspace(0.0, 1.0, 5)
    bb, gg, rr = np.meshgrid(t, t, t, indexing="ij")
    grey = (0.2126 * rr + 0.7152 * gg + 0.0722 * bb)[..., None]
    base_table = np.repeat(grey, 3, axis=-1)
    base_path = tmp_path / "grey.cube"
    S.CT.write(str(base_path), base_table, "grey")

    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [{"id": 1, "paths": [a]}, {"id": 2, "paths": [b]}],
            "exposure": 0.0,
            "match": 0.0,
            "base_cube": str(base_path),
            "base_strength": 1.0,
            "out_dir": str(tmp_path / "out"),
        },
    )
    res_table = S.read_cube(out["members"][0]["cube"])
    # Pure red input [b=0, g=0, r=-1] should become grey (r == g == b)
    pure_red_out = res_table[0, 0, -1]
    assert np.allclose(pure_red_out[0], pure_red_out[1], atol=1e-3)
    assert np.allclose(pure_red_out[1], pure_red_out[2], atol=1e-3)


def test_validation_errors(tmp_path: Path):
    a = _img(tmp_path / "a.png", (120, 120, 120))
    h = S.load(_model(), str(tmp_path))
    with pytest.raises(RunError, match="members"):
        S.run(h, {"members": []})
    with pytest.raises(RunError, match="exposure"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "exposure": 2.0})
    with pytest.raises(RunError, match="match"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "match": -0.1})
    with pytest.raises(RunError, match="base_cube"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_cube": str(tmp_path / "missing.cube")})
