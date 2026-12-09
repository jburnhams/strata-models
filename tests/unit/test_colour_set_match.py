"""Tests for the colour-set-match runtime (stratamodels/runtimes/coloursetmatch.py)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stratamodels.colourmath import srgb_to_lab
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
    # Brightening roll-off keeps peak white strictly below 1.0 and matches the tanh knee formula
    t1 = S.read_cube(m1["cube"])
    y_raw = 1.0 * (2.0 ** m1["stops"])
    y_roll = S.KNEE + (1.0 - S.KNEE) * np.tanh((y_raw - S.KNEE) / (1.0 - S.KNEE))
    expected_white = float(S.lin_to_code(np.array([y_roll]))[0])
    assert expected_white < 0.995
    assert np.allclose(t1[-1, -1, -1], expected_white, atol=2e-3)
    S.unload(h)


def test_exposure_uses_bt709_linear_luma_weights(tmp_path: Path):
    # Pure blue has BT.709 linear luma 0.0722 vs Rec.601 0.114 (a 0.66-stop difference).
    blue = _img(tmp_path / "blue.png", (0, 0, 255), noise=0)
    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [{"id": "b", "paths": [blue]}],
            "exposure": 0.7,
            "match": 0.0,
            "out_dir": str(tmp_path / "out"),
        },
    )
    assert abs(out["target_luma"] - 0.0722) < 0.002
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

    # Verify the written cubes actually move the warm and cool pixels toward each other in Lab b
    warm_px = np.asarray(Image.open(warm), dtype=np.float64).reshape(-1, 3) / 255.0
    cool_px = np.asarray(Image.open(cool), dtype=np.float64).reshape(-1, 3) / 255.0
    warm_before = srgb_to_lab(warm_px).mean(axis=0)
    cool_before = srgb_to_lab(cool_px).mean(axis=0)
    warm_after = srgb_to_lab(S.eval_cube(S.read_cube(mw["cube"]), warm_px)).mean(axis=0)
    cool_after = srgb_to_lab(S.eval_cube(S.read_cube(mc["cube"]), cool_px)).mean(axis=0)
    assert warm_after[2] < warm_before[2] - 2.0
    assert cool_after[2] > cool_before[2] + 2.0
    assert abs(warm_after[0] - warm_before[0]) < 1.0
    assert abs(cool_after[0] - cool_before[0]) < 1.0


def test_mkl_skips_dark_member_without_failing_set(tmp_path: Path):
    warm = _img(tmp_path / "warm.png", (180, 130, 95))
    cool = _img(tmp_path / "cool.png", (95, 130, 180))
    black = _img(tmp_path / "black.png", (0, 0, 0), noise=0)

    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [
                {"id": "w", "paths": [warm]},
                {"id": "c", "paths": [cool]},
                {"id": "k", "paths": [black]},
            ],
            "exposure": 0.7,
            "match": 0.5,
            "out_dir": str(tmp_path / "out"),
        },
    )
    mw, mc, mk = out["members"]
    assert os.path.isfile(mk["cube"])
    assert mk["stops"] == S.CAP_NIGHT_UP
    assert mw["matched"] is True and mc["matched"] is True and mk["matched"] is False
    assert mw["shift"]["b"] < 0.0
    assert mc["shift"]["b"] > 0.0
    assert mk["shift"] == {"L": 0.0, "a": 0.0, "b": 0.0}


def test_exposure_ignores_letterbox_bars(tmp_path: Path):
    full = np.full((64, 64, 3), 140, dtype=np.uint8)
    letterboxed = full.copy()
    letterboxed[:12, :, :] = 0
    letterboxed[-12:, :, :] = 0
    p_full = tmp_path / "full.png"
    p_lb = tmp_path / "lb.png"
    Image.fromarray(full, mode="RGB").save(p_full)
    Image.fromarray(letterboxed, mode="RGB").save(p_lb)

    h = S.load(_model(), str(tmp_path))
    out = S.run(
        h,
        {
            "members": [{"id": "full", "paths": [str(p_full)]}, {"id": "lb", "paths": [str(p_lb)]}],
            "exposure": 0.7,
            "match": 0.0,
            "out_dir": str(tmp_path / "out"),
        },
    )
    assert abs(out["members"][0]["stops"]) < 0.01
    assert abs(out["members"][1]["stops"]) < 0.01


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
    # Verify both greyscale values and [b, g, r] channel ordering
    assert np.allclose(res_table[0, 0, -1], [0.2126, 0.2126, 0.2126], atol=1e-3)
    assert np.allclose(res_table[0, -1, 0], [0.7152, 0.7152, 0.7152], atol=1e-3)
    assert np.allclose(res_table[-1, 0, 0], [0.0722, 0.0722, 0.0722], atol=1e-3)


def test_validation_errors(tmp_path: Path):
    a = _img(tmp_path / "a.png", (120, 120, 120))
    h = S.load(_model(), str(tmp_path))
    with pytest.raises(RunError, match="members"):
        S.run(h, {"members": []})
    with pytest.raises(RunError, match="exposure"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "exposure": 2.0})
    with pytest.raises(RunError, match="exposure"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "exposure": "high"})
    with pytest.raises(RunError, match="exposure"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "exposure": True})
    with pytest.raises(RunError, match="match"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "match": -0.1})
    with pytest.raises(RunError, match="base_strength"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_strength": []})
    with pytest.raises(RunError, match="base_cube"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_cube": str(tmp_path / "missing.cube")})
    bad_cube = tmp_path / "bad_size.cube"
    bad_cube.write_text("LUT_3D_SIZE\n", encoding="utf-8")
    with pytest.raises(RunError, match="LUT_3D_SIZE"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_cube": str(bad_cube)})
    bad_cube2 = tmp_path / "bad_size_str.cube"
    bad_cube2.write_text("LUT_3D_SIZE nope\n", encoding="utf-8")
    with pytest.raises(RunError, match="LUT_3D_SIZE"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_cube": str(bad_cube2)})
    bad_domain = tmp_path / "bad_domain.cube"
    bad_domain.write_text("LUT_3D_SIZE 2\nDOMAIN_MAX 0.75 0.75 0.75\n", encoding="utf-8")
    with pytest.raises(RunError, match="DOMAIN_MAX"):
        S.run(h, {"members": [{"id": 1, "paths": [a]}], "base_cube": str(bad_domain)})
    # Explicit null numeric param falls back to default instead of raising TypeError
    out = S.run(h, {"members": [{"id": 1, "paths": [a]}], "exposure": None, "out_dir": str(tmp_path / "out")})
    assert out["exposure"] == S.DEFAULT_EXPOSURE
    # Duplicate or invalid member ids raise RunError
    with pytest.raises(RunError, match="duplicate"):
        S.run(h, {"members": [{"id": "dup", "paths": [a]}, {"id": "dup", "paths": [a]}]})
    with pytest.raises(RunError, match="member id"):
        S.run(h, {"members": [{"id": True, "paths": [a]}]})
    # Member id with quotes/newlines is sanitised so the written .cube stays readable
    out_safe = S.run(
        h,
        {
            "members": [{"id": 'a"\n0.1 0.2 0.3', "paths": [a]}],
            "exposure": 0.0,
            "match": 0.0,
            "out_dir": str(tmp_path / "out_safe"),
        },
    )
    assert S.read_cube(out_safe["members"][0]["cube"]).shape == (33, 33, 33, 3)
