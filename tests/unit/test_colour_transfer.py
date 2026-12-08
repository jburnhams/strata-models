"""The colour-transfer runtime (stratamodels/runtimes/colourtransfer.py): a reference with a known cast must pull the footage's mean colour towards
it, luma keep must leave lightness alone, the shift cap must bind, and the written cube must read back and apply."""

import numpy as np
import pytest
from PIL import Image

from stratamodels.colourmath import apply_lut, read_cube, srgb_to_lab
from stratamodels.registry import Model
from stratamodels.runtimes import RunError
from stratamodels.runtimes import colourtransfer as T


def scene(seed=1, cast=(1.0, 1.0, 1.0), size=(96, 72)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = size
    base = np.clip(
        np.tile(np.linspace(0.1, 0.9, w, dtype=np.float32), (h, 1))
        + rng.uniform(-0.05, 0.05, (h, w)).astype(np.float32),
        0,
        1,
    )
    tint = rng.uniform(0.9, 1.1, (h, w, 3)).astype(np.float32)
    return np.clip(base[..., None] * tint * np.array(cast, np.float32), 0, 1)


def save(tmp_path, name, a) -> str:
    p = tmp_path / name
    Image.fromarray((a * 255).round().astype(np.uint8)).save(p)
    return str(p)


def handle():
    return T.load(
        Model(
            key="m", runtime="colour-transfer", name="n", roles=("colour-transfer",), vram_gb=0.0, options={"size": 96}
        ),
        "",
    )


def mean_lab(path_or_arr):
    return srgb_to_lab(path_or_arr.reshape(-1, 3)).mean(axis=0)


@pytest.mark.parametrize("method", T.METHODS)
def test_cube_moves_the_footage_towards_the_reference(tmp_path, method):
    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2, cast=(1.0, 0.9, 0.7)))  # a warm reference
    out = T.run(handle(), dict(source=[src], reference=[ref], method=method, out_dir=str(tmp_path / "o")))
    b_s = out["mean_source"][2]
    b_r = out["mean_reference"][2]
    assert b_r > b_s + 5  # the reference really is warmer
    table = read_cube(out["cube"])
    got = srgb_to_lab(apply_lut(table, scene(1))).reshape(-1, 3).mean(axis=0)
    assert abs(got[2] - b_r) < abs(b_s - b_r) * 0.5  # at least half the yellow gap closed
    assert out["size"] == 33 and out["version"] == T.VERSION


def test_luma_keep_leaves_lightness_and_match_moves_it(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2) * 0.6)
    keep = T.run(
        handle(), dict(source=[src], reference=[ref], method="reinhard", luma="keep", out_dir=str(tmp_path / "k"))
    )
    match = T.run(
        handle(), dict(source=[src], reference=[ref], method="reinhard", luma="match", out_dir=str(tmp_path / "m"))
    )
    assert abs(keep["shift"]["L"]) < 1.0
    assert match["shift"]["L"] < -10


def test_shift_cap_binds(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2, cast=(1.0, 0.5, 0.2)))
    free = T.run(handle(), dict(source=[src], reference=[ref], max_shift=200, out_dir=str(tmp_path / "f")))
    capped = T.run(handle(), dict(source=[src], reference=[ref], max_shift=5, out_dir=str(tmp_path / "c")))
    assert free["scale"] == 1.0 or free["scale"] > capped["scale"]
    assert capped["scale"] < 1.0
    table = read_cube(capped["cube"])
    grid = np.linspace(0, 1, 33)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], -1)
    moved = np.linalg.norm(srgb_to_lab(table) - srgb_to_lab(rgb), axis=-1)
    inside = (rgb.min(-1) > 0.1) & (rgb.max(-1) < 0.9)  # away from the gamut edge, where clipping adds its own error
    assert moved[inside].max() < 8


def test_identical_footage_and_reference_gives_near_identity(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    out = T.run(handle(), dict(source=[src], reference=[src], method="mkl", out_dir=str(tmp_path / "o")))
    got = apply_lut(read_cube(out["cube"]), scene(1))
    assert np.abs(got - scene(1)).mean() < 0.01


def test_fix_is_applied_to_the_source_first(tmp_path):
    src = save(tmp_path, "s.png", scene(1, cast=(1.0, 1.0, 0.7)))
    ref = save(tmp_path, "r.png", scene(1))
    plain = T.run(handle(), dict(source=[src], reference=[ref], out_dir=str(tmp_path / "p")))
    fixed = T.run(
        handle(), dict(source=[src], reference=[ref], fix=dict(gain=[1.0, 1.0, 1.4]), out_dir=str(tmp_path / "x"))
    )
    assert abs(fixed["shift"]["b"]) < abs(plain["shift"]["b"])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (dict(source=[], reference=["x"]), "source is a list"),
        (dict(source=["x"], reference=["x"], method="nope"), "method is one of"),
        (dict(source=["x"], reference=["x"], max_shift=0), "max_shift is above 0"),
        (dict(source=["/no/such"], reference=["/no/such"]), "no such image"),
    ],
)
def test_bad_params_are_refused(params, message):
    with pytest.raises(RunError, match=message):
        T.run(handle(), params)


def test_black_frames_are_refused(tmp_path):
    black = save(tmp_path, "b.png", np.zeros((40, 40, 3), np.float32))
    with pytest.raises(RunError, match="too few usable pixels"):
        T.run(handle(), dict(source=[black], reference=[black], out_dir=str(tmp_path / "o")))


def test_default_out_dir_is_under_the_data_dir(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    out = T.run(handle(), dict(source=[src], reference=[src]))
    assert out["cube"].replace("\\", "/").endswith("colour-transfer-1/mkl-keep.cube")


def test_a_bad_fix_is_refused(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    with pytest.raises(RunError, match="white must be above black"):
        T.run(handle(), dict(source=[src], reference=[src], fix=dict(black=0.5, white=0.4)))
    with pytest.raises(RunError, match="fix is a grade"):
        T.run(handle(), dict(source=[src], reference=[src], fix="no"))


def test_a_cube_of_the_wrong_length_is_refused(tmp_path):
    p = tmp_path / "bad.cube"
    p.write_text("LUT_3D_SIZE 2\n0 0 0\n1 1 1\n")
    with pytest.raises(ValueError, match="not a 3D"):
        read_cube(str(p))


def test_luma_keep_holds_lightness_at_the_gamut_edge(tmp_path):
    from stratamodels.colourmath import read_cube, srgb_to_lab

    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2, cast=(1.0, 0.4, 0.1)))  # a strong cast: many entries would leave sRGB
    out = T.run(
        handle(),
        dict(source=[src], reference=[ref], method="reinhard", luma="keep", max_shift=80, out_dir=str(tmp_path / "o")),
    )
    table = read_cube(out["cube"])
    t = np.linspace(0, 1, 33)
    b, g, r = np.meshgrid(t, t, t, indexing="ij")
    rgb = np.stack([r, g, b], -1)
    assert np.abs(srgb_to_lab(table)[..., 0] - srgb_to_lab(rgb)[..., 0]).max() < 1.5


def test_shift_reports_the_capped_move(tmp_path):
    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2, cast=(1.0, 0.5, 0.2)))
    free = T.run(handle(), dict(source=[src], reference=[ref], max_shift=200, out_dir=str(tmp_path / "f")))
    capped = T.run(handle(), dict(source=[src], reference=[ref], max_shift=5, out_dir=str(tmp_path / "c")))
    assert (
        np.hypot(capped["shift"]["a"], capped["shift"]["b"]) <= 5.01 < np.hypot(free["shift"]["a"], free["shift"]["b"])
    )


def test_a_cube_with_no_size_is_refused(tmp_path):
    p = tmp_path / "bad.cube"
    p.write_text("LUT_3D_SIZE\n")
    with pytest.raises(ValueError, match="no size"):
        read_cube(str(p))


def test_the_stored_cube_stays_within_the_cap_even_at_the_gamut_edge(tmp_path):
    from stratamodels.colourmath import read_cube, srgb_to_lab

    src = save(tmp_path, "s.png", scene(1))
    ref = save(tmp_path, "r.png", scene(2, cast=(1.0, 0.3, 0.05)))
    out = T.run(
        handle(),
        dict(source=[src], reference=[ref], method="mkl", luma="match", max_shift=30, out_dir=str(tmp_path / "o")),
    )
    t = np.linspace(0, 1, 33)
    b, g, r = np.meshgrid(t, t, t, indexing="ij")
    rgb = np.stack([r, g, b], -1)
    moved = np.linalg.norm(srgb_to_lab(read_cube(out["cube"])) - srgb_to_lab(rgb), axis=-1)
    assert moved.max() <= 30 + 1.0
