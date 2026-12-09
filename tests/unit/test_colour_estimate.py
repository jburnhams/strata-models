"""The colour-estimate runtime (stratamodels/runtimes/colourestimate.py): what it corrects, what it leaves alone and where it stops. Pictures
are drawn here with known casts so the right answer is known: a grey scene with a warm cast must get gains that undo it, within the cap."""

import numpy as np
import pytest
from PIL import Image

from stratamodels.registry import Model
from stratamodels.runtimes import RunError
from stratamodels.runtimes import colourestimate as C


def scene(seed=1, cast=(1.0, 1.0, 1.0), lo=0.0, hi=1.0, size=(96, 72)) -> np.ndarray:
    """A varied grey scene (a ramp with texture), scaled into [lo, hi] and multiplied per channel by `cast`."""
    rng = np.random.default_rng(seed)
    w, h = size
    base = np.clip(
        np.tile(np.linspace(-0.15, 1.15, w, dtype=np.float32), (h, 1))
        + rng.uniform(-0.05, 0.05, (h, w)).astype(np.float32),
        0,
        1,
    )
    grey = lo + (hi - lo) * base
    return np.clip(np.stack([grey * c for c in cast], axis=-1), 0, 1).astype(np.float32)


def save(tmp_path, name, a: np.ndarray) -> str:
    p = tmp_path / name
    Image.fromarray((a * 255).round().astype(np.uint8)).save(p)
    return str(p)


def handle(**options):
    return C.load(
        Model(
            key="colour-classic",
            runtime="colour-estimate",
            name="colour",
            roles=("colour-estimate",),
            vram_gb=0.0,
            options=options,
        ),
        "/nowhere",
    )


EVERYTHING = dict(levels=1.0, max_lift=C.MAX_LIFT, halve_dominant=True)  # the corrections that are off by default


def grade_of(tmp_path, a, options=EVERYTHING, **params):
    out = C.run(handle(**options), {"shots": [[save(tmp_path, "a.png", a)]], **params})
    return out["shots"][0]["grade"]


def test_a_neutral_full_range_scene_is_left_alone(tmp_path):
    g = grade_of(tmp_path, scene())
    assert g["black"] <= 0.05 and g["white"] >= 0.95
    assert g["gain"] == pytest.approx([1.0, 1.0, 1.0], abs=0.03)
    assert g["saturation"] >= 1.0


def test_a_warm_cast_gets_gains_that_pull_it_back_within_the_cap(tmp_path):
    g = grade_of(tmp_path, scene(cast=(1.0, 0.92, 0.80)))
    r, gr, b = g["gain"]
    assert r < gr < b  # less red, more blue
    assert all(1 - C.MAX_CAST - 1e-3 <= x <= 1 + C.MAX_CAST + 1e-3 for x in g["gain"])
    assert 0.299 * r + 0.587 * gr + 0.114 * b == pytest.approx(1.0, abs=0.02)  # luma-neutral


def test_a_cast_far_beyond_the_cap_is_only_corrected_up_to_the_cap(tmp_path):
    g = grade_of(tmp_path, scene(cast=(1.0, 0.5, 0.25)))
    assert all(1 - C.MAX_CAST - 1e-3 <= x <= 1 + C.MAX_CAST + 1e-3 for x in g["gain"])
    assert max(abs(x - 1.0) for x in g["gain"]) >= 0.05  # a real correction, though a long way short of undoing it


def test_a_faded_scene_is_stretched_but_never_past_the_black_and_white_caps(tmp_path):
    g = grade_of(tmp_path, scene(lo=0.25, hi=0.75))
    assert g["black"] == pytest.approx(C.MAX_BLACK, abs=1e-3) and g["white"] == pytest.approx(C.MIN_WHITE, abs=1e-3)


def test_a_dark_scene_is_not_brightened_to_find_white(tmp_path):
    g = grade_of(tmp_path, scene(lo=0.0, hi=0.3))
    assert g["white"] == C.MIN_WHITE  # capped: nothing in the shot is white, and none is made up


def test_amount_scales_every_correction_and_zero_is_the_identity(tmp_path):
    a = scene(lo=0.2, hi=0.8, cast=(1.0, 0.9, 0.8))
    full = grade_of(tmp_path, a)
    half = grade_of(tmp_path, a, amount=0.5)
    assert half["black"] == pytest.approx(full["black"] / 2, abs=1e-3)
    assert abs(half["gain"][2] - 1.0) < abs(full["gain"][2] - 1.0)
    zero = grade_of(tmp_path, a, amount=0.0)
    assert zero == dict(black=0.0, white=1.0, gain=[1.0, 1.0, 1.0], saturation=1.0)


def test_a_washed_out_scene_gets_a_saturation_lift_and_a_vivid_one_none(tmp_path):
    grey = grade_of(tmp_path, scene(cast=(1.0, 0.97, 0.95)))
    assert 1.0 < grey["saturation"] <= C.MAX_LIFT
    vivid = np.stack([scene()[..., 0], scene(seed=2)[..., 0] * 0.3, scene(seed=3)[..., 0] * 0.1], axis=-1)
    assert grade_of(tmp_path, vivid)["saturation"] == 1.0


def test_a_scene_of_one_hue_is_corrected_half_as_much(tmp_path):
    green = np.stack([scene()[..., 0] * 0.35, scene()[..., 0], scene()[..., 0] * 0.4], axis=-1)
    item = C.run(handle(**EVERYTHING), {"shots": [[save(tmp_path, "g.png", green)]]})["shots"][0]
    assert item["dominant"] >= C.DOMINANT_SHARE
    mixed = np.stack([scene()[..., 0], scene(seed=2)[..., 0] * 0.5, scene(seed=3)[..., 0]], axis=-1)
    assert C.run(handle(), {"shots": [[save(tmp_path, "m.png", mixed)]]})["shots"][0]["dominant"] < item["dominant"]
    # the same cast is pulled back less when the scene is all one hue
    cast_one = C.estimate([np.clip(green * np.array([1.0, 0.9, 1.0], np.float32), 0, 1)], halve_dominant=True)
    assert abs(cast_one["grade"]["gain"][1] - 1.0) <= C.MAX_CAST / 2 + 1e-3


def test_letterbox_bars_and_the_foot_of_the_frame_do_not_move_the_levels(tmp_path):
    a = scene(lo=0.1, hi=0.9, size=(96, 96))
    barred = a.copy()
    barred[:12] = 0.0
    barred[-12:] = 0.0
    assert grade_of(tmp_path, barred)["black"] == pytest.approx(grade_of(tmp_path, a)["black"], abs=0.03)


def test_several_frames_are_pooled_and_an_unreadable_one_is_skipped(tmp_path):
    good = save(tmp_path, "ok.png", scene())
    out = C.run(handle(), {"shots": [[good, str(tmp_path / "missing.png")], [str(tmp_path / "none.png")]]})
    first, second = out["shots"]
    assert first["frames"] == 1 and "error" not in first
    assert second["frames"] == 0 and "no such image" in second["error"]
    assert second["grade"] == dict(black=0.0, white=1.0, gain=[1.0, 1.0, 1.0], saturation=1.0)
    assert out["version"] == C.VERSION


def test_a_black_shot_has_the_identity_grade(tmp_path):
    item = C.run(handle(), {"shots": [[save(tmp_path, "b.png", np.zeros((48, 64, 3), np.float32))]]})["shots"][0]
    assert item["grade"] == dict(black=0.0, white=1.0, gain=[1.0, 1.0, 1.0], saturation=1.0)


def test_the_params_are_checked(tmp_path):
    with pytest.raises(RunError, match="list of shots"):
        C.run(handle(), {"shots": "a.png"})
    with pytest.raises(RunError, match="amount"):
        C.run(handle(), {"shots": [], "amount": 2})
    with pytest.raises(RunError, match="amount"):
        handle(amount=-1)
    assert C.run(handle(), {"shots": []})["shots"] == []


def test_every_grade_is_inside_the_bounds_strata_pythons_grade_accepts(tmp_path):
    # strata-python's Grade refuses anything outside these bounds (grade.py), so a grade outside them would fail the render
    for cast in [(1, 1, 1), (1.0, 0.5, 0.25), (0.3, 1.0, 0.6)]:
        for lo, hi in [(0, 1), (0.3, 0.7), (0, 0.2)]:
            g = grade_of(tmp_path, scene(cast=cast, lo=lo, hi=hi))
            assert 0.0 <= g["black"] < g["white"] <= 1.0
            assert all(0.25 <= x <= 4.0 for x in g["gain"])
            assert 0.0 <= g["saturation"] <= 3.0


def test_the_cap_keeps_the_correction_luma_neutral(tmp_path):
    g = grade_of(tmp_path, scene(cast=(1.0, 0.3, 0.3)))  # far past the cap
    r, gr, b = g["gain"]
    assert 0.299 * r + 0.587 * gr + 0.114 * b == pytest.approx(1.0, abs=0.002)
    assert max(abs(x - 1.0) for x in g["gain"]) <= C.MAX_CAST + 1e-3


def test_a_flat_dark_neutral_frame_has_no_nan_and_the_identity_colour(tmp_path):
    flat = np.full(
        (48, 64, 3), 13 / 255.0, np.float32
    )  # lit enough to count, far too dark to say what colour the light is
    item = C.run(handle(), {"shots": [[save(tmp_path, "f.png", flat)]]})["shots"][0]
    assert item["grade"]["gain"] == [1.0, 1.0, 1.0]
    assert item["grade"]["saturation"] == 1.0
    assert item["cast"] == [1.0, 1.0, 1.0]
    assert all(np.isfinite(v) for v in [item["grade"]["black"], item["grade"]["white"]])


def test_by_default_only_the_white_balance_is_corrected(tmp_path):
    g = grade_of(tmp_path, scene(lo=0.2, hi=0.8, cast=(1.0, 0.9, 0.8)), options={})
    assert (g["black"], g["white"], g["saturation"]) == (
        0.0,
        1.0,
        1.0,
    )  # no stretch and no lift: a flat base for a look
    assert g["gain"][0] < 1.0 < g["gain"][2]


def test_by_default_a_scene_of_one_hue_is_corrected_in_full():
    green = np.stack([scene()[..., 0] * 0.35, scene()[..., 0], scene()[..., 0] * 0.4], axis=-1)
    full, halved = C.estimate([green]), C.estimate([green], halve_dominant=True)
    assert abs(full["grade"]["gain"][1] - 1.0) == pytest.approx(2 * abs(halved["grade"]["gain"][1] - 1.0), abs=1e-3)


@pytest.mark.parametrize("options", [dict(levels=2), dict(max_lift=0.5)])
def test_the_options_are_checked(options):
    with pytest.raises(RunError, match=next(iter(options))):
        handle(**options)


def light_of_scene(tmp_path, a):
    return C.run(handle(), {"shots": [[save(tmp_path, "l.png", a)]]})["shots"][0]["light"]


def test_the_light_of_a_warm_scene_is_cooler_in_number_than_a_cool_ones(tmp_path):
    warm = light_of_scene(tmp_path, scene(cast=(1.0, 0.85, 0.6)))
    cool = light_of_scene(tmp_path, scene(cast=(0.7, 0.85, 1.0)))
    neutral = light_of_scene(tmp_path, scene())
    assert warm["cct"] < neutral["cct"] < cool["cct"]
    assert warm["warmth"] == "warm" and cool["warmth"] == "cool"


def test_a_green_tint_reads_positive_and_a_magenta_one_negative(tmp_path):
    assert light_of_scene(tmp_path, scene(cast=(0.8, 1.0, 0.8)))["tint"] > 0.02
    assert light_of_scene(tmp_path, scene(cast=(1.0, 0.7, 1.0)))["tint"] < -0.02


def test_exposure_is_read_from_the_mean_and_the_clipped_share(tmp_path):
    assert light_of_scene(tmp_path, scene(lo=0.0, hi=0.3))["exposure"] == "low-key"
    assert light_of_scene(tmp_path, scene(lo=0.7, hi=1.0))["exposure"] == "high-key"
    mid = light_of_scene(tmp_path, scene(lo=0.2, hi=0.8))
    assert mid["exposure"] == "normal" and 0.0 <= mid["crushed"] <= 1.0 and mid["spread"] > 0.3


def test_one_hue_filling_the_picture_lowers_the_confidence_in_its_light(tmp_path):
    green = np.stack([scene()[..., 0] * 0.35, scene()[..., 0], scene()[..., 0] * 0.4], axis=-1)
    assert light_of_scene(tmp_path, green)["confidence"] < light_of_scene(tmp_path, scene())["confidence"]


def test_a_black_shot_has_no_light_to_read(tmp_path):
    assert light_of_scene(tmp_path, np.zeros((60, 80, 3), np.float32)) is None


def test_a_light_far_from_any_black_body_has_no_temperature(tmp_path):
    assert C.temperature_of(np.array([0.0, 0.0, 1.0], np.float32)) == (None, None)  # pure blue: off the chart
    assert C.temperature_of(np.array([0.1, 0.1, 1.0], np.float32)) == (None, None)
    cct, duv = C.temperature_of(np.array([0.0, 1.0, 0.0], np.float32))
    assert cct is None
    assert duv is not None
    assert duv > C.MAX_DUV  # green: a distance, but too far from the locus for a temperature
    white, duv = C.temperature_of(np.array([1.0, 1.0, 1.0], np.float32))
    assert white == pytest.approx(6504, abs=40)  # the encoding's own white
    assert duv == pytest.approx(0.0, abs=0.01)


def flat(rgb):
    return np.broadcast_to(np.array(rgb, np.float32) / 255.0, (60, 80, 3)).copy()


def test_a_cool_flat_picture_keeps_its_channel_ratios_for_the_temperature(tmp_path):
    light = light_of_scene(tmp_path, flat((140, 153, 179)))
    assert light["cct"] > 9000  # normalised by the largest channel, not clipped to 1
    assert light["warmth"] == "cool"


def test_a_green_picture_is_too_far_from_a_black_body_to_have_a_temperature(tmp_path):
    light = light_of_scene(tmp_path, flat((60, 200, 60)))
    assert light["cct"] is None
    assert light["warmth"] == "unknown"


def test_the_light_does_not_move_with_the_amount_or_levels(tmp_path):
    a = flat((153, 128, 102))
    p = save(tmp_path, "f.png", a)
    plain = C.run(handle(), {"shots": [[p]]})["shots"][0]["light"]
    for amount in (0.0, 0.5):
        got = C.run(handle(levels=1.0), {"shots": [[p]], "amount": amount})["shots"][0]["light"]
        assert got == plain


def test_a_flat_picture_with_no_pixel_saying_anything_of_the_light_is_not_confident(tmp_path):
    assert light_of_scene(tmp_path, flat((13, 13, 13)))["confidence"] == 0.0


def test_a_flat_dark_grey_shot_has_the_same_light_whatever_the_options_do_to_its_grade(tmp_path):
    p = save(
        tmp_path, "d.png", flat((16, 16, 16))
    )  # all of it at the black point: full levels leave nothing to measure
    got = [C.run(handle(levels=1.0), {"shots": [[p]], "amount": a})["shots"][0]["light"] for a in (0.0, 1.0)]
    assert got[0] is not None
    assert got[0] == got[1]


def test_a_warm_light_is_not_a_tint_but_a_green_or_magenta_one_is(tmp_path):
    warm = light_of_scene(tmp_path, scene(cast=(1.0, 0.85, 0.6)))
    cool = light_of_scene(tmp_path, scene(cast=(0.7, 0.85, 1.0)))
    green = light_of_scene(tmp_path, scene(cast=(0.8, 1.0, 0.8)))
    magenta = light_of_scene(tmp_path, scene(cast=(1.0, 0.7, 1.0)))
    assert abs(warm["tint"]) < 0.015
    assert abs(cool["tint"]) < 0.015  # on the locus: warm and cool are temperatures
    assert green["tint"] > 0.02
    assert magenta["tint"] < -0.02


def test_a_small_coloured_object_in_a_grey_shot_does_not_make_the_light_doubtful(tmp_path):
    a = scene()
    a[:6, :8] = (0.9, 0.1, 0.1)  # a small red object: all of the coloured pixels are one hue, but few of the picture
    assert light_of_scene(tmp_path, a)["confidence"] > 0.8


def test_clipped_share_alone_makes_a_shot_high_key_and_the_shares_are_read(tmp_path):
    a = scene(lo=0.1, hi=0.5)  # mean well below high key
    a[:20, :] = 1.0  # a third of it clipped
    light = light_of_scene(tmp_path, a)
    assert light["mean_luma"] < C.HIGH_KEY_LUMA
    assert light["clipped"] == pytest.approx(0.28, abs=0.04)  # a third of the frame, less its cropped borders
    assert light["exposure"] == "high-key"
    dark = np.zeros((60, 80, 3), np.float32) + 0.2
    dark[:15, :] = 0.05  # a quarter of it crushed (above the bar black, under the crushed level)
    assert light_of_scene(tmp_path, dark)["crushed"] == pytest.approx(0.25, abs=0.03)


def test_a_shot_whose_frames_cannot_be_read_has_a_light_key_and_it_is_empty(tmp_path):
    item = C.run(handle(), {"shots": [[str(tmp_path / "missing.png")]]})["shots"][0]
    assert item["error"]
    assert item["light"] is None
