"""workers/film_grain.py: the three grain renderers on small synthetic frames (numpy only, no ffmpeg)."""

import importlib.util
import os

import numpy as np
import pytest

# loaded by its file, like the other worker modules: a worker's own directory is not a package, and nothing is put on sys.path
_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers", "film_grain.py")
_SPEC = importlib.util.spec_from_file_location("film_grain_under_test", os.path.abspath(_PATH))
F = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(F)

FAST = dict(samples=8, scale=2)  # the Boolean model, cheap enough for a unit test


def flat(level, h=96, w=128):
    return np.full((h, w, 3), level, np.float32)


@pytest.mark.parametrize("method", F.METHODS)
def test_a_renderer_keeps_the_picture_in_range_and_its_colour_and_is_deterministic(method):
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0, 1, (64, 80, 3)).astype(np.float32)
    a = F.grain_step(method, rgb, 5, FAST)
    b = F.grain_step(method, rgb, 5, FAST)
    assert a.shape == rgb.shape and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, b)
    assert not np.array_equal(a, F.grain_step(method, rgb, 6, FAST))  # a new seed is a new pattern (film: a new frame)
    # monochrome grain moves the three channels together: colour differences survive wherever nothing clipped
    inside = (rgb > 0.1).all(-1) & (rgb < 0.9).all(-1) & (a > 0.01).all(-1) & (a < 0.99).all(-1)
    shift = a - rgb
    assert np.allclose(shift[inside][:, 0], shift[inside][:, 1], atol=1e-5)


@pytest.mark.parametrize("method", F.METHODS)
def test_the_grain_has_the_asked_strength_on_mid_grey_and_no_bias(method):
    out = F.grain_step(method, flat(0.5), 3, dict(strength=6, **FAST))
    d = (out - 0.5)[..., 0] * 255
    assert abs(d.std() - 6) < 1.0
    assert abs(d.mean()) < 0.5


def test_grain_fades_into_clipped_white_and_black_in_the_physical_renderers_but_not_in_plain_noise():
    for method in ("shaped", "boolean"):
        mid = (F.grain_step(method, flat(0.5), 1, FAST) - 0.5).std()
        white = (F.grain_step(method, flat(0.99), 1, FAST) - 0.99).std()
        assert white < 0.35 * mid, method
    gauss = (F.grain_step("gauss", flat(0.99), 1, {}) - 0.99).std()
    assert gauss > 0.2 * (F.grain_step("gauss", flat(0.5), 1, {}) - 0.5).std()  # only the range clips it


def test_shaped_size_makes_a_coarser_texture_at_the_same_strength():
    def lag1(size):
        d = (F.grain_step("shaped", flat(0.5), 2, dict(strength=4, size=size)) - 0.5)[..., 0]
        return float((d[:, 1:] * d[:, :-1]).mean() / d.var())  # neighbouring pixels agree more in a coarser grain

    assert lag1(0.4) < lag1(1.2) and lag1(0.0001) < 0.1


def test_boolean_grain_is_a_texture_with_the_models_own_skew_not_white_noise():
    d = (F.grain_step("boolean", flat(0.3), 4, dict(strength=6, **FAST)) - 0.3)[..., 0]
    assert float((d[:, 1:] * d[:, :-1]).mean() / d.var()) > 0.3  # neighbours agree: grains, not hiss


def test_the_boolean_model_gives_back_the_light_it_was_given():
    y = np.full((120, 160), 0.5, np.float32)
    noise = F._boolean_noise(y, 9, 0.5, 0.5, 16, 2)  # coverage minus u, in light: zero mean is the model's whole claim
    assert (
        abs(float(noise.mean())) < 0.03 and float(noise.std()) > 0.05
    )  # the pixels are correlated: few independent samples


def test_cells_hash_to_the_same_grains_whoever_looks_and_the_count_follows_the_mean():
    ci, cj = np.arange(4000).reshape(40, 100), np.arange(4000).reshape(40, 100)[::-1]
    assert np.array_equal(F._uniform(ci, cj, 3, 11), F._uniform(ci, cj, 3, 11))
    u = F._uniform(ci, cj, 0, 11)
    assert u.min() >= 0 and u.max() < 1 and abs(float(u.mean()) - 0.5) < 0.03
    counts = F._poisson_cdf_count(np.full(u.shape, 1.0, np.float32), u)
    assert (
        abs(float(counts.mean()) - 0.98) < 0.05 and counts.max() <= F._MAX_GRAINS
    )  # Poisson(1) capped at 3: mean 0.98


def test_helpers_blur_and_transfer_curves():
    a = np.zeros((9, 9), np.float32)
    a[4, 4] = 1
    assert F.gblur(a, 0) is a and abs(float(F.gblur(a, 1.0).sum()) - 1) < 1e-4
    x = np.linspace(0, 1, 11, dtype=np.float32)
    assert np.allclose(F.linear_to_srgb(F.srgb_to_linear(x)), x, atol=1e-4)
    assert max(F.boolean_sd(np.float32(0.0)), F.boolean_sd(np.float32(1.0))) < 0.05 < F.boolean_sd(np.float32(0.5))


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="grain method is gauss, shaped, boolean"):
        F.grain_step("noise", flat(0.5), 0, {})
