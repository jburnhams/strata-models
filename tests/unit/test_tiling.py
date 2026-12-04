"""Unit tests for workers/tiling.py: overlapping windows that join back to the whole input (numpy only)."""

import os
import sys

import numpy as np
import pytest

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import tiling  # noqa: E402


def test_spans_cover_the_input_and_neighbours_overlap():
    for n, size, ov in [(1000, 300, 50), (301, 300, 50), (5000, 512, 0), (7, 3, 1)]:
        parts = tiling.spans(n, size, ov)
        assert parts[0][0] == 0 and parts[-1][1] == n
        assert all(e - s == size for s, e in parts[:-1]) and 0 < parts[-1][1] - parts[-1][0] <= size
        assert all(parts[i][1] - parts[i + 1][0] == ov for i in range(len(parts) - 1))  # exactly `overlap` shared
        assert all(parts[i + 1][0] <= parts[i][1] for i in range(len(parts) - 1))  # no gap between windows


def test_scaled_outer_matches_model_output_resolution():
    wh, ww = np.array([0.5, 1.0], np.float32), np.array([0.25, 1.0, 0.5], np.float32)
    w2 = tiling.scaled_outer(wh, ww, 4)
    assert w2.shape == (8, 12) and np.allclose(w2[:4, :4], 0.5 * 0.25) and np.allclose(w2[4:, 8:], 1.0 * 0.5)


def test_short_input_is_one_window():
    assert tiling.spans(100, 300, 50) == [(0, 100)]
    assert tiling.spans(100, 0, 0) == [(0, 100)]


def test_bad_overlap_is_refused():
    with pytest.raises(ValueError, match=r"overlap must be"):
        tiling.spans(1000, 300, 300)


def test_identity_model_joins_back_exactly():
    x = np.random.default_rng(1).standard_normal(10_007).astype(np.float32)
    out = tiling.run_1d(x, lambda seg: {"a": seg}, size=1000, overlap=200)
    assert np.allclose(out["a"], x, atol=1e-6)


def test_constant_gain_is_preserved_across_joins_and_after_runs_per_window():
    calls = []
    x = np.full(5000, 0.5, np.float32)
    out = tiling.run_1d(x, lambda seg: {"speech": seg * 0.5}, size=1000, overlap=250, after=lambda: calls.append(1))
    assert np.allclose(out["speech"], 0.25, atol=1e-6)
    assert len(calls) == len(tiling.spans(5000, 1000, 250))


def test_answer_of_wrong_length_is_refused():
    with pytest.raises(ValueError, match="expected"):
        tiling.run_1d(np.zeros(3000, np.float32), lambda seg: {"a": seg[:-1]}, size=1000, overlap=100)


def test_weights_fade_only_at_shared_sides():
    w = tiling.weights(100, 20, fade_in=True, fade_out=False)
    assert 0 < w[0] < w[19] < 1 and w[-1] == 1.0 and np.all(np.diff(w[:20]) > 0)
    assert np.all(w[20:] == 1.0)
