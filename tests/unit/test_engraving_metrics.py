"""Native-resolution engraving metrics: ink recall/precision, chamfer, enlargement clarity, size."""

from __future__ import annotations

import numpy as np

from stratamodels.evals.engraving_metrics import mask_metrics, native_metrics, size_metrics

SQUARE = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64"><rect id="paper" width="64" height="64" fill="#fff"/>{}</svg>'


def _svg(body: str) -> str:
    return SQUARE.format(body)


def test_mask_metrics_separates_missing_and_extra_ink():
    target = np.zeros((40, 40), bool)
    target[10:30, 10:14] = True
    same = mask_metrics(target, target.copy())
    assert same["f1"] == 1.0 and same["chamfer_px"] == 0.0 and same["ink_ratio"] == 1.0

    thin = np.zeros_like(target)
    thin[10:20, 10:14] = True  # half the line missing: recall drops, precision stays
    m = mask_metrics(target, thin)
    assert m["precision"] == 1.0 and m["recall"] < 0.7 and m["ink_ratio"] == 0.5

    bloated = target.copy()
    bloated[10:30, 20:30] = True  # a smear of extra ink: recall stays, precision drops
    b = mask_metrics(target, bloated)
    assert b["recall"] == 1.0 and b["precision"] < 0.5 and b["ink_ratio"] > 1.0

    empty = np.zeros_like(target)
    assert mask_metrics(empty, empty)["f1"] == 1.0
    assert mask_metrics(target, empty)["f1"] == 0.0
    assert mask_metrics(empty, target)["ink_ratio"] == float("inf") and mask_metrics(target, empty)["ink_ratio"] == 0.0


def test_size_metrics_counts_paths_and_gzip():
    svg = _svg('<path d="M 0 0 L 10 10 L 0 10 Z"/><path d="M 20 20 L 30 30 Z"/>')
    s = size_metrics(svg)
    assert s["paths"] == 2 and s["elements"] == 2 and s["nodes"] >= 5 and s["gz_kb"] > 0 and s["kb"] > 0


def test_native_metrics_against_exact_truth_with_enlargement():
    truth = _svg('<circle cx="32" cy="32" r="20" fill="none" stroke="#000" stroke-width="3"/>')
    from stratamodels.runtimes import vectorise as V

    rgb = V.render(truth, 64, 64)
    exact = native_metrics(rgb, truth, target_svg=truth, enlarge=4)
    assert exact["gt_f1"] == 1.0 and exact["gt4x_f1"] == 1.0 and exact["gt_elements"] == 1

    # a coarse octagon is right at 1x within a pixel or two but visibly wrong when enlarged
    pts = " ".join(f"{32 + 20 * np.cos(a):.1f},{32 + 20 * np.sin(a):.1f}" for a in np.linspace(0, 2 * np.pi, 9)[:-1])
    octagon = _svg(f'<polygon points="{pts}" fill="none" stroke="#000" stroke-width="3"/>')
    poly = native_metrics(rgb, octagon, target_svg=truth, enlarge=4)
    assert poly["gt4x_f1"] < exact["gt4x_f1"]
    assert poly["gt4x_chamfer_px"] > exact["gt4x_chamfer_px"]
