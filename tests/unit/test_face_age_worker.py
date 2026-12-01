"""Unit tests for workers/face_age.py helpers and F7 age eval metrics."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

WORKERS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "src",
    "stratamodels",
    "workers",
)
if WORKERS_DIR not in sys.path:
    sys.path.insert(0, WORKERS_DIR)


def test_face_age_crop_and_tta_helpers():
    import face_age

    bgr = np.zeros((200, 300, 3), dtype=np.uint8)
    crop = face_age._crop_box(bgr, [100, 50, 140, 90], margin=0.25)
    assert crop.shape == (60, 60, 3)

    body = face_age._estimate_body_crop(bgr, [100, 50, 140, 90])
    assert body is not None and body.shape[0] > 60 and body.shape[1] > 60
    assert face_age._estimate_body_crop(bgr, None) is None

    assert len(face_age._tta_specs(1)) == 1
    assert len(face_age._tta_specs(5)) == 5
    assert len(face_age._tta_specs(99)) == 5


def test_face_age_eval_metrics():
    from stratamodels.evals import metrics as M

    item = {"reference": {"age": 10.0}}
    out = {"age": 12.5, "age_std": 0.4}
    assert M.METRICS["age_mae"].score(item, out, None) == pytest.approx(2.5)
    assert M.METRICS["age_bias"].score(item, out, None) == pytest.approx(2.5)
    assert M.METRICS["age_within_3"].score(item, out, None) is True
    assert M.METRICS["age_within_5"].score(item, out, None) is True
    assert M.METRICS["age_tta_std"].score(item, out, None) == pytest.approx(0.4)

    out_far = {"age": 4.0, "age_std": 1.2}
    assert M.METRICS["age_mae"].score(item, out_far, None) == pytest.approx(6.0)
    assert M.METRICS["age_bias"].score(item, out_far, None) == pytest.approx(-6.0)
    assert M.METRICS["age_within_3"].score(item, out_far, None) is False
    assert M.METRICS["age_within_5"].score(item, out_far, None) is False

    # Failed jobs return None for accuracy metrics
    assert M.METRICS["age_mae"].score(item, None, "boom") is None
    assert M.METRICS["age_within_3"].score(item, None, "boom") is None
