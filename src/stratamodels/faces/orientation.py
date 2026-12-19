"""Which way up a picture is: the quarter turn a picture lying on its side (a scan, a phone picture with no EXIF turn) needs.

Two signals. The eye line of every face in a picture says which pictures are candidates: all the faces lie the same quarter turn off upright (one
tilted head or a profile has the same eye line as a picture on its side, so the eye line alone decides nothing). A classifier on CLIP picture
embeddings then confirms it: the picture is looked at four ways (turned 0-3 quarter turns clockwise) and the way that looks most upright wins; a
picture is only turned when that beats how upright it looks as it is by a clear margin. The classifier is a small softmax head over the
`clip-vit-b-32` embedding, fitted by `fit` on pictures turned by known amounts (the whole archive is mostly upright, so it labels itself); it is
shipped as `orientation.npz`. On 40 pictures of upright faces it turned none; of 40 picked for a sideways eye line, 16 were turned, all of which
looked right by eye."""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import numpy as np

HEAD = os.path.join(os.path.dirname(__file__), "orientation.npz")
MODEL_ROLE = "image-embed"
MIN_GAIN = 0.3  # how much more upright the best turn must look than the picture as it is
QUARTER_TOLERANCE = 35.0  # degrees an eye line may be off an exact quarter turn and still count as lying on its side


def quarter_turns(kps: Any) -> int | None:
    """Quarter turns clockwise that bring a face upright by its eye line alone, or None when the line is too far from any quarter turn to say."""
    (x0, y0), (x1, y1) = kps[0], kps[1]
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    near = round(angle / 90.0)
    if abs(angle - near * 90.0) > QUARTER_TOLERANCE:
        return None
    return (-near) % 4


def candidate_turns(faces: list[dict]) -> int:
    """The quarter turn every face of a picture agrees it needs, else 0: a picture is a candidate only when all its landmarked faces lie the same way (not upright)."""
    seen = {quarter_turns(f["kps"]) for f in faces if len(f.get("kps") or []) == 5}
    if len(seen) != 1:
        return 0
    (only,) = seen
    return only or 0


@functools.lru_cache(maxsize=1)
def head() -> dict[str, Any]:
    with np.load(HEAD) as z:
        return dict(model=str(z["model"]), mu=z["mu"], sd=z["sd"], W=z["W"], b=z["b"])


def upright_odds(vectors: Any, h: dict[str, Any] | None = None) -> Any:
    """P(upright) of each embedding (rows), by the head."""
    h = h or head()
    z = ((np.asarray(vectors, dtype="float64") - h["mu"]) / h["sd"]) @ h["W"] + h["b"]
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=-1, keepdims=True))[..., 0]


def decide(four: Any, h: dict[str, Any] | None = None) -> tuple[int, float]:
    """(quarter turns clockwise to upright, gain) from the embeddings of one picture turned 0, 1, 2 and 3 quarter turns clockwise: the turn whose picture looks
    most upright, and how much more upright that looks than the picture as it is (0 when it needs no turn)."""
    odds = upright_odds(four, h)
    best = int(np.argmax(odds))
    return best, float(odds[best] - odds[0])


def confident(turns: int, gain: float, min_gain: float = MIN_GAIN) -> bool:
    return turns != 0 and gain >= min_gain


def fit(vectors: Any, *, lam: float = 1e-3, iters: int = 800, lr: float = 1.0) -> dict[str, Any]:
    """The head from embeddings of pictures turned by known amounts: `vectors` is (pictures, 4, dim), [i, r] being picture i turned r quarter turns clockwise
    (the picture is taken as upright, which an archive of mostly upright pictures is, so a few sideways ones only add noise). Softmax regression on the class r."""
    x = np.asarray(vectors, dtype="float64")
    flat, label = x.reshape(-1, x.shape[-1]), np.tile(np.arange(4), len(x))
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    z = (flat - mu) / sd
    w, b, y = np.zeros((z.shape[1], 4)), np.zeros(4), np.eye(4)[label]
    for _ in range(iters):
        s = z @ w + b
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        g = (p - y) / len(z)
        w -= lr * (z.T @ g + lam * w)
        b -= lr * g.sum(0)
    return dict(model="", mu=mu, sd=sd, W=w, b=b)
