"""How a clip's picture moved, role `camera-motion`: a video file in, a per-frame track of the content's shift, zoom and roll out. Asked for by
strata-reels (Jonathan, 2026-12-09): a handheld clip's shake is measured here and played back on a still by strata-python's `camera` effect
(`MotionTrack`), so a photograph moves as the tape's camera did. No model: classical OpenCV on the CPU (vram_gb = 0); Jonathan asked whether a GPU
is needed: it is not, a global motion of a small frame is a few hundred feature points per step.

Method: each step takes the frame at the sample rate, scales it to `size` wide, grey, finds corner features (Shi-Tomasi) in the earlier frame, follows
them with pyramidal Lucas-Kanade, and fits a SIMILARITY (shift, uniform scale, turn: `estimateAffinePartial2D`, RANSAC) to the moves, so a moving
person among the corners is thrown out as an outlier when the background supplies most of the features (RANSAC does not know what a person is: a big textured figure on a flat wall can win) and the camera's own motion is what is left. The step's shift is where the frame's centre went;
steps are summed into a track from the first frame (dx, dy as fractions of the frame's width and height, content right and down positive; zoom as the
cumulative change of size, 0.01 one per cent larger; roll in degrees, clockwise positive), which is `MotionTrack`'s own meaning. A step with too few
features or too few inliers repeats the last motion's shape as no motion (and is counted in `lost`), so one dark or blurred frame does not jump the track.

The slow part of a track is a deliberate pan or push, which a still should not inherit; `highpass` (seconds, default 1) takes it out the way
`strata_python.effects.camera.shake_only` does (each value less the average round it; the average is truncated at the ends of the track, so a steady pan leaves a small residue in the first and last half-second), 0 keeps the raw track. A track is clipped to the limits
`MotionTrack` accepts (0.5 of the frame, 10 degrees) and `clipped` says so if it had to.

options (models.toml): size (width a frame is looked at, default 320).
params:
  path       the video file
  start      seconds into the file (default 0)
  seconds    how long a stretch to follow (default 30, at most 120)
  rate       frames a second of the track (default the file's, at most 30)
  highpass   seconds of the average taken out (default 1; 0 keeps the whole track)
Answer: {rate, frames, dx, dy, zoom, roll (lists), peak: {dx, dy, zoom, roll} the largest absolute values, lost (steps with no usable motion), clipped (bool),
seconds, source: {width, height, fps}, version, model}."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stratamodels.runtimes import RunError

VERSION = 1

SIZE = 320
MAX_RATE = 30.0
DEFAULT_SECONDS = 30.0
MAX_SECONDS = 120.0
FEATURES = 400  # corners per step
MIN_FEATURES = 12  # fewer followed corners than this and the step is lost
MIN_INLIERS = 8
LIMITS = {"dx": 0.5, "dy": 0.5, "zoom": 0.5, "roll": 10.0}  # strata_python.effects.camera.MotionTrack's own


def load(model: Any, models_dir: str) -> dict[str, Any]:
    return dict(size=int(dict(model.options).get("size", SIZE)))


def unload(handle: dict[str, Any]) -> None:
    handle.clear()


def step(prev: NDArray[np.uint8], cur: NDArray[np.uint8]) -> tuple[float, float, float, float] | None:
    """The camera's move between two grey frames as `(dx, dy, log_scale, roll_degrees)`, the shift being where the centre of the picture went in
    pixels, or None when there was nothing to follow. Pure."""
    import cv2

    pts = cv2.goodFeaturesToTrack(prev, maxCorners=FEATURES, qualityLevel=0.01, minDistance=7, blockSize=7)
    if pts is None or len(pts) < MIN_FEATURES:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    good = ok.reshape(-1) == 1
    if int(good.sum()) < MIN_FEATURES:
        return None
    m, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if m is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        return None
    a, b = float(m[0, 0]), float(m[1, 0])
    scale = max(math.hypot(a, b), 1e-6)
    h, w = prev.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    x = m[0, 0] * cx + m[0, 1] * cy + m[0, 2]
    y = m[1, 0] * cx + m[1, 1] * cy + m[1, 2]
    return float(x - cx), float(y - cy), math.log(scale), math.degrees(math.atan2(b, a))


def high(v: list[float], rate: float, seconds: float) -> list[float]:
    """Each value less the average over `seconds` round it (the same arithmetic as strata_python.effects.camera.shake_only). Pure."""
    half = max(1, round(seconds * rate / 2))
    total = [0.0]
    for x in v:
        total.append(total[-1] + x)
    out = []
    for i in range(len(v)):
        lo, hi = max(0, i - half), min(len(v), i + half + 1)
        out.append(v[i] - (total[hi] - total[lo]) / (hi - lo))
    return out


def track(steps: list[tuple[float, float, float, float] | None], width: int, height: int) -> dict[str, list[float]]:
    """Steps summed into a track from the first frame; a lost step is no motion. Pure."""
    dx, dy, lz, roll = [0.0], [0.0], [0.0], [0.0]
    for s in steps:
        sx, sy, sz, sr = s if s is not None else (0.0, 0.0, 0.0, 0.0)
        dx.append(dx[-1] + sx / width)
        dy.append(dy[-1] + sy / height)
        lz.append(lz[-1] + sz)
        roll.append(roll[-1] + sr)
    return dict(dx=dx, dy=dy, zoom=[math.exp(z) - 1 for z in lz], roll=roll)


def number(params: dict[str, Any], name: str, default: float) -> float:
    """A numeric param; a null, a word or a list is a RunError (a plain ValueError would unload the model)."""
    v = params.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise RunError(f"{name} is a number") from None


def run(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    import cv2

    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise RunError("path is a video file that exists")
    start = number(params, "start", 0.0)
    seconds = number(params, "seconds", DEFAULT_SECONDS)
    highpass = number(params, "highpass", 1.0)
    for name, v in (("start", start), ("seconds", seconds), ("highpass", highpass)):
        if not math.isfinite(v) or v < 0:
            raise RunError(f"{name} is a number of seconds, 0 or more")
    if not 0 < seconds <= MAX_SECONDS:
        raise RunError(f"seconds is above 0 and at most {MAX_SECONDS:g}")
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise RunError("the file could not be opened as a video")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            raise RunError("the video has no frame rate")
        asked = number(params, "rate", 0.0) or fps
        if not math.isfinite(asked) or asked <= 0:
            raise RunError("rate is a number of frames a second above 0")
        rate = min(asked, MAX_RATE, fps)
        src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = min(handle["size"], src_w)
        height = max(2, round(src_h * width / src_w))
        first = round(start * fps)
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        wanted = int(seconds * rate) + 1
        steps: list[tuple[float, float, float, float] | None] = []
        prev: NDArray[np.uint8] | None = (
            None  # only the last frame is kept: a clip's worth of pictures would be gigabytes
        )
        taken = 0
        index = 0  # frames read from `first`
        next_at = 0.0  # the file-frame number the next sample is taken at
        while taken < wanted:
            if not cap.grab():
                break
            if index >= round(next_at):
                ok, frame = cap.retrieve()
                if not ok:
                    break
                small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                cur = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    steps.append(step(prev, cur))
                prev = cur
                taken += 1
                next_at += fps / rate
            index += 1
    finally:
        cap.release()
    if taken < 2:
        raise RunError("fewer than two frames to follow in that stretch of the video")
    lost = sum(s is None for s in steps)
    t = track(steps, width, height)
    if highpass > 0:
        t = {k: high(v, rate, highpass) for k, v in t.items()}
    clipped = False
    for k, limit in LIMITS.items():
        if any(abs(v) > limit for v in t[k]):
            clipped = True
            t[k] = [max(-limit, min(limit, v)) for v in t[k]]
    peak = {k: round(max(abs(v) for v in vals), 5) for k, vals in t.items()}
    return dict(
        rate=round(rate, 4),
        frames=len(t["dx"]),
        **{k: [round(v, 6) for v in vals] for k, vals in t.items()},
        peak=peak,
        lost=lost,
        clipped=clipped,
        seconds=round(len(t["dx"]) / rate, 3),
        source=dict(width=src_w, height=src_h, fps=round(fps, 4)),
        version=VERSION,
    )
