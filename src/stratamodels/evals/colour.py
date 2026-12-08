"""Colour arithmetic for the `colour-neutralise-auto` eval: apply a `colour-estimate` grade to a picture, degrade a clean picture in a known way, and
measure how far two pictures are apart in CIE Lab (delta E 2000).

Why it exists: an estimator's quality is not its parameters but what is left once they are applied. The dataset builder (scripts/evals/
colour_shots.py) takes a clean picture, spoils it by a known cast, fade or loss of colour, and keeps the clean one as the reference; a metric
then applies the candidate's grade to the spoiled picture and measures the distance to the clean one. The grade is applied in the picture's
encoded RGB, in the order strata-python's `grade.fix_filters` uses (levels, then channel gains, then saturation), so the number is what the render
would leave: ffmpeg's `colorlevels` and `colorchannelmixer` are the first two exactly; `eq=saturation` scales the colour difference from luma (it
works on U and V around grey in Rec.601), which is what `saturate` does here. Not bit-exact to ffmpeg's 8-bit arithmetic, and the eval says so.

The distance is a reading of a synthetic corruption, not of taste: a cast taken out is closer to the clean picture, but a candidate may still look
worse (a sunset pulled to grey is "closer" to a picture that was a sunset in the first place only if the corruption was a cast, which it was not).
So the dataset has clean items too (kind `clean`: nothing was done to them), where any movement from the picture is harm."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from stratamodels.colourmath import srgb_to_lab

Frame = NDArray[np.float32]
LUMA = np.array([0.299, 0.587, 0.114], np.float32)  # Rec.601, the weights of the tape and of eq's saturation
SIZE = (
    160  # the width pictures are measured at: delta E needs no more, and the same picture always gives the same number
)


def read(path: str, size: int = SIZE) -> Frame:
    """A picture as float32 (H, W, 3) in 0..1, scaled to `size` wide (the same read for every metric)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        h = max(8, round(im.height * size / im.width))
        return np.asarray(im.resize((size, h), Image.Resampling.BILINEAR), np.float32) / 255.0


def saturate(a: Frame, s: float) -> Frame:
    """Scale the colour difference from luma by `s`, the way ffmpeg's eq saturation scales U and V."""
    y = (a @ LUMA)[..., None]
    return (y + s * (a - y)).astype(np.float32)


def apply_grade(a: Frame, grade: dict[str, Any] | None) -> Frame:
    """A picture with a `colour-estimate` grade ({black, white, gain: [r, g, b], saturation}) applied; the identity when `grade` is None."""
    if not grade:
        return a
    black, white = float(grade.get("black", 0.0)), float(grade.get("white", 1.0))
    gain = np.asarray(grade.get("gain", (1.0, 1.0, 1.0)), np.float32)
    out = np.clip((a - black) / max(white - black, 1e-6), 0.0, 1.0)
    out = np.clip(out * gain, 0.0, 1.0)
    return np.clip(saturate(out, float(grade.get("saturation", 1.0))), 0.0, 1.0)


def degrade(
    a: Frame,
    gain: tuple[float, float, float] = (1, 1, 1),
    lift: float = 0.0,
    drop: float = 0.0,
    saturation: float = 1.0,
) -> Frame:
    """A picture spoiled the way tape and cheap cameras spoil one, in the same encoded RGB `apply_grade` works in: the colour first loses
    saturation, then a channel cast multiplies, then the blacks lift by `lift` and the whites drop by `drop` (a fade). The order is the inverse of
    the grade's, so a perfect estimator could undo it exactly (up to what clipping lost)."""
    out = saturate(a, saturation)
    out = np.clip(out * np.asarray(gain, np.float32), 0.0, 1.0)
    return np.clip(lift + out * (1.0 - lift - drop), 0.0, 1.0).astype(np.float32)


_lab = srgb_to_lab  # the eval's old name for it


def delta_e(a: Frame, b: Frame) -> float:
    """Mean CIEDE2000 between two pictures of the same size."""
    return float(np.mean(delta_e_lab(_lab(a), _lab(b))))


def delta_e_lab(lab1: NDArray[np.float64], lab2: NDArray[np.float64]) -> NDArray[np.float64]:
    """CIEDE2000 of each pair of Lab colours (last axis L, a, b; Sharma, Wu and Dalal 2005, kL = kC = kH = 1)."""
    L1, a1, b1 = np.moveaxis(lab1, -1, 0)
    L2, a2, b2 = np.moveaxis(lab2, -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    G = 0.5 * (1 - np.sqrt((((C1 + C2) / 2) ** 7) / (((C1 + C2) / 2) ** 7 + 25.0**7)))
    ap1, ap2 = (1 + G) * a1, (1 + G) * a2
    Cp1, Cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    hp1 = np.degrees(np.arctan2(b1, ap1)) % 360
    hp2 = np.degrees(np.arctan2(b2, ap2)) % 360
    dL, dC = L2 - L1, Cp2 - Cp1
    dh = hp2 - hp1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(Cp1 * Cp2 == 0, 0.0, dh)
    dH = 2 * np.sqrt(Cp1 * Cp2) * np.sin(np.radians(dh) / 2)
    Lm, Cm = (L1 + L2) / 2, (Cp1 + Cp2) / 2
    hsum = hp1 + hp2
    hm = np.where(
        Cp1 * Cp2 == 0,
        hsum,
        np.where(np.abs(hp1 - hp2) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)),
    )
    T = (
        1
        - 0.17 * np.cos(np.radians(hm - 30))
        + 0.24 * np.cos(np.radians(2 * hm))
        + 0.32 * np.cos(np.radians(3 * hm + 6))
        - 0.20 * np.cos(np.radians(4 * hm - 63))
    )
    SL = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cm, 1 + 0.015 * Cm * T
    RC = 2 * np.sqrt(Cm**7 / (Cm**7 + 25.0**7))
    RT = -np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2)))) * RC
    de = np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH))
    return de


def stand_in_look(a: Frame) -> Frame:
    """A fixed, deliberately non-linear colour look (warm highlights, cool shadows, an S curve, a little extra colour) standing in for a LUT: what
    matters to `look_de` is that the same look is applied to a graded and to a clean picture, so a neutraliser that leaves a different cast in each
    variant gets pushed to different places. It is not one of reels' looks and is not meant to be nice."""
    x = np.clip(a, 0.0, 1.0)
    x = x * x * (3 - 2 * x) * 0.6 + x * 0.4  # S curve
    luma = (x @ LUMA)[..., None]
    tint = np.concatenate([1.0 + 0.10 * luma, 1.0 + 0.0 * luma, 1.0 - 0.12 * luma], axis=-1)  # warm light, cool dark
    return np.clip(saturate(np.clip(x * tint, 0, 1), 1.15), 0.0, 1.0)


def mean_ab(frames: list[Frame]) -> tuple[float, float]:
    """The mean (a, b) in Lab over the pixels of `frames` that say something about the colour: lightness 15 to 90, nothing clipped."""
    lab = np.concatenate([_lab(f).reshape(-1, 3) for f in frames])
    raw = np.concatenate([f.reshape(-1, 3) for f in frames])
    keep = (lab[:, 0] > 15) & (lab[:, 0] < 90) & (raw.max(axis=1) < 0.99) & (raw.min(axis=1) > 0.01)
    if keep.sum() < 20:
        keep = np.ones(len(lab), bool)
    return float(lab[keep, 1].mean()), float(lab[keep, 2].mean())


def newly_clipped(before: Frame, after: Frame) -> float:
    """The share of channel values at 0 or 1 in `after` that were strictly inside the range in `before`."""
    return float(np.mean(((after <= 0.0) | (after >= 1.0)) & (before > 0.0) & (before < 1.0)))


def clipped_share(a: Frame) -> float:
    """The share of channel values at 0 or 1 (a crushed or blown pixel)."""
    return float(np.mean((a <= 0.0) | (a >= 1.0)))


def _readable(paths: list[str]) -> list[Frame] | None:
    """The pictures at `paths`, or None when one is missing or cannot be decoded (a corrupt file is not a score)."""
    out = []
    for p in paths:
        if not os.path.isfile(p):
            return None
        try:
            out.append(read(p))
        except (OSError, ValueError):  # PIL's UnidentifiedImageError is an OSError, a truncated file a ValueError
            return None
    return out


def load_graded(item: dict[str, Any], output: dict[str, Any]) -> tuple[list[Frame], dict[str, Any]] | None:
    """(the item's frames, the grade the answer gives for them), or None when the item has no frames, the answer no grade or a frame cannot be
    read. Needs no clean reference: the measures that read only the graded picture start here."""
    shots = (item.get("input") or {}).get("shots") or []
    shot = ((output or {}).get("shots") or [None])[0]
    if not shots or not shots[0] or not isinstance(shot, dict) or not isinstance(shot.get("grade"), dict):
        return None
    frames = _readable(list(shots[0]))
    return None if frames is None else (frames, shot["grade"])


def load_pair(item: dict[str, Any], output: dict[str, Any]) -> tuple[list[Frame], list[Frame], dict[str, Any]] | None:
    """(the degraded frames, the clean ones, the grade) of an item and the colour-estimate answer to it, or None when the item has no reference
    pictures, the answer has no grade, or a file cannot be read."""
    clean = (item.get("reference") or {}).get("clean")
    graded = load_graded(item, output)
    if not clean or graded is None or len(clean) != len(graded[0]):
        return None
    reference = _readable(list(clean))
    return None if reference is None else (graded[0], reference, graded[1])


# ---- colour-transfer ---------------------------------------------------------------------------------------------------------------------------

LOOKS: dict[str, dict[str, Any]] = {
    "warm": dict(gain=(1.12, 1.0, 0.88)),
    "teal": dict(gain=(0.90, 1.02, 1.10), saturation=1.2),
    "faded-film": dict(gain=(1.04, 1.0, 0.94), lift=0.06, drop=0.08, saturation=0.8),
    "stand-in": dict(),  # stand_in_look: a non-linear S curve with a warm and a cool end, which no affine map reproduces
}


def apply_look(a: Frame, name: str) -> Frame:
    """A named look of LOOKS put on a clean picture: the thing a reference still has that the footage should be given."""
    if name == "stand-in":
        return stand_in_look(a)
    return degrade(a, **LOOKS[name])


def load_transfer(item: dict[str, Any], output: dict[str, Any]) -> tuple[list[Frame], list[Frame], Any] | None:
    """(source frames, the same frames with the look put on, the table of the cube the candidate wrote), or None when anything cannot be read."""
    from stratamodels.colourmath import read_cube

    ref = item.get("reference")
    paths = (item.get("input") or {}).get("source")
    cube = output.get("cube") if isinstance(output, dict) else None
    if not isinstance(ref, dict) or not isinstance(paths, list) or not isinstance(cube, str):
        return None
    src, truth = _readable(paths), _readable(ref.get("truth") or [])
    if src is None or truth is None or len(src) != len(truth):
        return None
    try:
        return src, truth, read_cube(cube)
    except (OSError, ValueError):
        return None
