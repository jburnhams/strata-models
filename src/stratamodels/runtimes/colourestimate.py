"""The fix for a shot's colour, role `colour-estimate`: a few frames of each shot in, bounded grade parameters out. Asked for by strata-reels,
which keeps one grade per shot of a tape (levels, white balance, saturation) and applies it in the render, before the project's look.

No model: plain numpy on Pillow's pictures (the CPU, vram_gb = 0). Jonathan, 2026-12-07 and 2026-12-08: neutralise per shot, on by default,
as a flat and consistent base for a look (a LUT) to sit on, not to make the shot look better by itself; the settings are the ones that measured
best on a real tape (docs/progress.md, scripts/evals/colour_neutralise.py). Design: strata-reels docs/overview.md section 6b.

  white balance. Shades of grey (Minkowski mean of power 6: between grey-world, which a large coloured surface fools, and max-RGB, which one
  highlight fools) of the pixels that are neither near black nor clipped, the borders, the tape's head-switching noise at the bottom and
  letterbox black left out. The gains are limited to 1 +- MAX_CAST (15 %) and kept luma-neutral, so the correction cannot change how light the
  shot is.

Three more corrections exist and are off, because on the tape each measured worse for this purpose:
  levels (`levels`, 0 to 1): the darkest and lightest 1 % of the lightness become black and white (black never raised past MAX_BLACK, white
  never lowered past MIN_WHITE). It evens out black and white points but clipped shadows and matched surfaces across shots worse than no fix.
  saturation (`max_lift`, 1 = none): raise a washed-out shot towards TARGET_CHROMA.
  dominant hue (`halve_dominant`): halve the white balance when one hue dominates; on the tape that was most shots.

Everything is computed in the picture's own encoded RGB, the space the render's filters (strata-python grade.fix_filters: colorlevels, then
colorchannelmixer gains, then eq saturation) act in, in that order, and each step is measured after the one before it is applied.

options (models.toml): size (the width a frame is looked at, default 160), amount (0 to 1, how much of every correction is kept, default 1),
levels (0 to 1, default 0), max_lift (1 to 3, default 1), halve_dominant (default false).
params:
  shots    a list of shots, each a list of frame files (a shot's frames spread over its length, a few of them: one frame is a noisy sample)
  amount   overrides the model's option for this job
  power    Minkowski power of the white estimate (default 6; 1 is grey-world, 12 and up approaches max-RGB), for the eval
  max_cast cap on how far a gain may go from 1 (default 0.15), for the eval
Answer: {shots: [{grade: {black, white, gain: [r, g, b], saturation}, frames, cast (the correction before the cap), dominant (the hue share),
light (what the shot says about its light, `light_of`: cct, tint (the signed distance from the black body locus in (u, v): green positive, magenta negative, 0 where there is no temperature at all), mean_luma, spread, clipped, crushed, warmth, exposure, confidence; null for a black shot),
error (only when no frame could be read)}], version, model}. A shot whose frames cannot be read has the identity grade and an `error`; the job
does not fail for it. A grade is exactly what strata-python's `grade.Grade` takes."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from stratamodels.runtimes import RunError

VERSION = 3  # bump with any change that moves a grade: reels keys its stored grades on it

SIZE = 160
CROP = (
    0.04,
    0.03,
    0.04,
    0.08,
)  # left, top, right, bottom: the border, and head-switching noise at the foot of a VHS frame
BAR_LUMA = 0.02  # a pixel this dark is a letterbox bar, not the shot's black
PERCENTILE = 1.0
MAX_BLACK = 0.10
MIN_WHITE = 0.88
SHADES_POWER = 6.0
USABLE = (0.08, 0.97)  # the lightness of a pixel that says something about the light: not near black, not clipped
MAX_CAST = 0.15
DOMINANT_SHARE = 0.8
DOMINANT_DEGREES = 30.0
TARGET_CHROMA = 0.14
MAX_LIFT = 1.25  # the lift `max_lift` was first tried at; off by default
LUMA = np.array([0.299, 0.587, 0.114], np.float32)  # tape's Rec.601 weights, the same family as the frames' picture

# How the light is read (`light`, below). Descriptive and classical: no model, constants not yet measured on footage from several cameras.
CLIP_LUMA = 0.97  # lighter than this is clipped; darker than CRUSH_LUMA is crushed
CRUSH_LUMA = 0.08
WARM_BELOW_K = 5000.0  # the label of the light's colour temperature: a grey picture reads 6500 K (D65, the white of the encoding), tungsten about 3000, shade 8000
COOL_ABOVE_K = 7500.0
LOW_KEY_LUMA = 0.25
HIGH_KEY_LUMA = 0.60
CLIPPED_SHARE = 0.08  # a shot with this much clipped reads as over-exposed whatever its mean
SRGB_TO_XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32
)  # the colour matrix of encoded sRGB/Rec.709 primaries, the family the frames are in

Frame = NDArray[np.float32]


def load(model: Any, models_dir: str) -> dict[str, Any]:
    opts = dict(model.options)
    amount = float(opts.get("amount", 1.0))
    if not 0.0 <= amount <= 1.0:
        raise RunError("amount is 0 to 1")
    levels = float(opts.get("levels", 0.0))
    if not 0.0 <= levels <= 1.0:
        raise RunError("levels is 0 to 1")
    max_lift = float(opts.get("max_lift", 1.0))
    if not 1.0 <= max_lift <= 3.0:
        raise RunError("max_lift is 1 to 3")
    return dict(
        size=int(opts.get("size", SIZE)),
        amount=amount,
        levels=levels,
        max_lift=max_lift,
        halve_dominant=bool(opts.get("halve_dominant", False)),
    )


def unload(handle: dict[str, Any]) -> None:
    handle.clear()


def read(path: str, size: int) -> Frame:
    """One frame as float32 (H, W, 3) in 0..1, scaled to `size` wide and cropped of its borders; raises RunError if it cannot be read."""
    if not isinstance(path, str) or not os.path.isfile(path):
        raise RunError(f"no such image: {path!r}")
    try:
        with Image.open(path) as im:
            im.draft("RGB", (size * 2, size * 2))
            im = im.convert("RGB")
            h = max(8, round(im.height * size / im.width))
            a = np.asarray(im.resize((size, h), Image.Resampling.BILINEAR), np.float32) / 255.0
    except OSError as e:
        raise RunError(f"cannot read {path}: {e}") from e
    left, top, right, bottom = CROP
    y0, y1 = int(h * top), h - int(h * bottom)
    x0, x1 = int(size * left), size - int(size * right)
    return a[y0:y1, x0:x1]


def _hue(px: NDArray[np.float32]) -> NDArray[np.float32]:
    """Hue in degrees of (N, 3) pixels (0 where grey)."""
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    mx, mn = px.max(axis=1), px.min(axis=1)
    d = np.where(mx - mn == 0, 1.0, mx - mn)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    return np.where(mx - mn == 0, 0.0, h).astype(np.float32)


def dominant_share(px: NDArray[np.float32]) -> float:
    """The share of the coloured pixels within DOMINANT_DEGREES of the most common hue (0 when none is coloured)."""
    chroma = px.max(axis=1) - px.min(axis=1)
    coloured = px[chroma > 0.08]
    if len(coloured) < 20:
        return 0.0
    hue = _hue(coloured)
    best = 0
    for centre in np.arange(0.0, 360.0, 15.0):
        d = np.abs((hue - centre + 180.0) % 360.0 - 180.0)
        best = max(best, int((d <= DOMINANT_DEGREES).sum()))
    return best / len(coloured)


MAX_DUV = 0.05  # CIE: a correlated colour temperature means something only within 0.05 (u, v) of the Planckian locus


def temperature_of(rgb: NDArray[np.float32]) -> tuple[float | None, float | None]:
    """The correlated colour temperature, in kelvin, of a colour that is white under the light (encoded RGB, only its channel ratios matter;
    McCamy's approximation of the chromaticity), and its signed distance from the black body locus in CIE 1960 (u, v) (`duv`: positive above
    the locus, towards green, negative below it, towards magenta). The temperature is None where the colour is more than MAX_DUV from the
    locus (a strong tint, a green or blue light), where the number means nothing; both are None where the chromaticity is off the chart the
    approximation is made for."""
    lin = np.power(np.maximum(rgb, 1e-4), 2.2)
    xyz = SRGB_TO_XYZ @ lin
    total = float(xyz.sum())  # positive: no channel is below 1e-4
    x, y = float(xyz[0]) / total, float(xyz[1]) / total
    if y <= 0.1:
        return None, None
    n = (x - 0.3320) / (0.1858 - y)
    cct = 449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33
    if not 1500.0 <= cct <= 20000.0:
        return None, None
    d = -2.0 * x + 12.0 * y + 3.0
    u, v = 4.0 * x / d, 6.0 * y / d  # CIE 1960 (u, v), where the distance to the locus is measured
    t = cct  # the locus at this temperature (Krystek 1985)
    ut = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t)
    vt = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t)
    duv = math.copysign(math.hypot(u - ut, v - vt), v - vt)
    return (cct if abs(duv) <= MAX_DUV else None), duv


def light_of(px: NDArray[np.float32]) -> dict[str, Any]:
    """What the shot says about the light it was taken in, from its pixels as they are (before any correction): the colour of the light (its
    temperature and its green-to-magenta tint), how light and how contrasty it is, how much is clipped or crushed, and the two plain words for
    them. `confidence` (0 to 1) is lower where the light's colour is a guess: one hue taking over the picture (a red wall is not a red light), or
    few pixels that say anything about the light. Pure."""
    luma = px @ LUMA
    lit = luma[luma > BAR_LUMA]
    # The light's colour from the picture as it is, never from the corrected one, so `amount` and `levels` do not move it; its own count of the
    # pixels that say something about the light (before any fallback to all of them) is what the confidence stands on.
    lum_ok = (luma > USABLE[0]) & (luma < USABLE[1]) & (px.max(axis=1) < 0.995)
    ok = px[lum_ok]
    illum = np.power(np.mean(np.power(ok if len(ok) >= 50 else px, SHADES_POWER), axis=0), 1.0 / SHADES_POWER)
    chroma = px.max(axis=1) - px.min(axis=1)
    # One hue taking over *the picture*: the share of the coloured pixels in the commonest hue, times how much of the picture is coloured, so a
    # small red object in a grey shot does not make the grey, which the light is read from, doubtful.
    share = dominant_share(px) * float((chroma > 0.08).mean())
    mean = float(lit.mean()) if len(lit) else 0.0
    spread = float(np.percentile(lit, 95) - np.percentile(lit, 5)) if len(lit) else 0.0
    clipped = float((lit > CLIP_LUMA).mean()) if len(lit) else 0.0
    crushed = float((lit < CRUSH_LUMA).mean()) if len(lit) else 0.0
    white = illum / max(
        float(illum.max()), 1e-3
    )  # by the largest channel: no channel is pushed past 1 and the ratios are kept
    cct, duv = temperature_of(white)
    tint = (
        0.0 if duv is None else duv
    )  # signed distance from the black body locus: > 0 green, < 0 magenta (a warm light is not a tint)
    warmth = "unknown" if cct is None else "warm" if cct < WARM_BELOW_K else "cool" if cct > COOL_ABOVE_K else "neutral"
    exposure = (
        "high-key"
        if mean > HIGH_KEY_LUMA or clipped > CLIPPED_SHARE
        else "low-key"
        if mean < LOW_KEY_LUMA
        else "normal"
    )
    confidence = max(0.0, min(1.0, (1.0 - share) * min(1.0, len(ok) / 500.0)))
    return dict(
        cct=None if cct is None else round(cct),
        tint=round(tint, 4),
        mean_luma=round(mean, 3),
        spread=round(spread, 3),
        clipped=round(clipped, 3),
        crushed=round(crushed, 3),
        warmth=warmth,
        exposure=exposure,
        confidence=round(confidence, 3),
    )


def estimate(
    frames: list[Frame],
    amount: float = 1.0,
    levels: float = 0.0,
    max_lift: float = 1.0,
    halve_dominant: bool = False,
    power: float = SHADES_POWER,
    max_cast: float = MAX_CAST,
) -> dict[str, Any]:
    """The grade of one shot from its frames (every frame's pixels pooled). Pure. `power` is the Minkowski power of the white estimate
    (1 grey-world, 6 shades of grey, large = max-RGB) and `max_cast` the cap on a gain's distance from 1: both are the eval's to vary."""
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    luma = px @ LUMA
    lit = px[luma > BAR_LUMA]
    if len(lit) < 50:  # a black shot has nothing to measure
        return dict(grade=_grade(0.0, 1.0, (1.0, 1.0, 1.0), 1.0), cast=[1.0, 1.0, 1.0], dominant=0.0, light=None)
    light = light_of(
        lit
    )  # before any correction can end the estimate early: what the picture says does not depend on the options
    ll = lit @ LUMA
    black = float(np.clip(np.percentile(ll, PERCENTILE), 0.0, MAX_BLACK))
    white = float(np.clip(np.percentile(ll, 100.0 - PERCENTILE), MIN_WHITE, 1.0))
    black, white = amount * levels * black, 1.0 - amount * levels * (1.0 - white)
    levelled = np.clip((lit - black) / (white - black), 0.0, 1.0)

    lum = levelled @ LUMA
    usable = levelled[(lum > USABLE[0]) & (lum < USABLE[1]) & (levelled.max(axis=1) < 0.995)]
    if len(usable) < 50:
        usable = levelled
    illum = np.power(np.mean(np.power(usable, power), axis=0), 1.0 / power)
    gains = float(illum.mean()) / np.maximum(illum, 1e-3)
    if not float(gains @ LUMA) > 0.0:  # no measurable light (a flat dark frame): keep the levels, identity colour
        return dict(grade=_grade(black, white, (1.0, 1.0, 1.0), 1.0), cast=[1.0, 1.0, 1.0], dominant=0.0, light=light)
    gains = gains / float(gains @ LUMA)  # luma-neutral: the correction moves colour, not light
    cast = [float(g) for g in gains]
    share = dominant_share(levelled)
    keep = amount * (0.5 if halve_dominant and share >= DOMINANT_SHARE else 1.0)
    # One common factor brings the largest gain within the cap, so the deviations still sum to zero over the luma weights
    # (clipping each gain alone would not): the cap first, then how much of it is kept.
    deviation = gains - 1.0
    deviation = deviation * min(1.0, max_cast / max(float(np.abs(deviation).max()), 1e-9))
    gains = 1.0 + keep * deviation

    balanced = np.clip(levelled * gains, 0.0, 1.0)
    chroma = float(np.mean(balanced.max(axis=1) - balanced.min(axis=1)))
    lift = 1.0 + amount * min(max_lift - 1.0, max(0.0, TARGET_CHROMA / max(chroma, 1e-3) - 1.0))
    return dict(
        grade=_grade(black, white, tuple(float(g) for g in gains), lift),
        cast=cast,
        dominant=round(share, 3),
        light=light,
    )


def _grade(black: float, white: float, gain: tuple[float, ...], saturation: float) -> dict[str, Any]:
    return dict(
        black=round(black, 4), white=round(white, 4), gain=[round(g, 4) for g in gain], saturation=round(saturation, 4)
    )


def run(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    shots = params.get("shots")
    if not isinstance(shots, list) or not all(isinstance(s, list) for s in shots):
        raise RunError("shots is a list of shots, each a list of frame files")
    amount = float(params.get("amount", handle["amount"]))
    if not 0.0 <= amount <= 1.0:
        raise RunError("amount is 0 to 1")
    power = float(params.get("power", SHADES_POWER))
    max_cast = float(params.get("max_cast", MAX_CAST))
    if not (math.isfinite(power) and math.isfinite(max_cast)) or power < 1.0 or not 0.0 < max_cast <= 1.0:
        raise RunError("power is at least 1 (1 grey-world, 6 shades of grey) and max_cast is above 0 and at most 1")
    out: list[dict[str, Any]] = []
    for paths in shots:
        frames: list[Frame] = []
        errors: list[str] = []
        for p in paths:
            try:
                frames.append(read(p, handle["size"]))
            except RunError as e:
                errors.append(str(e))
        if not frames:
            out.append(
                dict(
                    grade=_grade(0.0, 1.0, (1.0, 1.0, 1.0), 1.0),
                    frames=0,
                    light=None,
                    error=errors[0] if errors else "no frames",
                )
            )
            continue
        item = estimate(frames, amount, handle["levels"], handle["max_lift"], handle["halve_dominant"], power, max_cast)
        item["frames"] = len(frames)
        out.append(item)
    return dict(shots=out, version=VERSION)
