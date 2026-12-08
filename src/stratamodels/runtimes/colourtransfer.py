"""A look from a reference still, role `colour-transfer`: some frames of footage and some frames of the picture it should resemble in, a 3D `.cube`
out. Asked for by strata-reels (Jonathan, 2026-12-08: intake footage from other sources and grade it to match), which applies the cube as the
project's look, with its strength slider, after the per-shot fix. No model: plain numpy on Pillow's pictures (the CPU, vram_gb = 0).

The statistics of the two sets of frames (every frame's pixels pooled, the borders, dark bars and clipped pixels left out) are compared in Lab, where
lightness and colour are apart, and a map from the footage's colours to the reference's is written as a 33-point cube. Three methods, because which
one holds up on tape is for the eval `colour-transfer` to say:

  reinhard  per channel mean and spread (Reinhard et al. 2001): the footage's mean moves to the reference's, its spread is scaled by the ratio
            limited to 0.5..2. Cheapest and gentlest; cannot rotate a hue.
  mkl       the whole covariance (Monge-Kantorovitch, Pitie and Kokaram 2007): an affine map that gives the footage the reference's mean and covariance,
            so a cast along a hue is moved, not only a mean. The covariances are regularised, so a nearly grey source does not explode.
  quantile  per channel histogram matching at 33 quantile knots between the 1st and 99th percentile, the slope of each segment limited to 0.3..3 (the
            approach of strata-stills' tonematch). Follows the tone curve, not only the mean and spread.

luma "keep" (default) moves only a and b: the reference's brightness is the reference's exposure, not a look, and the footage's own stays. "match"
moves L too. `max_shift` (default 12 Lab units) caps how far any colour is moved, by scaling the whole move down, so a reference of a different
subject (a snow scene for a living room) cannot do more than a strong look would. The cube starts from identity, so a colour the footage never had
is moved by the same smooth map and not left to chance.

`fix` (optional, a strata-python Grade as a dict: black, white, gain, saturation) is applied to the footage frames first, because the render applies the
shot's fix before the look: the cube is fitted to what it will be given.

options (models.toml): size (width a frame is looked at, default 160).
params:
  source     list of frame files of the footage
  reference  list of frame files of the picture(s) to match; several frames of different scenes with the look (a short clip) fit better than one still
  method     reinhard | mkl | quantile (default mkl)
  luma       keep | match (default keep)
  max_shift  cap on a colour's move in Lab units (default 12)
  fix        a grade applied to the source frames first (default none)
  out_dir    where to write the cube (default <data>/generated/<date>/colour-transfer-<n>)
Answer: {cube (path), size, method, luma, shift: {a, b, L} the move the cube makes to the source's mean colour, cap included, mean_source, mean_reference ([L, a, b]), scale (the factor
the shift cap applied to the largest move, 1 when it did not bite), version, model}."""

from __future__ import annotations

import datetime
import importlib
import math
import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stratamodels.colourmath import lab_to_srgb, srgb_to_lab
from stratamodels.runtimes import RunError
from stratamodels.runtimes.colourestimate import BAR_LUMA, LUMA, SIZE, read

VERSION = 1

METHODS = ("reinhard", "mkl", "quantile")
GRID = 33
MAX_SHIFT = 12.0  # measured on omarchy 2026-12-08: at 25, one reference of another scene was worse than no look (dE 7.94 against 5.57); a tighter cap and several reference frames were the part that helped
RATIO = (0.5, 2.0)  # reinhard: how much the spread may be scaled
SLOPE = (0.3, 3.0)  # quantile: the slope of a segment of the map
KNOTS = 33
REGULARISE = (
    4.0  # mkl: added to the covariances' diagonal (Lab units squared), so a flat source is not stretched without end
)
CLIPPED = 0.97
CAP_TOLERANCE = 0.5  # Lab units over max_shift that rounding and the table's own precision may show
LUMA_TOLERANCE = 0.5  # Lab L units: how far an entry's lightness may differ from its input's under luma keep


def load(model: Any, models_dir: str) -> dict[str, Any]:
    return dict(size=int(dict(model.options).get("size", SIZE)))


def unload(handle: dict[str, Any]) -> None:
    handle.clear()


def apply_fix(a: NDArray[np.float32], fix: dict[str, Any] | None) -> NDArray[np.float32]:
    """The shot's grade in the render's order (levels, then channel gains, then saturation), for the source frames."""
    if not fix:
        return a
    black, white = float(fix.get("black", 0.0)), float(fix.get("white", 1.0))
    gain = np.array(fix.get("gain", [1.0, 1.0, 1.0]), np.float32)
    if white <= black or gain.shape != (3,):
        raise RunError("fix: white must be above black and gain has three numbers")
    out = np.clip((a - black) / (white - black), 0.0, 1.0)
    out = np.clip(out * gain, 0.0, 1.0)
    sat = float(fix.get("saturation", 1.0))
    grey = (out @ LUMA)[..., None]
    return np.clip(grey + (out - grey) * sat, 0.0, 1.0).astype(np.float32)


def pixels(frames: list[NDArray[np.float32]]) -> NDArray[np.float64]:
    """The frames' pooled pixels as Lab, leaving out letterbox black and clipped white (they say nothing about the picture's colour)."""
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    luma = px @ LUMA
    px = px[(luma > BAR_LUMA) & (px.max(axis=1) < CLIPPED)]
    if len(px) < 200:
        raise RunError("too few usable pixels in the frames (black or clipped)")
    return srgb_to_lab(px)


def _sqrtm(m: NDArray[np.float64]) -> NDArray[np.float64]:
    w, v = np.linalg.eigh(m)
    return (v * np.sqrt(np.maximum(w, 1e-9))) @ v.T


def _invsqrtm(m: NDArray[np.float64]) -> NDArray[np.float64]:
    w, v = np.linalg.eigh(m)
    return (v / np.sqrt(np.maximum(w, 1e-9))) @ v.T


def fit(src: NDArray[np.float64], ref: NDArray[np.float64], method: str, luma: str):
    """A function from Lab colours (N, 3) to Lab colours, from the footage's pooled Lab pixels and the reference's. Pure."""
    ch = [1, 2] if luma == "keep" else [0, 1, 2]
    s, r = src[:, ch], ref[:, ch]
    ms, mr = s.mean(axis=0), r.mean(axis=0)
    if method == "reinhard":
        ratio = np.clip(r.std(axis=0) / np.maximum(s.std(axis=0), 1e-6), *RATIO)

        def move(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return (x - ms) * ratio + mr

    elif method == "mkl":
        eye = np.eye(len(ch)) * REGULARISE
        cs, cr = np.cov(s.T) + eye, np.cov(r.T) + eye
        root = _sqrtm(cs)
        inv = _invsqrtm(cs)
        a = inv @ _sqrtm(root @ cr @ root) @ inv

        def move(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return (x - ms) @ a.T + mr

    else:
        qs = np.linspace(1.0, 99.0, KNOTS)
        maps = []
        for i in range(len(ch)):
            xs, ys = np.percentile(s[:, i], qs), np.percentile(r[:, i], qs)
            dx = np.maximum(np.diff(xs), 1e-6)
            dy = np.clip(np.diff(ys), SLOPE[0] * dx, SLOPE[1] * dx)  # the slope limit also keeps the map monotone
            y = np.concatenate([[0.0], np.cumsum(dy)])
            mid = KNOTS // 2
            y = y - y[mid] + ys[mid]  # anchored at the median, so the limit cannot slide the whole map
            maps.append((xs, y))

        def move(x: NDArray[np.float64]) -> NDArray[np.float64]:
            out = np.empty_like(x)
            for i, (xs, y) in enumerate(maps):
                lo, hi = xs[0], xs[-1]
                # inside the knots interpolate; outside continue at slope 1 (an unseen colour moves like the edge one)
                inside = np.interp(x[:, i], xs, y)
                out[:, i] = np.where(
                    x[:, i] < lo, y[0] + (x[:, i] - lo), np.where(x[:, i] > hi, y[-1] + (x[:, i] - hi), inside)
                )
            return out

    def fn(lab: NDArray[np.float64]) -> NDArray[np.float64]:
        out = lab.copy()
        out[:, ch] = move(lab[:, ch])
        return out

    return fn


def build_table(fn, max_shift: float, size: int = GRID, keep_luma: bool = False) -> tuple[NDArray[np.float64], float]:
    """The cube's table (size, size, size, 3) indexed [b, g, r], and the factor the shift cap applied (1 when it did not bite). A colour whose
    moved target falls outside sRGB would be clipped, which can change its lightness (under `keep_luma`) or carry it past the cap: its move is
    shortened until the stored entry holds both."""
    t = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(t, t, t, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    lab = srgb_to_lab(rgb)
    delta = fn(lab) - lab
    mag = np.linalg.norm(delta, axis=1)
    scale = np.minimum(
        1.0, max_shift / np.maximum(mag, 1e-9)
    )  # per colour, so the direction of a move is kept and only its length is capped
    delta = delta * scale[:, None]
    out = lab_to_srgb(lab + delta)

    def holds(entry: NDArray[np.float64], base: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Whether the stored (clipped) entries stay within the cap of their input and, under luma keep, keep its lightness."""
        got = srgb_to_lab(entry)
        ok = np.linalg.norm(got - base, axis=1) <= max_shift + CAP_TOLERANCE
        return ok & (np.abs(got[:, 0] - base[:, 0]) <= LUMA_TOLERANCE) if keep_luma else ok

    bad = ~holds(out, lab)
    if bad.any():  # the clip into sRGB moved the entry (changing its lightness, or past the cap): shorten the move until it does not
        n = int(bad.sum())
        lo, hi = np.zeros(n), np.ones(n)
        d, l0 = delta[bad], lab[bad]
        for _ in range(
            10
        ):  # the largest share of the move that holds (share 0, the input colour itself, is inside by construction)
            mid = (lo + hi) / 2
            ok = holds(lab_to_srgb(l0 + d * mid[:, None]), l0)
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        out[bad] = lab_to_srgb(l0 + d * lo[:, None])
    return out.reshape(size, size, size, 3), float(scale.min())


def write(path: str, table: NDArray[np.float64], title: str) -> None:
    """A `.cube` as strata-python's grade.write_cube writes it (red changes fastest); vectorised, as the loop there is for a formula."""
    n = table.shape[0]
    rows = np.clip(table, 0.0, 1.0).reshape(-1, 3)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {n}\n')
        f.write("\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in rows) + "\n")


def _out_dir(params: dict[str, Any]) -> str:
    if params.get("out_dir"):
        folder = str(params["out_dir"])
    else:
        settings: Any = importlib.import_module("stratamodels.settings")  # not typed strictly yet
        day = os.path.join(str(settings.data_dir()), "generated", datetime.date.today().isoformat())
        os.makedirs(day, exist_ok=True)
        n = 1
        while os.path.exists(os.path.join(day, f"colour-transfer-{n}")):
            n += 1
        folder = os.path.join(day, f"colour-transfer-{n}")
    os.makedirs(folder, exist_ok=True)
    return folder


def _frames(paths: Any, what: str, size: int) -> list[NDArray[np.float32]]:
    if not isinstance(paths, list) or not paths:
        raise RunError(f"{what} is a list of frame files")
    return [read(p, size) for p in paths]


def run(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    method = str(params.get("method", "mkl"))
    luma = str(params.get("luma", "keep"))
    if method not in METHODS or luma not in ("keep", "match"):
        raise RunError(f"method is one of {', '.join(METHODS)} and luma is keep or match")
    max_shift = float(params.get("max_shift", MAX_SHIFT))
    if not math.isfinite(max_shift) or max_shift <= 0:
        raise RunError("max_shift is above 0")
    size = handle["size"]
    fix = params.get("fix")
    if fix is not None and not isinstance(fix, dict):
        raise RunError("fix is a grade: black, white, gain, saturation")
    src = pixels([apply_fix(f, fix) for f in _frames(params.get("source"), "source", size)])
    ref = pixels(_frames(params.get("reference"), "reference", size))
    fn = fit(src, ref, method, luma)
    table, scale = build_table(fn, max_shift, keep_luma=luma == "keep")
    out = os.path.join(_out_dir(params), f"{method}-{luma}.cube")
    write(out, table, f"reference {method} {luma}")
    mean = src.mean(axis=0)
    moved = fn(mean[None])[0] - mean
    moved = moved * min(
        1.0, max_shift / max(float(np.linalg.norm(moved)), 1e-9)
    )  # what the cube does at the mean: the capped move
    return dict(
        cube=out,
        size=GRID,
        method=method,
        luma=luma,
        shift=dict(L=round(float(moved[0]), 2), a=round(float(moved[1]), 2), b=round(float(moved[2]), 2)),
        mean_source=[round(float(v), 2) for v in src.mean(axis=0)],
        mean_reference=[round(float(v), 2) for v in ref.mean(axis=0)],
        scale=round(scale, 3),
        version=VERSION,
    )
