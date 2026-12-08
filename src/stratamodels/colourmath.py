"""Colour arithmetic shared by the colour roles and their evals: sRGB (encoded, 0..1) to CIE Lab (D65) and back, and a 3D look-up table applied
with trilinear interpolation. Plain numpy, so a role on the CPU lane and a unit test use the same code. Moved here from evals/colour.py when
`colour-transfer` needed the inverse; the eval's names are kept there."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_MI = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])
_EPS, _KAPPA = 216 / 24389, 24389 / 27


def srgb_to_lab(a: NDArray) -> NDArray[np.float64]:
    """Encoded sRGB (last axis r, g, b in 0..1) to Lab (L 0..100)."""
    c = np.asarray(a, np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _M.T) / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab: NDArray) -> NDArray[np.float64]:
    """Lab to encoded sRGB, clipped to 0..1 (an out-of-gamut colour is clipped per channel)."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f**3 > _EPS, f**3, (116 * f - 16) / _KAPPA) * _WHITE
    lin = np.clip(xyz @ _MI.T, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def apply_lut(table: NDArray, a: NDArray) -> NDArray[np.float64]:
    """Apply a 3D table (N, N, N, 3) indexed [b, g, r] (a `.cube`'s order, red fastest) to pictures with trilinear interpolation."""
    t = np.asarray(table, np.float64)
    n = t.shape[0]
    x = np.clip(np.asarray(a, np.float64), 0.0, 1.0) * (n - 1)
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    f = x - i0
    out = 0.0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (
                    (f[..., 0] if dr else 1 - f[..., 0])
                    * (f[..., 1] if dg else 1 - f[..., 1])
                    * (f[..., 2] if db else 1 - f[..., 2])
                )
                out = out + w[..., None] * t[i0[..., 2] + db, i0[..., 1] + dg, i0[..., 0] + dr]
    return np.asarray(out)


def read_cube(path: str) -> NDArray[np.float64]:
    """A 3D `.cube` (the form strata-python's grade.write_cube writes) as an (N, N, N, 3) table indexed [b, g, r]."""
    rows, size = [], 0
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if line.upper().startswith("LUT_3D_SIZE"):
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"{path}: LUT_3D_SIZE has no size")
                size = int(parts[1])
            elif line and line[0] in "-.0123456789":
                rows.append([float(x) for x in line.split()])
    if size < 2 or len(rows) != size**3:
        raise ValueError(f"{path}: not a 3D .cube of the size it names")
    return np.asarray(rows, np.float64).reshape(size, size, size, 3)
