"""Set-target exposure and optional colour matching across a project's sources, role `colour-set-match`.

Asked for by strata-reels (colour studio stage 4, measured on 49 real VHS shots 2026-12-09):
  - Set-target exposure (`exposure`, default 0.7): moves each member's mean linear luma toward the set's median in
    BT.709 linear light, capped at +-0.5 stops (+0.25 for dark/night shots) with strata-360's tanh highlight roll-off
    above 0.6 linear. On the 49 VHS shots this cut Lab spread 5.40 -> 4.73, surface lightness 6.04 -> 5.70, neutral
    4.03 -> 3.55, and clipped % 2.52 -> 1.21.
  - Optional set colour matching (`match`, default 0.0): pulls each member's Lab chroma statistics a fraction toward
    the set's equal-weighted pooled pixels using Monge-Kantorovitch (`mkl`, `luma="keep"`), capped at `max_shift`
    (12 Lab units). At 0.5 on the 49 VHS shots: Lab spread 5.40 -> 5.02 (4.34 combined with exp-set 0.7), clipped %
    2.52 -> 2.48 (1.04 combined).
  - Optional shared look (`base_cube` + `base_strength`): composed *after* exposure and set matching into one 33-point
    `.cube` per member, so reels applies the whole chain through `render.Cut.look` with no extra filter stage.

No model: plain numpy on Pillow's pictures (CPU, vram_gb = 0).
"""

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
from stratamodels.runtimes import colourtransfer as CT
from stratamodels.runtimes.colourestimate import BAR_LUMA, SIZE, read

VERSION = 1

LUMA_709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
DEFAULT_EXPOSURE = 0.7
DEFAULT_MATCH = 0.0
CAP_STOPS = 0.5
CAP_NIGHT_UP = 0.25
DARK_LIN = 0.02
KNEE = 0.6
SAMPLE_PER_MEMBER = 2000


def load(model: Any, models_dir: str) -> dict[str, Any]:
    return dict(size=int(dict(model.options).get("size", SIZE)))


def unload(handle: dict[str, Any]) -> None:
    handle.clear()


def code_to_lin(c: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Encoded sRGB/BT.709 0..1 to linear light (BT.709 transfer, matching strata-360's exposure grade)."""
    x = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45))


def lin_to_code(x: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    y = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(y < 0.018, 4.5 * y, 1.099 * (y**0.45) - 0.099)


def apply_exposure(rgb: NDArray[np.floating[Any]], stops: float) -> NDArray[np.float64]:
    """Apply `stops` in linear light with a tanh highlight roll-off above `KNEE` when brightening."""
    arr = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    if abs(stops) < 1e-4:
        return arr
    y = code_to_lin(arr) * (2.0**stops)
    if stops > 0.0:
        y = np.where(y > KNEE, KNEE + (1.0 - KNEE) * np.tanh((y - KNEE) / (1.0 - KNEE)), y)
    return lin_to_code(y)


def read_cube(path: str) -> NDArray[np.float64]:
    """Read a 3D `.cube` file into shape `(N, N, N, 3)` indexed `[b, g, r]`."""
    if not os.path.isfile(path):
        raise RunError(f"base_cube does not exist: {path}")
    size = 0
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            word = parts[0].upper()
            if word == "LUT_3D_SIZE":
                if len(parts) < 2:
                    raise RunError(f"{path}: LUT_3D_SIZE has no size")
                try:
                    size = int(parts[1])
                except ValueError:
                    raise RunError(f"{path}: invalid LUT_3D_SIZE {parts[1]!r}") from None
            elif word == "TITLE":
                continue
            elif word in ("DOMAIN_MIN", "DOMAIN_MAX"):
                expected = 0.0 if word == "DOMAIN_MIN" else 1.0
                try:
                    vals = [float(p) for p in parts[1:]]
                except ValueError:
                    raise RunError(f"{path}: invalid {word}") from None
                if len(vals) != 3 or any(abs(v - expected) > 1e-6 for v in vals):
                    raise RunError(f"{path}: unsupported {word} {vals} (only [0, 1] domain is supported)")
            elif word == "LUT_3D_INPUT_RANGE":
                try:
                    vals = [float(p) for p in parts[1:]]
                except ValueError:
                    raise RunError(f"{path}: invalid {word}") from None
                if len(vals) != 2 or abs(vals[0]) > 1e-6 or abs(vals[1] - 1.0) > 1e-6:
                    raise RunError(f"{path}: unsupported {word} {vals} (only [0, 1] domain is supported)")
            elif word in ("LUT_IN_VIDEO_RANGE", "LUT_OUT_VIDEO_RANGE"):
                raise RunError(f"{path}: unsupported {word} (only full-range [0, 1] cubes are supported)")
            elif len(parts) == 3:
                try:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue
    if size < 2 or len(rows) != size**3:
        raise RunError(f"invalid 3D .cube file {path}: size={size}, rows={len(rows)}")
    return np.asarray(rows, np.float64).reshape(size, size, size, 3)


def eval_cube(table: NDArray[np.float64], rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trilinear interpolation of `(M, 3)` sRGB coordinates in `[0, 1]` through `table` `(N, N, N, 3)` indexed `[b, g, r]`."""
    n = table.shape[0]
    coords = np.clip(rgb, 0.0, 1.0) * (n - 1)
    r0 = np.minimum(np.floor(coords[:, 0]).astype(np.intp), n - 2)
    g0 = np.minimum(np.floor(coords[:, 1]).astype(np.intp), n - 2)
    b0 = np.minimum(np.floor(coords[:, 2]).astype(np.intp), n - 2)
    fr = (coords[:, 0] - r0)[:, None]
    fg = (coords[:, 1] - g0)[:, None]
    fb = (coords[:, 2] - b0)[:, None]

    c000 = table[b0, g0, r0]
    c001 = table[b0, g0, r0 + 1]
    c010 = table[b0, g0 + 1, r0]
    c011 = table[b0, g0 + 1, r0 + 1]
    c100 = table[b0 + 1, g0, r0]
    c101 = table[b0 + 1, g0, r0 + 1]
    c110 = table[b0 + 1, g0 + 1, r0]
    c111 = table[b0 + 1, g0 + 1, r0 + 1]

    c00 = c000 + fr * (c001 - c000)
    c01 = c010 + fr * (c011 - c010)
    c10 = c100 + fr * (c101 - c100)
    c11 = c110 + fr * (c111 - c110)
    c0 = c00 + fg * (c01 - c00)
    c1 = c10 + fg * (c11 - c10)
    return np.clip(c0 + fb * (c1 - c0), 0.0, 1.0)


def _out_dir(params: dict[str, Any]) -> str:
    if params.get("out_dir"):
        folder = str(params["out_dir"])
        os.makedirs(folder, exist_ok=True)
        return folder
    settings: Any = importlib.import_module("stratamodels.settings")
    day = os.path.join(str(settings.data_dir()), "generated", datetime.date.today().isoformat())
    os.makedirs(day, exist_ok=True)
    n = 1
    while True:
        folder = os.path.join(day, f"colour-set-match-{n}")
        try:
            os.makedirs(folder, exist_ok=False)
            return folder
        except FileExistsError:
            n += 1


def _member_log_luma(frames: list[NDArray[np.float32]]) -> float:
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    lit = px[(px @ LUMA_709) > BAR_LUMA]
    used = lit if len(lit) else px
    lin_y = float(np.mean(code_to_lin(used) @ LUMA_709))
    return math.log2(max(lin_y, 1e-4))


def _number(params: dict[str, Any], name: str, default: float) -> float:
    """A numeric param; a word, list or bool is a RunError (a plain ValueError would unload the model)."""
    v = params.get(name)
    if v is None:
        return default
    if isinstance(v, bool):
        raise RunError(f"{name} is a number")
    try:
        return float(v)
    except (TypeError, ValueError):
        raise RunError(f"{name} is a number") from None


def _apply_mkl_on_grid(
    out_rgb: NDArray[np.float64],
    member_lab: NDArray[np.float64],
    target_lab: NDArray[np.float64],
    match: float,
    max_shift: float,
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Apply MKL `luma="keep"` colour match at fraction `match` to `out_rgb`, capped at `max_shift` Lab units."""
    fn = CT.fit(member_lab, target_lab, "mkl", "keep")
    base_lab = srgb_to_lab(out_rgb)
    delta = fn(base_lab) - base_lab
    mag = np.linalg.norm(delta, axis=1)
    scale = np.minimum(1.0, max_shift / np.maximum(mag, 1e-9))
    step = delta * (scale * match)[:, None]
    moved_rgb = lab_to_srgb(base_lab + step)

    def holds(entry: NDArray[np.float64], base: NDArray[np.float64]) -> NDArray[np.bool_]:
        got = srgb_to_lab(entry)
        ok = np.linalg.norm(got - base, axis=1) <= max_shift + CT.CAP_TOLERANCE
        return ok & (np.abs(got[:, 0] - base[:, 0]) <= CT.LUMA_TOLERANCE)

    bad = ~holds(moved_rgb, base_lab)
    if bad.any():
        n = int(bad.sum())
        lo, hi = np.zeros(n), np.ones(n)
        d, l0 = step[bad], base_lab[bad]
        for _ in range(10):
            mid = (lo + hi) / 2
            ok = holds(lab_to_srgb(l0 + d * mid[:, None]), l0)
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        moved_rgb[bad] = lab_to_srgb(l0 + d * lo[:, None])

    mean = member_lab.mean(axis=0)
    mean_delta = fn(mean[None])[0] - mean
    mean_mag = float(np.linalg.norm(mean_delta))
    mean_shift = mean_delta * min(1.0, max_shift / max(mean_mag, 1e-9)) * match
    return moved_rgb, float(scale.min()), mean_shift


def run(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    raw_members = params.get("members")
    if not isinstance(raw_members, list) or not raw_members:
        raise RunError("members is a non-empty list of {id, paths}")
    exposure = _number(params, "exposure", DEFAULT_EXPOSURE)
    match = _number(params, "match", DEFAULT_MATCH)
    max_shift = _number(params, "max_shift", CT.MAX_SHIFT)
    base_strength = _number(params, "base_strength", 1.0)
    if not (math.isfinite(exposure) and 0.0 <= exposure <= 1.0):
        raise RunError("exposure is 0 to 1")
    if not (math.isfinite(match) and 0.0 <= match <= 1.0):
        raise RunError("match is 0 to 1")
    if not (math.isfinite(max_shift) and max_shift > 0.0):
        raise RunError("max_shift is above 0")
    if not (math.isfinite(base_strength) and 0.0 <= base_strength <= 1.0):
        raise RunError("base_strength is 0 to 1")

    base_cube_path = params.get("base_cube")
    base_table = read_cube(str(base_cube_path)) if base_cube_path else None

    size = int(handle["size"])
    loaded: list[tuple[str | int, list[NDArray[np.float32]]]] = []
    seen_ids: set[str | int] = set()
    for item in raw_members:
        if not isinstance(item, dict) or "id" not in item:
            raise RunError("each member needs an id and paths")
        mid = item["id"]
        if isinstance(mid, bool) or not isinstance(mid, (str, int)) or (isinstance(mid, str) and not mid.strip()):
            raise RunError("member id must be a non-empty string or int")
        if mid in seen_ids:
            raise RunError(f"duplicate member id: {mid!r}")
        seen_ids.add(mid)
        paths = item.get("paths")
        if not isinstance(paths, list) or not paths:
            raise RunError(f"member {mid} needs at least one frame path")
        loaded.append((mid, [read(str(p), size) for p in paths]))

    log_lumas = [_member_log_luma(frames) for _, frames in loaded]
    target_log_luma = float(np.median(log_lumas))
    stops_list: list[float] = []
    for ly in log_lumas:
        up = CAP_NIGHT_UP if (2.0**ly) < DARK_LIN else CAP_STOPS
        stops_list.append(float(np.clip(exposure * (target_log_luma - ly), -CAP_STOPS, up)))

    # Optional MKL set colour matching (after exposure, toward equal-weighted set pixels).
    # A dark/clipped member with too few usable pixels is skipped from the pooled target and gets an exposure-only cube.
    member_labs: list[NDArray[np.float64] | None] = []
    target_lab: NDArray[np.float64] | None = None
    if match > 0.0 and len(loaded) >= 2:
        for (_, frames), stops in zip(loaded, stops_list, strict=True):
            exposed = [apply_exposure(f, stops).astype(np.float32) for f in frames]
            try:
                member_labs.append(CT.pixels(exposed))
            except RunError:
                member_labs.append(None)
        valid_labs = [lp for lp in member_labs if lp is not None]
        if len(valid_labs) >= 2:
            rng = np.random.default_rng(0)
            per_member = min(SAMPLE_PER_MEMBER, min(len(lp) for lp in valid_labs))
            samples = [lp[rng.choice(len(lp), per_member, replace=False)] for lp in valid_labs]
            target_lab = np.concatenate(samples)

    t = np.linspace(0.0, 1.0, CT.GRID)
    b, g, r = np.meshgrid(t, t, t, indexing="ij")
    grid_rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)

    folder = _out_dir(params)
    out_members: list[dict[str, Any]] = []
    for idx, ((mid, _), stops) in enumerate(zip(loaded, stops_list, strict=True)):
        out = apply_exposure(grid_rgb, stops)
        scale = 1.0
        mean_shift = np.zeros(3, np.float64)
        matched = False
        member_lab = member_labs[idx] if member_labs else None
        if target_lab is not None and member_lab is not None:
            out, scale, mean_shift = _apply_mkl_on_grid(out, member_lab, target_lab, match, max_shift)
            matched = True
        if base_table is not None and base_strength > 0.0:
            looked = eval_cube(base_table, out)
            out = out + base_strength * (looked - out)
        table = out.reshape(CT.GRID, CT.GRID, CT.GRID, 3)
        cube_path = os.path.join(folder, f"member-{idx}.cube")
        safe_mid = str(mid).replace("\r", " ").replace("\n", " ").replace('"', "'")
        CT.write(cube_path, table, f"set match {safe_mid}")
        out_members.append(
            dict(
                id=mid,
                cube=cube_path,
                stops=round(stops, 3),
                matched=matched,
                shift=dict(
                    L=round(float(mean_shift[0]), 2),
                    a=round(float(mean_shift[1]), 2),
                    b=round(float(mean_shift[2]), 2),
                ),
                scale=round(scale, 3),
            )
        )

    return dict(
        members=out_members,
        target_luma=round(2.0**target_log_luma, 4),
        exposure=exposure,
        match=match,
        version=VERSION,
    )
