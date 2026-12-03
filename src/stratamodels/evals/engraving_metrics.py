# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Native-resolution fidelity and complexity metrics for engraving reconstructions (Phase 2 of the engraving programme).

Unlike `evals.vector` (a downsampled reading-size score), these compare ink at the picture's own pixel grid, report *missing* and *extra* ink
separately (a tracer that keeps every speck has perfect recall and poor precision), and add edge-distance and size measures:

- `recall` / `precision` / `f1` at 1 px tolerance: ink of the target against ink of the drawing (darker than mid-grey), at native resolution.
- `chamfer_px`, `p95_px`: symmetric mean and 95th-percentile distance between the two ink masks' pixels (how far wrong the wrong ink is).
- `ink_ratio`: drawn ink area over target ink area (tone mass; 1.0 is right, >1 is bloated, <1 is thinned).
- `gt4x_*`: the same as `gt_*` with both vectors rendered 4x bigger (enlargement clarity); `gt_kb`/`gt_gz_kb`/`gt_paths`: the exact drawing's own size.
- `kb`, `gz_kb`, `nodes`, `paths`: raw and gzipped SVG size, path commands, path elements. Smaller counts only when fidelity holds.

The target is the picture itself (flattened paper, Otsu cut) or, for synthetic fixtures, the exact ground-truth render (`target_svg`), which
separates "copies the scan defects" from "recovers the drawing". Registration is fixed (same pixel grid); nothing is aligned per candidate.
"""

from __future__ import annotations

import gzip
import re
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from stratamodels.runtimes import vectorise as V

_PATH_RE = re.compile(r"<path\b")
_ELEMENT_RE = re.compile(r"<(?:path|circle|ellipse|line|polygon|polyline|rect)\b(?![^>]*\bid=\"paper\")")


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """The picture's ink: paper flattened, then Otsu's cut (as the tracer's own default)."""
    g = V.flat_grey(rgb)
    return g <= V.otsu(g)


def drawn_mask(svg: str, width: int, height: int) -> np.ndarray:
    """The drawing's ink: the SVG rendered on white at the picture's size, darker than mid-grey."""
    drawn = V.render(svg, width, height)
    return np.asarray(drawn.mean(-1) < 128)


def _dt(mask: np.ndarray) -> np.ndarray:
    """Distance to the nearest ink; a side with no ink is infinitely far away, never a finite artificial distance (a
    one-sided residual must not read as near anything)."""
    from scipy.ndimage import distance_transform_edt

    if not bool(mask.any()):
        return np.full(mask.shape, np.inf)
    return np.asarray(distance_transform_edt(~mask), dtype=np.float64)


def mask_metrics(target: np.ndarray, drawn: np.ndarray, tol_px: float = 1.0) -> dict[str, float]:
    """Ink recall/precision/F1 at `tol_px`, symmetric chamfer and p95 distance, and ink area ratio, of two boolean masks."""
    t_n, d_n = int(target.sum()), int(drawn.sum())
    if t_n == 0 or d_n == 0:
        both_empty = t_n == d_n
        return dict(
            recall=float(both_empty),
            precision=float(both_empty),
            f1=float(both_empty),
            chamfer_px=0.0 if both_empty else float("inf"),
            p95_px=0.0 if both_empty else float("inf"),
            ink_ratio=1.0
            if both_empty
            else (float("inf") if t_n == 0 else 0.0),  # ink added to a blank target is unbounded, not "no ink"
        )
    dt_t, dt_d = _dt(target), _dt(drawn)
    d_to_t = dt_t[drawn]  # how far each drawn ink pixel is from the target's ink
    t_to_d = dt_d[target]  # how far each target ink pixel is from the drawing's ink
    recall = float((t_to_d <= tol_px).mean())
    precision = float((d_to_t <= tol_px).mean())
    f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    both = np.concatenate([d_to_t, t_to_d])
    return dict(
        recall=round(recall, 4),
        precision=round(precision, 4),
        f1=round(f1, 4),
        chamfer_px=round(float((d_to_t.mean() + t_to_d.mean()) / 2), 3),
        p95_px=round(float(np.percentile(both, 95)), 3),
        ink_ratio=round(d_n / t_n, 3),
    )


def size_metrics(svg: str) -> dict[str, float]:
    """Raw and gzipped size in KB, path commands (`nodes`), path elements, and drawing elements (the editable units: paths, circles, lines, ...)."""
    raw = svg.encode("utf-8")
    return dict(
        kb=round(len(raw) / 1024.0, 3),
        gz_kb=round(len(gzip.compress(raw, compresslevel=9)) / 1024.0, 3),
        nodes=V.stats(svg)["nodes"],
        paths=len(_PATH_RE.findall(svg)),
        elements=len(_ELEMENT_RE.findall(svg)),
    )


def native_metrics(
    picture_rgb: np.ndarray,
    svg: str,
    *,
    target_svg: str | None = None,
    tol_px: float = 1.0,
    enlarge: int = 0,
) -> dict[str, Any]:
    """Native-resolution fidelity (to the picture, and to `target_svg`'s render when the exact drawing is known) plus size of `svg`."""
    h, w = picture_rgb.shape[:2]
    drawn = drawn_mask(svg, w, h)
    out: dict[str, Any] = {f"scan_{k}": v for k, v in mask_metrics(ink_mask(picture_rgb), drawn, tol_px).items()}
    if target_svg is not None:
        out.update({f"gt_{k}": v for k, v in mask_metrics(drawn_mask(target_svg, w, h), drawn, tol_px).items()})
    if target_svg is not None and enlarge > 1:
        # Enlargement clarity: both vectors drawn `enlarge`x bigger, compared with the same pixel tolerance, so a tracer whose outlines are
        # pixel staircases or polygons (right at 1x) is exposed, and one whose curves are right at any size is not.
        out.update(
            {
                f"gt{enlarge}x_{k}": v
                for k, v in mask_metrics(
                    drawn_mask(target_svg, w * enlarge, h * enlarge), drawn_mask(svg, w * enlarge, h * enlarge), tol_px
                ).items()
            }
        )
    if target_svg is not None:
        out["gt_kb"] = size_metrics(target_svg)["kb"]
        out["gt_gz_kb"] = size_metrics(target_svg)["gz_kb"]
        out["gt_paths"] = size_metrics(target_svg)["paths"]
        out["gt_elements"] = size_metrics(target_svg)["elements"]
    out.update(size_metrics(svg))
    return out


# ---- local residual classification (P3: the research programme's §13.1, ported from strata-agent's residuals.py) --------------------------

RESIDUAL_CATEGORIES = ("explained_boundary", "missing_structure", "excess_geometry", "incidental_noise", "ambiguous")


def residual_report(
    target: np.ndarray,
    drawn: np.ndarray,
    *,
    tolerance_px: float = 2.0,
    noise_max_px: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Classify the signed residual between target ink and drawn ink, per connected component (§13.1 of the programme:
    some differences are desirable, so a residual is explained or noise, never automatically "missing ink to trace").

    Missing ink (`target & ~drawn`) and excess ink (`drawn & ~target`) are labelled separately; each component is
    classified by size, isolation and how much of it lies within `tolerance_px` of the other side's ink:
    `explained_boundary` (adjoin and lie in the tolerance band: accept, record tolerance), `incidental_noise` (a tiny
    isolated speck), `missing_structure` (coherent unexplained ink: a candidate should be generated), `excess_geometry`
    (unsupported drawn ink: trim/refit), `ambiguous` (small and unexplained: compare candidates). Returns the records and
    a count per category — the diagnostic that says *why* two candidates with equal F1 are not equal reconstructions."""
    records: list[dict[str, Any]] = []
    counts: dict[str, int] = dict.fromkeys(RESIDUAL_CATEGORIES, 0)
    if not bool(target.any() or drawn.any()):
        return records, counts
    dt_target, dt_drawn = _dt(target), _dt(drawn)
    for sign, rmask, band in (("missing", target & ~drawn, dt_drawn), ("excess", drawn & ~target, dt_target)):
        labels, n = cast(
            "tuple[NDArray[np.int32], int]", ndimage.label(rmask, structure=np.ones((3, 3), dtype=np.int32))
        )
        for lab in range(1, n + 1):
            local = labels == lab
            ys, xs = np.nonzero(local)
            area = int(len(xs))
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            dist = band[y0 : y1 + 1, x0 : x1 + 1][local[y0 : y1 + 1, x0 : x1 + 1]]
            within = float((dist <= tolerance_px).mean())
            if area <= noise_max_px and float(dist.min()) > tolerance_px + 1.0:
                category = "incidental_noise"
            elif within >= 0.85:
                category = "explained_boundary"
            elif sign == "missing":
                category = "missing_structure" if area >= 20 else "ambiguous"
            else:
                category = "excess_geometry"
            counts[category] += 1
            records.append(
                dict(
                    sign=sign,
                    category=category,
                    bbox=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                    area_px=area,
                    within_tolerance=round(within, 3),
                    nearest_px=round(float(dist.min()), 2),
                )
            )
    return records, counts
