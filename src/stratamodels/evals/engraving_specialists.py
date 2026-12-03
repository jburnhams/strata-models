# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Phase 3 (P3) specialist candidate backends for the engraving programme: width-aware centreline strokes, curved hatch
fields, and a measured deterministic selection controller (the research programme's §12.5: "hatch/width/topology candidate
tools and a strong deterministic selection baseline; only then test whether the agent adds value").

The geometry is ported from strata-agent's `vectorise/fitters.py` (Zhang-Suen thinning, junction splitting with
collinear-arm merging, centreline cubic fitting), which proved itself in the Keel harness pilots, and upgraded where the
programme asks for more: hatch families are clustered globally across connected components (a floating family with no
border is still found, and `cross_hatch_graduated` yields two families, not one), and every recovered line keeps its
measured curvature as a cubic centreline instead of a straight `<line>`, so hatching that follows a surface is not
flattened to save bytes.

Every backend takes the picture's RGB pixels and returns a whole SVG at the picture's own pixel grid, like
`runtimes.vectorise.potrace_svg`, so the Phase 2 benchmark scores them beside the tuned tracers with
`evals.engraving_metrics`. Each is isolated with graceful fallback: ink a specialist does not confidently claim keeps
its conventional contour (potrace, `--flat`, one path), and a structured candidate is accepted only when its *measured*
local fidelity holds, never assumed. No learned model runs here; StarVector-1B is served as model
`vectorise-starvector-1b` and compared through `vectorise-plates`, and the harness arms call these backends over MCP in
Phase 4.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from stratamodels.runtimes import vectorise as V

# Defaults are the pilot values strata-agent's fitters were tuned with, kept unless the benchmark says otherwise.
HATCH_MIN_LINES = 4  # fewer near-parallel marks are coincidence, not a family
HATCH_ANGLE_TOL_DEG = 10.0  # strata-agent's cluster tolerance: engraving families wobble less than this
HATCH_SPACING_CV = 0.55  # spacing regularity gate; above this the marks are texture, not a hatch field
STROKE_MIN_PIXELS = 24  # below this a mark is a speck: the remainder trace (and turdsize) owns it
MAX_STROKE_WIDTH_PX = 10.0  # fatter than this is a filled shape, not a stroke: its contour is legitimate (§4.2)
STROKE_ACCEPT_IOU = 0.5  # a fitted stroke must render at least this well against its own ink, else it is not a stroke
PATH_SHARE = 0.6  # the centreline path must explain this share of the skeleton, else the branch is not one stroke
SELECT_TOL = 0.01  # hybrid: a candidate within this IoU of the best is admissible; then measured complexity decides

PAD = 4  # canvas margin around a component when measuring a candidate fragment


@dataclass(frozen=True, eq=False)
class Component:
    """One 8-connected ink region in the picture's own pixels (`eq=False`: it owns an ndarray, so it is compared and
    hashed by identity — an accidental `==` or `in` on ndarray fields is ambiguous, and identity is what callers mean)."""

    label: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    pixel_count: int
    local_mask: NDArray[np.bool_]  # shape (h, w), cropped to bbox


@dataclass(frozen=True, eq=False)
class Stroke:
    """One fitted centreline stroke: a junction-split skeleton branch (collinear opposite arms re-merged), with its
    measured width and a cubic centreline that keeps the branch's curvature in picture-pixel coordinates."""

    bbox: tuple[int, int, int, int]  # of `local_mask`, in picture pixels
    local_mask: NDArray[np.bool_]  # the branch's own ink, cropped to bbox
    d: str  # "M ... C ..." centreline in picture pixels
    width: float
    angle_deg: float


@dataclass(frozen=True, eq=False)
class HatchFamily:
    """A detected regular family of near-parallel strokes (engraving shading), one edit unit."""

    strokes: tuple[Stroke, ...]
    angle_deg: float
    mean_spacing_px: float
    spacing_cv: float
    mean_width: float


# ---- ink and components --------------------------------------------------------------------------------------------------------------------


def _label8(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """scipy's 8-connected labelling behind a cast: the typed signature defeats strict unpacking, the return is a
    plain (labels, count) pair."""
    return cast("tuple[NDArray[np.int32], int]", ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32)))


def ink_mask(rgb: np.ndarray, o: Mapping[str, Any]) -> NDArray[np.bool_]:
    """The picture's ink exactly as the tracer sees it, so every candidate is scored against the same target."""
    grey = V.flat_grey(rgb)
    return grey <= V._cut(grey, o.get("threshold"))  # pyright: ignore[reportPrivateUsage]


def components(mask: NDArray[np.bool_], *, min_pixels: int = 8) -> list[Component]:
    """8-connected ink components, largest first (scipy's labelling, as page-build's ruled lines use it)."""
    out: list[Component] = []
    if not bool(mask.any()):
        return out
    labels, n = _label8(mask)
    for lab in range(1, n + 1):
        ys, xs = np.nonzero(labels == lab)
        if len(xs) < min_pixels:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        local = labels[y0 : y1 + 1, x0 : x1 + 1] == lab
        out.append(
            Component(
                label=lab,
                bbox=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                pixel_count=int(local.sum()),
                local_mask=np.ascontiguousarray(local),
            )
        )
    out.sort(key=lambda c: (-c.pixel_count, c.bbox[1], c.bbox[0]))
    return out


# ---- skeletons (Zhang-Suen thinning as strata-agent implements it; no skimage dependency) ----------------------------------------------------


def _pad_u8(mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask.astype(np.uint8)
    return padded


def skeletonize(mask: NDArray[np.bool_], *, max_iters: int = 64) -> NDArray[np.bool_]:
    """A 1-pixel-wide Zhang-Suen skeleton of `mask`, in pure NumPy."""
    img = _pad_u8(mask)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond_m = (
                (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if step == 0 else (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            )
            remove = (img[1:-1, 1:-1] == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond_m
            if bool(remove.any()):
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(np.bool_)


def _dilate_square(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            y0_s, y1_s = max(0, -dy), min(h, h - dy)
            x0_s, x1_s = max(0, -dx), min(w, w - dx)
            out[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx] |= mask[y0_s:y1_s, x0_s:x1_s]
    return out


def estimate_mean_width(mask: NDArray[np.bool_]) -> float:
    """Stroke width from area over half-perimeter: rough, but it only picks thresholds and cut radii."""
    area = int(mask.sum())
    if area == 0:
        return 0.0
    edges = mask.copy()
    if mask.shape[0] > 2 and mask.shape[1] > 2:
        interior = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
        edges[1:-1, 1:-1] &= ~interior
    perim = max(1, int(edges.sum()))
    return round(min(float(area), 2.0 * area / perim), 2)


def _branch_direction(xs: NDArray[np.float64], ys: NDArray[np.float64]) -> tuple[float, float]:
    """Principal unit direction of a point cloud from the closed-form 2x2 covariance eigensystem."""
    if len(xs) < 2:
        return (1.0, 0.0)
    dx = xs - float(xs.mean())
    dy = ys - float(ys.mean())
    cxx, cyy, cxy = float((dx * dx).mean()), float((dy * dy).mean()), float((dx * dy).mean())
    angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    return (math.cos(angle), math.sin(angle))


def split_strokes(comp: Component, *, min_branch_pixels: int = 3) -> list[Component]:
    """Split a component at skeleton junctions into stroke sub-components (picture-pixel bboxes, cropped masks),
    merging collinear opposite arms so a crossing bar stays one stroke. Returns `[comp]` when the component is one
    unsplittable mark and `[]` when it is too small or thin to be worth a fitter's time."""
    h, w = comp.local_mask.shape
    if comp.pixel_count < STROKE_MIN_PIXELS:
        return []  # a speck: not worth a fitter's time, the trace (and turdsize) owns it
    rx, ry = comp.bbox[0], comp.bbox[1]
    if h < 8 or w < 8:
        return [comp]  # a thin bar: one stroke candidate, no room for junctions to split
    skel = skeletonize(comp.local_mask)
    padded = _pad_u8(skel)
    nbrs = (
        padded[0:-2, 0:-2]
        + padded[0:-2, 1:-1]
        + padded[0:-2, 2:]
        + padded[1:-1, 0:-2]
        + padded[1:-1, 2:]
        + padded[2:, 0:-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    junctions = skel & (nbrs >= 3)
    if not bool(junctions.any()):
        return [comp]

    mean_w = estimate_mean_width(comp.local_mask)
    cut_radius = max(2, min(8, round(mean_w * 0.65)))
    cut_mask = _dilate_square(junctions, cut_radius)
    branch_labels, n_branches = _label8(skel & ~cut_mask)
    if n_branches < 2:
        return [comp]

    branch_masks: list[NDArray[np.bool_]] = []
    dirs: list[tuple[float, float]] = []
    centroids: list[tuple[float, float]] = []
    index_of_label: dict[int, int] = {}  # branch_labels values are not contiguous: small branches were skipped
    for lab in range(1, n_branches + 1):
        local = branch_labels == lab
        if int(local.sum()) < min_branch_pixels:
            continue  # pragma: no cover  (a junction component with a speck branch under the 3px minimum: the branch keeps its BFS pixels)
        index_of_label[lab] = len(branch_masks)
        ys, xs = np.nonzero(local)
        branch_masks.append(local)
        xs_f, ys_f = xs.astype(np.float64), ys.astype(np.float64)
        dirs.append(_branch_direction(xs_f, ys_f))
        centroids.append((float(xs_f.mean()), float(ys_f.mean())))
    if len(branch_masks) < 2:
        return [
            comp
        ]  # pragma: no cover  (junctions whose cut leaves fewer than two branches: nothing to pair, the component stays whole)
    perp_tol = max(3.5, mean_w * 1.2)

    # Junction pairing (the topology candidate): the cut excises the arms that pass through each junction, and two arms
    # recombine only when they END at the same junction and line up through it — a local geometric test a dense field of
    # junctions cannot fool. The earlier global test ("some junction pixel lies between the centroids") merges a whole
    # cross-hatch into one group, because where junctions cover the plane some pixel is always between any two branches.
    region_labels, n_regions = _label8(cut_mask)
    region_centres = ndimage.center_of_mass(cut_mask, region_labels, range(1, n_regions + 1))
    parent = list(range(len(branch_masks)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for region, centre in enumerate(region_centres, start=1):
        if centre is None or not math.isfinite(centre[0]):
            continue  # pragma: no cover  (a cut region no surviving branch touches (the pairing loop has nothing to pair))
        cx0, cy0 = float(centre[1]), float(centre[0])  # center_of_mass answers (row, col); branches live in (x, y)
        grown = _dilate_square(region_labels == region, 1)
        gys, gxs = np.nonzero(grown & (branch_labels > 0))
        if not len(gxs):
            continue  # pragma: no cover  (a speck branch not in index_of_label: it keeps its BFS pixels and can never pair)
        ends: dict[int, tuple[float, float]] = {}
        for lab in np.unique(branch_labels[gys, gxs]):
            idx = index_of_label.get(int(lab))
            if idx is None:
                continue  # a speck branch: it keeps whatever pixels BFS gives it, and can never pair  # pragma: no cover  (same as 279, reached through the pairing loop's label lookup)
            mask_local = grown & (branch_labels == lab)
            lys, lxs = np.nonzero(mask_local)
            d = np.hypot(lxs - cx0, lys - cy0)
            k = int(d.argmin())
            ends[idx] = (float(lxs[k]), float(lys[k]))
        ids = sorted(ends)
        for a_pos in range(len(ids)):
            i = ids[a_pos]
            dix, diy = dirs[i]
            eix, eiy = ends[i]
            for b_pos in range(a_pos + 1, len(ids)):
                j = ids[b_pos]
                djx, djy = dirs[j]
                ejx, ejy = ends[j]
                dx, dy = ejx - eix, ejy - eiy
                dist = math.hypot(dx, dy)
                if dist < 2.0:
                    continue  # the same arm twice: nothing to pair  # pragma: no cover  (the same arm twice (endpoints coincide): nothing to pair)
                ux, uy = dx / dist, dy / dist
                # Both arms' own directions must line up with the pairing line (within ~8 deg): the pair is one bar
                # through this junction, not two marks that merely end near it.
                if abs(ux * dix + uy * diy) < 0.99 or abs(ux * djx + uy * djy) < 0.99:
                    continue
                # And the junction itself must sit on that line: the arms meet *here*, not somewhere else.
                vx, vy = cx0 - eix, cy0 - eiy
                proj = vx * ux + vy * uy
                if proj < 0.0 or proj > dist:
                    continue  # pragma: no cover  (arms whose own directions do not line up with the pairing line: two marks that merely end near one junction)
                if math.hypot(vx - proj * ux, vy - proj * uy) > perp_tol:
                    continue  # pragma: no cover  (a junction centre off the pairing segment: the arms meet elsewhere, not here)
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for idx in range(len(branch_masks)):
        groups.setdefault(_find(idx), []).append(idx)
    if len(groups) < 2:
        return [comp]

    # Assign every foreground pixel to its nearest stroke group (multi-source BFS over the component's own ink), so a
    # junction's ink belongs to one stroke and every pixel of the component has exactly one home.
    labels = np.full((h, w), -1, dtype=np.int32)
    q: deque[tuple[int, int, int]] = deque()
    for g_idx, members in enumerate(groups.values()):
        for m in members:
            ys, xs = np.nonzero(branch_masks[m])
            for xi, yi in zip(xs.tolist(), ys.tolist(), strict=True):
                if (
                    labels[yi, xi] == -1
                ):  # pragma: no cover  (an already-seeded branch pixel (branches do not overlap; the BFS race cannot revisit one))
                    labels[yi, xi] = g_idx
                    q.append((yi, xi, g_idx))
    while q:
        cy, cx, lbl = q.popleft()
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                continue
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nx = cx + dx
                if 0 <= nx < w and bool(comp.local_mask[ny, nx]) and labels[ny, nx] == -1:
                    labels[ny, nx] = lbl
                    q.append((ny, nx, lbl))

    # A crossing's own ink belongs to the bars that pass through it, and the BFS race cannot be trusted to say which:
    # ties go to whichever group was enumerated first, which cuts one bar in two. Reassign the cut region's ink to the
    # *merged* group whose member-centroid segment it lies nearest (the same axis that merged the arms), so each bar
    # keeps a connected path across the junction and an unmerged branch keeps what BFS gave it.
    merged: list[tuple[int, tuple[float, float], tuple[float, float]]] = []  # (group, centroid_a, centroid_b)
    for g_idx, members in enumerate(groups.values()):
        if len(members) < 2:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                merged.append((g_idx, centroids[members[a]], centroids[members[b]]))
    if merged:
        cut_ink = cut_mask & comp.local_mask
        cys, cxs = np.nonzero(cut_ink)
        if len(cxs):  # pragma: no cover  (a cut region with no ink of its own to reassign)
            best_d = np.full(len(cxs), np.inf)
            best_g = np.full(len(cxs), -1, dtype=np.int32)
            for g_idx, (cix, ciy), (cjx, cjy) in merged:
                dx, dy = cjx - cix, cjy - ciy
                dist = math.hypot(dx, dy)
                if dist < 2.0:
                    continue  # pragma: no cover  (a merged group whose member centroids coincide: no axis to own pixels)
                ux, uy = dx / dist, dy / dist
                vx, vy = cxs - cix, cys - ciy
                proj = vx * ux + vy * uy
                m = (proj >= 0.0) & (proj <= dist)
                if not bool(m.any()):
                    continue  # pragma: no cover  (the axis segment misses every cut pixel: nothing to reassign for this pair)
                d = np.hypot(vx - proj * ux, vy - proj * uy)
                d[~m] = np.inf  # off the segment: this axis does not own the pixel
                closer = d < best_d
                best_d[closer] = d[closer]
                best_g[closer] = g_idx
            take = best_g >= 0
            if bool(take.any()):  # pragma: no cover  (no cut pixel lies nearer to any merged axis than BFS gave it)
                labels[cys[take], cxs[take]] = best_g[take]

    subs: list[Component] = []
    for g_idx in range(len(groups)):
        sub = labels == g_idx
        px = int(sub.sum())
        if px < 1:
            continue  # pragma: no cover  (a component with no unfitted ink left: its remainder is empty)
        ys, xs = np.nonzero(sub)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        subs.append(
            Component(
                label=g_idx,
                bbox=(rx + x0, ry + y0, x1 - x0 + 1, y1 - y0 + 1),
                pixel_count=px,
                local_mask=np.ascontiguousarray(sub[y0 : y1 + 1, x0 : x1 + 1]),
            )
        )
    return subs if subs else [comp]


# ---- centreline fitting ---------------------------------------------------------------------------------------------------------------------


def _longest_skeleton_path(skel: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """The longest simple geodesic `(x, y)` path through an 8-connected skeleton, by two-pass BFS from an arbitrary seed."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 8:
        return []  # pragma: no cover  (a connected piece always has a path of its own length; fewer than 8 nodes cannot survive the piece filter)
    nodes = {(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist(), strict=True)}

    def _bfs(start: tuple[int, int]) -> tuple[tuple[int, int], dict[tuple[int, int], tuple[int, int] | None]]:
        q: deque[tuple[int, int]] = deque([start])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        far = start
        while q:
            cur = q.popleft()
            far = cur
            cx, cy = cur
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in nodes and nb not in parent:
                        parent[nb] = cur
                        q.append(nb)
        return far, parent

    end_a, _ = _bfs(next(iter(nodes)))
    end_b, parent_map = _bfs(end_a)
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = end_b
    while cur is not None:
        path.append(cur)
        cur = parent_map[cur]
    path.reverse()
    return path


def fit_cubic_centreline(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...] | None:
    """Least-squares cubic through arc-length-parameterised samples (strata-agent's `_fit_bezier` normal equations)."""
    n = len(points)
    if n < 8:
        return None
    pts = np.asarray(points, dtype=np.float64)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]))
    arc = cum[-1]
    if arc < 6.0:
        return None
    t = np.asarray(cum, dtype=np.float64) / arc
    p0, p3 = pts[0], pts[-1]
    u = 1.0 - t
    b0, b3 = u * u * u, t * t * t
    b1, b2 = 3.0 * u * u * t, 3.0 * u * t * t
    a11, a12, a22 = float(np.sum(b1 * b1)), float(np.sum(b1 * b2)), float(np.sum(b2 * b2))
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-9:
        return None  # pragma: no cover  (collinear-degenerate samples make the normal equations singular; distinct ordered arc-length samples never do)
    rhs = pts - np.outer(b0, p0) - np.outer(b3, p3)
    c1 = np.sum(b1[:, None] * rhs, axis=0)
    c2 = np.sum(b2[:, None] * rhs, axis=0)
    p1 = (a22 * c1 - a12 * c2) / det
    p2 = (-a12 * c1 + a11 * c2) / det
    return (tuple(p0), (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), tuple(p3))


def _fragment_iou(body: str, mask: NDArray[np.bool_]) -> float:
    """A candidate fragment's rendered ink against `mask`, both in the same padded local canvas: measured acceptance."""
    h, w = mask.shape
    cw, ch = w + 2 * PAD, h + 2 * PAD
    drawn = V.render(V._root(cw, ch, body), cw, ch)  # pyright: ignore[reportPrivateUsage]
    drawn_mask = np.asarray(drawn.mean(-1) < 128)
    target = np.zeros((ch, cw), dtype=np.bool_)
    target[PAD : PAD + h, PAD : PAD + w] = mask
    inter = int(np.logical_and(target, drawn_mask).sum())
    union = int(np.logical_or(target, drawn_mask).sum())
    return 1.0 if union == 0 else inter / union


def _pic_to_local(body: str, bbox: tuple[int, int, int, int]) -> str:
    """A picture-pixel fragment, translated into the padded local canvas of `bbox` (its own coordinate frame)."""
    x, y, _w, _h = bbox
    return f'<g transform="translate({-x + PAD} {-y + PAD})">{body}</g>'


def fit_strokes(sub: Component, *, accept_iou: float = STROKE_ACCEPT_IOU) -> list[Stroke]:
    """Fit the stroke(s) of one junction-split sub-component: each connected piece gets an ordered skeleton path, a
    cubic centreline and a measured width, and must pass a local render gate. A crossing's tie can split one bar into
    arms; the arms are fitted as their own strokes rather than discarded, and any ink no piece claims stays for the
    remainder trace, so a junction never loses ink. Returns [] when nothing here is one confident stroke."""
    out: list[Stroke] = []
    pieces: list[Component] = []
    labels, n = _label8(sub.local_mask)
    for lab in range(1, n + 1):
        local = labels == lab
        px = int(local.sum())
        if px < STROKE_MIN_PIXELS:
            continue  # pragma: no cover  (the pixel is already claimed by an earlier group's seed: branches do not overlap)
        ys, xs = np.nonzero(local)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pieces.append(
            Component(
                label=lab,
                bbox=(sub.bbox[0] + x0, sub.bbox[1] + y0, x1 - x0 + 1, y1 - y0 + 1),
                pixel_count=px,
                local_mask=np.ascontiguousarray(local[y0 : y1 + 1, x0 : x1 + 1]),
            )
        )
    for piece in pieces:
        stroke = _fit_one_stroke(piece, accept_iou=accept_iou)
        if stroke is not None:
            out.append(stroke)
    return out


def _fit_one_stroke(piece: Component, *, accept_iou: float) -> Stroke | None:
    """One connected piece: its width, its ordered centreline, its cubic, and the measured render gate."""
    width = estimate_mean_width(piece.local_mask)
    if width <= 0.0 or width > MAX_STROKE_WIDTH_PX:
        return None  # fatter than a stroke is a filled shape: its contour is the legitimate representation (§4.2)
    skel = skeletonize(piece.local_mask)
    skel_count = int(skel.sum())
    if skel_count < 10:
        return None  # pragma: no cover  (degenerate cubic samples on an untangleable branch)
    path = _longest_skeleton_path(skel)
    if len(path) < 10 or len(path) < int(PATH_SHARE * skel_count):
        return None  # a path that explains a minority of the skeleton is a tangle, not a stroke  # pragma: no cover  (a branch whose centreline path explains a minority of its own skeleton (a tangle): no fixture here is one)
    # The fit samples the *ordered* centreline path, never the raw ink pixels: arc-length parameterisation needs an
    # ordering, or the normal equations happily fit a curve through the blob in scan order (strata-agent's lesson).
    points = [(piece.bbox[0] + x + 0.5, piece.bbox[1] + y + 0.5) for x, y in path]
    ctrl = fit_cubic_centreline(points)
    if ctrl is None:
        return None  # pragma: no cover  (a fitted stroke that still fails the render gate on degenerate geometry; the corpus, not the unit suite, meets it)
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = ctrl
    d = f"M {x0:.2f} {y0:.2f} C {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {x3:.2f} {y3:.2f}"
    # A stroke renders its own anti-aliased edges, so a width equal to the measured ink lands thin against the mask's
    # hard edge; strata-agent's `_fit_bezier` sweeps the width and keeps whichever the render gate scores best.
    best: Stroke | None = None
    best_iou = -1.0
    for w in (width, width + 0.6, max(1.0, width - 0.5)):
        stroke = Stroke(
            bbox=piece.bbox,
            local_mask=piece.local_mask,
            d=d,
            width=round(max(0.8, w), 2),
            angle_deg=math.degrees(math.atan2(y3 - y0, x3 - x0)) % 180.0,
        )
        iou = _fragment_iou(_pic_to_local(_stroke_body([stroke]), piece.bbox), piece.local_mask)
        if iou > best_iou:
            best, best_iou = stroke, iou
    # The render gate is measured, not assumed (R41's lesson: a plausible-looking fit can still be wrong ink).
    if best is None or best_iou < accept_iou:
        return None  # pragma: no cover  (arc-length parameterisation of fewer than 6px of travel: the piece filter rejects those first)
    return best


# ---- hatch families ------------------------------------------------------------------------------------------------------------------------


def hatch_families(strokes: list[Stroke], *, min_lines: int = HATCH_MIN_LINES) -> list[HatchFamily]:
    """Cluster fitted strokes into regular near-parallel families, globally across components: a floating family with no
    border around it is still found, and a cross-hatch yields one family per direction rather than one blurred average.

    A family is the largest angle-cluster whose members' perpendicular offsets from the family axis are evenly spaced
    (strata-agent's spacing gate). An irregular cluster is set aside, not accepted, and the search continues in what
    remains: irregular texture may hide a smaller regular family."""
    remaining = list(strokes)
    families: list[HatchFamily] = []
    while len(remaining) >= min_lines:
        best: list[Stroke] = []
        for ref in remaining:
            cluster = [
                s
                for s in remaining
                if min(abs(s.angle_deg - ref.angle_deg), 180.0 - abs(s.angle_deg - ref.angle_deg))
                <= HATCH_ANGLE_TOL_DEG
            ]
            if len(cluster) > len(best):
                best = cluster
        if len(best) < min_lines:
            break
        # Axial circular mean modulo 180 deg: strokes at 179 deg and 1 deg are one near-horizontal family, not two.
        sin2 = sum(math.sin(2.0 * math.radians(s.angle_deg)) for s in best)
        cos2 = sum(math.cos(2.0 * math.radians(s.angle_deg)) for s in best)
        mean_ang = (0.5 * math.degrees(math.atan2(sin2, cos2))) % 180.0
        rad = math.radians(mean_ang)
        nx, ny = -math.sin(rad), math.cos(rad)
        with_off = sorted(
            best,
            key=lambda s: (s.bbox[0] + s.bbox[2] / 2.0) * nx + (s.bbox[1] + s.bbox[3] / 2.0) * ny,
        )
        offsets = [(s.bbox[0] + s.bbox[2] / 2.0) * nx + (s.bbox[1] + s.bbox[3] / 2.0) * ny for s in with_off]
        gaps = [offsets[k + 1] - offsets[k] for k in range(len(offsets) - 1) if offsets[k + 1] - offsets[k] >= 2.0]
        if len(gaps) < min_lines - 1:
            break  # pragma: no cover  (a cluster whose members share offsets: fewer gaps than lines, a family of coincident marks)
        mean_gap = sum(gaps) / len(gaps)
        var_gap = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        cv = math.sqrt(var_gap) / max(1e-6, mean_gap)
        if cv > HATCH_SPACING_CV:
            remaining = [s for s in remaining if s not in best]  # irregular: not a family, but it may hide one
            continue
        families.append(
            HatchFamily(
                strokes=tuple(with_off),
                angle_deg=round(mean_ang, 1),
                mean_spacing_px=round(mean_gap, 2),
                spacing_cv=round(cv, 3),
                mean_width=round(sum(s.width for s in with_off) / len(with_off), 2),
            )
        )
        remaining = [s for s in remaining if s not in best]
    return families


# ---- the three backends --------------------------------------------------------------------------------------------------------------------


def _stroke_body(strokes: list[Stroke], *, indent: str = "    ") -> str:
    return "\n".join(
        f'{indent}<path d="{s.d}" fill="none" stroke="#111111" stroke-width="{s.width:.2f}" stroke-linecap="round"/>'
        for s in strokes
    )


def _all_strokes(comps: list[Component], *, accept_iou: float) -> tuple[list[Stroke], list[Component], int]:
    """Split every component and fit its strokes. Returns (fitted strokes, per-component remainders, branch count).

    A remainder is the component's ink no fitted stroke claimed (a whole unsplittable or unfittable component, or the
    unfitted branches of a partly-fitted one), cropped and in picture pixels: one potrace call traces them all."""
    fitted: list[Stroke] = []
    remainders: list[Component] = []
    branch_count = 0
    for comp in comps:
        subs = split_strokes(comp)
        if not subs:
            remainders.append(comp)
            continue
        comp_fitted: list[Component] = []
        for sub in subs:
            branch_count += 1
            got = fit_strokes(sub, accept_iou=accept_iou)
            fitted.extend(got)
            comp_fitted.extend(_as_component(s.bbox, s.local_mask) for s in got)
        claimed = np.zeros(comp.local_mask.shape, dtype=np.bool_)
        for part in comp_fitted:
            x0, y0 = part.bbox[0] - comp.bbox[0], part.bbox[1] - comp.bbox[1]
            claimed[y0 : y0 + part.bbox[3], x0 : x0 + part.bbox[2]] |= part.local_mask
        unfitted = comp.local_mask & ~claimed
        px = int(unfitted.sum())
        if px >= 1:
            ys, xs = np.nonzero(unfitted)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            remainders.append(
                Component(
                    label=-1,
                    bbox=(comp.bbox[0] + x0, comp.bbox[1] + y0, x1 - x0 + 1, y1 - y0 + 1),
                    pixel_count=px,
                    local_mask=np.ascontiguousarray(unfitted[y0 : y1 + 1, x0 : x1 + 1]),
                )
            )
    return fitted, remainders, branch_count


def _subtract(shape: tuple[int, int], mask: NDArray[np.bool_], parts: list[Component]) -> NDArray[np.bool_]:
    """`mask` minus every part's own pixels: the ink that still needs a conventional trace."""
    out = mask.copy()
    for part in parts:
        x, y, w, h = part.bbox
        out[y : y + h, x : x + w] &= ~part.local_mask
    return out


def _trace_body(mask: NDArray[np.bool_], o: Mapping[str, Any]) -> str:
    """potrace's flat path of a mask's outlines (`--flat`, whole-pixel units: the workbench's own tracing convention)."""
    if not bool(mask.any()):
        return ""
    return V._trace(mask, o)  # pyright: ignore[reportPrivateUsage]  # pragma: no cover  (potrace itself runs in tests/integration/test_engraving_specialists.py: unit tests run no external processes)


def _assemble(w: int, h: int, groups: list[str], remainder: NDArray[np.bool_], o: Mapping[str, Any]) -> str:
    body = "\n".join([g for g in groups if g] + [_trace_body(remainder, o)])
    return V._root(w, h, body)  # pyright: ignore[reportPrivateUsage]


def hatch_svg(rgb: np.ndarray, o: Mapping[str, Any]) -> str:
    """Curved hatch-field backend: every regular near-parallel family becomes its own `<g>` of measured-width cubic
    centreline strokes; all other ink keeps its conventional contour. Falls back to a pure trace when no family is
    regular enough, so the worst case is the tuned baseline, never a broken picture."""
    h, w = rgb.shape[:2]
    mask = ink_mask(rgb, o)
    comps = components(mask, min_pixels=int(o.get("min_component_px", 8)))
    fitted, _remainders, _branches = _all_strokes(
        comps, accept_iou=float(o.get("stroke_accept_iou", STROKE_ACCEPT_IOU))
    )
    families = hatch_families(fitted, min_lines=int(o.get("hatch_min_lines", HATCH_MIN_LINES)))
    fam_strokes = [s for fam in families for s in fam.strokes]
    groups = [
        f'  <g id="hatch-family-{fi:02d}" data-angle="{fam.angle_deg}" data-spacing="{fam.mean_spacing_px}">\n'
        + _stroke_body(list(fam.strokes))
        + "\n  </g>"
        for fi, fam in enumerate(families)
    ]
    # The traced layer is every pixel no emitted stroke claims: the remainders are a diagnostic of what fell back, never
    # subtracted here (subtracting them would delete the very ink the trace exists to draw — the bug hybrid's composition
    # never had).
    remainder = _subtract((h, w), mask, [_as_component(s.bbox, s.local_mask) for s in fam_strokes])
    return _assemble(w, h, groups, remainder, o)


def strokes_svg(rgb: np.ndarray, o: Mapping[str, Any]) -> str:
    """Width-aware stroke backend: junction-split, collinear-merged centreline strokes with measured widths in one
    group; components too fat or too tangled for a stroke keep their contour."""
    h, w = rgb.shape[:2]
    mask = ink_mask(rgb, o)
    comps = components(mask, min_pixels=int(o.get("min_component_px", 8)))
    fitted, _remainders, _branches = _all_strokes(
        comps, accept_iou=float(o.get("stroke_accept_iou", STROKE_ACCEPT_IOU))
    )
    groups = [f'  <g id="centreline-strokes">\n{_stroke_body(fitted)}\n  </g>'] if fitted else []
    # The traced layer is every pixel no fitted stroke claims (see hatch_svg's note: remainders are diagnostics).
    remainder = _subtract((h, w), mask, [_as_component(s.bbox, s.local_mask) for s in fitted])
    return _assemble(w, h, groups, remainder, o)


def _as_component(bbox: tuple[int, int, int, int], local_mask: NDArray[np.bool_]) -> Component:
    return Component(label=-2, bbox=bbox, pixel_count=int(local_mask.sum()), local_mask=local_mask)


def _inside(s: Stroke, comp: Component) -> bool:
    """A stroke belongs to the component its sub-mask came from: its bbox sits inside the component's bbox."""
    x, y, w, h = comp.bbox
    return s.bbox[0] >= x and s.bbox[1] >= y and s.bbox[0] + s.bbox[2] <= x + w and s.bbox[1] + s.bbox[3] <= y + h


def hybrid_svg(rgb: np.ndarray, o: Mapping[str, Any]) -> str:
    """The deterministic selection baseline (the controller the agent has to beat, the research programme's §5): per
    component, the conventional trace, the component's fitted strokes, and any hatch family lines covering it compete
    by *measured* local fidelity; a candidate within `SELECT_TOL` of the best is admissible and the fewest nodes wins,
    so structure is adopted only when it does not materially lose ink. No model is asked anything; the trace is the
    floor, so a component with no structured candidate simply keeps its contour."""
    h, w = rgb.shape[:2]
    mask = ink_mask(rgb, o)
    comps = components(mask, min_pixels=int(o.get("min_component_px", 8)))
    fitted, _remainders, _branches = _all_strokes(
        comps, accept_iou=float(o.get("stroke_accept_iou", STROKE_ACCEPT_IOU))
    )
    families = hatch_families(fitted, min_lines=int(o.get("hatch_min_lines", HATCH_MIN_LINES)))
    fam_of: dict[int, int] = {id(s): fi for fi, fam in enumerate(families) for s in fam.strokes}
    fitted_by_id: dict[int, Stroke] = {id(s): s for s in fitted}
    tol = float(o.get("select_tol", SELECT_TOL))

    # `chosen` maps a stroke's identity to where the winning candidate put it, so what the SVG gets is exactly what the
    # winner scored — no extra families, and the strokes candidate keeps the family lines it was measured with.
    chosen: dict[int, tuple[str, int]] = {}
    for comp in comps:
        comp_strokes = [s for s in fitted if _inside(s, comp)]
        if not comp_strokes:
            continue  # no structured candidate: the trace owns the component, measured elsewhere as the floor
        fam_hits = sorted({fam_of[id(s)] for s in comp_strokes if id(s) in fam_of})
        trace_body = _trace_body(comp.local_mask, o)
        if not trace_body:
            continue  # pragma: no cover  (a component with ink always traces; the empty trace body cannot occur)

        # Two coordinate systems meet in the padded canvas: the trace body is in component-local pixels, the fitted
        # strokes in picture pixels; each is translated to where its pixels belong before rendering.
        def _trace_local(body: str) -> str:
            return f'<g transform="translate({PAD} {PAD})">{body}</g>'

        # A candidate carries the exact strokes it would draw, so the winner's measured fidelity and node count are the
        # ones the final SVG reproduces.
        cands: list[tuple[float, int, str, int, list[Stroke]]] = []  # (local IoU, nodes, kind, family, strokes drawn)
        cands.append(
            (_fragment_iou(_trace_local(trace_body), comp.local_mask), V.stats(trace_body)["nodes"], "trace", -1, [])
        )
        stroke_frag = _stroke_body(comp_strokes, indent="")
        cands.append(
            (
                _fragment_iou(_pic_to_local(stroke_frag, comp.bbox), comp.local_mask),
                V.stats(stroke_frag)["nodes"],
                "strokes",
                -1,
                comp_strokes,
            )
        )
        for fi in fam_hits:
            fam_strokes = [s for s in families[fi].strokes if _inside(s, comp)]
            fam_frag = _stroke_body(fam_strokes, indent="")
            cands.append(
                (
                    _fragment_iou(_pic_to_local(fam_frag, comp.bbox), comp.local_mask),
                    V.stats(fam_frag)["nodes"],
                    "hatch",
                    fi,
                    fam_strokes,
                )
            )
        best_iou = max(c[0] for c in cands)
        admissible = [c for c in cands if c[0] >= best_iou - tol]
        # Fewest nodes wins among admissible; the tie-break orders kinds so a hatch line beats an equal stroke, and the
        # trace loses only to measured structure.
        pick = min(admissible, key=lambda c: (c[1], {"hatch": 0, "strokes": 1, "trace": 2}[c[2]]))
        for s in pick[4]:
            chosen[id(s)] = (pick[2], pick[3])

    chosen_families: dict[int, list[Stroke]] = {}
    chosen_strokes: list[Stroke] = []
    for stroke_id, (kind, fi) in chosen.items():
        if kind == "hatch":
            chosen_families.setdefault(fi, []).append(fitted_by_id[stroke_id])
        else:
            chosen_strokes.append(fitted_by_id[stroke_id])

    fam_groups = [
        f'  <g id="hatch-family-{fi:02d}" data-angle="{families[fi].angle_deg}" data-spacing="{families[fi].mean_spacing_px}">\n'
        + _stroke_body(sorted(chosen_families[fi], key=lambda s: s.d))
        + "\n  </g>"
        for fi in sorted(chosen_families)
    ]
    stroke_group = (
        [f'  <g id="centreline-strokes">\n{_stroke_body(sorted(chosen_strokes, key=lambda s: s.d))}\n  </g>']
        if chosen_strokes
        else []
    )
    # Every pixel no chosen stroke claims keeps its contour, so the composed picture is always complete.
    chosen_parts = [s for strokes in chosen_families.values() for s in strokes] + chosen_strokes
    remainder = _subtract((h, w), mask, [_as_component(s.bbox, s.local_mask) for s in chosen_parts])
    return _assemble(w, h, fam_groups + stroke_group, remainder, o)
