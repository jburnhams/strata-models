"""Phase 1 (P1) engraving benchmark corpus: manifests, rights checks, leakage guards, native crops, and Synthetic-Geometry.

Implements the corpus design from the engraving vectorisation research programme:
- Canonical `schema_version = 1` item manifests with explicit artwork/scan rights and provenance.
- Structural observation/evaluation separation (`strip_evaluator_only`, `verify_no_leakage`) so agent
  runners never receive evaluator-only references, target SVGs, or ground-truth stroke/hatch metadata.
- Deterministic grouped `engraving-dev` / `engraving-test` splitting by `(work_id, page_locator)` so
  neither multi-figure pages nor diagnostic crops can straddle splits, pinning the historical Punch &
  Judy pilot items strictly to `engraving-dev`.
- Source-native diagnostic crop extraction (1:1 scan pixels, never downsampled) with explicit pixel
  coordinate transforms back to the source scan.
- Deterministic `Synthetic-Geometry` linework & hatching suite (tapered curves, curved parallel hatch,
  graduated cross-hatch, stipple patch, merged black shadow, and composite engraving with scan defect)
  in clean and controlled scan-degraded variants with exact vector ground truth.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from stratamodels.runtimes.vectorise import render as render_svg

SCHEMA_VERSION = 1

DEFAULT_ALLOWED_OBSERVATIONS: tuple[str, ...] = ("source_scan", "input_ink_mask", "derived_crops")

# Historical Punch & Judy pilot figures that were repeatedly inspected in early strata-agent runs;
# per §6 of the research programme, these MUST remain in engraving-dev and never enter engraving-test.
PINNED_DEV_WORK_PAGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("c1828", "p012"),
        ("c1828", "p016"),
        ("c1828", "p020"),
        ("c1828", "p024"),
        ("hist", "p115"),
        ("hist", "p118"),
        ("hist", "p124"),
        ("hist", "p138"),
    }
)

# Known book provenance & rights disposition (artwork rights and scan rights tracked separately).
WORK_PROVENANCE: dict[str, dict[str, Any]] = {
    "c1828": {
        "work_id": "collier-cruikshank-1828-punch-and-judy",
        "artist_id": "george-cruikshank",
        "edition_id": "1828-london-prowett",
        "artwork_rights": "public_domain",
        "scan_rights": "review_required",
        "publication_approved": False,
    },
    "w1874": {
        "work_id": "ward-1874",
        "artist_id": "unknown",
        "edition_id": "1874",
        "artwork_rights": "public_domain",
        "scan_rights": "review_required",
        "publication_approved": False,
    },
    "hist": {
        "work_id": "speaight-1970-history-of-the-english-puppet-theatre",
        "artist_id": "various-reproduced",
        "edition_id": "1970",
        "artwork_rights": "review_required",
        "scan_rights": "review_required",
        "publication_approved": False,
    },
    "synthetic-geometry": {
        "work_id": "strata-synthetic-geometry-v1",
        "artist_id": "procedural-generator-v1",
        "edition_id": "v1",
        "artwork_rights": "cc0_generated",
        "scan_rights": "cc0_generated",
        "publication_approved": True,
    },
}

_VALID_SUITES = frozenset({"engraving-dev", "engraving-test", "synthetic-geometry", "paired-scan"})
_VALID_SPLITS = frozenset({"dev", "test"})
_VALID_REF_AVAILABILITY = frozenset({"none", "exact_svg", "expert_mask"})
_BOOK_FILE_RE = re.compile(r"^(w1874|c1828|hist)-p(\d+)-f(\w+)\.(jpe?g|png)$", re.I)


def sha256_file(path: str | Path) -> str:
    """Return lowercase hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_manifest_hash(items: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 over a sorted list of manifest items (excluding local abs paths)."""
    normalised = []
    for item in sorted(items, key=lambda x: str(x.get("item_id", ""))):
        cp = copy.deepcopy(item)
        # Normalise filesystem-specific paths to basenames so hashes are machine-independent.
        inp = cp.get("input")
        if isinstance(inp, dict) and isinstance(inp.get("path"), str):
            inp["path"] = os.path.basename(inp["path"])
        ref = cp.get("reference")
        if isinstance(ref, dict) and isinstance(ref.get("svg_path"), str):
            ref["svg_path"] = os.path.basename(ref["svg_path"])
        normalised.append(cp)
    blob = json.dumps(normalised, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(blob)


def validate_manifest_item(item: dict[str, Any]) -> list[str]:
    """Return a list of schema/provenance/rights validation errors (empty list means valid)."""
    errs: list[str] = []
    if item.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}, got {item.get('schema_version')!r}")
    if not isinstance(item.get("item_id"), str) or not item["item_id"].strip():
        errs.append("item_id must be a non-empty string")
    if item.get("suite") not in _VALID_SUITES:
        errs.append(f"suite must be one of {sorted(_VALID_SUITES)}, got {item.get('suite')!r}")
    if item.get("split") not in _VALID_SPLITS:
        errs.append(f"split must be one of {sorted(_VALID_SPLITS)}, got {item.get('split')!r}")

    src = item.get("source")
    if not isinstance(src, dict):
        errs.append("source must be a dict")
    else:
        for req in ("work_id", "image_sha256", "artwork_rights", "scan_rights"):
            val = src.get(req)
            if not isinstance(val, str) or not val.strip():
                errs.append(f"source.{req} must be a non-empty string")

    inp = item.get("input")
    if not isinstance(inp, dict):
        errs.append("input must be a dict")
    else:
        for dim in ("width_px", "height_px"):
            val = inp.get(dim)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                errs.append(f"input.{dim} must be a positive int")
        if not isinstance(inp.get("artifact_id"), str) or not inp["artifact_id"].strip():
            errs.append("input.artifact_id must be a non-empty string")
        obs = inp.get("allowed_observations")
        if not isinstance(obs, list) or not obs or not all(isinstance(x, str) for x in obs):
            errs.append("input.allowed_observations must be a non-empty list of strings")

    ref = item.get("reference")
    if not isinstance(ref, dict):
        errs.append("reference must be a dict")
    else:
        if ref.get("availability") not in _VALID_REF_AVAILABILITY:
            errs.append(f"reference.availability must be one of {sorted(_VALID_REF_AVAILABILITY)}")
        if ref.get("evaluator_only") is not True:
            errs.append("reference.evaluator_only must be True")

    pub = item.get("publication")
    if not isinstance(pub, dict) or not isinstance(pub.get("approved"), bool):
        errs.append("publication.approved must be a bool")

    return errs


def strip_evaluator_only(item: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied agent-visible view of a manifest item with all evaluator-only fields removed."""
    out = copy.deepcopy(item)
    out.pop("reference", None)
    # Strip any accidental ground-truth keys inside labels as well.
    labels = out.get("labels")
    if isinstance(labels, dict):
        for k in list(labels):
            if k.startswith("gt_") or k in ("ground_truth", "edit_groups", "stroke_count_gt"):
                labels.pop(k, None)
    return out


def _collect_strings(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.append(str(k))
            found.extend(_collect_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found.extend(_collect_strings(v))
    return found


def _has_key(obj: Any, name: str) -> bool:
    """True when any dict nested in `obj` has `name` as a key (keys are not quoted in the flattened haystack)."""
    if isinstance(obj, dict):
        return name in obj or any(_has_key(v, name) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_key(v, name) for v in obj)
    return False


def verify_no_leakage(agent_payload: Any, manifest_items: list[dict[str, Any]]) -> list[str]:
    """Verify that an agent-facing payload contains no evaluator-only paths, hashes, or sentinel tokens."""
    haystack = "\n".join(_collect_strings(agent_payload))
    leaks: list[str] = []
    for item in manifest_items:
        ref = item.get("reference")
        if not isinstance(ref, dict):
            continue
        item_id = item.get("item_id", "?")
        for key in ("svg_path", "svg_sha256", "mask_path", "mask_sha256", "sentinel"):
            val = ref.get(key)
            if isinstance(val, str) and len(val) >= 6:
                if val in haystack:
                    leaks.append(f"leaked reference.{key} for {item_id}: {val!r}")
                base = os.path.basename(val)
                if key.endswith("_path") and len(base) >= 6 and base in haystack:
                    leaks.append(f"leaked basename of reference.{key} for {item_id}: {base!r}")
        gt = ref.get("ground_truth")
        if isinstance(gt, dict):
            sentinel = gt.get("sentinel")
            if isinstance(sentinel, str) and len(sentinel) >= 6 and sentinel in haystack:
                leaks.append(f"leaked ground_truth.sentinel for {item_id}")
    if _has_key(agent_payload, "evaluator_only"):
        leaks.append("leaked key 'evaluator_only' in agent payload")
    return leaks


def measure_image_stats(img: Image.Image) -> dict[str, Any]:
    """Compute deterministic linework statistics (ink density, stroke width estimate, orientation entropy)."""
    from scipy.ndimage import distance_transform_edt, sobel

    grey = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    # Flatten mildly yellowed paper via 95th percentile normalisation.
    p95 = float(np.percentile(grey, 95))
    norm = np.clip(grey / max(p95, 0.25), 0.0, 1.0)
    # Otsu-like adaptive ink threshold capped at 0.72 so clean synthetic white stays white.
    ink = norm < 0.65
    ink_density = float(ink.mean())

    # Half-width via Euclidean distance transform on ink mask -> mean full stroke width in px.
    if ink.any():
        dist = distance_transform_edt(ink)
        # Skeleton-like ridge pixels are local maxima or top quartile of distances within ink.
        ink_d = dist[ink]
        mean_stroke_px = round(float(2.0 * np.percentile(ink_d, 75)), 2)
    else:
        mean_stroke_px = 0.0

    # Orientation entropy of edge gradients (8 angular bins over [0, pi)).
    gx = sobel(norm, axis=1)
    gy = sobel(norm, axis=0)
    mag = np.hypot(gx, gy)
    strong = mag > max(float(np.percentile(mag, 85)), 0.05)
    if strong.any():
        angles = np.mod(np.arctan2(gy[strong], gx[strong]), math.pi)
        hist, _ = np.histogram(angles, bins=8, range=(0.0, math.pi), weights=mag[strong])
        probs = hist / max(float(hist.sum()), 1e-12)
        probs = probs[probs > 0]
        entropy = float(-(probs * np.log2(probs)).sum())  # max 3.0 bits for 8 bins
    else:
        entropy = 0.0

    # Coarse complexity bucket based on ink density + orientation entropy.
    if ink_density < 0.08 and entropy < 2.2:
        complexity = "low"
    elif ink_density < 0.24 and entropy < 2.75:
        complexity = "medium"
    else:
        complexity = "high"

    return {
        "ink_density": round(ink_density, 4),
        "mean_stroke_px": mean_stroke_px,
        "orientation_entropy": round(entropy, 3),
        "complexity": complexity,
    }


def extract_native_crops(
    image_path: str | Path,
    out_dir: str | Path,
    parent_item: dict[str, Any],
    *,
    crop_size: int = 384,
    max_crops: int = 2,
    stride: int | None = None,
) -> list[dict[str, Any]]:
    """Extract deterministic 1:1 native-resolution diagnostic crops from high-detail regions of an engraving.

    Never downsamples the source scan. Records exact `(x, y, width, height)` scan coordinates and
    inherits parent `suite`, `split`, `source`, and `publication` so crops never straddle splits.
    """
    from scipy.ndimage import sobel, uniform_filter

    if max_crops < 0:
        raise ValueError("max_crops must be >= 0")
    if max_crops == 0:
        return []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if min(w, h) < crop_size:
            return []

        grey = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
        p95 = float(np.percentile(grey, 95))
        norm = np.clip(grey / max(p95, 0.25), 0.0, 1.0)
        ink = (norm < 0.65).astype(np.float32)
        grad = np.hypot(sobel(norm, axis=1), sobel(norm, axis=0))
        # Local detail energy = gradient magnitude weighted by non-saturated ink presence.
        detail_map = uniform_filter(grad * (0.25 + ink), size=max(16, crop_size // 8))

        step = stride or max(32, crop_size // 4)
        candidates: list[tuple[float, int, int]] = []
        for y in range(0, h - crop_size + 1, step):
            for x in range(0, w - crop_size + 1, step):
                patch_ink = float(ink[y : y + crop_size, x : x + crop_size].mean())
                if patch_ink < 0.04 or patch_ink > 0.85:
                    continue
                score = float(detail_map[y : y + crop_size, x : x + crop_size].mean())
                candidates.append((score, x, y))

        candidates.sort(key=lambda t: (-t[0], t[2], t[1]))
        chosen: list[tuple[int, int]] = []
        for _score, x, y in candidates:
            # Enforce non-overlapping crops (IoU == 0).
            if any(abs(x - cx) < crop_size and abs(y - cy) < crop_size for cx, cy in chosen):
                continue
            chosen.append((x, y))
            if len(chosen) >= max_crops:
                break

        crop_items: list[dict[str, Any]] = []
        parent_id = str(parent_item["item_id"])
        for idx, (x, y) in enumerate(chosen):
            crop = rgb.crop((x, y, x + crop_size, y + crop_size))
            crop_id = f"{parent_id}-crop{idx:02d}"
            fname = f"{crop_id}.png"
            fpath = out_path / fname
            crop.save(fpath, format="PNG", compress_level=6)
            stats = measure_image_stats(crop)
            crop_sha = sha256_file(fpath)

            src = copy.deepcopy(parent_item["source"])
            src["image_sha256"] = crop_sha
            src["parent_item_id"] = parent_id

            crop_item: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "item_id": crop_id,
                "suite": parent_item["suite"],
                "split": parent_item["split"],
                "source": src,
                "input": {
                    "artifact_id": f"crop:{crop_id}",
                    "path": str(fpath),
                    "width_px": crop_size,
                    "height_px": crop_size,
                    "dpi": parent_item["input"].get("dpi"),
                    "crop_box_px": [x, y, crop_size, crop_size],
                    "allowed_observations": list(DEFAULT_ALLOWED_OBSERVATIONS),
                },
                "labels": {
                    "techniques": list(parent_item.get("labels", {}).get("techniques", [])),
                    "complexity": stats["complexity"],
                    "degradation": parent_item.get("labels", {}).get("degradation", "unassessed"),
                    "ink_density": stats["ink_density"],
                    "mean_stroke_px": stats["mean_stroke_px"],
                    "orientation_entropy": stats["orientation_entropy"],
                    "is_crop": True,
                },
                "reference": {
                    "availability": "none",
                    "evaluator_only": True,
                },
                "publication": copy.deepcopy(parent_item["publication"]),
            }
            crop_items.append(crop_item)
        return crop_items


def _canonical_work(name: str) -> str:
    """Canonical lower-case `work_id` for a book short name (or for a work_id itself)."""
    prov = WORK_PROVENANCE.get(name.lower())
    return str(prov["work_id"] if prov else name).lower()


def _group_key_for_book_item(book: str, page_locator: str) -> tuple[str, str]:
    return (book.lower(), page_locator.lower())


def build_engraving_splits(
    records: list[dict[str, Any]],
    *,
    test_fraction: float = 0.4,
    seed: str = "strata-engraving-p1-v1",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition engraving items into grouped `(dev, test)` splits.

    Grouping unit is `(work_id, page_locator)` so multiple figures or crops from the same page
    never straddle `dev` and `test`. Items matching `PINNED_DEV_WORK_PAGES` are forced into `dev`.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        src = rec["source"]
        work = _canonical_work(str(src.get("work_id") or src.get("book_short")))
        page = str(src.get("page_locator") or rec["item_id"])
        groups.setdefault((work, page.lower()), []).append(rec)

    # Pins are written with book short names; a group is pinned when its work id or any of its records' short names match.
    pinned_keys = {(_canonical_work(w), p) for w, p in PINNED_DEV_WORK_PAGES}
    for gk, recs in groups.items():
        if any((str(r["source"].get("book_short") or "").lower(), gk[1]) in PINNED_DEV_WORK_PAGES for r in recs):
            pinned_keys.add(gk)
    dev_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

    unpinned: list[tuple[str, tuple[str, str]]] = []
    for gk in sorted(groups):
        if gk in pinned_keys:
            for it in groups[gk]:
                cp = copy.deepcopy(it)
                cp["suite"] = "engraving-dev"
                cp["split"] = "dev"
                dev_items.append(cp)
        else:
            digest = sha256_bytes(f"{seed}:{gk[0]}:{gk[1]}".encode())
            unpinned.append((digest, gk))

    unpinned.sort(key=lambda t: t[0])
    n_test = round(len(unpinned) * test_fraction)
    test_group_keys = {gk for _, gk in unpinned[:n_test]}

    for _, gk in unpinned:
        is_test = gk in test_group_keys
        for it in groups[gk]:
            cp = copy.deepcopy(it)
            cp["suite"] = "engraving-test" if is_test else "engraving-dev"
            cp["split"] = "test" if is_test else "dev"
            (test_items if is_test else dev_items).append(cp)

    dev_items.sort(key=lambda x: x["item_id"])
    test_items.sort(key=lambda x: x["item_id"])
    return dev_items, test_items


def build_book_engraving_manifest(
    pictures_dir: str | Path,
    labels_toml: str | Path,
    *,
    crops_dir: str | Path | None = None,
    allowed_kinds: frozenset[str] = frozenset({"engraving", "wood-engraving", "woodcut", "line-drawing"}),
    test_fraction: float = 0.4,
    crop_size: int = 384,
    max_crops_per_item: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build grouped `engraving-dev` and `engraving-test` manifests from labelled book figures."""
    import tomllib

    pic_dir = Path(pictures_dir)
    with open(labels_toml, "rb") as f:
        labs = tomllib.load(f)["pictures"]

    by_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for lab in labs:
        by_page.setdefault((lab["book"].lower(), int(lab["page"])), []).append(lab)

    best_per_label: dict[tuple[str, int, int], tuple[bool, dict[str, Any]]] = {}
    for fname in sorted(os.listdir(pic_dir)):
        m = _BOOK_FILE_RE.match(fname)
        if not m:
            continue
        book = m.group(1).lower()
        page_num = int(m.group(2))
        fig_id = m.group(3)
        fpath = pic_dir / fname
        cands = by_page.get((book, page_num), [])
        if not cands:
            continue
        with Image.open(fpath) as im:
            w, h = im.size
            if min(w, h) < 64:
                continue
            shape = w / h
            best_idx, best = min(enumerate(cands), key=lambda pair: abs(math.log(shape / pair[1]["shape"])))
            if len(cands) > 1 and abs(math.log(shape / best["shape"])) >= 0.25:
                continue
            if best["kind"] not in allowed_kinds:
                continue
            stats = measure_image_stats(im)

        prov = WORK_PROVENANCE[book]
        page_loc = f"p{page_num:03d}"
        item_id = f"{book}-{page_loc}-f{fig_id}"
        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "item_id": item_id,
            "suite": "engraving-dev",
            "split": "dev",
            "source": {
                "work_id": prov["work_id"],
                "book_short": book,
                "artist_id": prov["artist_id"],
                "edition_id": prov["edition_id"],
                "page_locator": page_loc,
                "source_url": None,
                "image_sha256": sha256_file(fpath),
                "artwork_rights": prov["artwork_rights"],
                "scan_rights": prov["scan_rights"],
            },
            "input": {
                "artifact_id": f"scan:{item_id}",
                "path": str(fpath),
                "width_px": w,
                "height_px": h,
                "dpi": None,
                "allowed_observations": list(DEFAULT_ALLOWED_OBSERVATIONS),
            },
            "labels": {
                "techniques": [best["kind"]],
                "complexity": stats["complexity"],
                "degradation": "unassessed",
                "ink_density": stats["ink_density"],
                "mean_stroke_px": stats["mean_stroke_px"],
                "orientation_entropy": stats["orientation_entropy"],
                "is_crop": False,
            },
            "reference": {
                "availability": "none",
                "evaluator_only": True,
            },
            "publication": {
                "approved": prov["publication_approved"],
            },
        }
        is_figure = fig_id.lower() != "page"
        lkey = (book, page_num, best_idx)
        prev = best_per_label.get(lkey)
        # Prefer cropped figure over full page scan when both exist for the same labelled illustration.
        if prev is None or (is_figure and not prev[0]):
            best_per_label[lkey] = (is_figure, rec)

    # A full-page scan and a cropped figure of the same artwork can match different label indices: keep the figure.
    figure_keys = {
        (k[0], k[1], rec["labels"]["techniques"][0]) for k, (is_fig, rec) in best_per_label.items() if is_fig
    }
    records = [
        rec
        for k, (is_fig, rec) in best_per_label.items()
        if is_fig or (k[0], k[1], rec["labels"]["techniques"][0]) not in figure_keys
    ]

    dev, test = build_engraving_splits(records, test_fraction=test_fraction)

    if crops_dir is not None and max_crops_per_item > 0:
        cdir = Path(crops_dir)
        dev_crops: list[dict[str, Any]] = []
        test_crops: list[dict[str, Any]] = []
        for item in dev:
            dev_crops.extend(
                extract_native_crops(
                    item["input"]["path"], cdir / "dev", item, crop_size=crop_size, max_crops=max_crops_per_item
                )
            )
        for item in test:
            test_crops.extend(
                extract_native_crops(
                    item["input"]["path"], cdir / "test", item, crop_size=crop_size, max_crops=max_crops_per_item
                )
            )
        dev.extend(dev_crops)
        test.extend(test_crops)
        dev.sort(key=lambda x: x["item_id"])
        test.sort(key=lambda x: x["item_id"])

    return dev, test


# ---------------------------------------------------------------------------
# Synthetic-Geometry deterministic linework & hatching generator (512x512)
# ---------------------------------------------------------------------------


def _tapered_ribbon_path(
    pts: list[tuple[float, float]],
    widths: list[float],
) -> str:
    """Build a closed SVG outline path for a variable-width tapered stroke from centreline samples."""
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        x0, y0 = pts[max(0, i - 1)]
        x1, y1 = pts[min(n - 1, i + 1)]
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        hw = widths[i] * 0.5
        left.append((x + nx * hw, y + ny * hw))
        right.append((x - nx * hw, y - ny * hw))
    ring = left + list(reversed(right))
    cmds = [f"M {ring[0][0]:.2f} {ring[0][1]:.2f}"]
    cmds.extend(f"L {px:.2f} {py:.2f}" for px, py in ring[1:])
    cmds.append("Z")
    return " ".join(cmds)


def _cubic_sample(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 32,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


def _svg_wrap(body: str, size: int = 512) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">\n'
        f'  <rect id="paper" x="0" y="0" width="{size}" height="{size}" fill="#ffffff"/>\n'
        f"{body}\n"
        "</svg>\n"
    )


def _archetype_tapered_curves() -> tuple[str, list[str], dict[str, Any]]:
    """Variable-width tapered cubic strokes with crossings and T-junctions."""
    elems: list[str] = []
    stroke_specs = [
        ((48, 96), (170, 32), (340, 180), (464, 92), 1.2, 6.2),
        ((56, 210), (190, 120), (310, 300), (456, 200), 1.5, 5.4),
        ((64, 340), (210, 260), (300, 440), (452, 336), 1.0, 7.0),
        ((96, 448), (220, 370), (320, 470), (432, 412), 1.4, 4.8),
        # Crossing vertical/diagonal stems creating controlled X and T junctions
        ((152, 56), (132, 190), (188, 320), (160, 460), 1.2, 5.2),
        ((344, 52), (368, 180), (312, 310), (352, 456), 1.0, 5.8),
    ]
    for idx, (p0, p1, p2, p3, wmin, wmax) in enumerate(stroke_specs):
        pts = _cubic_sample(p0, p1, p2, p3, steps=40)
        widths = [wmin + (wmax - wmin) * math.sin(math.pi * i / (len(pts) - 1)) for i in range(len(pts))]
        d = _tapered_ribbon_path(pts, widths)
        elems.append(f'    <path id="taper-{idx}" d="{d}" fill="#111111"/>')
    body = '  <g id="tapered-strokes">\n' + "\n".join(elems) + "\n  </g>"
    gt = {
        "archetype": "tapered_curves",
        "stroke_count": len(stroke_specs),
        "width_range_px": [1.0, 7.0],
        "edit_groups": ["tapered-strokes"],
        "sentinel": "SYNTH_GT_TAPERED_CURVES_V1",
    }
    return _svg_wrap(body), ["tapered_strokes", "junctions"], gt


def _archetype_parallel_hatch_curved() -> tuple[str, list[str], dict[str, Any]]:
    """Curved contour-following parallel hatch family with modulated pressure and spacing."""
    arch_d = "M 76 420 L 76 220 C 76 100 436 100 436 220 L 436 420 Z"
    hatch_lines: list[str] = []
    # 26 curved contour-following hatch strokes with spacing graduating from 8.5 px to 15.5 px
    y = 132.0
    idx = 0
    while y < 406.0:
        t = (y - 132.0) / (406.0 - 132.0)
        sag = 26.0 * (1.0 - 0.5 * t)
        sw = round(2.6 - 1.2 * t, 2)
        hatch_lines.append(
            f'    <path id="hatch-p-{idx:02d}" d="M 70.0 {y:.1f} '
            f'Q 256.0 {y - sag:.1f} 442.0 {y:.1f}" '
            f'fill="none" stroke="#111111" stroke-width="{sw}" stroke-linecap="round"/>'
        )
        y += 8.5 + 7.0 * t
        idx += 1
    body = (
        f'  <defs><clipPath id="arch-clip"><path d="{arch_d}"/></clipPath></defs>\n'
        '  <g id="hatch-family-primary" clip-path="url(#arch-clip)">\n' + "\n".join(hatch_lines) + "\n  </g>\n"
        f'  <g id="contour-frame">\n'
        f'    <path id="arch-outline" d="{arch_d}" '
        'fill="none" stroke="#111111" stroke-width="3.2" stroke-linejoin="round"/>\n'
        "  </g>"
    )
    gt = {
        "archetype": "parallel_hatch_curved",
        "hatch_families": [{"id": "hatch-family-primary", "count": idx, "mean_angle_deg": 0.0}],
        "edit_groups": ["contour-frame", "hatch-family-primary"],
        "sentinel": "SYNTH_GT_PARALLEL_HATCH_V1",
    }
    return _svg_wrap(body), ["parallel_hatching", "curved_hatching"], gt


def _archetype_cross_hatch_graduated() -> tuple[str, list[str], dict[str, Any]]:
    """Two crossing curved hatch families (~65 deg crossing angle) transitioning into dense shadow."""
    fam_a: list[str] = []
    fam_b: list[str] = []
    # Family A: sweeping diagonal-right curves across central circle
    cx, cy, rad = 256.0, 256.0, 186.0
    for i in range(28):
        offset = -180.0 + i * 13.2
        sw = round(1.3 + 1.5 * (i / 27.0), 2)
        x0, y0 = cx - 210.0, cy + offset - 75.0
        x1, y1 = cx + 210.0, cy + offset + 75.0
        mx, my = cx, cy + offset - 22.0
        fam_a.append(
            f'    <path id="hatch-a-{i:02d}" d="M {x0:.1f} {y0:.1f} Q {mx:.1f} {my:.1f} {x1:.1f} {y1:.1f}" '
            f'fill="none" stroke="#111111" stroke-width="{sw}" stroke-linecap="round"/>'
        )
    # Family B: secondary crossing family covering lower-right shadow hemisphere (~65 deg crossing)
    for j in range(18):
        offset = -40.0 + j * 14.0
        sw = round(1.2 + 1.3 * (j / 17.0), 2)
        x0, y0 = cx + offset - 110.0, cy + 190.0
        x1, y1 = cx + offset + 95.0, cy - 130.0
        mx, my = cx + offset + 15.0, cy + 20.0
        fam_b.append(
            f'    <path id="hatch-b-{j:02d}" d="M {x0:.1f} {y0:.1f} Q {mx:.1f} {my:.1f} {x1:.1f} {y1:.1f}" '
            f'fill="none" stroke="#111111" stroke-width="{sw}" stroke-linecap="round"/>'
        )
    body = (
        f'  <defs><clipPath id="medallion-clip"><circle cx="{cx:.0f}" cy="{cy:.0f}" r="{rad:.0f}"/></clipPath></defs>\n'
        '  <g id="hatch-family-a" clip-path="url(#medallion-clip)">\n' + "\n".join(fam_a) + "\n  </g>\n"
        '  <g id="hatch-family-b" clip-path="url(#medallion-clip)">\n' + "\n".join(fam_b) + "\n  </g>\n"
        f'  <g id="medallion-outline"><circle id="rim" cx="{cx:.0f}" cy="{cy:.0f}" r="{rad:.0f}" '
        'fill="none" stroke="#111111" stroke-width="3.5"/></g>'
    )
    gt = {
        "archetype": "cross_hatch_graduated",
        "hatch_families": [
            {"id": "hatch-family-a", "count": len(fam_a), "mean_angle_deg": 19.6},
            {"id": "hatch-family-b", "count": len(fam_b), "mean_angle_deg": 122.7},
        ],
        "crossing_angle_deg": 76.9,
        "edit_groups": ["medallion-outline", "hatch-family-a", "hatch-family-b"],
        "sentinel": "SYNTH_GT_CROSS_HATCH_V1",
    }
    return _svg_wrap(body), ["cross_hatching", "curved_hatching", "junctions"], gt


def _archetype_stipple_patch() -> tuple[str, list[str], dict[str, Any]]:
    """Irregular dot stipple shading inside a botanical leaf contour."""
    rng = np.random.default_rng(1042)
    dots: list[str] = []
    count = 0
    for _ in range(420):
        u = float(rng.uniform(-1.0, 1.0))
        v = float(rng.uniform(-1.0, 1.0))
        # Leaf envelope: |v| <= 0.72 * (1 - u^2)
        if abs(v) > 0.68 * (1.0 - u * u):
            continue
        # Denser stippling toward the right/bottom shadow side
        keep_prob = 0.25 + 0.75 * max(0.0, (u + 1.0) * 0.5)
        if float(rng.random()) > keep_prob:
            continue
        x = 256.0 + u * 185.0
        y = 256.0 + v * 145.0
        r = round(float(rng.uniform(1.3, 2.8)), 2)
        dots.append(f'    <circle id="dot-{count:03d}" cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#111111"/>')
        count += 1
    body = (
        '  <g id="leaf-contour">\n'
        '    <path id="leaf-edge" d="M 64 256 C 140 120 372 120 448 256 C 372 392 140 392 64 256 Z" '
        'fill="none" stroke="#111111" stroke-width="3.0"/>\n'
        '    <path id="leaf-vein" d="M 76 256 Q 256 244 436 256" fill="none" stroke="#111111" stroke-width="2.2"/>\n'
        "  </g>\n"
        '  <g id="stipple-dots">\n' + "\n".join(dots) + "\n  </g>"
    )
    gt = {
        "archetype": "stipple_patch",
        "stipple_count": count,
        "edit_groups": ["leaf-contour", "stipple-dots"],
        "sentinel": "SYNTH_GT_STIPPLE_PATCH_V1",
    }
    return _svg_wrap(body), ["stipple", "contour"], gt


def _archetype_merged_black_shadow() -> tuple[str, list[str], dict[str, Any]]:
    """Hatching lines merging into a solid black shadow region (§4.2 test)."""
    lines: list[str] = []
    # 30 vertical-ish curved strokes whose width ramps up until they fuse into a solid black core on the left
    for i in range(30):
        t = i / 29.0
        x = 84.0 + i * 12.0
        sw = round(11.5 * (1.0 - t) ** 1.7 + 1.1, 2)
        lines.append(
            f'    <path id="merge-h-{i:02d}" d="M {x:.1f} 84.0 Q {x + 18.0:.1f} 256.0 {x:.1f} 428.0" '
            f'fill="none" stroke="#111111" stroke-width="{sw}" stroke-linecap="butt"/>'
        )
    body = (
        '  <g id="solid-shadow-core">\n'
        '    <path id="shadow-blob" d="M 74 84 L 166 84 Q 186 256 166 428 L 74 428 Z" fill="#111111"/>\n'
        "  </g>\n"
        '  <g id="merging-hatch">\n' + "\n".join(lines) + "\n  </g>\n"
        '  <g id="panel-border"><rect id="border" x="74" y="84" width="364" height="344" '
        'fill="none" stroke="#111111" stroke-width="3.0"/></g>'
    )
    gt = {
        "archetype": "merged_black_shadow",
        "hatch_count": len(lines),
        "has_merged_solid": True,
        "edit_groups": ["solid-shadow-core", "merging-hatch", "panel-border"],
        "sentinel": "SYNTH_GT_MERGED_SHADOW_V1",
    }
    return _svg_wrap(body), ["merged_shadow", "parallel_hatching", "silhouette"], gt


def _archetype_dense_engraving_composite() -> tuple[str, list[str], dict[str, Any]]:
    """Composite engraving miniature: silhouette + curved cross-hatch + tapered detail + stipple + removable scan blot."""
    rng = np.random.default_rng(2084)
    # 1. Architectural urn silhouette
    urn_d = (
        "M 188 106 L 324 106 L 314 134 C 352 162 376 226 354 294 "
        "C 338 340 296 362 292 392 L 336 420 L 176 420 L 220 392 "
        "C 216 362 174 340 158 294 C 136 226 160 162 198 134 Z"
    )
    # 2. Curved shading hatch inside the urn
    h_primary: list[str] = []
    for i in range(22):
        y = 148.0 + i * 11.5
        sw = round(1.4 + 0.9 * math.sin(math.pi * i / 21.0), 2)
        h_primary.append(
            f'    <path id="urn-h1-{i:02d}" d="M 148 {y:.1f} Q 256 {y + 18.0:.1f} 364 {y:.1f}" '
            f'fill="none" stroke="#111111" stroke-width="{sw}"/>'
        )
    # 3. Cross-hatch on right shadow side of the urn
    h_cross: list[str] = []
    for j in range(12):
        x = 266.0 + j * 9.0
        h_cross.append(
            f'    <path id="urn-h2-{j:02d}" d="M {x:.1f} 138 Q {x + 14.0:.1f} 256 {x - 10.0:.1f} 388" '
            'fill="none" stroke="#111111" stroke-width="1.3"/>'
        )
    # 4. Ground stipple shadow
    dots: list[str] = []
    for k in range(65):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = math.sqrt(float(rng.uniform(0.0, 1.0)))
        dx = 256.0 + math.cos(ang) * rad * 150.0
        dy = 442.0 + math.sin(ang) * rad * 22.0
        r = round(float(rng.uniform(1.2, 2.3)), 2)
        dots.append(f'    <circle id="ground-dot-{k:02d}" cx="{dx:.1f}" cy="{dy:.1f}" r="{r}" fill="#111111"/>')

    # 5. Tapered decorative rim flourish
    pts = _cubic_sample((124, 92), (200, 52), (312, 52), (388, 92), steps=32)
    widths = [1.2 + 4.2 * math.sin(math.pi * i / 32.0) for i in range(33)]
    flourish_d = _tapered_ribbon_path(pts, widths)

    body = (
        f'  <defs><clipPath id="urn-clip"><path d="{urn_d}"/></clipPath></defs>\n'
        f'  <g id="urn-flourish"><path id="top-flourish" d="{flourish_d}" fill="#111111"/></g>\n'
        '  <g id="urn-hatch-primary" clip-path="url(#urn-clip)">\n' + "\n".join(h_primary) + "\n  </g>\n"
        '  <g id="urn-hatch-cross" clip-path="url(#urn-clip)">\n' + "\n".join(h_cross) + "\n  </g>\n"
        f'  <g id="urn-outline"><path id="urn-edge" d="{urn_d}" fill="none" stroke="#111111" stroke-width="3.2"/></g>\n'
        '  <g id="ground-stipple">\n' + "\n".join(dots) + "\n  </g>\n"
        '  <g id="defect-blot"><ellipse id="ink-blot" cx="96" cy="176" rx="11" ry="8" '
        'transform="rotate(-24 96 176)" fill="#181818"/></g>'
    )
    gt = {
        "archetype": "dense_engraving_composite",
        "edit_groups": [
            "urn-flourish",
            "urn-hatch-primary",
            "urn-hatch-cross",
            "urn-outline",
            "ground-stipple",
            "defect-blot",
        ],
        "has_removable_defect": True,
        "sentinel": "SYNTH_GT_COMPOSITE_URN_V1",
    }
    return _svg_wrap(body), ["engraving", "cross_hatching", "tapered_strokes", "stipple", "silhouette"], gt


def _degrade_scan(rgb: np.ndarray, seed: int) -> np.ndarray:
    """Apply deterministic controlled historical-scan degradation (blur, ink spread, paper grain, JPEG)."""
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rgb, mode="RGB")
    # 1. Optical softness (0.75 px Gaussian blur)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.75))
    arr = np.asarray(im, dtype=np.float32)

    # 2. Slight warm yellowed paper tint + subtle low-frequency paper grain
    h, w, _ = arr.shape
    noise = rng.normal(0.0, 5.5, size=(h, w, 1)).astype(np.float32)
    tint = np.array([0.97, 0.95, 0.90], dtype=np.float32).reshape(1, 1, 3)
    arr = np.clip(arr * tint + noise, 0.0, 255.0).astype(np.uint8)

    # 3. Mild JPEG quantisation (quality 82) typical of book scans
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=82, subsampling=1)
    buf.seek(0)
    with Image.open(buf) as j_im:
        return np.asarray(j_im.convert("RGB"))


def generate_synthetic_geometry(
    out_dir: str | Path,
    *,
    size: int = 512,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically generate the 12-item `Synthetic-Geometry` suite (6 archetypes x clean/degraded).

    Writes exact ground-truth SVGs under `out_dir/ground_truth/` (evaluator-only) and input PNGs under
    `out_dir/inputs/` so agent runners can be strictly sandboxed to `inputs/`.
    """
    root = Path(out_dir)
    inputs_dir = root / "inputs"
    gt_dir = root / "ground_truth"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    archetypes = [
        ("tapered-curves", _archetype_tapered_curves),
        ("parallel-hatch-curved", _archetype_parallel_hatch_curved),
        ("cross-hatch-graduated", _archetype_cross_hatch_graduated),
        ("stipple-patch", _archetype_stipple_patch),
        ("merged-black-shadow", _archetype_merged_black_shadow),
        ("dense-engraving-composite", _archetype_dense_engraving_composite),
    ]

    prov = WORK_PROVENANCE["synthetic-geometry"]
    items: list[dict[str, Any]] = []

    for arch_idx, (slug, fn) in enumerate(archetypes):
        svg_text, techniques, gt_meta = fn()
        svg_path = gt_dir / f"{slug}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        svg_sha = sha256_bytes(svg_text.encode("utf-8"))

        clean_rgb = render_svg(svg_text, size, size, background="#ffffff")
        degraded_rgb = _degrade_scan(clean_rgb, seed=seed + arch_idx * 17)

        for variant, rgb_arr, deg_label in (
            ("clean", clean_rgb, "clean"),
            ("degraded", degraded_rgb, "moderate"),
        ):
            item_id = f"synth-{slug}-{variant}"
            png_path = inputs_dir / f"{item_id}.png"
            pil_img = Image.fromarray(rgb_arr, mode="RGB")
            pil_img.save(png_path, format="PNG", compress_level=6)
            stats = measure_image_stats(pil_img)

            item: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "item_id": item_id,
                "suite": "synthetic-geometry",
                "split": "dev" if arch_idx < 3 else "test",
                "source": {
                    "work_id": prov["work_id"],
                    "artist_id": prov["artist_id"],
                    "edition_id": prov["edition_id"],
                    "page_locator": slug,
                    "source_url": None,
                    "image_sha256": sha256_file(png_path),
                    "artwork_rights": prov["artwork_rights"],
                    "scan_rights": prov["scan_rights"],
                },
                "input": {
                    "artifact_id": f"synth:{item_id}",
                    "path": str(png_path),
                    "width_px": size,
                    "height_px": size,
                    "dpi": 300,
                    "allowed_observations": ["source_scan", "input_ink_mask", "derived_crops"],
                },
                "labels": {
                    "techniques": list(techniques),
                    "complexity": stats["complexity"],
                    "degradation": deg_label,
                    "ink_density": stats["ink_density"],
                    "mean_stroke_px": stats["mean_stroke_px"],
                    "orientation_entropy": stats["orientation_entropy"],
                    "is_crop": False,
                },
                "reference": {
                    "availability": "exact_svg",
                    "evaluator_only": True,
                    "svg_path": str(svg_path),
                    "svg_sha256": svg_sha,
                    "ground_truth": copy.deepcopy(gt_meta),
                },
                "publication": {
                    "approved": prov["publication_approved"],
                },
            }
            items.append(item)

    items.sort(key=lambda x: x["item_id"])
    return items


def write_manifest_jsonl(path: str | Path, items: list[dict[str, Any]], *, header_comment: str | None = None) -> str:
    """Write a deterministic manifest JSONL file and return its `canonical_manifest_hash`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    digest = canonical_manifest_hash(items)
    lines: list[str] = []
    if header_comment:
        lines.append(f"# {header_comment} | manifest_sha256={digest} | count={len(items)}")
    else:
        lines.append(f"# manifest_sha256={digest} | count={len(items)}")
    for item in sorted(items, key=lambda x: str(x["item_id"])):
        errs = validate_manifest_item(item)
        if errs:
            raise ValueError(f"Invalid manifest item {item.get('item_id')!r}: {errs}")
        lines.append(json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digest


def load_manifest_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load items from a manifest JSONL file (ignoring leading `#` comment lines)."""
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            items.append(json.loads(s))
    return items
