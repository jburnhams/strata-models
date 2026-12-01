"""Untouched judge face embeddings (role `face-judge`): AdaFace IR-101 trained on WebFace12M (MIT code,
mk-minchul/AdaFace), run as a venv-worker (`scripts/setup_worker_venv.sh face-judge`).

Why a second recogniser (visual-research D4, D17, D23):
  - `buffalo_l` (ArcFace) selects, retrieves and conditions; `face-judge` (AdaFace) never steers selection or
    generation and acts as the untouched evaluation judge and tie-breaker.
  - AdaFace also returns each face's pre-normalisation feature `norm`, which is the published per-face quality proxy Q
    for reference selection (C4 / D17).

Alignment & preprocessing (AdaFace convention, distinct from InsightFace RGB):
  - Pictures are opened EXIF-upright, converted RGB -> BGR, and warped to 112x112 via a 5-point similarity transform
    (`kps`) to the standard ArcFace template (falling back to a padded square `box` crop, or a direct 112x112 resize
    when neither `kps` nor `box` is supplied for an already-aligned crop).
  - BGR pixels are normalised `((bgr / 255.0) - 0.5) / 0.5` in NCHW float32.

params:
  items: list of `{path, kps?, box?}` (at most MAX_ITEMS per job; each distinct `path` is decoded once)
Answer: `{dim, items: [{embedding: [float], norm: float}, ...], model, device}`."""

import os
import sys

from protocol import ParamError, serve

SIZE = 112
BATCH = 32
MAX_ITEMS = 2000
M = {}

# Standard 112x112 5-point reference landmarks (left eye, right eye, nose, left mouth, right mouth).
ARCFACE_DST = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


def estimate_similarity(src, dst):
    """2x3 Umeyama similarity transform (scale + rotation + translation, no reflection) mapping `src` (N, 2) -> `dst`."""
    import numpy as np

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError("need at least 2 matching 2D points")
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    var = float(np.sum(src_demean**2) / src.shape[0])
    if var < 1e-12:
        raise ValueError("degenerate landmarks")
    cov = (dst_demean.T @ src_demean) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / var)
    t = dst_mean - scale * (rot @ src_mean)
    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = t.astype(np.float32)
    return mat


def align_face(bgr, kps=None, box=None):
    """Align one upright BGR image to 112x112 BGR using 5-point `kps`, else padded square `box`, else direct resize."""
    import cv2

    if kps is not None and len(kps) == 5:
        mat = estimate_similarity(kps, ARCFACE_DST)
        return cv2.warpAffine(bgr, mat, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
    if box is not None and len(box) >= 4:
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in box[:4]]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0, 1.0) * 1.2
        ix0, iy0 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
        ix1, iy1 = min(w, int(round(cx + side / 2))), min(h, int(round(cy + side / 2)))
        if ix1 > ix0 and iy1 > iy0:
            bgr = bgr[iy0:iy1, ix0:ix1]
    return cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def to_tensor(crops):
    """Stack aligned 112x112 BGR uint8 crops into a contiguous float32 NCHW array normalised `((x / 255) - 0.5) / 0.5`."""
    import numpy as np

    arr = np.stack(crops, axis=0).astype(np.float32)
    arr = ((arr / 255.0) - 0.5) / 0.5
    return np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))


def read_bgr(path):
    """Read an image EXIF-upright as an HxWx3 uint8 BGR numpy array (uses strata_python.images when available for
    HEIC/AVIF/JXL/RAW, else Pillow)."""
    import numpy as np
    from PIL import Image, ImageOps

    try:
        try:
            from strata_python import images as _sp_images  # type: ignore[import-not-found]

            rgb = _sp_images.open_upright(path).convert("RGB")
        except ImportError:
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    except (OSError, ValueError) as e:
        raise ParamError(f"could not read image {path!r}: {e}") from None
    return arr[:, :, ::-1].copy()


def _resolve_path(value, models_dir, default_rel):
    p = value or default_rel
    return p if os.path.isabs(p) else os.path.join(models_dir, p)


def load(model, models_dir):
    import torch

    opts = model.get("options") or {}
    arch = str(opts.get("arch") or "ir_101")
    repo = _resolve_path(opts.get("repo"), models_dir, os.path.join("src", "adaface"))
    ckpt_path = _resolve_path(
        opts.get("checkpoint"), models_dir, os.path.join("adaface", "adaface_ir101_webface12m.ckpt")
    )
    if not os.path.isdir(repo):
        raise RuntimeError(f"AdaFace repo not found at {repo} (run scripts/setup_worker_venv.sh face-judge)")
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"AdaFace checkpoint not found at {ckpt_path} (run scripts/setup_worker_venv.sh face-judge)")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import net  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net_model = net.build_model(arch)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    cleaned = {
        k[6:] if k.startswith("model.") else k: v
        for k, v in state.items()
        if k.startswith("model.") or "state_dict" not in raw
    }
    net_model.load_state_dict(cleaned, strict=True)
    net_model.eval().to(device)
    M["model"] = net_model
    M["device"] = device
    M["name"] = model.get("key") or model.get("name") or arch
    return dict(device=device, arch=arch)


def embed_batch(crops):
    """Run AdaFace on a list of 112x112 BGR crops; returns `[(unit_embedding, norm), ...]`."""
    import numpy as np
    import torch

    x = torch.from_numpy(to_tensor(crops)).to(M["device"])
    with torch.no_grad():
        feat, norm = M["model"](x)
    feat_np = feat.float().cpu().numpy()
    norm_np = norm.float().cpu().numpy().reshape(-1)
    # Re-normalise defensively so returned vectors are guaranteed unit length.
    denom = np.maximum(np.linalg.norm(feat_np, axis=1, keepdims=True), 1e-9)
    feat_np = feat_np / denom
    return [(feat_np[i].tolist(), float(norm_np[i])) for i in range(len(crops))]


def _items(params):
    unknown = set(params) - {"items", "path", "kps", "box", "out_dir"}
    if unknown:
        raise ParamError(f"unknown params {sorted(unknown)}")
    if "items" in params:
        items = params.get("items")
    elif isinstance(params.get("path"), str):
        # Single-path form sent by evals/core.py::score_params when `face-judge` is the [score] role.
        it = dict(path=params["path"])
        if params.get("kps") is not None:
            it["kps"] = params["kps"]
        if params.get("box") is not None:
            it["box"] = params["box"]
        items = [it]
    else:
        items = None
    if not isinstance(items, list) or not items:
        raise ParamError("items is a non-empty list of {path, kps?, box?} (or a single path)")
    if len(items) > MAX_ITEMS:
        raise ParamError(f"{len(items)} items; at most {MAX_ITEMS} in one job")
    out = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("path"), str) or not os.path.isfile(it["path"]):
            raise ParamError(f"item {i}: no such image file: {it.get('path') if isinstance(it, dict) else it!r}")
        kps = it.get("kps")
        if kps is not None and (not isinstance(kps, list) or len(kps) not in (0, 5)):
            raise ParamError(f"item {i}: kps must be 5 [x, y] points")
        box = it.get("box")
        if box is not None and (not isinstance(box, list) or len(box) != 4):
            raise ParamError(f"item {i}: box must be [x0, y0, x1, y1]")
        out.append((it["path"], kps if kps else None, box))
    return out


def run(params):
    items = _items(params)
    by_path = {}
    for idx, (path, kps, box) in enumerate(items):
        by_path.setdefault(path, []).append((idx, kps, box))
    crops = [None] * len(items)
    for path, group in by_path.items():
        bgr = read_bgr(path)
        for idx, kps, box in group:
            crops[idx] = align_face(bgr, kps=kps, box=box)
        del bgr
    results = []
    for start in range(0, len(crops), BATCH):
        for emb, norm in embed_batch(crops[start : start + BATCH]):
            results.append(dict(embedding=emb, norm=norm))
    dim = len(results[0]["embedding"]) if results else 0
    return dict(dim=dim, items=results, model=M.get("name"), device=M.get("device"))


if __name__ == "__main__":
    serve(load, run)
