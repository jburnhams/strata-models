"""Dedicated facial age estimation (role `face-age`): benchmarks and serves open-weight chronological age models
in an isolated venv (`scripts/setup_worker_venv.sh face-age`) for visual-research F7 / D9.

Engines:
  - `insightface`: InsightFace `buffalo_l/genderage.onnx` (96x96 RGB affine crop, fast ONNX baseline).
  - `fahr`: FAHR-FaceAge (`fridolin22/FAHR-Face` `fahr_faceage.pth`, ViT-B/16 pretrained on WebFace42M,
    age-balanced 0-116, 112x112 5-point aligned RGB crop).
  - `mivolo`: MiVOLO v2 (`iitolstykh/mivolo_v2`, multi-input transformer 384x384 fp16; supports face-only
    or face + estimated upper-body crop via `use_body=True`).

params:
  path: path to an image (full photo when `box`/`kps` supplied, or an already-cropped face)
  box?: [x0, y0, x1, y1] face bounding box in upright image pixels
  kps?: [[x, y], ...] 5-point landmarks in upright image pixels (left eye, right eye, nose, left mouth, right mouth)
  tta?: int (default 1; when >1 averages across horizontal flip + crop scale jitters and reports `age_std`)
  use_body?: bool (MiVOLO v2 only; default False; when True also passes an estimated upper-body crop from `box`)
Answer: `{age: float, age_std: float, ages: [float], gender?: str, model: str, engine: str, device: str}`."""

from __future__ import annotations

import os

from protocol import ParamError, serve

M: dict[str, object] = {}

ARCFACE_DST = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


def _resolve_path(value: str | None, models_dir: str, default_rel: str) -> str:
    p = value or default_rel
    return p if os.path.isabs(p) else os.path.join(models_dir, p)


def _read_bgr(path: str):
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


def _estimate_similarity(src, dst):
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


def _crop_box(bgr, box, margin: float = 0.25):
    """Crop `box` from `bgr` with relative `margin` on each side, clamped to image bounds."""
    h, w = bgr.shape[:2]
    if box is None or len(box) < 4:
        return bgr
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    ix0 = max(0, int(round(cx - side / 2)))
    iy0 = max(0, int(round(cy - side / 2)))
    ix1 = min(w, int(round(cx + side / 2)))
    iy1 = min(h, int(round(cy + side / 2)))
    if ix1 <= ix0 or iy1 <= iy0:
        return bgr
    return bgr[iy0:iy1, ix0:ix1]


def _estimate_body_crop(bgr, box):
    """Heuristic upper-body crop around a face `box` for MiVOLO v2 when no person detector box is stored."""
    if box is None or len(box) < 4:
        return None
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    bx0 = max(0, int(round(cx - 1.8 * bw)))
    bx1 = min(w, int(round(cx + 1.8 * bw)))
    by0 = max(0, int(round(y0 - 0.5 * bh)))
    by1 = min(h, int(round(y1 + 4.5 * bh)))
    if bx1 - bx0 < bw * 1.2 or by1 - by0 < bh * 1.4:
        return None
    return bgr[by0:by1, bx0:bx1]


def _align_112(bgr, kps=None, box=None, scale_jitter: float = 1.0):
    """Align upright BGR image to 112x112 BGR via 5-point `kps`, else padded square `box`, else direct resize."""
    import cv2
    import numpy as np

    if kps is not None and len(kps) == 5:
        dst = np.asarray(ARCFACE_DST, dtype=np.float64)
        if scale_jitter != 1.0:
            center = np.array([56.0, 56.0], dtype=np.float64)
            dst = center + (dst - center) * scale_jitter
        mat = _estimate_similarity(kps, dst)
        return cv2.warpAffine(bgr, mat, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)
    crop = _crop_box(bgr, box, margin=max(0.0, 0.1 * scale_jitter))
    return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)


def _insightface_crop_96(bgr, box=None, scale: float = 1.5):
    """Exact InsightFace Attribute (genderage.onnx) 96x96 affine crop around `box`."""
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    if box is not None and len(box) >= 4:
        x0, y0, x1, y1 = [float(v) for v in box[:4]]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        s = 96.0 / (max(x1 - x0, y1 - y0, 1.0) * scale)
    else:
        cx, cy = w * 0.5, h * 0.5
        s = 96.0 / max(w, h, 1.0)
    mat = np.array([[s, 0.0, 48.0 - cx * s], [0.0, s, 48.0 - cy * s]], dtype=np.float32)
    return cv2.warpAffine(bgr, mat, (96, 96), borderValue=0.0)


def _build_fahr_model():
    from torch import nn
    from transformers.modeling_outputs import BaseModelOutput
    from transformers.models.vit.configuration_vit import ViTConfig
    from transformers.models.vit.modeling_vit import ViTModel, ViTPreTrainedModel

    class _AgeRegressionOutput(BaseModelOutput):
        def __init__(self, last_hidden_state, age_output, hidden_states=None, attentions=None):
            super().__init__(last_hidden_state=last_hidden_state, hidden_states=hidden_states, attentions=attentions)
            self.age_output = age_output

    class _ViTForAgeRegression(ViTPreTrainedModel):
        def __init__(self, config: ViTConfig) -> None:
            super().__init__(config)
            self.vit = ViTModel(config, add_pooling_layer=False)
            self.age_head = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, pixel_values=None):
            outputs = self.vit(pixel_values, return_dict=True)
            seq = outputs[0]
            age_output = self.age_head(seq[:, 0, :]).squeeze(-1)
            return _AgeRegressionOutput(last_hidden_state=seq, age_output=age_output)

    return _ViTForAgeRegression(ViTConfig(image_size=112))


def _tta_specs(tta: int) -> list[tuple[bool, float]]:
    """Deterministic `(hflip, scale_factor)` augmentations for F7 test-time augmentation spread."""
    base = [
        (False, 1.0),
        (True, 1.0),
        (False, 0.92),
        (False, 1.08),
        (True, 0.95),
    ]
    n = max(1, min(len(base), int(tta)))
    return base[:n]


def load(model: dict, models_dir: str) -> None:
    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    engine = str(opts.get("engine") or model.get("engine") or "mivolo")
    M.clear()
    M["engine"] = engine
    M["model_key"] = str(model.get("key") or engine)

    if engine == "insightface":
        import onnxruntime as ort

        weights = _resolve_path(
            opts.get("weights") or model.get("weights"),
            models_dir,
            "insightface/models/buffalo_l/genderage.onnx",
        )
        if not os.path.isfile(weights):
            raise RuntimeError(f"insightface genderage.onnx not found at {weights}")
        sess = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        M["sess"] = sess
        M["input_name"] = sess.get_inputs()[0].name
        M["device"] = "cpu"
        return

    if engine == "fahr":
        import torch

        weights = _resolve_path(
            opts.get("weights") or model.get("weights"),
            models_dir,
            "face-age/fahr_faceage.pth",
        )
        if not os.path.isfile(weights):
            raise RuntimeError(
                f"FAHR-FaceAge checkpoint not found at {weights}; run scripts/setup_worker_venv.sh face-age"
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = _build_fahr_model()
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        net.load_state_dict(state, strict=True)
        net.to(device).eval()
        M["net"] = net
        M["device"] = device
        return

    if engine == "mivolo":
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

        repo = str(opts.get("repo") or model.get("repo") or "iitolstykh/mivolo_v2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        os.environ.setdefault("HF_HOME", os.path.join(models_dir, "hf"))
        cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
        net = AutoModelForImageClassification.from_pretrained(repo, trust_remote_code=True, torch_dtype=dtype)
        proc = AutoImageProcessor.from_pretrained(repo, trust_remote_code=True)
        net.to(device).eval()
        M["cfg"] = cfg
        M["net"] = net
        M["proc"] = proc
        M["device"] = device
        return

    raise RuntimeError(f"unknown face-age engine: {engine!r}")


def _run_insightface(bgr, box, tta: int) -> tuple[list[float], str | None]:
    import cv2
    import numpy as np

    sess = M["sess"]
    inp_name = M["input_name"]
    ages: list[float] = []
    gender: str | None = None
    for hflip, scale in _tta_specs(tta):
        crop = _insightface_crop_96(bgr, box, scale=1.5 * scale)
        if hflip:
            crop = cv2.flip(crop, 1)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        out = sess.run(None, {inp_name: blob})[0][0]
        ages.append(float(out[2]) * 100.0)
        if gender is None:
            gender = "male" if int(np.argmax(out[:2])) == 1 else "female"
    return ages, gender


def _run_fahr(bgr, kps, box, tta: int) -> tuple[list[float], str | None]:
    import cv2
    import numpy as np
    import torch

    net = M["net"]
    device = str(M["device"])
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    batch = []
    for hflip, scale in _tta_specs(tta):
        aligned = _align_112(bgr, kps=kps, box=box, scale_jitter=scale)
        if hflip:
            aligned = cv2.flip(aligned, 1)
        rgb = aligned[:, :, ::-1].copy()
        batch.append(rgb)
    arr = np.stack(batch, axis=0).astype(np.float32) / 255.0
    pixels = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))).to(device)
    pixels = (pixels - mean) / std
    with torch.inference_mode():
        pred = net(pixels).age_output.detach().float().cpu().reshape(-1).tolist()
    return [float(x) for x in pred], None


def _run_mivolo(bgr, box, tta: int, use_body: bool) -> tuple[list[float], str | None]:
    import cv2
    import torch

    net = M["net"]
    proc = M["proc"]
    cfg = M["cfg"]
    device = str(M["device"])
    faces_crops = []
    bodies_crops = []
    body_base = _estimate_body_crop(bgr, box) if use_body else None
    for hflip, scale in _tta_specs(tta):
        margin = max(0.05, 0.25 * scale)
        fc = _crop_box(bgr, box, margin=margin)
        bc = body_base
        if hflip:
            fc = cv2.flip(fc, 1)
            if bc is not None:
                bc = cv2.flip(bc, 1)
        faces_crops.append(fc)
        bodies_crops.append(bc)
    faces_input = proc(images=faces_crops)["pixel_values"].to(dtype=net.dtype, device=device)
    body_input = proc(images=bodies_crops)["pixel_values"].to(dtype=net.dtype, device=device)
    with torch.inference_mode():
        out = net(faces_input=faces_input, body_input=body_input)
    ages = [float(x) for x in out.age_output.detach().float().cpu().reshape(-1).tolist()]
    id2label = getattr(cfg, "gender_id2label", None) or {0: "male", 1: "female"}
    g_idx = int(out.gender_class_idx[0].item())
    gender = str(id2label.get(g_idx, id2label.get(str(g_idx), ""))) or None
    return ages, gender


def _score_one(bgr, box, kps, tta: int, use_body: bool) -> dict[str, object]:
    import numpy as np

    engine = str(M["engine"])
    if engine == "insightface":
        ages, gender = _run_insightface(bgr, box, tta)
    elif engine == "fahr":
        ages, gender = _run_fahr(bgr, kps, box, tta)
    elif engine == "mivolo":
        ages, gender = _run_mivolo(bgr, box, tta, use_body)
    else:
        raise RuntimeError(f"unknown engine: {engine!r}")

    age = float(np.mean(ages))
    age_std = float(np.std(ages)) if len(ages) > 1 else 0.0
    out: dict[str, object] = {
        "age": round(age, 3),
        "age_std": round(age_std, 3),
        "ages": [round(a, 3) for a in ages],
    }
    if gender is not None:
        out["gender"] = gender
    return out


def run(params: dict) -> dict:
    engine = str(M["engine"])
    default_tta = int(params.get("tta") or 1)
    default_body = bool(params.get("use_body", False))

    items = params.get("items")
    if items is not None:
        if not isinstance(items, list) or len(items) > 500:
            raise ParamError("items must be a list of at most 500 entries")
        cache: dict[str, object] = {}
        results = []
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("path"), str) or not it["path"]:
                raise ParamError("each item requires a non-empty path")
            p = it["path"]
            if p not in cache:
                cache[p] = _read_bgr(p)
            results.append(
                _score_one(
                    cache[p],
                    it.get("box"),
                    it.get("kps"),
                    int(it.get("tta") or default_tta),
                    bool(it.get("use_body", default_body)),
                )
            )
        return {
            "items": results,
            "model": str(M["model_key"]),
            "engine": engine,
            "device": str(M["device"]),
        }

    path = params.get("path")
    if not isinstance(path, str) or not path:
        raise ParamError("path is required")
    bgr = _read_bgr(path)
    out = _score_one(bgr, params.get("box"), params.get("kps"), default_tta, default_body)
    out.update({"model": str(M["model_key"]), "engine": engine, "device": str(M["device"])})
    return out


if __name__ == "__main__":
    serve(load, run)
