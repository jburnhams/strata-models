"""Standalone single-image AI upscaler worker (`role = "upscale"`, runtime `venv-worker`, venv `video`).

Runs any Spandrel super-resolution model (e.g. `4xNomosWebPhoto_RealPLKSR.pth`) in overlapping tiles on CUDA (or CPU
fallback), respecting `model.supports_half` so architectures like PLKSR run in fp32 without dtype errors.

params:
  image    path to the input image (required)
  out      optional output PNG path (defaults to a temp file in the system temp dir)
  width    optional final target width (when both `width` and `height` are given, resizes cleanly with AREA/LANCZOS4)
  height   optional final target height
  tile     optional tile size in pixels (default from model options, else 512)
  pad      optional tile overlap padding in pixels (default from model options, else 32)
Answer: `{path, width, height, scale, seconds, model}`."""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from typing import Any

from protocol import ParamError, serve

M: dict[str, Any] = {}


def load(model: dict[str, Any], models_dir: str) -> dict[str, Any]:
    import torch
    from spandrel import ModelLoader

    opts = model.get("options") or {}
    fname = opts.get("file") or model.get("name")
    if not fname:
        raise RuntimeError(f"model {model.get('key')!r} names no spandrel weights file")
    weights = fname if os.path.isabs(str(fname)) else os.path.join(models_dir, "spandrel", str(fname))
    if not os.path.isfile(weights):
        raise RuntimeError(f"spandrel weights not found: {weights}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    desc = ModelLoader().load_from_file(weights).eval().to(device)
    use_half = device == "cuda" and bool(opts.get("half", True)) and bool(getattr(desc, "supports_half", False))
    if use_half:
        desc = desc.half()

    M.clear()
    M.update(
        key=model.get("key") or str(fname),
        desc=desc,
        scale=int(getattr(desc, "scale", 4)),
        device=device,
        use_half=use_half,
        tile=int(opts.get("tile", 512)),
        pad=int(opts.get("pad", 32)),
    )
    return {"model": M["key"], "scale": M["scale"], "device": device, "half": use_half}


def _upscale_rgb(rgb: Any, *, tile: int, pad: int) -> Any:
    import numpy as np
    import torch

    desc = M["desc"]
    scale = int(M["scale"])
    device = str(M["device"])
    use_half = bool(M["use_half"])

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - pad), max(0, x - pad)
                y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
                patch = rgb[y0:y1, x0:x1]
                t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                if use_half:
                    t = t.half()
                pred = desc(t).squeeze(0).permute(1, 2, 0).float().clamp(0.0, 1.0).cpu().numpy()
                ty0, tx0 = (y - y0) * scale, (x - x0) * scale
                rh, rw = min(tile, h - y), min(tile, w - x)
                out[y * scale : (y + rh) * scale, x * scale : (x + rw) * scale] = pred[
                    ty0 : ty0 + rh * scale, tx0 : tx0 + rw * scale
                ]
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _parse_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ParamError(f"{name} must be an integer, not bool")
    try:
        return int(val)
    except (TypeError, ValueError) as e:
        raise ParamError(f"{name} must be an integer: {e}") from None


def run(params: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageOps

    t0 = time.monotonic()
    src = params.get("image") or params.get("path")
    if not isinstance(src, str) or not os.path.isfile(src):
        raise ParamError(f"no such image: {src!r}")

    tile = max(64, _parse_int(params["tile"], "tile") if "tile" in params else int(M["tile"]))
    pad = max(0, _parse_int(params["pad"], "pad") if "pad" in params else int(M["pad"]))
    want_w = params.get("width")
    want_h = params.get("height")
    if (want_w is None) != (want_h is None):
        raise ParamError("give both width and height, or neither")

    tw = th = None
    if want_w is not None and want_h is not None:
        tw, th = _parse_int(want_w, "width"), _parse_int(want_h, "height")
        if tw <= 0 or th <= 0:
            raise ParamError(f"width and height must be positive, got {tw}x{th}")

    with Image.open(src) as im:
        rgb_im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(rgb_im, dtype=np.float32) / 255.0

    up_u8 = _upscale_rgb(rgb, tile=tile, pad=pad)
    out_im = Image.fromarray(up_u8, mode="RGB")

    if tw is not None and th is not None and out_im.size != (tw, th):
        out_im = out_im.resize((tw, th), Image.Resampling.LANCZOS)

    out_path = params.get("out")
    out_dir = params.get("out_dir")
    if isinstance(out_path, str) and out_path.strip():
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        dst = out_path
    elif isinstance(out_dir, str) and out_dir.strip():
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, f"upscale-{uuid.uuid4().hex[:12]}.png")
    else:
        fd, dst = tempfile.mkstemp(prefix="stratamodels-upscale-", suffix=".png")
        os.close(fd)

    out_im.save(dst, format="PNG")
    return {
        "path": dst,
        "width": out_im.width,
        "height": out_im.height,
        "scale": int(M["scale"]),
        "seconds": round(time.monotonic() - t0, 3),
        "model": str(M["key"]),
    }


if __name__ == "__main__":
    serve(load, run)
