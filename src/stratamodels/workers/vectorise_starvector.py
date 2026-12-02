"""Direct image-to-SVG vectorisation by StarVector-1B (starvector/starvector-1b-im2svg, Apache-2.0), role `vectorise`,
run as a venv-worker (stratamodels/runtimes/worker.py) in its own venv (`scripts/setup_worker_venv.sh starvector`).

Returns the exact `vectorise` role answer shape as runtimes/vectorise.py:
  {out, path, svg? (when <= 32 KB), width, height, bytes, paths, nodes, engine, seconds}
so evals/specs/vectorise-plates.toml, POST /api/run/vectorise, and POST /mcp treat StarVector-1B identically to
potrace, vtracer, and LLM vectorisers.

Options (models.toml):
  model_id    Hugging Face repo id (default "starvector/starvector-1b-im2svg")
  max_length  default max generated tokens (default 4000)
  device      "cuda" (default when available) or "cpu"

Params:
  image (or path): raster image file path (required)
  out: optional .svg output path in an existing folder (default: <out_dir>/<sha256>.svg)
  max_length (or max_tokens): override generation token limit (default from model options)
  background: "white" to prepend a white background <rect>, or omit/none
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import time
from typing import Any

from PIL import Image, ImageOps
from protocol import ParamError, serve

M: dict[str, Any] = {}

INLINE = 32 * 1024
LONG_SIDE = 2400
ALLOWED_PARAMS = {"image", "path", "out", "out_dir", "max_length", "max_tokens", "background", "context"}
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.S | re.I)
SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.S | re.I)


def extract_svg(raw: str) -> str:
    """Extract a complete <svg>...</svg> document from model output, salvaging cleanly truncated output if possible."""
    text = (raw or "").strip()
    if re.search(r"<image\b[^>]*data:image/", text, re.S | re.I):
        raise RuntimeError("StarVector emitted an embedded base64 raster <image> instead of vector paths")
    m = SVG_RE.search(text)
    if m:
        return m.group(0).strip()
    open_m = SVG_OPEN_RE.search(text)
    if not open_m:
        raise RuntimeError("StarVector output contained no <svg> element")
    body = text[open_m.start() :]
    # Drop an incomplete trailing tag if generation hit max_length mid-tag.
    last_gt = body.rfind(">")
    if last_gt != -1:
        body = body[: last_gt + 1]
    if not body.rstrip().lower().endswith("</svg>"):
        body = body.rstrip() + "\n</svg>"
    return body


def svg_stats(svg: str) -> dict[str, int]:
    """Match runtimes/vectorise.py stats(svg): bytes, paths, nodes."""
    shapes = len(re.findall(r"<(path|polygon|polyline|rect|circle|ellipse|line)\b", svg))
    nodes = len(re.findall(r"[MLCQSTAHVZmlcqstahvz]", " ".join(re.findall(r'\sd="([^"]*)"', svg))))
    return dict(bytes=len(svg.encode("utf-8")), paths=shapes, nodes=nodes)


def load_rgb_image(path: str) -> Image.Image:
    """Open an image, apply EXIF orientation, composite any alpha channel onto white, and clamp long side."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            pil_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            pil_rgb = im.convert("RGB")
        if max(pil_rgb.size) > LONG_SIDE:
            pil_rgb.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
        return pil_rgb.copy()


def with_background(svg: str) -> str:
    return re.sub(r"(<svg\b[^>]*>)", r'\1<rect width="100%" height="100%" fill="#ffffff"/>', svg, count=1)


def render_preview(svg: str, width: int, height: int, background: str = "#ffffff") -> Image.Image:
    import resvg_py  # pyright: ignore[reportMissingImports]

    try:
        png = resvg_py.svg_to_bytes(svg_string=svg, width=width, height=height, background=background)
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError(f"the SVG does not draw: {exc}") from exc
    with Image.open(io.BytesIO(bytes(png))) as im:
        out = im.convert("RGB")
        if out.size != (width, height):
            out = out.resize((width, height), Image.Resampling.LANCZOS)
        return out.copy()


def hf_token(environ: Any = None, home: str | None = None) -> str | None:
    """HF_TOKEN, else the token `hf auth login` saved (venv-worker moves HF_HOME to <models>/hf, hiding ~/.cache/huggingface)."""
    env = os.environ if environ is None else environ
    if env.get("HF_TOKEN"):
        return str(env["HF_TOKEN"]).strip() or None
    user_home = os.path.expanduser("~") if home is None else home
    for path in (
        env.get("HF_TOKEN_PATH"),
        os.path.join(env.get("HF_HOME") or "", "token") if env.get("HF_HOME") else None,
        os.path.join(user_home, ".cache", "huggingface", "token"),
    ):
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                tok = f.read().strip()
                if tok:
                    return tok
    return None


def load(model: dict[str, Any], models_dir: str) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    opts = model.get("options") or {}
    model_id = str(opts.get("model_id") or model.get("name") or "starvector/starvector-1b-im2svg")
    use_cuda = torch.cuda.is_available() and opts.get("device") != "cpu"
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32

    try:
        sv = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        )
    except OSError as exc:
        msg = str(exc)
        if "gated" in msg.lower() or "401" in msg or "403" in msg:
            raise RuntimeError(
                f"could not load {model_id}: StarVector-1B fetches the tokenizer from gated repo "
                "https://huggingface.co/bigcode/starcoderbase-1b; accept its terms on Hugging Face "
                "and run `hf auth login` (or set HF_TOKEN)"
            ) from exc
        raise
    # StarVectorForCausalLM wraps GPTBigCodeForCausalLM at sv.model.svg_transformer.transformer; transformers'
    # outer from_pretrained leaves lm_head.weight untied/random unless tie_weights() is called explicitly.
    inner = getattr(getattr(getattr(sv, "model", None), "svg_transformer", None), "transformer", None)
    if inner is not None and hasattr(inner, "tie_weights"):
        inner.tie_weights()
    sv = sv.to(device).eval()

    M["key"] = model.get("key") or "vectorise-starvector-1b"
    M["model_id"] = model_id
    M["engine"] = "starvector-1b"
    M["device"] = device
    M["dtype"] = dtype
    M["max_length"] = int(opts.get("max_length") or 4000)
    M["model"] = sv
    M["models_dir"] = models_dir
    return dict(device=device, engine=M["engine"], model_id=model_id)


def run(params: dict[str, Any]) -> dict[str, Any]:
    import torch

    unknown = set(params) - ALLOWED_PARAMS
    if unknown:
        raise ParamError(f"unknown params {sorted(unknown)}")
    path = params.get("image") or params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such image: {path!r}")

    dest = params.get("out")
    if dest is not None and (
        not isinstance(dest, str)
        or not dest.endswith(".svg")
        or not os.path.isdir(os.path.dirname(os.path.abspath(dest)))
    ):
        raise ParamError("out is an .svg path in an existing folder")

    max_len_raw = params.get("max_length", params.get("max_tokens", M.get("max_length", 4000)))
    try:
        max_length = int(max_len_raw)
    except (TypeError, ValueError) as exc:
        raise ParamError(f"max_length must be an integer, not {max_len_raw!r}") from exc
    if max_length <= 0:
        raise ParamError("max_length must be positive")

    t0 = time.monotonic()
    pil_copy = load_rgb_image(path)
    width, height = pil_copy.size

    sv = M["model"]
    device = M["device"]
    with torch.inference_mode():
        proc = sv.process_images([pil_copy])[0]
        if hasattr(proc, "to"):
            proc = proc.to(device=device, dtype=M.get("dtype"))
        raw_out = sv.generate_im2svg({"image": proc}, max_length=max_length)

    raw_svg = raw_out[0] if isinstance(raw_out, (list, tuple)) else str(raw_out)
    svg = extract_svg(raw_svg)
    if params.get("background") == "white":
        svg = with_background(svg)

    if not dest:
        out_dir = params.get("out_dir")
        if not isinstance(out_dir, str) or not out_dir:
            out_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "strata-models", "vectorise")
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, hashlib.sha256(svg.encode("utf-8")).hexdigest()[:20] + ".svg")

    with open(dest, "w", encoding="utf-8", newline="") as f:
        f.write(svg)

    preview = dest[:-4] + ".png"
    render_preview(svg, width, height).save(preview, optimize=False, compress_level=3)

    out: dict[str, Any] = dict(
        svg_stats(svg),
        width=width,
        height=height,
        engine=M["engine"],
        seconds=round(time.monotonic() - t0, 3),
        out=dest,
        path=preview,
    )
    if len(svg) <= INLINE:
        out["svg"] = svg
    return out


if __name__ == "__main__":
    serve(load, run)
