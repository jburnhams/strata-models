"""Direct image-to-SVG by Unlimited-SVG (baidu/Unlimited-SVG, MIT; DeepSeek-OCR's encoder with a 0.5B-active mixture-of-experts decoder, built for long
SVGs), role `vectorise`, run as a venv-worker in its own venv (`scripts/setup_worker_venv.sh unlimitedsvg`: its remote code wants transformers 4.46.3).

Answer shape = vectorise_starvector.py's (the `vectorise` role): {out, path, svg? (when <= 32 KB), width, height, bytes, paths, nodes, engine, seconds}.

Options (models.toml):
  model_id     Hugging Face repo (default "baidu/Unlimited-SVG")
  max_tokens   most tokens generated (default 12000; the authors use 30000)
  attn         attention implementation (default "eager"; its remote code refuses sdpa)
  side         size of the square view the picture is padded into (default 2048, the authors'; smaller needs less memory)
Params: image (or path); out; max_tokens; background ("white"); temperature (default greedy; 0.5-0.8 for natural scenes, as the authors say)
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from protocol import ParamError, serve
from vectorise_starvector import INLINE, hf_token, render_preview, svg_stats, with_background

M: dict[str, Any] = {}
ALLOWED = {"image", "path", "out", "out_dir", "max_tokens", "max_length", "background", "temperature", "context"}
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.S | re.I)
SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.S | re.I)
SIDE = 2048  # the authors' view; `side` option lowers it for a card with less memory


def flatten_alpha(image: Any) -> Any:
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def extract_svg(raw: str) -> str:
    text = (raw or "").strip()
    if re.search(r"<image\b[^>]*data:image/", text, re.S | re.I):
        raise RuntimeError("Unlimited-SVG emitted an embedded raster <image> instead of vector shapes")
    m = SVG_RE.search(text)
    if m:
        return m.group(0).strip()
    o = SVG_OPEN_RE.search(text)
    if not o:
        raise RuntimeError("Unlimited-SVG output contained no <svg> element")
    body = text[o.start() :]
    cut = body.rfind(">")
    if cut != -1:
        body = body[: cut + 1]
    return body.rstrip() + "\n</svg>"


def load(model: dict[str, Any], models_dir: str) -> dict[str, Any]:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    opts = model.get("options") or {}
    model_id = str(opts.get("model_id") or "baidu/Unlimited-SVG")
    path = snapshot_download(model_id)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    options: dict[str, Any] = {"low_cpu_mem_usage": True}
    weights = list(Path(path).glob("model*.safetensors"))
    if len(weights) == 1:  # a single shard without metadata: the authors load its state dict themselves
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            meta = shard.metadata()
        if meta is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    net = (
        AutoModel.from_pretrained(
            path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=str(opts.get("attn") or "eager"),
            **options,
        )
        .eval()
        .cuda()
    )
    M.update(
        side=int(opts.get("side") or SIDE),
        model=net,
        tok=tok,
        generate=net.generate,
        max_tokens=int(opts.get("max_tokens") or 12000),
        model_id=model_id,
    )
    return dict(engine="unlimited-svg", model_id=model_id)


def run(params: dict[str, Any]) -> dict[str, Any]:
    import torch
    from PIL import Image, ImageOps

    unknown = set(params) - ALLOWED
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
    raw_len = params.get("max_tokens", params.get("max_length", M["max_tokens"]))
    try:
        max_tokens = int(raw_len)
        temperature = float(params.get("temperature", 0))
    except (TypeError, ValueError) as exc:
        raise ParamError(f"max_tokens and temperature must be numbers: {exc}") from exc
    if max_tokens <= 0:
        raise ParamError("max_tokens must be positive")

    net, tok, original = M["model"], M["tok"], M["generate"]

    def generate(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("temperature", None)
        kwargs.update(max_new_tokens=max_tokens, no_repeat_ngram_size=0, repetition_penalty=1)
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)
        return original(*args, **kwargs)

    net.generate = generate
    t0 = time.monotonic()
    with Image.open(path) as im:
        src = flatten_alpha(ImageOps.exif_transpose(im))
        width, height = src.size
        side = M["side"]
        padded = ImageOps.pad(src, (side, side), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "input.png"
        padded.save(prepared)
        with torch.inference_mode():
            raw = net.infer(
                tok,
                prompt="<image> SVG:",
                image_file=str(prepared),
                output_path=directory,
                base_size=side,
                image_size=side,
                crop_mode=False,
                eval_mode=True,
            )
    svg = extract_svg(raw if isinstance(raw, str) else str(raw))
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
        engine="unlimited-svg",
        seconds=round(time.monotonic() - t0, 3),
        out=dest,
        path=preview,
    )
    if len(svg) <= INLINE:
        out["svg"] = svg
    return out


if __name__ == "__main__":
    serve(load, run)
