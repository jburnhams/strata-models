"""Text- or image-to-SVG by OmniSVG 1.1 (OmniSVG/OmniSVG1.1_4B, Apache-2.0; a Qwen2.5-VL decoder that writes SVG as coordinate and colour tokens),
role `svg-draw`, run as a venv-worker (stratamodels/runtimes/worker.py) in its own venv (`scripts/setup_worker_venv.sh svgvlm`, which also checks out
the authors' code at a fixed commit: `inference.py`, `decoder.py`, `tokenizer.py` are imported from there, so the tokens are decoded as they trained).

Answer shape = the `svg-draw` role of runtimes/svgdraw.py: {svg, valid, complete, problems, width, height, bytes, shapes, seconds, model, ...}.

Options (models.toml):
  model_size   "4B" (default) or "8B" (the 8B does not fit 12 GB in bf16)
  candidates   valid candidates to draw before the best is kept (default 2)
  max_length   most SVG tokens (default 1536, at most 2048)

Params (text drawing; or `image` for image-to-SVG):
  prompt | description   what to draw
  image                  a raster file path instead of a description
  width, height          size of the SVG the answer states (default 448; the model draws in its own 200-unit box, scaled by a viewBox)
  subtype                "icon" or "illustration" (default: guessed from the words, as the authors do)
  temperature, top_p, top_k, repetition_penalty, max_length, candidates, seed
  out                    optional .svg path in an existing folder
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from typing import Any

from protocol import ParamError, serve

M: dict[str, Any] = {}

ALLOWED = {
    "prompt",
    "description",
    "image",
    "width",
    "height",
    "subtype",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_length",
    "candidates",
    "seed",
    "out",
    "out_dir",
    "max_tokens",
    "palette",
    "idle_timeout",
}
SHAPES = re.compile(r"<(path|rect|circle|ellipse|polygon|polyline|line)\b")


def _number(params: dict[str, Any], key: str, default: float, kind: type = float) -> Any:
    raw = params.get(key, default)
    try:
        return kind(raw)
    except (TypeError, ValueError) as exc:
        raise ParamError(f"{key} must be a number, not {raw!r}") from exc


def _load_on_cpu_first(inference: Any) -> None:
    """The authors' SketchDecoder loads the Qwen model straight onto the GPU and then grows its token table to 197k entries there, which needs
    ~1 GB more than a 12 GB card has free. Same model, same weights: do the load and the resize in system memory, then move it across."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    real = Qwen2_5_VLForConditionalGeneration.from_pretrained.__func__  # type: ignore[attr-defined]

    def cpu_first(cls: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("device_map", None)
        return real(cls, *args, **kwargs)

    Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(cpu_first)  # type: ignore[method-assign,assignment]
    original = inference.SketchDecoder.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self.transformer = self.transformer.to("cuda")

    inference.SketchDecoder.__init__ = init


def load(model: dict[str, Any], models_dir: str) -> dict[str, Any]:
    opts = model.get("options") or {}
    size = str(opts.get("model_size") or "4B")
    src = os.path.join(models_dir, "src", "omnisvg")
    if not os.path.isfile(os.path.join(src, "inference.py")):
        raise RuntimeError(f"OmniSVG code missing at {src}: run scripts/setup_worker_venv.sh svgvlm")
    sys.path.insert(0, src)
    here = os.getcwd()
    os.chdir(src)  # inference.py reads ./config.yaml at import
    try:
        import inference  # type: ignore[import-not-found]  # the authors' module, at the pinned commit

        _load_on_cpu_first(inference)
        inference.load_models(size)
    finally:
        os.chdir(here)  # a long-lived worker: later relative paths belong to the caller, not the checkout
    M["src"] = src
    inference.EXTRA_CANDIDATES_BUFFER = int(
        opts.get("extra_candidates") or 0
    )  # sampled as one batch: each extra is KV cache on a 12 GB card
    M["inf"] = inference
    M["size"] = size
    M["key"] = model.get("key") or f"svgdraw-omnisvg-{size.lower()}"
    M["candidates"] = int(opts.get("candidates") or 2)
    M["max_length"] = int(opts.get("max_length") or 1536)
    return dict(model_size=size, engine="omnisvg")


def run(params: dict[str, Any]) -> dict[str, Any]:
    import torch

    unknown = set(params) - ALLOWED
    if unknown:
        raise ParamError(f"unknown params {sorted(unknown)}")
    inf = M["inf"]
    text = params.get("prompt") or params.get("description")
    image_path = params.get("image")
    if bool(text) == bool(image_path):
        raise ParamError("give either a prompt (description) or an image, not both and not neither")
    dest = params.get("out")
    if dest is not None and (
        not isinstance(dest, str)
        or not dest.endswith(".svg")
        or not os.path.isdir(os.path.dirname(os.path.abspath(dest)))
    ):
        raise ParamError("out is an .svg path in an existing folder")
    width = _number(params, "width", 448, int)
    height = _number(params, "height", 448, int)
    if width <= 0 or height <= 0:
        raise ParamError(f"width and height are positive sizes, not {width}x{height}")
    if dest is not None:
        dest = os.path.abspath(dest)
    if isinstance(image_path, str):
        image_path = os.path.abspath(image_path)
    palette = [str(c) for c in (params.get("palette") or [])]
    seed = params.get("seed")
    if seed is not None:
        torch.manual_seed(_number(params, "seed", 0, int))
    max_length = min(2048, max(256, _number(params, "max_length", params.get("max_tokens", M["max_length"]), int)))
    candidates = max(1, min(8, _number(params, "candidates", M["candidates"], int)))

    t0 = time.monotonic()
    if text:
        text = str(text).strip()
        if palette:
            text += "\nUse only these colours: " + ", ".join(palette) + "."
        subtype = params.get("subtype") or inf.detect_text_subtype(text)
        if subtype not in ("icon", "illustration"):
            raise ParamError(f"subtype is 'icon' or 'illustration', not {subtype!r}")
        cfg = inf.TASK_CONFIGS[f"text-to-svg-{subtype}"]
        inputs = inf.prepare_inputs("text-to-svg", text)
    else:
        if not isinstance(image_path, str) or not os.path.isfile(image_path):
            raise ParamError(f"no such image: {image_path!r}")
        from PIL import Image

        subtype = "illustration"
        cfg = inf.TASK_CONFIGS["image-to-svg"]
        with Image.open(image_path) as im:
            img = inf.preprocess_image_for_svg(im.convert("RGB"))
        inputs = inf.prepare_inputs("image-to-svg", img)
    here = os.getcwd()
    os.chdir(M.get("src") or here)  # the authors' code may open files beside itself
    try:
        found = _generate(inf, inputs, text, subtype, params, cfg, max_length, candidates)
    finally:
        os.chdir(here)
    return _answer(inf, found, params, dest, width, height, subtype, t0)


def _generate(inf, inputs, text, subtype, params, cfg, max_length, candidates):
    return inf.generate_candidates(
        inputs,
        "text-to-svg" if text else "image-to-svg",
        subtype,
        _number(params, "temperature", cfg["default_temperature"]),
        _number(params, "top_p", cfg["default_top_p"]),
        _number(params, "top_k", cfg["default_top_k"]),
        _number(params, "repetition_penalty", cfg["default_repetition_penalty"]),
        max_length,
        candidates,
    )


def _answer(inf, found, params, dest, width, height, subtype, t0):
    problems: list[str] = []
    if not found:
        return dict(
            svg="",
            valid=False,
            complete=False,
            problems=["no candidate drew anything the model's own checks accept"],
            width=width,
            height=height,
            bytes=0,
            shapes=0,
            seconds=round(time.monotonic() - t0, 3),
            model=M["key"],
            candidates=0,
        )
    best = max(found, key=lambda c: c["path_count"])  # the fullest of the valid candidates
    svg = best["svg"]
    # The model draws in its own box; state the size the caller asked for and keep the drawing's own coordinates in a viewBox.
    m = re.search(r"<svg\b[^>]*>", svg)
    if m and "viewBox" not in m.group(0):
        svg = svg.replace(
            m.group(0),
            re.sub(r'\s(width|height)="[^"]*"', "", m.group(0)).replace(
                "<svg", f'<svg viewBox="0 0 {inf.TARGET_IMAGE_SIZE} {inf.TARGET_IMAGE_SIZE}"', 1
            ),
            1,
        )
    svg = (
        re.sub(r"<svg\b", f'<svg width="{width}" height="{height}"', svg, count=1)
        if 'width="' not in svg[:300]
        else svg
    )
    if 'xmlns="' not in svg[:300]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    if not dest:  # kept by its content in the job's folder, as the llama runtime keeps its drawings: an eval compares them as pictures
        out_dir = params.get("out_dir")
        if isinstance(out_dir, str) and os.path.isdir(out_dir):
            dest = os.path.join(out_dir, hashlib.sha256(svg.encode("utf-8")).hexdigest()[:20] + ".svg")
    if dest:
        with open(dest, "w", encoding="utf-8", newline="") as f:
            f.write(svg)
    shapes = len(SHAPES.findall(svg))
    complete = svg.rstrip().endswith("</svg>")
    if not complete:
        problems.append("the drawing is cut off: no closing </svg>")
    if not shapes:
        problems.append("draws nothing: no shapes")
    out: dict[str, Any] = dict(
        svg=svg,
        valid=bool(shapes) and complete,
        complete=complete,
        problems=problems,
        width=width,
        height=height,
        bytes=len(svg.encode("utf-8")),
        shapes=shapes,
        seconds=round(time.monotonic() - t0, 3),
        model=M["key"],
        candidates=len(found),
        subtype=subtype,
    )
    if dest:
        out["out"] = dest
        preview = _preview(svg, width, height, dest[:-4] + ".png")
        if preview:
            out["path"] = preview
    return out


def _preview(svg: str, width: int, height: int, dest: str) -> str | None:
    """The drawing as a PNG beside it (what people and model judges compare), or None when it cannot be drawn."""
    try:
        import io

        import resvg_py  # pyright: ignore[reportMissingImports]
        from PIL import Image

        scale = min(1.0, 1024 / max(width, height, 1))
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="#ffffff")
        with Image.open(io.BytesIO(bytes(png))) as im:
            im.convert("RGB").save(dest, optimize=False, compress_level=3)
    except Exception:
        return None
    return dest


if __name__ == "__main__":
    serve(load, run)
