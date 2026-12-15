"""Image-to-SVG by RefineSVG-7B (xiaobo6668/RefineSVG_7B, Apache-2.0; Qwen2.5-VL-7B trained to draw a draft, look at a render of it next to the
target and a difference heat map, and correct it), role `vectorise`, run as a venv-worker in the `svgvlm` venv (the 7B is loaded in 4 bit, ~6 GB).

The authors ship no standalone inference script; this follows their agent loop (SVG_refine_grpo/svg_react_agent_loop.py, svg_react_feedback_tool.py,
prepare_svg_refine_parquet.py): turn 1 asks for `<SVG_DRAFT>`, the feedback image (target | render | diff, 256 px panels) is the next user turn, turn 2
returns `<SVG_FINAL>`. A `draft_svg` param skips turn 1 and has the model correct a drawing someone else made (another model's, or an agent's).

Answer shape = vectorise_starvector.py's (the `vectorise` role) plus {draft_svg, rounds, drafted}.

Options (models.toml): model_id (default "xiaobo6668/RefineSVG_7B"), quant ("4bit" default, or "bf16"), max_tokens (default 8000), side (target size, 336)
Params: image (or path); out; draft_svg; rounds (corrections, default 1, at most 3); max_tokens; temperature (0.6); top_p (0.95); background ("white")
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import time
from typing import Any

from protocol import ParamError, serve
from vectorise_starvector import INLINE, hf_token, load_rgb_image, render_preview, svg_stats, with_background

M: dict[str, Any] = {}
ALLOWED = {
    "image",
    "path",
    "out",
    "out_dir",
    "draft_svg",
    "rounds",
    "max_tokens",
    "max_length",
    "temperature",
    "top_p",
    "background",
    "context",
}
PROMPT = (
    "You are an expert SVG vector graphics designer and engineer. Generate the best possible complete SVG "
    "draft for this image. Output only a self-contained SVG wrapped\n"
    "  in <SVG_DRAFT>...</SVG_DRAFT>. "
)
FEEDBACK = (
    "This feedback image shows, from left to right: (1) the target image, "
    "(2) the rendered result of your previous SVG draft, and (3) a diff heatmap, "
    "where blue indicates small differences, yellow indicates medium differences, "
    "and red indicates large differences. Use this feedback to correct the draft. "
    "Preserve correct parts and fix incorrect geometry, colors, structure, and "
    "missing elements. If there is no meaningful difference, return the draft unchanged. "
    "Output only one complete corrected SVG wrapped in <SVG_FINAL>...</SVG_FINAL>."
)
PANEL = 256


def svg_in(text: str, tag: str) -> str | None:
    """The drawing inside <TAG>...</TAG> (an unclosed tag counts when the drawing itself is closed), else any complete <svg>."""
    m = re.search(rf"<{tag}>(.*?)(?:</{tag}>|$)", text, re.S)
    body = m.group(1) if m else text
    s = re.search(r"<svg\b.*?</svg>", body, re.S | re.I)
    return s.group(0).strip() if s else None


def to_png_rgb(svg: str, size: int) -> Any:
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"), output_width=size, output_height=size, background_color="white"
    )
    return Image.open(io.BytesIO(png)).convert("RGB")


def diff_map(target: Any, drawn: Any) -> Any:
    """The authors' heat map (svg_react_feedback_tool.py): luma, chroma and edge differences, robust-normalised, in six colour stops."""
    import numpy as np

    def ycc(a: Any) -> tuple[Any, Any, Any]:
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        return y, (b - y) * 0.564, (r - y) * 0.713

    def grad(x: Any) -> Any:
        gx = np.zeros_like(x, dtype=np.float32)
        gy = np.zeros_like(x, dtype=np.float32)
        gx[:, 1:-1] = (x[:, 2:] - x[:, :-2]) * 0.5
        gx[:, 0] = x[:, 1] - x[:, 0]
        gx[:, -1] = x[:, -1] - x[:, -2]
        gy[1:-1, :] = (x[2:, :] - x[:-2, :]) * 0.5
        gy[0, :] = x[1, :] - x[0, :]
        gy[-1, :] = x[-1, :] - x[-2, :]
        return np.sqrt(gx * gx + gy * gy)

    def norm(x: Any) -> Any:
        return np.clip(x / max(float(np.percentile(x, 99.0)), 1e-6), 0.0, 1.0)

    t = np.asarray(target, dtype=np.float32) / 255.0
    p = np.asarray(drawn, dtype=np.float32) / 255.0
    yt, cbt, crt = ycc(t)
    yp, cbp, crp = ycc(p)
    score = (
        0.25 * norm(np.abs(yt - yp))
        + 0.35 * norm(np.sqrt((cbt - cbp) ** 2 + (crt - crp) ** 2))
        + 0.40 * norm(np.abs(grad(yt) - grad(yp)))
    )
    x = np.clip(score, 0.0, 1.0) ** 0.75
    anchors = np.array(
        [[0, 0, 0], [0, 0, 180], [0, 210, 255], [255, 230, 0], [255, 80, 0], [255, 0, 0]], dtype=np.float32
    )
    pos = np.array([0.0, 0.2, 0.4, 0.65, 0.82, 1.0], dtype=np.float32)
    out = np.zeros((*x.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(x, pos, anchors[:, c])
    from PIL import Image

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB"), float(x.mean())


def triptych(target: Any, svg: str) -> tuple[Any, float]:
    from PIL import Image

    t = target.resize((PANEL, PANEL), Image.Resampling.BILINEAR)
    try:
        r = to_png_rgb(svg, PANEL)
    except Exception:  # the authors' fallback: a white panel with a red cross
        from PIL import ImageDraw

        r = Image.new("RGB", (PANEL, PANEL), (255, 255, 255))
        d = ImageDraw.Draw(r)
        d.line((16, 16, PANEL - 16, PANEL - 16), fill=(220, 20, 60), width=4)
        d.line((PANEL - 16, 16, 16, PANEL - 16), fill=(220, 20, 60), width=4)
    diff, mean = diff_map(t, r)
    sheet = Image.new("RGB", (PANEL * 3, PANEL), (255, 255, 255))
    for i, im in enumerate((t, r, diff)):
        sheet.paste(im, (i * PANEL, 0))
    return sheet, mean


def load(model: dict[str, Any], models_dir: str) -> dict[str, Any]:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    opts = model.get("options") or {}
    model_id = str(opts.get("model_id") or "xiaobo6668/RefineSVG_7B")
    quant = str(opts.get("quant") or "4bit")
    kwargs: dict[str, Any] = dict(torch_dtype=torch.bfloat16, device_map={"": 0})
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    net = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
    proc = AutoProcessor.from_pretrained(model_id)
    M.update(
        net=net,
        proc=proc,
        model_id=model_id,
        quant=quant,
        max_tokens=int(opts.get("max_tokens") or 8000),
        side=int(opts.get("side") or 336),
    )
    return dict(engine="refinesvg-7b", model_id=model_id, quant=quant)


def chat(messages: list[dict[str, Any]], images: list[Any], max_tokens: int, temperature: float, top_p: float) -> str:
    import torch

    proc, net = M["proc"], M["net"]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images, return_tensors="pt").to(net.device)
    with torch.inference_mode():
        out = net.generate(**inputs, max_new_tokens=max_tokens, do_sample=True, temperature=temperature, top_p=top_p)
    return str(proc.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0])


def run(params: dict[str, Any]) -> dict[str, Any]:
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
    try:
        rounds = int(params.get("rounds", 1))
        max_tokens = int(params.get("max_tokens", params.get("max_length", M["max_tokens"])))
        temperature = float(params.get("temperature", 0.6))
        top_p = float(params.get("top_p", 0.95))
    except (TypeError, ValueError) as exc:
        raise ParamError(f"rounds, max_tokens, temperature and top_p must be numbers: {exc}") from exc
    if not 0 <= rounds <= 3:
        raise ParamError("rounds is 0 to 3 corrections")
    if max_tokens <= 0:
        raise ParamError("max_tokens must be positive")
    draft = params.get("draft_svg")
    if draft is not None and (not isinstance(draft, str) or "<svg" not in draft.lower()):
        raise ParamError("draft_svg is a complete <svg> document")

    from PIL import Image

    t0 = time.monotonic()
    full = load_rgb_image(path)
    width, height = full.size
    side = M["side"]
    target = full.resize((side, side), Image.Resampling.LANCZOS)
    history: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.replace("<image>", "")}]}
    ]
    images = [target]
    drafted = False
    if draft is None:
        raw = chat(history, images, max_tokens, temperature, top_p)
        draft = svg_in(raw, "SVG_DRAFT")
        drafted = True
        if draft is None:
            raise RuntimeError("RefineSVG drew no complete <svg> in its draft")
    svg = draft
    means: list[float] = []
    done = 0
    for _ in range(rounds):
        sheet, mean = triptych(target, svg)
        means.append(round(mean, 4))
        history += [
            {"role": "assistant", "content": [{"type": "text", "text": f"<SVG_DRAFT>{svg}</SVG_DRAFT>"}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": FEEDBACK}]},
        ]
        images = [*images, sheet]
        raw = chat(history, images, max_tokens, temperature, top_p)
        fixed = svg_in(raw, "SVG_FINAL")
        if fixed is None:
            break  # keep the drawing from before: a failed correction does not lose it
        svg = fixed
        done += 1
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
        engine="refinesvg-7b",
        seconds=round(time.monotonic() - t0, 3),
        out=dest,
        path=preview,
        rounds=done,
        drafted=drafted,
        diff_before=means,
    )
    if len(svg) <= INLINE:
        out["svg"] = svg
    return out


if __name__ == "__main__":
    serve(load, run)
