"""VectorGym-inspired MCP tools for logical SVG rendering feedback (`render_and_score_svg`) and VLM judging (`judge_svg`).

Implements inference-time Rendering Feedback (RLRF, `arXiv:2603.29852v1`) and VectorGym's validated 0-5 `VLMAJ`
rubric as MCP tools hosted in `strata-models`, keeping `strata-agent` strictly platform-focused."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from PIL import Image
from strata_python.mcp import tool_err, tool_ok

from stratamodels.evals import vector as vec_eval
from stratamodels.runtimes import vectorise

_PRIMITIVE_TAGS = ("circle", "rect", "ellipse", "line", "polygon", "polyline", "path")
_RASTER_IMAGE_RE = re.compile(r"<\s*(?:[a-zA-Z0-9_-]+:)?image\b", re.IGNORECASE)

RENDER_AND_SCORE_SVG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "svg": {
            "type": "string",
            "description": "Raw `<svg ...>...</svg>` markup OR an absolute path to an `.svg` file on disk.",
        },
        "reference": {
            "type": "string",
            "description": (
                "Optional absolute path to the target raster/sketch PNG to compare against. "
                "When provided, computes SSIM, ink_f1, tone, colour, and writes a side-by-side comparison PNG."
            ),
        },
        "width": {
            "type": "integer",
            "description": "Optional render width in pixels (defaults to reference width or 512).",
        },
        "height": {
            "type": "integer",
            "description": "Optional render height in pixels (defaults to reference height or 512).",
        },
        "scale": {
            "type": "number",
            "description": "Optional enlargement multiplier (1 to 4, default 1) to inspect crispness when scaled up.",
        },
        "out": {
            "type": "string",
            "description": "Optional absolute `.svg` file path to save the validated SVG to disk.",
        },
    },
    "required": ["svg"],
    "additionalProperties": False,
}

JUDGE_SVG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidate_image": {
            "type": "string",
            "description": "Absolute path to the rendered candidate SVG PNG (e.g. from render_and_score_svg).",
        },
        "target_image": {
            "type": "string",
            "description": "Optional absolute path to the target sketch or reference image (left side of comparison).",
        },
        "task": {
            "type": "string",
            "enum": ["sketch2svg", "edit", "text2svg"],
            "description": "VectorGym judging rubric to apply (default: 'sketch2svg').",
        },
        "instruction": {
            "type": "string",
            "description": "Optional text caption (for text2svg) or editing instruction (for edit).",
        },
        "model": {
            "type": "string",
            "description": "Optional strata-models model key for the 'vision-language' role.",
        },
        "timeout": {
            "type": "number",
            "description": "Max seconds to wait for synchronous execution (default 180).",
        },
    },
    "required": ["candidate_image"],
    "additionalProperties": False,
}


def _attr(value: Any) -> str:
    return _xml_escape(str(value), {'"': "&quot;"})


def _count_primitives(svg_text: str) -> dict[str, int]:
    return {tag: len(re.findall(rf"<\s*{tag}\b", svg_text, re.IGNORECASE)) for tag in _PRIMITIVE_TAGS}


def _load_svg_input(raw: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw, str) or not raw.strip():
        return None, "Missing required parameter 'svg' (raw SVG markup or path to an .svg file)."
    text = raw.strip()
    if "<svg" not in text.lower() and os.path.isfile(text):
        try:
            text = Path(text).read_text(encoding="utf-8")
        except OSError as exc:
            return None, f"Could not read SVG file {text!r}: {exc}"
    if "<svg" not in text.lower() or "</svg>" not in text.lower():
        return None, "Invalid SVG: expected markup containing `<svg ...>...</svg>` or an existing `.svg` file path."
    if _RASTER_IMAGE_RE.search(text):
        return None, "Invalid SVG: embedded `<image>` raster elements are rejected; use pure vector primitives."
    return text, None


def render_and_score_svg(args: dict[str, Any], *, work_dir: Path) -> dict[str, Any]:
    """Validate, render (with optional enlargement scale), and score a candidate SVG against an optional reference."""
    svg_text, err = _load_svg_input(args.get("svg"))
    if err or svg_text is None:
        return tool_err(err or "Invalid SVG input.")

    ref_path_raw = args.get("reference")
    ref_path: str | None = None
    ref_w, ref_h = 512, 512
    if ref_path_raw is not None:
        if not isinstance(ref_path_raw, str) or not ref_path_raw.strip():
            return tool_err("Parameter 'reference' must be an absolute path to a raster image file.")
        ref_path = ref_path_raw.strip()
        if not os.path.isfile(ref_path):
            return tool_err(f"Reference image not found: {ref_path!r}.")
        with Image.open(ref_path) as rim:
            ref_w, ref_h = rim.size

    width = args.get("width", ref_w)
    height = args.get("height", ref_h)
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0 or width > 4096:
        return tool_err("Parameter 'width' must be an integer between 1 and 4096.")
    if not isinstance(height, int) or isinstance(height, bool) or height <= 0 or height > 4096:
        return tool_err("Parameter 'height' must be an integer between 1 and 4096.")

    scale = args.get("scale", 1)
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale < 1 or scale > 4:
        return tool_err("Parameter 'scale' must be a number between 1 and 4.")
    render_w = min(4096, max(1, round(width * float(scale))))
    render_h = min(4096, max(1, round(height * float(scale))))

    out_svg_raw = args.get("out")
    work_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{svg_text}|{render_w}x{render_h}".encode()).hexdigest()[:16]
    if out_svg_raw is not None:
        if not isinstance(out_svg_raw, str) or not out_svg_raw.strip():
            return tool_err("Parameter 'out' must be a non-empty `.svg` file path.")
        svg_out = Path(out_svg_raw.strip())
        if not svg_out.parent.is_dir():
            return tool_err(f"Output directory does not exist: {str(svg_out.parent)!r}.")
    else:
        svg_out = work_dir / f"mcp_{digest}.svg"
    svg_out.write_text(svg_text, encoding="utf-8")

    try:
        rendered = vectorise.render(svg_text, render_w, render_h)
    except Exception as exc:
        return tool_err(f"Failed to render SVG: {exc}")

    png_out = work_dir / f"mcp_{digest}_{render_w}x{render_h}.png"
    Image.fromarray(rendered).save(png_out)

    st = vectorise.stats(svg_text)
    prims = _count_primitives(svg_text)
    prim_summary = ",".join(f"{k}:{v}" for k, v in prims.items() if v > 0) or "none"

    attrs = [
        f'width="{render_w}"',
        f'height="{render_h}"',
        f'scale="{float(scale):g}"',
        f'bytes="{st["bytes"]}"',
        f'kb="{st["bytes"] / 1024:.2f}"',
        f'paths="{st["paths"]}"',
        f'nodes="{st["nodes"]}"',
        f'primitives="{_attr(prim_summary)}"',
    ]

    compare_png: Path | None = None
    if ref_path is not None:
        try:
            scores = (
                vec_eval.readings({"params": {"image": ref_path}}, {"svg": svg_text, "out": str(svg_out)}, None) or {}
            )
            for k in ("ssim", "ink_f1", "tone", "colour"):
                if k in scores and scores[k] is not None:
                    attrs.append(f'{k}="{scores[k]:.4f}"')
            # Write a clean side-by-side comparison PNG (left: reference, right: rendered SVG)
            ref_rgb = vectorise.read(ref_path)
            cmp_h = min(768, max(ref_rgb.shape[0], rendered.shape[0]))
            ref_im = Image.fromarray(ref_rgb).resize(
                (max(1, round(ref_rgb.shape[1] * cmp_h / ref_rgb.shape[0])), cmp_h)
            )
            ren_im = Image.fromarray(rendered).resize(
                (max(1, round(rendered.shape[1] * cmp_h / rendered.shape[0])), cmp_h)
            )
            canvas = Image.new("RGB", (ref_im.width + ren_im.width + 12, cmp_h), (230, 230, 230))
            canvas.paste(ref_im, (0, 0))
            canvas.paste(ren_im, (ref_im.width + 12, 0))
            compare_png = work_dir / f"mcp_{digest}_compare.png"
            canvas.save(compare_png)
        except Exception as exc:
            attrs.append(f'compare_error="{_attr(exc)}"')

    lines = [
        f"<svg_score {' '.join(attrs)}>",
        f'  <artifact kind="svg" path="{_attr(svg_out)}" bytes="{st["bytes"]}" />',
        f'  <artifact kind="image" role="render" path="{_attr(png_out)}" width="{render_w}" height="{render_h}" />',
    ]
    if compare_png is not None:
        lines.append(f'  <artifact kind="image" role="side_by_side" path="{_attr(compare_png)}" />')
    lines.append("</svg_score>")
    return tool_ok("\n".join(lines))


def build_judge_svg_request(
    args: dict[str, Any], *, work_dir: Path, valid_models: list[str]
) -> tuple[dict[str, Any], str | None, float, str, str | None]:
    """Validate `judge_svg` args and build a `vision-language` job request using VectorGym's 0-5 VLMAJ rubric."""
    cand_raw = args.get("candidate_image")
    if not isinstance(cand_raw, str) or not cand_raw.strip():
        return {}, None, 180.0, "sketch2svg", "Missing required parameter 'candidate_image' (path to rendered SVG PNG)."
    cand_path = cand_raw.strip()
    if not os.path.isfile(cand_path):
        return {}, None, 180.0, "sketch2svg", f"Candidate image not found: {cand_path!r}."

    target_raw = args.get("target_image")
    target_path: str | None = None
    if target_raw is not None:
        if not isinstance(target_raw, str) or not target_raw.strip():
            return {}, None, 180.0, "sketch2svg", "Parameter 'target_image' must be a path to an image file."
        target_path = target_raw.strip()
        if not os.path.isfile(target_path):
            return {}, None, 180.0, "sketch2svg", f"Target image not found: {target_path!r}."

    task = str(args.get("task") or "sketch2svg").strip().lower()
    if task not in ("sketch2svg", "edit", "text2svg"):
        return {}, None, 180.0, task, "Parameter 'task' must be one of 'sketch2svg', 'edit', or 'text2svg'."

    instruction = str(args.get("instruction") or "").strip()
    if task in ("edit", "text2svg") and not instruction:
        return {}, None, 180.0, task, f"Parameter 'instruction' is required when task={task!r}."

    model_raw = args.get("model")
    if model_raw is not None and not isinstance(model_raw, str):
        return {}, None, 180.0, task, "Parameter 'model' must be a string model key for role 'vision-language'."
    model = model_raw.strip() if isinstance(model_raw, str) and model_raw.strip() else None
    if model is not None and model not in valid_models:
        avail = ", ".join(valid_models) if valid_models else "(none registered)"
        return {}, None, 180.0, task, f"Unknown model {model!r} for role 'vision-language'. Available: {avail}."

    timeout = args.get("timeout", 180.0)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        return {}, None, 180.0, task, "Parameter 'timeout' must be a positive number of seconds."

    # Composite target (left) + candidate (right) when both images are provided so single-image VLMs see both clearly.
    judge_image = cand_path
    if target_path is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(target_path) as tim, Image.open(cand_path) as cim:
            t_rgb = tim.convert("RGB")
            c_rgb = cim.convert("RGB")
            h = min(768, max(t_rgb.height, c_rgb.height))
            t_rs = t_rgb.resize((max(1, round(t_rgb.width * h / t_rgb.height)), h))
            c_rs = c_rgb.resize((max(1, round(c_rgb.width * h / c_rgb.height)), h))
            pair = Image.new("RGB", (t_rs.width + c_rs.width + 16, h), (220, 220, 220))
            pair.paste(t_rs, (0, 0))
            pair.paste(c_rs, (t_rs.width + 16, 0))
            key = hashlib.sha256(f"{target_path}|{cand_path}".encode()).hexdigest()[:16]
            out_pair = work_dir / f"judge_{key}.png"
            pair.save(out_pair)
            judge_image = str(out_pair)

    if task == "sketch2svg":
        prompt = (
            "You are a concise evaluator of logical Sketch-to-SVG quality (VectorGym VLMAJ rubric). "
            "The LEFT image is the input sketch/reference; the RIGHT image is the rendered candidate SVG.\n"
            "Judge semantic fidelity, clean geometric structure, and scalability (prefer crisp logical shapes over "
            "noisy bitmap tracing; penalize hallucinations and missing key elements).\n"
            "Score 0-5 (5=very strong match & clean geometry, 4=good, 3=partial, 2=weak, 1=minimal, 0=unrelated).\n"
            "Respond on line 1 with `SCORE: <0-5>` and line 2 with one concise sentence explaining the main gap."
        )
    elif task == "edit":
        prompt = (
            f"You are a concise evaluator of SVG Editing quality (VectorGym VLMAJ rubric). "
            f"Edit instruction: {instruction}\n"
            "The LEFT image is the original SVG; the RIGHT image is the edited SVG.\n"
            "Judge whether the edit was accurately applied while preserving unmodified structure.\n"
            "Score 0-5. Respond on line 1 with `SCORE: <0-5>` and line 2 with one concise sentence."
        )
    else:
        prompt = (
            f"You are a concise evaluator of Text-to-SVG faithfulness (VectorGym VLMAJ rubric). "
            f"Description: {instruction}\n"
            "Judge semantic match, layout, counts, colors, and clean SVG clarity.\n"
            "Score 0-5. Respond on line 1 with `SCORE: <0-5>` and line 2 with one concise sentence."
        )

    return {"image": judge_image, "prompt": prompt, "max_tokens": 256}, model, float(timeout), task, None


def format_judge_svg_result(job: dict[str, Any], *, task: str = "sketch2svg") -> dict[str, Any]:
    """Parse `SCORE: <0-5>` from the VLM response and format as compact `<svg_judge>` XML."""
    res = job.get("result") or {}
    used_model = job.get("model") or ""
    raw_text = str(res.get("text") or res.get("answer") or res.get("content") or "").strip()
    m = re.search(r"(?:SCORE\s*:\s*|^)\s*([0-5])\b", raw_text, re.IGNORECASE)
    score_attr = f' score="{m.group(1)}"' if m else ""
    sec_attr = f' seconds="{_attr(res["seconds"])}"' if res.get("seconds") is not None else ""
    return tool_ok(
        f'<svg_judge job="{job["id"]}" model="{_attr(used_model)}" task="{_attr(task)}" scale="0-5"{score_attr}{sec_attr}>\n'
        f"{_xml_escape(raw_text)}\n"
        "</svg_judge>"
    )
