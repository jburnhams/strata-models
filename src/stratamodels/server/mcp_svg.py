"""VectorGym-inspired MCP tools for logical SVG rendering feedback (`render_and_score_svg`), incremental editing
(`edit_svg`), and VLM judging (`judge_svg`).

Implements inference-time Rendering Feedback (RLRF, `arXiv:2603.29852v1`) and VectorGym's validated 0-5 `VLMAJ`
rubric as MCP tools hosted in `strata-models`, keeping `strata-agent` strictly platform-focused."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
from PIL import Image, ImageDraw
from strata_python.mcp import tool_err, tool_ok

from stratamodels.evals import vector as vec_eval
from stratamodels.runtimes import vectorise

_PRIMITIVE_TAGS = ("circle", "rect", "ellipse", "line", "polygon", "polyline", "path")
_RASTER_IMAGE_RE = re.compile(r"<\s*(?:[a-zA-Z0-9_-]+:)?image\b", re.IGNORECASE)
_UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)


def _safe_parse_xml(text: str) -> ET.Element:
    if _UNSAFE_XML_RE.search(text):
        raise ET.ParseError("DOCTYPE/ENTITY declarations are not allowed in SVG XML.")
    return ET.fromstring(text)  # noqa: S314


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
                "When provided, computes SSIM, ink_f1, tone, colour, and writes side_by_side + diff_overlay PNGs."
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
        "grid": {
            "type": "boolean",
            "description": (
                "If true, draw a labeled coordinate ruler grid (matching the SVG viewBox) on the rendered "
                "and side-by-side comparison PNGs so exact coordinates can be read visually."
            ),
        },
        "attach_preview": {
            "type": "boolean",
            "description": (
                "If true (default), attach the compact side-by-side (or rendered) preview directly as a one-turn "
                "MCP image block so the caller sees the visual result immediately without an extra InspectImage turn."
            ),
        },
        "out": {
            "type": "string",
            "description": "Optional absolute `.svg` file path to save the validated SVG to disk.",
        },
    },
    "required": ["svg"],
    "additionalProperties": False,
}

EDIT_SVG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Absolute path to an existing `.svg` file on disk (e.g. returned by render_and_score_svg).",
        },
        "action": {
            "type": "string",
            "enum": ["inspect", "set_attr", "add", "replace", "remove"],
            "description": (
                "'inspect' lists child elements with indices/ids; 'set_attr' updates attributes on an element; "
                "'add' appends a new SVG element snippet; 'replace' swaps an element; 'remove' deletes an element."
            ),
        },
        "id": {
            "type": "string",
            "description": "Target element `id` attribute (for set_attr/replace/remove, or parent group for add).",
        },
        "index": {
            "type": "integer",
            "description": "0-based index of a direct child element of `<svg>` (alternative to `id`).",
        },
        "attrs": {
            "type": "object",
            "description": "Attribute key/value map to set (for action='set_attr'; null value removes an attribute).",
        },
        "xml": {
            "type": "string",
            "description": "Pure-vector SVG element XML snippet (for action='add' or 'replace').",
        },
        "reference": {
            "type": "string",
            "description": "Optional reference image path to immediately re-render and score after editing.",
        },
        "grid": {
            "type": "boolean",
            "description": "If true (when re-rendering), draw the labeled coordinate grid on comparison previews.",
        },
        "attach_preview": {
            "type": "boolean",
            "description": "If true (default), attach the updated preview directly as a one-turn MCP image block.",
        },
    },
    "required": ["path", "action"],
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


def _parse_viewbox(svg_text: str, fallback_w: int, fallback_h: int) -> tuple[float, float, float, float]:
    m = re.search(r'viewBox\s*=\s*["\']\s*([-\d.]+)[,\s]+([-\d.]+)[,\s]+([-\d.]+)[,\s]+([-\d.]+)\s*["\']', svg_text)
    if m:
        try:
            vx, vy, vw, vh = (float(m.group(i)) for i in (1, 2, 3, 4))
            if vw > 0 and vh > 0:
                return vx, vy, vw, vh
        except ValueError:
            pass
    return 0.0, 0.0, float(fallback_w), float(fallback_h)


def _draw_coord_grid(img: Image.Image, viewbox: tuple[float, float, float, float]) -> Image.Image:
    """Draw a subtle 8-division labeled coordinate grid matching `viewbox` onto a copy of `img`."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    vx, vy, vw, vh = viewbox
    steps = 8
    for i in range(1, steps):
        px = round(w * i / steps)
        py = round(h * i / steps)
        ux = vx + vw * i / steps
        uy = vy + vh * i / steps
        draw.line([(px, 0), (px, h)], fill=(195, 215, 235), width=1)
        draw.line([(0, py), (w, py)], fill=(195, 215, 235), width=1)
        draw.text((px + 2, 2), f"{ux:.0f}", fill=(70, 110, 160))
        draw.text((2, py + 2), f"{uy:.0f}", fill=(70, 110, 160))
    return out


def _make_diff_overlay(ref_rgb: np.ndarray, cand_rgb: np.ndarray) -> Image.Image:
    """Build a red/blue ink residual overlay (red = missing target ink, blue = excess candidate ink)."""
    h, w = cand_rgb.shape[:2]
    ref_im = Image.fromarray(ref_rgb).convert("L").resize((w, h))
    cand_im = Image.fromarray(cand_rgb).convert("L")
    ref_arr = np.asarray(ref_im, dtype=np.float32) / 255.0
    cand_arr = np.asarray(cand_im, dtype=np.float32) / 255.0
    ref_ink = 1.0 - ref_arr
    cand_ink = 1.0 - cand_arr
    # Faded neutral background showing agreed ink in soft grey
    base = 255.0 - np.minimum(ref_ink, cand_ink) * 90.0
    missing = np.clip(ref_ink - cand_ink, 0.0, 1.0)
    excess = np.clip(cand_ink - ref_ink, 0.0, 1.0)
    r = np.clip(base - excess * 180.0 + missing * 40.0, 0, 255)
    g = np.clip(base - missing * 190.0 - excess * 160.0, 0, 255)
    b = np.clip(base - missing * 190.0 + excess * 40.0, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb)


MAX_COMPARE_W = 2048


def _fit_height(im: Image.Image, h: int) -> Image.Image:
    """Resize to height `h` keeping the aspect ratio, but never wider than MAX_COMPARE_W (a 100000x1 strip must not become 76,800,000 px wide)."""
    k = min(h / im.height, MAX_COMPARE_W / im.width)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))))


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
    if _UNSAFE_XML_RE.search(text):
        return None, "Invalid SVG: DOCTYPE/ENTITY declarations are not allowed in SVG XML."
    if _RASTER_IMAGE_RE.search(text):
        return None, "Invalid SVG: embedded `<image>` raster elements are rejected; use pure vector primitives."
    return text, None


def render_and_score_svg(args: dict[str, Any], *, work_dir: Path) -> dict[str, Any]:
    """Validate, render (with optional enlargement scale & coordinate grid), and score a candidate SVG."""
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
    grid = bool(args.get("grid", False))
    render_w = min(4096, max(1, round(width * float(scale))))
    render_h = min(4096, max(1, round(height * float(scale))))

    out_svg_raw = args.get("out")
    work_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{svg_text}|{render_w}x{render_h}|g={grid}".encode()).hexdigest()[:16]
    if out_svg_raw is not None:
        if not isinstance(out_svg_raw, str) or not out_svg_raw.strip():
            return tool_err("Parameter 'out' must be a non-empty `.svg` file path.")
        svg_out = Path(out_svg_raw.strip())
        if not svg_out.parent.is_dir():
            return tool_err(f"Output directory does not exist: {str(svg_out.parent)!r}.")
    else:
        svg_out = work_dir / f"mcp_{digest}.svg"

    try:
        rendered = vectorise.render(svg_text, render_w, render_h)
    except Exception as exc:
        return tool_err(f"Failed to render SVG: {exc}")
    # Only now replace the destination: a failed render must not overwrite a working file with a broken one.
    svg_out.write_text(svg_text, encoding="utf-8")

    vb = _parse_viewbox(svg_text, render_w, render_h)
    ren_im_raw = Image.fromarray(rendered)
    ren_im_out = _draw_coord_grid(ren_im_raw, vb) if grid else ren_im_raw
    png_out = work_dir / f"mcp_{digest}_{render_w}x{render_h}.png"
    ren_im_out.save(png_out)

    st = vectorise.stats(svg_text)
    prims = _count_primitives(svg_text)
    prim_summary = ",".join(f"{k}:{v}" for k, v in prims.items() if v > 0) or "none"

    attrs = [
        f'width="{render_w}"',
        f'height="{render_h}"',
        f'scale="{float(scale):g}"',
        f'grid="{str(grid).lower()}"',
        f'bytes="{st["bytes"]}"',
        f'kb="{st["bytes"] / 1024:.2f}"',
        f'paths="{st["paths"]}"',
        f'nodes="{st["nodes"]}"',
        f'primitives="{_attr(prim_summary)}"',
    ]

    compare_png: Path | None = None
    diff_png: Path | None = None
    if ref_path is not None:
        try:
            scores = (
                vec_eval.readings({"input": {"image": ref_path}}, {"svg": svg_text, "out": str(svg_out)}, None) or {}
            )
            for k in ("ssim", "ink_f1", "tone", "colour"):
                if k in scores and scores[k] is not None:
                    attrs.append(f'{k}="{scores[k]:.4f}"')
            ref_rgb = vectorise.read(ref_path)
            cmp_h = min(768, max(ref_rgb.shape[0], rendered.shape[0]))
            ref_im = _fit_height(Image.fromarray(ref_rgb), cmp_h)
            ren_im = _fit_height(ren_im_raw, cmp_h)
            if grid:
                ref_im = _draw_coord_grid(ref_im, vb)
                ren_im = _draw_coord_grid(ren_im, vb)
            # Name the comparison files by the reference too: the same SVG against a second target must not overwrite the first's pictures.
            cdigest = hashlib.sha256(
                f"{digest}|{os.path.abspath(ref_path)}|{os.path.getmtime(ref_path)}".encode()
            ).hexdigest()[:16]
            canvas = Image.new(
                "RGB", (ref_im.width + ren_im.width + 12, max(ref_im.height, ren_im.height)), (230, 230, 230)
            )
            canvas.paste(ref_im, (0, 0))
            canvas.paste(ren_im, (ref_im.width + 12, 0))
            compare_png = work_dir / f"mcp_{cdigest}_compare.png"
            canvas.save(compare_png)

            diff_im = _make_diff_overlay(ref_rgb, rendered)
            if grid:
                diff_im = _draw_coord_grid(diff_im, vb)
            diff_png = work_dir / f"mcp_{cdigest}_diff.png"
            diff_im.save(diff_png)
        except Exception as exc:
            attrs.append(f'compare_error="{_attr(exc)}"')

    lines = [
        f"<svg_score {' '.join(attrs)}>",
        f'  <artifact kind="svg" path="{_attr(svg_out)}" bytes="{st["bytes"]}" />',
        f'  <artifact kind="image" role="render" path="{_attr(png_out)}" width="{render_w}" height="{render_h}" />',
    ]
    if compare_png is not None:
        lines.append(f'  <artifact kind="image" role="side_by_side" path="{_attr(compare_png)}" />')
    if diff_png is not None:
        lines.append(
            f'  <artifact kind="image" role="diff_overlay" path="{_attr(diff_png)}" '
            'legend="red=missing_target_ink blue=excess_candidate_ink" />'
        )
    lines.append("</svg_score>")
    res = tool_ok("\n".join(lines))
    if bool(args.get("attach_preview", True)):
        preview_path = compare_png if compare_png is not None else png_out
        with Image.open(preview_path) as pim:
            rgb_im = pim.convert("RGB")
            rgb_im.thumbnail((768, 768))
            buf = io.BytesIO()
            rgb_im.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        res["content"].append({"type": "image", "mimeType": "image/png", "data": b64})
    return res


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_element(
    root: ET.Element, *, elem_id: str | None, index: int | None
) -> tuple[ET.Element | None, ET.Element | None, int | None]:
    """Return `(parent, element, child_index)` by `id` (anywhere in tree) or 0-based direct child `index`."""
    if elem_id:
        for parent in root.iter():
            for idx, child in enumerate(list(parent)):
                if child.attrib.get("id") == elem_id:
                    return parent, child, idx
        return None, None, None
    if index is not None:
        children = list(root)
        if 0 <= index < len(children):
            return root, children[index], index
    return None, None, None


def edit_svg(args: dict[str, Any], *, work_dir: Path) -> dict[str, Any]:
    """Inspect or incrementally patch an existing `.svg` file without rewriting the full document."""
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return tool_err("Missing required parameter 'path' (absolute path to an existing .svg file).")
    svg_path = Path(raw_path.strip())
    if not svg_path.is_file():
        return tool_err(f"SVG file not found: {str(svg_path)!r}.")

    action = str(args.get("action") or "").strip().lower()
    if action not in ("inspect", "set_attr", "add", "replace", "remove"):
        return tool_err("Parameter 'action' must be one of 'inspect', 'set_attr', 'add', 'replace', 'remove'.")

    try:
        root = _safe_parse_xml(svg_path.read_text(encoding="utf-8"))
    except (OSError, ET.ParseError) as exc:
        return tool_err(f"Could not parse SVG XML in {str(svg_path)!r}: {exc}")

    if action == "inspect":
        vb = root.attrib.get("viewBox", "")
        out = [f'<svg_outline path="{_attr(svg_path)}" viewBox="{_attr(vb)}" children="{len(list(root))}">']
        for idx, child in enumerate(list(root)):
            tag = _strip_ns(child.tag)
            summary_attrs = []
            for k in ("id", "cx", "cy", "r", "rx", "ry", "x", "y", "width", "height", "fill", "stroke", "stroke-width"):
                if k in child.attrib:
                    summary_attrs.append(f'{k}="{_attr(child.attrib[k])}"')
            if "d" in child.attrib:
                dval = child.attrib["d"]
                summary_attrs.append(f'd="{_attr(dval[:60] + ("..." if len(dval) > 60 else ""))}"')
            out.append(f'  <elem index="{idx}" tag="{tag}" {" ".join(summary_attrs)} />')
        out.append("</svg_outline>")
        return tool_ok("\n".join(out))

    elem_id = str(args["id"]).strip() if isinstance(args.get("id"), str) and str(args["id"]).strip() else None
    idx_raw = args.get("index")
    index: int | None = None
    if idx_raw is not None:
        if not isinstance(idx_raw, int) or isinstance(idx_raw, bool):
            return tool_err("Parameter 'index' must be an integer.")
        index = idx_raw

    if action == "add":
        xml_snip = args.get("xml")
        if not isinstance(xml_snip, str) or not xml_snip.strip():
            return tool_err("Parameter 'xml' is required for action='add'.")
        if _RASTER_IMAGE_RE.search(xml_snip):
            return tool_err("Invalid SVG snippet: embedded `<image>` raster elements are rejected.")
        try:
            new_elem = _safe_parse_xml(xml_snip.strip())
        except ET.ParseError as exc:
            return tool_err(f"Invalid XML snippet for action='add': {exc}")
        target_parent = root
        if elem_id:
            _, found, _ = _find_element(root, elem_id=elem_id, index=None)
            if found is None:
                return tool_err(f"Parent group id={elem_id!r} not found.")
            target_parent = found
        target_parent.append(new_elem)
    else:
        parent, elem, child_idx = _find_element(root, elem_id=elem_id, index=index)
        if parent is None or elem is None or child_idx is None:
            return tool_err(
                f"Target element not found (id={elem_id!r}, index={index!r}). Call edit_svg(action='inspect') first."
            )
        if action == "set_attr":
            attrs = args.get("attrs")
            if not isinstance(attrs, dict) or not attrs:
                return tool_err("Parameter 'attrs' must be a non-empty JSON object for action='set_attr'.")
            for k, v in attrs.items():
                if v is None:
                    elem.attrib.pop(str(k), None)
                else:
                    elem.attrib[str(k)] = str(v)
        elif action == "replace":
            xml_snip = args.get("xml")
            if not isinstance(xml_snip, str) or not xml_snip.strip():
                return tool_err("Parameter 'xml' is required for action='replace'.")
            if _RASTER_IMAGE_RE.search(xml_snip):
                return tool_err("Invalid SVG snippet: embedded `<image>` raster elements are rejected.")
            try:
                new_elem = _safe_parse_xml(xml_snip.strip())
            except ET.ParseError as exc:
                return tool_err(f"Invalid XML snippet for action='replace': {exc}")
            parent.remove(elem)
            parent.insert(child_idx, new_elem)
        elif action == "remove":
            parent.remove(elem)

    # An empty <svg> must still serialise as <svg ...></svg> (the loader wants a closing tag).
    updated_svg = ET.tostring(root, encoding="unicode", short_empty_elements=False)

    # Re-render and score immediately (saves a full round-trip turn); the file is only replaced once the edit renders.
    render_args: dict[str, Any] = {
        "svg": updated_svg,
        "out": str(svg_path),
        "grid": bool(args.get("grid", False)),
        "attach_preview": bool(args.get("attach_preview", True)),
    }
    if args.get("reference"):
        render_args["reference"] = args["reference"]
    return render_and_score_svg(render_args, work_dir=work_dir)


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
    if task in ("sketch2svg", "edit") and target_path is None:
        return (
            {},
            None,
            180.0,
            task,
            f"Parameter 'target_image' is required when task={task!r} (the judge compares it with the candidate).",
        )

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

    judge_image = cand_path
    if target_path is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(target_path) as tim, Image.open(cand_path) as cim:
            t_rgb = tim.convert("RGB")
            c_rgb = cim.convert("RGB")
            h = min(768, max(t_rgb.height, c_rgb.height))
            t_rs = _fit_height(t_rgb, h)
            c_rs = _fit_height(c_rgb, h)
            pair = Image.new("RGB", (t_rs.width + c_rs.width + 16, max(t_rs.height, c_rs.height)), (220, 220, 220))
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
