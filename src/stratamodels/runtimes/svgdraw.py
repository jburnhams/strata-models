"""An SVG drawn from words (runtime `svg-draw`, role `svg-draw`): the specialist text-to-SVG models (SVGThinker, IntroSVG, SVGen, and
whatever else llama.cpp runs) answer a description with SVG code, which this checks and returns as a file-ready document.

Each model was trained on its own instruction wording, so a model's options carry it: `template` (the user turn; `{description}`,
`{width}` and `{height}` are filled in) and an optional `system`. Everything else is llama-server's options (model, ctx, args, build; see
runtimes/llama.py). Sampling that llama.cpp's chat endpoint takes but the llama runtime does not offer (`top_p`, `repeat_penalty`) is set
in options too; a model that loops on a long drawing needs `repeat_penalty` of about 1.05.

options (models.toml): template, system, max_tokens (default 6000), temperature (default 0.6), top_p, repeat_penalty.
params:
  prompt       what to draw, in words (required; `description` is the same)
  width, height  the picture's size in pixels (default 512 by 512); the SVG gets that viewBox when it names none
  palette      hex colours the drawing should keep to (a list); asked for in the prompt, not enforced here
  max_tokens, temperature, seed   override the model's own
  out          an .svg path to write (in an existing folder); by default nothing is written
Answer: {svg, valid, complete, problems, width, height, bytes, shapes, tokens_in, tokens_out, seconds, finish, out?, model}.
`valid` means usable: well-formed, drawing at least one shape, and nothing active or external in it. `problems` lists everything noted,
repairs included (a namespace or viewBox added, a cut-off drawing closed), so a valid drawing can still carry problems; `complete` is False
when the model's reply ended before `</svg>` and the drawing was closed for it. A reply with no `<svg>` at all fails the job; one with an SVG that is cut off or odd comes back repaired where that is
safe (closed at its last whole element, the namespace and viewBox added) with `problems` saying what was done or is still wrong."""

import functools
import hashlib
import os
import re
import xml.etree.ElementTree as ET

from stratamodels import gpu, settings
from stratamodels.runtimes import RunError, llama, sse

RUNTIME = "svg-draw"
PARAMS = {
    "prompt",
    "description",
    "width",
    "height",
    "palette",
    "max_tokens",
    "temperature",
    "seed",
    "out",
    "idle_timeout",
}
TEMPLATE = "Generate an SVG for the following description. Answer with the SVG code only.\n{description}"
SVG_NS = "http://www.w3.org/2000/svg"
SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text"}
FORBIDDEN = ("<script", "<foreignobject", "<iframe", "<!doctype", "<!entity")
# Active or external content: event handler attributes, javascript: and data:text/html links, and anything that fetches from outside.
ACTIVE = (
    (re.compile(r"""[\s"'/]on[a-z]+\s*=""", re.I), "an event handler attribute"),
    (re.compile(r"javascript\s*:", re.I), "a javascript: link"),
    (re.compile(r"data\s*:\s*text/html", re.I), "a data:text/html link"),
    (re.compile(r"""href\s*=\s*["']?\s*(?:https?:)?//""", re.I), "a link to an outside address"),
    (re.compile(r"url\(\s*[\"']?\s*(?:https?:)?//", re.I), "a paint from an outside address"),
)


def load(model, models_dir):
    handle = llama.load(model, models_dir)
    o = model.options
    handle["draw"] = {
        "template": o.get("template") or TEMPLATE,
        "system": o.get("system") or "",
        "max_tokens": int(o.get("max_tokens") or 6000),
        "temperature": float(o.get("temperature", 0.6)),
        "extra": {k: o[k] for k in ("top_p", "repeat_penalty") if o.get(k) is not None},
    }
    return handle


def unload(handle):
    llama.unload(handle)


def clean_reply(text):
    """The model's words without its thinking: a closed or unclosed <think> block, then any code fence markers."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.split("<think>", 1)[0]  # thinking that never closed: the reply ended inside it
    return text.replace("```svg", "").replace("```xml", "").replace("```", "")


def extract(text):
    """(svg, problems): the last drawing in `text`. A drawing cut off before `</svg>` is closed after its last whole element. Raises
    RunError when there is no `<svg` at all."""
    text = clean_reply(text)
    starts = [m.start() for m in re.finditer(r"<svg\b", text)]
    if not starts:
        raise RunError("the model's reply holds no <svg> drawing: " + text.strip()[:200].replace("\n", " "))
    body = text[starts[-1] :]
    problems = []
    end = body.rfind("</svg>")
    if end >= 0:
        return body[: end + len("</svg>")], problems
    problems.append("the drawing was cut off: closed after its last whole element")
    return close_open(body), problems


TAG = re.compile(r"<(/?)([A-Za-z][\w:.-]*)((?:[^<>\"']|\"[^\"]*\"|'[^']*')*?)(/?)>")


def close_open(body):
    """`body` cut off somewhere: kept up to the end of its last whole tag, with every element still open closed in reverse order
    (a half-written tag, or a closing tag cut in two, is dropped)."""
    stack = []
    end = 0
    for m in TAG.finditer(body):
        closing, name, _, selfclosed = m.groups()
        if closing:
            if name in stack:
                del stack[len(stack) - 1 - stack[::-1].index(name) :]
        elif not selfclosed:
            stack.append(name)
        end = m.end()
    return body[:end] + "".join(f"</{n}>" for n in reversed(stack))


def normalise(svg, width, height):
    """(svg, problems): well-formed, the namespace and viewBox present, nothing active or raster inside. Returns what could not be
    repaired as problems; the svg is returned as it is then."""
    problems = []
    lower = svg.lower()
    for bad in FORBIDDEN:
        if bad in lower:
            problems.append(f"contains {bad[1:]}")
    if re.search(r"<image\b[^>]*data:image", lower):
        problems.append("contains an embedded raster image")
    for pattern, what in ACTIVE:
        if pattern.search(svg):
            problems.append(f"contains {what}")
    head = re.match(r"<svg\b[^>]*>", svg)
    if head and "xmlns=" not in head.group(0):
        svg = svg.replace("<svg", f'<svg xmlns="{SVG_NS}"', 1)
        problems.append("namespace added")
    head = re.match(r"<svg\b[^>]*>", svg)
    if head and "viewbox" not in head.group(0).lower():
        w = re.search(r"""\bwidth=["']([\d.]+)(?:px)?["']""", head.group(0))
        h = re.search(r"""\bheight=["']([\d.]+)(?:px)?["']""", head.group(0))
        box = f"0 0 {w.group(1) if w else width} {h.group(1) if h else height}"
        svg = svg.replace("<svg", f'<svg viewBox="{box}"', 1)
        problems.append(f"viewBox {box} added")
    if problems and any(p.startswith("contains") for p in problems):
        return svg, problems  # not parsed: it holds something that must not be read
    try:
        ET.fromstring(svg)  # noqa: S314 - a DOCTYPE or ENTITY is refused above, so nothing expands
    except ET.ParseError as e:
        problems.append(f"not well-formed XML: {e}")
    return svg, problems


def shapes_in(svg):
    try:
        root = ET.fromstring(svg)  # noqa: S314 - same
    except ET.ParseError:
        return len(re.findall(r"<(?:rect|circle|ellipse|line|polyline|polygon|path|text)\b", svg))
    return sum(1 for el in root.iter() if el.tag.rsplit("}", 1)[-1] in SHAPES)


def _size(svg, width, height):
    head = re.match(r"<svg\b[^>]*>", svg)
    box = (
        re.search(r"""viewBox=["']\s*[-\d.]+[ ,]+[-\d.]+[ ,]+([\d.]+)[ ,]+([\d.]+)""", head.group(0), re.I)
        if head
        else None
    )
    return (float(box.group(1)), float(box.group(2))) if box else (width, height)


def prompt_for(handle, params):
    text = str(params.get("prompt") or params.get("description") or "").strip()
    if not text:
        raise RunError("give a prompt: what the picture shows")
    palette = params.get("palette") or []
    if palette:
        text += "\nUse only these colours: " + ", ".join(str(c) for c in palette) + "."
    w, h = _number(params, "width", 512, int) or 512, _number(params, "height", 512, int) or 512
    tpl = handle["draw"]["template"]
    return tpl.replace("{description}", text).replace("{width}", str(w)).replace("{height}", str(h)), w, h


def _number(params, key, default, kind):
    """params[key] as a number of `kind` (int or float), or `default` when absent; a RunError (the model stays loaded) when it is not one."""
    value = params.get(key)
    if value is None or value == "":
        return default
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise RunError(f"{key} must be a number, not {value!r}") from None


def run(handle, params, probe=gpu.query, post=None):
    unknown = sorted(set(params) - PARAMS)
    if unknown:
        raise RunError(f"unknown params: {', '.join(unknown)}; the params are {', '.join(sorted(PARAMS))}")
    out_path = None
    if params.get("out"):  # checked before the model is asked: a typo must not cost a whole generation
        out_path = os.path.abspath(str(params["out"]))
        if not os.path.isdir(os.path.dirname(out_path)):
            raise RunError(f"out: the folder {os.path.dirname(out_path)} does not exist")
    d = handle["draw"]
    prompt, w, h = prompt_for(handle, params)
    ask = {
        "prompt": prompt,
        "max_tokens": _number(params, "max_tokens", d["max_tokens"], int) or d["max_tokens"],
        "temperature": _number(params, "temperature", d["temperature"], float),
        "seed": _number(params, "seed", 0, int),
    }
    if d["system"]:
        ask["system"] = d["system"]
    extra = d["extra"]
    send = post
    if extra:  # the sampling llama.run does not offer is added to the request, with the idle timeout llama.run itself would use
        idle = sse.idle_timeout(params.get("idle_timeout"), handle.get("idle_timeout"), sse.LOCAL_IDLE_S)
        base = post or functools.partial(llama._post, idle_s=idle)
        send = lambda url, body: base(url, {**body, **extra})
    got = llama.run(handle, ask, probe=probe, post=send)
    svg, problems = extract(got["text"])
    complete = not any(p.startswith("the drawing was cut off") for p in problems)
    svg, more = normalise(svg, w, h)
    problems += more
    shapes = shapes_in(svg)
    if not shapes:
        problems.append("draws nothing: no shapes")
    width, height = _size(svg, w, h)
    hard = [p for p in problems if p.startswith(("contains", "not well-formed", "draws nothing"))]
    out = dict(
        svg=svg,
        valid=not hard,
        complete=complete,
        problems=problems,
        width=width,
        height=height,
        bytes=len(svg.encode()),
        shapes=shapes,
        tokens_in=got.get("tokens_in"),
        tokens_out=got.get("tokens_out"),
        seconds=got.get("seconds"),
        finish=got.get("finish"),
        model=got.get("model"),
    )
    if (
        not out_path and not hard
    ):  # kept by its content in the data folder, as vectorise's are: an eval's drawings are compared as pictures
        out_path = os.path.join(settings.data_dir(), "svgdraw", hashlib.sha256(svg.encode()).hexdigest()[:20] + ".svg")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            f.write(svg)
        out["out"] = out_path
        if not hard and out_path.endswith(".svg"):
            preview = _preview(svg, width, height, out_path[:-4] + ".png")
            if preview:
                out["path"] = (
                    preview  # the drawing as a picture: what people and model judges compare (evals.similarity reads `path`)
                )
    return out


def _preview(svg: str, width: int, height: int, dest: str) -> str | None:
    """The drawing rendered at its own size (at most 1024 px a side) as a PNG beside it, or None when it cannot be drawn."""
    try:
        from PIL import Image

        from stratamodels.runtimes import vectorise

        scale = min(1.0, 1024 / max(width, height, 1))
        Image.fromarray(vectorise.render(svg, max(1, round(width * scale)), max(1, round(height * scale)))).save(
            dest, optimize=False, compress_level=3
        )
    except Exception:
        return None
    return dest
