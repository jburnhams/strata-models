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
Answer: {svg, valid, problems (what is wrong with it, empty when valid), width, height, bytes, shapes, tokens_in, tokens_out, seconds,
finish, out?, model}. A reply with no `<svg>` at all fails the job; one with an SVG that is cut off or odd comes back repaired where that is
safe (closed at its last whole element, the namespace and viewBox added) with `problems` saying what was done or is still wrong."""

import os
import re
import xml.etree.ElementTree as ET

from stratamodels.runtimes import RunError, llama

RUNTIME = "svg-draw"
PARAMS = {"prompt", "description", "width", "height", "palette", "max_tokens", "temperature", "seed", "out"}
TEMPLATE = "Generate an SVG for the following description. Answer with the SVG code only.\n{description}"
SVG_NS = "http://www.w3.org/2000/svg"
SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text"}
FORBIDDEN = ("<script", "<foreignobject", "<iframe", "<!doctype", "<!entity")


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
        body = body[: end + len("</svg>")]
    else:
        cut = body.rfind(">")
        # the last "/>" or closing tag ends the last whole element; anything after it is a half-written one
        whole = max(body.rfind("/>"), body.rfind("</"))
        closing = body.find(">", whole) + 1 if whole >= 0 else cut + 1
        body = body[:closing] + "</svg>"
        problems.append("the drawing was cut off: closed after its last whole element")
    return body, problems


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
    head = re.match(r"<svg\b[^>]*>", svg)
    if head and "xmlns=" not in head.group(0):
        svg = svg.replace("<svg", f'<svg xmlns="{SVG_NS}"', 1)
        problems.append("namespace added")
    head = re.match(r"<svg\b[^>]*>", svg)
    if head and "viewbox" not in head.group(0).lower():
        w = re.search(r'\bwidth="([\d.]+)(?:px)?"', head.group(0))
        h = re.search(r'\bheight="([\d.]+)(?:px)?"', head.group(0))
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
    box = re.search(r'viewBox="\s*[-\d.]+[ ,]+[-\d.]+[ ,]+([\d.]+)[ ,]+([\d.]+)', head.group(0), re.I) if head else None
    return (float(box.group(1)), float(box.group(2))) if box else (width, height)


def prompt_for(handle, params):
    text = str(params.get("prompt") or params.get("description") or "").strip()
    if not text:
        raise RunError("give a prompt: what the picture shows")
    palette = params.get("palette") or []
    if palette:
        text += "\nUse only these colours: " + ", ".join(str(c) for c in palette) + "."
    w, h = int(params.get("width") or 512), int(params.get("height") or 512)
    tpl = handle["draw"]["template"]
    return tpl.replace("{description}", text).replace("{width}", str(w)).replace("{height}", str(h)), w, h


def run(handle, params, probe=None, post=None):
    unknown = sorted(set(params) - PARAMS)
    if unknown:
        raise RunError(f"unknown params: {', '.join(unknown)}; the params are {', '.join(sorted(PARAMS))}")
    d = handle["draw"]
    prompt, w, h = prompt_for(handle, params)
    ask = {
        "prompt": prompt,
        "max_tokens": int(params.get("max_tokens") or d["max_tokens"]),
        "temperature": float(params.get("temperature", d["temperature"])),
        "seed": int(params.get("seed", 0)),
    }
    if d["system"]:
        ask["system"] = d["system"]
    extra = d["extra"]
    send = post or llama._post
    got = llama.run(handle, ask, post=(lambda url, body: send(url, {**body, **extra})) if extra else post)
    svg, problems = extract(got["text"])
    svg, more = normalise(svg, w, h)
    problems += more
    width, height = _size(svg, w, h)
    hard = [p for p in problems if p.startswith(("contains", "not well-formed"))]
    out = dict(
        svg=svg,
        valid=not hard,
        problems=problems,
        width=width,
        height=height,
        bytes=len(svg.encode()),
        shapes=shapes_in(svg),
        tokens_in=got.get("tokens_in"),
        tokens_out=got.get("tokens_out"),
        seconds=got.get("seconds"),
        finish=got.get("finish"),
        model=got.get("model"),
    )
    if params.get("out"):
        path = os.path.abspath(str(params["out"]))
        if not os.path.isdir(os.path.dirname(path)):
            raise RunError(f"out: the folder {os.path.dirname(path)} does not exist")
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        out["out"] = path
    return out
