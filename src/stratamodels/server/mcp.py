"""Streamable HTTP Model Context Protocol (MCP) endpoint (`POST /mcp`) for strata-models.

Exposes strata-models' specialist models (vectorisation, image-kind classification, model discovery) over
JSON-RPC 2.0 Streamable HTTP so external agent runtimes (like strata-agent's Keel Core) can call domain
models without hosting ML weights or domain tools themselves.

Follows prompts/agent-design/ (tools.md, artifacts.md, formats.md):
- Tool results ALWAYS return a single `TextContent` block (block zero) with scannable XML-attributed facts
  and `<artifact .../>` URI/path stubs (never `structuredContent` or `resource_link`).
- Tool execution errors return `isError: true` with actionable recovery instructions (never JSON-RPC
  protocol errors for domain/parameter/job failures).
- Lenient when intent is unambiguous (`image` or `path` alias, flat or nested vectorise params), strict
  with resubmittable error messages otherwise.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import urlparse
from xml.sax.saxutils import escape as _xml_escape

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from stratamodels import __version__
from stratamodels.registry import RegistryError
from stratamodels.scheduler import QueueError, Scheduler

PROTOCOL_VERSION = "2025-03-26"
MAX_WAIT_S = 60.0
DEFAULT_TIMEOUT_S = 300.0
INLINE_SVG_LIMIT = 32 * 1024

_VECTORISE_PARAM_KEYS = (
    "engine",
    "scale",
    "threshold",
    "levels",
    "colour",
    "vivid",
    "turdsize",
    "alphamax",
    "opttolerance",
    "colours",
    "speckle",
    "refine",
    "max_tokens",
    "max_length",
    "background",
    "context",
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_models",
        "description": (
            "List models registered in strata-models, optionally filtered by role (e.g. 'vectorise', "
            "'image-kind', 'chat'). Shows model key, runtime, roles, VRAM, resident state, and description."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "description": "Optional role filter (e.g. 'vectorise', 'image-kind'). Omit to list all models.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "vectorise_image",
        "description": (
            "Vectorise a raster image file into an SVG using a strata-models 'vectorise' model "
            "(potrace, potrace-tones, vtracer, lines-colour, vectorise-starvector-1b, or an LLM vectoriser). "
            "Returns XML-attributed metrics and <artifact> path stubs for the generated SVG and rendered PNG preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Absolute path to the raster image file on disk (alias: 'path').",
                },
                "path": {
                    "type": "string",
                    "description": "Alias for 'image': absolute path to the raster image file on disk.",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Optional strata-models model key for the 'vectorise' role "
                        "(e.g. 'vectorise-potrace', 'vectorise-vtracer', 'vectorise-starvector-1b'). "
                        "Defaults to the role's configured default model."
                    ),
                },
                "out": {
                    "type": "string",
                    "description": "Optional output .svg file path in an existing directory.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional extra vectorise parameters (e.g. threshold, scale, levels, colours, "
                        "turdsize, alphamax, opttolerance, background, max_length). Flat top-level keys "
                        "for these parameters are also accepted."
                    ),
                },
                "include_svg": {
                    "type": "boolean",
                    "description": (
                        "If true and the SVG is <= 32 KB, include the raw SVG inline after the artifact stubs. "
                        "Default false to keep context compact."
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": "Max seconds to wait for the job (default 300).",
                },
            },
            "additionalProperties": True,
        },
    },
    {
        "name": "classify_image_kind",
        "description": (
            "Classify an image's kind (engraving, woodcut, halftone, hand-coloured plate, photo, etc.), "
            "group ('illustration', 'photo', 'other'), and whether it is line art suitable for vectorisation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Absolute path to the image file on disk (alias: 'path').",
                },
                "path": {
                    "type": "string",
                    "description": "Alias for 'image': absolute path to the image file on disk.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional strata-models model key for the 'image-kind' role.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Max seconds to wait for the job (default 120).",
                },
            },
            "additionalProperties": False,
        },
    },
]


def _attr(value: Any) -> str:
    return _xml_escape(str(value), {'"': "&quot;"})


def _tool_ok(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_err(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _rpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _role_models(s: Scheduler, role: str) -> list[str]:
    return sorted(k for k, m in s.registry.models.items() if role in m.roles)


def _run_and_wait(
    s: Scheduler,
    role: str,
    params: dict[str, Any],
    *,
    model: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, str | None]:
    if model is not None:
        valid = _role_models(s, role)
        if model not in valid:
            avail = ", ".join(valid) if valid else "(none registered)"
            return None, f"Unknown model {model!r} for role {role!r}. Available models: {avail}."
    try:
        job = s.submit(role, params, "mcp", "high", model)
    except (RegistryError, QueueError) as exc:
        return None, f"Could not submit {role!r} job: {exc}"
    end = time.monotonic() + max(float(timeout), 0.0)
    while True:
        job = s.wait(job["id"], min(MAX_WAIT_S, max(end - time.monotonic(), 0.0)))
        if job["status"] in ("done", "failed", "cancelled") or time.monotonic() >= end:
            break
    if job["status"] == "done":
        return job, None
    if job["status"] == "failed":
        return None, f"Job #{job['id']} ({job.get('model')}) failed: {job.get('error') or 'unknown error'}"
    if job["status"] == "cancelled":
        return None, f"Job #{job['id']} ({job.get('model')}) was cancelled."
    return None, (
        f"Job #{job['id']} ({job.get('model')}) timed out after {timeout:g}s "
        f"(still {job['status']}); retry with a larger timeout or poll GET /api/jobs/{job['id']}."
    )


def _handle_list_models(s: Scheduler, args: dict[str, Any]) -> dict[str, Any]:
    role = args.get("role")
    if role is not None and not isinstance(role, str):
        return _tool_err("Parameter 'role' must be a string (e.g. 'vectorise', 'image-kind').")
    role_filter = role.strip() if isinstance(role, str) and role.strip() else None
    models = sorted(s.registry.models.values(), key=lambda m: m.key)
    if role_filter:
        models = [m for m in models if role_filter in m.roles]
    if not models:
        roles = ", ".join(sorted(s.registry.roles)) or "(none)"
        return _tool_ok(
            f'<models count="0" role="{_attr(role_filter or "*")}">\n'
            f"No models found. Registered roles: {roles}\n"
            "</models>"
        )
    role_default = s.registry.roles[role_filter].model if role_filter and role_filter in s.registry.roles else None
    lines = [
        f'<models count="{len(models)}" role="{_attr(role_filter or "*")}"'
        + (f' default="{_attr(role_default)}"' if role_default else "")
        + ">"
    ]
    for m in models:
        resident = "true" if m.key in s.resident else "false"
        roles_str = ",".join(m.roles)
        lines.append(
            f'  <model key="{_attr(m.key)}" runtime="{_attr(m.runtime)}" roles="{_attr(roles_str)}" '
            f'vram_gb="{m.vram_gb:g}" resident="{resident}">{_xml_escape(m.name)}</model>'
        )
    lines.append("</models>")
    return _tool_ok("\n".join(lines))


def _handle_vectorise_image(s: Scheduler, args: dict[str, Any]) -> dict[str, Any]:
    image = args.get("image") or args.get("path")
    if not isinstance(image, str) or not image.strip():
        return _tool_err("Missing required parameter 'image' (absolute path to a raster image file).")
    image = image.strip()
    if not os.path.isfile(image):
        return _tool_err(f"Image file not found: {image!r}. Pass an existing absolute file path.")

    model = args.get("model")
    if model is not None and not isinstance(model, str):
        return _tool_err("Parameter 'model' must be a string model key (call list_models with role='vectorise').")
    model = model.strip() if isinstance(model, str) and model.strip() else None

    timeout = args.get("timeout", DEFAULT_TIMEOUT_S)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        return _tool_err("Parameter 'timeout' must be a positive number of seconds.")

    params: dict[str, Any] = {}
    nested = args.get("params")
    if nested is not None:
        if not isinstance(nested, dict):
            return _tool_err("Parameter 'params' must be a JSON object of vectorise options.")
        params.update(nested)
    for k in _VECTORISE_PARAM_KEYS:
        if k in args and args[k] is not None:
            params[k] = args[k]
    params["image"] = image
    out_path = args.get("out")
    if out_path is not None:
        if not isinstance(out_path, str) or not out_path.strip():
            return _tool_err("Parameter 'out' must be a non-empty .svg file path.")
        params["out"] = out_path.strip()

    include_svg = bool(args.get("include_svg", False))

    job, err = _run_and_wait(s, "vectorise", params, model=model, timeout=float(timeout))
    if err or job is None:
        return _tool_err(err or "vectorise job failed")

    res = job.get("result") or {}
    used_model = job.get("model") or model or ""
    engine = res.get("engine") or ""
    width = res.get("width", "")
    height = res.get("height", "")
    nbytes = res.get("bytes", "")
    paths = res.get("paths", "")
    nodes = res.get("nodes", "")
    seconds = res.get("seconds", "")
    svg_path = res.get("out") or ""
    png_path = res.get("path") or ""

    lines = [
        f'<vectorise job="{job["id"]}" model="{_attr(used_model)}" engine="{_attr(engine)}" '
        f'width="{_attr(width)}" height="{_attr(height)}" bytes="{_attr(nbytes)}" '
        f'paths="{_attr(paths)}" nodes="{_attr(nodes)}" seconds="{_attr(seconds)}">'
    ]
    if svg_path:
        lines.append(f'  <artifact kind="svg" path="{_attr(svg_path)}" bytes="{_attr(nbytes)}" />')
    if png_path:
        lines.append(
            f'  <artifact kind="image" path="{_attr(png_path)}" width="{_attr(width)}" height="{_attr(height)}" />'
        )
    if include_svg:
        svg_text = res.get("svg")
        if isinstance(svg_text, str) and len(svg_text.encode("utf-8")) <= INLINE_SVG_LIMIT:
            lines.append("  <svg_inline>")
            lines.append(svg_text)
            lines.append("  </svg_inline>")
        else:
            lines.append(
                f"  <note>Inline SVG omitted (exceeds {INLINE_SVG_LIMIT} bytes); read from artifact path.</note>"
            )
    lines.append("</vectorise>")
    return _tool_ok("\n".join(lines))


def _handle_classify_image_kind(s: Scheduler, args: dict[str, Any]) -> dict[str, Any]:
    image = args.get("image") or args.get("path")
    if not isinstance(image, str) or not image.strip():
        return _tool_err("Missing required parameter 'image' (absolute path to an image file).")
    image = image.strip()
    if not os.path.isfile(image):
        return _tool_err(f"Image file not found: {image!r}. Pass an existing absolute file path.")

    model = args.get("model")
    if model is not None and not isinstance(model, str):
        return _tool_err("Parameter 'model' must be a string model key (call list_models with role='image-kind').")
    model = model.strip() if isinstance(model, str) and model.strip() else None

    timeout = args.get("timeout", 120.0)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        return _tool_err("Parameter 'timeout' must be a positive number of seconds.")

    job, err = _run_and_wait(s, "image-kind", {"image": image}, model=model, timeout=float(timeout))
    if err or job is None:
        return _tool_err(err or "image-kind job failed")

    res = job.get("result") or {}
    used_model = job.get("model") or model or ""
    attrs = [
        f'job="{job["id"]}"',
        f'model="{_attr(used_model)}"',
        f'kind="{_attr(res.get("kind", ""))}"',
        f'group="{_attr(res.get("group", ""))}"',
    ]
    if "line_art" in res:
        attrs.append(f'line_art="{str(bool(res["line_art"])).lower()}"')
    if res.get("confidence") is not None:
        attrs.append(f'confidence="{_attr(res["confidence"])}"')
    if res.get("seconds") is not None:
        attrs.append(f'seconds="{_attr(res["seconds"])}"')
    return _tool_ok(f"<image_kind {' '.join(attrs)} />")


def _dispatch_tool(s: Scheduler, name: str, arguments: Any) -> dict[str, Any]:
    if arguments is None:
        args: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        return _tool_err("Tool arguments must be a JSON object.")

    if name == "list_models":
        return _handle_list_models(s, args)
    if name == "vectorise_image":
        return _handle_vectorise_image(s, args)
    if name == "classify_image_kind":
        return _handle_classify_image_kind(s, args)
    known = ", ".join(t["name"] for t in TOOLS)
    return _tool_err(f"Unknown tool {name!r}. Available tools: {known}.")


_ALLOWED_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _origin_allowed(origin: str | None) -> bool:
    """Validate browser Origin against local loopback hosts per MCP Streamable HTTP security requirements."""
    if not origin:
        return True
    parsed = urlparse(origin.strip())
    return parsed.scheme in ("http", "https") and parsed.hostname in _ALLOWED_ORIGIN_HOSTS


def mount(app: FastAPI, scheduler: Scheduler) -> None:
    """Mount the Streamable HTTP MCP JSON-RPC 2.0 endpoint at POST /mcp."""

    @app.post("/mcp")
    async def post_mcp(request: Request):
        origin = request.headers.get("origin")
        if not _origin_allowed(origin):
            return JSONResponse(
                status_code=403,
                content=_rpc_err(None, -32000, f"Forbidden Origin: {origin!r}. Only localhost origins are allowed."),
            )

        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return JSONResponse(
                status_code=415,
                content=_rpc_err(None, -32700, "Unsupported Media Type: expected 'application/json'."),
            )

        raw = await request.body()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse(status_code=400, content=_rpc_err(None, -32700, f"Parse error: {exc}"))

        if (
            not isinstance(payload, dict)
            or payload.get("jsonrpc") != "2.0"
            or not isinstance(payload.get("method"), str)
        ):
            req_id = payload.get("id") if isinstance(payload, dict) else None
            return JSONResponse(
                status_code=400,
                content=_rpc_err(req_id, -32600, "Invalid JSON-RPC 2.0 request object."),
            )

        method = payload["method"]
        req_id = payload.get("id")
        raw_params = payload.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        # Notifications (no id) get 202 Accepted with empty body per Streamable HTTP spec.
        if "id" not in payload or req_id is None:
            return Response(status_code=202)

        if method == "initialize":
            client_ver = params.get("protocolVersion")
            ver = client_ver if isinstance(client_ver, str) and client_ver else PROTOCOL_VERSION
            return JSONResponse(
                content=_rpc_ok(
                    req_id,
                    {
                        "protocolVersion": ver,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "strata-models", "version": __version__},
                    },
                )
            )

        if method == "ping":
            return JSONResponse(content=_rpc_ok(req_id, {}))

        if method == "tools/list":
            return JSONResponse(content=_rpc_ok(req_id, {"tools": TOOLS}))

        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name.strip():
                return JSONResponse(content=_rpc_err(req_id, -32602, "tools/call requires string 'name'."))
            result = await run_in_threadpool(_dispatch_tool, scheduler, name.strip(), params.get("arguments"))
            return JSONResponse(content=_rpc_ok(req_id, result))

        return JSONResponse(content=_rpc_err(req_id, -32601, f"Method not found: {method!r}"))
