"""Streamable HTTP Model Context Protocol (MCP) endpoint (`POST /mcp`) for strata-models.

Delegates MCP `2026-07-28` transport, `Origin`/`Content-Type` security guards, and the
`io.modelcontextprotocol/tasks` extension to `strata_python.mcp.McpServer`.

Long-running model tools (`vectorise_image`, `classify_image_kind`) advertise `execution.taskSupport = "optional"`
and map MCP Tasks 1-to-1 onto `Scheduler` jobs (`taskId = "job-<id>"`):
- Task-augmented `tools/call` submits the job and returns a `resultType: "task"` handle immediately (no blocked
  HTTP connection during slow StarVector-1B or LLM vectorise runs).
- `tasks/get` and `tasks/result` read the job from `Scheduler.store` and format the single-`TextContent` XML +
  `<artifact>` stub response.
- `tasks/list` lists recent `app="mcp"` jobs, and `tasks/cancel` calls `Scheduler.cancel(job_id)`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from fastapi import FastAPI
from strata_python.mcp import McpServer, McpTask, TaskStatus, tool_err, tool_ok

from stratamodels import __version__, settings
from stratamodels.registry import RegistryError
from stratamodels.scheduler import QueueError, Scheduler
from stratamodels.server import mcp_svg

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

_LIST_MODELS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "role": {
            "type": "string",
            "description": "Optional role filter (e.g. 'vectorise', 'image-kind'). Omit to list all models.",
        },
    },
    "additionalProperties": False,
}

_VECTORISE_SCHEMA: dict[str, Any] = {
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
            "description": "Max seconds to wait for synchronous execution (default 300).",
        },
    },
    "additionalProperties": True,
}

_CLASSIFY_SCHEMA: dict[str, Any] = {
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
            "description": "Max seconds to wait for synchronous execution (default 120).",
        },
    },
    "additionalProperties": False,
}

OCR_TEXT_LIMIT = 8192

_OCR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string",
            "description": "Absolute path to the page image file on disk (alias: 'path').",
        },
        "path": {
            "type": "string",
            "description": "Alias for 'image': absolute path to the page image file on disk.",
        },
        "model": {
            "type": "string",
            "description": "Optional strata-models model key for the 'ocr' role (default: tesseract-eng).",
        },
        "clean": {
            "type": "string",
            "description": "Optional comma-separated page-cleaning pipeline (e.g. 'flatten,contrast,upscale').",
        },
        "lang": {
            "type": "string",
            "description": "Optional language override (e.g. 'eng', 'eng+fra').",
        },
        "psm": {
            "type": "integer",
            "description": "Optional Tesseract page segmentation mode (e.g. 3=auto, 6=single block, 11=sparse).",
        },
        "timeout": {
            "type": "number",
            "description": "Max seconds to wait for synchronous execution (default 120).",
        },
    },
    "additionalProperties": False,
}

_DESCRIBE_SCHEMA: dict[str, Any] = {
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
        "prompt": {
            "type": "string",
            "description": "Question or instruction for the vision-language model.",
        },
        "model": {
            "type": "string",
            "description": "Optional strata-models model key for the 'vision-language' role.",
        },
        "max_tokens": {
            "type": "integer",
            "description": "Optional max output tokens (default 512).",
        },
        "timeout": {
            "type": "number",
            "description": "Max seconds to wait for synchronous execution (default 180).",
        },
    },
    "required": ["prompt"],
    "additionalProperties": False,
}


def _attr(value: Any) -> str:
    return _xml_escape(str(value), {'"': "&quot;"})


def _role_models(s: Scheduler, role: str) -> list[str]:
    return sorted(k for k, m in s.registry.models.items() if role in m.roles)


def _format_vectorise_result(job: dict[str, Any], *, include_svg: bool = False) -> dict[str, Any]:
    res = job.get("result") or {}
    used_model = job.get("model") or ""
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
    return tool_ok("\n".join(lines))


def _format_classify_result(job: dict[str, Any]) -> dict[str, Any]:
    res = job.get("result") or {}
    used_model = job.get("model") or ""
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
    return tool_ok(f"<image_kind {' '.join(attrs)} />")


def _truncate_xml_utf8(text: str, max_bytes: int) -> tuple[str, bool, int]:
    """XML-escape text and truncate to at most `max_bytes` UTF-8 bytes without splitting characters or entities."""
    escaped_full = _xml_escape(text)
    full_bytes = len(escaped_full.encode("utf-8"))
    if full_bytes <= max_bytes:
        return escaped_full, False, full_bytes
    pieces: list[str] = []
    used = 0
    for ch in text:
        esc = _xml_escape(ch)
        nb = len(esc.encode("utf-8"))
        if used + nb > max_bytes:
            break
        pieces.append(esc)
        used += nb
    return "".join(pieces), True, full_bytes


def _format_ocr_result(job: dict[str, Any]) -> dict[str, Any]:
    res = job.get("result") or {}
    used_model = job.get("model") or ""
    lines_list = res.get("lines") or []
    blocks_list = res.get("blocks") or []
    attrs = [
        f'job="{job["id"]}"',
        f'model="{_attr(used_model)}"',
        f'lines="{len(lines_list)}"',
        f'blocks="{len(blocks_list)}"',
    ]
    for key in ("engine", "lang", "width", "height", "seconds"):
        if res.get(key) is not None:
            attrs.append(f'{key}="{_attr(res[key])}"')
    raw_text = str(res.get("text") or "").strip()
    escaped, truncated, total_bytes = _truncate_xml_utf8(raw_text, OCR_TEXT_LIMIT)
    out = [f"<ocr {' '.join(attrs)}>", f"  <text>{escaped}</text>"]
    if truncated:
        out.append(f"  <note>OCR text truncated to {OCR_TEXT_LIMIT} of {total_bytes} UTF-8 bytes.</note>")
    out.append("</ocr>")
    return tool_ok("\n".join(out))


def _format_describe_result(job: dict[str, Any]) -> dict[str, Any]:
    res = job.get("result") or {}
    used_model = job.get("model") or ""
    attrs = [f'job="{job["id"]}"', f'model="{_attr(used_model)}"']
    if res.get("seconds") is not None:
        attrs.append(f'seconds="{_attr(res["seconds"])}"')
    text = str(res.get("text") or res.get("answer") or res.get("content") or "").strip()
    return tool_ok(f"<vision_language {' '.join(attrs)}>\n{_xml_escape(text)}\n</vision_language>")


def _format_job_result(job: dict[str, Any], *, include_svg: bool = False) -> dict[str, Any]:
    if job["status"] == "failed":
        return tool_err(f"Job #{job['id']} ({job.get('model')}) failed: {job.get('error') or 'unknown error'}")
    if job["status"] == "cancelled":
        return tool_err(f"Job #{job['id']} ({job.get('model')}) was cancelled.")
    role = job.get("role")
    if role == "vectorise":
        return _format_vectorise_result(job, include_svg=include_svg)
    if role == "image-kind":
        return _format_classify_result(job)
    if role == "ocr":
        return _format_ocr_result(job)
    if role == "vision-language":
        return _format_describe_result(job)
    return tool_ok(str(job.get("result") or {}))


def _parse_vectorise_args(
    s: Scheduler, args: dict[str, Any]
) -> tuple[dict[str, Any], str | None, float, bool, str | None]:
    image = args.get("image") or args.get("path")
    if not isinstance(image, str) or not image.strip():
        return (
            {},
            None,
            DEFAULT_TIMEOUT_S,
            False,
            "Missing required parameter 'image' (absolute path to a raster image file).",
        )
    image = image.strip()
    if not os.path.isfile(image):
        return (
            {},
            None,
            DEFAULT_TIMEOUT_S,
            False,
            f"Image file not found: {image!r}. Pass an existing absolute file path.",
        )

    model = args.get("model")
    if model is not None and not isinstance(model, str):
        return (
            {},
            None,
            DEFAULT_TIMEOUT_S,
            False,
            "Parameter 'model' must be a string model key (call list_models with role='vectorise').",
        )
    model = model.strip() if isinstance(model, str) and model.strip() else None
    if model is not None:
        valid = _role_models(s, "vectorise")
        if model not in valid:
            avail = ", ".join(valid) if valid else "(none registered)"
            return (
                {},
                None,
                DEFAULT_TIMEOUT_S,
                False,
                f"Unknown model {model!r} for role 'vectorise'. Available models: {avail}.",
            )

    timeout = args.get("timeout", DEFAULT_TIMEOUT_S)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        return {}, None, DEFAULT_TIMEOUT_S, False, "Parameter 'timeout' must be a positive number of seconds."

    params: dict[str, Any] = {}
    nested = args.get("params")
    if nested is not None:
        if not isinstance(nested, dict):
            return {}, None, DEFAULT_TIMEOUT_S, False, "Parameter 'params' must be a JSON object of vectorise options."
        params.update(nested)
    for k in _VECTORISE_PARAM_KEYS:
        if k in args and args[k] is not None:
            params[k] = args[k]
    params["image"] = image
    out_path = args.get("out")
    if out_path is not None:
        if not isinstance(out_path, str) or not out_path.strip():
            return {}, None, DEFAULT_TIMEOUT_S, False, "Parameter 'out' must be a non-empty .svg file path."
        params["out"] = out_path.strip()

    return params, model, float(timeout), bool(args.get("include_svg", False)), None


def _parse_image_role_args(
    s: Scheduler, args: dict[str, Any], *, role: str, default_timeout: float
) -> tuple[dict[str, Any], str | None, float, str | None]:
    image = args.get("image") or args.get("path")
    if not isinstance(image, str) or not image.strip():
        return {}, None, default_timeout, "Missing required parameter 'image' (absolute path to an image file)."
    image = image.strip()
    if not os.path.isfile(image):
        return {}, None, default_timeout, f"Image file not found: {image!r}. Pass an existing absolute file path."

    model = args.get("model")
    if model is not None and not isinstance(model, str):
        return (
            {},
            None,
            default_timeout,
            f"Parameter 'model' must be a string model key (call list_models with role={role!r}).",
        )
    model = model.strip() if isinstance(model, str) and model.strip() else None
    if model is not None:
        valid = _role_models(s, role)
        if model not in valid:
            avail = ", ".join(valid) if valid else "(none registered)"
            return {}, None, default_timeout, f"Unknown model {model!r} for role {role!r}. Available models: {avail}."

    timeout = args.get("timeout", default_timeout)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        return {}, None, default_timeout, "Parameter 'timeout' must be a positive number of seconds."

    return {"image": image}, model, float(timeout), None


def _parse_classify_args(s: Scheduler, args: dict[str, Any]) -> tuple[dict[str, Any], str | None, float, str | None]:
    return _parse_image_role_args(s, args, role="image-kind", default_timeout=120.0)


def _parse_ocr_args(s: Scheduler, args: dict[str, Any]) -> tuple[dict[str, Any], str | None, float, str | None]:
    params, model, timeout, err = _parse_image_role_args(s, args, role="ocr", default_timeout=120.0)
    if err:
        return {}, None, timeout, err
    for key in ("clean", "lang"):
        val = args.get(key)
        if val is not None:
            if not isinstance(val, str) or not val.strip():
                return {}, None, timeout, f"Parameter {key!r} must be a non-empty string."
            params[key] = val.strip()
    psm = args.get("psm")
    if psm is not None:
        if not isinstance(psm, int) or isinstance(psm, bool) or psm < 0:
            return {}, None, timeout, "Parameter 'psm' must be a non-negative integer."
        params["psm"] = psm
    target_key = model or (s.registry.roles["ocr"].model if "ocr" in s.registry.roles else None)
    target = s.registry.models.get(target_key) if target_key else None
    if target is not None and "vision-language" in target.roles:
        params.setdefault("prompt", "Transcribe all visible text in this image verbatim, preserving line breaks.")
    return params, model, timeout, None


def _parse_describe_args(s: Scheduler, args: dict[str, Any]) -> tuple[dict[str, Any], str | None, float, str | None]:
    params, model, timeout, err = _parse_image_role_args(s, args, role="vision-language", default_timeout=180.0)
    if err:
        return {}, None, timeout, err
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return {}, None, timeout, "Missing required parameter 'prompt' (question or instruction for the vision model)."
    params["prompt"] = prompt.strip()
    max_tokens = args.get("max_tokens")
    if max_tokens is not None:
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            return {}, None, timeout, "Parameter 'max_tokens' must be a positive integer."
        params["max_tokens"] = max_tokens
    else:
        params["max_tokens"] = 512
    return params, model, timeout, None


def _wait_for_job(s: Scheduler, job: dict[str, Any], timeout: float) -> tuple[dict[str, Any] | None, str | None]:
    end = time.monotonic() + max(float(timeout), 0.0)
    while True:
        job = s.wait(job["id"], min(MAX_WAIT_S, max(end - time.monotonic(), 0.0)))
        if job["status"] in ("done", "failed", "cancelled") or time.monotonic() >= end:
            break
    if job["status"] in ("done", "failed", "cancelled"):
        return job, None
    return None, (
        f"Job #{job['id']} ({job.get('model')}) timed out after {timeout:g}s "
        f"(still {job['status']}); retry with a larger timeout or poll GET /api/jobs/{job['id']}."
    )


def _job_id_from_task_id(task_id: str) -> int | None:
    if not task_id.startswith("job-"):
        return None
    raw = task_id[4:]
    return int(raw) if raw.isdigit() else None


def _job_to_task(
    job: dict[str, Any],
    *,
    include_svg: bool = False,
    ttl_ms: int | None = None,
    include_result: bool = True,
) -> McpTask:
    st = str(job.get("status") or "queued")
    status_map: dict[str, TaskStatus] = {
        "queued": "working",
        "running": "working",
        "done": "completed",
        "failed": "failed",
        "cancelled": "cancelled",
    }
    mcp_status: TaskStatus = status_map.get(st, "working")
    result: dict[str, Any] | None = None
    status_msg: str | None = None
    if mcp_status == "completed":
        if include_result:
            result = _format_job_result(job, include_svg=include_svg)
    elif mcp_status == "failed":
        status_msg = str(job.get("error") or "job failed")
        if include_result:
            result = _format_job_result(job, include_svg=include_svg)
    elif mcp_status == "working":
        status_msg = f"Job #{job['id']} ({job.get('model')}) is {st}."
    return McpTask(
        task_id=f"job-{job['id']}",
        status=mcp_status,
        ttl=ttl_ms,
        poll_interval=1000 if job.get("role") == "vectorise" else 500,
        status_message=status_msg,
        result=result,
    )


def mount(app: FastAPI, scheduler: Scheduler) -> None:
    """Mount the Streamable HTTP MCP 2026-07-28 endpoint (`POST /mcp`) backed by `Scheduler` + MCP Tasks."""
    s = scheduler
    srv = McpServer(name="strata-models", version=__version__)
    # Per-job MCP display options (e.g. include_svg) kept in memory for active MCP task polling.
    task_meta: dict[int, tuple[bool, int]] = {}
    # judge_svg task jobs (job id -> judge task name): their results are formatted as <svg_judge>, not as plain vision-language text.
    judge_tasks: dict[int, str] = {}
    # Retrievable handles for task-mode calls that failed validation/submission before creating a Scheduler job.
    failed_tasks: dict[str, McpTask] = {}
    failed_seq = 0

    def _record_failed_task(msg: str, ttl_ms: int) -> McpTask:
        nonlocal failed_seq
        failed_seq += 1
        tid = f"err-{failed_seq}"
        task = McpTask(task_id=tid, status="failed", ttl=ttl_ms, status_message=msg, result=tool_err(msg))
        failed_tasks[tid] = task
        if len(failed_tasks) > 200:
            oldest = next(iter(failed_tasks))
            del failed_tasks[oldest]
        return task

    def _list_models(args: dict[str, Any]) -> dict[str, Any]:
        role = args.get("role")
        if role is not None and not isinstance(role, str):
            return tool_err("Parameter 'role' must be a string (e.g. 'vectorise', 'image-kind').")
        role_filter = role.strip() if isinstance(role, str) and role.strip() else None
        models = sorted(s.registry.models.values(), key=lambda m: m.key)
        if role_filter:
            models = [m for m in models if role_filter in m.roles]
        if not models:
            roles = ", ".join(sorted(s.registry.roles)) or "(none)"
            return tool_ok(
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
        return tool_ok("\n".join(lines))

    def _vectorise_sync(args: dict[str, Any]) -> dict[str, Any]:
        params, model, timeout, include_svg, err = _parse_vectorise_args(s, args)
        if err:
            return tool_err(err)
        try:
            job = s.submit("vectorise", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return tool_err(f"Could not submit 'vectorise' job: {exc}")
        done, wait_err = _wait_for_job(s, job, timeout)
        if wait_err or done is None:
            return tool_err(wait_err or "vectorise job failed")
        return _format_job_result(done, include_svg=include_svg)

    def _vectorise_start_task(args: dict[str, Any], ttl_ms: int) -> McpTask:
        params, model, _timeout, include_svg, err = _parse_vectorise_args(s, args)
        if err:
            return _record_failed_task(err, ttl_ms)
        try:
            job = s.submit("vectorise", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return _record_failed_task(f"Could not submit 'vectorise' job: {exc}", ttl_ms)
        task_meta[job["id"]] = (include_svg, ttl_ms)
        return _job_to_task(job, include_svg=include_svg, ttl_ms=ttl_ms)

    def _classify_sync(args: dict[str, Any]) -> dict[str, Any]:
        params, model, timeout, err = _parse_classify_args(s, args)
        if err:
            return tool_err(err)
        try:
            job = s.submit("image-kind", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return tool_err(f"Could not submit 'image-kind' job: {exc}")
        done, wait_err = _wait_for_job(s, job, timeout)
        if wait_err or done is None:
            return tool_err(wait_err or "image-kind job failed")
        return _format_job_result(done)

    def _classify_start_task(args: dict[str, Any], ttl_ms: int) -> McpTask:
        params, model, _timeout, err = _parse_classify_args(s, args)
        if err:
            return _record_failed_task(err, ttl_ms)
        try:
            job = s.submit("image-kind", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return _record_failed_task(f"Could not submit 'image-kind' job: {exc}", ttl_ms)
        task_meta[job["id"]] = (False, ttl_ms)
        return _job_to_task(job, ttl_ms=ttl_ms)

    def _job_include_svg(job: dict[str, Any]) -> bool:
        jid = job["id"]
        return task_meta[jid][0] if jid in task_meta else False

    def _get_task(task_id: str) -> McpTask | None:
        if task_id in failed_tasks:
            return failed_tasks[task_id]
        jid = _job_id_from_task_id(task_id)
        if jid is None:
            return None
        job = s.store.get(jid)
        if job is None:
            return None
        ttl_ms = task_meta[jid][1] if jid in task_meta else None
        return _job_to_task(job, include_svg=_job_include_svg(job), ttl_ms=ttl_ms)

    def _get_task_result(task_id: str) -> dict[str, Any] | None:
        if task_id in failed_tasks:
            return failed_tasks[task_id].result
        jid = _job_id_from_task_id(task_id)
        if jid is None:
            return None
        job = s.store.get(jid)
        if job is None or job["status"] not in ("done", "failed", "cancelled"):
            return None
        if jid in judge_tasks and job["status"] == "done":
            return mcp_svg.format_judge_svg_result(job, task=judge_tasks[jid])
        return _format_job_result(job, include_svg=_job_include_svg(job))

    def _list_tasks(cursor: str | None) -> tuple[list[McpTask], str | None]:
        # Store.list() deliberately omits full job result payloads; return metadata handles without fabricating results.
        before = int(cursor) if isinstance(cursor, str) and cursor.isdigit() else None
        page_size = 50
        jobs = list(s.store.list(app="mcp", before=before, limit=page_size + 1))
        has_more = len(jobs) > page_size
        page = jobs[:page_size]
        next_cursor = str(page[-1]["id"]) if has_more and page else None
        return [_job_to_task(j, include_result=False) for j in page], next_cursor

    def _cancel_task(task_id: str) -> McpTask | None:
        if task_id in failed_tasks:
            return failed_tasks[task_id]
        jid = _job_id_from_task_id(task_id)
        if jid is None:
            return None
        job = s.store.get(jid)
        if job is None:
            return None
        s.cancel(jid)
        updated = s.store.get(jid) or job
        return _job_to_task(updated)

    def _role_sync(role: str, parser: Any, args: dict[str, Any]) -> dict[str, Any]:
        params, model, timeout, err = parser(s, args)
        if err:
            return tool_err(err)
        try:
            job = s.submit(role, params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return tool_err(f"Could not submit {role!r} job: {exc}")
        done, wait_err = _wait_for_job(s, job, timeout)
        if wait_err or done is None:
            return tool_err(wait_err or f"{role} job failed")
        return _format_job_result(done)

    def _role_start_task(role: str, parser: Any, args: dict[str, Any], ttl_ms: int) -> McpTask:
        params, model, _timeout, err = parser(s, args)
        if err:
            return _record_failed_task(err, ttl_ms)
        try:
            job = s.submit(role, params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return _record_failed_task(f"Could not submit {role!r} job: {exc}", ttl_ms)
        task_meta[job["id"]] = (False, ttl_ms)
        return _job_to_task(job, ttl_ms=ttl_ms)

    srv.register_tool(
        "list_models",
        (
            "List models registered in strata-models, optionally filtered by role (e.g. 'vectorise', "
            "'image-kind', 'ocr', 'vision-language', 'chat'). Shows model key, runtime, roles, VRAM, "
            "resident state, and description."
        ),
        _LIST_MODELS_SCHEMA,
        _list_models,
        task_support="forbidden",
    )
    srv.register_tool(
        "vectorise_image",
        (
            "Vectorise a raster image file into an SVG using a strata-models 'vectorise' model "
            "(potrace, potrace-tones, vtracer, lines-colour, vectorise-starvector-1b, or an LLM vectoriser). "
            "Supports MCP Tasks for long-running GPU/LLM models. Returns XML-attributed metrics and <artifact> "
            "path stubs for the generated SVG and rendered PNG preview."
        ),
        _VECTORISE_SCHEMA,
        _vectorise_sync,
        task_support="optional",
        task_starter=_vectorise_start_task,
    )
    srv.register_tool(
        "classify_image_kind",
        (
            "Classify an image's kind (engraving, woodcut, halftone, hand-coloured plate, photo, etc.), "
            "group ('illustration', 'photo', 'other'), and whether it is line art suitable for vectorisation. "
            "Supports MCP Tasks for slow vision models."
        ),
        _CLASSIFY_SCHEMA,
        _classify_sync,
        task_support="optional",
        task_starter=_classify_start_task,
    )
    srv.register_tool(
        "ocr_image",
        (
            "Run OCR on a scanned page image (role 'ocr', default tesseract-eng) with optional page cleaning "
            "(e.g. 'flatten,contrast'). Supports MCP Tasks and returns XML-attributed line/block counts and text."
        ),
        _OCR_SCHEMA,
        lambda args: _role_sync("ocr", _parse_ocr_args, args),
        task_support="optional",
        task_starter=lambda args, ttl_ms: _role_start_task("ocr", _parse_ocr_args, args, ttl_ms),
    )
    srv.register_tool(
        "describe_image",
        (
            "Ask a local vision-language model (role 'vision-language', default qwen3.5-9b-vl) a question about "
            "an image file. Supports MCP Tasks for slow GPU inference and returns compact XML."
        ),
        _DESCRIBE_SCHEMA,
        lambda args: _role_sync("vision-language", _parse_describe_args, args),
        task_support="optional",
        task_starter=lambda args, ttl_ms: _role_start_task("vision-language", _parse_describe_args, args, ttl_ms),
    )

    svg_work_dir = Path(settings.data_dir()) / "vectorise"

    def _judge_svg_sync(args: dict[str, Any]) -> dict[str, Any]:
        params, model, timeout, task, err = mcp_svg.build_judge_svg_request(
            args, work_dir=svg_work_dir, valid_models=_role_models(s, "vision-language")
        )
        if err:
            return tool_err(err)
        try:
            job = s.submit("vision-language", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return tool_err(f"Could not submit 'vision-language' judge job: {exc}")
        done, wait_err = _wait_for_job(s, job, timeout)
        if wait_err or done is None:
            return tool_err(wait_err or "judge_svg job failed")
        if done["status"] != "done":
            return _format_job_result(done)
        return mcp_svg.format_judge_svg_result(done, task=task)

    def _judge_svg_start_task(args: dict[str, Any], ttl_ms: int) -> McpTask:
        params, model, _timeout, task, err = mcp_svg.build_judge_svg_request(
            args, work_dir=svg_work_dir, valid_models=_role_models(s, "vision-language")
        )
        if err:
            return _record_failed_task(err, ttl_ms)
        try:
            job = s.submit("vision-language", params, "mcp", "high", model)
        except (RegistryError, QueueError) as exc:
            return _record_failed_task(f"Could not submit 'vision-language' judge job: {exc}", ttl_ms)
        task_meta[job["id"]] = (False, ttl_ms)
        judge_tasks[job["id"]] = task
        return _job_to_task(job, ttl_ms=ttl_ms)

    srv.register_tool(
        "render_and_score_svg",
        (
            "Validate a pure-vector SVG (blocking embedded raster <image> cheats), render it at 1x-4x scale "
            "(optionally with a labeled coordinate `grid`), measure logical complexity (KB, paths, nodes, "
            "primitive breakdown), and optionally score + generate side_by_side and red/blue diff_overlay PNGs."
        ),
        mcp_svg.RENDER_AND_SCORE_SVG_SCHEMA,
        lambda args: mcp_svg.render_and_score_svg(args, work_dir=svg_work_dir),
        task_support="forbidden",
    )
    srv.register_tool(
        "edit_svg",
        (
            "Inspect or incrementally edit an existing `.svg` file (inspect, set_attr, add, replace, remove) "
            "without rewriting the full document. Immediately re-renders and scores when `reference` is given."
        ),
        mcp_svg.EDIT_SVG_SCHEMA,
        lambda args: mcp_svg.edit_svg(args, work_dir=svg_work_dir),
        task_support="forbidden",
    )
    srv.register_tool(
        "judge_svg",
        (
            "Evaluate a rendered candidate SVG against a target sketch or instruction using VectorGym's 0-5 "
            "VLM-as-a-Judge (VLMAJ) rubric (semantic fidelity, logical geometry, scalability). Supports MCP Tasks."
        ),
        mcp_svg.JUDGE_SVG_SCHEMA,
        _judge_svg_sync,
        task_support="optional",
        task_starter=_judge_svg_start_task,
    )
    srv.set_task_backend(
        get_task=_get_task,
        get_task_result=_get_task_result,
        list_tasks=_list_tasks,
        cancel_task=_cancel_task,
    )
    srv.mount(app, path="/mcp")
