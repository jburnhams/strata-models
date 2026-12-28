"""Vision-language models with llama.cpp's `llama-server` (GGUF weights and an mmproj vision projector): Qwen3.5, Qwen3.8, Gemma 4, and
whatever else llama.cpp runs.

A model's files are named in models.toml as Hugging Face references, "repo:path/in/repo" (or absolute paths), under options:
  model       the GGUF language model (required)
  mmproj      the vision projector (required for pictures)
  ctx         context size in tokens (default 8192)
  args        extra llama-server arguments, e.g. ["--n-cpu-moe", "20"] or ["-ngl", "40"] for a model larger than the card
  build       a llama.cpp build of this model's own, <models>/bin/llama/<build>/llama-server (e.g. "b13046"), for an architecture newer than
              the build the other models were measured on. Not named llama-*, so no other model picks it up.
Files are fetched once into <models>/llama/<repo>/ (a split GGUF, "...-00001-of-0000N.gguf", with all its parts). The binary is the model's
`build`, else STRATAMODELS_LLAMA_BIN, else the newest <models>/bin/llama/llama-*/llama-server; the CUDA runtime libraries in <models>/bin/llama/cudart-*/ go on its library path.

Loading starts one llama-server on a free local port and waits for it to answer; unloading stops it. While loaded, the card holds the model.

params:
  image        path of a picture (or images: a list of paths)
  audio        path of a WAV or MP3 recording (or audios: a list), for a model whose mmproj hears (Qwen3-Omni, Gemma 4 E4B): after the
               pictures, in order, before the text
  prompt       the question or instruction (or preset: a prompt kept in this package, see presets/; its {context} is filled from `context`)
  context      a dict of facts about the picture (capture metadata), given to a preset prompt
  schema       a JSON schema the answer must follow (grammar-constrained); a preset brings its own. Off with schema=false.
  system_preset  a system prompt kept in this package (presets/<name>.md), instead of `system`: e.g. image-prompt-bfl, the prompt that turns a
               short image request into a detailed caption
  system, max_tokens (default 2048), temperature (default 0.2), seed (default 0), think (default false: thinking models answer directly)
Result: {text, json (when a schema was used and the answer parses), tokens_in, tokens_out, seconds, peak_vram_mb, model}."""

import atexit
import base64
import functools
import glob
import json
import mimetypes
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from stratamodels import gpu, settings
from stratamodels.runtimes import RunError, cloud, sse

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")
LIVE = (
    set()
)  # running llama-server processes: stopped at exit, so a restarted service never finds the card held by an orphan
PARAMS = {
    "image",
    "images",
    "audio",
    "audios",
    "prompt",
    "preset",
    "context",
    "schema",
    "idle_timeout",
    "system",
    "system_preset",
    "max_tokens",
    "temperature",
    "seed",
    "think",
    "effort",
    "messages",
    "tools",
    "tool_choice",
}


def binary(models_dir, build=None):
    if build:
        return os.path.join(models_dir, "bin", "llama", build, "llama-server")
    if os.environ.get("STRATAMODELS_LLAMA_BIN"):
        return os.environ["STRATAMODELS_LLAMA_BIN"]
    found = sorted(glob.glob(os.path.join(models_dir, "bin", "llama", "llama-*", "llama-server")))
    return found[-1] if found else os.path.join(models_dir, "bin", "llama", "llama-server")


def library_path(exe):
    """The binary's own folder and any cudart-* folder beside it (llama.cpp's CUDA builds ship the CUDA runtime apart)."""
    here = os.path.dirname(exe)
    return [here] + sorted(glob.glob(os.path.join(os.path.dirname(here), "cudart-*")))


SPLIT = re.compile(r"-00001-of-(\d{5})\.gguf$")


def parts(ref):
    """Every file of a split GGUF from the ref of its first part (llama-server is given the first and finds the rest beside it)."""
    m = SPLIT.search(ref)
    if not m:
        return [ref]
    n = int(m[1])
    return [f"{ref[: m.start()]}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def fetch_model(ref, models_dir):
    """fetch(), with every part of a split GGUF; the first part's local path."""
    paths = [fetch(p, models_dir) for p in parts(ref)]
    return paths[0]


def fetch(ref, models_dir):
    """A local path for "repo:path" (downloaded once into <models>/llama/<repo>/) or for an absolute path."""
    if os.path.isabs(ref):
        if not os.path.isfile(ref):
            raise RunError(f"no such model file: {ref}")
        return ref
    repo, _, path = ref.partition(":")
    if not path:
        raise RunError(f'a model file is "repo:path" or an absolute path, not {ref!r}')
    local = os.path.join(models_dir, "llama", repo.replace("/", "--"))
    if os.path.isfile(os.path.join(local, path)):
        return os.path.join(local, path)
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, path, local_dir=local)
    except Exception as e:
        raise RunError(f"could not fetch {ref}: {type(e).__name__}: {str(e)[:300]}")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# llama-server keeps old prompts' states in RAM, 8 GB by default: on omarchy the Qwen3.5-9B process held 8-9 GB after tens of photo jobs (130-190 MB
# an entry, evicting all the time) on top of the card. 1 GB keeps the last few. A model's own `args` come later on the line, so they can change it.
CACHE_RAM_MB = 1024


def command(exe, files, port, ctx, args):
    cmd = [
        exe,
        "-m",
        files["model"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        "1",
        "--no-webui",
        "-fa",
        "on",
        "--cache-ram",
        str(CACHE_RAM_MB),
    ]
    if files.get("mmproj"):
        cmd += ["--mmproj", files["mmproj"]]
    return cmd + list(args)


def _get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def load(model, models_dir, popen=subprocess.Popen, wait_s=600):
    o = model.options
    exe = binary(models_dir, o.get("build"))
    if not os.path.isfile(exe):
        raise RunError(f"llama.cpp is not installed: no {exe} (set STRATAMODELS_LLAMA_BIN)")
    if not o.get("model"):
        raise RunError(f"model {model.key} names no model file in models.toml")
    files = {k: fetch_model(o[k], models_dir) for k in ("model", "mmproj") if o.get(k)}
    port = _free_port()
    cmd = command(exe, files, port, int(o.get("ctx", 8192)), o.get("args") or [])
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(library_path(exe) + [os.environ.get("LD_LIBRARY_PATH", "")]))
    log = open(os.path.join(settings.data_dir(), f"llama-{model.key}.log"), "w")
    p = popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    LIVE.add(p)
    url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while True:
        if p.poll() is not None:
            LIVE.discard(p)
            log.close()
            tail = open(log.name).read()[-800:]
            raise RunError(f"llama-server exited while loading (exit {p.returncode}): {tail}")
        try:
            if _get(url + "/health")[0] == 200:
                break
        except (OSError, urllib.error.URLError):
            pass
        if time.time() - t0 > wait_s:
            _stop(p)
            log.close()
            raise RunError(f"llama-server did not answer within {wait_s} s")
        time.sleep(0.5)
    return dict(
        key=model.key, proc=p, url=url, log=log, vision=bool(files.get("mmproj")), idle_timeout=o.get("idle_timeout")
    )


def preset(name):
    """(prompt template, schema or None) of a preset: presets/<name>.md and, when there, presets/<name>.schema.json."""
    if not name or "/" in name or name.startswith("."):
        raise RunError(f"no preset {name!r}")
    p = os.path.join(PRESETS, f"{name}.md")
    if not os.path.isfile(p):
        raise RunError(
            f"no preset {name!r} (have: {', '.join(sorted(f[:-3] for f in os.listdir(PRESETS) if f.endswith('.md')))})"
        )
    s = os.path.join(PRESETS, f"{name}.schema.json")
    return open(p, encoding="utf8").read(), (json.load(open(s, encoding="utf8")) if os.path.isfile(s) else None)


def _format_inputs(inputs, *, xml: bool = False) -> str:
    parts = []
    for i, item in enumerate(inputs or [], 1):
        if isinstance(item, dict):
            src = str(item.get("source") or f"source-{i}")
            rating = f" (rating: {item['rating']})" if item.get("rating") is not None else ""
            body = str(item.get("text") or "").strip()
        else:
            src, rating, body = f"source-{i}", "", str(item).strip()
        if not body:
            continue
        if xml:
            parts.append(f'<source name="{src}"{rating}>\n{body}\n</source>')
        else:
            parts.append(f"### {src}{rating}\n{body}")
    return "\n\n".join(parts)


def fill_context(text, context):
    """A preset's {context}: a dict of facts as JSON, or a text as it is (a pipeline's earlier step, such as Tesseract's numbered lines for
    page-layout-fix-v1, whose line breaks JSON would escape). Also expands {title}, {purpose}, {audience}, {target_size}, {inputs_text}, {inputs_xml} when `context` is a dict."""
    if isinstance(context, dict):
        for k in ("title", "purpose", "audience", "target_size"):
            text = text.replace(f"{{{k}}}", str(context.get(k) or ""))
        if "{inputs_text}" in text:
            text = text.replace("{inputs_text}", _format_inputs(context.get("inputs")))
        if "{inputs_xml}" in text:
            text = text.replace("{inputs_xml}", _format_inputs(context.get("inputs"), xml=True))
    return text.replace(
        "{context}", context if isinstance(context, str) else json.dumps(context or {}, ensure_ascii=False)
    )


def _image_part(path):
    if not isinstance(path, str) or not os.path.isfile(path):
        raise RunError(f"no such image: {path!r}")
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()},
    }


AUDIO_FORMATS = {".wav": "wav", ".mp3": "mp3"}  # what llama-server's input_audio takes


def _audio_part(path):
    fmt = AUDIO_FORMATS.get(os.path.splitext(str(path))[1].lower())
    if not isinstance(path, str) or not os.path.isfile(path):
        raise RunError(f"no such recording: {path!r}")
    if fmt is None:
        raise RunError(f"{path}: llama-server hears WAV or MP3 only")
    return {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(open(path, "rb").read()).decode(), "format": fmt},
    }


def _chat_request(params):
    """A multi-turn chat (the OpenAI messages the agent loop keeps, tool results included) goes to llama-server as it is: its
    /v1/chat/completions takes that dialect, and with `--jinja` (models.toml `args`) applies the model's own tool template.
    Needs a model whose template supports tools (Qwen 3.x does); one that does not answers in plain text and no call comes back."""
    msgs = params["messages"]
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
        raise RunError("messages must be a non-empty list of message dicts")
    system = params.get("system")
    if params.get("system_preset"):
        if system:
            raise RunError("give a system or a system_preset, not both")
        system = preset(params["system_preset"])[0].strip()
    body = dict(
        messages=([{"role": "system", "content": str(system)}] if system else []) + cloud.split_reasoning(msgs)[0],
        max_tokens=int(params.get("max_tokens") or 2048),
        temperature=float(params.get("temperature", 0.2)),
        seed=int(params.get("seed", 0)),
        chat_template_kwargs=dict(enable_thinking=bool(params.get("think", False))),
    )
    if params.get("schema"):
        # llama-server turns a response_format into a grammar for the whole reply, which would stop the model from emitting a tool call.
        if params.get("tools"):
            raise RunError("a chat can ask for a schema or offer tools, not both")
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": params["schema"], "strict": True},
        }
    if params.get("tools"):
        body["tools"] = [
            t if t.get("type") == "function" else {"type": "function", "function": t} for t in params["tools"]
        ]
        if params.get("tool_choice") is not None:
            body["tool_choice"] = params["tool_choice"]
    return body


def _tool_calls(msg):
    """The model's tool calls in the result shape claude.py returns (arguments parsed; bad JSON becomes {} so the agent sees the tool's own error)."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                args = {}
        out.append(
            dict(
                id=str(tc.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments=args if isinstance(args, dict) else {},
            )
        )
    return out


def request(params):
    """The chat request body for a job (and the schema it asked for, if any)."""
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params {sorted(unknown)}")
    schema = params.get("schema")
    if params.get("messages") is not None:
        return _chat_request(params), schema
    if params.get("tools") or params.get("tool_choice") is not None:
        raise RunError("tools and tool_choice need messages")
    if params.get("preset"):
        if params.get("prompt"):
            raise RunError("give a prompt or a preset, not both")
        text, pschema = preset(params["preset"])
        schema = pschema if schema is None else schema
        text = fill_context(text, params.get("context"))
    else:
        text = params.get("prompt")
        if not isinstance(text, str) or not text.strip():
            raise RunError("give a prompt (or a preset)")
    system = params.get("system")
    if params.get("system_preset"):
        if system:
            raise RunError("give a system or a system_preset, not both")
        system = preset(params["system_preset"])[0].strip()
    imgs = params.get("images") or ([params["image"]] if params.get("image") else [])
    if not isinstance(imgs, list):
        raise RunError("images is a list of paths")
    auds = params.get("audios") or ([params["audio"]] if params.get("audio") else [])
    if not isinstance(auds, list):
        raise RunError("audios is a list of paths")
    msgs = ([{"role": "system", "content": str(system)}] if system else []) + [
        {
            "role": "user",
            "content": [_image_part(i) for i in imgs]
            + [_audio_part(a) for a in auds]
            + [{"type": "text", "text": text}],
        }
    ]
    body = dict(
        messages=msgs,
        max_tokens=int(params.get("max_tokens") or 2048),
        temperature=float(params.get("temperature", 0.2)),
        seed=int(params.get("seed", 0)),
        chat_template_kwargs=dict(enable_thinking=bool(params.get("think", False))),
    )
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema, "strict": True},
        }
    return body, schema


def run(handle, params, probe=gpu.query, post=None):
    body, schema = request(params)
    if any(
        isinstance(c, dict) and c.get("type") in ("image_url", "input_audio")
        for m in body["messages"]  # pyright: ignore[reportGeneralTypeIssues]
        for c in (m.get("content") if isinstance(m.get("content"), list) else [])
    ) and not handle.get("vision"):
        raise RunError(
            f"model {handle['key']} has no projector (mmproj) in models.toml: it cannot see pictures or hear recordings"
        )
    idle = sse.idle_timeout(params.get("idle_timeout"), handle.get("idle_timeout"), sse.LOCAL_IDLE_S)
    send = post or functools.partial(_post, idle_s=idle)
    return sse.retrying(lambda: _answer(handle, params, body, schema, probe, send))


def _answer(handle, params, body, schema, probe, send):
    peak = [0.0]
    stop = threading.Event()
    pid = handle["proc"].pid

    def watch():
        while not stop.wait(0.5):
            for pr in (probe() or {}).get("processes", []):
                if pr["pid"] == pid:
                    peak[0] = max(peak[0], pr["used_mb"])

    threading.Thread(target=watch, daemon=True).start()
    t0 = time.perf_counter()
    try:
        r = send(handle["url"] + "/v1/chat/completions", body)
    finally:
        stop.set()
    msg = r["choices"][0]["message"]
    text = msg.get("content") or ""
    u = r.get("usage") or {}
    out = dict(
        text=text,
        tokens_in=u.get("prompt_tokens"),
        tokens_out=u.get("completion_tokens"),
        seconds=round(time.perf_counter() - t0, 2),
        peak_vram_mb=round(peak[0]),
        model=handle["key"],
        finish=r["choices"][0].get("finish_reason"),
    )
    cut = r.get("cut")
    if cut:
        if not sse.usable(text, msg.get("tool_calls"), schema):
            raise sse.Stalled(f"llama-server stalled with nothing usable: {cut}")
        out["partial"] = True
    if params.get("messages") is not None:
        out.update(tool_calls=_tool_calls(msg), stop_reason=out["finish"], resolved_model=handle["key"])
    if schema and not out.get(
        "tool_calls"
    ):  # an answer that is not the JSON asked for fails the job, so no caller (or eval) takes it for an answer
        try:
            out["json"] = json.loads(text)
        except ValueError:
            why = "it ran out of tokens" if out["finish"] == "length" else "it is not valid JSON"
            raise RunError(
                f"no JSON answer: {why} (finish {out['finish']}, {out['tokens_out']} tokens out, {len(text)} characters of text)"
            )
    if not schema and not text.strip() and not out.get("tool_calls"):
        why = ": it ran out of tokens" if out["finish"] == "length" else ""
        raise RunError(f"empty response{why} (finish {out['finish']}, {out['tokens_out']} tokens out)")
    return out


def _post(url, body, idle_s=sse.LOCAL_IDLE_S):
    try:
        return sse.openai_chat(url, body, {}, idle_s=idle_s)
    except cloud.HttpError as e:
        raise RunError(f"llama-server refused the request ({e.status}): {e.body[:500]}")


def _stop(p, wait_s=30):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(wait_s)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    LIVE.discard(p)


def unload(handle):
    p = handle.get("proc")
    if p is not None:
        _stop(p)
    if handle.get("log"):
        handle["log"].close()
    handle.clear()


@atexit.register
def stop_all():
    """Stop every llama-server still running (the service exiting, also on SIGTERM: uvicorn shuts down and Python runs its exit hooks)."""
    for p in list(LIVE):
        try:
            _stop(p, 10)
        except Exception:
            pass
