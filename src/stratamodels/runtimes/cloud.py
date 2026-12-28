"""What the cloud API runtimes (claude-api, gemini-api, nvidia-nim, meta-api) share: one job's params read the same way as llama-server's, so a cloud
model can stand in the same evals with the same presets; the HTTP call; the request as the ledger logs it.

params:
  prompt | preset (+ context)   the instruction, or a prompt kept in presets/ (its {context} filled from `context`)
  system | system_preset        the system prompt
  image / images                picture paths, sent before the text
  schema                        a JSON schema the answer must follow (a preset brings its own; schema=false turns it off)
  max_tokens                    the most the answer may be (default 2048): the budget reserves this much output before the call
  idle_timeout                  seconds without any data before a streamed call is cancelled (runtimes/sse.py)
  effort                        low | medium | high (how hard a model thinks; the model's own default when not given)
  temperature, seed, think      accepted so a job written for llama-server runs unchanged; the cloud models ignore them, except that
                                a chat job (`messages`) passes `temperature` on to Gemini and Meta only (the Anthropic SDK in use
                                (2.17) has no `temperature` on `messages.create` or `count_tokens`, so Claude answers at its own)
Result: {text, json (when a schema was used and the answer parses), tokens_in, tokens_out, cost_usd, seconds, model, provider, finish}."""

import base64
import contextvars
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.request

from stratamodels import keys
from stratamodels.runtimes import RunError

PARAMS = {
    "image",
    "images",
    "prompt",
    "preset",
    "context",
    "schema",
    "system",
    "system_preset",
    "max_tokens",
    "effort",
    "idle_timeout",
    "temperature",
    "seed",
    "think",
    "messages",
    "tools",
    "tool_choice",
    "model",
}
EFFORTS = ("low", "medium", "high")


MAX_B64 = (
    5 * 1024 * 1024
)  # the largest picture sent as it is (base64): the Claude API refuses one over 10 MB, NIM's limits are lower still
LONG_EDGE = 2576  # a bigger picture is scaled to this on its long side: the APIs scale it down anyway, so nothing they would read is lost


SENDABLE = (
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
)  # what every vendor takes as it is; anything else is redrawn as PNG
MAGIC = ((b"\xff\xd8\xff", "image/jpeg"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"GIF8", "image/gif"))


def sniff(data):
    """The picture's type from its first bytes, or None: the name can lie (an export named .png that holds a JPEG), and the Claude API
    refuses a picture whose bytes are not the type it was sent as ("The image was specified using the image/png media type...")."""
    for head, mime in MAGIC:
        if data.startswith(head):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def encode(path):
    """(mime, base64) of a picture to send: as it is when it fits under MAX_B64, else a copy no longer than LONG_EDGE (a strata-scan page at
    full size is about 16 MB), as PNG, or JPEG when the PNG is still too big."""
    if os.path.getsize(path) * 4 / 3 < MAX_B64:
        with open(path, "rb") as f:
            data = f.read()
        mime = sniff(data) or mimetypes.guess_type(path)[0] or "image/jpeg"
        if mime in SENDABLE:
            return mime, base64.b64encode(data).decode()
    import io

    from PIL import Image
    from strata_python import images

    # upright and in sRGB: the copy carries neither the orientation tag nor, as a JPEG, the colour profile
    with images.open_upright(path) as im:
        im = im.convert("L" if im.mode in ("1", "L", "LA", "I", "I;16") else "RGB")
        if max(im.size) > LONG_EDGE:
            k = LONG_EDGE / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)
        for fmt, kw in (("PNG", dict(optimize=True)), ("JPEG", dict(quality=90))):
            buf = io.BytesIO()
            im.save(buf, fmt, **kw)
            if len(buf.getvalue()) * 4 / 3 < MAX_B64 or fmt == "JPEG":
                return f"image/{fmt.lower()}", base64.b64encode(buf.getvalue()).decode()
    raise AssertionError("unreachable")  # pragma: no cover


# JSON-schema keywords that only bound a value: the vendors' structured outputs refuse them (Claude: "For 'integer' type, property 'minimum'
# is not supported"; Gemini: "Request contains an invalid argument") while llama.cpp's grammar takes them. The shape (types, properties,
# required, enum, items, additionalProperties) is what they enforce; the bounds stay in the prompt, and the eval checks the answer after.
BOUNDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "maxItems",
    "uniqueItems",
    "$schema",
)


LITERAL = ("enum", "const", "default", "examples")


def portable(schema):
    """`schema` without BOUNDS anywhere in it, and with minItems only where it is 0 or 1 (Claude takes no other), for a vendor's API."""
    if isinstance(schema, list):
        return [portable(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in BOUNDS or (k == "minItems" and v not in (0, 1)):
            continue
        if k in LITERAL:  # data, not a schema: {"enum": [{"format": "png"}]} keeps its "format"
            out[k] = v
            continue
        out[k] = (
            {n: portable(x) for n, x in v.items()}
            if k in ("properties", "$defs", "definitions") and isinstance(v, dict)
            else portable(v)
        )
    return out


def unique_tool_ids(messages):
    """The messages with every tool call id used once. Gemini gives no ids, so its calls are named by position (`call_0`) and a long chat
    repeats them; the other providers refuse a history in which two tool results answer the same id (400 "Duplicate tool response", 33
    to 46 calls in ten minutes of the review replays after a Gemini turn). A repeated id is renamed `<id>-<n>` (the characters every
    provider takes, Claude's `[a-zA-Z0-9_-]+` among them, and an id no other call uses) on its assistant turn and, in order, on the tool
    results that follow it; a history without repeats comes back as it was (the same objects)."""
    seen = {
        m_id
        for m in messages
        for c in (m.get("tool_calls") or ())
        if isinstance(c, dict) and (m_id := c.get("id")) is not None
    }
    used = set()
    out = []
    pending = {}
    changed = False
    for m in messages:
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if calls:
            pending = {}
            fresh = []
            for c in calls:
                cid = c.get("id") if isinstance(c, dict) else None
                if cid is None:
                    fresh.append(c)
                    continue
                new = cid
                n = 0
                while new in used:
                    n += 1
                    new = f"{cid}-{n}"
                    while new in seen:  # a name another call already has
                        n += 1
                        new = f"{cid}-{n}"
                used.add(new)
                pending.setdefault(cid, []).append(new)
                if new != cid:
                    c = {**c, "id": new}
                    changed = True
                fresh.append(c)
            m = {**m, "tool_calls": fresh}
        elif m.get("role") == "tool" and pending.get(m.get("tool_call_id")):
            new = pending[m["tool_call_id"]].pop(0)
            if new != m["tool_call_id"]:
                m = {**m, "tool_call_id": new}
        out.append(m)
    return out if changed else messages


# ---- a model's thinking, returned with its answer and taken back ------------------------------------------------------------------------------
# A thinking model works better through a tool loop when it gets back what it thought before each call, and every vendor has its own form for it:
# signed blocks (Claude), a signature on a part (Gemini), a `reasoning` field (OpenAI-style). An answer carries it as one opaque field on the
# assistant message, REASONING = {provider, model, data}. A client that sends the message back with the field gets it replayed; one that leaves it
# out gets what it always got. docs/reasoning.md says which vendor takes what.
REASONING = "reasoning_state"

# The OpenAI-style fields, the one to send first: OpenRouter's structured form holds signatures the plain text does not, and takes either, not both.
REASONING_FIELDS = ("reasoning_details", "reasoning_content", "reasoning")


def split_reasoning(messages):
    """(the messages without the REASONING field, each message's own or None). Every runtime builds its request from the first, so a vendor
    never sees a field it does not know, and one that takes its thinking back asks for it (`carried`)."""
    states = [m.get(REASONING) if m.get("role") == "assistant" else None for m in messages]
    if any(REASONING in m for m in messages):
        messages = [{k: v for k, v in m.items() if k != REASONING} for m in messages]
    return messages, [s if isinstance(s, dict) else None for s in states]


def carried(job, i, provider, model=None):
    """The thinking data message `i` came with, if `provider` made it (and `model`, where only the same model can read it), else None."""
    states = job.get("reasoning") or ()
    s = states[i] if i < len(states) else None
    if s is None or s.get("provider") != provider or (model is not None and s.get("model") != model):
        return None
    return s.get("data") or None


def reasoning_state(provider, model, data):
    """The result's keys for the thinking behind an answer: none when there is none to keep."""
    return {REASONING: dict(provider=provider, model=model, data=data)} if data else {}


def openai_reasoning(msg):
    """The thinking of an OpenAI-style reply message: {field: value} of the first field that has any, unchanged; None without one."""
    return next(({f: msg[f]} for f in REASONING_FIELDS if msg.get(f)), None)


def with_reasoning(job, provider, model):
    """A chat job's messages with each assistant turn's own thinking back in the field its vendor gave it in. Only for the model that made it:
    another vendor's text or encrypted string means nothing to this one."""
    out = []
    for i, m in enumerate(job["messages"]):
        data = carried(job, i, provider, model)
        if isinstance(data, dict):
            m = {**m, **{f: v for f, v in data.items() if f in REASONING_FIELDS}}
        out.append(m)
    return out


def parse(params):
    """{text, system, images: [(path, mime, base64)], schema, max_tokens, effort} from a job's params."""
    from stratamodels.runtimes import llama

    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params {sorted(unknown)}")
    schema = params.get("schema")
    messages = params.get("messages")
    reasoning = None
    if messages is not None:
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise RunError("messages must be a non-empty list of message dicts")
        messages, reasoning = split_reasoning(unique_tool_ids(messages))
        text = None
    elif params.get("preset"):
        if params.get("prompt"):
            raise RunError("give a prompt or a preset, not both")
        text, pschema = llama.preset(params["preset"])
        schema = pschema if schema is None else schema
        text = llama.fill_context(text, params.get("context"))
    else:
        text = params.get("prompt")
        if not isinstance(text, str) or not text.strip():
            raise RunError("give a prompt (or a preset)")
    system = params.get("system")
    if params.get("system_preset"):
        if system:
            raise RunError("give a system or a system_preset, not both")
        system = llama.preset(params["system_preset"])[0].strip()
    imgs = params.get("images") or ([params["image"]] if params.get("image") else [])
    if not isinstance(imgs, list):
        raise RunError("images is a list of paths")
    images = []
    for p in imgs:
        if not isinstance(p, str) or not os.path.isfile(p):
            raise RunError(f"no such image: {p!r}")
        images.append((p, *encode(p)))
    effort = params.get("effort")
    if effort is not None and effort not in EFFORTS:
        raise RunError(f"effort is one of {', '.join(EFFORTS)}")
    try:
        max_tokens = int(params.get("max_tokens") or 2048)
    except (TypeError, ValueError):
        raise RunError("max_tokens is a whole number")
    if not 1 <= max_tokens <= 128000:
        raise RunError("max_tokens must be between 1 and 128000")
    temperature = params.get("temperature") if messages is not None else None
    if temperature is not None:
        try:
            temperature = float(temperature)
        except (TypeError, ValueError):
            raise RunError("temperature is a number")
        if not 0 <= temperature <= 2:
            raise RunError("temperature must be between 0 and 2")
    return dict(
        idle_timeout=params.get("idle_timeout"),
        temperature=temperature,
        text=text,
        system=str(system) if system else None,
        images=images,
        schema=schema or None,
        max_tokens=max_tokens,
        effort=effort,
        messages=messages,
        reasoning=reasoning,
        tools=params.get("tools") or None,
        tool_choice=params.get("tool_choice"),
    )


def openai_tool_calls(msg):
    """An OpenAI-compatible reply message's tool calls in the result's shape (as claude.py returns them): arguments parsed to a dict. An argument string that is not
    JSON becomes {} rather than failing the whole turn, so the agent sees the tool's own error and can retry."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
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


def _redact_messages(messages):
    """Strip inline base64 data URIs before writing a multi-turn chat request to the spend ledger."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = [
                {"type": "image_url", "image_url": {"url": "[image]"}}
                if isinstance(p, dict) and p.get("type") == "image_url"
                else p
                for p in c
            ]
            out.append(dict(m, content=parts))
        else:
            out.append(m)
    return out


def logged(job):
    """The request as the ledger keeps it: the text in full, pictures as their paths (never the bytes)."""
    d = dict(
        system=job["system"],
        prompt=job["text"],
        images=[p for p, _, _ in job["images"]],
        schema=job["schema"],
        max_tokens=job["max_tokens"],
        effort=job["effort"],
    )
    if job.get("messages"):
        d["messages"] = _redact_messages(job["messages"])
        if job.get("tools"):
            d["tool_count"] = len(job["tools"])
    return d


def answer(job, text, finish=None):
    """{text, json?}: the JSON parsed when a schema was asked for. An empty answer or one that does not parse fails the job (RunError), so no caller (or
    eval) takes it for an answer; the call is already in the spend ledger by then."""
    if not (text or "").strip():
        raise RunError(f"empty response (finish {finish})")
    out = dict(text=text)
    if job["schema"]:
        try:
            out["json"] = json.loads(text)
        except ValueError:
            raise RunError(f"no JSON answer (finish {finish}, {len(text)} characters of text): {text[:200]!r}")
    return out


class HttpError(Exception):
    def __init__(self, status, body, retry_after=None):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status, self.body, self.retry_after = status, body, retry_after


def send(url, data=None, headers=None, method="POST", timeout=600):
    """One HTTP request with its body as bytes: (the reply's bytes, its headers). HttpError on a non-2xx answer (redacted of every key)."""
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(), getattr(r, "headers", {})
    except urllib.error.HTTPError as e:
        text = keys.redact(e.read().decode("utf8", "replace"))
        ra = e.headers.get("retry-after") if e.headers else None
        raise HttpError(e.code, text, float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
    except (urllib.error.URLError, OSError) as e:
        raise RunError(keys.redact(f"could not reach {url.split('?')[0]}: {e}"))


def post(url, body, headers, timeout=600):
    """POST JSON, return the parsed reply; HttpError on a non-2xx answer (its text redacted of every key)."""
    data, _ = send(url, json.dumps(body).encode(), {"content-type": "application/json", **headers}, timeout=timeout)
    return json.loads(data)


# ---- a vendor's rate limits: calls per window (the model option `limits`; `parallel` is its limit on calls at once) --------------------------
# limits = [{ calls = 250, per = "minute" }, { calls = 5000, per = "day" }]   `per`: second | minute | hour | day | week, or a number of seconds
# rpm = 250 is short for the first. The windows roll (the last minute, the last day), which is never more generous than a vendor that resets
# at midnight. Counted in this process, and filled again from the spend ledger (every call is a row) the first time a model is used or
# balanced after a start, so a restart keeps a daily cap.
WINDOWS = dict(second=1, minute=60, hour=3600, day=86400, week=604800)
MAX_HOLD_S = 300.0  # a call held longer than this fails as a rate limit instead, so a group moves on to its next model (groups.CAPACITY)
_calls = {}  # gate key -> monotonic times of the calls begun inside the longest window
_seeded = set()  # gate keys already filled from the ledger
_gate_lock = threading.Lock()
clock = time.monotonic  # tests set it


def limits_of(options):
    """[(calls, seconds)] from a model's options (`limits`, and `rpm` as one per minute); raises RunError for one that cannot be read."""
    out = []
    raw = list((options or {}).get("limits") or [])
    if (options or {}).get("rpm"):
        raw.append(dict(calls=options["rpm"], per="minute"))
    for item in raw:
        try:
            calls, per = int(item["calls"]), item["per"]
            secs = WINDOWS[per] if isinstance(per, str) else float(per)
        except (KeyError, TypeError, ValueError):
            raise RunError(f"a limit is {{ calls = N, per = {' | '.join(WINDOWS)} or seconds }}, not {item!r}")
        if calls < 1 or secs <= 0:
            raise RunError(f"a limit needs calls of 1 or more and a window above 0 seconds, not {item!r}")
        out.append((calls, secs))
    return out


# Set by the scheduler around a call that has other models to go to (a job for a free group): the runtime gives up at the first 429 or
# stall instead of waiting and trying again, so the group's next model takes the job at once.
FAST = contextvars.ContextVar("stratamodels_fast_failover", default=False)
# Set by the scheduler around every call of a job for a free group, the group's last model too: a runtime that has a paid key behind a free one
# (a gemini-api model's `keys`) must not use the paid one, because the group is free (Jonathan, 2026-12-13: Gemini models in the free group
# spent $6 on the paid key in a day of review replays).
FREE_ONLY = contextvars.ContextVar("stratamodels_free_only", default=False)


def tries(n):
    """How many calls a runtime makes at a 429: `n`, or 1 while the job is a free-group job that can go to another model."""
    return 1 if FAST.get() else n


def gate_key(runtime, model_id):
    """A vendor limits a model per account, whatever registry entries name it: one key for the runtime and the vendor's model id."""
    return f"{runtime}:{model_id}"


def seed(key, limits, fetch):
    """Once per key: count the calls the ledger already holds inside the longest window. `fetch(since_epoch)` gives their epoch times
    (spend.call_times); they are put on the monotonic clock this module counts with. A ledger that cannot be read leaves the count empty."""
    if not limits:
        return
    with _gate_lock:
        if key in _seeded:
            return
        _seeded.add(key)
    wall = time.time()
    try:
        times = list(fetch(wall - max(secs for _, secs in limits)))
    except Exception:
        return
    with _gate_lock:
        now = clock()
        _calls[key] = sorted([*_calls.get(key, ()), *(now - (wall - t) for t in times if t <= wall)])


def used(key, seconds=60.0):
    """Calls begun on `key` in the last `seconds`."""
    with _gate_lock:
        now = clock()
        return len([t for t in _calls.get(key, ()) if now - t < seconds])


def share(key, limits):
    """The largest share of any of `limits` already used (1.0: at a limit)."""
    return max((used(key, secs) / calls for calls, secs in limits), default=0.0)


def wait_turn(key, limits, sleep=time.sleep, fetch=None):
    """Block until a call may begin without passing any of `limits` ([(calls, seconds)]), and count it. With none, count only. A wait of
    over MAX_HOLD_S is a RunError ("rate limit ...") instead, and the call is not counted. `fetch`: where to seed the count from (`seed`)."""
    if fetch is not None:
        seed(key, limits, fetch)
    while True:
        with _gate_lock:
            now = clock()
            longest = max((secs for _, secs in limits), default=60.0)
            recent = [t for t in _calls.get(key, ()) if now - t < longest]
            wait = 0.0
            for calls, secs in limits:
                inside = [t for t in recent if now - t < secs]
                if len(inside) >= calls:
                    wait = max(wait, secs - (now - inside[-calls]))
            if wait <= 0:
                _calls[key] = recent + [now]
                return
            _calls[key] = recent
        if wait > MAX_HOLD_S:
            raise RunError(f"rate limit reached: wait {int(wait)} s for the next call (limits {limits})")
        sleep(max(wait, 0.05))
