"""Streamed model calls, the default for every runtime that talks to a model over HTTP (meta-api, nvidia-nim, gemini-api, llama; claude.py
streams through its SDK with the same rules).

Why (2026-12-09): a call sent without streaming says nothing until the whole answer is ready, so a stalled one cannot be told from a long
one. Meta's Muse went silent on about 1 call in 50 and the job sat for 600 s and failed. Streamed, silence is the signal: after
`idle_timeout` seconds with no data the call is cancelled, what had arrived is kept if it is usable (`usable`), and only when it is not is
the call sent once more (`retrying`).

`idle_timeout`: a job param on every streaming runtime (or a model's option; seconds, 0 = no idle limit, only TOTAL_S). Any byte counts as
data, a vendor's keep-alive too. A call never takes longer than TOTAL_S whatever it sends.

The readers return the reply in the shape the same endpoint gives without streaming, so each runtime reads both alike; one cut short
carries `cut` (why) and has only the tool calls whose arguments arrived whole."""

import contextlib
import http.client
import json
import socket
import threading
import urllib.error
import urllib.request

from stratamodels import keys
from stratamodels.runtimes import RunError, cloud

IDLE_S = 180.0  # a cloud model can think before its first word without sending anything
LOCAL_IDLE_S = 600.0  # llama-server sends nothing while it reads the prompt, which on a long one and a partly offloaded model takes minutes
TOTAL_S = 1800.0
MAX_LINE = 16 * 1024 * 1024  # a longer `data:` line is no stream of ours: stop before it fills the memory
IMAGE_TOKENS = 1500  # a picture in an estimate (Meta: about that at 1280 px); its base64 is not text
# Meta sends nothing at all while Muse thinks (measured 2026-12-09: 29 s of silence for 4,000 thinking tokens on Spark, about 135 a second),
# and a job's room at `high` is some 32,000 tokens: four minutes of rightful silence.
THINKING_IDLE_S = 300.0
CUT_FINISH = "idle_timeout"  # the finish reason of an answer kept from a call that was cut


class Stalled(RunError):
    """A cancelled call whose partial answer could not be used."""


class Cut(Exception):
    """The stream stopped short: gone quiet, broken, or over TOTAL_S."""


def idle_timeout(job_value, model_value=None, default=IDLE_S):
    """The idle limit in seconds from the job, else the model's option, else `default`."""
    v = job_value if job_value is not None else model_value
    if v is None:
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise RunError("idle_timeout is a number of seconds")
    if not 0 <= v <= TOTAL_S:
        raise RunError(f"idle_timeout must be between 0 and {TOTAL_S:g} seconds")
    return v


def retrying(once, again=True):
    """`once()`, and once more if it stalled with nothing usable (`again=False`: a model with others behind it in its group gives up at once)."""
    try:
        return once()
    except Stalled:
        if not again or cloud.FAST.get():
            raise
        return once()


def usable(text, tool_calls=None, schema=None, images=None):
    """Whether a cut answer can still stand as the answer: a generated image, a whole tool call, or text (which must parse when a schema asked for JSON)."""
    if images or tool_calls:
        return True
    if not (text or "").strip():
        return False
    if schema:
        try:
            json.loads(text)
        except ValueError:
            return False
    return True


def estimate(request, text):
    """(tokens in, tokens out) of a call whose vendor never said: about four bytes of text a token, IMAGE_TOKENS a picture."""
    pictures = 0

    def strip(x):
        nonlocal pictures
        if isinstance(x, list):
            return [strip(v) for v in x]
        if not isinstance(x, dict):
            return x
        if x.get("type") in ("image_url", "image") or "inline_data" in x:  # OpenAI's, Claude's, Gemini's
            pictures += 1
            return {}
        return {k: strip(v) for k, v in x.items()}

    tin = len(json.dumps(strip(request), default=str).encode()) // 4 + pictures * IMAGE_TOKENS
    return tin, len((text or "").encode()) // 4


def hang_up(sock):
    """Break a connection from another thread: a read blocked on it returns at once."""
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)


@contextlib.contextmanager
def deadline(seconds, stop):
    """Call `stop()` after `seconds`, whatever the body is blocked on. Yields an Event that says whether it did."""
    over = threading.Event()

    def fire():
        over.set()
        stop()

    t = threading.Timer(seconds, fire)
    t.daemon = True
    t.start()
    try:
        yield over
    finally:
        t.cancel()


def events(url, body, headers, idle_s, total_s=TOTAL_S):
    """POST `body` and yield each server-sent `data:` as parsed JSON, as ("data", obj). An endpoint that answers whole instead yields
    ("whole", obj). HttpError and RunError as cloud.post raises them; Cut when the stream stops short."""
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers}, method="POST"
    )
    quiet = f"no data for {idle_s or total_s:g} s"
    where = url.split("?")[0]
    late = f"still unfinished after {total_s:g} s"
    try:
        r = urllib.request.urlopen(req, timeout=idle_s or total_s)
    except urllib.error.HTTPError as e:
        text = keys.redact(e.read().decode("utf8", "replace"))
        ra = e.headers.get("retry-after") if e.headers else None
        raise cloud.HttpError(e.code, text, float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
    except TimeoutError:
        raise Cut(quiet)
    except (urllib.error.URLError, OSError) as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            raise Cut(quiet)
        raise RunError(keys.redact(f"could not reach {where}: {e}"))
    sock = getattr(getattr(getattr(r, "fp", None), "raw", None), "_sock", None)
    with r, deadline(total_s, lambda: hang_up(sock)) as over:
        try:
            if "text/event-stream" not in (r.headers.get("content-type") or ""):
                yield "whole", json.loads(r.read())
                return
            while line := r.readline(MAX_LINE + 1):
                if len(line) > MAX_LINE:
                    raise Cut(f"a line longer than {MAX_LINE} bytes")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                if data:
                    yield "data", json.loads(data)
        except TimeoutError:
            raise Cut(late if over.is_set() else quiet)
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise Cut(late if over.is_set() else keys.redact(f"the stream broke: {e}"))
        if over.is_set():  # the hang-up reads as the stream's end
            raise Cut(late)


def _error(err):
    """A failure sent inside a stream, as the HTTP error it stands for."""
    code = err.get("code") if isinstance(err, dict) else None
    return cloud.HttpError(code if isinstance(code, int) else 500, keys.redact(json.dumps(err)))


def _whole_arguments(call):
    try:
        return isinstance(json.loads(call["function"]["arguments"]), dict)
    except ValueError:
        return False


def _add_details(details, new):
    """Put a chunk's `reasoning_details` (OpenRouter) with those before it: the pieces of one text or summary joined, anything else its own item."""
    for d in new if isinstance(new, list) else ():
        if not isinstance(d, dict):
            continue
        last = details[-1] if details else {}
        part = {"reasoning.text": "text", "reasoning.summary": "summary"}.get(str(d.get("type")))
        if part and (last.get("type"), last.get("index")) == (d.get("type"), d.get("index")):
            joined = (last.get(part) or "") + (d.get(part) or "")
            last.update({k: v for k, v in d.items() if v is not None}, **{part: joined})
        else:
            details.append(dict(d))


def openai_chat(url, body, headers, idle_s=IDLE_S, total_s=TOTAL_S):
    """An OpenAI-style chat completion, streamed and put back together."""
    text, calls, usage, model, finish, cut = [], {}, None, None, None, None
    served = None
    thinking: dict[str, list[str]] = {
        "reasoning_content": [],
        "reasoning": [],
    }  # what the next turn sends back (cloud.openai_reasoning)
    details: list[dict] = []
    try:
        for kind, ev in events(
            url, dict(body, stream=True, stream_options={"include_usage": True}), headers, idle_s, total_s
        ):
            if kind == "whole":
                return ev
            if ev.get("error"):
                raise _error(ev["error"])
            model = ev.get("model") or model
            usage = ev.get("usage") or usage
            served = (
                ev.get("provider") if isinstance(ev.get("provider"), str) else served
            )  # OpenRouter: the vendor it routed to
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    text.append(delta["content"])
                for field, pieces in thinking.items():
                    if isinstance(delta.get(field), str):
                        pieces.append(delta[field])
                _add_details(details, delta.get("reasoning_details"))
                for tc in delta.get("tool_calls") or []:
                    call = calls.setdefault(
                        tc.get("index", len(calls)),
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    call["id"] = tc.get("id") or call["id"]
                    fn = tc.get("function") or {}
                    call["function"]["name"] = fn.get("name") or call["function"]["name"]
                    call["function"]["arguments"] += fn.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
    except Cut as e:
        cut = str(e)
    if finish:
        cut = None  # the answer was whole; at most the usage after it was lost
    elif cut is None:
        cut = "the stream ended without a finish reason"
    out = [calls[i] for i in sorted(calls)]
    if cut:
        out = [c for c in out if _whole_arguments(c)]
    message = {"role": "assistant", "content": "".join(text)}
    if out:
        message["tool_calls"] = out
    if not cut:  # half a thought is not the model's: a vendor cannot read a shortened one back
        message.update(
            {f: "".join(p) for f, p in thinking.items() if any(p)},
            **({"reasoning_details": details} if details else {}),
        )
    reply = {"choices": [{"message": message, "finish_reason": CUT_FINISH if cut else finish}], "model": model}
    if usage:
        reply["usage"] = usage
    if served:
        reply["provider"] = served
    if cut:
        reply["cut"] = cut
    return reply


def gemini(url, body, headers, idle_s=IDLE_S, total_s=TOTAL_S):
    """generateContent (the URL given) through streamGenerateContent, its chunks merged into one response."""
    url = url.replace(":generateContent", ":streamGenerateContent") + "?alt=sse"
    parts, out, finish, cut = [], {}, None, None
    try:
        for kind, ev in events(url, body, headers, idle_s, total_s):
            if kind == "whole":
                return ev
            if ev.get("error"):
                raise _error(ev["error"])
            out.update({k: v for k, v in ev.items() if k != "candidates"})
            for cand in (ev.get("candidates") or [])[:1]:
                finish = cand.get("finishReason") or finish
                for p in (cand.get("content") or {}).get("parts") or []:
                    last = parts[-1] if parts else {}
                    if (
                        set(p) <= {"text", "thought"}
                        and set(last) <= {"text", "thought"}
                        and "text" in p
                        and "text" in last
                        and p.get("thought") == last.get("thought")
                    ):
                        last["text"] += p["text"]
                    else:
                        parts.append(dict(p))
    except Cut as e:
        cut = str(e)
    blocked = (out.get("promptFeedback") or {}).get("blockReason")
    if finish or blocked:
        cut = None
    elif cut is None:
        cut = "the stream ended without a finish reason"
    if parts or finish or cut:
        out["candidates"] = [{"content": {"parts": parts}, "finishReason": CUT_FINISH if cut else finish}]
    if cut:
        out["cut"] = cut
    return out
