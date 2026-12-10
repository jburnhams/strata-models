"""Google AI Studio (runtime `gemini-api`): Gemini through the Generative Language API (generateContent) on GEMINI_FREE_API_KEY, the free
tier (rate-limited, no budget), or GEMINI_API_KEY, the paid key (a small monthly budget, spend.py), as the model's `keys` say.

The paid key is a deliberate fallback after the free key: a model uses it only when its `keys` name it.
Until then the free tier's 429 or 503 was a silent fall-over to the paid key inside the same call, and a burst of calls (an eval on the CPU
lane, four at once) ran into the free tier's per-minute limit and spent on the paid key almost every time (62 of 64 calls on 2026-11-15).
Now a free-tier 429 or 503 that names a short wait (RetryInfo's retryDelay, or Retry-After) is waited out and tried again on the free key,
a few times; after that, or for a daily quota, the call fails and says so. A model that does list both keys (keys = ["gemini-free",
"gemini"]) still moves on to the paid key, and that choice is in models.toml for everyone to see. The paid key's call is counted first
(countTokens, free) and refused if its worst case does not fit the budget.

Note: Google may use what is sent on the free tier to improve its products (AI Studio terms): give private pictures a model with
keys = ["gemini"] only.

options (models.toml):
  model   the Gemini model id (gemini-3.8-flash)
  price   USD per million tokens on the paid key (spend.py; a list with `from` dates when Google has announced a change)
  keys    which keys to try, in order: "gemini-free" (the default, alone), "gemini" (the paid key)
  effort  how hard it thinks when the job does not say (low | medium | high)
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
Params and result: runtimes/cloud.py; effort sets thinkingLevel. Calls are streamed (runtimes/sse.py). Uses no GPU.

Bulk work goes through the Batch API on the paid key at half price (batch_* below, driven by batches.py; the free key never sends a batch).
Which jobs, by the model's `keys` (batch_min):
  the paid key in them (["gemini"], or ["gemini-free", "gemini"])   as Claude: every job but a single high priority one (Jonathan,
                                    2026-12-09). The free tier allows about 20 calls a day on the models that name both, so their calls
                                    were mostly billed on the paid key at the full price; a batch is half. A single high priority job
                                    still tries the free key first.
  no paid key (the default)         never batched"""

import functools
import json
import re
import time
import urllib.parse

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
KEYS = ("gemini-free", "gemini")
DEFAULT_KEYS = ("gemini-free",)  # the paid key only where a model names it
FREE_WAITS = 3  # times a free-tier call is tried again after the wait it names
PROVIDER = "gemini"  # the key a batch spends
MAX_WAIT_S = 65.0  # a longer wait is a daily quota, not a per-minute one: fail instead


_day_spent_until = {}  # Gemini model id -> epoch seconds when its free daily quota comes back


def _per_day(e):
    """A 429 for the free tier's daily quota ("...requests per day...", quotaId ...PerDay...) rather than its per-minute one."""
    b = str(getattr(e, "body", "") or e).lower()
    return "per day" in b or "perday" in b


def _next_pacific_midnight(now):
    import datetime
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("America/Los_Angeles")  # AI Studio's daily quotas reset at midnight Pacific
    t = datetime.datetime.fromtimestamp(now, tz)
    return (datetime.datetime.combine(t.date() + datetime.timedelta(days=1), datetime.time(), tz)).timestamp()


def _mark_day_spent(model, now=None):
    _day_spent_until[model] = _next_pacific_midnight(time.time() if now is None else now)


def _day_spent(model, now=None):
    until = _day_spent_until.get(model)
    return until is not None and (time.time() if now is None else now) < until


def free_wait(e):
    """Seconds the free tier asks us to wait before trying again (RetryInfo's retryDelay, else Retry-After), or None."""
    try:
        for d in json.loads(e.body).get("error", {}).get("details", []):
            m = re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", "")))
            if m:
                return float(m.group(1))
    except (ValueError, AttributeError):
        pass
    return getattr(e, "retry_after", None)


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Gemini model id (options.model)")
    order = list(o.get("keys") or DEFAULT_KEYS)
    if any(k not in KEYS for k in order):
        raise RunError(f"keys are among {list(KEYS)}")
    if "gemini" in order and not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: its spend on the paid key could not be counted")
    if o.get("effort") is not None and o["effort"] not in cloud.EFFORTS:
        raise RunError(f"effort is one of {', '.join(cloud.EFFORTS)}")
    if not any(keys.have(k) for k in order):
        raise RunError(
            f"no Google AI Studio key: put {' or '.join(keys.NAMES[k] for k in order)} in {keys.path()} (chmod 600)"
        )
    return dict(
        key=model.key,
        model=o["model"],
        price=o.get("price"),
        keys=order,
        effort=o.get("effort"),
        idle_timeout=o.get("idle_timeout"),
    )


def body(job):
    """The generateContent request. A chat job (`messages`, OpenAI-style, as the Claude runtime reads them) becomes Gemini's contents, with
    its `tools` as functionDeclarations and its `tool_choice` as functionCallingConfig; any other job is one user turn, as before."""
    if job.get("tools") and not job.get("messages"):
        # a prompt job's answer is text only; a call it made would be dropped and the job would finish with nothing to run
        raise RunError("tools need a chat (messages) job: a prompt job has nowhere to return a tool call")
    gc = dict(maxOutputTokens=job["max_tokens"])
    if job["effort"]:
        gc["thinkingConfig"] = {"thinkingLevel": job["effort"]}
    if job.get("temperature") is not None:
        gc["temperature"] = job["temperature"]
    if job["schema"]:
        gc.update(responseMimeType="application/json", responseJsonSchema=cloud.portable(job["schema"]))
    if job.get("messages"):
        contents, merged_sys = _contents(job["messages"], job["system"])
    else:
        contents = [{"role": "user", "parts": _parts(job)}]
        merged_sys = job["system"]
    b = dict(contents=contents, generationConfig=gc)
    if merged_sys:
        b["systemInstruction"] = {"parts": [{"text": merged_sys}]}
    if job.get("tools"):
        b["tools"] = [{"functionDeclarations": _declarations(job["tools"])}]
        cfg = _function_config(job.get("tool_choice"))
        if cfg is not None:
            b["toolConfig"] = {"functionCallingConfig": cfg}
    return b


def _encode_audios(params):
    import base64
    import mimetypes
    import os

    raw = params.get("audios") or ([params["audio"]] if params.get("audio") else [])
    if not isinstance(raw, list):
        raise RunError("audios is a list of paths")
    out = []
    for p in raw:
        p = str(p)
        if not os.path.isfile(p):
            raise RunError(f"audio file does not exist: {p}")
        with open(p, "rb") as f:
            data = f.read()
        mime = mimetypes.guess_type(p)[0] or "audio/wav"
        out.append((p, mime, base64.b64encode(data).decode()))
    return out


def _parts(job):
    return (
        [{"inline_data": {"mime_type": m, "data": b}} for _, m, b in job["images"]]
        + [{"inline_data": {"mime_type": m, "data": b}} for _, m, b in job.get("audios", ())]
        + [{"text": job["text"]}]
    )


def _data_url(url):
    """(mime, base64) of a data: URL, the form a chat message's picture comes in."""
    head, _, data = str(url).partition(",")
    return head[5:].split(";")[0] or "image/png", data


def _message_parts(content):
    if isinstance(content, str):
        return [{"text": content}] if content else []
    parts = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image_url":
            mime, data = _data_url((block.get("image_url") or {}).get("url", ""))
            parts.append({"inline_data": {"mime_type": mime, "data": data}})
        elif block.get("text"):
            parts.append({"text": str(block["text"])})
    return parts


def _contents(messages, system):
    """OpenAI-style messages as Gemini contents. A tool result is a functionResponse under the name of the function it answers (Gemini
    matches by name, the OpenAI form gives only the call's id), and a tool call keeps the thought signature Gemini 3 asks back."""
    sys_parts = [system] if system else []
    names = {}  # tool call id -> function name, from the assistant turns before the result
    order: dict[str, int] = {}  # tool call id -> its place in the last assistant turn's calls
    round_pos: list[int] = []  # the place of each result in the open round of results
    out = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                sys_parts.append(str(m["content"]))
            continue
        if role == "tool":
            name = names.get(str(m.get("tool_call_id") or ""), "")
            part = {"functionResponse": {"name": name, "response": {"content": str(m.get("content") or "")}}}
            pos = order.get(str(m.get("tool_call_id") or ""), len(order))  # an unknown id goes last, in arrival order
            if out and out[-1]["role"] == "user" and out[-1]["parts"] and "functionResponse" in out[-1]["parts"][0]:
                out[-1]["parts"].append(part)  # one turn for the results of one round of calls
                round_pos.append(pos)
                paired = sorted(
                    zip(round_pos, out[-1]["parts"]), key=lambda x: x[0]
                )  # Gemini pairs same-name calls by position
                round_pos[:] = [p for p, _ in paired]
                out[-1]["parts"][:] = [x for _, x in paired]
            else:
                out.append({"role": "user", "parts": [part]})
                round_pos[:] = [pos]
            continue
        if role == "assistant":
            parts = _message_parts(m.get("content"))
            order = {str(tc.get("id") or ""): i for i, tc in enumerate(m.get("tool_calls") or [])}
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw = fn.get("arguments", "{}")
                args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                names[str(tc.get("id") or "")] = str(fn.get("name") or "")
                part = {"functionCall": {"name": str(fn.get("name") or ""), "args": args}}
                if tc.get("thought_signature"):
                    part["thoughtSignature"] = tc["thought_signature"]
                parts.append(part)
            out.append({"role": "model", "parts": parts or [{"text": ""}]})
            continue
        out.append({"role": "user", "parts": _message_parts(m.get("content")) or [{"text": ""}]})
    return out, "\n\n".join(s for s in sys_parts if s) or None


def _declarations(tools):
    """OpenAI-style tool definitions as functionDeclarations. The parameters go as the JSON Schema they are (parametersJsonSchema), so no
    part of the schema is rewritten to Gemini's older OpenAPI subset."""
    out = []
    for t in tools:
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        decl = {"name": str(fn["name"]), "description": str(fn.get("description") or "")}
        decl["parametersJsonSchema"] = fn.get("parameters") or {"type": "object", "properties": {}}
        out.append(decl)
    return out


def _function_config(tc):
    """tool_choice as functionCallingConfig: auto, none, required (ANY), or one named function (ANY, only that one)."""
    if tc is None or tc == "auto":
        return {"mode": "AUTO"}
    if tc == "none":
        return {"mode": "NONE"}
    if tc == "required":
        return {"mode": "ANY"}
    if isinstance(tc, dict) and tc.get("type") == "function":
        name = (tc.get("function") or {}).get("name")
        if name:
            return {"mode": "ANY", "allowedFunctionNames": [str(name)]}
    return None


def tool_calls(cand):
    """The function calls in a candidate's parts, as the Claude runtime returns them: {id, name, arguments} (Gemini gives no ids, so the
    call's position stands in) and the thought signature, which the next turn must send back."""
    out = []
    parts = (cand.get("content") or {}).get("parts") or []
    for i, p in enumerate(parts):
        fc = p.get("functionCall") if isinstance(p, dict) else None
        if fc:
            call = {"id": f"call_{i}", "name": str(fc.get("name") or ""), "arguments": dict(fc.get("args") or {})}
            if p.get("thoughtSignature"):
                call["thought_signature"] = p["thoughtSignature"]
            out.append(call)
    return out


def _usage(r):
    u = r.get("usageMetadata") or {}
    cached = int(u.get("cachedContentTokenCount") or 0)
    return dict(
        tokens_in=max(int(u.get("promptTokenCount") or 0) - cached, 0),
        tokens_out=int(u.get("candidatesTokenCount") or 0)
        + int(u.get("thoughtsTokenCount") or 0),  # thinking is billed as output
        cache_read=cached,
    )


def _prepare(handle, params):
    audios = _encode_audios(params)
    job = cloud.parse({k: v for k, v in params.items() if k not in ("audio", "audios")})
    job["audios"] = audios
    job["effort"] = job["effort"] or handle.get("effort")
    log = cloud.logged(job)
    if audios:
        log["audios"] = [p for p, _, _ in audios]
    return job, log


def run(handle, params, post=None, sleep=time.sleep):
    job, log = _prepare(handle, params)
    b = body(job)
    generate = post
    if post is None:
        post = cloud.post  # countTokens, which is not a stream
        generate = functools.partial(
            sse.gemini, idle_s=sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"))
        )
    return sse.retrying(lambda: _call(handle, job, b, log, post, generate, sleep))


def _call(handle, job, b, log, post, generate, sleep):
    url = BASE + handle["model"]
    errors = []
    waits = 0
    queue = [k for k in handle["keys"] if keys.have(k)]
    while queue:
        provider = queue.pop(0)
        if provider == "gemini-free" and _day_spent(handle["model"]):
            if "gemini" in queue:
                continue
            raise RunError(
                f"Google AI Studio free tier: {handle['model']}'s daily quota is spent (until midnight Pacific). The paid key is not "
                f"tried for {handle['key']}: use a model whose keys name the paid key"
            )
        hdr = {"x-goog-api-key": keys.get(provider)}
        worst = 0.0
        counted_in = None
        if spend.PROVIDERS[provider]["budgeted"]:
            try:
                n_in = int(
                    post(
                        url + ":countTokens",
                        {"generateContentRequest": dict(model="models/" + handle["model"], **b)},
                        hdr,
                    ).get("totalTokens")
                    or 0
                )
            except cloud.HttpError as e:
                raise RunError(f"Google AI Studio refused to count the request ({e.status}): {e.body[:300]}")
            counted_in = n_in
            worst = spend.worst(handle["price"], n_in, job["max_tokens"])
        ticket = spend.reserve(provider, worst)
        t0 = time.perf_counter()
        try:
            r = generate(url + ":generateContent", b, hdr)
        except (cloud.HttpError, RunError) as e:
            status = getattr(e, "status", None)
            spend.record(
                ticket,
                handle["model"],
                ok=False,
                error=str(e)[:2000],
                seconds=round(time.perf_counter() - t0, 2),
                model_key=handle["key"],
                request=log,
            )
            errors.append(f"{provider}: {str(e)[:300]}")
            if provider == "gemini-free" and status in (429, 500, 503):
                wait = free_wait(e)
                daily = status == 429 and _per_day(e)
                if daily:
                    _mark_day_spent(handle["model"])  # its next calls skip the free key until Google's day ends
                elif waits < FREE_WAITS and wait is not None and wait <= MAX_WAIT_S:
                    waits += 1
                    sleep(wait + 1.0)  # a per-minute limit or a short overload: the free key again, not the paid one
                    queue.insert(0, provider)
                    continue
                if "gemini" in queue:
                    continue  # this model names the paid key after the free one (models.toml)
                raise RunError(
                    f"Google AI Studio free tier ({status}): {str(e)[:400]}. The paid key is not tried for {handle['key']}: "
                    "use a model whose keys name the paid key"
                )
            raise RunError(f"Google AI Studio ({provider}): {str(e)[:500]}")
        seconds = round(time.perf_counter() - t0, 2)
        u = _usage(r)
        cut = r.get("cut")
        price = handle["price"] if spend.PROVIDERS[provider]["budgeted"] else None
        cand = (r.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
        finish = cand.get("finishReason") or (r.get("promptFeedback") or {}).get("blockReason")
        calls = tool_calls(cand)
        if cut and not r.get("usageMetadata"):
            tin, tout = sse.estimate(b, text)
            u = dict(tokens_in=counted_in if counted_in is not None else tin, tokens_out=tout, cache_read=0)
        usd = spend.cost(price, **u)
        list_usd = spend.list_cost(price, **u)
        lost = cut is not None and not sse.usable(text, calls, job["schema"])
        blocked = not cand or finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION")
        spend.record(
            ticket,
            r.get("modelVersion") or handle["model"],
            usd,
            list_cost_usd=list_usd,
            ok=not blocked and not lost,
            error="blocked" if blocked else f"stalled: {cut}" if cut else None,
            seconds=seconds,
            model_key=handle["key"],
            finish=finish,
            request=log,
            response=text,
            **u,
        )
        if blocked:
            raise RunError(f"Gemini declined this request ({finish})")
        if lost:
            raise sse.Stalled(f"Google AI Studio stalled with nothing usable: {cut}")
        out = dict(
            dict(text=text) if calls else cloud.answer(job, text, finish),
            tokens_in=u["tokens_in"] + u["cache_read"],
            tokens_out=u["tokens_out"],
            cost_usd=round(usd, 6),
            list_cost_usd=round(list_usd, 6),
            seconds=seconds,
            model=handle["key"],
            provider=provider,
            finish=finish,
            **({"partial": True} if cut else {}),
        )
        if job.get("messages"):  # a chat answer: what the Claude runtime returns, so the chat endpoint reads both alike
            # The chat endpoint answers in OpenAI's words: Gemini's STOP and MAX_TOKENS become stop and length (any other reason, lower-cased,
            # is still told apart), and the cached-token count is where the endpoint reads it, as for Claude.
            chat_finish = {"STOP": "stop", "MAX_TOKENS": "length"}.get(
                str(finish), str(finish).lower() if finish else None
            )
            out.update(
                finish=chat_finish,
                cache_read=u["cache_read"],
                tool_calls=calls,
                stop_reason=chat_finish,
                resolved_model=r.get("modelVersion") or handle["model"],
                usage=dict(tokens_in=u["tokens_in"], tokens_out=u["tokens_out"], cache_read=u["cache_read"]),
            )
        return out
    raise RunError("no Google AI Studio key could take this call: " + ("; ".join(errors) or "none is set"))


def _finish(handle, job, log, r, ticket, seconds, provider, batch=None):
    """Record a call's answer `r` (a GenerateContentResponse) against its ticket and return the job's result; a refusal or an answer that is
    not one raises RunError, after the row is written. `batch`: the batch it came in, priced at the batch discount."""
    u = _usage(r)
    price = handle["price"] if spend.PROVIDERS[provider]["budgeted"] else None
    usd = spend.cost(price, **u, batch=batch is not None)
    list_usd = spend.list_cost(price, **u, batch=batch is not None)
    cand = (r.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
    finish = cand.get("finishReason") or (r.get("promptFeedback") or {}).get("blockReason")
    calls = tool_calls(cand)
    blocked = not cand or finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION")
    spend.record(
        ticket,
        r.get("modelVersion") or handle["model"],
        usd,
        list_cost_usd=list_usd,
        ok=not blocked,
        error="blocked" if blocked else None,
        seconds=seconds,
        model_key=handle["key"],
        finish=finish,
        request=log,
        response=text,
        batch=batch,
        **u,
    )
    if blocked:
        raise RunError(f"Gemini declined this request ({finish})")
    out = dict(
        dict(text=text) if calls else cloud.answer(job, text, finish),
        tokens_in=u["tokens_in"] + u["cache_read"],
        tokens_out=u["tokens_out"],
        cost_usd=round(usd, 6),
        list_cost_usd=round(list_usd, 6),
        seconds=seconds,
        model=handle["key"],
        provider=provider,
        finish=finish,
        **({"batch": batch} if batch is not None else {}),
    )
    if job.get("messages"):  # a chat answer: what the Claude runtime returns, so the chat endpoint reads both alike
        # The chat endpoint answers in OpenAI's words: Gemini's STOP and MAX_TOKENS become stop and length (any other reason, lower-cased,
        # is still told apart), and the cached-token count is where the endpoint reads it, as for Claude.
        chat_finish = {"STOP": "stop", "MAX_TOKENS": "length"}.get(str(finish), str(finish).lower() if finish else None)
        out.update(
            finish=chat_finish,
            cache_read=u["cache_read"],
            tool_calls=calls,
            stop_reason=chat_finish,
            resolved_model=r.get("modelVersion") or handle["model"],
            usage=dict(tokens_in=u["tokens_in"], tokens_out=u["tokens_out"], cache_read=u["cache_read"]),
            **({"batch_id": batch} if batch is not None else {}),
        )
    return out


# ---- the Batch API (batches.py drives these) ------------------------------------------------------------------------------------------------
# Half price, answered within 24 hours (a small one in minutes; expired after 48). The same request as run() sends, as one line of a JSONL
# file uploaded through the Files API (an inline batch takes 20 MB at most, a file 2 GB), and the answers come back as such a file. As for
# Claude, the worst case is bounded without countTokens (which would send every picture twice): a token is at least one byte of text, and a
# picture at most IMAGE_TOKENS (cloud.encode keeps it under cloud.LONG_EDGE or 5 MB), plus OVERHEAD for the framing. maxOutputTokens covers
# the thinking too. The real usage, priced at the batch rate, is what the ledger records.
HOST = "https://generativelanguage.googleapis.com"
IMAGE_TOKENS = 8_000
OVERHEAD = 2_000
EXPIRES_S = 48 * 3600  # Google expires a batch still unfinished after this
# state -> the count that its unanswered entries belong to
ENDED = {
    "BATCH_STATE_SUCCEEDED": "errored",
    "BATCH_STATE_FAILED": "errored",
    "BATCH_STATE_CANCELLED": "canceled",
    "BATCH_STATE_EXPIRED": "expired",
}


def batch_min(options):
    """The fewest jobs in one call that are batched on a model with these options (1: as Claude), or None: never (no paid key)."""
    return 1 if "gemini" in list(options.get("keys") or DEFAULT_KEYS) else None


def _bound(b):
    """The most input tokens the request can be (see above). Only a picture among the contents' parts counts as IMAGE_TOKENS: anything else
    inline (a PDF costs a picture a page) and the tool and schema definitions count by their bytes."""
    pictures, contents = 0, []
    for c in b["contents"]:
        parts = []
        for p in c["parts"]:
            if str((p.get("inline_data") or {}).get("mime_type", "")).startswith("image/"):
                pictures += 1
            else:
                parts.append(p)
        contents.append(dict(c, parts=parts))
    text = json.dumps(dict(b, contents=contents), ensure_ascii=False)
    return len(text.encode()) + pictures * IMAGE_TOKENS + OVERHEAD


def batch_request(handle, params):
    """(the entry's request, its worst case in USD at the batch price, the request as the ledger logs it) for one job."""
    job, log = _prepare(handle, params)
    b = body(job)
    # a batch is billed when it is read, up to two days on: a price that changes in between must be held for
    worst = max(
        spend.worst(handle["price"], _bound(b), job["max_tokens"], now=spend.clock() + ahead, batch=True)
        for ahead in (0, EXPIRES_S)
    )
    return b, worst, log


def _auth():
    try:
        return {"x-goog-api-key": keys.get(PROVIDER)}
    except keys.MissingKey as e:
        raise RunError(str(e))


def batch_submit(handle, entries):
    """Upload [(custom_id, request)] as a JSONL file and start a batch on it; returns its name (batches/...). RunError when it is refused."""
    data = "".join(json.dumps({"key": c, "request": b}) + "\n" for c, b in entries).encode()
    hdr = _auth()
    try:
        _, got = cloud.send(
            HOST + "/upload/v1beta/files",
            json.dumps({"file": {"display_name": "strata-models-batch"}}).encode(),
            {
                **hdr,
                "content-type": "application/json",
                "x-goog-upload-protocol": "resumable",
                "x-goog-upload-command": "start",
                "x-goog-upload-header-content-length": str(len(data)),
                "x-goog-upload-header-content-type": "application/jsonl",
            },
        )
        url = got.get("x-goog-upload-url") or ""
        if urllib.parse.urlsplit(url).netloc != urllib.parse.urlsplit(HOST).netloc:  # the key goes with the upload
            raise RunError("Google AI Studio gave no upload address for the batch file")
        up, _ = cloud.send(url, data, {**hdr, "x-goog-upload-offset": "0", "x-goog-upload-command": "upload, finalize"})
        name = json.loads(up)["file"]["name"]
        made = cloud.post(
            BASE + handle["model"] + ":batchGenerateContent",
            {"batch": {"display_name": "strata-models", "input_config": {"file_name": name}}},
            hdr,
        )
        return made["name"]
    except cloud.HttpError as e:
        raise RunError(f"Google AI Studio {e.status} refused the batch: {e.body[:300]}")
    except (KeyError, TypeError, ValueError) as e:
        raise RunError(f"Google AI Studio's answer to the batch could not be read: {type(e).__name__}: {e}")


def _get_batch(vendor_id):
    got, _ = cloud.send(f"{HOST}/v1beta/{vendor_id}", headers=_auth(), method="GET")
    return json.loads(got)


def batch_poll(handle, vendor_id):
    """(in_progress | ended, {processing, succeeded, errored, canceled, expired}). Lets an error through: the next poll tries again."""
    b = _get_batch(vendor_id)
    meta = b.get("metadata") or {}
    state, stats = meta.get("state"), meta.get("batchStats") or {}
    ended = bool(b.get("done")) or state in ENDED
    total, ok, bad = (int(stats.get(k) or 0) for k in ("requestCount", "successfulRequestCount", "failedRequestCount"))
    counts = dict(processing=0, succeeded=ok, errored=bad, canceled=0, expired=0)
    rest = max(total - ok - bad, 0)
    counts[ENDED.get(state, "errored") if ended else "processing"] += rest
    return "ended" if ended else "in_progress", counts


def batch_results(handle, vendor_id):
    """(custom_id, outcome) of an ended batch, in any order: an outcome is its line of the results file, with `response` or `error`. A batch
    that failed or expired as a whole has no file, and yields nothing (batches.py fails its jobs)."""
    b = _get_batch(vendor_id)
    name = (b.get("response") or {}).get("responsesFile") or ((b.get("metadata") or {}).get("output") or {}).get(
        "responsesFile"
    )
    if not name:
        return
    got, _ = cloud.send(f"{HOST}/download/v1beta/{name}:download?alt=media", headers=_auth(), method="GET")
    for line in got.decode().splitlines():
        if line.strip():
            r = json.loads(line)
            yield str(r.get("key") or ""), r


def batch_answer(handle, log, outcome, ticket, vendor_id, seconds):
    """A job's result from its line of the results, recorded against its ticket; RunError for one that failed (recorded too, at no cost)."""
    log = dict(log, batch=vendor_id)
    r = outcome.get("response")
    if outcome.get("error") or not r:
        err = outcome.get("error") or {}
        why = keys.redact(f"error {err.get('code', '')}: {err.get('message', 'no response')}")
        spend.record(
            ticket,
            handle["model"],
            ok=False,
            error=why[:2000],
            seconds=seconds,
            model_key=handle["key"],
            request=log,
            batch=vendor_id,
        )
        raise RunError(f"Gemini batch {vendor_id}: {why}")
    job = dict(schema=log.get("schema"), messages=log.get("messages"))
    return _finish(handle, job, log, r, ticket, seconds, PROVIDER, batch=vendor_id)


def unload(handle):
    handle.clear()
