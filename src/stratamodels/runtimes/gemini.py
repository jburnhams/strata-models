"""Google AI Studio (runtime `gemini-api`): Gemini through the Generative Language API (generateContent) on GEMINI_FREE_API_KEY, the free
tier (rate-limited, no budget), or GEMINI_API_KEY, the paid key (a small monthly budget, spend.py), as the model's `keys` say.

The paid key is a deliberate last resort (Jonathan, 2026-11-15: after the free key and agy): a model uses it only when its `keys` name it.
Until then the free tier's 429 or 503 was a silent fall-over to the paid key inside the same call, and a burst of calls (an eval on the CPU
lane, four at once) ran into the free tier's per-minute limit and spent on the paid key almost every time (62 of 64 calls on 2026-11-15).
Now a free-tier 429 or 503 that names a short wait (RetryInfo's retryDelay, or Retry-After) is waited out and tried again on the free key,
a few times; after that, or for a daily quota, the call fails and says so. A model that does list both keys (keys = ["gemini-free",
"gemini"]) still moves on to the paid key, and that choice is in models.toml for everyone to see. The paid key's call is counted first
(countTokens, free) and refused if its worst case does not fit the budget. For Gemini work the subscription CLI (agy,
runtimes/subscription.py: the *-agy models) comes before either key.

Note: Google may use what is sent on the free tier to improve its products (AI Studio terms): give private pictures a model with
keys = ["gemini"] only.

options (models.toml):
  model   the Gemini model id (gemini-3.8-flash)
  price   USD per million tokens on the paid key (spend.py; a list with `from` dates when Google has announced a change)
  keys    which keys to try, in order: "gemini-free" (the default, alone), "gemini" (the paid key)
  effort  how hard it thinks when the job does not say (low | medium | high)
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
Params and result: runtimes/cloud.py; effort sets thinkingLevel. Calls are streamed (runtimes/sse.py). Uses no GPU."""

import functools
import json
import re
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
KEYS = ("gemini-free", "gemini")
DEFAULT_KEYS = ("gemini-free",)  # the paid key only where a model names it
FREE_WAITS = 3  # times a free-tier call is tried again after the wait it names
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


def _parts(job):
    return [{"inline_data": {"mime_type": m, "data": b}} for _, m, b in job["images"]] + [{"text": job["text"]}]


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


def run(handle, params, post=None, sleep=time.sleep):
    job = cloud.parse(params)
    job["effort"] = job["effort"] or handle.get("effort")
    b = body(job)
    log = cloud.logged(job)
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
                f"tried for {handle['key']}: use agy (the same model as gemini-3.8-flash-agy), or a model whose keys name the paid key"
            )
        hdr = {"x-goog-api-key": keys.get(provider)}
        worst = 0.0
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
                    "use agy (the same model as gemini-3.8-flash-agy, or gemini-4-argon-agy), or a model whose keys name the paid key"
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
            u = dict(tokens_in=tin, tokens_out=tout, cache_read=0)
        usd = spend.cost(price, **u)
        lost = cut is not None and not sse.usable(text, calls, job["schema"])
        blocked = not cand or finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION")
        spend.record(
            ticket,
            r.get("modelVersion") or handle["model"],
            usd,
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


def unload(handle):
    handle.clear()
