"""The Claude API (runtime `claude-api`), through the official anthropic SDK, with the key from keys.py (ANTHROPIC_API_KEY) and every call
counted against the Claude budget (spend.py): the call's input is counted first (count_tokens, free), its worst case (that input plus
max_tokens of output) must fit what the budget has left, and the real cost is written to the ledger after.

options (models.toml):
  model   the Claude model id (claude-haiku-5-5)
  price   USD per million tokens (spend.py): a model without one is never loaded, so nothing runs unpriced
  effort  the default effort when a job gives none
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
Params and result: runtimes/cloud.py. Calls are streamed, with the idle limit of runtimes/sse.py. A refusal (stop_reason "refusal") fails the job; what it cost is still counted. Uses no GPU.
A job with `batch` in its params goes through the Message Batches API instead (batch_* below, driven by batches.py): half the price, an
answer within a day."""

import time
from types import SimpleNamespace

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

PROVIDER = "claude"


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


def load(model, models_dir, client=None):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Claude model id (options.model)")
    if not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: its spend could not be counted")
    if client is None:
        import anthropic

        try:
            key = keys.get(PROVIDER)
        except keys.MissingKey as e:
            raise RunError(str(e))
        client = anthropic.Anthropic(api_key=key, max_retries=2, timeout=600.0)
    return dict(
        key=model.key,
        model=o["model"],
        price=o["price"],
        effort=o.get("effort"),
        client=client,
        idle_timeout=o.get("idle_timeout"),
    )


def _content(job):
    return [
        {"type": "image", "source": {"type": "base64", "media_type": m, "data": b}} for _, m, b in job["images"]
    ] + [{"type": "text", "text": job["text"]}]


def _usage(u):
    return dict(
        tokens_in=int(getattr(u, "input_tokens", 0) or 0),
        tokens_out=int(getattr(u, "output_tokens", 0) or 0),
        cache_read=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_write=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )


def _data_uri_block(url):
    """Convert an OpenAI `data:<mime>;base64,<b64>` image_url into an Anthropic image block."""
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        raise RunError("only base64 data: image_url blocks are supported")
    head, b64 = url.split(";base64,", 1)
    mime = head[5:] or "image/png"
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}


def _anthropic_content(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return []
    blocks = []
    for p in content:
        if not isinstance(p, dict):
            continue
        if p.get("type") == "text":
            blocks.append({"type": "text", "text": str(p.get("text") or "")})
        elif p.get("type") == "image_url":
            iu = p.get("image_url") or {}
            blocks.append(_data_uri_block(iu.get("url") if isinstance(iu, dict) else iu))
    return blocks


THINKING = {
    "thinking": ("thinking", "signature"),
    "redacted_thinking": ("data",),
}  # what each block holds besides its type


def _reasoning(content):
    """An answer's blocks in their order, to be sent back with the next turn (`cloud.REASONING`): the thinking whole, the text, and each tool
    call by its place among the calls (the message carries it). None when it holds no thinking, or a block this does not know: Claude refuses
    a turn whose blocks are not the ones it gave, and one without any thinking is always valid."""
    out, calls = [], 0
    for b in content:
        kind = getattr(b, "type", None)
        if kind in THINKING:
            out.append({"type": kind, **{k: getattr(b, k, None) for k in THINKING[kind]}})
            if not out[-1]["signature" if kind == "thinking" else "data"]:
                return None  # a block whose signature never arrived
        elif kind == "text":
            out.append({"type": "text", "text": b.text})
        elif kind == "tool_use":
            out.append({"type": "tool_use", "call": calls})
            calls += 1
        else:
            return None
    return out if any(b["type"] in THINKING for b in out) else None


def _replayed(blocks, data):
    """An assistant turn's `blocks` (its text, then its calls) with the thinking `_reasoning` kept, in the order Claude gave them. A turn that is
    no longer what Claude said (its text or its calls edited since) goes without: its thinking belongs to the other one."""
    if not isinstance(data, list):
        return blocks
    texts = [b["text"] for b in data if b.get("type") == "text"]
    calls = [b for b in blocks if b["type"] == "tool_use"]
    if any(b["type"] not in ("text", "tool_use") for b in blocks):
        return blocks
    if "".join(b["text"] for b in blocks if b["type"] == "text") != "".join(texts):
        return blocks
    if [b["call"] for b in data if b.get("type") == "tool_use"] != list(range(len(calls))):
        return blocks
    return [
        calls[b["call"]] if b["type"] == "tool_use" else dict(b) for b in data if b.get("type") != "text" or b["text"]
    ]


def _anthropic_messages(messages, system, job=None):
    """Translate OpenAI-style messages (including system, vision blocks, tool_calls, and tool results) to Anthropic format. With the `job`
    they came in, an assistant turn gets its thinking back, from whichever Claude model (the API leaves out what the model cannot read)."""
    import json

    sys_parts = [system] if system else []
    out = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                sys_parts.append(str(m["content"]))
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": str(m.get("tool_call_id") or ""),
                "content": str(m.get("content") or ""),
            }
            if (
                out
                and out[-1]["role"] == "user"
                and isinstance(out[-1]["content"], list)
                and out[-1]["content"]
                and out[-1]["content"][0].get("type") == "tool_result"
            ):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            blocks = _anthropic_content(m.get("content"))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "input": parsed,
                    }
                )
            if data := cloud.carried(job or {}, i, PROVIDER):
                blocks = _replayed(blocks, data)
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            continue
        blocks = _anthropic_content(m.get("content"))
        out.append({"role": "user", "content": blocks or [{"type": "text", "text": ""}]})
    merged_sys = "\n\n".join(s for s in sys_parts if s)
    return out, (merged_sys or None)


def _anthropic_tools(tools):
    out = []
    for t in tools:
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        out.append(
            {
                "name": str(fn["name"]),
                "description": str(fn.get("description") or ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    if out:
        out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


def _mark_rolling_cache(msgs):
    """Put a cache breakpoint on the last block of the last message of a conversation that already has history.

    System and tools were cached already, but a tool loop re-sends its whole growing history every turn, so without this
    breakpoint every turn is billed at the full input price for all but the first few thousand tokens. The next turn's
    request starts with this one's, so it reads this prefix (the lookback finds the previous breakpoint). A single-message
    request has no later turn to read it, so it would only pay the write premium and is left alone."""
    if len(msgs) < 2:
        return
    blocks = msgs[-1].get("content")
    if (
        isinstance(blocks, list) and blocks and blocks[-1]["type"] not in THINKING
    ):  # a thinking block takes no breakpoint
        blocks[-1]["cache_control"] = {"type": "ephemeral"}


def _anthropic_tool_choice(tc):
    if tc is None or tc == "auto":
        return {"type": "auto"}
    if tc == "none":
        return {"type": "none"}
    if tc == "required":
        return {"type": "any"}
    if isinstance(tc, dict) and tc.get("type") == "function":
        name = (tc.get("function") or {}).get("name")
        if name:
            return {"type": "tool", "name": str(name)}
    return None


def _request(handle, job):
    """(request, output_config, log) of one job's call: what messages.create, count_tokens and a batch's entry share."""
    if job.get("messages"):
        msgs, merged_sys = _anthropic_messages(job["messages"], job["system"], job)
        _mark_rolling_cache(msgs)
        req = dict(model=handle["model"], messages=msgs)
        if merged_sys:
            req["system"] = [{"type": "text", "text": merged_sys, "cache_control": {"type": "ephemeral"}}]
        if job.get("tools"):
            req["tools"] = _anthropic_tools(job["tools"])
            choice = _anthropic_tool_choice(job.get("tool_choice"))
            if choice is not None:
                req["tool_choice"] = choice
    else:
        req = dict(model=handle["model"], messages=[{"role": "user", "content": _content(job)}])
        if job["system"]:
            req["system"] = job["system"]
    oc = {}
    if job["effort"] or handle["effort"]:
        oc["effort"] = job["effort"] or handle["effort"]
    if job["schema"]:
        oc["format"] = {"type": "json_schema", "schema": cloud.portable(job["schema"])}
    return req, oc, dict(cloud.logged(job), effort=oc.get("effort"))


def _failed(ticket, handle, e, t0, log):
    spend.record(
        ticket,
        handle["model"],
        ok=False,
        error=keys.redact(str(e))[:2000],
        seconds=round(time.perf_counter() - t0, 2),
        model_key=handle["key"],
        request=log,
    )


def _finish(handle, job, log, r, ticket, seconds, batch=None):
    """Record a call's answer `r` (a Message) against its ticket and return the job's result; a refusal or an answer that is not one raises
    RunError, after the row is written. `batch`: the vendor's batch id it came in, priced at the batch discount."""
    u = _usage(r.usage)
    usd = spend.cost(handle["price"], **u, batch=batch is not None)
    list_usd = spend.list_cost(handle["price"], **u, batch=batch is not None)
    text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
    tool_calls = [
        {"id": str(b.id), "name": str(b.name), "arguments": dict(b.input or {})}
        for b in r.content
        if getattr(b, "type", None) == "tool_use"
    ]
    refused = r.stop_reason == "refusal"
    resolved = r.model or handle["model"]
    cut = getattr(r, "cut", None)
    lost = cut is not None and not sse.usable(text, tool_calls, job["schema"])
    spend.record(
        ticket,
        resolved,
        usd,
        list_cost_usd=list_usd,
        ok=not refused and not lost,
        error="refused" if refused else f"stalled: {cut} (tokens estimated)" if cut else None,
        seconds=seconds,
        model_key=handle["key"],
        finish=r.stop_reason,
        request=log,
        response=text,
        batch=batch,
        **u,
    )
    if refused:
        cat = getattr(getattr(r, "stop_details", None), "category", None)
        raise RunError(f"Claude declined this request (refusal{', ' + cat if cat else ''})")
    if lost:
        raise sse.Stalled(f"the Claude API stalled with nothing usable: {cut}")
    is_chat = bool(job.get("messages") or log.get("messages"))
    base = dict(text=text) if tool_calls else cloud.answer(job, text, r.stop_reason)
    out = dict(
        base,
        tokens_in=u["tokens_in"] + u["cache_read"] + u["cache_write"],
        tokens_out=u["tokens_out"],
        cost_usd=round(usd, 6),
        list_cost_usd=round(list_usd, 6),
        seconds=seconds,
        model=handle["key"],
        provider=PROVIDER,
        finish=r.stop_reason,
        **({"batch": batch} if batch is not None else {}),
        **({"partial": True} if cut else {}),
    )
    if is_chat:
        out.update(
            tool_calls=tool_calls,
            **({} if cut else cloud.reasoning_state(PROVIDER, handle["model"], _reasoning(r.content))),
            stop_reason=r.stop_reason,
            resolved_model=resolved,
            cache_read=u["cache_read"],
            cache_write=u["cache_write"],
            usage=dict(
                tokens_in=u["tokens_in"] + u["cache_read"] + u["cache_write"],
                tokens_out=u["tokens_out"],
                cache_read=u["cache_read"],
                cache_write=u["cache_write"],
                cost_usd=round(usd, 6),
                list_cost_usd=round(list_usd, 6),
            ),
            **({"batch_id": batch} if batch is not None else {}),
        )
    return out


def _partial(snapshot, whole, why, req):
    """What a cut stream had: its text, and the tool calls whose block closed (a half-written one is dropped, not guessed)."""
    content = [
        b
        for i, b in enumerate(snapshot.content if snapshot else [])
        if getattr(b, "type", None) == "text" or i in whole
    ]
    u = getattr(snapshot, "usage", None)
    tin, tout = sse.estimate(req, "".join(getattr(b, "text", "") for b in content))
    return SimpleNamespace(
        model=getattr(snapshot, "model", None),
        stop_reason=sse.CUT_FINISH,
        stop_details=None,
        content=content,
        cut=why,
        usage=SimpleNamespace(
            input_tokens=getattr(u, "input_tokens", None) or tin,
            output_tokens=max(tout, getattr(u, "output_tokens", 0) or 0),
            cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0),
            cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0),
        ),
    )


def _hang_up(stream):
    response = getattr(stream, "response", None)
    net = getattr(response, "extensions", {}).get("network_stream")
    sse.hang_up(net.get_extra_info("socket") if net else None)


def _stream(client, request, idle_s):
    """The Message of a streamed call; cut short (quiet for `idle_s`, broken, over sse.TOTAL_S), what had arrived of it. The SDK's own
    errors for a refused or unreachable request are raised as they are."""
    import anthropic

    read = idle_s or sse.TOTAL_S
    if hasattr(client, "with_options"):
        client = client.with_options(timeout=anthropic.Timeout(600.0, read=read))
    snapshot, whole, why, over = None, set(), None, None
    try:
        # the deadline hangs the connection up: pings keep a read alive and the SDK never shows them to this loop
        with client.messages.stream(**request) as stream, sse.deadline(sse.TOTAL_S, lambda: _hang_up(stream)) as over:
            for event in stream:
                snapshot = stream.current_message_snapshot
                if event.type == "content_block_stop":
                    whole.add(event.index)
    except anthropic.APITimeoutError:
        why = f"no data for {read:g} s"
    except anthropic.APIConnectionError as e:  # once the stream has begun, the SDK reports a broken connection as this
        if snapshot is None:
            raise
        why = f"the stream broke: {e}"
    except anthropic.APIError:
        raise
    except Exception as e:  # the HTTP library's own errors come through unwrapped once the stream has begun
        if not type(e).__module__.startswith(("httpx", "httpcore")):
            raise
        why = f"no data for {read:g} s" if "Timeout" in type(e).__name__ else f"the stream broke: {e}"
    if snapshot is not None and getattr(snapshot, "stop_reason", None):
        return snapshot  # whole, even if the stream's end was lost
    if over is not None and over.is_set():
        why = f"still unfinished after {sse.TOTAL_S:g} s"
    return _partial(snapshot, whole, keys.redact(why or "the stream ended without a stop reason"), request)


def run(handle, params):
    job = cloud.parse(params)
    idle = sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"))
    return sse.retrying(lambda: _call(handle, job, idle))


def _call(handle, job, idle):
    import anthropic

    client = handle["client"]
    req, oc, log = _request(handle, job)
    try:
        n_in = client.messages.count_tokens(**req).input_tokens
    except anthropic.APIError as e:
        raise RunError(keys.redact(f"Claude API refused to count the request: {e}"))
    # Chat requests attach ephemeral cache_control breakpoints (billed at 1.25x on cache write): reserve that headroom.
    reserve_in = int(n_in * 1.25) + 1 if job.get("messages") else n_in
    ticket = spend.reserve(PROVIDER, spend.worst(handle["price"], reserve_in, job["max_tokens"]))
    t0 = time.perf_counter()
    try:
        r = _stream(client, dict(max_tokens=job["max_tokens"], **req, **({"output_config": oc} if oc else {})), idle)
    except anthropic.APIStatusError as e:  # a refused request (400, 401, 429, 5xx) is not billed
        _failed(ticket, handle, e, t0, log)
        raise RunError(keys.redact(f"Claude API {e.status_code}: {e.message}"))
    except anthropic.APIConnectionError as e:
        _failed(ticket, handle, e, t0, log)
        raise RunError(keys.redact(f"could not reach the Claude API: {e}"))
    return _finish(handle, job, log, r, ticket, round(time.perf_counter() - t0, 2))


# ---- the Message Batches API (batches.py drives these) -----------------------------------------------------------------------------------
# Half price, answered within 24 hours (most within one). The same request as run() sends, as one entry of a batch. Its worst case is bounded
# without count_tokens (which would send every picture twice): a token is at least one byte of text, and a picture is at most IMAGE_TOKENS
# (Claude scales a picture down to fit, and LONG_EDGE x LONG_EDGE / 750 pixels a token is under 9 000), plus OVERHEAD for the framing and the
# structured-output instructions. The real usage, priced at the batch rate, is what the ledger records.
IMAGE_TOKENS = 10_000
OVERHEAD = 2_000


def _bound(job, body):
    import json

    if job.get("messages"):
        img_count = sum(
            1
            for m in body.get("messages", [])
            for b in (m.get("content") if isinstance(m.get("content"), list) else [])
            if isinstance(b, dict) and b.get("type") == "image"
        )
        # Count non-image text/tool JSON bytes so base64 bytes do not inflate the token upper bound.
        stripped = [
            dict(
                m,
                content=[b for b in m["content"] if not (isinstance(b, dict) and b.get("type") == "image")]
                if isinstance(m.get("content"), list)
                else m.get("content"),
            )
            for m in body.get("messages", [])
        ]
        text = len(json.dumps(stripped).encode()) + len(json.dumps(body.get("system") or "").encode())
        tools_bytes = len(json.dumps(body.get("tools") or []).encode())
        return text + tools_bytes + IMAGE_TOKENS * img_count + OVERHEAD
    text = len((job["text"] or "").encode()) + len((job["system"] or "").encode())
    fmt = body.get("output_config", {}).get("format")
    schema = len(json.dumps(fmt)) * 2 if fmt else 0
    return text + schema + IMAGE_TOKENS * len(job["images"]) + OVERHEAD


def batch_request(handle, params):
    """(the entry's params, its worst case in USD at the batch price, the request as the ledger logs it: what batch_answer reads the answer
    by, kept with the batch) for one job. RunError for params that could not be sent."""
    job = cloud.parse(params)
    req, oc, log = _request(handle, job)
    body = dict(max_tokens=job["max_tokens"], **req, **({"output_config": oc} if oc else {}))
    bound = _bound(job, body)
    reserve_in = int(bound * 1.25) + 1 if job.get("messages") else bound
    return body, spend.worst(handle["price"], reserve_in, job["max_tokens"], batch=True), log


def batch_submit(handle, entries):
    """Send [(custom_id, params)] as one batch; returns the vendor's batch id. RunError when it is refused (nothing is billed)."""
    import anthropic

    try:
        b = handle["client"].messages.batches.create(requests=[{"custom_id": c, "params": p} for c, p in entries])
    except anthropic.APIStatusError as e:
        raise RunError(keys.redact(f"Claude API {e.status_code} refused the batch: {e.message}"))
    except anthropic.APIConnectionError as e:
        raise RunError(keys.redact(f"could not reach the Claude API: {e}"))
    return b.id


COUNTS = ("processing", "succeeded", "errored", "canceled", "expired")


def batch_poll(handle, vendor_id):
    """(processing status: in_progress | canceling | ended, {processing, succeeded, errored, canceled, expired}). Lets an APIError through:
    a poll that fails is tried again at the next one."""
    b = handle["client"].messages.batches.retrieve(vendor_id)
    rc = b.request_counts
    return b.processing_status, {k: int(getattr(rc, k, 0) or 0) for k in COUNTS}


def batch_results(handle, vendor_id):
    """(custom_id, outcome) of an ended batch, in any order; an outcome's type is succeeded (its message), errored, canceled or expired."""
    for r in handle["client"].messages.batches.results(vendor_id):
        yield r.custom_id, r.result


def batch_answer(handle, log, outcome, ticket, vendor_id, seconds):
    """A job's result from its outcome in the batch, recorded against its ticket; RunError for one that failed (recorded too, at no cost: the
    vendor bills only the entries that succeed). `log` is the job's request as batch_request logged it when the batch was sent (a preset
    edited since does not change how the answer is read), `handle` the model as it was then (its price)."""
    log = dict(log, batch=vendor_id)
    kind = getattr(outcome, "type", None)
    if kind != "succeeded":
        err = getattr(getattr(outcome, "error", None), "error", None)
        why = (
            f"{getattr(err, 'type', 'error')}: {getattr(err, 'message', '')}"
            if kind == "errored"
            else f"the batch entry {kind}"
        )
        spend.record(
            ticket,
            handle["model"],
            ok=False,
            error=keys.redact(why)[:2000],
            seconds=seconds,
            model_key=handle["key"],
            request=log,
            batch=vendor_id,
        )
        raise RunError(keys.redact(f"Claude batch {vendor_id}: {why}"))
    return _finish(handle, dict(schema=log.get("schema")), log, outcome.message, ticket, seconds, batch=vendor_id)


def unload(handle):
    c = handle.get("client")
    if c is not None and hasattr(c, "close"):
        c.close()
    handle.clear()
