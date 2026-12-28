"""OpenRouter (runtime `openrouter-api`): one key and one OpenAI-compatible Chat Completions endpoint (https://openrouter.ai/api/v1) that routes
to many vendors' models, key OPENROUTER_API_KEY (keys.py). Paid per token against `openrouter_budget_usd` (spend.py). A 429 waits and tries
again, up to three times.

options (models.toml):
  model     the OpenRouter model id (deepseek/deepseek-v4.1-flash; a `:free` suffix is the free variant, `:nitro` / `:floor` sort by speed / price)
  price     USD per million tokens (spend.py). OpenRouter passes the serving vendor's rate through, so this is the listed (cheapest) rate; it
            prices the call when the response carries no cost, gives `list_cost_usd`, and sets the ceiling the budget reserves (below)
  effort    how hard it thinks when the job does not say: low | medium | high. Sent as `reasoning: {effort}`, which a model without
            reasoning ignores. With none named the model's own default applies
  provider  OpenRouter's provider routing, merged over this runtime's defaults (https://openrouter.ai/docs/features/provider-routing): `order`,
            `only`, `ignore`, `allow_fallbacks`, `sort`, `zdr`, `data_collection`. Default `data_collection = "deny"`: only vendors whose policy says
            they do not store prompts or train on them are used (a model with no such vendor fails: set "allow" to take one that does). This is
            not zero retention: OpenRouter's separate `zdr = true` asks for zero-data-retention endpoints only, and even then its safety-retention
            endpoints follow the account's own privacy settings (openrouter.ai/docs/guides/privacy/provider-logging)
  max_price_factor  how far above `price` a routed vendor may charge, sent as `provider.max_price` (default 2; 0 sends none). The budget
            reserves at that ceiling, so while it is on a dearer vendor cannot take the key past its budget (with 0 there is no ceiling and the budget
            reserves at the listed price, which a dearer vendor can exceed); the real charge is what OpenRouter reports
  limits    rate limits: [{ calls = 20, per = "minute" }] (free models: 20 a minute, and a daily cap by credit balance); a call that would pass
            one waits (over five minutes fails as a rate limit, so a group moves on). `rpm = 20` is short for the first. See runtimes/cloud.py
  tries     calls made at one 429 before it fails (default 3, waiting the vendor's Retry-After between); 1 for a route that may be unreliable and
            has others behind it in its group, which then take over at once
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
  base_url  another endpoint (default the one above)
Params and result: runtimes/cloud.py. Calls are streamed (runtimes/sse.py). Uses no GPU here.

OpenRouter routes, so the same model id can be served by different vendors: the vendor that answered (`provider` in the response, e.g.
"Perplexity") is written to the ledger (`api_calls.served_by`) and returned as `served_by`; `resolved_model` is the model id it reports. `usage.cost`
(asked for with `usage: {include: true}`) is what OpenRouter charged in credits, in USD, and is the cost counted; without it the price table is used.

OpenRouter has no free token count, so the budget reserves an upper bound before the call: a token per byte of the text sent, plus
IMAGE_TOKENS a picture, priced at the ceiling above. Not served here: the Responses and Anthropic-style endpoints, plugins (web search),
and model fallbacks (`models`)."""

import functools
import json
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

PROVIDER = "openrouter"
BASE = "https://openrouter.ai/api/v1"
TRIES = 3
ROOM = {
    "low": 2048,
    "medium": 8192,
    "high": 16384,
}  # extra max_tokens for thinking, counted in the limit by most vendors; none when the job and the model name no effort
IMAGE_TOKENS = 8000  # a guess well over a picture at cloud.LONG_EDGE; vendors differ
MAX_PRICE_FACTOR = 2.0


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


PROVIDER_KEYS = (
    "order",
    "only",
    "ignore",
    "allow_fallbacks",
    "sort",
    "zdr",
    "data_collection",
    "quantizations",
    "require_parameters",
)


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no OpenRouter model id (options.model)")
    if o.get("price") is None:
        raise RunError(f"model {model.key} has no price in models.toml: its spend could not be counted")
    if o.get("effort") is not None and o["effort"] not in cloud.EFFORTS:
        raise RunError(f"effort is one of {', '.join(cloud.EFFORTS)}")
    route = dict(o.get("provider") or {})
    if set(route) - set(PROVIDER_KEYS):
        raise RunError(f"provider takes {', '.join(PROVIDER_KEYS)}, not {sorted(set(route) - set(PROVIDER_KEYS))}")
    try:
        factor = float(o.get("max_price_factor", MAX_PRICE_FACTOR))
    except (TypeError, ValueError):
        raise RunError("max_price_factor is a number")
    if factor < 0:
        raise RunError("max_price_factor is 0 (no ceiling) or more")
    try:
        keys.get(PROVIDER)  # read again per call: a key put in the file later is picked up without a restart
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        model=o["model"],
        price=o["price"],
        effort=o.get("effort"),
        route=route,
        max_price_factor=factor,
        tries=int(o.get("tries") or TRIES),
        idle_timeout=o.get("idle_timeout"),
        limits=cloud.limits_of(o),
        gate=cloud.gate_key("openrouter-api", o["model"]),
        url=(o.get("base_url") or BASE).rstrip("/") + "/chat/completions",
    )


def ceiling(handle, now=None):
    """The dearest rate a routed vendor may charge, as a price table: `price` now, times max_price_factor. None when the factor is 0."""
    f = handle.get("max_price_factor", MAX_PRICE_FACTOR)
    p = spend.price_now(handle["price"], now)
    if not f or not p:
        return None
    top_in = max(float(p["input"]), float(p.get("input_over", 0) or 0)) * f
    top_out = max(float(p["output"]), float(p.get("output_over", 0) or 0)) * f
    return dict(input=top_in, output=top_out, cache_read=top_in, cache_write=top_in * 1.25)


def body(handle, job, now=None):
    """The chat completion request. A chat job's messages are OpenAI-style already; any other job is one user turn."""
    if job.get("messages"):
        turns = cloud.with_reasoning(job, PROVIDER, handle["model"])
    else:
        if job.get("tools"):
            raise RunError("tools need a chat (messages) job: a prompt job has nowhere to return a tool call")
        content = [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{b}"}} for _, m, b in job["images"]]
        turns = [
            {"role": "user", "content": content + [{"type": "text", "text": job["text"]}] if content else job["text"]}
        ]
    msgs = ([{"role": "system", "content": job["system"]}] if job["system"] else []) + turns
    effort = job["effort"] or handle["effort"]
    b = dict(
        model=handle["model"],
        messages=msgs,
        max_tokens=job["max_tokens"] + (ROOM[effort] if effort else 0),
        usage={"include": True},  # the response says what OpenRouter charged (usage.cost)
    )
    if effort:
        b["reasoning"] = {"effort": effort}
    if job.get("temperature") is not None:
        b["temperature"] = job["temperature"]
    route = {"data_collection": "deny", **(handle.get("route") or {})}
    cap = ceiling(handle, now)
    if cap and "max_price" not in route:
        route["max_price"] = {"prompt": round(cap["input"], 6), "completion": round(cap["output"], 6)}
    b["provider"] = route
    if job.get("tools") and job.get("tool_choice") != "none":
        b["tools"] = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in job["tools"]]
        if job.get("tool_choice") is not None:
            b["tool_choice"] = job["tool_choice"]
    if job["schema"]:
        # not `strict`: that wants every property required, and the answer follows the schema either way; a vendor that cannot
        # honour response_format is skipped, rather than the schema silently ignored
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": cloud.portable(job["schema"])},
        }
        b["provider"].setdefault("require_parameters", True)
    return b


def input_bound(b):
    """The most input tokens the request can be: its bytes without the pictures' base64, plus IMAGE_TOKENS a picture."""
    pictures = 0

    def strip(x):
        nonlocal pictures
        if isinstance(x, list):
            return [strip(v) for v in x]
        if not isinstance(x, dict):
            return x
        if x.get("type") == "image_url":
            pictures += 1
            return {"type": "image_url"}
        return {k: strip(v) for k, v in x.items()}

    text = json.dumps(strip(b), ensure_ascii=False)
    return len(text.encode()) + pictures * IMAGE_TOKENS


def _usage(r):
    u = r.get("usage") or {}
    d = u.get("prompt_tokens_details") or {}
    cached = int(d.get("cached_tokens") or 0)
    written = int(d.get("cache_write_tokens") or 0)
    return dict(
        tokens_in=max(int(u.get("prompt_tokens") or 0) - cached - written, 0),
        tokens_out=int(u.get("completion_tokens") or 0),  # reasoning is counted in it
        cache_read=cached,
        cache_write=written,
    )


def charged(r):
    """What OpenRouter says it charged for the call (usage.cost, USD), or None when the response does not say."""
    c = (r.get("usage") or {}).get("cost")
    return float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0 else None


def run(handle, params, post=None, sleep=time.sleep):
    job = cloud.parse(params)
    body(handle, job)  # refuses a request it cannot make before anything is reserved
    log = cloud.logged(job)
    if post is None:
        idle = sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"), sse.THINKING_IDLE_S)
        post = functools.partial(sse.openai_chat, idle_s=idle)

    def once():
        now = spend.clock()  # one price basis for the request's ceiling, the reservation and the record, whichever side of a price change the call ends
        b = body(handle, job, now)
        ticket = spend.reserve(
            PROVIDER,
            spend.worst(ceiling(handle, now) or handle["price"], input_bound(b), b["max_tokens"], now=now),
            now=now,
        )
        try:
            return _call(handle, job, b, log, ticket, post, sleep, now)
        finally:
            spend.release(
                ticket
            )  # a reply that cannot be read must not keep its hold on the budget; recorded calls hold none

    return sse.retrying(once, again=cloud.tries(handle.get("tries", TRIES)) > 1)


def _call(handle, job, b, log, ticket, post, sleep, now):
    t0 = time.perf_counter()

    def failed(e):
        spend.record(
            ticket,
            handle["model"],
            ok=False,
            error=str(e)[:2000],
            seconds=round(time.perf_counter() - t0, 2),
            model_key=handle["key"],
            request=log,
        )

    tries = handle.get("tries") or TRIES
    for attempt in range(tries):
        try:
            cloud.wait_turn(
                handle.get("gate") or handle["model"],
                handle.get("limits") or [],
                sleep,
                lambda since: spend.call_times(PROVIDER, since, handle["model"], handle["key"]),
            )
            r = post(handle["url"], b, {"authorization": f"Bearer {keys.get(PROVIDER)}"})
            break
        except cloud.HttpError as e:
            if e.status == 429 and attempt + 1 < cloud.tries(tries):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"OpenRouter API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    if r.get("error") and not r.get("choices"):  # an error answered whole, with a 200
        code = r["error"].get("code") if isinstance(r["error"], dict) else None
        e = cloud.HttpError(
            code if isinstance(code, int) else 500, keys.redact(json.dumps(r["error"]))
        )  # the ledger keeps it for good
        failed(e)
        raise RunError(f"OpenRouter API {e.status}: {e.body[:300]}")
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = cloud.openai_tool_calls(msg)
    finish = ch.get("finish_reason")
    resolved = r.get("model") or handle["model"]
    served_by = r.get("provider") if isinstance(r.get("provider"), str) else None  # the vendor OpenRouter routed to
    u = _usage(r)
    cut = r.get("cut")
    if not r.get("usage"):  # cut before the vendor said what it used: count an estimate rather than nothing
        tin, tout = sse.estimate(
            b, text + json.dumps(tool_calls)
        )  # tool calls are output too; reasoning is not seen, so this is a floor
        u = dict(tokens_in=tin, tokens_out=tout, cache_read=0, cache_write=0)
    usd = charged(
        r
    )  # what OpenRouter billed, whichever vendor served it; the price table when the response does not say
    if usd is None:
        usd = spend.cost(handle["price"], now=now, **u)
    list_usd = spend.list_cost(handle["price"], now=now, **u)
    lost = cut is not None and not sse.usable(text, tool_calls, job["schema"])
    answer, unusable = None, None
    if (
        not lost and not tool_calls
    ):  # an empty or unparseable answer is a failed call in the ledger, though it is charged
        try:
            answer = cloud.answer(job, text, finish)
        except RunError as e:
            unusable = str(e)
    spend.record(
        ticket,
        resolved,
        usd,
        list_cost_usd=list_usd,
        ok=not lost and unusable is None,
        error=unusable or (f"stalled: {cut} (tokens estimated)" if cut else None),
        seconds=seconds,
        model_key=handle["key"],
        finish=finish,
        served_by=served_by,
        request=log,
        response=text,
        **u,
    )
    if lost:
        raise sse.Stalled(f"OpenRouter API stalled with nothing usable: {cut}")
    if unusable is not None:
        raise RunError(unusable)
    out = dict(
        dict(text=text) if tool_calls else answer,
        tokens_in=u["tokens_in"] + u["cache_read"] + u["cache_write"],
        tokens_out=u["tokens_out"],
        cost_usd=round(usd, 6),
        list_cost_usd=round(list_usd, 6),
        seconds=seconds,
        model=handle["key"],
        provider=PROVIDER,
        served_by=served_by,
        finish=finish,
        **({"partial": True} if cut else {}),
    )
    if job.get("messages"):  # what the Claude and Gemini runtimes return, so the chat endpoint reads all alike
        out.update(
            tool_calls=tool_calls,
            **({} if cut else cloud.reasoning_state(PROVIDER, handle["model"], cloud.openai_reasoning(msg))),
            stop_reason=finish,
            resolved_model=resolved,
            cache_read=u["cache_read"],
            usage=u,
        )
    return out


def unload(handle):
    handle.clear()
