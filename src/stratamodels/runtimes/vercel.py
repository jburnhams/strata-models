"""Vercel AI Gateway (runtime `vercel-api`): the open-weight models a Vercel Token Pass covers, through the gateway's OpenAI-compatible Chat
Completions endpoint (https://ai-gateway.vercel.sh/v1), key AI_GATEWAY_API_KEY (keys.py).

Every request is pinned to the pass (`providerOptions.gateway.only = ["token-pass"]`): a standard key would otherwise fall back to the team's
paid gateway credits when the pass, or its 5-hour window, runs out. Pinned, such a call is refused and a group goes on to its next model. The
pass keeps no prompts and trains on none (zero data retention); `disallowPromptTraining` is sent as well. A model the pass does not cover cannot
be served by this runtime.

options (models.toml):
  model     the gateway model id (zai/glm-5.3-flash)
  price     USD of the allowance per million tokens, as `promo = true` over the vendor's list price (spend.py). The reply says what a call
            cost (`usage.cost`, and `usage.market_cost` at list price), which is what is counted; the table prices a reply that does not, and
            is the worst case held before a call
  effort    how hard it thinks when the job does not say: low | medium | high. These models all think inside max_tokens, so room is added
  limits    rate limits, as for the other API runtimes (runtimes/cloud.py); `rpm = N` is short for one a minute
  tries     calls made at one 429 before it fails (default 3)
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
Params and result: runtimes/cloud.py. Calls are streamed (runtimes/sse.py). The allowance: vercelplan.py. Uses no GPU here."""

import functools
import json
import time

from stratamodels import keys, spend, vercelplan
from stratamodels.runtimes import RunError, cloud, openrouter, sse

PROVIDER = "vercel"
BASE = "https://ai-gateway.vercel.sh/v1"
PIN = ["token-pass"]
TRIES = 3
ROOM = {"low": 2048, "medium": 8192, "high": 16384}  # extra max_tokens for thinking
waits = openrouter.waits


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Vercel model id (options.model)")
    if not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: its spend could not be counted")
    if o.get("effort") is not None and o["effort"] not in cloud.EFFORTS:
        raise RunError(f"effort is one of {', '.join(cloud.EFFORTS)}")
    try:
        keys.get(PROVIDER)  # read again per call: a key put in the file later is picked up without a restart
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        model=o["model"],
        price=o["price"],
        effort=o.get("effort"),
        tries=int(o.get("tries") or TRIES),
        idle_timeout=o.get("idle_timeout"),
        limits=cloud.limits_of(o),
        gate=cloud.gate_key("vercel-api", o["model"]),
        url=(o.get("base_url") or BASE).rstrip("/") + "/chat/completions",
    )


def body(handle, job):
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
        max_tokens=job["max_tokens"] + ROOM[effort or "medium"],  # with no effort named they still think
        providerOptions={"gateway": {"only": PIN, "disallowPromptTraining": True}},
    )
    if effort:
        b["reasoning"] = {"effort": effort}
    if job.get("temperature") is not None:
        b["temperature"] = job["temperature"]
    if job.get("tools") and job.get("tool_choice") != "none":
        b["tools"] = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in job["tools"]]
        if job.get("tool_choice") is not None:
            b["tool_choice"] = job["tool_choice"]
    if job["schema"]:
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": cloud.portable(job["schema"])},
        }
    return b


def _listed(r, handle, now, usage):
    """The call at list price: what the reply says, else the price table."""
    c = (r.get("usage") or {}).get("market_cost")
    if isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0:
        return float(c)
    return spend.list_cost(handle["price"], now=now, **usage)


def run(handle, params, post=None, sleep=time.sleep):
    job = cloud.parse(params)
    b = body(handle, job)
    log = cloud.logged(job)
    if post is None:
        idle = sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"), sse.THINKING_IDLE_S)
        post = functools.partial(sse.openai_chat, idle_s=idle)

    def once():
        now = spend.clock()
        ticket = spend.reserve(
            PROVIDER, spend.worst(handle["price"], openrouter.input_bound(b), b["max_tokens"], now=now), now=now
        )
        try:
            return _call(handle, job, b, log, ticket, post, sleep, now)
        finally:
            spend.release(ticket)
            vercelplan.forget()  # the pass has moved: the next reading is fresh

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
                handle["gate"],
                handle.get("limits") or [],
                sleep,
                lambda since: spend.call_times(PROVIDER, since, handle["model"], handle["key"]),
            )
            r = post(handle["url"], b, {"authorization": f"Bearer {keys.get(PROVIDER)}", "user-agent": "strata-models"})
            break
        except cloud.HttpError as e:
            if e.status == 429 and attempt + 1 < cloud.tries(tries):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"Vercel AI Gateway {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    if r.get("error") and not r.get("choices"):
        e = cloud.HttpError(500, keys.redact(json.dumps(r["error"])))
        failed(e)
        raise RunError(f"Vercel AI Gateway {e.status}: {e.body[:300]}")
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = cloud.openai_tool_calls(msg)
    finish = ch.get("finish_reason")
    resolved = r.get("model") or handle["model"]
    u = openrouter._usage(r)
    cut = r.get("cut")
    if not r.get("usage"):  # cut before the vendor said what it used: count an estimate rather than nothing
        tin, tout = sse.estimate(b, text + json.dumps(tool_calls))
        u = dict(tokens_in=tin, tokens_out=tout, cache_read=0, cache_write=0)
    usd = openrouter.charged(r)  # usage.cost: what came out of the allowance
    if usd is None:
        usd = spend.cost(handle["price"], now=now, **u)
    list_usd = _listed(r, handle, now, u)
    lost = cut is not None and not sse.usable(text, tool_calls, job["schema"])
    answer, unusable = None, None
    if not lost and not tool_calls:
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
        request=log,
        response=text,
        **u,
    )
    if lost:
        raise sse.Stalled(f"Vercel AI Gateway stalled with nothing usable: {cut}")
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
        finish=finish,
        **({"partial": True} if cut else {}),
    )
    if job.get("messages"):  # what the other API runtimes return, so the chat endpoint reads all alike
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
