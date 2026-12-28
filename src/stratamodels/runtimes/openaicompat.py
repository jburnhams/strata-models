"""A free OpenAI-compatible hosted API (runtimes `groq-api`, `anyapi-api`): the same Chat Completions dialect as NIM (runtimes/nim.py), one module
for several providers, each a thin file (groq.py, anyapi.py) naming its PROVIDER (keys.py, spend.py), BASE url and LABEL. No budget; every
call is written to the ledger. A 429 waits and tries again (`tries`, default 3; 1 where another model follows in the group).

options (models.toml):
  model     the vendor's model id
  base_url  another endpoint (default the provider's)
  extra     fields added to every request body
  limits    rate limits [{ calls = 100, per = "minute" }] (a call that would pass one waits: runtimes/cloud.py); `rpm = N` is short for the first
  tries     calls made at one 429 before it fails
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
Params and result: runtimes/cloud.py. Calls are streamed (runtimes/sse.py). Uses no GPU here."""

import functools
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

TRIES = 3


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


def load(model, models_dir, provider, base, label, replay=False):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no {label} model id (options.model)")
    try:
        keys.get(
            provider
        )  # checked now, read again per call: a key put in the file later is picked up without a restart
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        provider=provider,
        label=label,
        replay=replay,  # the vendor takes the model's thinking back (cloud.with_reasoning)
        model=o["model"],
        tries=int(o.get("tries") or TRIES),
        limits=cloud.limits_of(o),
        gate=cloud.gate_key(f"{provider}-api", o["model"]),
        url=(o.get("base_url") or base).rstrip("/") + "/chat/completions",
        extra=dict(o.get("extra") or {}),
        idle_timeout=o.get("idle_timeout"),
    )


def _chat_body(handle, job):
    """A multi-turn chat: the messages are already OpenAI-style (the API's own), so they go through with the system prompt first; tools
    are OpenAI function tools, passed on as they are (NIM's endpoint speaks that dialect, unlike Claude's)."""
    msgs = ([{"role": "system", "content": job["system"]}] if job["system"] else []) + (
        cloud.with_reasoning(job, handle["provider"], handle["model"])
        if handle.get("replay")
        else list(job["messages"])
    )
    b = dict(model=handle["model"], messages=msgs, max_tokens=job["max_tokens"], **handle["extra"])
    if job.get("tools"):
        b["tools"] = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in job["tools"]]
        if job.get("tool_choice") is not None:
            b["tool_choice"] = job["tool_choice"]
    if job["schema"]:
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": cloud.portable(job["schema"]), "strict": True},
        }
    return b


def body(handle, job):
    if job.get("messages"):
        return _chat_body(handle, job)
    content = [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{b}"}} for _, m, b in job["images"]] + [
        {"type": "text", "text": job["text"]}
    ]
    msgs = ([{"role": "system", "content": job["system"]}] if job["system"] else []) + [
        {"role": "user", "content": content if job["images"] else job["text"]}
    ]
    b = dict(model=handle["model"], messages=msgs, max_tokens=job["max_tokens"], **handle["extra"])
    if job["schema"]:
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": cloud.portable(job["schema"]), "strict": True},
        }
    return b


def run(handle, params, post=None, sleep=time.sleep):
    job = cloud.parse(params)
    b = body(handle, job)
    log = cloud.logged(job)
    if post is None:
        post = functools.partial(
            sse.openai_chat, idle_s=sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"))
        )
    return sse.retrying(lambda: _call(handle, job, b, log, post, sleep))


def _call(handle, job, b, log, post, sleep):
    ticket = spend.reserve(handle["provider"], 0.0)
    t0 = time.perf_counter()
    tries = handle.get("tries") or TRIES
    for attempt in range(tries):
        try:
            cloud.wait_turn(
                handle["gate"],
                handle.get("limits") or [],
                sleep,
                lambda since: spend.call_times(handle["provider"], since, handle["model"], handle["key"]),
            )
            r = post(
                handle["url"],
                b,
                {"authorization": f"Bearer {keys.get(handle['provider'])}", "user-agent": "strata-models"},
            )
            break
        except cloud.HttpError as e:
            if e.status == 429 and attempt + 1 < cloud.tries(tries):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            spend.record(
                ticket,
                handle["model"],
                ok=False,
                error=str(e)[:2000],
                seconds=round(time.perf_counter() - t0, 2),
                model_key=handle["key"],
                request=log,
            )
            raise RunError(f"{handle['label']} {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            spend.record(
                ticket,
                handle["model"],
                ok=False,
                error=str(e)[:2000],
                seconds=round(time.perf_counter() - t0, 2),
                model_key=handle["key"],
                request=log,
            )
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = cloud.openai_tool_calls(msg)
    u = r.get("usage") or {}
    tin, tout = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    cut = r.get("cut")
    if not u and cut:
        tin, tout = sse.estimate(b, text)
    lost = cut is not None and not sse.usable(text, tool_calls, job["schema"])
    spend.record(
        ticket,
        r.get("model") or handle["model"],
        0.0,
        tokens_in=tin,
        tokens_out=tout,
        ok=not lost,
        error=f"stalled: {cut}" if cut else None,
        seconds=seconds,
        model_key=handle["key"],
        finish=ch.get("finish_reason"),
        request=log,
        response=text,
    )
    if lost:
        raise sse.Stalled(f"{handle['label']} stalled with nothing usable: {cut}")
    chat = {}
    if job.get("messages"):
        chat = dict(
            tool_calls=tool_calls, stop_reason=ch.get("finish_reason"), resolved_model=r.get("model") or handle["model"]
        )
        if handle.get("replay") and not cut:
            chat.update(cloud.reasoning_state(handle["provider"], handle["model"], cloud.openai_reasoning(msg)))
    return dict(
        dict(text=text) if tool_calls else cloud.answer(job, text, ch.get("finish_reason")),
        **chat,
        tokens_in=tin,
        tokens_out=tout,
        cost_usd=0.0,
        seconds=seconds,
        model=handle["key"],
        provider=handle["provider"],
        finish=ch.get("finish_reason"),
        **({"partial": True} if cut else {}),
    )


def unload(handle):
    handle.clear()
