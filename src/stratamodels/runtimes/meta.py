"""Meta Model API (runtime `meta-api`): Meta's hosted Muse models through its OpenAI-compatible Chat Completions
(https://api.meta.ai/v1; it replaced the Llama API), key META_MODEL_API_KEY (keys.py). Paid per token against `meta_budget_usd`
(spend.py). A 429 waits and tries again, up to three times.

options (models.toml):
  model     the Meta model id (muse-spark-1.3). A *-contributor id is far cheaper because Meta trains on what it is sent.
  price     USD per million tokens (spend.py)
  effort    how hard it thinks when the job does not say (low | medium | high)
  limits    the vendor's rate limits: [{ calls = 250, per = "minute" }, { calls = 5000, per = "day" }] (`per`: second, minute, hour, day, week or a
            number of seconds); `rpm = 250` is short for the first. A call that would pass one waits (a wait of over five minutes fails as
            a rate limit, so a group moves on); the share used counts in the group balancing. See runtimes/cloud.py
  idle_timeout  seconds without data before a call is cancelled, when the job does not say
  base_url  another endpoint (default the one above)
Params and result: runtimes/cloud.py. Calls are streamed (runtimes/sse.py). Uses no GPU here.

Meta's limit counts thinking as well as the answer, and at `high` the cloud default of 2048 came back empty (finish `length`,
2026-12-08), so ROOM for the effort is added on top of the job's max_tokens.

Meta has no free token count, so the budget reserves an upper bound before the call: a token per byte of the text sent, plus
IMAGE_TOKENS a picture."""

import functools
import json
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

PROVIDER = "meta"
BASE = "https://api.meta.ai/v1"
TRIES = 3
ROOM = {
    "low": 4096,
    "medium": 8192,
    "high": 16384,
}  # measured at high: 3.5k (Ember) and 6k (Spark) tokens on a hard puzzle
IMAGE_TOKENS = 8000  # well over a picture at cloud.LONG_EDGE (Meta: about 1,500 at 1280 px, growing with resolution)


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Meta model id (options.model)")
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
        idle_timeout=o.get("idle_timeout"),
        limits=cloud.limits_of(o),
        gate=cloud.gate_key("meta-api", o["model"]),
        url=(o.get("base_url") or BASE).rstrip("/") + "/chat/completions",
    )


def body(handle, job):
    """The chat completion request. A chat job's messages are OpenAI-style already; any other job is one user turn."""
    if job.get("messages"):
        turns = list(job["messages"])
    else:
        if job.get("tools"):
            raise RunError("tools need a chat (messages) job: a prompt job has nowhere to return a tool call")
        content = [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{b}"}} for _, m, b in job["images"]]
        turns = [
            {"role": "user", "content": content + [{"type": "text", "text": job["text"]}] if content else job["text"]}
        ]
    msgs = ([{"role": "system", "content": job["system"]}] if job["system"] else []) + turns
    effort = job["effort"] or handle["effort"]
    # no effort named: the model's own, which is high or max
    b = dict(model=handle["model"], messages=msgs, max_completion_tokens=job["max_tokens"] + ROOM[effort or "high"])
    if effort:
        b["reasoning_effort"] = effort
    if job.get("temperature") is not None:
        b["temperature"] = job["temperature"]
    # Meta takes only tool_choice "auto" (its default): "none" is said by sending no tools, and a forced call cannot be asked for
    if job.get("tools") and job.get("tool_choice") not in (None, "auto", "none"):
        raise RunError(f"Meta takes tool_choice auto or none, not {job['tool_choice']!r}")
    if job.get("tools") and job.get("tool_choice") != "none":
        b["tools"] = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in job["tools"]]
        if job.get("tool_choice") is not None:
            b["tool_choice"] = job["tool_choice"]
    if job["schema"]:
        # not `strict`: that wants every property required, and the answer follows the schema either way
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": cloud.portable(job["schema"])},
        }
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
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return dict(
        tokens_in=max(int(u.get("prompt_tokens") or 0) - cached, 0),
        tokens_out=int(u.get("completion_tokens") or 0),  # thinking is counted in it
        cache_read=cached,
    )


def run(handle, params, post=None, sleep=time.sleep):
    job = cloud.parse(params)
    b = body(handle, job)
    log = cloud.logged(job)
    if post is None:
        idle = sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"), sse.THINKING_IDLE_S)
        post = functools.partial(sse.openai_chat, idle_s=idle)

    def once():
        now = (
            spend.clock()
        )  # one price basis for the reservation and the record, whichever side of a price change the call ends
        ticket = spend.reserve(
            PROVIDER, spend.worst(handle["price"], input_bound(b), b["max_completion_tokens"], now=now), now=now
        )
        try:
            return _call(handle, job, b, log, ticket, post, sleep, now)
        finally:
            spend.release(
                ticket
            )  # a reply that cannot be read must not keep its hold on the budget; recorded calls hold none

    return sse.retrying(once)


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

    for attempt in range(TRIES):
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
            if e.status == 429 and attempt + 1 < cloud.tries(TRIES):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"Meta Model API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = cloud.openai_tool_calls(msg)
    finish = ch.get("finish_reason")
    resolved = r.get("model") or handle["model"]
    u = _usage(r)
    cut = r.get("cut")
    if not r.get("usage"):  # cut before the vendor said what it used: count an estimate rather than nothing
        tin, tout = sse.estimate(b, text)
        u = dict(tokens_in=tin, tokens_out=tout, cache_read=0)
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
        request=log,
        response=text,
        **u,
    )
    if lost:
        raise sse.Stalled(f"Meta Model API stalled with nothing usable: {cut}")
    if unusable is not None:
        raise RunError(unusable)
    out = dict(
        dict(text=text) if tool_calls else answer,
        tokens_in=u["tokens_in"] + u["cache_read"],
        tokens_out=u["tokens_out"],
        cost_usd=round(usd, 6),
        list_cost_usd=round(list_usd, 6),
        seconds=seconds,
        model=handle["key"],
        provider=PROVIDER,
        finish=finish,
        **({"partial": True} if cut else {}),
    )
    if job.get("messages"):  # what the Claude and Gemini runtimes return, so the chat endpoint reads all alike
        out.update(
            tool_calls=tool_calls,
            stop_reason=finish,
            resolved_model=resolved,
            cache_read=u["cache_read"],
            usage=u,
        )
    return out


def unload(handle):
    handle.clear()
