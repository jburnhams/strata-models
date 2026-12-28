"""OpenCode Zen/Go API (runtime `opencode-api`): the models OpenCode serves, called directly over its OpenAI-compatible Chat Completions
instead of through `opencode run` (runtimes/subscription.py, `opencode-cli`): no process per call, streamed, token usage counted. Probed
2026-12-11 with a key from the console (opencode.ai): `GET https://opencode.ai/zen/go/v1/models` and a chat completion on
`iceman-contributor-free` and `glm-5.3` answered; Zen's own free models (`opencode/*-free`) answer 429 "Free usage limit reached. Free models
work in OpenCode" with an API key, so those stay on `opencode-cli`.

Key OPENCODE_API_KEY (keys.py). The Go plan is flat-rate, so there is no budget: the call is counted in the ledger under provider `opencode`
(cost 0, tokens kept) and allowed by the same Go windows as `opencode-cli` (backend `opencode`, read through the CLI's own server).

options (models.toml):
  model     the OpenCode model id on that endpoint (iceman-contributor-free, glm-5.3)
  endpoint  `go` (default, https://opencode.ai/zen/go/v1) or `zen` (https://opencode.ai/zen/v1); base_url overrides both
  effort    reasoning_effort sent when the job names none (low | medium | high); unset sends nothing
  min_left  the share of the Go plan's windows (rolling, weekly, monthly: read through the CLI's own server, as for `opencode-cli`) that must
            be left for a call to be made; default 0 (a free model: no check). A Go model that spends the plan sets its own (e.g. 0.10)
  flatten_tools  send tool calls and tool results in the history as plain text (the free SubQ Savant's gateway refuses a non-empty tool result)
  limits, idle_timeout, price: as for runtimes/subq.py (price defaults to free)
  list_price  what a plan-covered model would cost at the vendor's list (input, output, cache_read per million tokens): sets `list_cost_usd`
              only; the charge (`cost_usd`) stays `price`, so a zero price still makes the model free to the router
Every Go request must carry an `x-opencode-session` header, or the gateway answers 400 MissingSessionID: one id per call here.
`-contributor` models: the provider may train on what is sent (Jonathan, 2026-12-11: personal material is fine for those)."""

import functools
import json
import time
import uuid

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, sse

PROVIDER = "opencode"
BASES = {"go": "https://opencode.ai/zen/go/v1", "zen": "https://opencode.ai/zen/v1"}
TRIES = 3
EFFORTS = ("low", "medium", "high")
ROOM = 4096  # a reasoning model's thinking counts in max_tokens: added on top of the job's
IMAGE_TOKENS = 8000  # a guess well over a picture at cloud.LONG_EDGE


def waits(options):
    """A hosted API call spends its time waiting for the vendor, so many run at once (the scheduler's wait lane, capped per model by
    the option `parallel`), not one at a time like a call that holds a worker."""
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no OpenCode model id (options.model)")
    if o.get("endpoint", "go") not in BASES:
        raise RunError(f"endpoint is one of {', '.join(BASES)}")
    if o.get("effort") is not None and o["effort"] not in EFFORTS:
        raise RunError(f"effort is one of {', '.join(EFFORTS)}")
    try:
        keys.get(PROVIDER)  # read again per call: a key put in the file later is picked up without a restart
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        model=o["model"],
        price=o.get("price") or dict(input=0.0, output=0.0, cache_read=0.0),
        # What a call would cost off the plan (`options.list_price`): the plan charges nothing, so without it a benchmark prices the model at $0.
        list_price=o.get("list_price"),
        effort=o.get("effort"),
        idle_timeout=o.get("idle_timeout"),
        min_left=float(o.get("min_left") or 0.0),
        flatten_tools=bool(o.get("flatten_tools")),
        endpoint=o.get("endpoint", "go"),
        limits=cloud.limits_of(o),
        gate=cloud.gate_key("opencode-api", o["model"]),
        url=(o.get("base_url") or BASES[o.get("endpoint", "go")]).rstrip("/") + "/chat/completions",
    )


def flattened(turns):
    """A conversation with its tool history as plain text: an assistant turn's calls become a line of text and a tool result a user turn.
    The free SubQ Savant gateway refuses (400 validation_error, input/N/output) any non-empty tool result message, so a model with
    options.flatten_tools gets this; the tools are still offered, so it can answer with a new call."""
    out = []
    for t in turns:
        if t.get("role") == "tool":
            c = t.get("content")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            out.append({"role": "user", "content": f"[result of tool call {t.get('tool_call_id', '')}]\n{c or ''}"})
        elif t.get("tool_calls"):
            calls = "".join(
                f"[called {c['function']['name']} {c['function'].get('arguments', '')} as {c.get('id', '')}]"
                for c in t["tool_calls"]
            )
            c = t.get("content")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            out.append({"role": "assistant", "content": (c or "") + calls})
        else:
            out.append(t)
    return out


def body(handle, job):
    """The chat completion request. A chat job's messages are OpenAI-style already; any other job is one user turn."""
    if job.get("messages"):
        turns = cloud.with_reasoning(job, PROVIDER, handle["model"])
        for t in turns:  # a picture is sent as a base64 data: URI, as the other runtimes do
            for part in t.get("content") if isinstance(t.get("content"), list) else ():
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (
                        part["image_url"].get("url")
                        if isinstance(part.get("image_url"), dict)
                        else part.get("image_url")
                    )
                    if not str(url).startswith("data:"):
                        raise RunError("OpenCode takes pictures as base64 data: URIs here, not links")
    else:
        if job.get("tools"):
            raise RunError("tools need a chat (messages) job: a prompt job has nowhere to return a tool call")
        content = [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{b}"}} for _, m, b in job["images"]]
        turns = [
            {"role": "user", "content": content + [{"type": "text", "text": job["text"]}] if content else job["text"]}
        ]
    if handle.get("flatten_tools"):
        turns = flattened(turns)
    msgs = ([{"role": "system", "content": job["system"]}] if job["system"] else []) + turns
    effort = job["effort"] or handle["effort"]
    b = dict(model=handle["model"], messages=msgs, max_tokens=job["max_tokens"] + ROOM)
    if effort:
        b["reasoning_effort"] = effort
    if job.get("temperature") is not None:
        b["temperature"] = job["temperature"]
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
        tokens_out=int(u.get("completion_tokens") or 0),  # reasoning is counted in it
        cache_read=cached,
    )


def run(handle, params, post=None, sleep=time.sleep, usage=None, wall=time.time):
    job = cloud.parse(params)
    b = body(handle, job)
    log = cloud.logged(job)
    if post is None:
        idle = sse.idle_timeout(job["idle_timeout"], handle.get("idle_timeout"), sse.THINKING_IDLE_S)
        post = functools.partial(sse.openai_chat, idle_s=idle)

    def once():
        if handle.get(
            "min_left"
        ):  # the plan's windows, as the CLI runtime reads them (an explicit-model job bypasses routing's check)
            from stratamodels.runtimes import subscription

            prefix = "opencode-go" if handle.get("endpoint", "go") == "go" else "opencode"
            subscription._check_allowance(
                dict(cli="opencode", model=f"{prefix}/{handle['model']}", min_left=handle["min_left"]), usage, wall
            )
        now = (
            spend.clock()
        )  # one price basis for the reservation and the record, whichever side of a price change the call ends
        ticket = spend.reserve(
            PROVIDER, spend.worst(handle["price"], input_bound(b), b["max_tokens"], now=now), now=now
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
            headers = {
                "authorization": f"Bearer {keys.get(PROVIDER)}",
                "x-opencode-session": f"sm-{uuid.uuid4().hex}",
                # the gateway's Cloudflare answers python-urllib's default agent with 403 error code 1010
                "user-agent": "strata-models",
            }
            r = post(handle["url"], b, headers)
            break
        except cloud.HttpError as e:
            if e.status == 429 and attempt + 1 < cloud.tries(TRIES):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"OpenCode API {e.status}: {e.body[:300]}")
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
        tin, tout = sse.estimate(
            b, text + json.dumps(tool_calls)
        )  # tool calls are output too; reasoning is not seen, so this is a floor
        u = dict(tokens_in=tin, tokens_out=tout, cache_read=0)
    usd = spend.cost(handle["price"], now=now, **u)
    list_usd = spend.list_cost(handle.get("list_price") or handle["price"], now=now, **u)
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
        raise sse.Stalled(f"OpenCode API stalled with nothing usable: {cut}")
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
            **({} if cut else cloud.reasoning_state(PROVIDER, handle["model"], cloud.openai_reasoning(msg))),
            stop_reason=finish,
            resolved_model=resolved,
            cache_read=u["cache_read"],
            usage=u,
        )
    return out


def unload(handle):
    handle.clear()
