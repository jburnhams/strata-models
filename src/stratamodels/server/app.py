"""The service: `strata-models serve` starts the GPU worker, the GPU sampler and this FastAPI app, which serves the API and the built React app.

    strata-models serve [--host 127.0.0.1] [--port 8366] [--memory]

API (JSON), for apps (through the client in client/) and for the web app:
  GET  /api/health                       version, and whether a GPU was found
  GET  /api/status                       the GPU now, the VRAM budget, loaded models, the running job, the queue, recent events
  GET  /api/gpu/history                  samples of the last hour (util %, memory used)
  GET  /api/registry                     roles, models (with load stats and which runtimes are installed) and apps' preferences
  PUT  /api/roles/{key}                  {model?, description?, needs?, min_context?, pinned?} choose a role's model (the row then stops following models.toml)
  PUT  /api/models/{key}                 {runtime?, name?, vram_gb?, licence?, source?, used_by?, options?, context_tokens?, capabilities?, roles?} add or change a model
  POST /api/registry/seed                import models.toml again (new entries; changed ones not edited here); ?follow=model:KEY|role:KEY first
  GET  /api/preferences                  every app's own choices
  PUT/DELETE /api/preferences/{app}/{role}   {model?, params?, note?} the model and default params an app's jobs for a role get
  GET  /api/files?path=|job=             which jobs read or wrote a file, or the files a job touched (paths only)
  POST /api/models/{key}/load|unload     ask the worker to load or free a model
  POST /api/jobs                         {role, params, app, model?, options?} (model: a name, or small|medium|large, see docs/routing.md) queue one high priority job (someone is waiting on it): the only
                                         call a Claude/Gemini text model answers at once (image-generation models always batch; see batches.py)
  POST /api/jobs/bulk                    {role, items: [params, ...], app, priority?, model?, options?, keys?} queue work, one job per item: {ids}. On a
                                         batchable model every job goes through its batch API (half price, usually minutes), except one job at high
                                         priority on non-image models (batches.py; `batch` is accepted and not read)
  POST /api/run/{role}                   {params, app, model?, timeout?} queue one high priority job and wait for the result (504 with the job if it takes longer; batched image jobs may exceed 300s and require polling)
  GET  /api/jobs?status=&role=&app=&kind=&before=&limit=   history, newest first, cursor `before` = the last id shown
  GET  /api/jobs/{id}?wait=              one job with its result; waits up to `wait` seconds for it to finish
  DELETE /api/jobs/{id}                  withdraw a queued job or give back a lease
  POST /api/leases                       {app, vram_gb?, ttl_s?, priority?, note?, pid?} ask for vram_gb of the GPU (shared), or all of it (exclusive)
  GET  /api/leases/{id}?wait=            the lease, once granted (or as it stands after `wait`)
  POST /api/leases/{id}/heartbeat        keep a held lease alive (it expires `ttl_s` after the last one)
  DELETE /api/leases/{id}                give it back
  GET  /api/usage?hours=24               jobs and GPU seconds per app and role
  GET  /api/spend                        each cloud API key's budget, spent, left, period and warning level (spend.summary)
  GET  /api/spend/series?days=30&bucket=day   cost, calls and tokens per bucket and provider, the breakdown by provider, model and app (filtered), and the filter options
  GET  /api/spend/groups?by=app,model&since=&until=   calls grouped by up to two of app, model, provider, size, sent, outcome, day (spend.groups)
  GET  /api/spend/calls?provider=&model=&app=&ok=&batch=&days=&before=&limit=   the ledger, newest first (without bodies; batch: the vendor's batch id, or null)
  GET  /api/spend/calls/{id}             one call with what was sent and what came back
  GET  /api/catalogue                    every backend (local lanes, subscriptions, API keys) and cloud model, with roles, tier and cost (routing.py)
  GET  /api/route/{role}?goal=cheapest|best&private=&min_tier=&allowance=true   every way to serve the role, ranked, and the pick
  GET  /api/roles/{role}/models         the models an app can ask for in this role by key (callable here now), compact: key, name, backend, kind, tier, leaves, current
  GET  /api/leaderboard?days=30          every model with where it runs, free or paid, tier, group, usage, error rate, speed, cost and eval verdicts (leaderboard.py)
  GET  /api/allowances                   what is left of each cloud backend's allowance (read from its CLI or spend tracking, cached 5 min)
  GET/PUT /api/settings
  GET  /api/images?before=&limit=        generated pictures (image-generate jobs), newest first
  GET  /api/images/file?path=            one generated or uploaded picture
  POST /api/images/upload?name=          a reference picture (body = the file) -> {path}
  /api/evals...                          experiments, analyses, write-ups, blind judging: see evals/api.py
  /api/faces..., /api/identities...      the face store: index, search, cluster, people, decisions, crops: see faces/api.py
Every other path serves `server/static/index.html` when built (`cd web && npm run build`), else `landing.html` (strata_python.web.add_web)."""

import asyncio
import contextlib
import json
import os
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from strata_python import web

from stratamodels import (
    __version__,
    gpu,
    groups,
    keys,
    leaderboard,
    memory,
    modelconfig,
    routing,
    runtimes,
    settings,
    spend,
)
from stratamodels.registry import Registry, RegistryError
from stratamodels.runtimes.cloud import REASONING
from stratamodels.scheduler import GROUP, QueueError, Scheduler
from stratamodels.store import FINISHED, summary_row

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
LANDING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landing.html")
MAX_WAIT_S = 60.0


class JobIn(BaseModel):
    role: str
    params: dict = Field(default_factory=dict)
    app: str = "unknown"
    priority: str = "high"  # the only one: normal and low work goes through /api/jobs/bulk
    model: str | None = None
    options: dict | None = None


class BulkIn(BaseModel):
    role: str
    items: list[dict] = Field(default_factory=list)
    app: str = "unknown"
    priority: str = "normal"
    model: str | None = None
    options: dict | None = None
    batch: bool | None = None
    keys: list[str] | None = (
        None  # one name per item: submitting the same app and name again returns the job already queued
    )


class RunIn(BaseModel):
    params: dict = Field(default_factory=dict)
    app: str = "unknown"
    priority: str = "high"  # the only one, as for /api/jobs
    model: str | None = None
    timeout: float = 300.0


# OpenAI's finish reasons. The runtimes keep their provider's word in the job result (Claude `end_turn`, `max_tokens`,
# `tool_use`; Gemini `STOP`, `MAX_TOKENS`), and an OpenAI client such as the pi SDK reads an unknown one as an error
# (found 2026-12-08 running ReviewBench's judge through this endpoint).
_FINISH = {
    "stop": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "length": "length",
    "max_tokens": "length",
    "idle_timeout": "length",  # a stalled call's partial answer was kept (runtimes/sse.py)
    "tool_calls": "tool_calls",
    "tool_use": "tool_calls",
    "content_filter": "content_filter",
    "refusal": "content_filter",
    "safety": "content_filter",
}


CHAT_MAX_TOKENS = (
    8192  # an answer limit for a chat call that names none (the cloud default, 2048, cut judge answers off)
)
CHAT_EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high"}


def chat_finish_reason(raw: object, has_tool_calls: bool) -> str:
    """The OpenAI finish reason for a job's: a call the model made is always `tool_calls`; an unknown word is `stop`."""
    if has_tool_calls:
        return "tool_calls"
    return _FINISH.get(str(raw or "stop").lower(), "stop")


def _chat_events(body: dict, include_usage: bool):
    """The completed answer as the chunks of a streamed one. The job runs to the end before anything is sent (the runtimes
    do not stream tokens), so this is the wire format of streaming and not its latency: one chunk with the whole message,
    one with the finish reason, optionally the usage, then `[DONE]`."""
    choice = body["choices"][0]
    msg = choice["message"]
    base = {"id": body["id"], "object": "chat.completion.chunk", "model": body["model"]}

    def chunk(delta: dict, finish: str | None, **extra: object) -> str:
        data = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
        return f"data: {json.dumps(data)}\n\n"

    delta: dict = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(msg["tool_calls"])]
    if msg.get(REASONING):
        delta[REASONING] = msg[REASONING]
    yield chunk(delta, None)
    yield chunk({}, choice["finish_reason"])
    if include_usage:
        yield f"data: {json.dumps({**base, 'choices': [], 'usage': body['usage']})}\n\n"
    yield "data: [DONE]\n\n"


KEEPALIVE_S = 5.0  # how often a held stream says it is still waiting


class ChatCompletionIn(BaseModel):
    model: str | None = None
    messages: list[dict] = Field(default_factory=list)
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None  # what newer OpenAI clients send in place of max_tokens
    reasoning_effort: str | None = (
        None  # how hard the model thinks: minimal, low, medium, high (none = the model's own)
    )
    temperature: float | None = None
    idle_timeout: float | None = None  # seconds without data before the model call is cancelled (runtimes/sse.py)
    timeout: float | None = None  # seconds to wait for the answer (default 300; X-Strata-Timeout header)
    priority: str | None = (
        None  # high (default: answered at once), normal or low (on a Claude model: its batch API, half price; X-Strata-Priority header)
    )
    allowLarge: str | None = None  # the reason a large-class model is sent this request (scheduler._allow_large)
    stream: bool = False  # answer as server-sent events, as OpenAI clients that always stream expect (see `_chat_sse`)
    stream_options: dict | None = None  # `{"include_usage": true}` adds the usage chunk


class ListCostRequest(BaseModel):
    tokens_in: int = Field(default=0, ge=0)  # uncached input
    tokens_out: int = Field(default=0, ge=0)
    cache_read: int = Field(default=0, ge=0)
    cache_write: int = Field(default=0, ge=0)


class ListCostIn(BaseModel):
    model: str
    # One entry per model request, not their sum: a long-context rate applies to the request that crosses it.
    requests: list[ListCostRequest] = Field(min_length=1)


class LeaseIn(BaseModel):
    app: str
    vram_gb: float | None = None
    pid: int | None = None
    ttl_s: float = 120.0
    priority: str = "normal"
    note: str | None = None


class ModelConfigIn(BaseModel):
    size: str | list[str] = (
        ""  # the groups, comma-separated: any of small, small-fast, medium, large ("" for none); a list is taken too
    )
    capabilities: list[str] = Field(default_factory=list)  # tools, images, audio
    priority: int | None = None  # place in the size group, lower first; null follows the catalogue


class RoleIn(BaseModel):
    model: str | None = None
    description: str | None = None
    needs: list[str] | None = (
        None  # capabilities a model needs to serve it (any model with them may); registry capabilities, not /api/model-config's
    )
    min_context: int | None = None  # tokens, where a model's context is known; 0 clears it
    pinned: bool | None = None  # only `model` serves it without a list or capability match; bars nobody


class ModelIn(BaseModel):
    runtime: str | None = None
    name: str | None = None
    vram_gb: float | None = None
    licence: str | None = None
    source: str | None = None
    used_by: list[str] | None = None
    options: dict | None = None
    context_tokens: int | None = None
    capabilities: list[str] | None = (
        None  # what roles with `needs` match on (json-schema, ...); not the Model config page's tools/images/audio
    )
    roles: list[str] | None = None


class PreferenceIn(BaseModel):
    model: str | None = None
    params: dict | None = None
    note: str | None = None


class SettingsIn(BaseModel):
    data_dir: str | None = None
    models_dir: str | None = None
    vram_reserve_gb: float | None = None
    gpu_jobs: int | None = None
    cpu_jobs: int | None = None
    whole_card_gb: float | None = None
    idle_unload_min: float | None = None
    keep_ready_gb: float | None = None
    faces_min_score: float | None = None
    faces_min_px: float | None = None
    claude_budget_usd: float | None = None
    claude_rollover: str | None = None  # YYYY-MM-DD; "" clears it
    gemini_budget_usd: float | None = None
    gemini_rollover: str | None = None
    meta_budget_usd: float | None = None
    meta_rollover: str | None = None
    subq_budget_usd: float | None = None
    subq_rollover: str | None = None
    liquid_budget_usd: float | None = None
    liquid_rollover: str | None = None
    cloudflare_budget_usd: float | None = None
    cloudflare_rollover: str | None = None
    cloudflare_free_neurons: int | None = None
    openrouter_budget_usd: float | None = None
    openrouter_rollover: str | None = None


class TtlCache:
    """A small cache for the endpoints that are slow and asked for often (a page polling them): one computation per key at a time, the answer
    kept `ttl` seconds. A second caller of a key being computed waits for it instead of repeating it."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.lock, self.items = clock, threading.Lock(), {}

    def get(self, key, ttl, compute):
        with self.lock:
            slot = self.items.setdefault(key, dict(lock=threading.Lock(), at=None, value=None))
        with slot["lock"]:  # the next caller of this key waits here and then finds the answer
            now = self.clock()
            if slot["at"] is None or now - slot["at"] >= ttl:
                slot["value"], slot["at"] = compute(), now
            return slot["value"]


SPEND_TTL_S = 20.0  # how long a spend aggregate is reused (the Cloud page polls them)
ALLOWANCES_TTL_S = 30.0  # the allowances read the CLIs, 4 s cold; Allowances itself keeps its reading 5 minutes
API_THREADS = int(os.environ.get("STRATAMODELS_API_THREADS") or 100)  # threads for the API's plain `def` handlers


def create_app(scheduler: Scheduler, history: gpu.History | None = None):
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        """FastAPI runs every plain `def` handler on anyio's thread pool, 40 threads by default, and a chat completion (and `wait`) held its
        thread until the job ended. Past 40 outstanding chat requests (running and queued) every other call, /api/health and /api/status
        included, waited for a thread: 2-22 s on 2026-12-12 with 14 running and 26 queued chat jobs (strata-agent, reviewbench). Waits no
        longer hold a thread (await_job); the larger pool (API_THREADS) is a margin for the handlers that still block."""
        import anyio.to_thread

        anyio.to_thread.current_default_thread_limiter().total_tokens = API_THREADS
        yield

    app = FastAPI(
        title="strata-models",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    s = scheduler

    async def await_job(job_id: int, timeout: float):
        """The job once it has finished, or as it stands after `timeout` seconds. Every wait the API does goes through here, so a waiting
        request holds a socket and a coroutine, never a thread: each check borrows a pool thread for the few milliseconds the database read
        takes, then sleeps on the event loop (50 ms, backing off to 0.5 s)."""
        end = time.monotonic() + max(float(timeout or 0), 0.0)
        delay = 0.05
        while True:
            # the check reads the row without its result (a chat answer can be large); the result is read once, when the job has ended
            j = await run_in_threadpool(s.store.get, job_id, result=False)
            if j is None:
                raise HTTPException(404, "no job")
            left = end - time.monotonic()
            if j["status"] in FINISHED or left <= 0 or (j["kind"] == "lease" and j["status"] == "running"):
                return await run_in_threadpool(s.wait, job_id, 0.0)
            await asyncio.sleep(min(delay, left))
            delay = min(delay * 1.5, 0.5)

    cache = TtlCache()

    spend.bind(s.store)  # the cloud API runtimes count their calls in this store's ledger

    @app.exception_handler(RegistryError)
    @app.exception_handler(QueueError)
    def bad_request(_req: Request, e: Exception):
        return JSONResponse(status_code=400, content=dict(detail=str(e)))

    def found(j, what="job"):
        if j is None:
            raise HTTPException(404, f"no {what}")
        return j

    def latest():
        return history.latest if history is not None and history.latest is not None else s.probe()

    @app.get("/api/health")
    def get_health():
        return dict(ok=True, version=__version__, gpu=bool(latest()))

    @app.get("/api/status")
    def get_status():
        d: dict[str, Any] = s.status(latest())
        # what is running and queued is shown by what it is: params summarised (a prompt is thousands of characters; full on GET /api/jobs/{id})
        for k in ("running", "queued", "leases"):
            d[k] = [summary_row(j) for j in d.get(k) or []]
        d["current"] = summary_row(d.get("current"))
        d["lease"] = summary_row(d.get("lease"))
        return d

    @app.get("/api/gpu/history")
    def get_history():
        return dict(every_s=history.every_s if history else None, samples=history.to_json() if history else [])

    @app.get("/api/registry")
    def get_registry():
        stats = s.store.model_stats()
        missing = runtimes.available()
        d = s.registry.to_json()
        for m in d["models"]:
            m["stats"] = stats.get(m["key"])
            m["missing"] = runtimes.missing_for(s.registry.models[m["key"]], missing) if m["served"] else []
            m["resident"] = m["key"] in s.resident
        return d

    from stratamodels import registry as reg

    @app.put("/api/roles/{key}")
    def put_role(key: str, b: RoleIn):
        reg.set_role(s.store.engine, key, b.model, b.description, b.needs, b.min_context, b.pinned)
        s.reload_registry()
        return get_registry()

    @app.get("/api/model-config")
    def get_model_config():
        """Every registry model with its size group and capabilities as the table holds them, and as the catalogue tags them (a row
        `edited` on the page is kept over the catalogue)."""
        rows = modelconfig.rows(s.store.engine)
        tags = routing.model_tags(app.state.catalogue, s.registry)
        models = []
        for m in s.registry.models.values():
            if "~" in m.key:
                continue
            r = rows.get(m.key, {"size": "", "capabilities": [], "priority": None, "edited": False})
            t = tags.get(m.key, {"size": "", "capabilities": [], "priority": None})
            models.append(
                dict(
                    key=m.key,
                    name=m.name,
                    runtime=m.runtime,
                    served=m.served,
                    vram_gb=m.vram_gb,
                    roles=list(m.roles),
                    size=r["size"],
                    capabilities=r["capabilities"],
                    priority=t["priority"] if r["priority"] is None else r["priority"],
                    edited=r["edited"],
                    catalogue=t,
                )
            )
        return dict(
            sizes=list(modelconfig.SIZES),
            capabilities=list(modelconfig.CAPABILITIES),
            models=sorted(models, key=lambda x: x["key"]),
        )

    @app.put("/api/model-config/{key}")
    def put_model_config(key: str, b: ModelConfigIn):
        try:
            return modelconfig.save(s.store.engine, key, b.size, b.capabilities, b.priority)
        except modelconfig.ConfigError as e:
            raise HTTPException(400, str(e))
        except LookupError as e:
            raise HTTPException(404, str(e))

    @app.put("/api/models/{key}")
    def put_model(key: str, b: ModelIn):
        d = b.model_dump(exclude_none=True)
        if "context_tokens" in b.model_fields_set and b.context_tokens is None:
            d["context_tokens"] = None  # null says the size is unknown (the one field a client may clear)
        roles = d.pop("roles", None)
        reg.save_model(s.store.engine, key, roles=roles, **d)
        s.reload_registry()
        modelconfig.seed(
            s.store.engine, app.state.catalogue, s.registry
        )  # a new key gets its size row, so allowLarge applies to it
        return get_registry()

    @app.post("/api/registry/seed")
    def post_seed(follow: str | None = None):
        if follow:
            kind, _, key = follow.partition(":")
            if kind not in ("model", "role") or not key:
                raise HTTPException(400, "follow is model:KEY or role:KEY")
            reg.follow_seed(s.store.engine, kind, key)
        out = reg.seed(s.store.engine)
        s.reload_registry()
        modelconfig.seed(
            s.store.engine, app.state.catalogue, s.registry
        )  # new keys from models.toml get their size rows
        return out

    @app.get("/api/preferences")
    def get_preferences():
        return dict(items=[p.to_json() for p in s.registry.preferences.values()])

    @app.put("/api/preferences/{app_name}/{role}")
    def put_preference(app_name: str, role: str, b: PreferenceIn):
        if b.model is None and not b.params:
            raise HTTPException(400, "give a model or params (DELETE removes a preference)")
        reg.set_preference(s.store.engine, app_name, role, b.model, b.params, b.note)
        s.reload_registry()
        return get_preferences()

    @app.delete("/api/preferences/{app_name}/{role}")
    def delete_preference(app_name: str, role: str):
        reg.set_preference(s.store.engine, app_name, role)
        s.reload_registry()
        return get_preferences()

    @app.get("/api/files")
    def get_files(path: str | None = None, job: int | None = None):
        if path is None and job is None:
            raise HTTPException(400, "give path or job")
        return dict(items=s.store.files(job_id=job, path=path))

    @app.post("/api/models/{key}/{action}", status_code=202)
    def post_model(key: str, action: str):
        s.request(action, key)
        return dict(ok=True)

    def single(priority):
        """A job queued on its own is high priority, someone waiting on it: the rest is queued in bulk (where it can be batched)."""
        if s._priority(priority) != "high":
            raise QueueError(
                f"a single job is high priority, not {priority!r}: queue normal and low work with POST /api/jobs/bulk"
            )
        return "high"

    @app.post("/api/jobs", status_code=201)
    def post_job(b: JobIn):
        return s.submit(b.role, b.params, b.app, single(b.priority), b.model, b.options)

    @app.post("/api/jobs/bulk", status_code=201)
    def post_jobs_bulk(b: BulkIn):
        return dict(ids=s.submit_many(b.role, b.items, b.app, b.priority, b.model, b.options, b.batch, b.keys))

    @app.post("/api/run/{role}")
    async def post_run(role: str, b: RunIn):
        j = await run_in_threadpool(s.submit, role, b.params, b.app, single(b.priority), b.model)
        j = await await_job(j["id"], b.timeout)
        if j["status"] == "done":
            return j
        if j["status"] == "failed":
            return JSONResponse(status_code=422, content=dict(detail=j["error"], job=j))
        return JSONResponse(
            status_code=504,
            content=dict(detail=f"job {j['id']} is still {j['status']}; poll GET /api/jobs/{j['id']}", job=j),
        )

    @app.post("/api/list-cost")
    def post_list_cost(b: ListCostIn):
        """What these requests would cost at a model's list price: a registry model's, else one of `spend.PRICES_NOT_SERVED`. For a caller
        whose turns were served elsewhere (an agent on its own plan) and that records a calculated cost beside the zero one, so the price
        table stays here. None: no price."""
        m = s.registry.models.get(b.model)
        options = (m.options or {}) if m is not None else {}
        # A plan-covered model keeps its list price apart (`list_price`), beside a zero or absent charged one.
        price = options.get("list_price") or options.get("price") or spend.PRICES_NOT_SERVED.get(b.model)
        usd = None if not price else sum(spend.list_cost(price, **r.model_dump()) for r in b.requests)
        return dict(model=b.model, list_cost_usd=usd)

    @app.post("/v1/chat/completions")
    async def post_chat_completions(b: ChatCompletionIn, request: Request):
        import json

        app_name = request.headers.get("X-Strata-App") or "openai-client"
        include_usage = bool((b.stream_options or {}).get("include_usage"))
        params = dict(messages=b.messages)
        if b.tools is not None:
            params["tools"] = b.tools
        if b.tool_choice is not None:
            params["tool_choice"] = b.tool_choice
        # Without a limit the cloud default of 2048 cut a long answer short; a client that names one (either field) gets it.
        params["max_tokens"] = b.max_tokens or b.max_completion_tokens or CHAT_MAX_TOKENS
        effort = CHAT_EFFORT.get(str(b.reasoning_effort or "").lower())
        if b.reasoning_effort and effort is None and str(b.reasoning_effort).lower() != "none":
            raise HTTPException(status_code=400, detail=f"reasoning_effort is one of {', '.join(CHAT_EFFORT)} or none")
        if effort:
            params["effort"] = effort
        if b.temperature is not None:
            params["temperature"] = b.temperature
        if b.idle_timeout is not None:
            params["idle_timeout"] = b.idle_timeout
        if b.allowLarge is not None:
            params["allowLarge"] = b.allowLarge
        # A model the caller names must be a registry model with the chat role: answering a request for one model with
        # another is how an eval of Gemini ended up scoring Claude Haiku without anyone being told (2026-12-06). No model
        # at all lets the role pick its default.
        chosen_model = None
        if b.model:
            known = s.registry.models.get(b.model)
            _group, preferred = groups.split_preference(b.model, s.registry.models)
            if preferred is not None:
                # "free:<model>": the group, with that model tried first if the group still has it; "free:-<model>": tried last (docs/routing.md, Model groups)
                chosen_model = b.model
            elif known is None and b.model in routing.GROUPS:
                # A size group (small, medium, large): the job runs on the group's first chat model that takes the request (tools
                # when it sends them) and moves down the group on a capacity failure (docs/routing.md, Model groups).
                chosen_model = b.model
            elif known is None or "chat" not in known.roles:
                chat_models = sorted(k for k, m in s.registry.models.items() if "chat" in m.roles)
                raise HTTPException(
                    status_code=400,
                    detail=f"model {b.model!r} {'is not in the registry' if known is None else 'does not have the chat role'}; "
                    f"chat models: {', '.join(chat_models)}",
                )
            chosen_model = b.model
        try:  # before anything is queued: a bad header must not leave a job behind
            timeout = b.timeout if b.timeout is not None else float(request.headers.get("X-Strata-Timeout") or 300.0)
        except ValueError:
            raise HTTPException(status_code=400, detail="X-Strata-Timeout is a number of seconds")
        priority = b.priority or request.headers.get("X-Strata-Priority") or "high"
        j = await run_in_threadpool(
            s.submit, "chat", params, app_name, priority, chosen_model
        )  # a bad priority is a QueueError: 400

        def outcome(j: dict) -> tuple[int, dict]:
            """(200, the completion) for a job that answered, else the status and body of the failure."""
            if j["status"] == "done":
                res = j.get("result") or {}
                tool_calls = []
                for tc in res.get("tool_calls") or []:
                    out_tc = {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments") or {})},
                    }
                    if tc.get(
                        "thought_signature"
                    ):  # Gemini 3 wants it sent back with the call's result (runtimes/gemini._contents)
                        out_tc["thought_signature"] = tc["thought_signature"]
                    tool_calls.append(out_tc)
                msg = {"role": "assistant", "content": res.get("text") or ""}
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                if res.get(
                    REASONING
                ):  # the thinking behind the answer, for the client to send back as it is (docs/reasoning.md)
                    msg[REASONING] = res[REASONING]
                finish = chat_finish_reason(res.get("finish"), bool(tool_calls))
                return 200, {
                    "id": f"chatcmpl-{j['id']}",
                    "object": "chat.completion",
                    "model": res.get("resolved_model") or res.get("model") or j["model"],
                    # which registry model really served it (a group name in the request is not an answer), and any that failed first
                    "strata": {
                        "model": j["model"],
                        "group": ((j.get("params") or {}).get(GROUP) or {}).get("group"),
                        "tried": ((j.get("params") or {}).get(GROUP) or {}).get("tried") or [],
                        # where a routing provider (OpenRouter) sent the call: the vendor that really answered
                        **({"served_by": res["served_by"]} if res.get("served_by") else {}),
                        # seconds the model took, without the queue or a load
                        **({"run_s": res["run_s"]} if res.get("run_s") is not None else {}),
                    },
                    "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
                    "usage": {
                        "prompt_tokens": int(res.get("tokens_in") or 0),
                        "completion_tokens": int(res.get("tokens_out") or 0),
                        "cache_read_input_tokens": int(res.get("cache_read") or 0),
                        "cache_creation_input_tokens": int(res.get("cache_write") or 0),
                        "cost_usd": float(res.get("cost_usd") or 0.0),
                        # what the call costs at the list price: next to cost_usd while a model is free or discounted, so it can be judged fairly
                        "list_cost_usd": float(res.get("list_cost_usd", res.get("cost_usd")) or 0.0),
                    },
                }
            if j["status"] == "failed":
                err = str(j.get("error") or "chat job failed")
                low = err.lower()
                code = 400 if ("context" in low or "too long" in low or "maximum context length" in low) else 422
                return code, dict(detail=err, job=j)
            return 504, dict(detail=f"job {j['id']} is still {j['status']}; poll GET /api/jobs/{j['id']}", job=j)

        if b.stream and priority != "high":
            # A batch takes minutes or hours. A client that hears nothing gives up (Node's after 300 s) and sends the call
            # again, which is paid for again: so answer at once and send comments, which SSE clients skip. The status is
            # then already 200, so a failure arrives as an `error` event.
            async def held(job_id: int):
                end = time.monotonic() + max(timeout, 0.0)
                while True:
                    job = await await_job(job_id, min(KEEPALIVE_S, max(end - time.monotonic(), 0.0)))
                    if job["status"] in ("done", "failed", "cancelled") or time.monotonic() >= end:
                        break
                    yield f": job {job_id} {job['status']}\n\n"
                code, content = outcome(job)
                if code == 200:
                    for event in _chat_events(content, include_usage):
                        yield event
                else:
                    yield f"data: {json.dumps(dict(error=dict(code=code, message=content['detail'])))}\n\n"

            return StreamingResponse(held(j["id"]), media_type="text/event-stream")

        j = await await_job(j["id"], timeout)
        code, content = outcome(j)
        if code != 200:
            return JSONResponse(status_code=code, content=content)
        if b.stream:
            return StreamingResponse(_chat_events(content, include_usage), media_type="text/event-stream")
        return content

    @app.get("/api/jobs")
    def get_jobs(
        status: str | None = None,
        role: str | None = None,
        app_name: str | None = Query(None, alias="app"),
        kind: str | None = None,
        before: int | None = None,
        limit: int = 50,
        full: bool = False,
    ):
        """Newest first, without results. Params are the scheduling keys only (read in the database, not the prompts: 500 jobs were 90 MB); `full=true`
        returns them whole, as GET /api/jobs/{id} does."""
        items = s.store.list(
            status=status, role=role, app=app_name, kind=kind, before=before, limit=limit, light=not full
        )
        if not full:
            items = [
                {**j, "params_scheduling_keys_only": True} for j in items
            ]  # not the summarised params of /api/status: the prompt is not read
        return dict(items=items, next=items[-1]["id"] if len(items) >= max(1, min(limit, 500)) else None)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: int, wait: float = 0.0):
        if await run_in_threadpool(s.store.get, job_id, result=False) is None:
            raise HTTPException(404, "no job")
        return await await_job(job_id, min(wait, MAX_WAIT_S))

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: int):
        return s.cancel(job_id)

    @app.post("/api/leases", status_code=201)
    def post_lease(b: LeaseIn):
        return s.lease(b.app, b.vram_gb, b.ttl_s, b.priority, b.note, b.pid)

    @app.get("/api/leases/{job_id}")
    async def get_lease(job_id: int, wait: float = 0.0):
        await run_in_threadpool(s._lease_row, job_id)
        return await await_job(job_id, min(wait, MAX_WAIT_S))

    @app.post("/api/leases/{job_id}/heartbeat")
    def post_heartbeat(job_id: int):
        return s.heartbeat(job_id)

    @app.delete("/api/leases/{job_id}")
    def delete_lease(job_id: int):
        return s.release(job_id)

    @app.get("/api/usage")
    def get_usage(hours: float = 24.0):
        return dict(hours=hours, rows=s.store.usage(s.clock() - max(hours, 0.0) * 3600))

    @app.get("/api/spend")
    def get_spend():
        return dict(
            providers=spend.summary(), keys={p: keys.have(p) for p in spend.PROVIDERS}, warn_at=list(spend.WARN_AT)
        )

    @app.get("/api/spend/series")
    def get_spend_series(
        days: float = 30.0,
        bucket: str = "day",
        provider: str | None = None,
        model: str | None = None,
        app_name: str | None = Query(None, alias="app"),
    ):
        size = {"hour": 3600.0, "day": 86400.0}.get(bucket)
        if size is None:
            raise HTTPException(400, "bucket is hour or day")
        return cache.get(
            ("spend-series", days, bucket, provider, model, app_name),
            SPEND_TTL_S,
            lambda: spend_series(days, bucket, size, provider, model, app_name),
        )

    def spend_series(days, bucket, size, provider, model, app_name):
        now = s.clock()
        since = (now - max(min(days, 400.0), 0.0) * 86400.0) // size * size
        rows = s.store.api_breakdown(since)
        wanted = dict(provider=provider, model=model, app=app_name)
        return dict(
            since=since,
            bucket_s=size,
            points=spend.series(since, size, provider, model, app_name),
            # the table shows what the filters pick; the filter menus are filled from every row
            breakdown=[r for r in rows if all(v is None or r[k] == v for k, v in wanted.items())],
            options=dict(models=sorted({r["model"] for r in rows}), apps=sorted({r["app"] for r in rows if r["app"]})),
        )

    @app.get("/api/spend/groups")
    def get_spend_groups(
        by: str = "app,model",
        since: float | None = None,
        until: float | None = None,
        days: float = 30.0,
        provider: str | None = None,
        model: str | None = None,
        app_name: str | None = Query(None, alias="app"),
        ok: bool | None = None,
        batch: bool | None = None,
    ):
        """Calls grouped by up to two of spend.GROUP_BY over a period: `since`/`until` (epoch seconds; `days` back from now when no
        `since`). The filters narrow the calls before they are grouped."""
        keys = [k.strip() for k in by.split(",") if k.strip()]
        if not 1 <= len(keys) <= 2 or any(k not in spend.GROUP_BY for k in keys):
            raise HTTPException(400, f"by is one or two of {', '.join(spend.GROUP_BY)}, comma separated")
        start = since if since is not None else s.clock() - max(min(days, 400.0), 0.0) * 86400.0
        if until is not None and until <= start:
            raise HTTPException(400, "until must be after since")

        def compute():
            rows = s.store.api_rows(start, until, provider, model, app_name, ok, batch)
            return dict(
                by=keys,
                since=start,
                until=until,
                groups=spend.groups(rows, keys),
                options=dict(
                    models=sorted({r["model"] for r in rows}), apps=sorted({r["app"] for r in rows if r["app"]})
                ),
            )

        # `since` moves with the clock when only `days` is given: the key is the request, so a repeat inside the TTL shares the answer
        return cache.get(
            ("spend-groups", by, since, until, days, provider, model, app_name, ok, batch), SPEND_TTL_S, compute
        )

    @app.get("/api/spend/calls")
    def get_spend_calls(
        provider: str | None = None,
        model: str | None = None,
        app_name: str | None = Query(None, alias="app"),
        ok: bool | None = None,
        days: float | None = None,
        before: int | None = None,
        limit: int = 50,
        batch: bool | None = None,
    ):
        since = None if days is None else s.clock() - days * 86400.0
        calls = s.store.api_log(provider, model, app_name, ok, since, before, limit, batch)
        return dict(calls=calls, next=calls[-1]["id"] if calls and len(calls) >= limit else None)

    @app.get("/api/spend/calls/{call_id}")
    def get_spend_call(call_id: int):
        c = s.store.api_call(call_id)
        if c is None:
            raise HTTPException(404, f"no call {call_id}")
        return c

    app.state.catalogue = routing.Catalogue.load()
    app.state.allowances = routing.Allowances(app.state.catalogue)

    @app.get("/api/catalogue")
    def get_catalogue():
        return app.state.catalogue.to_json()

    @app.get("/api/leaderboard")
    def get_leaderboard(days: float = 30.0):
        """One row per model for the Leaderboard page: what it is, how much it has done in the last `days`, how fast and how reliably, what it cost, and the evals' verdicts."""
        days = float(round(max(min(days, 400.0), 0.0)))  # whole days: a fractional one would be a cache slot of its own
        g = latest()
        card = g["total_mb"] / 1024 if g and g.get("total_mb") else None
        since = s.clock() - days * 86400.0

        def compute():
            return leaderboard.build(
                s.registry,
                app.state.catalogue,
                s.store,
                found=routing.evidence(s.store.engine),
                config=modelconfig.rows(s.store.engine),
                since=since,
                card_gb=card,
                missing=runtimes.available(),
                resident=set(s.resident),
            )

        return dict(days=days, since=since, models=cache.get(("leaderboard", days), SPEND_TTL_S, compute))

    @app.get("/api/allowances")
    def get_allowances():
        def compute():
            cat = app.state.catalogue
            out = {}
            for b in cat.backends.values():
                if b.kind == "local":
                    continue
                models = sorted({o.model for o in cat.offers.values() if o.backend == b.key})
                out[b.key] = app.state.allowances.left(b.key, models[0] if models else None)
            return out

        return cache.get("allowances", ALLOWANCES_TTL_S, compute)

    @app.get("/api/route/{role}")
    def get_route(
        role: str, goal: str = "cheapest", private: bool = False, min_tier: int | None = None, allowance: bool = True
    ):
        g = latest()
        card = (
            g["total_mb"] / 1024 if g and g.get("total_mb") else None
        )  # a model bigger than the reserve allows still runs alone (whole card)
        try:
            return routing.plan(
                app.state.catalogue,
                s.registry,
                role,
                store=s.store,
                engine=s.store.engine,
                allowances=app.state.allowances if allowance else None,
                missing=runtimes.available(),
                card_gb=card,
                goal=goal,
                private=private,
                min_tier=min_tier,
            )
        except ValueError as e:
            raise HTTPException(404 if str(e).startswith("no role") else 400, str(e))

    @app.get("/api/roles/{role}/models")
    def get_role_models(role: str):
        """What an app's model picker lists: each model that can serve `role` and that a job can name (`model=` on
        /api/jobs and /api/run), without the ranking, costs and eval evidence of /api/route/{role}."""
        cat = app.state.catalogue
        if role not in s.registry.roles:  # a role no model is registered for cannot run: every job for it is refused
            raise HTTPException(404, f"no role {role!r}")
        g = latest()
        card = (
            g["total_mb"] / 1024 if g and g.get("total_mb") else None
        )  # as /api/route: a model too big for the card is not callable
        opts = routing.options(cat, s.registry, role, missing=runtimes.available(), card_gb=card)
        return dict(
            role=role,
            current=s.registry.roles[role].model,
            models=[
                dict(
                    key=o["key"],
                    name=o["name"],
                    backend=o["backend"],
                    kind=o["kind"],
                    tier=o["tier"],
                    leaves=cat.backends[o["backend"]].leaves,
                    current=o["current"],
                )
                for o in opts
                if o["callable"] and o["registered"]
            ],
        )

    @app.get("/api/memory")
    def get_memory():
        """This process's memory (resident, swapped, and what the allocator holds free): what it would give back, what it really uses."""
        return memory.snapshot()

    @app.get("/api/settings")
    def get_settings():
        return settings.all_settings()

    @app.put("/api/settings")
    def put_settings(b: SettingsIn):
        changes = {}
        for k in ("data_dir", "models_dir"):
            v = getattr(b, k)
            if v is not None:
                if not os.path.isabs(os.path.expanduser(v)):
                    raise HTTPException(400, f"{k} must be an absolute path")
                changes[k] = v
        for k in (
            "vram_reserve_gb",
            "gpu_jobs",
            "cpu_jobs",
            "whole_card_gb",
            "idle_unload_min",
            "keep_ready_gb",
            "faces_min_score",
            "faces_min_px",
            "claude_budget_usd",
            "claude_rollover",
            "gemini_budget_usd",
            "gemini_rollover",
            "meta_budget_usd",
            "meta_rollover",
            "subq_budget_usd",
            "subq_rollover",
            "liquid_budget_usd",
            "liquid_rollover",
            "cloudflare_budget_usd",
            "cloudflare_rollover",
            "cloudflare_free_neurons",
            "openrouter_budget_usd",
            "openrouter_rollover",
        ):
            if getattr(b, k) is not None:
                changes[k] = getattr(b, k)
        try:
            settings.save(changes)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if "vram_reserve_gb" in changes:
            s.reserve_mb = settings.vram_reserve_gb() * 1024.0
        if "whole_card_gb" in changes:
            s.whole_card_mb = settings.whole_card_gb() * 1024.0
            s._notify()
        if "idle_unload_min" in changes:
            s.idle_unload_s = settings.idle_unload_min() * 60.0
            s._notify()
        if "keep_ready_gb" in changes:
            s.keep_ready_gb, s._ranked_at = settings.keep_ready_gb(), None
            s._notify()
        if "models_dir" in changes:
            s.models_dir = settings.models_dir()
        if "gpu_jobs" in changes or "cpu_jobs" in changes:  # takes effect at the next dispatch; jobs running now finish
            s.gpu_jobs, s.cpu_jobs = settings.jobs("gpu_jobs"), settings.jobs("cpu_jobs")
            s._notify()
        return settings.all_settings()

    @app.get("/api/images")
    def get_images(before: int | None = None, limit: int = 40):
        """Generated pictures, newest first (the image-generate jobs that finished), for the gallery."""
        items = list(s.store.list(status="done", role="image-generate", before=before, limit=limit))
        out = []
        for j in items:
            full = s.store.get(j["id"])
            r = full.get("result") or {}
            if r.get("path"):
                out.append(
                    dict(
                        id=j["id"],
                        app=j["app"],
                        model=j["model"],
                        prompt=(j["params"] or {}).get("prompt"),
                        finished_at=j["finished_at"],
                        **{
                            k: r.get(k) for k in ("path", "width", "height", "seed", "steps", "seconds", "peak_vram_mb")
                        },
                    )
                )
        return dict(items=out, next=items[-1]["id"] if len(items) >= max(1, min(limit, 500)) else None)

    def _inside(path, *roots):
        real = os.path.realpath(path)
        return any(real.startswith(os.path.realpath(r) + os.sep) for r in roots)

    @app.get("/api/images/file")
    def get_image_file(path: str):
        """A generated picture or sound (speak jobs), an uploaded reference, an eval's reference voice, or a page page-build drew (its PDFs
        and rasters live in <data>/pages: the page-layout Judge and Outputs tabs showed "Picture not found" while this left it out); nothing
        else on the disk."""
        roots = [
            os.path.join(settings.data_dir(), d)
            for d in ("generated", "uploads", os.path.join("evals", "voices"), "pages")
        ]
        if not _inside(path, *roots) or not os.path.isfile(path):
            raise HTTPException(404, "no such file")
        return FileResponse(path)

    @app.post("/api/images/upload", status_code=201)
    async def post_upload(request: Request, name: str = "reference.png"):
        """A reference picture for an edit (the request body is the file); returns the path to give in ref_images."""
        data = await request.body()
        if not data or len(data) > 40 * 1024 * 1024:
            raise HTTPException(400, "send a picture of at most 40 MB as the request body")
        ext = os.path.splitext(name)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(400, "a reference is a .png, .jpg or .webp picture")
        import hashlib

        folder = os.path.join(settings.data_dir(), "uploads")
        os.makedirs(folder, exist_ok=True)
        p = os.path.join(folder, hashlib.sha256(data).hexdigest()[:16] + ext)
        with open(p, "wb") as f:
            f.write(data)
        return dict(path=p)

    from stratamodels.evals import api as evals_api
    from stratamodels.faces import api as faces_api
    from stratamodels.server import mcp as mcp_api
    from stratamodels.voices import api as voices_api

    evals_api.mount(app, s)
    faces_api.mount(app, s)
    voices_api.mount(app, s)
    mcp_api.mount(app, s)

    web.add_web(
        app, STATIC, LANDING
    )  # last: the built app's assets, and its page (with a relative <base href>) at every path outside /api
    return app


def build(demo=False, sample_every_s=5.0):
    """The scheduler, sampler and app for this machine (the database, the registry, nvidia-smi), with the worker and sampler started."""
    from stratamodels import registry as reg
    from stratamodels.store import Store, memory_store

    store = memory_store() if demo else Store.connect()
    if not demo:
        settings.bind(store.engine)  # the settings live in the database (a demo keeps the file)
    try:
        reg.seed(store.engine, log=print)  # models.toml: new entries in, edited rows kept
    except reg.RegistryError as e:
        print(f"registry seed refused, serving the database as it is: {e}")
    history = gpu.History(gpu.query, every_s=sample_every_s)
    history.sample()
    registry = Registry.from_db(store.engine)
    catalogue = routing.Catalogue.load()
    modelconfig.seed(
        store.engine, catalogue, registry
    )  # the sizes and capabilities table: catalogue rows not yet edited follow the catalogue
    sch = Scheduler(
        store,
        registry,
        settings.models_dir(),
        probe=gpu.query,
        reserve_gb=settings.vram_reserve_gb(),
        gpu_jobs=settings.jobs("gpu_jobs"),
        cpu_jobs=settings.jobs("cpu_jobs"),
        whole_card_gb=settings.whole_card_gb(),
        idle_unload_min=settings.idle_unload_min(),
        keep_ready_gb=settings.keep_ready_gb(),
        group_of=lambda key: modelconfig.size_of(store.engine, key),
        free_of=lambda key: (
            (m := sch.registry.models.get(key.split("~")[0])) is not None and routing.model_free(catalogue, m)
        ),
        groups=group_resolver(
            catalogue,
            lambda: sch.registry,  # the registry reloads when a model or role is edited
            lambda: gpu_card_gb(
                settings.vram_reserve_gb()
            ),  # what the card gives a model now; not the whole-card threshold
            store.engine,
            load=lambda: sch.load_of(),
            health=recent_health(store),
        ),
    )
    sch.start()
    history.start()
    app = create_app(sch, history)
    if not demo:
        from stratamodels.evals.process import Runner

        app.state.eval_summaries.process = Runner()  # minutes of CPU each: not in the process that serves the API
        app.state.eval_summaries.warm()  # every experiment's analysis up to date in the background, before the page asks
    return app


def gpu_card_gb(reserve_gb):
    """What the GPU gives a model now: its memory less the reserve, or None without an NVIDIA card (the size filter is then off). Read per
    call, so a card change needs no restart. Not settings.whole_card_gb(), which decides exclusive execution."""
    state = gpu.query()
    return None if state is None else max(state["total_mb"] / 1024 - reserve_gb, 0.0)


HEALTH_WINDOW_S = 6 * 3600.0  # the calls a free group judges its models by
HEALTH_EVERY_S = 15.0
HEALTH_RECENT_S = 180.0  # the window `routing.free_order` reads for a model that has just started to fail every call


def recent_health(store, clock=time.time):
    """A function giving {model key: {n, failed, median_s}} from the ledger's calls of the last HEALTH_WINDOW_S, read at most every HEALTH_EVERY_S."""
    cache = [0.0, {}]
    lock = threading.Lock()

    def read():
        with lock:
            if clock() - cache[0] >= HEALTH_EVERY_S:
                try:
                    cache[1] = store.call_health(clock() - HEALTH_WINDOW_S, clock() - HEALTH_RECENT_S)
                except Exception:
                    pass  # keep the last reading: a busy database must not stop jobs being placed
                cache[0] = clock()
            return cache[1]

    return read


def group_resolver(catalogue, get_registry, card_gb, engine=None, load=None, health=None):
    """The scheduler's view of the size groups: the group's served models for a role and the capabilities a job needs, cheapest first
    (routing.group_members). `card_gb` is what the GPU gives a model; a local model that cannot fit is left out, as the routing page does.
    The sizes and capabilities are read from the Model config table on every call, so an edit on the page applies to the next job."""

    turns = {}  # (role, group, needs) -> jobs so far: equal priorities take turns (routing.group_members)
    lock = threading.Lock()

    def keys(role, group, need):
        with lock:
            k = (role, group, tuple(sorted(need)))
            turn = turns[k] = turns.get(k, -1) + 1
        return routing.group_members(
            catalogue,
            get_registry(),
            role,
            group,
            need,
            card_gb=card_gb() if callable(card_gb) else card_gb,
            missing=runtimes.available(),
            config=modelconfig.load(engine) if engine is not None else None,
            turn=turn,
            load=load() if load is not None else None,
            health=health() if health is not None else None,
        )

    return keys


def main(argv=None):
    import argparse

    import uvicorn

    a = argparse.ArgumentParser()
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8366)
    a.add_argument("--memory", action="store_true", help="keep jobs in memory (a demo without the database)")
    a = a.parse_args(argv)
    memory.tune()  # before the threads and the numerical libraries
    app = build(demo=a.memory)
    print(f"models folder: {settings.models_dir()}\nhttp://{a.host}:{a.port}/")
    try:
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    finally:
        app.state.eval_summaries.stop()
