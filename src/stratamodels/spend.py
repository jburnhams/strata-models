"""What the cloud API keys spend, and the budgets that stop them: every call is a row of `api_calls` (the ledger, kept for good), priced from
the model's `price` in models.toml at the time of the call.

Providers (one per key, see keys.py):
  claude        Claude API (paid): budget `claude_budget_usd`, rollover `claude_rollover`
  gemini        Google AI Studio, the paid key: budget `gemini_budget_usd`, rollover `gemini_rollover`; only for a model whose keys name it
  gemini-free   Google AI Studio, the free tier: rate-limited, no budget
  meta          Meta Model API (paid): budget `meta_budget_usd`, rollover `meta_rollover`
  subq          SubQ API (paid): budget `subq_budget_usd`, rollover `subq_rollover`
  liquid        Liquid AI decision models (paid): budget `liquid_budget_usd`, rollover `liquid_rollover`
  cloudflare    Cloudflare Workers AI: a free allowance of Neurons each UTC day (`cloudflare_free_neurons`, 10,000 = $0.11 at $0.011 per 1,000),
                used first, then a paid budget `cloudflare_budget_usd` (`cloudflare_rollover`); a call that fits neither is refused
  openrouter    OpenRouter (paid, credits): budget `openrouter_budget_usd`, rollover `openrouter_rollover`; the ledger also names the vendor that served each call
  vercel        Vercel Token Pass: a monthly allowance with a 5-hour window, both read from Vercel itself (vercelplan.py), so no budget is set
                here and what other tools on the team spend counts too; a call the pass cannot cover is refused
  opencode      OpenCode Go/Zen API: a flat plan, no budget (its windows are read through the CLI), calls and tokens still counted
  nim           NVIDIA NIM (build.nvidia.com): free, rate-limited, no budget
  groq, anyapi  free tiers (Groq: 8,000 tokens a minute a model; AnyAPI: a 100,000 token team cap), no budget
None of the other vendors shows a key's remaining credit to that key (checked 2026-11-14), so the ledger is the only count: a budget is what the
key may spend in the period, and the period runs from the last rollover (the rollover day, repeated monthly) to the next. With no rollover
date the budget is one pot that only goes down.

Before a call the runtime asks `reserve(provider, worst_usd)`: the call's worst case (its input, plus max_tokens of output at the output
price) must fit what is left once the calls still running have reserved theirs, else it is refused (OverBudget) and nothing is sent. After
it, `record(...)` writes the row with the real usage and frees the reservation. A failed call is recorded too (its cost is what the vendor
bills for it: nothing for a refused request).

A price (USD per million tokens) is a table under the model's options:
  price = { input = 0.10, output = 0.50, cache_read = 0.01, cache_write = 0.125, over = 100000, input_over = 0.50, output_over = 2.50 }
cache_read defaults to a tenth of input, cache_write to 1.25 x input; `over`: above that many prompt tokens the *_over prices apply. A list
of such tables with `from = "YYYY-MM-DD"` gives prices that change on a date (the latest one that has started applies). A call sent through
a vendor's batch API (batches.py) costs `batch` times the whole price (default BATCH, half: the Claude Message Batches discount).

A batch holds its calls' worst cases from submission until its results are in (up to a day): `reserve_many` takes them in one check, and
`hold` puts them back after a restart without checking (the batch was already sent, so its cost is coming whatever is left)."""

import calendar
import contextlib
import contextvars
import datetime
import threading
import time

from strata_python import groups as _groups

from stratamodels import settings, vercelplan
from stratamodels.runtimes import RunError

PROVIDERS = {
    "claude": dict(label="Claude API", budgeted=True),
    "gemini": dict(label="Google AI Studio (paid key)", budgeted=True),
    "gemini-free": dict(label="Google AI Studio (free tier)", budgeted=False),
    "nim": dict(label="NVIDIA NIM (free)", budgeted=False),
    "meta": dict(label="Meta Model API", budgeted=True),
    "subq": dict(label="SubQ API", budgeted=True),
    "liquid": dict(label="Liquid AI API", budgeted=True),
    "cloudflare": dict(label="Cloudflare Workers AI", budgeted=True, free_neurons=True),
    "openrouter": dict(label="OpenRouter", budgeted=True),
    "vercel": dict(label="Vercel Token Pass", budgeted=True, plan=True),
    "opencode": dict(label="OpenCode Go API (flat plan)", budgeted=False),
    "groq": dict(label="Groq (free tier)", budgeted=False),
    "anyapi": dict(label="AnyAPI (free models)", budgeted=False),
    "pangram": dict(label="Pangram (hosted MCP, API credits)", budgeted=False),
}
NEURON_USD = (
    0.011 / 1000
)  # what a Neuron costs on Workers AI beyond the free allowance (developers.cloudflare.com/workers-ai/platform/pricing)
WARN_AT = (0.5, 0.8, 1.0)  # shares of a budget at which the web app warns

_store = None
clock = time.time  # tests set it
_lock = threading.Lock()  # guards _reserved
_budget = (
    threading.RLock()
)  # one boundary for check-then-reserve and reservation-to-ledger, so two calls can't both fit the same budget
_reserved = {}  # provider -> {ticket: usd} of calls under way
_ticket = [0]
_job = contextvars.ContextVar("stratamodels_spend_job", default=(None, None))


class OverBudget(RunError):
    """The call would take a key past its budget: it is not made."""


def bind(store):
    """Count against this store's ledger from now on (None: no ledger, and every budgeted call is refused)."""
    global _store
    _store = store


@contextlib.contextmanager
def job(app, job_id):
    """The scheduler runs a job inside this, so the rows its calls write name the app and the job."""
    tok = _job.set((app, job_id))
    try:
        yield
    finally:
        _job.reset(tok)


# ---- prices ------------------------------------------------------------------------------------------------------------------------------


def price_now(price, now=None):
    """The price table that applies at `now` (epoch seconds) from a model's `price` option (one table, or a list with `from` dates)."""
    if not price:
        return None
    if isinstance(price, dict):
        return price
    day = datetime.datetime.fromtimestamp(now if now is not None else clock(), datetime.UTC).date().isoformat()
    started = [p for p in price if str(p.get("from", "")) <= day]
    return max(started, key=lambda p: str(p.get("from", ""))) if started else None


BATCH = 0.5  # what a batch API call costs against the same call made at once, unless the price table says (`batch`)


def list_price(price, now=None):
    """The price a model is going to be (and, once any freebie is over, is) charged at: the latest table not marked `promo = true` that has
    started, else the first one that will. A free or discounted spell is a table with `promo = true`; a model with no such mark lists at
    the price it has now. None for a model with no price."""
    if not price:
        return None
    if isinstance(price, dict):
        return price
    day = datetime.datetime.fromtimestamp(now if now is not None else clock(), datetime.UTC).date().isoformat()
    real = [p for p in price if not p.get("promo")] or list(price)
    started = [p for p in real if str(p.get("from", "")) <= day]
    if started:
        return max(started, key=lambda p: str(p.get("from", "")))
    return min(real, key=lambda p: str(p.get("from", "")))


def _cost_at(p, tokens_in, tokens_out, cache_read, cache_write, batch, image_tokens_out=0):
    if not p:
        return 0.0
    prompt = tokens_in + cache_read + cache_write
    over = p.get("over") and prompt > float(p["over"])
    pin = float(p.get("input_over", p["input"]) if over else p["input"])
    pout = float(p.get("output_over", p["output"]) if over else p["output"])
    pimg = float(p.get("image_output", pout))
    pread = float(p.get("cache_read", pin / 10))
    pwrite = float(p.get("cache_write", pin * 1.25))
    usd = (
        tokens_in * pin + tokens_out * pout + image_tokens_out * pimg + cache_read * pread + cache_write * pwrite
    ) / 1e6
    return usd * float(p.get("batch", BATCH)) if batch else usd


def cost(price, tokens_in=0, tokens_out=0, cache_read=0, cache_write=0, now=None, batch=False, image_tokens_out=0):
    """USD for a call's usage at a model's price (tokens_in: uncached input). 0 for a model with no price (a free provider). `batch`: sent
    through the vendor's batch API, at its discount."""
    return _cost_at(price_now(price, now), tokens_in, tokens_out, cache_read, cache_write, batch, image_tokens_out)


def list_cost(price, tokens_in=0, tokens_out=0, cache_read=0, cache_write=0, now=None, batch=False, image_tokens_out=0):
    """What the same usage costs at the list price (`list_price`): the figure to judge a model by while a freebie or discount lasts, next to
    `cost`, which is what is charged now."""
    return _cost_at(list_price(price, now), tokens_in, tokens_out, cache_read, cache_write, batch, image_tokens_out)


# List prices of models an agent serves on its own plan and this service does not (`POST /api/list-cost`): prices only, never served or matched
# to a role. Standard tier, read 2027-01-01 from ai.google.dev / cloud.google.com and developers.openai.com (gpt-6.1-terra: 2027-01-02, price trackers). A model added to the registry under
# the same name takes over, since the registry is looked up first.
PRICES_NOT_SERVED: dict[str, dict] = {
    "gemini-helium": {"input": 1.50, "output": 7.50, "cache_read": 0.075, "cache_write": 1.875},
    "gpt-6-luna": {
        "input": 0.10,
        "output": 0.50,
        "cache_read": 0.01,
        "cache_write": 0.125,
        "over": 272000,
        "input_over": 0.20,
        "output_over": 0.75,
    },
    "gpt-6.1-terra": {
        "input": 1.0,
        "output": 5.0,
        "cache_read": 0.05,
        "cache_write": 1.25,
        "over": 272000,
        "input_over": 2.0,
        "output_over": 7.5,
    },
    "gpt-6.2-sol": {
        "input": 2.0,
        "output": 10.0,
        "cache_read": 0.10,
        "cache_write": 2.50,
        "over": 272000,
        "input_over": 4.0,
        "output_over": 15.0,
    },
    "gpt-6.3-astra": {
        "input": 8.0,
        "output": 40.0,
        "cache_read": 0.40,
        "cache_write": 10.0,
        "over": 272000,
        "input_over": 16.0,
        "output_over": 60.0,
    },
}


def worst(price, tokens_in, max_tokens, now=None, batch=False, image_tokens_out=0):
    """The most a call can cost: all of its input uncached and every one of max_tokens (and any image output tokens) produced."""
    return cost(
        price, tokens_in=tokens_in, tokens_out=max_tokens, now=now, batch=batch, image_tokens_out=image_tokens_out
    )


# ---- periods -----------------------------------------------------------------------------------------------------------------------------


def _shift(d, months, day):
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return datetime.date(y, m + 1, min(day, calendar.monthrange(y, m + 1)[1]))


def period(rollover, now=None):
    """(start, next rollover) as UTC epoch seconds for a rollover date repeated monthly on its day; (0, None) without one."""
    if not rollover:
        return 0.0, None
    anchor = datetime.date.fromisoformat(rollover)
    today = datetime.datetime.fromtimestamp(now if now is not None else clock(), datetime.UTC).date()
    months = (today.year - anchor.year) * 12 + today.month - anchor.month
    start = _shift(anchor, months, anchor.day)
    if start > today:
        start = _shift(anchor, months - 1, anchor.day)
    nxt = _shift(start, 1, anchor.day)

    def ts(d):
        return datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.UTC).timestamp()

    return ts(start), ts(nxt)


# ---- a free daily allowance (Cloudflare's Neurons) -------------------------------------------------------------------------------------


def _day_start(now):
    t = datetime.datetime.fromtimestamp(now, datetime.UTC)
    return datetime.datetime(t.year, t.month, t.day, tzinfo=datetime.UTC).timestamp()


def free_day(provider, now=None):
    """(free USD a UTC day, when the day began, when it ends) for a provider with a free daily allowance, else (0.0, None, None)."""
    if not PROVIDERS[provider].get("free_neurons"):
        return 0.0, None, None
    free = settings.free_neurons(provider) * NEURON_USD
    start = _day_start(now if now is not None else clock())
    return free, start, start + 86400.0


def _free_used(provider, start):
    """What today's calls used of the free allowance, at list price (the ledger is the only count)."""
    return _store.api_list_cost(provider, start) if _store is not None else 0.0


def _paid_part(free, used, held, usd):
    """The part of a call of `usd` (list price) that falls past the day's free allowance, given `used` already and `held` by calls under way."""
    return max(0.0, used + held + usd - free) - max(0.0, used + held - free)


# ---- the ledger --------------------------------------------------------------------------------------------------------------------------


def state(provider, now=None, **read):
    """One provider's budget as it stands: budget, spent and calls this period, reserved (calls under way), left, period, warn level."""
    now = now if now is not None else clock()
    info = PROVIDERS[provider]
    if info.get("plan"):
        pass_ = read["pass_"] if "pass_" in read else vercelplan.status(now)
        return _plan_state(provider, info, pass_)
    usd, rollover = settings.budget(provider) if info["budgeted"] else (None, None)
    start, nxt = period(rollover, now)
    spent, calls = _store.api_spent(provider, start) if _store is not None else (0.0, 0)
    b_spent, b_calls = _store.api_spent(provider, start, batch=True) if _store is not None else (0.0, 0)
    with _lock:
        reserved = sum(_reserved.get(provider, {}).values())
    out = dict(
        provider=provider,
        label=info["label"],
        budgeted=info["budgeted"],
        unit="usd",
        budget=usd,
        rollover=rollover,
        period_start=start or None,
        next_rollover=nxt,
        spent=round(spent, 6),
        calls=calls,
        batch_spent=round(b_spent, 6),  # of `spent`, what went through a batch API (at its discount)
        batch_calls=b_calls,
        batch_saved=round(
            b_spent * (1 / BATCH - 1), 6
        ),  # what those calls would have cost more made at once (at the default discount)
        reserved=round(reserved, 6),
        left=None,
        used_share=None,
        warn=None,
    )
    if info["budgeted"]:
        free, day0, day1 = free_day(provider, now)
        held_paid = reserved  # a call under way holds its worst case against the budget
        if info.get("free_neurons"):
            used = _free_used(provider, day0)
            held_paid = _paid_part(free, used, 0.0, reserved)  # calls under way that will pass the free allowance
            free_left = max(free - used - reserved, 0.0)
            out.update(
                free_neurons=round(free / NEURON_USD),
                free_used_neurons=round(min(used, free) / NEURON_USD, 2),
                free_left_neurons=round(free_left / NEURON_USD, 2),
                free_resets=day1,
            )
        left = max((usd or 0.0) - spent - held_paid, 0.0) + (free_left if info.get("free_neurons") else 0.0)
        share = spent / usd if usd else None
        out.update(
            left=round(left, 6),
            used_share=None if share is None else round(share, 4),
            warn=(None if free else 1.0) if share is None else max([w for w in WARN_AT if share >= w], default=None),
        )
    return out


def _plan_state(provider, info, pass_):
    """A provider whose vendor says what is left (the Vercel Token Pass): budget and period are the vendor's, `left` is the least of what the
    month and the 5-hour window still allow, less what calls under way hold. Unknown (`left` None) when the vendor cannot be read."""
    nxt = pass_ and pass_["resets_at"]
    start = 0.0
    if nxt:  # a monthly pass: this period began a month before it ends
        end = datetime.datetime.fromtimestamp(nxt, datetime.UTC)
        start = datetime.datetime.combine(_shift(end.date(), -1, end.day), end.timetz()).timestamp()
    calls = _store.api_spent(provider, start)[1] if _store is not None else 0
    with _lock:
        reserved = sum(_reserved.get(provider, {}).values())
    out = dict(
        provider=provider,
        label=info["label"],
        budgeted=True,
        unit="usd",
        budget=None,
        rollover=None,
        period_start=start or None,
        next_rollover=nxt,
        spent=0.0,
        calls=calls,
        batch_spent=0.0,
        batch_calls=0,
        batch_saved=0.0,
        reserved=round(reserved, 6),
        left=None,
        used_share=None,
        warn=None,
        plan=None,
    )
    if pass_:
        left = pass_["remaining"]
        if pass_["window_limit"] is not None:
            left = min(left, pass_["window_limit"] - pass_["window_used"])
        spent = pass_["granted"] - pass_["remaining"]
        share = spent / pass_["granted"] if pass_["granted"] else None
        out.update(
            budget=pass_["granted"],
            spent=round(spent, 6),
            left=round(max(left - reserved, 0.0), 6),
            used_share=None if share is None else round(share, 4),
            warn=None if share is None else max([w for w in WARN_AT if share >= w], default=None),
            plan={k: pass_[k] for k in ("window_limit", "window_used", "window_resets_at", "checked_at")},
        )
    return out


def _reserve_plan(provider, worst_usd, now, pass_):
    """Refuse a call the pass cannot cover. An unknown pass lets it go: the request is pinned to the pass, so the vendor refuses it itself."""
    if _store is None:
        raise OverBudget(f"no spend ledger: {PROVIDERS[provider]['label']} calls are refused")
    st = state(provider, now, pass_=pass_)
    if st["left"] is None or (worst_usd <= st["left"] and st["left"] > 0):
        return
    window = st["plan"]["window_resets_at"]
    month_left = st["budget"] - st["spent"]
    at = window if window and month_left - st["reserved"] > st["left"] else st["next_rollover"]
    until = f" until {datetime.datetime.fromtimestamp(at, datetime.UTC):%Y-%m-%d %H:%M} UTC" if at else ""
    raise OverBudget(
        f"{st['label']}: this call could use ${worst_usd:.4f} and ${st['left']:.4f} of the allowance is left{until}"
    )


def summary(now=None):
    """Every provider's state (what GET /api/spend and the routing read)."""
    return [state(p, now) for p in PROVIDERS]


def _left(provider, now=None):
    """(what is left, the state) of a budgeted provider; raises OverBudget when there is no ledger or no budget."""
    if _store is None:
        raise OverBudget(f"no spend ledger: {PROVIDERS[provider]['label']} calls are refused")
    st = state(provider, now)
    if not st["budget"]:
        raise OverBudget(
            f"no budget is set for {st['label']}: set {provider}_budget_usd (and {provider}_rollover) first"
        )
    return st["left"], st


def _refusal(st, usd, what="this call"):
    until = (
        f" until {datetime.datetime.fromtimestamp(st['next_rollover'], datetime.UTC).date()}"
        if st["next_rollover"]
        else ""
    )
    return OverBudget(
        f"{st['label']}: {what} could cost ${usd:.4f} and ${st['left']:.4f} of the ${st['budget']:.2f} budget is left{until}"
    )


def hold(provider, worst_usd):
    """Reserve `worst_usd` without checking what is left (a call already made: a batch sent before a restart); returns its ticket."""
    with _lock:
        _ticket[0] += 1
        t = (provider, _ticket[0])
        _reserved.setdefault(provider, {})[t] = float(worst_usd)
    return t


def reserve(provider, worst_usd, now=None):
    """Hold `worst_usd` of a provider's budget for a call about to be made; returns a ticket for `record`. Raises OverBudget if it does not fit."""
    # a vendor's allowance is read before the lock: a slow vendor must not hold up every other key's reservations
    pass_ = vercelplan.status(now) if PROVIDERS[provider].get("plan") else None
    with _budget:
        if PROVIDERS[provider].get("plan"):
            _reserve_plan(provider, worst_usd, now, pass_)
        elif PROVIDERS[provider].get("free_neurons"):
            _reserve_free(provider, worst_usd, now)
        elif PROVIDERS[provider]["budgeted"]:
            left, st = _left(provider, now)
            if worst_usd > left:
                raise _refusal(st, worst_usd)
        return hold(provider, worst_usd)


def _reserve_free(provider, worst_usd, now):
    """A provider with a free daily allowance: the call's worst case may use what is left of it, and only the rest must fit the paid budget."""
    now = now if now is not None else clock()
    if _store is None:
        raise OverBudget(f"no spend ledger: {PROVIDERS[provider]['label']} calls are refused")
    free, day0, day1 = free_day(provider, now)
    used = _free_used(provider, day0)
    with _lock:
        held = sum(_reserved.get(provider, {}).values())
    need = _paid_part(free, used, held, worst_usd)
    if need <= 1e-12:
        return
    st = state(provider, now)
    paid_left = st["left"] - st["free_left_neurons"] * NEURON_USD  # what the paid budget has left
    if need > paid_left + 1e-12:
        until = datetime.datetime.fromtimestamp(day1, datetime.UTC).strftime("%H:%M UTC")
        paid = f" and ${max(paid_left, 0.0):.4f} of the ${st['budget'] or 0:.2f} paid budget" if st["budget"] else ""
        raise OverBudget(
            f"{st['label']}: this call could use {worst_usd / NEURON_USD:,.0f} Neurons and {st['free_left_neurons']:,.0f} of the "
            f"{st['free_neurons']:,} free ones are left today (until {until}){paid}: set {provider}_budget_usd to go past them"
        )


def reserve_many(provider, worsts, now=None):
    """Tickets for as many of `worsts` (each call's worst case, in order) as fit what is left together, checked once: a batch of thousands
    reads the ledger once, not per call. The calls past the first that does not fit get none: returns (tickets, refusal or None)."""
    with _budget:
        left, st = _left(provider, now) if PROVIDERS[provider]["budgeted"] else (float("inf"), None)
        tickets, total = [], 0.0
        for w in worsts:
            if total + w > left:
                return tickets, _refusal(st, total + w, f"{len(tickets) + 1} calls of this batch")
            total += w
            tickets.append(hold(provider, w))
        return tickets, None


def call_times(provider, since, model=None, model_key=None):
    """Epoch times of the calls the ledger holds for a provider's model since `since` (none without a ledger)."""
    return _store.api_call_times(provider, since, model, model_key) if _store is not None else []


def release(ticket):
    with _lock:
        _reserved.get(ticket[0], {}).pop(ticket, None)


def record(ticket, model, cost_usd=0.0, now=None, list_cost_usd=None, **fields):
    """Write a call's row (fields: tokens_in, tokens_out, cache_read, cache_write, ok, error, seconds, model_key, finish, request, response)
    and free its reservation, the row first so the spend never drops out of the count in between. Returns the row."""
    app, job_id = _job.get()
    free_provider = PROVIDERS.get(ticket[0], {}).get("free_neurons")
    if fields.get("response") is not None:
        fields["response"] = str(fields["response"])[:100_000]
    with _budget:
        try:
            if _store is None:
                return None
            if free_provider:  # the free allowance pays first: what is charged is the part of the call past it
                at = now if now is not None else clock()
                free, day0, _ = free_day(ticket[0], at)
                listed = float(cost_usd if list_cost_usd is None else list_cost_usd)
                cost_usd = _paid_part(free, _free_used(ticket[0], day0), 0.0, listed)
                list_cost_usd = listed
            return _store.add_api_call(
                at=now if now is not None else clock(),
                provider=ticket[0],
                model=model,
                app=app,
                job_id=job_id,
                cost_usd=round(float(cost_usd), 8),
                list_cost_usd=round(float(cost_usd if list_cost_usd is None else list_cost_usd), 8),
                **fields,
            )
        finally:
            release(ticket)


def per_task(since=0.0):
    """{(role, model key): {n, usd, tokens_in, tokens_out, failed}}: what one job of a role costs on a cloud model, from the ledger (mean
    over the jobs since `since`). What routing reads in place of a price-times-typical-tokens guess."""
    return _store.api_per_task(since) if _store is not None else {}


def series(since, bucket_s=86400.0, provider=None, model=None, app=None):
    """The ledger in time buckets since `since`, for the charts: [{t, provider, cost_usd, calls, failed, tokens, batch_cost_usd,
    batch_calls}] with t the bucket start (batch_*: the part sent through a batch API); only the calls of `provider`, `model` (the vendor's
    id) and `app` when given."""
    if _store is None:
        return []
    out = {}
    for at, provider_, model_, app_, usd, tokens, ok, batched in _store.api_points(since):
        if (provider and provider_ != provider) or (model and model_ != model) or (app and app_ != app):
            continue
        t = since + ((at - since) // bucket_s) * bucket_s
        b = out.setdefault(
            (t, provider_),
            dict(t=t, provider=provider_, cost_usd=0.0, calls=0, failed=0, tokens=0, batch_cost_usd=0.0, batch_calls=0),
        )
        b["cost_usd"] += usd
        b["calls"] += 1
        b["failed"] += 0 if ok else 1
        b["tokens"] += int(tokens or 0)
        if batched:
            b["batch_cost_usd"] += usd
            b["batch_calls"] += 1
    return [
        dict(b, cost_usd=round(b["cost_usd"], 6), batch_cost_usd=round(b["batch_cost_usd"], 6))
        for _, b in sorted(out.items())
    ]


# ---- groupings: the same ledger counted by source, request size, model... over any period (GET /api/spend/groups) -----------------------

GROUP_BY = ("provider", "model", "app", "size", "sent", "outcome", "day")
# A request's size is its input (uncached, cache read and cache write together) in tokens: what the price is charged on, and what a
# person means by "a big request". The bands are the ones the apps' calls fall into (a picture page, a long transcript, a whole book).
SIZE = _groups.Bands(
    [1_000, 10_000, 100_000], ["under 1k tokens", "1k to 10k tokens", "10k to 100k tokens", "100k tokens and over"]
)
MEASURES = ("calls", "failed", "tokens_in", "tokens_out", "cost_usd", "batch_calls", "batch_cost_usd")


def _key(row, by):
    """The group's value of one grouping key for a ledger row (see GROUP_BY)."""
    if by == "size":
        return SIZE.of(row["tokens_in"] + row["cache_read"] + row["cache_write"])
    if by == "sent":
        return "in a batch" if row["batch"] else "at once"
    if by == "outcome":
        return "answered" if row["ok"] else "failed"
    if by == "day":
        return datetime.datetime.fromtimestamp(row["at"], datetime.UTC).date().isoformat()
    return row[by] or "–"


def groups(rows, by):
    """The ledger rows counted per group of the keys in `by` (any of GROUP_BY, in that order): one dict per group with its key values
    and calls, failed, tokens in/out, cost_usd and what went in batches. Sizes come out smallest first, days and the rest in the order the
    calls were made, so a table reads the same way every time."""
    if any(k not in GROUP_BY for k in by):
        raise ValueError(f"group by {', '.join(GROUP_BY)}")
    measured = {
        "calls": lambda r: 1,
        "failed": lambda r: 0 if r["ok"] else 1,
        "tokens_in": lambda r: r["tokens_in"] + r["cache_read"] + r["cache_write"],
        "tokens_out": lambda r: r["tokens_out"],
        "cost_usd": lambda r: r["cost_usd"],
        "batch_calls": lambda r: 1 if r["batch"] else 0,
        "batch_cost_usd": lambda r: r["cost_usd"] if r["batch"] else 0.0,
    }
    out = _groups.aggregate(rows, by={k: (lambda r, k=k: _key(r, k)) for k in by}, measures=measured)
    # aggregate keeps the order calls were first seen in; sizes are the one key with a natural order of its own
    if "size" in by:
        out.sort(key=lambda g: SIZE.labels.index(g["size"]))
    return [dict(g, cost_usd=round(g["cost_usd"], 6), batch_cost_usd=round(g["batch_cost_usd"], 6)) for g in out]
