"""Cloudflare Workers AI text embeddings (runtime `cloudflare-embed`, role `text-embed`): bge-m3, Qwen3-Embedding, EmbeddingGemma on Workers AI's
OpenAI-compatible `/ai/v1/embeddings`, keys and budget as runtimes/cloudflare.py (the free Neurons first, spend.py). Embeddings are the cheapest thing Workers
AI sells (bge-m3: $0.012 per million tokens, about 1,075 Neurons), so the 10,000 free Neurons a day cover around nine million tokens.

options (models.toml): `model` (the Workers AI id), `price` ({ input = 0.012, output = 0.0 }), `limits` (embeddings: 3,000 requests a minute), `parallel`,
  `query_prefix`, `doc_prefix` and `dim` as runtimes/llamaembed.py, `base_url`
params and result: exactly runtimes/llamaembed.py's (texts | query + docs | query + corpus + pick), plus cost_usd, list_cost_usd and provider.
Uses no GPU here. Not run against the live API yet (shape from developers.cloudflare.com/workers-ai/features/openai-compatibility)."""

import time

import numpy as np

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, cloudflare, llamaembed

PROVIDER = cloudflare.PROVIDER
ACCOUNT = cloudflare.ACCOUNT
PARAMS = llamaembed.PARAMS
BATCH = 32  # texts per request (Workers AI takes up to 100 per call, fewer for long ones)
TRIES = 3


def waits(options):
    return True  # a hosted call: the wait lane, capped per model by `parallel`


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Workers AI model id (options.model)")
    if not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: its spend could not be counted")
    try:
        keys.get(PROVIDER)
        keys.get(ACCOUNT)
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        model=o["model"],
        price=o["price"],
        limits=cloud.limits_of(o),
        gate=cloud.gate_key("cloudflare-embed", o["model"]),
        base=o.get("base_url") or cloudflare.BASE,
        query_prefix=o.get("query_prefix", ""),
        doc_prefix=o.get("doc_prefix", ""),
        dim=int(o["dim"]) if o.get("dim") else None,
    )


def url(handle):
    return handle["base"].format(account=keys.get(ACCOUNT)).rstrip("/") + "/embeddings"


def _call(handle, chunk, post, sleep):
    """(vectors, tokens, cost) of one request of texts; reserved against the budget first, recorded after."""
    b = dict(model=handle["model"], input=chunk)
    bound = sum(len(t.encode()) for t in chunk)  # a token per byte: an upper bound for the reservation
    now = spend.clock()
    ticket = spend.reserve(PROVIDER, spend.worst(handle["price"], bound, 0, now=now), now=now)
    t0 = time.perf_counter()
    log = dict(texts=len(chunk), chars=sum(len(t) for t in chunk))
    try:
        for attempt in range(TRIES):
            try:
                cloud.wait_turn(
                    handle.get("gate") or handle["model"],
                    handle.get("limits") or [],
                    sleep,
                    lambda since: spend.call_times(PROVIDER, since, handle["model"], handle["key"]),
                )
                r = post(url(handle), b, {"authorization": f"Bearer {keys.get(PROVIDER)}"})
                break
            except cloud.HttpError as e:
                if e.status == 429 and attempt + 1 < TRIES:
                    sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                    continue
                _failed(ticket, handle, e, t0, log)
                raise RunError(f"Workers AI {e.status}: {e.body[:300]}")
            except (RunError, keys.MissingKey) as e:
                _failed(ticket, handle, e, t0, log)
                raise RunError(str(e))
        data = sorted(r.get("data") or [], key=lambda d: d.get("index", 0))
        if len(data) != len(chunk):
            e = f"Workers AI returned {len(data)} embeddings for {len(chunk)} texts"
            _failed(ticket, handle, e, t0, log)
            raise RunError(e)
        tokens = int(
            (r.get("usage") or {}).get("prompt_tokens") or bound // 3
        )  # the reply carries no usage (seen 2026-12-11): about three bytes a token
        usd = spend.cost(handle["price"], tokens_in=tokens, now=now)
        list_usd = spend.list_cost(handle["price"], tokens_in=tokens, now=now)
        row = spend.record(
            ticket,
            handle["model"],
            usd,
            list_cost_usd=list_usd,
            ok=True,
            seconds=round(time.perf_counter() - t0, 2),
            model_key=handle["key"],
            request=log,
            tokens_in=tokens,
            tokens_out=0,
        )
        return [d["embedding"] for d in data], tokens, (row["cost_usd"] if row else usd), list_usd
    finally:
        spend.release(ticket)


def _failed(ticket, handle, e, t0, log):
    spend.record(
        ticket,
        handle["model"],
        ok=False,
        error=str(e)[:2000],
        seconds=round(time.perf_counter() - t0, 2),
        model_key=handle["key"],
        request=log,
    )


def embed(handle, texts, post, sleep, totals):
    """(vectors (n, dim) float32) of `texts` in order; a text embedded before comes from the handle's cache (llamaembed.embed's rule)."""
    cache = handle.setdefault("cache", {})
    texts = [t[: llamaembed.MAX_BODY_CHARS] or " " for t in texts]
    todo = list(dict.fromkeys(t for t in texts if t not in cache))
    for i in range(0, len(todo), BATCH):
        chunk = todo[i : i + BATCH]
        vecs, tokens, usd, list_usd = _call(handle, chunk, post, sleep)
        totals["tokens"] += tokens
        totals["usd"] += usd
        totals["list_usd"] += list_usd
        for t, v in zip(chunk, vecs, strict=True):
            cache[t] = llamaembed._normalise(v, handle.get("dim"))
    out = [cache[t] for t in texts]
    if len(cache) > llamaembed.CACHE_MAX:
        for k in list(cache)[: len(cache) // 2]:
            del cache[k]
    return np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)


def run(handle, params, post=None, sleep=time.sleep):
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params for a text-embedding model: {sorted(unknown)}")
    pairs = "query" in params or "docs" in params or "corpus" in params
    if pairs == ("texts" in params):
        raise RunError("give either texts, or query with docs (or corpus and pick)")
    if "corpus" in params:
        if "docs" in params:
            raise RunError("give docs, or corpus and pick, not both")
        params = dict(params, docs=llamaembed.corpus_docs(handle, params["corpus"], params.get("pick")))
    post = post or cloud.post
    totals = dict(tokens=0, usd=0.0, list_usd=0.0)
    t0 = time.perf_counter()
    if pairs:
        q, docs = params.get("query"), params.get("docs")
        if (
            not isinstance(q, str)
            or not isinstance(docs, list)
            or not docs
            or not all(isinstance(d, str) for d in docs)
        ):
            raise RunError("query is a string and docs a non-empty list of strings")
        vq = embed(handle, [handle["query_prefix"] + q], post, sleep, totals)
        vd = embed(handle, [handle["doc_prefix"] + d for d in docs], post, sleep, totals)
        scores = [round(float(x), 6) for x in vd @ vq[0]]
        res: dict = dict(scores=scores, dim=int(vq.shape[1]))
    else:
        texts = params["texts"]
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise RunError("texts is a list of strings")
        v = embed(handle, [handle["doc_prefix"] + t for t in texts], post, sleep, totals)
        res = dict(n=len(texts), dim=int(v.shape[1]) if len(texts) else 0)
        if params.get("out"):
            np.savez_compressed(params["out"], vectors=v)
            res["out"] = params["out"]
        else:
            res["vectors"] = [[round(float(x), 6) for x in row] for row in v]
    return dict(
        res,
        tokens_in=totals["tokens"],
        cut=0,
        cost_usd=round(totals["usd"], 9),
        list_cost_usd=round(totals["list_usd"], 9),
        seconds=round(time.perf_counter() - t0, 2),
        model=handle["key"],
        provider=PROVIDER,
    )


def unload(handle):
    handle.clear()
