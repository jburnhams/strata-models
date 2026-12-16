"""The model leaderboard: one row per registry model with what it is (where it runs, free or paid, tier, size group, priority), what it has done lately
(calls, failures, speed, tokens, spend) and what the evals found (the verdicts of the experiments it was a candidate in). Everything is read from what the
service already keeps: the registry and catalogue (models.toml, catalogue.toml), the job table (local models), the API ledger (cloud models) and the kept
eval analyses. The web page sorts and filters the rows; nothing here ranks them, because which column matters depends on the question."""

from stratamodels import routing, runtimes, spend

WHERE = {
    "local": "local",
    "subscription": "subscription",
    "api": "cloud",
}  # a backend's kind -> how the page says where a model runs


def _price(m, offer):
    """(USD per million input tokens, per million output tokens) a model is charged today: its own `price` option, else its catalogue offer's; None, None for
    a local or plan model with none."""
    p = spend.price_now((m.options or {}).get("price")) or spend.price_now(offer.price if offer else None)
    if not p:
        return None, None
    a, b = p.get("in", p.get("input")), p.get("out", p.get("output"))
    return (None if a is None else float(a)), (None if b is None else float(b))


def _evals(found, keys):
    """The model's eval record: how many experiments found it better, worse or the same as their baseline, whether it is a baseline, and `net` (better less
    worse) to sort by. `found` is routing.evidence ({(role, key): [verdict]}); `keys` the model's own key and the eval names its offer lists."""
    seen, vs = set(), []
    for (_role, k), items in found.items():
        if k in keys:
            for v in items:
                if (v["experiment"], v["candidate"]) not in seen:
                    seen.add((v["experiment"], v["candidate"]))
                    vs.append(v)
    count = {n: sum(v["verdict"] == n for v in vs) for n in ("better", "worse", "same", "baseline")}
    return dict(
        **count,
        verdict=routing.verdict(vs),
        net=count["better"] - count["worse"],
        experiments=sorted({v["experiment"] for v in vs}),
    )


def build(registry, catalogue, store, found=None, config=None, since=0.0, card_gb=None, missing=None, resident=()):
    """The rows. `since` (epoch seconds) starts the usage window; `found` is routing.evidence's; `config` the Model config table
    ({key: {size, capabilities, priority}}), which overrides the catalogue's tags as routing does; `resident` the models loaded now."""
    found, config = found or {}, config or {}
    jobs, health, ledger = store.job_usage(since), store.call_health(since), store.api_usage(since)
    out = []
    for m in registry.models.values():
        if (
            "~" in m.key or m.runtime == "recorded"
        ):  # a `~` key is a per-app variant of a model, `recorded` replays eval outputs: neither serves anything
            continue
        bk = routing._backend_of(catalogue, m)
        b = catalogue.backends.get(bk)
        if b is None:
            continue
        offer = next(
            (o for o in catalogue.offers.values() if o.backend == bk and o.model == (m.options or {}).get("model")),
            None,
        )
        local = (catalogue.local or {}).get(m.key) or {}
        cfg = config.get(m.key) or {}
        pin, pout = _price(m, offer)
        free = bool(offer and offer.free) or routing.zero_priced(m)
        j, h, a = jobs.get(m.key) or {}, health.get(m.key) or {}, ledger.get(m.key) or {}
        # a cloud model's calls are the ledger's (the jobs table has one row per job, not per attempt); a local one, or a plan model that spends nothing, is counted by jobs
        ledgered = b.kind != "local" and bool(a.get("calls"))
        calls, failed = (a["calls"], a["failed"]) if ledgered else (j.get("jobs", 0), j.get("failed", 0))
        median = h.get("median_s") if ledgered else j.get("median_run_s")
        cost = a.get("cost_usd") if ledgered else None
        lacks = runtimes.missing_for(m, missing or {}) if m.served else []
        why = (
            None
            if m.served and not lacks
            else f"runtime {m.runtime} is not served here"
            if not m.served
            else f"runtime {m.runtime} needs {', '.join(lacks)}"
        )
        if why is None and b.kind == "local" and card_gb is not None and m.vram_gb > card_gb:
            why = f"needs {m.vram_gb:g} GB, the card gives {card_gb:.1f}"
        out.append(
            dict(
                key=m.key,
                name=m.name,
                runtime=m.runtime,
                backend=bk,
                backend_name=b.name or bk,
                where=WHERE.get(b.kind, b.kind),
                free=free,
                paid=(not free) and b.kind == "api",
                tier=offer.tier if offer else local.get("tier"),
                group=cfg.get("size") if "size" in cfg else routing._group(offer, catalogue, m.key),
                priority=cfg.get("priority")
                if cfg.get("priority") is not None
                else routing._priority(offer, catalogue, m.key),
                capabilities=sorted(cfg["capabilities"])
                if "capabilities" in cfg
                else sorted(routing._capabilities(offer, catalogue, m.key)),
                roles=list(m.roles),
                default_for=[r for r, role in registry.roles.items() if role.model == m.key],
                vram_gb=m.vram_gb,
                served=m.served,
                callable=why is None,
                why_not=why,
                resident=m.key in resident,
                price_in=pin,
                price_out=pout,
                calls=calls,
                failed=failed,
                error_rate=(failed / calls) if calls else None,
                median_s=median,
                s_per_kw=h.get("s_per_kw"),
                gpu_s=j.get("run_s")
                if bk == "local-gpu"
                else None,  # a CPU model (tesseract) records run seconds too, but they are not GPU time
                tokens_in=a.get("tokens_in") if ledgered else None,
                tokens_out=a.get("tokens_out") if ledgered else None,
                cost_usd=cost,
                usd_per_call=(cost / calls) if cost is not None and calls else None,
                last_at=a.get("last_at") if ledgered else None,
                evals=_evals(found, {m.key, *(offer.evals if offer else ())}),
            )
        )
    return out
