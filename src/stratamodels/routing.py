"""Cloud or local: every way a role can be served here (the GPU and CPU lanes, the subscription CLIs, the API keys), each with its power, its
cost and what is left of its allowance, ranked so a job goes where it should.

The catalogue (catalogue.toml in this package, the data folder's merged over it) describes the backends and the cloud models; the registry
gives the local models (VRAM) and any cloud model already served (runtime, options.price); the job history gives a local model's GPU seconds
per call; the eval summaries say which models beat the role's current one on real data (Jonathan's rule: model choices come from evals, the
current model as baseline), and outrank the catalogue's tier guess.

Costs are kept in their own units, because they are not the same kind of thing: GPU seconds (free, but one card), a share of a
subscription's window (free until it runs out), requests (NIM), dollars (the paid keys). Each backend has an `order` (Jonathan, 2026-11-14:
the GPU, then the free but limited ones, then codex sparingly, then the paid keys), and `usd_equiv` prices every option in dollars
(electricity, the plan's monthly price spread over its calls) only so they can be read side by side.

goal "cheapest" (the default): among the options no worse than the role's current model, the one that spends first in that order.
goal "best": the strongest (eval verdict, then tier), then the cheapest of those.
Nothing here calls a model or handles a key: allowances are read from the CLIs' own usage commands (evals.cloud.USAGE) and the API keys'
spend tracking (stratamodels.spend, when it is deployed)."""

import dataclasses
import math
import os
import threading
import time
import tomllib

from stratamodels import runtimes, settings

BUILTIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalogue.toml")
GOALS = ("cheapest", "best")
SIZES = (
    "small",
    "medium",
    "large",
)  # a model's power group (catalogue.toml `group`); groups.py takes a job's name for one
FREE = "free"  # a job may ask for `free` (any size) or `free-small`, `free-medium`, `free-large`: the free hosted models, strongest tier first
GROUPS = SIZES + (FREE,) + tuple(f"{FREE}-{s}" for s in SIZES)  # every name a job can give instead of a model


def split_group(name):
    """(free, size) of a group name: small -> (False, "small"); free -> (True, None); free-medium -> (True, "medium")."""
    if name == FREE:
        return True, None
    if name.startswith(FREE + "-"):
        return True, name[len(FREE) + 1 :]
    return False, name


IMAGES = {"vision-language", "judge-vision", "ocr"}  # roles whose input is a picture: a cloud model must take one
AUDIO = {"transcribe", "transcribe-fast", "judge-audio"}
EVAL_RANK = {"better": 1, "same": 0, "baseline": 0, "worse": -1}


class CatalogueError(ValueError):
    """catalogue.toml is wrong."""


@dataclasses.dataclass(frozen=True)
class Backend:
    key: str
    kind: str  # local | subscription | api
    name: str = ""
    order: int = 9
    use: str = ""
    min_left: float = 0.10
    allowance: str = ""  # codex | opencode | spend:<provider> | ""
    leaves: bool = True
    plan_usd_month: float | None = None
    watts: float | None = None
    usd_per_kwh: float | None = None
    fallback_for: str = ""
    note: str = ""

    def to_json(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class Offer:
    key: str
    backend: str
    model: str
    roles: tuple
    family: str = ""
    tier: int | None = None
    images: bool = False
    audio: bool = False
    price: dict | None = None  # USD per million tokens {in, out}
    quota: dict | None = None  # {bucket, per_call, window?}
    evals: tuple = ()
    note: str = ""
    group: str = ""  # small | medium | large: the model's power, tagged by hand (catalogue.toml)
    capabilities: tuple = ()  # what the model takes beyond text: tools (images and audio come from the flags above)
    priority: int | None = None  # its place in its size group: lower is tried first
    free: bool = False  # a hosted model that costs nothing per call (free tier or no-charge plan model): the `free` groups pick from these
    traits: tuple = ()  # what it can do that a role may need (json: replies as JSON that follows a schema); matched against `[role_needs.<role>]`

    def to_json(self):
        d = dataclasses.asdict(self)
        d["roles"], d["evals"], d["capabilities"] = list(self.roles), list(self.evals), list(self.capabilities)
        d["traits"] = list(self.traits)
        return d


def _read(path):
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise CatalogueError(f"{path}: {e}")


def _merge(base, extra):
    """Tables merged all the way down: the data folder's file changes one field of one backend (or of an offer's quota) without restating the
    rest. A value that is not a table replaces the one below it."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Catalogue:
    def __init__(self, backends, offers, local=None, defaults=None, role_needs=None):
        self.backends, self.offers, self.local, self.defaults = (
            backends,
            offers,
            dict(local or {}),
            dict(defaults or {}),
        )
        self.role_needs = {str(k): dict(v) for k, v in (role_needs or {}).items()}
        for o in offers.values():
            if o.backend not in backends:
                raise CatalogueError(f"offer {o.key!r} names backend {o.backend!r}, which is not in the catalogue")
        for b in backends.values():
            if b.fallback_for and b.fallback_for not in backends:
                raise CatalogueError(
                    f"backend {b.key!r} is a fallback for {b.fallback_for!r}, which is not in the catalogue"
                )

    @classmethod
    def from_dict(cls, d):
        dflt = d.get("defaults") or {}
        backends = {}
        for k, b in (d.get("backends") or {}).items():
            try:
                backends[k] = Backend(
                    key=k,
                    kind=str(b["kind"]),
                    name=str(b.get("name", k)),
                    order=int(b.get("order", 9)),
                    use=str(b.get("use", "")),
                    min_left=float(b.get("min_left", dflt.get("min_left", 0.10))),
                    allowance=str(b.get("allowance", "")),
                    leaves=bool(b.get("leaves", b["kind"] != "local")),
                    plan_usd_month=None if b.get("plan_usd_month") is None else float(b["plan_usd_month"]),
                    watts=None if b.get("watts") is None else float(b["watts"]),
                    usd_per_kwh=None if b.get("usd_per_kwh") is None else float(b["usd_per_kwh"]),
                    fallback_for=str(b.get("fallback_for", "")),
                    note=str(b.get("note", "")),
                )
            except (KeyError, TypeError, ValueError) as e:
                raise CatalogueError(f"backend {k!r}: {e!r}")
            if backends[k].kind not in ("local", "subscription", "api"):
                raise CatalogueError(f"backend {k!r}: kind is local, subscription or api, not {backends[k].kind!r}")
        offers = {}
        for k, o in (d.get("offers") or {}).items():
            try:
                offers[k] = Offer(
                    key=k,
                    backend=str(o["backend"]),
                    model=str(o["model"]),
                    roles=tuple(o.get("roles") or ()),
                    family=str(o.get("family", o["model"])),
                    tier=None if o.get("tier") is None else int(o["tier"]),
                    images=bool(o.get("images", False)),
                    audio=bool(o.get("audio", False)),
                    price=dict(o["price"]) if o.get("price") is not None else None,
                    quota=dict(o["quota"]) if o.get("quota") is not None else None,
                    evals=tuple(o.get("evals") or ()),
                    note=str(o.get("note", "")),
                    group=str(o.get("group", "")),
                    capabilities=tuple(str(c) for c in o.get("capabilities") or ()),
                    priority=None if o.get("priority") is None else int(o["priority"]),
                    free=bool(o.get("free", False)),
                    traits=tuple(str(c) for c in o.get("traits") or ()),
                )
            except (KeyError, TypeError, ValueError) as e:
                raise CatalogueError(f"offer {k!r}: {e!r}")
        return cls(backends, offers, d.get("local"), dflt, d.get("role_needs"))

    @classmethod
    def load(cls, builtin=BUILTIN, override=None):
        """The built-in catalogue with the data folder's catalogue.toml merged over it."""
        return cls.from_dict(
            _merge(_read(builtin), _read(override or os.path.join(settings.data_dir(), "catalogue.toml")))
        )

    def needs(self, role):
        """What `role` needs of a model ({} when it lists its offers instead): tier_min, traits (all of them), images, audio."""
        return dict((self.role_needs or {}).get(role) or {})

    def serves(self, offer, role):
        """Whether `offer` can serve `role`: it names the role, or it meets what the role needs."""
        if role in offer.roles:
            return True
        n = self.needs(role)
        if not n:
            return False
        if n.get("tier_min") is not None and (offer.tier is None or offer.tier < int(n["tier_min"])):
            return False
        if n.get("images") and not offer.images:
            return False
        if n.get("audio") and not offer.audio:
            return False
        return all(tr in offer.traits for tr in n.get("traits") or ())

    def tokens(self, role):
        return (self.defaults.get("tokens") or {}).get(role) or dict(
            self.defaults.get("default_tokens") or {"in": 2000, "out": 500}
        )

    def to_json(self):
        return dict(
            backends=[b.to_json() for b in sorted(self.backends.values(), key=lambda b: (b.order, b.key))],
            offers=[o.to_json() for o in self.offers.values()],
            local=self.local,
            defaults=self.defaults,
            role_needs=self.role_needs,
        )


# ---- eval evidence ----------------------------------------------------------------------------------------------------------------------------
def evidence_from(summaries):
    """{(role, model key): [verdict]} from experiments' analyses (evals.core.analyse: the kept eval_summaries rows). A candidate's verdict
    against its experiment's baseline becomes better (adopted), worse (rejected and worse on the primary metric), or same (unclear, or
    rejected for a small gain or a broken guard such as latency: not worse at the job); the baseline itself is "baseline"."""
    out = {}
    for res in summaries:
        exp = (res or {}).get("experiment") or {}
        role, base = exp.get("role"), exp.get("baseline")
        per = ((res or {}).get("decision") or {}).get("per_candidate") or {}
        base_model = next((c.get("model") for c in exp.get("candidates") or [] if c.get("name") == base), None)
        for c in exp.get("candidates") or []:
            if c.get("stages") or c.get("options"):
                continue  # a pipeline or a load variant: its verdict is that configuration's, not the model's as served
            name, model = c.get("name"), c.get("model")
            if not model or (name != base and model == base_model):
                continue  # no model, or the baseline's own model in another configuration (beam 1 against beam 5): tuning, not a model choice
            if name == base:
                v = dict(experiment=exp.get("name"), candidate=name, verdict="baseline", why="")
            elif name in per:
                d = per[name]
                gain = d.get("gain")
                worse = d.get("verdict") == "reject" and isinstance(gain, (int, float)) and gain == gain and gain < 0
                v = dict(
                    experiment=exp.get("name"),
                    candidate=name,
                    verdict="better" if d.get("verdict") == "adopt" else "worse" if worse else "same",
                    why=d.get("why", ""),
                )
            else:
                continue  # not run yet
            out.setdefault((role, model), []).append(v)
    return out


def evidence(engine):
    """evidence_from the kept analyses in the database (never worked out here: a stale one is still the best reading there is)."""
    from sqlalchemy import select

    from stratamodels.db import session
    from stratamodels.db.models import EvalSummary

    with session(engine) as s:
        return evidence_from([r.result for r in s.scalars(select(EvalSummary))])


def verdict(found):
    """One verdict from several experiments: better if one adopted it and none found it worse, worse the other way round, else same; None
    when no eval has it."""
    vs = {f["verdict"] for f in found}
    if not vs:
        return None
    if vs == {"baseline"}:
        return "baseline"
    if "better" in vs and "worse" not in vs:
        return "better"
    if "worse" in vs and "better" not in vs:
        return "worse"
    return "same"


# ---- allowances -----------------------------------------------------------------------------------------------------------------------------
class Allowances:
    """What is left of each backend's allowance, read at most every `ttl_s` (agy /usage takes seconds; none of these readings calls a model).
    left(offer) -> {left: 0-1 or None, detail, error?, usd_left?, unit?}."""

    def __init__(self, catalogue, usage=None, spend=None, ttl_s=300.0, clock=time.time):
        self.cat, self.usage, self.spend, self.ttl_s, self.clock = catalogue, usage, spend, ttl_s, clock
        self.memo, self.guard = {}, threading.Lock()

    def _usage(self):
        if self.usage is None:
            from stratamodels.evals import cloud

            self.usage = cloud.USAGE
        return self.usage

    def _spend(self):
        if self.spend is None:
            try:
                from stratamodels import (
                    spend,
                )  # the API keys' tracking (thread "Claude API client with budget monitoring")
            except ImportError:
                return None
            self.spend = spend.summary
        return self.spend

    def _cached(self, key, read):
        with self.guard:
            hit = self.memo.get(key)
            if hit and self.clock() - hit[0] < self.ttl_s:
                return hit[1]
        try:
            v = read()
        except Exception as e:  # a CLI that is signed out or slow: unknown, not empty
            v = dict(left=None, detail="", error=f"{type(e).__name__}: {e}")
        with self.guard:
            self.memo[key] = (self.clock(), v)
        return v

    def left(self, backend, model=None):
        b = self.cat.backends[backend]
        src = b.allowance
        if not src:
            return dict(left=None, detail="not tracked")
        if src == "codex":

            def read_cli():
                buckets = self._usage()[src](model)
                if not buckets:
                    return dict(left=None, detail="", error=f"{src} gave no readable allowance")
                low = min(buckets, key=lambda x: x[1])
                return dict(
                    left=float(low[1]),
                    detail=", ".join(f"{n} {r:.0%} left" for n, r, _ in buckets),
                    resets=low[2],
                )

            return self._cached((src, src), read_cli)
        if src.startswith("spend:"):
            provider = src.split(":", 1)[1]

            def read_spend():
                fn = self._spend()
                if fn is None:
                    return dict(left=None, detail="spend tracking not deployed yet")
                row = next((r for r in fn() if r.get("provider") == provider), None)
                if row is None:
                    return dict(left=None, detail=f"no budget set for {provider}")
                if row.get("budgeted") is False:  # a free key: rate limited, no money to run out of
                    return dict(left=None, free=True, detail=f"{provider}: free, rate limited")
                budget, left = row.get("budget"), row.get("left")
                frac = None if not budget or left is None else max(0.0, float(left) / float(budget))
                unit = row.get("unit") or "usd"
                return dict(
                    left=frac,
                    amount_left=left,
                    unit=unit,
                    detail=f"{left} of {budget} {unit} left"
                    + (f", rolls over {row['next_rollover']}" if row.get("next_rollover") else ""),
                )

            return self._cached(("spend", provider), read_spend)
        return dict(left=None, detail=f"unknown allowance source {src!r}")


# ---- the options for a role -------------------------------------------------------------------------------------------------------------
SUBSCRIPTION_RUNTIMES = {
    "codex-cli": "codex",
    "opencode-cli": "opencode",
}  # runtimes/subscription.py: a live CLI model spends its backend's allowance


def _backend_of(cat, m):
    """A registry model's backend: the one its options name (`backend`), else the first of its keys (`keys`: a gemini-api model uses the free key
    alone unless its keys name the paid one, and spends as its first), else its runtime (claude-api, nvidia-nim, gemini-api, meta-api, subq-api, openrouter-api; codex-cli and opencode-cli are the codex and opencode backends);
    everything else runs here, on the GPU or, with no VRAM, the CPU."""
    opts = m.options or {}
    keys = opts.get("keys") or (["gemini-free"] if m.runtime == "gemini-api" else [])
    first = {"gemini": "gemini-api"}.get(keys[0], keys[0]) if keys else None
    b = (
        opts.get("backend")
        or (first if first in cat.backends else None)
        or SUBSCRIPTION_RUNTIMES.get(m.runtime, m.runtime)
    )
    if b in cat.backends and cat.backends[b].kind != "local":
        return b
    return "local-gpu" if m.vram_gb > 0 else "local-cpu"


def zero_priced(m):
    """Whether a registry model's own price (options.price, a table or a list with `from` dates) is zero today: a promotional spell, or free
    for good. Read at call time, so a model leaves the free groups the day its price starts. No price (a plan or local model): not."""
    from stratamodels import spend

    p = spend.price_now((m.options or {}).get("price"))
    if not p:
        return False
    pin, pout = p.get("in", p.get("input")), p.get("out", p.get("output"))
    return pin is not None and pout is not None and float(pin) == 0 and float(pout) == 0


def model_free(cat, m):
    """Whether a registry model is a free hosted model: its price is zero today (promotional or otherwise), or the catalogue offer for its backend
    and model id is tagged `free`."""
    if zero_priced(m):
        return True
    b = _backend_of(cat, m)
    mid = (m.options or {}).get("model")
    return any(o.free for o in cat.offers.values() if o.backend == b and o.model == mid)


def _usd(price, tokens):
    from stratamodels import (
        spend,
    )  # a price may be a list with `from` dates: the table that applies now (spend.price_now)

    price = spend.price_now(price)
    # the catalogue says {in, out}, a registry model's options {input, output}
    pin, pout = (
        (price or {}).get("in", (price or {}).get("input")),
        (price or {}).get("out", (price or {}).get("output")),
    )
    if pin is None or pout is None:
        return None
    return (float(pin) * tokens["in"] + float(pout) * tokens["out"]) / 1e6


def grant_needs(cat, roles, models):
    """`models` with the roles their catalogue offer earns by meeting what a role needs (`[role_needs.<role>]`), added to the roles they already have.
    Only roles in `roles` (a role no one defined cannot be served), never to a recorded or variant model. A role a model lists by hand stays."""
    out = {}
    for k, m in models.items():
        add = ()
        if cat.role_needs and m.runtime != "recorded" and "~" not in k:
            b = cat.backends.get(_backend_of(cat, m))
            offer = None
            if b is not None:
                offer = next(
                    (
                        o
                        for o in cat.offers.values()
                        if o.backend == b.key and o.model == (m.options or {}).get("model")
                    ),
                    None,
                )
            if offer is not None:
                add = tuple(
                    r
                    for r in cat.role_needs
                    if r in roles
                    and r not in m.roles
                    and r not in (m.options or {}).get("eval_roles", ())
                    and cat.serves(offer, r)
                )
        out[k] = dataclasses.replace(m, roles=tuple(m.roles) + add) if add else m
    return out


def options(cat, reg, role, stats=None, found=None, missing=None, card_gb=None, measured=None, config=None):
    """Every way to serve `role`, unranked: dicts with key, backend, kind, model, tier, family, callable (and why not), evals, cost.
    `card_gb`: what the GPU can give a model (the card less the reserve); a local model that needs more cannot be called.
    `measured`: {(role, model key): {n, usd, ...}} (stratamodels.spend.per_task): what a job really cost, over the catalogue's estimate.
    `config`: {model key: {"size", "capabilities", "priority"}} from the Model config table: it overrides the catalogue's tags for those models."""
    stats, found, missing, measured = stats or {}, found or {}, missing or {}, measured or {}
    out = []
    matched = set()
    current = reg.roles[role].model if role in reg.roles else None
    for m in reg.models.values():
        if (
            role not in m.roles
            or m.runtime == "recorded"
            or "~" in m.key
            or role in (m.options or {}).get("eval_roles", ())
        ):
            continue  # eval_roles: roles a model has only as an eval candidate (a baseline), never routed. Recorded outputs stand in evals for a cloud model (its offer's `evals`), they serve nothing
        bk = _backend_of(cat, m)
        b = cat.backends.get(bk)
        if b is None:
            continue
        offer = next(
            (o for o in cat.offers.values() if o.backend == bk and o.model == (m.options or {}).get("model")), None
        )
        if offer:
            matched.add(offer.key)
        lacks = runtimes.missing_for(m, missing)
        why_not = (
            None
            if m.served and not lacks
            else f"runtime {m.runtime} is not served here"
            if not m.served
            else f"runtime {m.runtime} needs {', '.join(lacks)}"
        )
        if why_not is None and b.kind == "local" and card_gb is not None and m.vram_gb > card_gb:
            why_not = f"needs {m.vram_gb:g} GB, the card gives {card_gb:.1f}"
        st = stats.get(m.key) or {}
        ev = list(found.get((role, m.key), []))
        if offer:
            for k in offer.evals:
                ev += found.get((role, k), [])
        o = dict(
            key=m.key,
            name=m.name,
            backend=bk,
            kind=b.kind,
            model=(m.options or {}).get("model") or m.name,
            family=(offer.family if offer else m.key),
            tier=(offer.tier if offer else (cat.local.get(m.key) or {}).get("tier")),
            current=m.key == current,
            registered=True,
            callable=why_not is None,
            why_not=why_not,
            images=True if b.kind == "local" else bool(offer and offer.images),
            audio=True if b.kind == "local" else bool(offer and offer.audio),
            evals=dict(verdict=verdict(ev), found=ev),
            note=(offer.note if offer else (cat.local.get(m.key) or {}).get("note", "")),
            group=_group(offer, cat, m.key),
            capabilities=sorted(_capabilities(offer, cat, m.key)),
            priority=_priority(offer, cat, m.key),
            free=bool(offer and offer.free) or zero_priced(m),
        )
        if m.key in (config or {}):
            o["group"], o["capabilities"] = config[m.key]["size"], sorted(config[m.key]["capabilities"])
            if config[m.key].get("priority") is not None:
                o["priority"] = config[m.key]["priority"]
        price = (m.options or {}).get("price") or (offer.price if offer else None)
        o["cost"] = _cost(cat, b, role, price, offer.quota if offer else None, st, m.vram_gb)
        got = measured.get((role, m.key)) or {}
        if b.kind == "api" and got.get("n") and got.get("usd") is not None:
            o["cost"].update(usd_per_call=float(got["usd"]), usd_equiv=float(got["usd"]), measured=dict(got))
        out.append(o)
    for offer in cat.offers.values():
        if not cat.serves(offer, role) or offer.key in matched:
            continue
        b = cat.backends[offer.backend]
        ev = []
        for k in offer.evals:
            ev += found.get((role, k), [])
        out.append(
            dict(
                key=offer.key,
                name=offer.model,
                backend=offer.backend,
                kind=b.kind,
                model=offer.model,
                family=offer.family,
                tier=offer.tier,
                current=False,
                registered=False,
                callable=False,
                why_not=(
                    f"only recorded for evals: {offer.backend} has no live runtime here yet"
                    if b.kind == "subscription"
                    else f"not registered: no {offer.backend} model for {offer.model} in the registry yet"
                ),
                images=offer.images,
                audio=offer.audio,
                evals=dict(verdict=verdict(ev), found=ev),
                note=offer.note,
                group=offer.group,
                capabilities=sorted(_capabilities(offer, cat, None)),
                priority=offer.priority,
                free=offer.free,
                cost=_cost(cat, b, role, offer.price, offer.quota, {}, 0.0),
            )
        )
    by_family = {}
    for o in out:  # the same model on another backend is as good: its evals count there too (agy's Gemini Flash for the Gemini keys)
        by_family.setdefault(o["family"], []).extend(o["evals"]["found"])
    for o in out:
        if not o["evals"]["found"] and by_family.get(o["family"]):
            o["evals"] = dict(verdict=verdict(by_family[o["family"]]), found=by_family[o["family"]], via="family")
    return out


def _group(offer, cat, key):
    """A model's size group: its offer's tag, or its local entry's."""
    return offer.group if offer else str((cat.local.get(key) or {}).get("group", ""))


def _priority(offer, cat, key):
    """A model's place in its size group: its offer's number, or its local entry's; None when neither gives one."""
    n = offer.priority if offer else (cat.local.get(key) or {}).get("priority")
    return None if n is None else int(n)


def _capabilities(offer, cat, key):
    """What a model takes beyond text. An offer's picture and audio flags and the capabilities its entry names. A local model's come from its
    entry only: the local lanes are not all vision models, so no picture flag is assumed for them (options() still says `images` for a local
    model, as it always has, for the picture roles' own check)."""
    if offer is not None:
        return set(offer.capabilities) | ({"images"} if offer.images else set()) | ({"audio"} if offer.audio else set())
    return set((cat.local.get(key) or {}).get("capabilities") or ())


def model_tags(cat, reg):
    """{registry model key: {"size": its group ("" when none), "capabilities": sorted list, "priority": number or None}} from the catalogue, over every role the model
    serves. The Model config page seeds its table from this (stratamodels.modelconfig)."""
    out = {}
    for m in reg.models.values():
        if "~" in m.key:
            continue
        for role in m.roles:
            for o in options(cat, reg, role):
                if o["key"] == m.key:
                    out[m.key] = {
                        "size": o["group"],
                        "capabilities": list(o["capabilities"]),
                        "priority": o["priority"],
                    }
    return out


def model_groups(cat, reg):
    """{registry model key: its size group}, from the catalogue alone."""
    return {k: t["size"] for k, t in model_tags(cat, reg).items() if t["size"]}


DEFAULT_LATENCY_S = 10.0  # what a model with no calls yet is assumed to take: neither first nor last, so it gets tried
MIN_LATENCY_S = 0.5


PREFILL_PER_OUT = (
    1 / 50
)  # reading a token of input takes about this much of what writing a token of output takes (fitted on the ledger, 2026-12-13: 0.004 to 0.03)


def call_weight(tokens_in, cache_read, cache_write, tokens_out):
    """A call's size in output-token equivalents: the tokens written (a reasoning model's thinking included) and all the input read (uncached, cached and cache writes: the ledger keeps them apart) at
    `PREFILL_PER_OUT` each. A cloud call's seconds are mostly its output tokens (correlation 0.6 to 0.98 per model), so seconds per
    weight, not per call, is a model's speed: one that is given bigger requests is not made to look slower."""
    return int(tokens_out or 0) + (int(tokens_in or 0) + int(cache_read or 0) + int(cache_write or 0)) * PREFILL_PER_OUT


def typical_weight(health):
    """The call size the free order scores every model at: the median, over the models, of each one's median call weight (None: no data)."""
    ws = sorted(v["median_weight"] for v in (health or {}).values() if v.get("median_weight"))
    return ws[len(ws) // 2] if ws else None


def speed_s(h, typical_w=None):
    """Seconds a model takes for a typical call: its seconds per token-equivalent times `typical_w` (so a model given bigger requests is not
    penalised for them); its median seconds when there is no token data."""
    h = h or {}
    if h.get("s_per_kw") and typical_w:
        return h["s_per_kw"] * typical_w / 1000
    return h.get("median_s")


def health_score(h, typical=DEFAULT_LATENCY_S, typical_w=None):
    """Calls it should finish a second: its success rate (a prior of one success and one failure, so a few calls do not decide) over its
    seconds for a call of typical size (`speed_s`; `typical` when it has none yet). Higher is better."""
    h = h or {}
    n, failed = int(h.get("n") or 0), int(h.get("failed") or 0)
    ok_rate = (n - failed + 1) / (n + 2)
    return ok_rate / max(speed_s(h, typical_w) or typical, MIN_LATENCY_S)


BROKEN_CALLS = 3  # a model whose latest this-many calls (inside the recent window) all failed is "broken": tried only after every other


def broken(h):
    """True for a model whose latest calls all failed, with nothing answered since (`recent_streak`, counted from the newest call back to its
    last answer, inside the recent window): its quota or spending cap is used up, its key refused, its endpoint gone. It is tried after every
    other model of the group, which is also how it is probed again once the window has passed without a call."""
    return int((h or {}).get("recent_streak") or 0) >= BROKEN_CALLS


def free_order(key, load, health):
    """Sort key of a model in a free group: working ones first; of those, with room first (False), then the fastest and most reliable; a
    full one after, least loaded first. A model that has just failed every call is last of all (`broken`)."""
    used = (load or {}).get(key, 0.0)
    h = (health or {}).get(key)
    tw = typical_weight(health)
    known = sorted(x for v in (health or {}).values() if (x := speed_s(v, tw)))
    typical = known[len(known) // 2] if known else DEFAULT_LATENCY_S
    full = used >= 1.0
    return (broken(h), full, used if full else 0.0, -health_score(h, typical, tw))


def group_members(
    cat, reg, role, group, needs=(), card_gb=None, missing=None, config=None, turn=0, load=None, health=None
):
    """The served models in size `group` that can serve `role` and take every capability in `needs`, in the order they are tried: free models
    of the group first (so a free model of the tier a job needs is used before any paid one; see `free`), then by
    `priority` (lower first; catalogue.toml, or the Model config page), then, between equal numbers and for a model with none (after every
    numbered one), cheapest first: the backend's `order` (the GPU, then the free but limited ones, codex, the paid keys), then the price of
    a call. A subscription's call costs nothing until its allowance runs out, so it sorts first in its order; a paid API call with no known
    price sorts last. Nothing is read from an allowance here: a model that has run out fails with a capacity error, and the job moves on to
    the next one (groups.is_capacity).
    Models with the same priority number share the work: each run of them is rotated by `turn` (the service counts the group's jobs), so
    jobs take them in turn, then the least loaded goes first (`load`: {model key: open jobs as a share of the model's own limit}, so a
    provider near its rate limit gets fewer), and the others follow as the fallback when one runs out of capacity. Models with no priority
    keep the cost order.
    A free group (`free`, `free-small`...) is for throughput (Jonathan, 2026-12-12): every free hosted model that takes what the job needs is
    equal, whatever its tier or priority number; the order is the models with room first (their open jobs below their own limit, `load`), the
    fastest and most reliable of them leading (`health`: {model key: {n, failed, median_s}} from the ledger's recent calls; `health_score`), then
    the full ones, least loaded first, as the fallback. Speed counts only among models with room."""
    if group not in GROUPS:
        raise ValueError(f"a model group is one of {', '.join(GROUPS)}, not {group!r}")
    free, size = split_group(group)
    need = set(needs)
    picks = []
    for o in options(cat, reg, role, missing=missing, card_gb=card_gb, config=config):
        m = reg.models.get(o["key"])
        if size is not None and o["group"] != size:
            continue
        if free and not o.get("free"):
            continue
        if o["group"] not in SIZES or not o["registered"] or not o["callable"] or m is None or not m.served:
            continue
        if not need <= set(o["capabilities"]):
            continue
        cost = o["cost"]
        price = cost.get("usd_per_call")
        if price is None:
            price = math.inf if o["kind"] == "api" else 0.0
        first = math.inf if o["priority"] is None else o["priority"]
        if free:  # all equal (the order within the run is by room, speed and reliability, below)
            first = 0
        lead = 0 if o.get("free") else 1  # a free model of the group is tried before the others (Jonathan, 2026-12-11)
        picks.append(((lead, first, cost["order"], price, o["key"]), o["key"]))
    picks.sort()
    out, i = [], 0
    while i < len(picks):
        j = i + 1
        numbered = picks[i][0][1] != math.inf
        while numbered and j < len(picks) and picks[j][0][:2] == picks[i][0][:2]:
            j += 1
        run = [k for _, k in picks[i:j]]
        r = turn % len(run)
        run = run[r:] + run[:r]  # round robin between equal priorities
        if free:
            run.sort(key=lambda k: free_order(k, load, health))  # stable: equals keep their turn
        elif load:
            run.sort(
                key=lambda k: load.get(k, 0.0)
            )  # stable: equally loaded models keep their turn; the rest of the run is the fallback
        out += run
        i = j
    return out


def _cost(cat, b, role, price, quota, st, vram_gb):
    c = dict(order=b.order, use=b.use, vram_gb=vram_gb if b.kind == "local" else 0.0)
    if b.kind == "local":
        run_s = st.get("mean_run_s")
        c.update(lane="gpu" if b.key == "local-gpu" else "cpu", run_s=run_s, jobs=st.get("jobs", 0))
        if run_s is not None and b.watts and b.usd_per_kwh:
            c["usd_equiv"] = run_s * b.watts / 1000 / 3600 * b.usd_per_kwh
        return c
    c["lane"] = "cpu"  # a cloud call holds no VRAM (scheduler: vram_gb 0, the CPU lane)
    if quota:
        c.update(bucket=quota.get("bucket"), per_call=quota.get("per_call"), window=quota.get("window", "week"))
        if b.plan_usd_month and quota.get("per_call"):
            weeks = 4.35 if c["window"] == "week" else 30.4 * 24 / 5  # windows a month
            c["usd_equiv"] = b.plan_usd_month * float(quota["per_call"]) / weeks
    if b.kind == "api":
        tokens = cat.tokens(role)
        usd = _usd(price, tokens)
        c.update(tokens=tokens, usd_per_call=usd, price=price)
        if usd is not None:
            c["usd_equiv"] = usd
    return c


# ---- ranking ------------------------------------------------------------------------------------------------------------------------------
def route(cat, opts, role, goal="cheapest", private=False, min_tier=None, allowances=None):
    """Rank `opts` (options()) for a job: each gets `eligible` and `reasons`; the answer names the pick and why. Read allowances only for
    options that are otherwise eligible (each reading may run a CLI)."""
    if goal not in GOALS:
        raise ValueError(f"goal is one of {', '.join(GOALS)}, not {goal!r}")
    cur = next((o for o in opts if o["current"]), None)
    floor = min_tier if min_tier is not None else (cur or {}).get("tier")
    for o in opts:
        b = cat.backends[o["backend"]]
        r = []
        if not o["callable"]:
            r.append(o["why_not"])
        if private and b.leaves:
            r.append("private: the inputs would leave this machine")
        if role in IMAGES and not o["images"]:
            r.append("takes no pictures")
        if role in AUDIO and not o["audio"]:
            r.append("takes no audio")
        if o["evals"]["verdict"] == "worse":
            r.append(
                "worse than the baseline in "
                + ", ".join(e["experiment"] for e in o["evals"]["found"] if e["verdict"] == "worse")
            )
        if (
            (
                min_tier is not None or not o["current"]
            )  # the current model sets the default floor; an asked one holds it too
            and floor is not None
            and o["tier"] is not None
            and o["tier"] < floor
            and o["evals"]["verdict"] != "better"
        ):
            r.append(f"tier {o['tier']} under {floor} ({'asked' if min_tier is not None else 'the current model'})")
        o["reasons"] = r
        o["allowance"] = None
    for o in opts:
        if o["reasons"] or o["kind"] == "local" or allowances is None:
            continue
        b = cat.backends[o["backend"]]
        a = allowances.left(o["backend"], o["model"])
        o["allowance"] = a
        if a.get("left") is not None and a["left"] <= b.min_left:
            o["reasons"].append(f"{a['left']:.0%} of its allowance left, at or under the {b.min_left:.0%} reserve")
        per = o["cost"].get("per_call")
        if a.get("left") is not None and per and a["left"] - per < b.min_left and not o["reasons"]:
            o["reasons"].append(f"a call ({per:.1%}) would take it under the {b.min_left:.0%} reserve")
        usd = o["cost"].get("usd_per_call")
        if a.get("unit") == "usd" and a.get("amount_left") is not None and usd and float(a["amount_left"]) < usd:
            o["reasons"].append(f"${float(a['amount_left']):.2f} left, a call costs ~${usd:.4f}")
    for o in opts:  # a fallback backend only when its primary has nothing of the same family left
        b = cat.backends[o["backend"]]
        if (
            b.fallback_for
            and not o["reasons"]
            and any(p["backend"] == b.fallback_for and p["family"] == o["family"] and not p["reasons"] for p in opts)
        ):
            o["reasons"].append(f"a fallback: {b.fallback_for} has {o['family']}")
    for o in opts:
        o["eligible"] = not o["reasons"]

    def spend(o):
        c = o["cost"]
        amount = (
            c.get("run_s")
            if o["kind"] == "local"
            else c.get("per_call")
            if c.get("per_call") is not None
            else c.get("usd_per_call")
        )
        known = o["allowance"] is None or o["allowance"].get("left") is not None or o["kind"] == "local"
        return (
            c["order"],
            0 if known else 1,  # an allowance nobody could read comes after one that was read
            math.inf if amount is None else amount,
        )

    def strength(o):
        return (-EVAL_RANK.get(o["evals"]["verdict"] or "same", 0), -(o["tier"] or 0))

    def order(ok):
        if goal == "best":
            return lambda o: (
                0 if ok(o) else 1,
                *strength(o),
                0 if o["current"] else 1,
                o["cost"]["order"],
                1 if cat.backends[o["backend"]].fallback_for else 0,
                *spend(o)[1:],
                o["key"],
            )
        # cheapest: the first backend in the order; on it, an eval winner, then the role's own model (an eval chose it), then the least spent
        return (
            lambda o: (
                0 if ok(o) else 1,
                o["cost"]["order"],
                1 if cat.backends[o["backend"]].fallback_for else 0,  # agy before a Gemini key, for the same quality
                -EVAL_RANK.get(o["evals"]["verdict"] or "same", 0),
                0 if o["current"] else 1,
                *spend(o)[1:],
                -(o["tier"] or 0),
                o["key"],
            )
        )

    ranked = sorted(opts, key=order(lambda o: o["eligible"]))

    # What it would pick if every backend could be called here: the case for building the next runtime
    def only_uncallable(o):
        return o["eligible"] or (not o["callable"] and o["reasons"] == [o["why_not"]])

    ideal = next((o for o in sorted(opts, key=order(only_uncallable)) if only_uncallable(o)), None)
    pick = next((o for o in ranked if o["eligible"]), None)
    if pick is None:
        why = "nothing can serve it: " + "; ".join(f"{o['key']}: {', '.join(o['reasons'])}" for o in ranked[:5])
    else:
        b = cat.backends[pick["backend"]]
        bits = [f"{b.name}"]
        if pick["evals"]["verdict"]:
            bits.append(f"eval: {pick['evals']['verdict']}")
        if pick["tier"] is not None:
            bits.append(f"tier {pick['tier']}")
        bits.append(f"use {b.use}" if b.use else b.kind)
        why = f"{pick['key']} ({', '.join(bits)})"
    would = ideal["key"] if ideal is not None and ideal is not pick else None
    return dict(
        role=role,
        goal=goal,
        private=private,
        min_tier=floor,
        pick=pick["key"] if pick else None,
        why=why,
        would_pick=would,
        would_why=f"{would}: {ideal['why_not']}" if would and ideal is not None else None,
        options=ranked,
    )


def plan(cat, reg, role, store=None, engine=None, allowances=None, missing=None, card_gb=None, **policy):
    """route() for `role` with what the service knows: its job history (GPU seconds) and eval summaries."""
    if (
        role not in reg.roles
        and not any(role in m.roles for m in reg.models.values())
        and not any(cat.serves(o, role) for o in cat.offers.values())
    ):
        raise ValueError(f"no role {role!r}")
    stats = store.model_stats() if store is not None else {}
    found = evidence(engine) if engine is not None else {}
    measured = per_task() if engine is not None else {}
    return route(
        cat, options(cat, reg, role, stats, found, missing, card_gb, measured), role, allowances=allowances, **policy
    )


def per_task():
    """What API jobs really cost per role and model (stratamodels.spend.per_task), or nothing before the spend tracking is deployed."""
    try:
        from stratamodels import spend
    except ImportError:
        return {}
    try:
        return spend.per_task()
    except Exception:  # a ledger that cannot be read leaves the estimates in place
        return {}
