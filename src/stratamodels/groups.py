"""Model groups: a job asks for `small`, `medium` or `large` instead of a model, and the service runs it on the group's cheapest model that
takes what the job needs, then the rest of the group in order when a model runs out of capacity.

Jonathan, 2026-12-07: the groups are tagged by power, with Haiku, Sonnet and Opus as the guide (small = Haiku class, medium = Sonnet class,
large = Opus class; local models by comparable quality). The tags are data in catalogue.toml (`group`, `capabilities`), read by
routing.group_members; this module holds the rules that do not change with the catalogue: what a request needs, and which failures are
worth another model. Every failure moves on: a capacity failure (a rate limit, a quota, a budget, an overloaded or failing server, a model
that is not served) never ends a job, and a request failure (a 4xx, a validation error, anything unclassified) moves on too, because it can be
one model's alone. A job fails when three different models refused it for a reason of the request (REQUEST_FAULTS: then the request is bad, and
the next model would only hide the mistake), or when the group has no model left."""

import re
from contextvars import ContextVar

from stratamodels import routing, spend

# The allowLarge reason of the job a runtime is running for. A runtime that delegates a call to a large model (vectorise's Opus step)
# sends it on with the child job: the parent's reason covers its own delegated work, and the service still checks it.
LARGE_REASON: ContextVar[str | None] = ContextVar("large_reason", default=None)

SIZES = routing.SIZES
GROUPS = routing.GROUPS  # small, small-fast, medium, large, free, free-small, free-small-fast, free-medium, free-large
CAPACITY = re.compile(
    r"rate.?limit|usage limit|quota|resource[_ ]exhausted|too many requests|overloaded|out of capacity|budget"
    r"|try again (?:later|in)|try again after the reset|0% left|(?<!\d)(?:429|503|529)(?!\d)"
    # A provider that lost its backend or timed out (Meta's 500/504 `backend_connection_lost`): the server's fault, not the request's.
    r"|backend_connection_lost|(?<!\d)(?:500|502|504)(?!\d)",
    re.IGNORECASE,
)
# Checked first: a message that names a 4xx other than 429 is the request's fault, whatever else it says ("quota" in a 400 body).
# Every 4xx but 429 (a rate limit), where the runtimes put a status: "HTTP 400", "Claude API 402: ...", "503:"; a number in a model
# name ("llama-405b") is not a status.
BAD_REQUEST = re.compile(
    r"(?:HTTP|API|status|error|code)\s*:?\s*4(?!29)\d{2}(?!\d)|(?<![\w-])4(?!29)\d{2}:|invalid|malformed|validation",
    re.IGNORECASE,
)
# A model that cannot be used at all, whatever the request: retired (NIM 410 Gone), unknown to the provider or refused by the account's data
# policy (OpenRouter 404 "No endpoints found"), or a key that is refused (401). Matched as a status (as BAD_REQUEST is), not as any number in the
# text. A 403 is not here: providers refuse a request that way too (a content or parameter policy), so it counts towards REQUEST_FAULTS.
GONE = re.compile(
    r"(?:HTTP|API|NIM|status|code)\s*:?\s*(?:401|404|410)(?!\d)|(?<![\w-])(?:401|404|410):|no endpoints found",
    re.IGNORECASE,
)
UNAVAILABLE = re.compile(
    r"no key|missing key|no \S*key\b|no longer served|not served", re.IGNORECASE
)  # keys.get: "no ANTHROPIC_API_KEY: set it ..."


def split_preference(model, registered=()):
    """(group, preference) of a request's model. `"free:muse-ember-1.1-api"` is the `free` group with that model tried first if it is still in
    the group; `"small:-a,b"` is the `small` group with `a` and `b` tried last (a caller that wants another model than the ones it has used).
    The shared client sends only a model name, so the preference rides in it, and `order` reads it. Anything else (a group, a registered
    model, a name with a colon that is not a group followed by a key) comes back as it is, with no preference."""
    if not isinstance(model, str) or ":" not in model or model in registered:
        return model, None
    group, _, key = model.partition(":")
    if group in routing.GROUPS and key.strip(f"{AVOID}, "):
        return group, key
    return model, None


AVOID = "-"  # before the keys of a preference: these last, not first (no registered model's key starts with it)


def avoided(preference):
    """Whether a preference names the models to try last (`-a,b`) rather than the one to try first."""
    return bool(preference) and preference.startswith(AVOID)


def order(keys, preference):
    """`keys` (a group's models in the order they are tried) as a request's preference asks: its key moved to the front, or with `-` its
    comma-separated keys moved to the end, in the order the request names them (a repeated name keeps its first place). Only a preference: a key the group no longer has (or one
    that cannot take this job) changes nothing, and a group with no other model still runs on the avoided one."""
    if avoided(preference):
        named = [k.strip() for k in preference[len(AVOID) :].split(",")]
        last = [k for k in dict.fromkeys(named) if k in keys]
        return [k for k in keys if k not in last] + last
    if preference in keys:
        return [preference] + [k for k in keys if k != preference]
    return list(keys)


def needs(role, params=None):
    """The capabilities a job needs from its model: pictures and audio for the roles that take them, tools when the job sends any."""
    caps = set()
    if role in routing.IMAGES:
        caps.add("images")
    if role in routing.AUDIO:
        caps.add("audio")
    if (params or {}).get("tools"):
        caps.add("tools")
    messages = (params or {}).get("messages")
    for m in (
        messages if isinstance(messages, list) else []
    ):  # a chat picture or clip needs a model that takes it, whatever the role
        content = m.get("content") if isinstance(m, dict) else None
        for part in content if isinstance(content, list) else []:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url":
                caps.add("images")
            elif kind == "input_audio":
                caps.add("audio")
    return caps


def is_capacity(exc):
    """True when `exc` means this model cannot take the job now, so the group's next model may. A budget refusal (spend.OverBudget) is one."""
    if isinstance(exc, spend.OverBudget):
        return True
    from stratamodels.runtimes import sse

    if isinstance(
        exc, sse.Stalled
    ):  # a call that went quiet with nothing usable: the model is not answering, so the next may
        return True
    msg = str(exc)
    if GONE.search(msg):
        return True
    if BAD_REQUEST.search(msg):
        return False
    return bool(CAPACITY.search(msg) or UNAVAILABLE.search(msg))


# How many different models of a group may refuse a job for a reason that is not about capacity (a 400, a validation error, anything
# unclassified) before the job is taken to be bad itself: one model's 400 can be that model's (a missing thought signature, a context
# limit, a tool schema it cannot take) and the next may answer, but the same refusal from this many different models is the request's.
REQUEST_FAULTS = 3


def fault(exc):
    """What kind of failure `exc` is for a group's job: "capacity" (no room, a stall, no key, a budget refusal, or the server's own 5xx:
    the model cannot take it now, whatever the request) or "request" (a 4xx, a validation error or anything else: this model refused it,
    and it may be this model alone)."""
    return "capacity" if is_capacity(exc) else "request"


def next_model(exc, tried):
    """True when a group's job that failed with `exc` goes on to the group's next model: every failure does, except the one that makes
    REQUEST_FAULTS different models of the group refusing it for a reason of the request (`tried`: the group's earlier failures, each
    {"model", "error", "fault"}). Then the request is bad, not the models, and it fails with the last error."""
    if fault(exc) == "capacity":
        return True
    refused = {t.get("model") for t in tried if t.get("fault", "request") == "request"}
    return len(refused) + 1 < REQUEST_FAULTS
