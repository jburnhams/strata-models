"""Model groups: a job asks for `small`, `medium` or `large` instead of a model, and the service runs it on the group's cheapest model that
takes what the job needs, then the rest of the group in order when a model runs out of capacity.

Jonathan, 2026-12-07: the groups are tagged by power, with Haiku, Sonnet and Opus as the guide (small = Haiku class, medium = Sonnet class,
large = Opus class; local models by comparable quality). The tags are data in catalogue.toml (`group`, `capabilities`), read by
routing.group_members; this module holds the rules that do not change with the catalogue: what a request needs, and which failures are
worth another model. Only capacity and availability failures move on (a rate limit, a quota, a budget, an overloaded server, a model that
is not served). A bad request (a 4xx validation error, malformed input, an auth failure) fails the job, because another model would fail
the same way and hide the mistake."""

import re
from contextvars import ContextVar

from stratamodels import routing, spend

# The allowLarge reason of the job a runtime is running for. A runtime that delegates a call to a large model (vectorise's Opus step)
# sends it on with the child job: the parent's reason covers its own delegated work, and the service still checks it.
LARGE_REASON: ContextVar[str | None] = ContextVar("large_reason", default=None)

SIZES = routing.SIZES
GROUPS = routing.GROUPS  # small, medium, large, free, free-small, free-medium, free-large
CAPACITY = re.compile(
    r"rate.?limit|usage limit|quota|resource[_ ]exhausted|too many requests|overloaded|out of capacity|budget"
    r"|try again (?:later|in)|try again after the reset|0% left|(?<!\d)(?:429|503|529)(?!\d)",
    re.IGNORECASE,
)
# Checked first: a message that names a 4xx other than 429 is the request's fault, whatever else it says ("quota" in a 400 body).
# Every 4xx but 429 (a rate limit), where the runtimes put a status: "HTTP 400", "Claude API 402: ...", "503:"; a number in a model
# name ("llama-405b") is not a status.
BAD_REQUEST = re.compile(
    r"(?:HTTP|API|status|error|code)\s*:?\s*4(?!29)\d{2}(?!\d)|(?<![\w-])4(?!29)\d{2}:|invalid|malformed|validation",
    re.IGNORECASE,
)
UNAVAILABLE = re.compile(
    r"no key|missing key|no \S*key\b|no longer served|not served", re.IGNORECASE
)  # keys.get: "no ANTHROPIC_API_KEY: set it ..."


def split_preference(model, registered=()):
    """(group, preferred model key) of a request's model: `"free:muse-ember-1.1-api"` is the `free` group with that model tried first if it is
    still in the group. The shared client sends only a model name, so the preference rides in it. Anything else (a group, a registered
    model, a name with a colon that is not a group followed by a key) comes back as it is, with no preference."""
    if not isinstance(model, str) or ":" not in model or model in registered:
        return model, None
    group, _, key = model.partition(":")
    if group in routing.GROUPS and key:
        return group, key
    return model, None


def prefer(keys, key):
    """`keys` (a group's models in the order they are tried) with `key` moved to the front when it is one of them: a model the group no
    longer has (or one that cannot take this job) is simply not preferred."""
    if key in keys:
        return [key] + [k for k in keys if k != key]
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
    if BAD_REQUEST.search(msg):
        return False
    return bool(CAPACITY.search(msg) or UNAVAILABLE.search(msg))
