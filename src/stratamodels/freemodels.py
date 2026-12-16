"""What the free hosted models are right now, and which of them we have registered: `strata-models free-models`.

Each provider lists its models over its own API (OpenRouter: price zero; OpenCode: the CLI's `opencode models`, ids ending `-free` or `-contributor`;
NVIDIA NIM: the whole list, NIM has no free flag, so every chat-looking model is a candidate; Google AI Studio's free key: every generateContent
model). The list is compared with the registry's `options.model` for that provider: `new` = listed, not registered; `gone` = registered, no longer
listed (a call to it fails over to the next model). `--probe` sends one tiny call to each new Gemini model, since the free key lists models it will
not serve (a 404 "no longer available to new users" or a 429 with no free quota)."""

import json
import subprocess
import urllib.error
import urllib.request

from stratamodels import keys

SKIP = (
    "embed",
    "retriev",
    "guard",
    "safety",
    "clip",
    "detector",
    "riva",
    "tts",
    "veo",
    "imagen",
    "lyria",
    "image",
    "live",
    "bidi",
    "transcribe",
    "gliner",
)


def _get(url, key=None, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def openrouter():
    d = _get("https://openrouter.ai/api/v1/models", keys.get("openrouter"))["data"]
    return sorted(
        m["id"]
        for m in d
        if str(m["pricing"].get("prompt")) == "0"
        and str(m["pricing"].get("completion")) == "0"
        and not m["id"].startswith(("~", "openrouter/"))
    )


def nim():
    d = _get("https://integrate.api.nvidia.com/v1/models", keys.get("nim"))["data"]
    return sorted(m["id"] for m in d if not any(s in m["id"] for s in SKIP))


def opencode():
    out = subprocess.run(["opencode", "models"], capture_output=True, text=True, timeout=60, check=False).stdout
    return sorted(
        {
            l.split("/", 1)[1]
            for l in out.split()
            if l.startswith(("opencode/", "opencode-go/")) and l.endswith(("-free", "-contributor"))
        }
    )


def gemini_free():
    d = _get(f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=200&key={keys.get('gemini-free')}")[
        "models"
    ]
    return sorted(
        m["name"].split("/", 1)[1]
        for m in d
        if {"generateContent", "createDecision"} & set(m.get("supportedGenerationMethods", []))
        and not any(s in m["name"] for s in SKIP)
    )


def probe_gemini(model):
    """One tiny call on the free key: "ok", or the HTTP status and the start of the message."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={keys.get('gemini-free')}"
    )
    body = json.dumps(
        {"contents": [{"parts": [{"text": "Say ok"}]}], "generationConfig": {"maxOutputTokens": 50}}
    ).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=60)
        return "ok"
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code} {json.loads(e.read() or b'{}').get('error', {}).get('message', '')[:80]}"


LISTERS = {"openrouter": openrouter, "opencode": opencode, "nvidia-nim": nim, "gemini-free": gemini_free}


def registered(reg, cat):
    """{backend: {vendor model ids}} of what the registry already serves (OpenCode ids without their `opencode/` prefix)."""
    from stratamodels import routing

    out = {}
    for m in reg.models.values():
        mid = (m.options or {}).get("model")
        if not mid:
            continue
        b = routing._backend_of(cat, m)
        out.setdefault(
            {"openrouter-api": "openrouter", "opencode-api": "opencode", "opencode-cli": "opencode"}.get(b, b), set()
        ).add(mid.split("/", 1)[1] if b.startswith("opencode") and mid.startswith("opencode") else mid)
    for o in cat.offers.values():
        out.setdefault({"openrouter-api": "openrouter"}.get(o.backend, o.backend), set()).add(
            o.model.split("/", 1)[1] if o.backend == "opencode" and "/" in o.model else o.model
        )
    out["gemini-free"] = out.get("gemini-free", set()) | out.get(
        "gemini-api", set()
    )  # a paid-key model is registered, if not for the free key
    out["opencode"] = {
        m for m in out.get("opencode", set()) if m.endswith(("-free", "-contributor"))
    }  # a Go plan model is not a free one
    return out


def compare(listed, have):
    """(new, gone) of one provider: listed but not registered, registered but no longer listed."""
    return sorted(set(listed) - have), sorted(have - set(listed))


def report(reg, cat, providers=None, probe=False, listers=None):
    """The lines of the report, one block per provider; a provider whose list cannot be read says why."""
    have = registered(reg, cat)
    lines = []
    for p, fn in (listers or LISTERS).items():
        if providers and p not in providers:
            continue
        try:
            listed = fn()
        except Exception as e:
            lines.append(f"{p}: cannot list ({type(e).__name__}: {e})")
            continue
        new, gone = compare(listed, have.get(p, set()))
        lines.append(f"{p}: {len(listed)} listed, {len(have.get(p, set()) & set(listed))} registered")
        for m in new:
            lines.append(f"  new   {m}" + (f"  [{probe_gemini(m)}]" if probe and p == "gemini-free" else ""))
        lines += [f"  gone  {m}" for m in gone]
    return lines
