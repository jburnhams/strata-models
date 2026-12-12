"""OpenRouter's Decisions API (runtime `openrouter-decide`, role `decide`): about fifty decision models of a dozen makers (Cloudflare Clef, Perplexity
Decider, Microsoft Decision, TypeSafe Jev, OpenAI Luna, Liquid, Baseten, Upstage, ...) behind one key and one request, POST /api/alpha/decisions, listed by
`GET /api/v1/models?output_modalities=decisions`. The System One dialect again (state, questions of type noul, choice, score; answers with probabilities), so the
wire is the one of runtimes/liquiddecide.py; this module differs in the URL, the picture parts and what a call costs. Same universal request and answer as
runtimes/decide.py. Key OPENROUTER_API_KEY (keys.py), budget `openrouter_budget_usd` (spend.py); only input tokens are billed, and the reply says what a call cost.

options (models.toml):
  model     the OpenRouter id (perplexity/pplx-decider-v1.2, cloudflare/clef-2, ...)
  price     USD per million input tokens (spend.py): `input`; output is always 0 (a `:free` model: 0)
  limits    rate limits, as for subq-api (runtimes/cloud.py)
  images    whether the model takes pictures (default true; the text-only ones set false)
  base_url  another endpoint (default https://openrouter.ai/api/alpha)
A `:free` model's vendor may keep and train on what it is sent; Jonathan allowed that for everything (2026-12-12). Docs: openrouter.ai/docs/guides/features/decisions (read 2026-12-12)."""

import base64
import json
import subprocess
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, decide, subqdecide

PROVIDER = "openrouter"
RUNTIME = "openrouter-decide"
BASE = "https://openrouter.ai/api/alpha"
PARAMS = {"state", "questions", "images", "image"}
MAX_QUESTIONS, MAX_IMAGES, MAX_AUDIO, MAX_BODY = 64, 4, 8, int(4.4 * 1024 * 1024)
IMAGE_MIME = {"image/png", "image/jpeg", "image/webp"}
AUDIO = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg"}
PATCHES = 6000  # of 32 px: Liquid takes 10,000 across all a request's pictures; a larger one failed with a 500 after 22 s (2026-12-11)
IMAGE_TOKENS = 1600  # a 1024 px picture is 1,536 tokens: patches of 32 px, 1.5 tokens each
TRIES = 3
CAPS = dict(image=True, audio=False, video=False, document=False)


def caps(handle):
    return dict(CAPS, image=bool(handle.get("images", True)))


def waits(options):
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no OpenRouter model id (options.model)")
    if not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: its spend could not be counted")
    try:
        keys.get(PROVIDER)
    except keys.MissingKey as e:
        raise RunError(str(e))
    return dict(
        key=model.key,
        model=o["model"],
        price=o["price"],
        limits=cloud.limits_of(o),
        gate=cloud.gate_key(RUNTIME, o["model"]),
        images=o.get("images", True),
        url=(o.get("base_url") or BASE).rstrip("/") + "/decisions",
    )


MIN_SIDE = 64  # a strip thinner than this is padded with white (Jev answered "Invalid image dimensions" to 11 of 150 book pictures)
MAX_SIDE = 1024  # vendors differ in the picture sizes they take (one answered "Invalid image dimensions" to a 1,400 px plate): a picture goes at most this long a side


def fit(path):
    """(mime, base64) of a picture, scaled down with ffmpeg to at most MAX_SIDE a side (never up), as JPEG; the file as it is when ffmpeg cannot."""
    try:
        out = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                path,
                "-vf",
                f"scale='min({MAX_SIDE},iw)':'min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,"
                f"pad='max(iw,{MIN_SIDE})':'max(ih,{MIN_SIDE})':(ow-iw)/2:(oh-ih)/2:white",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "3",
                "-",
            ],
            capture_output=True,
            timeout=60,
        ).stdout
        if out:
            return "image/jpeg", base64.b64encode(out).decode()
    except (OSError, subprocess.SubprocessError):
        pass
    return cloud.encode(path)


def body(handle, params):
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(PARAMS))})")
    state, qs, imgs = subqdecide.check(params)
    if len(qs) > MAX_QUESTIONS or len(imgs) > MAX_IMAGES:
        raise RunError(f"OpenRouter decisions take at most {MAX_QUESTIONS} questions and {MAX_IMAGES} pictures a call")
    questions = {}
    for name, q in qs.items():
        out = dict(type=q["type"], instructions=q["instructions"])
        if q["type"] != "noul":
            out["criteria"] = q["criteria"]
        questions[name] = out
    parts = [state]
    for path in imgs:
        mime, b64 = fit(path)
        if mime not in IMAGE_MIME:
            raise RunError(f"{path}: pictures go as png, jpeg or webp, not {mime}")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    b = dict(model=handle["model"], state=parts if imgs else state, questions=questions)
    if len(json.dumps(b)) > MAX_BODY:
        raise RunError("a request body must stay under 4.4 MB: send smaller pictures")
    return b


def input_bound(b):
    st = b["state"]
    pics = [p for p in st if isinstance(p, dict)] if isinstance(st, list) else []
    text = json.dumps(
        dict(b, state=[p for p in st if not isinstance(p, dict)] if isinstance(st, list) else st), ensure_ascii=False
    )
    return len(text.encode()) + len(pics) * IMAGE_TOKENS


def run(handle, params, post=None, sleep=time.sleep):
    """The universal decide request (runtimes/decide.py) answered by a decision model on OpenRouter."""
    return decide.serve(lambda p: native_run(handle, p, post, sleep), params, caps(handle), handle["key"], PROVIDER)


def native_run(handle, params, post=None, sleep=time.sleep):
    b = body(handle, params)
    post = post or cloud.post
    st = b["state"]
    log = dict(
        state=[p for p in st if not isinstance(p, dict)] if isinstance(st, list) else st,
        questions=b["questions"],
        images=len([p for p in st if isinstance(p, dict)]) if isinstance(st, list) else 0,
    )
    now = spend.clock()
    ticket = spend.reserve(PROVIDER, spend.worst(handle["price"], input_bound(b), 0, now=now), now=now)
    t0 = time.perf_counter()
    try:
        r = _call(handle, b, post, sleep, ticket, log, t0, now)
    finally:
        spend.release(ticket)
    return r


def _call(handle, b, post, sleep, ticket, log, t0, now):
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

    r = {}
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
            if e.status == 429 and attempt + 1 < TRIES:
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"OpenRouter Decisions API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    answers = r.get("answers")
    if not isinstance(answers, dict):
        failed(f"no answers in the reply: {str(r)[:200]}")
        raise RunError("OpenRouter Decisions API answered without `answers`")
    tokens_in = int((r.get("usage") or {}).get("input_tokens") or 0)
    usd = spend.cost(handle["price"], tokens_in=tokens_in, now=now)
    charged = (r.get("usage") or {}).get("cost")
    if isinstance(charged, (int, float)) and not isinstance(charged, bool):
        usd = float(charged)  # what OpenRouter says it charged
    list_usd = spend.list_cost(handle["price"], tokens_in=tokens_in, now=now)
    answers = decide.canonical(answers, b["questions"])
    spend.record(
        ticket,
        r.get("model") or handle["model"],
        usd,
        list_cost_usd=list_usd,
        ok=True,
        seconds=seconds,
        model_key=handle["key"],
        request=log,
        response=json.dumps(answers),
        tokens_in=tokens_in,
        tokens_out=0,
    )
    return dict(
        answers=answers,
        json=answers,
        tokens_in=tokens_in,
        tokens_out=0,
        cost_usd=round(usd, 6),
        list_cost_usd=round(list_usd, 6),
        seconds=seconds,
        model=handle["key"],
        resolved_model=r.get("model") or handle["model"],
        provider=PROVIDER,
    )


def unload(handle):
    handle.clear()
