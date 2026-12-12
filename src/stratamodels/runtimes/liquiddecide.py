"""Liquid AI decision models (runtime `liquid-decide`, role `decide`): d1.2, d1.2-ultra, d1.3, d1.3-ultra on api.liquid.ai (POST /decisions/v1/systemone), the
System One dialect like SubQ Snap's, plus audio. Same universal request and answer as runtimes/decide.py; this module is only the wire.
Key LIQUID_API_KEY (keys.py), budget `liquid_budget_usd` (spend.py); only input tokens are billed.

options (models.toml):
  model     the hosted id (d1.3-ultra, d1.3, d1.2-ultra, d1.2)
  price     USD per million input tokens (spend.py): `input`; output is always 0
  limits    rate limits, as for subq-api (runtimes/cloud.py)
  base_url  another endpoint (default https://api.liquid.ai/decisions)
Takes pictures (JPEG, PNG, WebP: up to 8, 4.5 MB request body) and audio (WAV, MP3, FLAC, OGG: up to 8 clips, 300 s); up to 128 questions a call, 65,536
input tokens a question. Its extended answers (text, number, date, spans, box, boxes, time, multiple labels, ranking) are not mapped here: they are separate
roles. Docs: docs.liquid.ai/lfm/models/d1 (read 2026-12-11)."""

import base64
import json
import os
import subprocess
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, decide, subqdecide

PROVIDER = "liquid"
RUNTIME = "liquid-decide"
BASE = "https://api.liquid.ai/decisions"
PARAMS = {"state", "questions", "images", "image", "audios"}
MAX_QUESTIONS, MAX_IMAGES, MAX_AUDIO, MAX_BODY = 128, 8, 8, int(4.4 * 1024 * 1024)
IMAGE_MIME = {"image/png", "image/jpeg", "image/webp"}
AUDIO = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg"}
PATCHES = 6000  # of 32 px: Liquid takes 10,000 across all a request's pictures; a larger one failed with a 500 after 22 s (2026-12-11)
IMAGE_TOKENS = int(
    PATCHES * 1.5
)  # a picture is patches of 32 px at 1.5 tokens each: the reservation takes the most one can be
TRIES = 3
CAPS = dict(image=True, audio=True, video=False, document=False)


def waits(options):
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Liquid model id (options.model)")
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
        url=(o.get("base_url") or BASE).rstrip("/") + "/v1/systemone",
    )


def fit(path, patches=PATCHES):
    """(mime, base64) of a picture, scaled down with ffmpeg to at most PATCHES patches of 32 px when it is larger (a book plate is often 4000 px)."""
    try:
        w, h = (
            int(x)
            for x in subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0:s=x",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            .stdout.strip()
            .split("x")
        )
        if -(-w // 32) * -(-h // 32) > patches:
            k = (patches * 1024 / (w * h)) ** 0.5 * 0.97  # the ceil per side adds a row and a column of patches
            out = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-vf",
                    f"scale=trunc(iw*{k:.4f}/2)*2:trunc(ih*{k:.4f}/2)*2",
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
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return cloud.encode(path)


def body(handle, params):
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(PARAMS))})")
    state, qs, imgs = subqdecide.check({k: v for k, v in params.items() if k != "audios"})
    if len(qs) > MAX_QUESTIONS or len(imgs) > MAX_IMAGES:
        raise RunError(f"Liquid takes at most {MAX_QUESTIONS} questions and {MAX_IMAGES} pictures a call")
    questions = {}
    for name, q in qs.items():
        out = dict(type=q["type"], instructions=q["instructions"])
        if q["type"] != "noul":
            out["criteria"] = q["criteria"]
        questions[name] = out
    b = dict(model=handle["model"], state=state, questions=questions)
    pics = []
    for path in imgs:
        mime, b64 = fit(path, min(PATCHES, 9000 // len(imgs)))  # Liquid takes 10,000 patches across a request
        if mime not in IMAGE_MIME:
            raise RunError(f"{path}: Liquid takes png, jpeg or webp pictures, not {mime}")
        pics.append(f"data:{mime};base64,{b64}")
    if pics:
        b["images"] = pics
    clips = []
    for path in params.get("audios") or []:
        mime = AUDIO.get(os.path.splitext(str(path))[1].lower())
        if mime is None or not os.path.isfile(path) or len(params["audios"]) > MAX_AUDIO:
            raise RunError(f"{path}: Liquid hears up to {MAX_AUDIO} WAV, MP3, FLAC or OGG clips")
        clips.append(f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode())
    if clips:
        b["audio"] = clips
    if len(json.dumps(b)) > MAX_BODY:
        raise RunError("Liquid takes a request body under 4.5 MB: send smaller pictures")
    return b


def input_bound(b):
    text = json.dumps({k: v for k, v in b.items() if k not in ("images", "audio")}, ensure_ascii=False)
    return len(text.encode()) + len(b.get("images") or []) * IMAGE_TOKENS + sum(3000 for _ in b.get("audio") or [])


def run(handle, params, post=None, sleep=time.sleep):
    """The universal decide request (runtimes/decide.py) answered by a Liquid decision model."""
    return decide.serve(lambda p: native_run(handle, p, post, sleep), params, CAPS, handle["key"], PROVIDER)


def native_run(handle, params, post=None, sleep=time.sleep):
    b = body(handle, params)
    post = post or cloud.post
    log = dict(
        state=b["state"], questions=b["questions"], images=len(b.get("images") or []), audio=len(b.get("audio") or [])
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
            if e.status == 429 and attempt + 1 < cloud.tries(TRIES):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            failed(e)
            raise RunError(f"Liquid Decisions API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    answers = r.get("answers")
    if not isinstance(answers, dict):
        failed(f"no answers in the reply: {str(r)[:200]}")
        raise RunError("Liquid Decisions API answered without `answers`")
    tokens_in = int((r.get("usage") or {}).get("input_tokens") or 0)
    usd = spend.cost(handle["price"], tokens_in=tokens_in, now=now)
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
