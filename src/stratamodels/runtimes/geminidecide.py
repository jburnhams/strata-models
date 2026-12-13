"""Gemini Decision 1 (runtime `gemini-decide`, role `decide`): Google's Decisions API (POST generativelanguage.googleapis.com/v1beta/decisions).
Like `subq-decide` it writes no text: typed questions about a state come back as probabilities. The same params and the same answer shape as
runtimes/subqdecide.py, so a caller (or an eval) swaps one decide model for the other.

options (models.toml):
  model   the decision model id (gemini-decision-1)
  keys    which keys to try, in order: "gemini-free" (the default, alone; Google may use free-tier content to improve its products: give
          private pictures a model with keys = ["gemini"]) or "gemini" (the paid key, counted against gemini_budget_usd)
  price   USD per million input tokens on the paid key (spend.py; every modality one rate, output always 0)
  limits  rate limits, as for subq-api (runtimes/cloud.py)
Params: state (text, or any JSON: sent as text), questions {name: {type, instructions, criteria}} (as for subq-decide; a name is 1 to 64 of
  A-Z a-z 0-9 _ -; a choice 2 to 255 options, a score 2 to 255 levels), images (paths: png, jpeg, webp, heic, heif, gif, bmp, tiff),
  audios (paths: wav, mp3, aac, ogg, flac, m4a, aiff, opus, webm), up to 1,000 questions. Not supported by the API: streaming, batch, caching.
Result: as subq-decide: {answers: {name: {type, noul | choice, probabilities, confidence | score, legend}}, json, model, tokens_in, tokens_out,
cost_usd, list_cost_usd, seconds, provider}. A noul answer is the probability of yes (0.01 to 0.99). Uses no GPU.
Docs: aistudio.google.com/docs/decisions-api (read 2026-12-11, through a reader; the endpoint was not called before this runtime's first eval)."""

import json
import re
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, decide, subqdecide

RUNTIME = "gemini-decide"
BASE = "https://generativelanguage.googleapis.com/v1beta"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PARAMS = {"state", "questions", "images", "image", "audios", "videos", "documents"}
VIDEO = {".mp4": "video/mp4", ".mpeg": "video/mpeg", ".mov": "video/mov", ".webm": "video/webm"}
AUDIO = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/m4a",
    ".aiff": "audio/aiff",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}
MAX_OPTIONS = 255
IMAGE_TOKENS = 1120  # a safe upper bound per picture for the budget reservation
TRIES = 3


def waits(options):
    return True


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no Gemini decision model id (options.model)")
    order = list(o.get("keys") or ["gemini-free"])
    bad = [k for k in order if k not in ("gemini", "gemini-free")]
    if bad:
        raise RunError(f"model {model.key}: options.keys names {', '.join(bad)}; the keys are gemini and gemini-free")
    have = [k for k in order if keys.have(k)]
    if not have:
        raise RunError(f"none of the keys {order} is set ({keys.path()})")
    if "gemini" in have and not o.get("price"):
        raise RunError(f"model {model.key} has no price in models.toml: the paid key's spend could not be counted")
    return dict(
        key=model.key,
        model=o["model"],
        price=o.get("price"),
        order=have,
        limits=cloud.limits_of(o),
        gate=cloud.gate_key(RUNTIME, o["model"]),
        url=(o.get("base_url") or BASE).rstrip("/") + "/decisions",
    )


def body(handle, params):
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(PARAMS))})")
    state, qs, imgs = subqdecide.check({k: v for k, v in params.items() if k not in ("audios", "videos", "documents")})
    blocks = []
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    blocks.append(dict(type="text", text=text))
    for path in imgs:
        mime, b64 = cloud.encode(path)
        blocks.append(dict(type="image", mime_type=mime, data=b64))
    for path in params.get("audios") or []:
        import os

        mime = AUDIO.get(os.path.splitext(str(path))[1].lower())
        if mime is None or not os.path.isfile(path):
            raise RunError(f"{path}: not a recording Gemini takes")
        import base64

        blocks.append(dict(type="audio", mime_type=mime, data=base64.b64encode(open(path, "rb").read()).decode()))
    import base64
    import os

    for path in params.get("videos") or []:
        mime = VIDEO.get(os.path.splitext(str(path))[1].lower())
        if mime is None or not os.path.isfile(path):
            raise RunError(f"{path}: not a video Gemini takes")
        blocks.append(dict(type="video", mime_type=mime, data=base64.b64encode(open(path, "rb").read()).decode()))
    for path in params.get("documents") or []:
        if not str(path).lower().endswith(".pdf") or not os.path.isfile(path):
            raise RunError(f"{path}: Gemini takes PDF documents")
        blocks.append(
            dict(type="document", mime_type="application/pdf", data=base64.b64encode(open(path, "rb").read()).decode())
        )
    questions = {}
    for name, q in qs.items():
        if not NAME.match(name):
            raise RunError(f"question name {name!r}: Gemini takes 1 to 64 of A-Z a-z 0-9 _ -")
        c = q.get("criteria")
        out = dict(type=q["type"], instructions=q["instructions"])
        if q["type"] == "noul" and isinstance(c, dict) and c:
            out["criteria"] = {
                k: v for k, v in dict(true_description=c.get("true"), false_description=c.get("false")).items() if v
            }
        elif q["type"] == "choice":
            if len(c) > MAX_OPTIONS:
                raise RunError(f"question {name!r}: Gemini takes at most {MAX_OPTIONS} options")
            out["criteria"] = {k: str(v or "") for k, v in c.items()}
        elif q["type"] == "score":
            out["criteria"] = list(c)
        questions[name] = out
    return dict(model=handle["model"], input=blocks, questions=questions)


def input_bound(b):
    text = json.dumps([x for x in b["input"] if x["type"] == "text"] + [b["questions"]], ensure_ascii=False)
    return (
        len(text.encode())
        + sum(IMAGE_TOKENS for x in b["input"] if x["type"] == "image")
        + sum(3000 for x in b["input"] if x["type"] == "audio")
        + sum(
            len(x["data"]) // 2 for x in b["input"] if x["type"] in ("video", "document")
        )  # a token per two base64 characters, over any real count
    )


CAPS = dict(image=True, audio=True, video=True, document=True)


def run(handle, params, post=None, sleep=time.sleep):
    """The universal decide request (runtimes/decide.py) answered by Gemini Decision 1."""
    return decide.serve(lambda p: native_run(handle, p, post, sleep), params, CAPS, handle["key"], "gemini")


def native_run(handle, params, post=None, sleep=time.sleep):
    b = body(handle, params)
    post = post or cloud.post
    log = dict(questions=b["questions"], parts=[x["type"] for x in b["input"]], state=b["input"][0].get("text"))
    t0 = time.perf_counter()
    last = None
    for which in handle["order"]:
        paid = which == "gemini"
        now = spend.clock()
        ticket = (
            spend.reserve("gemini", spend.worst(handle["price"], input_bound(b), 0, now=now), now=now) if paid else None
        )
        try:
            r = _call(handle, b, post, sleep, which, ticket)
        except cloud.HttpError as e:
            last = e
            if ticket:
                spend.record(
                    ticket, handle["model"], ok=False, error=str(e)[:2000], model_key=handle["key"], request=log
                )
            if e.status in (429, 503) and which != handle["order"][-1]:
                continue
            raise RunError(f"Gemini Decisions API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            if ticket:
                spend.record(
                    ticket, handle["model"], ok=False, error=str(e)[:2000], model_key=handle["key"], request=log
                )
            raise
        finally:
            if ticket:
                spend.release(ticket)
        seconds = round(time.perf_counter() - t0, 2)
        answers = r.get("answers")
        if not isinstance(answers, dict):
            if ticket:
                spend.record(
                    ticket,
                    handle["model"],
                    ok=False,
                    error="no answers in the reply",
                    model_key=handle["key"],
                    request=log,
                )
            raise RunError(f"Gemini Decisions API answered without `answers`: {str(r)[:200]}")
        answers = decide.canonical(answers, b["questions"])
        tokens_in = int((r.get("usage") or {}).get("total_input_tokens") or 0)
        usd = list_usd = 0.0
        if handle.get("price"):
            usd = spend.cost(handle["price"], tokens_in=tokens_in, now=now) if paid else 0.0
            list_usd = spend.list_cost(handle["price"], tokens_in=tokens_in, now=now)
        if ticket:
            spend.record(
                ticket,
                handle["model"],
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
            resolved_model=handle["model"],
            provider="gemini",
            key=which,
        )
    raise RunError(f"Gemini Decisions API {getattr(last, 'status', '')}: {getattr(last, 'body', '')[:300]}")


def _call(handle, b, post, sleep, which, ticket):
    headers = {"x-goog-api-key": keys.get(which)}
    for attempt in range(TRIES):
        cloud.wait_turn(
            handle.get("gate") or handle["model"],
            handle.get("limits") or [],
            sleep,
            lambda since: spend.call_times("gemini", since, handle["model"], handle["key"]),
        )
        try:
            return post(handle["url"], b, headers)
        except cloud.HttpError as e:
            if e.status in (429, 503) and attempt + 1 < TRIES and (which == "gemini" or len(handle["order"]) == 1):
                sleep(min(e.retry_after or 5.0 * (attempt + 1), 60.0))
                continue
            raise


def unload(handle):
    handle.clear()
