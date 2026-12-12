"""SubQ Snap decisions (runtime `subq-decide`, role `decide`): Subquadratic's Decisions API (POST https://api.subq.ai/v1/systemone). It does not write text:
it answers named questions about a state with probabilities, so a yes/no, a pick from options or a rating comes back as numbers to threshold or rank.
Key SUBQ_API_KEY (keys.py), budget `subq_budget_usd` (spend.py), like runtimes/subq.py; Snap bills input tokens only (output is always 0).

options (models.toml):
  model     the decision model id (subq-snap-1.3; `subq-snap-latest` follows SubQ's default)
  price     USD per million tokens (spend.py; a list with `from` dates for a free spell): `input` for text, `image_input` for a call that
            sends pictures (every input token of such a call at that rate), `output` (always free: Snap writes none)
  limits    rate limits, as for subq-api (runtimes/cloud.py); SubQ's defaults for Snap: 1,200 a minute, 100 at once (`parallel`)
  base_url  another endpoint (default https://api.subq.ai/v1)
Params:
  state      what to judge: text, or any JSON (an object, a list); required
  questions  {name: {type, instructions, criteria}}, 1 to 256 questions. type `noul` (yes/no: criteria {true, false} descriptions, optional),
             `choice` (criteria: 2 to 2,500 option names with descriptions, or null) or `score` (criteria: 2 to 10 ordered level descriptions)
  images     paths of up to 16 pictures (png, jpeg or webp; 4 MiB each)
Result: {answers: {name: {type, noul | choice, probabilities, confidence | score, legend}}, json (the same), model, tokens_in, tokens_out, cost_usd,
list_cost_usd, seconds, provider}. A noul answer is the probability of yes (0 to 1). Uses no GPU here.
Docs: docs.subq.ai/endpoints/decisions-api (read 2026-12-11)."""

import json
import time

from stratamodels import keys, spend
from stratamodels.runtimes import RunError, cloud, decide, subq

PROVIDER = "subq"
RUNTIME = "subq-decide"
BASE = subq.BASE
TYPES = ("noul", "choice", "score")
MEDIA = {"image/png", "image/jpeg", "image/webp"}
PARAMS = {"state", "questions", "images", "image"}
IMAGE_TOKENS = subq.IMAGE_TOKENS
MAX_QUESTIONS, MAX_IMAGES, MAX_IMAGE_BYTES = 256, 16, 4 * 1024 * 1024
TRIES = 3


def waits(options):
    return True  # a hosted call: the wait lane, capped per model by `parallel`


def load(model, models_dir):
    o = model.options
    if not o.get("model"):
        raise RunError(f"model {model.key} names no SubQ model id (options.model)")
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
        url=(o.get("base_url") or BASE).rstrip("/") + "/systemone",
    )


def check(params):
    """The request's questions, validated here so a mistake is a clear error before a call is made (and billed)."""
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(PARAMS))})")
    state = params.get("state")
    if state is None or state == "" or state == [] or state == {}:
        raise RunError("give a state: the text or JSON to judge")
    qs = params.get("questions")
    if not isinstance(qs, dict) or not 1 <= len(qs) <= MAX_QUESTIONS:
        raise RunError(f"questions is an object of 1 to {MAX_QUESTIONS} named questions")
    for name, q in qs.items():
        if not name or len(name) > 100:
            raise RunError("a question's name is 1 to 100 characters")
        if not isinstance(q, dict) or q.get("type") not in TYPES:
            raise RunError(f"question {name!r}: type is one of {', '.join(TYPES)}")
        if not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
            raise RunError(f"question {name!r}: give its instructions (the question itself)")
        c = q.get("criteria")
        if q["type"] == "choice" and not (isinstance(c, dict) and 2 <= len(c) <= 2500):
            raise RunError(f"question {name!r}: a choice has 2 to 2,500 options in criteria (name: description)")
        if q["type"] == "score" and not (isinstance(c, list) and 2 <= len(c) <= 10):
            raise RunError(f"question {name!r}: a score has 2 to 10 ordered levels in criteria")
    imgs = list(params.get("images") or []) + ([params["image"]] if params.get("image") else [])
    if not isinstance(imgs, list) or len(imgs) > MAX_IMAGES:
        raise RunError(f"images is a list of up to {MAX_IMAGES} paths")
    return state, qs, imgs


def body(handle, params):
    state, qs, imgs = check(params)
    pictures = []
    for path in imgs:
        mime, b64 = cloud.encode(path)
        if mime not in MEDIA:
            raise RunError(f"{path}: SubQ takes png, jpeg or webp pictures, not {mime}")
        if len(b64) * 3 // 4 > MAX_IMAGE_BYTES:
            raise RunError(f"{path}: a picture is at most 4 MiB")
        pictures.append(dict(mediaType=mime, base64=b64))
    b = dict(model=handle["model"], state=state, questions=qs)
    if pictures:
        b["images"] = pictures
    return b


def input_bound(b):
    """The most input tokens: a token per byte of the text sent, IMAGE_TOKENS a picture (its base64 is not counted as text)."""
    text = json.dumps({k: v for k, v in b.items() if k != "images"}, ensure_ascii=False)
    return len(text.encode()) + len(b.get("images") or []) * IMAGE_TOKENS


def price_for(price, pictures):
    """The price table(s) for a call: with pictures, every input token at `image_input` (SubQ prices a picture's tokens apart, and the reply gives
    one count, so the dearer rate is the safe one); the tables keep their dates."""
    if not pictures:
        return price
    one = lambda t: {**t, "input": t.get("image_input", t["input"])}
    return [one(t) for t in price] if isinstance(price, list) else one(price)


CAPS = dict(image=True, audio=False, video=False, document=False)


def run(handle, params, post=None, sleep=time.sleep):
    """The universal decide request (runtimes/decide.py) answered by Snap."""
    return decide.serve(lambda p: native_run(handle, p, post, sleep), params, CAPS, handle["key"], PROVIDER)


def native_run(handle, params, post=None, sleep=time.sleep):
    b = body(handle, params)
    handle = {**handle, "price": price_for(handle["price"], b.get("images"))}
    post = post or cloud.post
    log = dict(state=b["state"], questions=b["questions"], images=len(b.get("images") or []))
    now = spend.clock()  # one price basis for the reservation and the record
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
            raise RunError(f"SubQ Decisions API {e.status}: {e.body[:300]}")
        except (RunError, keys.MissingKey) as e:
            failed(e)
            raise RunError(str(e))
    seconds = round(time.perf_counter() - t0, 2)
    answers = r.get("answers")
    if not isinstance(answers, dict):
        failed(f"no answers in the reply: {str(r)[:200]}")
        raise RunError("SubQ Decisions API answered without `answers`")
    tokens_in = int((r.get("usage") or {}).get("input_tokens") or 0)
    usd = spend.cost(handle["price"], tokens_in=tokens_in, now=now)
    list_usd = spend.list_cost(handle["price"], tokens_in=tokens_in, now=now)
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
    answers = decide.canonical(answers, b["questions"])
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
