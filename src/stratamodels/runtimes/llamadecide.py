"""A local decision model (runtime `llama-decide`, role `decide`): any llama.cpp model, answering each question with ONE token and the
probabilities read from that token's logits, so a vision-language or text model decides like SubQ Snap or Gemini Decision 1 do
(runtimes/subqdecide.py, same params, same answer shape) but on this machine, free.

How: each question is one request, max_tokens 1, temperature 0, logprobs on. The state and pictures come first so llama-server's prompt cache
reuses them across a call's questions. A yes/no question is answered Yes or No; a choice labels its options A, B, C, ... (up to 36: A-Z then 0-9)
and a score labels its levels 0 to 9 (up to 10); the probability of each answer is the model's probability of its label token among the
labels' tokens (renormalised over them), from the top 20 logprobs. Not calibrated: eval it (ECE) before using the numbers as probabilities.
Option order matters for small models: pass `shuffle` (a seed) to present options in another order and map back (eval: order sensitivity).

options (models.toml): as for llama-server (model, mmproj, ctx, args, build), plus `system` (the instruction given with every question).
Params: state, questions, images (as for subq-decide, up to 16 pictures; needs an mmproj), shuffle (int seed, optional).
Result: as subq-decide, with cost 0 and tokens_in summed over the questions' prompts."""

import json
import random
import string
import time
import urllib.error
import urllib.request

from stratamodels.runtimes import RunError, decide, llama, subqdecide

RUNTIME = "llama-decide"
PARAMS = {"state", "questions", "images", "image", "shuffle"}
LABELS = string.ascii_uppercase + string.digits
SYSTEM = "You judge the material you are given. Answer each question with the single requested token and nothing else."
TOP = 20


def load(model, models_dir):
    handle = llama.load(model, models_dir)
    handle["system"] = model.options.get("system") or SYSTEM
    return handle


def unload(handle):
    llama.unload(handle)


def _token_probs(top, labels):
    """P(label) over `labels` ({token text, lower-cased and stripped: label}) from top logprobs [{token, logprob}]: summed per label, renormalised."""
    got = {}
    for t in top:
        k = (t.get("token") or "").strip()
        label = labels.get(k) or labels.get(k.lower())
        if label is not None:
            got[label] = got.get(label, 0.0) + pow(2.718281828459045, t["logprob"])
    total = sum(got.values())
    return {k: v / total for k, v in got.items()} if total > 0 else {}


def _ask(handle, prefix, question, post):
    body = dict(
        messages=[
            {"role": "system", "content": handle["system"]},
            {"role": "user", "content": prefix + [{"type": "text", "text": question}]},
        ],
        max_tokens=1,
        temperature=0.0,
        seed=0,
        logprobs=True,
        top_logprobs=TOP,
        cache_prompt=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    r = post(handle["url"] + "/v1/chat/completions", body)
    c = r["choices"][0]
    lp = (c.get("logprobs") or {}).get("content") or []
    if not lp:
        raise RunError("llama-server returned no logprobs: is the build too old for them?")
    return lp[0].get("top_logprobs") or [], (r.get("usage") or {}).get("prompt_tokens") or 0


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RunError(f"llama-server refused the request ({e.code}): {e.read()[:500]!r}")
    except (
        urllib.error.URLError,
        OSError,
        ValueError,
    ) as e:  # not listening yet, a timeout, a reply that is not JSON: a failed job, not a model fault
        raise RunError(f"llama-server did not answer: {e}")


def _prompt_noul(name, q):
    c = q.get("criteria") or {}
    extra = "".join(f"\nYes means: {c['true']}" for _ in [0] if c.get("true")) + "".join(
        f"\nNo means: {c['false']}" for _ in [0] if c.get("false")
    )
    return f"Question: {q['instructions']}{extra}\nAnswer Yes or No."


def run(handle, params, post=None):
    """The universal decide request (runtimes/decide.py) answered from one token's logits per question."""
    caps = dict(image=bool(handle.get("vision")), audio=False, video=False, document=False, shuffle=True)
    return decide.serve(lambda p: native_run(handle, p, post), params, caps, handle["key"], "local")


def native_run(handle, params, post=None):
    post = post or _post
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(PARAMS))})")
    state, qs, imgs = subqdecide.check({k: v for k, v in params.items() if k != "shuffle"})
    if imgs and not handle.get("vision"):
        raise RunError(f"model {handle['key']} has no projector (mmproj) in models.toml: it cannot see pictures")
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=1)
    prefix = [llama._image_part(p) for p in imgs] + [{"type": "text", "text": f"Material:\n{text}\n\n"}]
    rng = random.Random(params["shuffle"]) if params.get("shuffle") is not None else None
    t0 = time.perf_counter()
    answers, tokens = {}, 0
    for name, q in qs.items():
        t = q["type"]
        c = q.get("criteria")
        if t == "noul":
            top, n = _ask(handle, prefix, _prompt_noul(name, q), post)
            p = _token_probs(top, {"yes": "yes", "y": "yes", "no": "no", "n": "no"})
            if not p:
                raise RunError(f"question {name!r}: no Yes or No among the top {TOP} tokens")
            py = p.get("yes", 0.0)
            answers[name] = dict(type="noul", noul=py, confidence=max(py, 1 - py))
        elif t == "choice":
            names = list(c)
            if len(names) > len(LABELS):
                raise RunError(f"question {name!r}: a local decision takes at most {len(LABELS)} options")
            order = list(range(len(names)))
            if rng:
                rng.shuffle(order)
            lines = "\n".join(
                f"{LABELS[i]}: {names[j]}" + (f" - {c[names[j]]}" if c[names[j]] else "") for i, j in enumerate(order)
            )
            top, n = _ask(
                handle,
                prefix,
                f"Question: {q['instructions']}\nOptions:\n{lines}\nAnswer with the letter or digit of one option only.",
                post,
            )
            p = _token_probs(
                top,
                {LABELS[i]: names[j] for i, j in enumerate(order)}
                | {LABELS[i].lower(): names[j] for i, j in enumerate(order) if LABELS[i].isalpha()},
            )
            if not p:
                raise RunError(f"question {name!r}: none of the option labels among the top {TOP} tokens")
            probs = {k: p.get(k, 0.0) for k in names}
            best = max(probs, key=probs.get)
            answers[name] = dict(type="choice", choice=best, probabilities=probs, confidence=probs[best])
        else:
            lines = "\n".join(f"{i}: {d}" for i, d in enumerate(c))
            top, n = _ask(
                handle,
                prefix,
                f"Question: {q['instructions']}\nLevels, lowest to highest:\n{lines}\nAnswer with the digit of one level only.",
                post,
            )
            p = _token_probs(top, {str(i): i for i in range(len(c))})
            if not p:
                raise RunError(f"question {name!r}: none of the level digits among the top {TOP} tokens")
            probs = {str(i): p.get(i, 0.0) for i in range(len(c))}
            answers[name] = dict(
                type="score",
                score=sum(i * v for i, v in p.items()),
                probabilities=probs,
                confidence=max(probs.values()),
                legend={str(i): d for i, d in enumerate(c)},
            )
        tokens += n
    answers = decide.canonical(answers, qs)
    return dict(
        answers=answers,
        json=answers,
        tokens_in=tokens,
        tokens_out=0,
        cost_usd=0.0,
        list_cost_usd=0.0,
        seconds=round(time.perf_counter() - t0, 2),
        model=handle["key"],
        provider="local",
    )
