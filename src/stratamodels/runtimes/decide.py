"""The universal `decide` API: one request and one answer shape for every model that serves the role (subq-decide, gemini-decide,
llama-decide, and what comes next), so a caller or an eval never knows which model answered. It follows the design document of 2026-12-11
(docs tech/code/strata-models/evals/2026-12-11-decision-models-design.md), fitted to the job API: a job's params are the request, its result the response.

REQUEST (params)
  state      what to judge. Parts: [{id, type, value | path}] with type text, json, image, audio, video or document (value for text and json, a
             file path for the rest; `asset_id` needs an asset store this service does not have: refused). Or, shorter, a string or any JSON (one text part).
  questions  {id: question}; the id is 1 to 64 of A-Z a-z 0-9 _ -. A question has `type`, `instructions` and what its type needs (below), and optionally
             `source_ids` (the parts it is about: checked, and an unknown id is refused).
  return     {distribution, evidence, usage}: accepted; the answer always carries its distribution and usage.
  policy     accepted and ignored but for `privacy` ("local_only" refuses a hosted model): routing is the model groups' job (catalogue.toml), not this API's.
  images, image, audios, videos, documents   paths, as the older params (kept).

QUESTION TYPES (native where a model answers them in one pass, emulated from native ones otherwise; `execution.method` says which)
  boolean (also `noul`)  criteria {true, false} (descriptions, optional)                  native      answer {value}, distribution {true, false}
  choice                 options [{id, label}] (or criteria {id: description})            native      answer {option}, distribution {id: p}
  score                  levels [{id, value?, label?}] (or criteria [description, ...])   native      answer {level, expected}, distribution {level id: p}
  multi_choice           options [{id, label}]                                            emulated: a boolean a option; answer {options: [ids over 0.5]}, distribution = each option's marginal (not normalised)
  compare                options [two {id, label}], allow_tie (default true)              emulated: a choice; answer {option} (or "tie")
  ranking, top_k         items [{id, label}], top_k                                       emulated: a 0-4 score a item; answer {order: [ids]}, scores are not probabilities
  estimate               range [lo, hi], bins (default 10), unit                          emulated: a score over bins; answer {value, interval: [5 %, 95 %], unit}; binned: no precision inside a bin
  route, tool            options [{id, label}] (an allowed tool each)                     emulated: a choice; arguments are not extracted
  extract, spans, structured, spatial_regions, temporal_regions   status `unsupported`: their own roles (a model that cannot answer a type does not fake it)

RESPONSE
  {schema_version "decide/1", request_id, status ok | partial | failed, results: {id: {id, type, status, answer, distribution,
   probability {kind native | derived, calibrated false}, confidence (null: only a held-out calibration makes one), raw_confidence, evidence [],
   execution {model, method, input_fidelity, calibration_id}, warnings}}, answers (the native answers of the questions asked as they are, also
   keyed by id: the older shape), model, provider, tokens_in, tokens_out, cost_usd, list_cost_usd, seconds, warnings}.
  Question statuses: ok, unsupported, invalid, error. A probability is the model's own score, never presented as calibrated (eval it: ECE)."""

import json
import re
import uuid

from stratamodels.runtimes import RunError

SCHEMA = "decide/1"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
NATIVE = ("boolean", "choice", "score")
EMULATED = ("multi_choice", "compare", "ranking", "top_k", "estimate", "route", "tool")
UNSUPPORTED = ("extract", "spans", "structured", "spatial_regions", "temporal_regions")
PART_TYPES = ("text", "json", "image", "audio", "video", "document")
PATH_KEYS = {"image": "images", "audio": "audios", "video": "videos", "document": "documents"}
LEGACY = {"images", "image", "audios", "videos", "documents"}
TOP = {"state", "questions", "return", "policy", "model", *LEGACY}
RANK_LEVELS = ["irrelevant", "weak", "fair", "good", "ideal"]


def _opts(q, what="options"):
    """[(id, label)] from `options` [{id, label}] or `criteria` {id: description}."""
    o = q.get(what)
    if isinstance(o, list) and o and all(isinstance(x, dict) and x.get("id") for x in o):
        return [(str(x["id"]), str(x.get("label") or "")) for x in o]
    c = q.get("criteria")
    if isinstance(c, dict) and c:
        return [(str(k), str(v or "")) for k, v in c.items()]
    raise RunError(
        f"question {q.get('instructions', '')[:40]!r}: give its {what} ([{{id, label}}] or criteria {{id: description}})"
    )


def parse(params):
    """(parts, questions, warnings, policy) of a request, validated; RunError for a request that cannot be answered at all."""
    unknown = set(params) - TOP - {"shuffle"}
    if unknown:
        raise RunError(f"unknown params: {', '.join(sorted(unknown))} (decide takes {', '.join(sorted(TOP))})")
    warnings = []
    st = params.get("state")
    if st is None or st == "" or st == [] or st == {}:
        raise RunError("give a state: the text, JSON or parts to judge")
    if isinstance(st, list) and st and all(isinstance(p, dict) and p.get("type") in PART_TYPES for p in st):
        parts = []
        for i, p in enumerate(st):
            if p.get("asset_id") and not (p.get("path") or "value" in p):
                raise RunError(
                    f"state part {p.get('id') or i}: asset_id needs an asset store, which this service does not have: give a path"
                )
            if p["type"] in ("text", "json") and "value" not in p:
                raise RunError(f"state part {p.get('id') or i}: a {p['type']} part has a value")
            if p["type"] not in ("text", "json") and not p.get("path"):
                raise RunError(f"state part {p.get('id') or i}: a {p['type']} part has a path")
            parts.append(dict(p, id=str(p.get("id") or f"part{i}")))
    else:
        parts = [dict(id="state", type="text" if isinstance(st, str) else "json", value=st)]
    for key, kind in (
        ("images", "image"),
        ("image", "image"),
        ("audios", "audio"),
        ("videos", "video"),
        ("documents", "document"),
    ):
        v = params.get(key)
        for path in [v] if isinstance(v, str) else v or []:
            parts.append(dict(id=f"{kind}{len(parts)}", type=kind, path=path))
    qs = params.get("questions")
    if not isinstance(qs, dict) or not 1 <= len(qs) <= 1000:
        raise RunError("questions is an object of 1 to 1,000 named questions")
    ids = {str(p["id"]) for p in parts}
    for name, q in qs.items():
        if not NAME.match(str(name)):
            raise RunError(f"question id {name!r}: 1 to 64 of A-Z a-z 0-9 _ -")
        if not isinstance(q, dict) or not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
            raise RunError(f"question {name!r}: give its instructions (the question itself)")
        t = "boolean" if q.get("type") == "noul" else q.get("type")
        if t not in NATIVE + EMULATED + UNSUPPORTED:
            raise RunError(f"question {name!r}: type is one of {', '.join(NATIVE + EMULATED + UNSUPPORTED)}")
        bad = [s for s in q.get("source_ids") or [] if s not in ids]
        if bad:
            raise RunError(f"question {name!r}: source_ids {bad} are not parts of the state")
    pol = params.get("policy") or {}
    if pol and set(pol) - {"privacy"}:
        warnings.append("policy is ignored but for privacy: routing is by model group")
    return parts, qs, warnings, pol


def _text(parts):
    texts = [p for p in parts if p["type"] in ("text", "json")]
    if len(texts) == 1 and texts[0]["id"] == "state":
        v = texts[0]["value"]
        return v
    return (
        "\n\n".join(
            f"[{p['id']}]\n"
            + (p["value"] if isinstance(p["value"], str) else json.dumps(p["value"], ensure_ascii=False, indent=1))
            for p in texts
        )
        or "(no text: see the attached media)"
    )


def _levels(q):
    """[(id, value, label)] of a score question."""
    lv = q.get("levels")
    if isinstance(lv, list) and lv and all(isinstance(x, dict) and x.get("id") is not None for x in lv):
        return [(str(x["id"]), float(x.get("value", i)), str(x.get("label") or x["id"])) for i, x in enumerate(lv)]
    c = q.get("criteria")
    if isinstance(c, list) and len(c) >= 2:
        return [(str(i), float(i), str(d)) for i, d in enumerate(c)]
    raise RunError(
        f"score question {q.get('instructions', '')[:40]!r}: give levels [{{id, value, label}}] (or criteria: ordered descriptions)"
    )


def plan(qs):
    """Each question's expansion: [(question id, kind, native questions {native name: native question}, info)], kind native | emulated | unsupported."""
    out = []

    def namer(name):
        """The model's name for a question: its id, or for an expansion the id with a number (kept within 64 characters)."""
        k = [0]

        def nm(first=False):
            k[0] += 1
            return name if first else f"{name[:58]}-{k[0]}"

        return nm

    for name, q in qs.items():
        t = "boolean" if q.get("type") == "noul" else q["type"]
        ins = q["instructions"]
        nm = namer(name)
        try:
            if t == "boolean":
                c = q.get("criteria") or {}
                crit = {
                    k: v
                    for k, v in dict(
                        true=c.get("true", c.get("true_description")), false=c.get("false", c.get("false_description"))
                    ).items()
                    if v
                }
                nq = {nm(True): dict(type="noul", instructions=ins, **({"criteria": crit} if crit else {}))}
                out.append((name, t, "native", nq, {}))
            elif t == "choice":
                o = _opts(q)
                out.append(
                    (
                        name,
                        t,
                        "native",
                        {nm(True): dict(type="choice", instructions=ins, criteria={i: l or i for i, l in o})},
                        dict(ids=[i for i, _ in o]),
                    )
                )
            elif t == "score":
                lv = _levels(q)
                out.append(
                    (
                        name,
                        t,
                        "native",
                        {nm(True): dict(type="score", instructions=ins, criteria=[l for _, _, l in lv])},
                        dict(levels=lv),
                    )
                )
            elif t == "multi_choice":
                o = _opts(q)
                nq = {
                    nm(): dict(type="noul", instructions=f"{ins}\nIs this one true or right: {l or i}?") for i, l in o
                }
                out.append((name, t, "emulated: a yes/no per option", nq, dict(ids=[i for i, _ in o])))
            elif t in ("compare", "route", "tool"):
                o = _opts(q)
                if t == "compare" and len(o) != 2:
                    raise RunError(f"question {name!r}: compare takes two options")
                if t == "compare" and q.get("allow_tie", True):
                    o = o + [("tie", "neither is better: equally good")]
                out.append(
                    (
                        name,
                        t,
                        "emulated: a choice",
                        {nm(True): dict(type="choice", instructions=ins, criteria={i: l or i for i, l in o})},
                        dict(ids=[i for i, _ in o]),
                    )
                )
            elif t in ("ranking", "top_k"):
                items = _opts(q, "items")
                nq = {
                    nm(): dict(
                        type="score", instructions=f"{ins}\nHow well does this item do: {l or i}?", criteria=RANK_LEVELS
                    )
                    for i, l in items
                }
                out.append(
                    (
                        name,
                        t,
                        "emulated: a 0-4 score per item",
                        nq,
                        dict(ids=[i for i, _ in items], top_k=q.get("top_k")),
                    )
                )
            elif t == "estimate":
                lo, hi = (q.get("range") or [None, None])[:2]
                if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)) or hi <= lo:
                    raise RunError(f"question {name!r}: estimate takes range [lo, hi]")
                try:
                    b = int(q.get("bins") or 10)
                except (TypeError, ValueError):
                    raise RunError(f"question {name!r}: bins is a whole number from 2 to 10")
                if not 2 <= b <= 10:
                    raise RunError(
                        f"question {name!r}: bins is a whole number from 2 to 10 (a score has at most 10 levels)"
                    )
                w = (hi - lo) / b
                u = q.get("unit") or ""
                edges = [(lo + k * w, lo + (k + 1) * w) for k in range(b)]
                out.append(
                    (
                        name,
                        t,
                        "emulated: a score over bins",
                        {
                            nm(True): dict(
                                type="score",
                                instructions=ins,
                                criteria=[f"{a:g} to {z:g} {u}".strip() for a, z in edges],
                            )
                        },
                        dict(edges=edges, unit=u),
                    )
                )
            else:
                out.append((name, t, "unsupported", {}, {}))
        except RunError as e:
            out.append((name, t, "invalid", {}, dict(error=str(e))))
    return out


def _quantile(dist_edges, probs, q):
    """The value at cumulative probability q, linear inside a bin."""
    acc = 0.0
    for (a, z), p in zip(dist_edges, probs):
        if acc + p >= q and p > 0:
            return a + (z - a) * (q - acc) / p
        acc += p
    return dist_edges[-1][1]


def _fold(name, t, kind, nq, info, native):
    """One question's result from the native answers of its expansion."""
    r = dict(
        id=name,
        type=t,
        status="ok",
        answer=None,
        distribution=None,
        probability=dict(kind="native", calibrated=False),
        confidence=None,
        raw_confidence=None,
        evidence=[],
        execution=dict(method="native" if kind == "native" else kind, input_fidelity="native", calibration_id=None),
        warnings=[],
    )
    ans = [native.get(k) for k in nq]
    if any(a is None for a in ans):
        r.update(status="error")
        r["warnings"].append("the model gave no answer to this question")
        return r
    if t == "boolean":
        p = float(ans[0]["noul"])
        r.update(answer=dict(value=p > 0.5), distribution={"true": p, "false": 1 - p}, raw_confidence=max(p, 1 - p))
    elif t in ("choice", "compare", "route", "tool"):
        p = ans[0]["probabilities"]
        best = max(p, key=p.get)
        r.update(answer=dict(option=best), distribution=dict(p), raw_confidence=p[best])
        if kind != "native":
            r["probability"]["kind"] = "derived"
        if t in ("route", "tool"):
            r["warnings"].append("arguments are not extracted: only the tool is chosen")
    elif t == "score":
        p = ans[0]["probabilities"]
        lv = info["levels"]
        dist = {lid: float(p.get(str(i), 0.0)) for i, (lid, _, _) in enumerate(lv)}
        top = max(dist, key=dist.get)
        r.update(
            answer=dict(level=top, expected=sum(dist[lid] * v for lid, v, _ in lv)),
            distribution=dist,
            raw_confidence=dist[top],
        )
    elif t == "multi_choice":
        marg = {i: float(a["noul"]) for i, a in zip(info["ids"], ans)}
        r.update(answer=dict(options=[i for i, p in marg.items() if p > 0.5]), distribution=marg, raw_confidence=None)
        r["probability"]["kind"] = "derived"
        r["warnings"].append("marginal probabilities, not a distribution: they do not sum to 1")
    elif t in ("ranking", "top_k"):
        sc = {i: sum(int(k) * v for k, v in a["probabilities"].items()) for i, a in zip(info["ids"], ans)}
        order = sorted(sc, key=sc.get, reverse=True)
        if info.get("top_k"):
            order = order[: int(info["top_k"])]
        r.update(answer=dict(order=order), distribution=sc)
        r["probability"] = dict(
            kind="derived", calibrated=False, note="scores (expected 0-4 rating), not probabilities"
        )
        r["warnings"].append("scores per item, not probabilities; pairwise consistency was not checked")
    elif t == "estimate":
        p = [float(ans[0]["probabilities"].get(str(i), 0.0)) for i in range(len(info["edges"]))]
        mid = sum(((a + z) / 2) * v for (a, z), v in zip(info["edges"], p))
        r.update(
            answer=dict(
                value=mid,
                interval=[_quantile(info["edges"], p, 0.05), _quantile(info["edges"], p, 0.95)],
                unit=info["unit"],
            ),
            distribution={f"{a:g}-{z:g}": v for (a, z), v in zip(info["edges"], p)},
            raw_confidence=max(p),
        )
        r["probability"]["kind"] = "derived"
        r["warnings"].append("binned estimate: no precision inside a bin; the interval is not a measured coverage")
    return r


def serve(native, params, caps, model_key, provider=None):
    """Answer a request: parse, expand the questions into the model's native ones, call `native(params) -> result` once, fold the answers.
    `caps` {image, audio, video, document: bool} says what the model takes; a request with a part the model cannot take has every question `unsupported` (the whole state is what the model is shown), and `source_ids` is checked but does not narrow what is shown."""
    parts, qs, warnings, pol = parse(params)
    if pol.get("privacy") == "local_only" and provider not in (None, "local"):
        raise RunError(f"policy.privacy local_only: model {model_key} is hosted")
    missing = sorted({p["type"] for p in parts if p["type"] in PATH_KEYS and not caps.get(p["type"])})
    if missing:
        warnings.append(f"model {model_key} does not take {', '.join(missing)}: no question was answered")
    steps = plan(qs)
    asked = {}
    for _name, _t, kind, nq, _info in steps:
        if (kind == "native" or kind.startswith("emulated")) and not missing:
            asked.update(nq)
    result = {}
    if asked:
        nparams = dict(state=_text(parts), questions=asked)
        for p_type, key in PATH_KEYS.items():
            paths = [p["path"] for p in parts if p["type"] == p_type]
            if paths:
                nparams[key] = paths
        if params.get("shuffle") is not None and caps.get(
            "shuffle"
        ):  # only a runtime that orders options itself takes it; the hosted ones ignore it
            nparams["shuffle"] = params["shuffle"]
        result = native(nparams)
    got = result.get("answers") or {}
    results = {}
    for name, t, kind, nq, info in steps:
        if kind == "unsupported":
            results[name] = dict(
                id=name,
                type=t,
                status="unsupported",
                answer=None,
                distribution=None,
                warnings=[f"{t} needs a dedicated role: decide does not fake it"],
            )
        elif kind == "invalid":
            results[name] = dict(
                id=name, type=t, status="invalid", answer=None, distribution=None, warnings=[info["error"]]
            )
        elif missing:
            results[name] = dict(
                id=name,
                type=t,
                status="unsupported",
                answer=None,
                distribution=None,
                warnings=[f"the model does not take {', '.join(missing)}"],
            )
        else:
            try:
                results[name] = _fold(name, t, kind, nq, info, got)
            except (
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
            ) as e:  # a reply without the field its type needs: this question fails, the rest stand
                results[name] = dict(
                    id=name,
                    type=t,
                    status="error",
                    answer=None,
                    distribution=None,
                    warnings=[f"the model's answer could not be read ({type(e).__name__}: {e})"],
                )
        if "execution" in results[name]:
            results[name]["execution"]["model"] = model_key
    ok = [r["status"] == "ok" for r in results.values()]
    out = {k: v for k, v in result.items() if k not in ("answers", "json")}
    direct = {
        n: got[next(iter(nq))] for n, t, kind, nq, _ in steps if kind == "native" and nq and next(iter(nq)) in got
    }
    out.update(
        schema_version=SCHEMA,
        request_id=uuid.uuid4().hex,
        status="ok" if all(ok) else "partial" if any(ok) else "failed",
        results=results,
        answers=direct,
        json=results,
        warnings=warnings,
        model=model_key,
        provider=provider or result.get("provider"),
    )
    out.setdefault("tokens_in", 0)
    out.setdefault("tokens_out", 0)
    out.setdefault("cost_usd", 0.0)
    return out


def canonical(answers, questions):
    """The native answers with the pick and the calibration flag added (what the older runtimes and evals read, keyed as the model's question)."""
    out = {}
    for name, a in answers.items():
        a = dict(a)
        t = a.get("type") or (questions.get(name) or {}).get("type")
        if t == "noul" and isinstance(a.get("noul"), (int, float)):
            p = float(a["noul"])
            a.update(type="noul", answer=p > 0.5, probabilities={"true": p, "false": 1 - p}, confidence=max(p, 1 - p))
        elif t == "choice" and a.get("probabilities"):
            p = a["probabilities"]
            best = max(p, key=p.get)
            a.update(type="choice", answer=best, choice=best, confidence=p[best])
        elif t == "score" and a.get("probabilities"):
            p = a["probabilities"]
            best = max(p, key=p.get)
            a.update(type="score", answer=int(best), confidence=p[best], expected=sum(int(k) * v for k, v in p.items()))
        a["calibrated"] = False
        out[name] = a
    return out
