"""Metrics for the `decide` role (runtimes subq-decide, gemini-decide, llama-decide): the answers' probabilities, not only the pick.

An output is {answers: {name: {type, noul | choice, probabilities, confidence | score}}}. The metrics read named questions: `kind` (a choice over
the image-kind kinds), `group` (a choice: illustration, photo, other) and `line_art` (a yes/no), against the labelled kind (reference.kind,
reference.also) as strata-scan's image-kind eval does. Besides accuracy they say how good the probabilities are: log loss of the true kind,
the Brier score of a yes/no, and the expected calibration error (ECE: the gap between how sure an answer says it is and how often it is right,
averaged over ten confidence bins; 0 is perfectly calibrated). A failed or abstained question counts as wrong and drops out of the
probability scores."""

import math
import re

BINS = 10


def _kind_of(label):
    from stratamodels.runtimes.imagekind import kind_of

    return kind_of(str(label))


def _answer(output, name):
    a = ((output or {}).get("answers") or {}).get(name) if isinstance(output, dict) else None
    return a if isinstance(a, dict) else None


def _kind_labels(item):
    ref = item.get("reference") or {}
    return [ref.get("kind"), *(ref.get("also") or [])]


def _pick(a):
    p = a.get("probabilities") or {}
    return max(p, key=p.get) if p else a.get("choice")


def kind_right(item, output, error):
    a = None if error else _answer(output, "kind")
    return bool(a) and _pick(a) in _kind_labels(item)


def kind_top3(item, output, error):
    a = None if error else _answer(output, "kind")
    if not a or not a.get("probabilities"):
        return False
    top = sorted(a["probabilities"], key=a["probabilities"].get, reverse=True)[:3]
    return any(k in _kind_labels(item) for k in top)


def kind_nll(item, output, error):
    """-log of the probability the answer gave the labelled kind (floored at 1e-4: an answer that gave it none is 9.2, not infinite)."""
    a = None if error else _answer(output, "kind")
    if not a or not a.get("probabilities"):
        return None
    return -math.log(max(a["probabilities"].get(_kind_labels(item)[0], 0.0), 1e-4))


def group_right(item, output, error):
    a = None if error else _answer(output, "group")
    ref = (item.get("reference") or {}).get("kind")
    return bool(a) and ref is not None and _pick(a) == _kind_of(ref)["group"]


def _line_p(output, error):
    a = None if error else _answer(output, "line_art")
    return a.get("noul") if a and isinstance(a.get("noul"), (int, float)) else None


def line_right(item, output, error):
    p = _line_p(output, error)
    ref = (item.get("reference") or {}).get("kind")
    return p is not None and ref is not None and (p > 0.5) == bool(_kind_of(ref)["line_art"])


def line_brier(item, output, error):
    p = _line_p(output, error)
    ref = (item.get("reference") or {}).get("kind")
    if p is None or ref is None:
        return None
    return (p - float(bool(_kind_of(ref)["line_art"]))) ** 2


def ece(pairs):
    """Expected calibration error of (confidence, correct) pairs over BINS equal bins; nan for no pairs (a model that gives no probabilities)."""
    if not pairs:
        return float("nan")
    bins = [[] for _ in range(BINS)]
    for c, ok in pairs:
        bins[min(int(c * BINS), BINS - 1)].append((c, ok))
    n = len(pairs)
    return sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b)) for b in bins if b)


def _kind_pairs(items, outputs):
    out = []
    for it, o in zip(items, outputs):
        a = _answer(o[0], "kind") if o and o[1] is None else None
        if a and a.get("probabilities"):
            k = _pick(a)
            out.append((a["probabilities"][k], k in _kind_labels(it)))
    return out


def _line_pairs(items, outputs):
    out = []
    for it, o in zip(items, outputs):
        p = _line_p(o[0], o[1]) if o else None
        ref = (it.get("reference") or {}).get("kind")
        if p is not None and ref is not None:
            out.append((max(p, 1 - p), (p > 0.5) == bool(_kind_of(ref)["line_art"])))
    return out


def kind_ece(items, outputs):
    return ece(_kind_pairs(items, outputs))


def line_ece(items, outputs):
    return ece(_line_pairs(items, outputs))


# ---- orientation (eval decide-orient): which clockwise turn (0, 90, 180, 270) makes a scan upright --------------------------------------------
# reference.cw is the turn that does. A decide answer is the question `turn`'s option; the vision-language baseline's is the first of 0, 90, 180,
# 270 in its text (strata-scan's parser), so the same metric scores both; probabilities exist only for decide answers.
_ANGLE = re.compile(r"\b(0|90|180|270)\b")


TOP_AT = {
    "top": 0,
    "right": 270,
    "bottom": 180,
    "left": 90,
}  # where the top of the scene is now -> the clockwise turn that puts it back


def turn_of(output):
    """(the turn answered, {turn: p} or None) of a decide or a vision-language output; (None, None) when it gave none. A decide question may ask
    for the turn (options 0, 90, 180, 270) or where the top of the scene is now (options top, right, bottom, left: TOP_AT)."""
    if not isinstance(output, dict):
        return None, None
    r = (output.get("results") or {}).get("turn")
    if isinstance(r, dict) and r.get("status") == "ok":
        conv = (lambda k: TOP_AT[k]) if str(r["answer"]["option"]) in TOP_AT else int
        return conv(r["answer"]["option"]), {conv(k): v for k, v in r["distribution"].items()}
    m = _ANGLE.search(str(output.get("text") or ""))
    return (int(m.group(1)), None) if m else (None, None)


def orient_right(item, output, error):
    got, _ = turn_of(output) if not error else (None, None)
    return got is not None and got == item["reference"]["cw"]


def orient_nll(item, output, error):
    _, p = turn_of(output) if not error else (None, None)
    return -math.log(max(p.get(item["reference"]["cw"], 0.0), 1e-4)) if p else None


def orient_ece(items, outputs):
    pairs = []
    for it, o in zip(items, outputs):
        got, p = turn_of(o[0]) if o and o[1] is None else (None, None)
        if p and got is not None:
            pairs.append((p[got], got == it["reference"]["cw"]))
    return ece(pairs)


def orient_flip(item, output, error):
    """Upside down when it should be upright, or the reverse: the 180 degree confusion (the costly one: a wrong quarter turn is seen at once)."""
    got, _ = turn_of(output) if not error else (None, None)
    return got is not None and got != item["reference"]["cw"] and (got - item["reference"]["cw"]) % 360 == 180


# ---- photo fields asked as decisions (eval decide-fields): the answers read back as the flat photo-fields description ---------------------
_PEOPLE_AT = {"0": 0, "1": 1, "2": 2, "3-5": 4, "6+": 6}  # a count standing for each bucket the reference is read in


def flat_fields(output):
    """A decide output's answers as the flat description the photo-fields preset gives (one key per question), or None when it is not one."""
    res = output.get("results") if isinstance(output, dict) else None
    if not isinstance(res, dict) or not res:
        return None
    out = {"caption": ""}
    for name, r in res.items():
        a = (r or {}).get("answer") if isinstance(r, dict) else None
        if not isinstance(a, dict):
            continue
        if "option" in a:
            v = str(a["option"])
            out[name] = _PEOPLE_AT.get(v, v) if name == "people_count" else v
        elif "value" in a:
            out[name] = bool(a["value"])
    if "children" in out and isinstance(out["children"], bool):
        out["children"] = int(out["children"])
    return out


# ---- a yes/no check (eval part-motion): the question `ok` against the decision a person's review made (reference.ok) ----------------------


_SAID_P = re.compile(r'"p"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)')


def ok_p(output, error):
    """The probability of yes the answer to `ok` gave, or None."""
    if error or not isinstance(output, dict):
        return None
    said = _SAID_P.search(str(output.get("text") or ""))  # a vision-language model asked for {"p": ...} instead
    if said:
        p = float(said.group(1))
        return p if 0.0 <= p <= 1.0 else None
    r = (output.get("results") or {}).get("ok")
    if isinstance(r, dict) and r.get("status") == "ok":
        return (r.get("distribution") or {}).get("true")
    return None


def _ok_label(item):
    return (item.get("reference") or {}).get("ok")


def ok_right(item, output, error):
    p = ok_p(output, error)
    return p is not None and _ok_label(item) is not None and (p > 0.5) == _ok_label(item)


def ok_false_accept(item, output, error):
    """Passed something the review rejected: the error an automatic approval must not make."""
    p = ok_p(output, error)
    return p is not None and p > 0.5 and _ok_label(item) is False


def ok_brier(item, output, error):
    p = ok_p(output, error)
    return None if p is None or _ok_label(item) is None else (p - float(_ok_label(item))) ** 2
