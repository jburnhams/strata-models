"""Short read-aloud stories with listening questions: the scoring the story roles (write-story, edit-story, judge-story) are chosen by.

The checks, the score, patch validation and the best-of-N loop are strata-python's `strata_python.stories` (0.7.4+), vendored here until
strata-models moves from strata-python 0.5 to 0.7 (that move is its own change); the weights are story_scoring.toml, read here as
DEFAULT_SCORING. The eval-only parts at the end (reading a candidate's output, planted faults) are this repository's. The word lists are
a score only. See docs/stories.md.
"""

from __future__ import annotations

import copy
import os
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

Json = dict[str, Any]

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "story_scoring.toml")


def config() -> Json:
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


DEFAULT_SCORING: Json = config()  # story_scoring.toml: the weights, the gate and the targets

SCAFFOLD = frozenset(
    "blank happened happen first last colour story tap order word fits fit goes which what who where why how did does listen hear heard end next after before".split()  # noqa: SIM905
)
AMERICAN = re.compile(
    r"\b(color|colors|mom|mommy|cookie|cookies|favorite|gray|neighbor|candy|sidewalk|vacation|truck|sneakers|pants|diaper|trash|yard|recess|flashlight)\b"
)


# ---- text helpers -------------------------------------------------------------------------------------------------------------------------
def tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", (text or "").lower())


_SENT = re.compile(
    r"[^.!?]+(?:[.!?]+|$)"
)  # a trailing fragment without a full stop is still a sentence: it must reach the judge


def sentences(paragraphs: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paragraphs:
        out += [s.strip() for s in _SENT.findall(p) if s.strip()]
    return out


def numbered(paragraphs: Iterable[str]) -> list[str]:
    """The paragraphs with each sentence numbered from 1 across the whole story, as the judge and editor are shown them."""
    n = 0
    out: list[str] = []
    for p in paragraphs:
        ps: list[str] = []
        for s in _SENT.findall(p):
            if not s.strip():
                continue
            n += 1
            ps.append(f"[{n}] {s.strip()}")
        out.append(" ".join(ps))
    return out


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9>' ]", "", (s or "").lower().replace("\u2019", "'"))).strip()


def normseq(s: str | None) -> str:
    return " > ".join(norm(p) for p in (s or "").split(">"))


def same_answer(kind: str | None, a: str | None, b: str | None) -> bool:
    f = normseq if kind == "sequence" else norm
    return f(a) == f(b)


# ---- words as a score ---------------------------------------------------------------------------------------------------------------------
def stem_ok(w: str, ok: Iterable[str]) -> bool:
    """True when the word, or a plain inflection of it (plural, -ed, -ing, -ly, a doubled consonant, -ies), is in `ok`. Only the suffix the word
    has is stripped, so "dogs" does not match "do"."""
    pool = ok if isinstance(ok, (set, frozenset)) else set(ok)
    c = {w}
    for suffix, stems in (
        ("ies", ("y",)),
        ("ied", ("y",)),
        ("es", ("",)),
        ("s", ("",)),
        ("ed", ("", "e")),
        ("ing", ("", "e")),
        ("ly", ("",)),
    ):
        if w.endswith(suffix) and len(w) > len(suffix) + 1:
            root = w[: -len(suffix)]
            for add in stems:
                c.add(root + add)
            if suffix in ("ed", "ing") and len(root) > 2 and root[-1] == root[-2]:
                c.add(root[:-1])
    return any(x in pool for x in c if x)


def _hidden(spec: Mapping[str, Any], name: str, default: Any) -> Any:
    """A setting of the checks that models must not see (the word score's target, the story's own words): `_name` in the spec, which
    `public_spec` strips; the plain `name` is read too, for a spec that has no reason to hide it."""
    return spec.get("_" + name, spec.get(name, default))


def exempt_words(spec: Mapping[str, Any]) -> set[str]:
    """Words that do not count against the word score: question scaffolding, the spec's own story words and its key facts' words."""
    out = set(SCAFFOLD) | {str(w).lower() for w in _hidden(spec, "story_words", [])}
    for f in spec.get("key_facts", []):
        out |= {w.replace("'s", "") for w in tokens(f.get("text", ""))}
    return out


def _word_score(
    spec: Mapping[str, Any], story: Mapping[str, Any], known: Iterable[str] | None
) -> tuple[float | None, list[str]]:
    """(share of the story's words on the list, the unknown words); (None, []) when there is no list, so the score is left out."""
    known_set = set(known or ())
    if not known_set:
        return None, []
    texts = [" ".join(story.get("paragraphs", []))] + [
        f"{q.get('prompt', '')} {' '.join(q.get('choices', []))}" for q in story.get("questions", [])
    ]
    ex = exempt_words(spec)
    toks = [w.replace("'s", "") for t in texts for w in tokens(t)]
    toks = [w for w in toks if not stem_ok(w, ex)]
    unk = [w for w in toks if not stem_ok(w, known_set)]
    return 1 - len(unk) / max(1, len(toks)), sorted(set(unk))


# ---- sounds alike (letters only: no pronunciation dictionary needed) ----------------------------------------------------------------------
def _tail(w: str) -> str:
    """The rime of a word, spelling-based: from the last vowel group (not a final silent e) to the end."""
    w = re.sub(r"e$", "", w) if len(w) > 3 and not re.search(r"[aeiou]e$", w[:-1]) else w
    m = list(re.finditer(r"[aeiouy]+", w))
    return w[m[-1].start() :] if m else w


def _lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (x != y)))
        d = n
    return d[-1]


def sounds_alike(a: str, b: str) -> bool:
    """True when the last words of two choices rhyme by spelling or differ by one letter (a listening-only item cannot tell them apart)."""
    wa, wb = tokens(a), tokens(b)
    if not wa or not wb or wa[-1] == wb[-1]:
        return False
    x, y = wa[-1], wb[-1]
    return (_tail(x) == _tail(y) and len(_tail(x)) >= 2) or (min(len(x), len(y)) >= 3 and _lev(x, y) <= 1)


# ---- computed half ------------------------------------------------------------------------------------------------------------------------
def _has(txt: str, f: Mapping[str, Any]) -> bool:
    return any(
        re.search(r"\b" + re.escape(str(m).lower()) + r"(?:s|es|d|ed|ing|ly)?\b", txt) for m in f.get("must_say", [])
    )


def _code_checks(spec: Mapping[str, Any], story: Mapping[str, Any]) -> list[tuple[str, str]]:
    """[(where, message)] problems found by code: required wording, limits, key and choices, choice form, sound-alikes, American forms."""
    lim: Mapping[str, Any] = spec.get("limits", {})
    probs: list[tuple[str, str]] = []
    paras: list[str] = story.get("paragraphs", [])
    ss = sentences(paras)
    txt = " ".join(paras).lower()
    for f in spec.get("key_facts", []):
        if not _has(txt, f):
            probs.append(
                ("story", f"key fact {f['id']} ({f['text']}) is missing its required wording: one of {f['must_say']}")
            )
    max_s = lim.get("max_words_per_sentence")
    for i, s in enumerate(ss, 1):
        if max_s and len(s.split()) > max_s:
            probs.append(("story", f"sentence {i} has {len(s.split())} words (limit {max_s}): {s}"))
    if lim.get("max_sentences") and len(ss) > lim["max_sentences"]:
        probs.append(("story", f"{len(ss)} sentences (limit {lim['max_sentences']})"))
    if lim.get("max_paragraphs") and len(paras) > lim["max_paragraphs"]:
        probs.append(("story", "too many paragraphs"))
    arts, pron = {"a", "an", "the"}, {"it", "he", "she", "they"}
    for q in story.get("questions", []):
        qid = q["id"]
        ch: list[str] = q.get("choices", [])
        for c in ch:
            if lim.get("max_words_per_choice") and len(c.split()) > lim["max_words_per_choice"]:
                probs.append((qid, f"{qid}: choice too long ({len(c.split())} words): {c}"))
        if q.get("kind") == "sequence":
            if sorted(norm(x) for x in q.get("key", "").split(">")) != sorted(norm(x) for x in ch):
                probs.append((qid, f"{qid}: key is not an ordering of its cards"))
            continue
        if norm(q.get("key", "")) not in [norm(x) for x in ch]:
            probs.append((qid, f"{qid}: key is not among its choices"))
        for i in range(len(ch)):
            for j in range(i + 1, len(ch)):
                if sounds_alike(ch[i], ch[j]):
                    probs.append((qid, f"{qid}: choices '{ch[i]}' and '{ch[j]}' sound alike"))
        first = [(tokens(x) or [""])[0] for x in ch]
        if len({x.strip().endswith(".") for x in ch}) > 1 or len({x[:1].isupper() for x in ch}) > 1:
            probs.append((qid, f"{qid}: choices not alike in form (full stop or capital)"))
        if len({w in arts for w in first}) > 1 or len({w in pron for w in first}) > 1:
            probs.append((qid, f"{qid}: choices not alike in form (article or pronoun)"))
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    blob = " ".join(
        [txt]
        + [str(q.get(k, "")) for q in qs for k in ("prompt", "key")]
        + [c for q in qs for c in q.get("choices", [])]
    ).lower()
    m = AMERICAN.search(blob)
    if m:
        probs.append(("story", f"American form: {m.group(0)}"))
    return probs


def _computed_scores(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, float | None]:
    """{category: 0..1 or None} for the computed half; `word_list` is None without a list."""
    probs = _code_checks(spec, story)
    kf: list[Mapping[str, Any]] = spec.get("key_facts", [])
    txt = " ".join(story.get("paragraphs", [])).lower()
    have = sum(_has(txt, f) for f in kf)
    ss = sentences(story.get("paragraphs", []))
    lim: Mapping[str, Any] = spec.get("limits", {})
    max_s, max_c = lim.get("max_words_per_sentence"), lim.get("max_words_per_choice")
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    chs = [c for q in qs for c in q.get("choices", [])]
    over = [s for s in ss if max_s and len(s.split()) > max_s]
    overc = [c for c in chs if max_c and len(c.split()) > max_c]
    excess = max(0, len(ss) - lim["max_sentences"]) if lim.get("max_sentences") else 0
    excess += max(0, len(story.get("paragraphs", [])) - lim["max_paragraphs"]) if lim.get("max_paragraphs") else 0
    length = 1 - (len(over) + len(overc) + excess) / max(1, len(ss) + len(chs))
    ws, _unk = _word_score(spec, story, known)
    target = _hidden(spec, "word_score_target", (cfg or DEFAULT_SCORING)["targets"]["reception_word_score"])
    kinds = {q.get("kind") for q in qs} | {q.get("skill") for q in qs}
    need = list(
        dict.fromkeys(
            list(_hidden(spec, "required_kinds", ["detail", "gap", "order", "sequence"]))
            + list(spec.get("required_skills", []))
        )
    )
    skills = sum(k in kinds or (k == "gap" and "missing-word" in kinds) for k in need) / max(1, len(need))
    form_bad = {w for w, m in probs if "sound alike" in m or "not alike in form" in m}
    nq = max(1, len([q for q in qs if q.get("kind") != "sequence"]))
    return {
        "key_facts": have / len(kf) if kf else 1.0,
        "length": max(0.0, length),
        "word_list": None if ws is None else min(1.0, ws / target),
        "skills": skills,
        "distractor_form": max(0.0, 1 - len(form_bad) / nq),
        "british": 0.0 if any("American" in m for _w, m in probs) else 1.0,
    }


# ---- judged half --------------------------------------------------------------------------------------------------------------------------
def judged_scores(
    story: Mapping[str, Any], judge: Mapping[str, Any] | None, cfg: Mapping[str, Any] | None = None
) -> dict[str, float | None]:
    """{category: 0..1 or None} from a judge reading (the `judge-story` JSON). Blind answers are compared with the keys here, not by the model."""
    if not isinstance(judge, Mapping):
        return dict.fromkeys((cfg or DEFAULT_SCORING)["judged"])
    got = {a.get("id"): a for a in judge.get("answers", [])}
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    right = sum(
        1 for q in qs if q["id"] in got and same_answer(q.get("kind"), got[q["id"]].get("choice", ""), q.get("key", ""))
    )
    infer = [
        bool(got[q["id"]].get("needs_inference"))
        for q in qs
        if q["id"] in got and q.get("skill") not in ("inference", "cause")
    ]
    sc: Mapping[str, Any] = judge.get("scores") or {}

    def five(k: str) -> float | None:
        v = sc.get(k)
        return None if not isinstance(v, (int, float)) else max(0.0, min(1.0, (float(v) - 1) / 4))

    stated = [bool(f.get("stated")) for f in judge.get("key_facts", [])]
    # no key-fact check in the reading leaves the category out, rather than scoring it full
    evidence = (sum(stated) / len(stated) * (1 - (sum(infer) / len(infer) if infer else 0.0))) if stated else None
    level = cast(Mapping[str, Any], judge.get("reading_level") or {})
    fits = 1.0 if level.get("fits") else 0.0
    rlv = five("vocabulary")
    return {
        "blind_answers": right / max(1, len(qs)),
        "evidence_stated": evidence,
        "reading_level": fits if rlv is None else 0.5 * fits + 0.5 * rlv,
        "brief_fidelity": five("brief_fidelity"),
        "narrative": five("narrative"),
        "distractor_quality": five("distractors"),
        "listening_only": five("listening_only"),
        "subject_hook": five("subject_hook"),
    }


def composite(
    computed: Mapping[str, float | None] | None,
    judged: Mapping[str, float | None] | None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """(total 0..1, {category: weighted part}), the gate applied. A category with no value is left out and the rest rescaled, so a candidate is
    never scored on a missing measurement; `judged` None leaves the judged half out (the total is then the computed half alone)."""
    cfg = cfg or DEFAULT_SCORING
    parts: dict[str, float] = {}
    w_all = 0.0
    for group, vals in (("computed", computed), ("judged", judged)):
        for k, w in cfg[group].items():
            v = (vals or {}).get(k)
            if v is None:
                continue
            parts[k] = w * v
            w_all += w
    total = sum(parts.values()) / w_all if w_all else 0.0
    kf = (computed or {}).get("key_facts")
    if kf is not None and kf < 1.0:
        total = max(0.0, total - cfg["gate"]["missing_key_fact_penalty"])
    return total, parts


def _problem_kinds(probs: Sequence[tuple[str, str]]) -> dict[str, int]:
    """How many code problems of each kind, so an edit may not add any (a reword that still leaves a long sentence is no worse than before)."""
    kinds = (
        "is missing its required wording",
        "choice too long",
        "key is not",
        "not an ordering",
        "sound alike",
        "not alike in form",
        "American form",
        "too many paragraphs",
        "sentences (limit",
    )
    out: dict[str, int] = {}
    for _w, m in probs:
        k = next(
            (k for k in kinds if k in m), "sentence over the word limit" if re.search(r"sentence \d+ has", m) else m
        )
        out[k] = out.get(k, 0) + 1
    return out


# ---- patches (edit-story) -----------------------------------------------------------------------------------------------------------------
def apply_patch(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    edit: Mapping[str, Any] | None,
    issues: Sequence[Mapping[str, Any]] = (),
) -> tuple[Json, list[str]]:
    """(new story, errors): the edit's exact replacements applied to a copy of the story, validated. Each `before` is found exactly once and each
    change has a reason; no sentence is removed unless a reviewer issue names the story; no more than 3 new words in added sentences; evidence
    follows reworded sentences (by text overlap); the key facts' wording, the question kinds and skills are kept; no American form."""
    new: Json = copy.deepcopy(dict(story))
    errs: list[str] = []
    if not isinstance(story.get("paragraphs"), list) or not isinstance(story.get("questions"), list):
        return new, ["story has no paragraphs or questions"]
    old_s = sentences(story["paragraphs"])
    named = {i.get("where") for i in issues}
    for ch in (edit or {}).get("changes", []):
        w, b, a = ch.get("where", ""), ch.get("before", ""), ch.get("after", "")
        if not b or not str(ch.get("because", "")).strip():
            errs.append(f"empty before or reason in {w}")
            continue
        if w == "story":
            hits = [(i, p) for i, p in enumerate(new["paragraphs"]) if b in p]
            if sum(p.count(b) for _i, p in hits) != 1:
                errs.append(f"story before not found exactly once: {b!r}")
                continue
            i, p = hits[0]
            new["paragraphs"][i] = p.replace(b, a)
            fresh = len(set(tokens(a)) - set(tokens(b)))
            if fresh > (
                3 if len(sentences([a])) > len(sentences([b])) else 6
            ):  # a reword may bring a few words, a split fewer
                errs.append(f"patch adds new content: only split or reword what is there ({b!r})")
            if len(sentences([b])) > len(sentences([a])) and "story" not in named:
                errs.append(f"sentence removed without a reviewer issue on the story: {b!r}")
            continue
        m = re.fullmatch(r"(q\d+)\.(prompt|key|choices)", w)
        q = next((q for q in new["questions"] if m and q["id"] == m.group(1)), None)
        if not q or not m:
            errs.append(f"bad where {w!r}")
            continue
        fld = m.group(2)
        if fld == "choices":
            if b not in q["choices"]:
                errs.append(f"{w}: choice {b!r} not present")
                continue
            q["choices"][q["choices"].index(b)] = a
            if q.get("kind") == "sequence":
                q["key"] = q["key"].replace(b, a)
            elif q["key"] == b:
                q["key"] = a
        else:
            if fld == "key" and b not in q[fld] and a in [x.strip() for x in q[fld].split(">")]:
                continue  # already changed together with its choice
            if q[fld].count(b) != 1:
                errs.append(f"{w}: before not found exactly once: {b!r}")
                continue
            q[fld] = q[fld].replace(b, a)
    new_s = sentences(new["paragraphs"])

    def carried(old_sentence: str) -> int | None:
        if old_sentence in new_s:
            return new_s.index(old_sentence) + 1
        ow = set(tokens(old_sentence))
        best = max(((len(ow & set(tokens(t))) / max(1, len(ow)), i) for i, t in enumerate(new_s, 1)), default=(0.0, 0))
        return best[1] if best[0] >= 0.6 else None

    for q, oq in zip(new["questions"], story["questions"], strict=False):
        old_ev: list[int] = list(oq.get("evidence", []))
        ev = [carried(old_s[n - 1]) if 0 < n <= len(old_s) else None for n in old_ev]
        q["evidence"] = sorted({e for e in ev if e}) or (
            list(oq.get("evidence", [])) if len(new_s) == len(old_s) else []
        )
    for u in (edit or {}).get("evidence_updates", []):
        q = next((q for q in new["questions"] if q["id"] == u.get("id")), None)
        if q:
            ev_new = [n for n in u.get("evidence", []) if isinstance(n, int)]
            if any(not 1 <= n <= len(new_s) for n in ev_new) or len(ev_new) != len(u.get("evidence", [])):
                errs.append(f"{u.get('id')}: evidence update names a sentence that is not in the story")
                continue
            q["evidence"] = ev_new
    errs += [f"{q['id']}: evidence lost" for q in new["questions"] if not q.get("evidence")]
    before_n = _problem_kinds(_code_checks(spec, story))
    after = _code_checks(spec, new)
    after_n = _problem_kinds(after)
    for kind, n in after_n.items():
        if n > before_n.get(kind, 0):
            errs.append(f"after edit: more '{kind}' problems ({before_n.get(kind, 0)} -> {n})")
    return new, errs


# ---- what the judge and editor are shown --------------------------------------------------------------------------------------------------
def public_spec(spec: Mapping[str, Any]) -> Json:
    """The spec as models see it: no hidden fields (names starting with an underscore), at any depth."""

    def clean(v: Any) -> Any:
        if isinstance(v, Mapping):
            return {k: clean(x) for k, x in cast(Mapping[str, Any], v).items() if not str(k).startswith("_")}
        if isinstance(v, list):
            return [clean(x) for x in cast(list[Any], v)]
        return v

    return cast(Json, clean(spec))


def blind_context(spec: Mapping[str, Any], story: Mapping[str, Any]) -> Json:
    """The judge's context: the story with numbered sentences and the questions without keys or evidence."""
    return {
        "spec": public_spec(spec),
        "title": story.get("title", ""),
        "story": numbered(story.get("paragraphs", [])),
        "questions": [
            {"id": q["id"], "kind": q["kind"], "prompt": q["prompt"], "choices": q["choices"]}
            for q in story.get("questions", [])
        ],
    }


def edit_context(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    issues: Sequence[Mapping[str, Any]],
    weakest_categories: Sequence[str] = (),
) -> Json:
    """The editor's context: the story, its questions with keys, the issues to cure and the weakest score categories to aim at."""
    ctx: Json = {
        "spec": public_spec(spec),
        "title": story.get("title", ""),
        "story": numbered(story.get("paragraphs", [])),
        "questions": story.get("questions", []),
        "issues": list(issues),
    }
    if weakest_categories:
        ctx["weakest"] = list(weakest_categories)
    return ctx


# ---- strata-models' defaults over the vendored functions: the early-years word list from <data>/story/words.txt ------------------------------
_KNOWN: dict[str, set[str]] = {}


def known_words(path: str | None = None) -> set[str]:
    """The early-years word list (one word a line), from `path`, else <data>/story/words.txt; empty when there is none (then the score is left out).
    Built by scripts/evals/story_words.py from fetched lists; never shown to a model."""
    if path is None:
        from stratamodels import settings

        path = os.path.join(settings.data_dir(), "story", "words.txt")
    if path not in _KNOWN:
        try:
            with open(path, encoding="utf8") as f:
                _KNOWN[path] = {w.strip().lower() for w in f if w.strip()}
        except OSError:
            _KNOWN[path] = set()
    return _KNOWN[path]


def word_score(
    spec: Mapping[str, Any], story: Mapping[str, Any], known: Iterable[str] | None = None
) -> tuple[float | None, list[str]]:
    return _word_score(spec, story, known_words() if known is None else known)


def code_checks(
    spec: Mapping[str, Any], story: Mapping[str, Any], known: Iterable[str] | None = None
) -> list[tuple[str, str]]:
    return _code_checks(spec, story)  # `known` is accepted for the older call shape: the checks do not use the list


def computed_scores(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, float | None]:
    return _computed_scores(spec, story, known_words() if known is None else known, cfg)


# ---- evals: what a candidate's output stands for, and planted faults -----------------------------------------------------------------------
def story_of_output(item, output):
    """The story a candidate's output stands for: a write-story output as it is, an edit-story output applied to the item's stored draft
    ((story, errors)); (None, [reason]) when the output has no usable JSON."""
    ref = item.get("reference") or {}
    js = (output or {}).get("json") if isinstance(output, dict) else None
    if not isinstance(js, dict):
        return None, ["no JSON answer"]
    if ref.get("draft"):
        return apply_patch(ref["spec"], ref["draft"], js, ref.get("issues", []))
    if not (isinstance(js.get("paragraphs"), list) and isinstance(js.get("questions"), list)):
        return None, ["answer is not a story"]
    return dict(title=js.get("title", ""), paragraphs=js["paragraphs"], questions=js["questions"]), []


def judge_params(item, output):
    """The params of the [score] judge pass on an output: the blind context of the story the output stands for."""
    story, errs = story_of_output(item, output)
    ref = item.get("reference") or {}
    if story is None or errs:
        story = ref.get("draft")  # a rejected patch is judged as the draft it leaves
    if story is None:
        return None
    return dict(preset="story-judge-v1", context=blind_context(ref.get("spec", {}), story), max_tokens=3000)


def score_output(item, output):
    """(composite 0..1, parts) of an output, from its stored judge reading (output['scored']); the computed half alone when there is none."""
    ref = item.get("reference") or {}
    story, errs = story_of_output(item, output)
    if story is None or (errs and not ref.get("draft")):
        return 0.0, {}
    if errs:  # a rejected patch stands for the draft it leaves, as if no edit
        story = ref["draft"]
    sc = (output or {}).get("scored")
    judge = ((sc or {}).get("result") or {}).get("json") if isinstance(sc, dict) and not sc.get("error") else None
    comp = computed_scores(ref.get("spec", {}), story)
    return composite(comp, judged_scores(story, judge) if judge else None)


# ---- judge-story evals: planted faults ------------------------------------------------------------------------------------------------------
ACCEPT = {  # fault kind -> the judge issue types that count as having seen it
    "missing_key_fact": {"missing-key-fact", "off-brief"},
    "unstated_cause": {"ambiguous", "missing-key-fact", "needs-picture", "memory-load", "other"},
    "sound_alike": {"sound-alike", "distractor-also-true", "distractor-grammar", "ambiguous", "other"},
    "long_sentence": {"long-sentence", "reading-level", "memory-load", "hard-word"},
    "american": {"american-english", "other"},
    "also_true": {"distractor-also-true", "ambiguous", "other"},
}


def faults_caught(planted, judge):
    """(caught, planted) for one item: a planted fault is caught when the judge raised a blocker on its `where` (or on the story, for a story fault)
    of an accepted type; a `wrong_key` fault (the stored key was changed to a wrong choice) is caught when the judge's blind answer is not that key."""
    issues = [i for i in (judge or {}).get("issues", []) if isinstance(i, dict) and i.get("severity") == "blocker"]
    answers = {a.get("id"): a for a in (judge or {}).get("answers", []) if isinstance(a, dict)}
    caught = 0
    for f in planted:
        if f["kind"] == "wrong_key":
            a = answers.get(f["where"])
            caught += bool(a) and not same_answer(f.get("qkind"), a.get("choice", ""), f["key"])
            continue
        ok = ACCEPT.get(f["kind"], set())
        caught += any(
            i.get("type") in ok
            and (i.get("where") == f["where"] or (f["where"] == "story" and i.get("where") in ("story", None)))
            for i in issues
        )
    return caught, len(planted)


def false_alarm(judge):
    """True when the judge raised a blocker on a story with nothing planted."""
    return any(isinstance(i, dict) and i.get("severity") == "blocker" for i in (judge or {}).get("issues", []))
