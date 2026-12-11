"""Short read-aloud stories with listening questions: the scoring the story roles (write-story, edit-story, judge-story) are chosen by.

A story is {title, paragraphs, questions[{id, kind, skill, prompt, choices, key, evidence}]}; a spec is the brief, key facts (each with
`must_say`, words of which one must appear), the level, limits, item types and required skills (the same block goes to every call).
The total is best-of-N's measure: a computed half (this module, no model) and a judged half (the judge-story reading), weights in
story_scoring.toml. The word lists are a score only. See docs/stories.md."""

import copy
import os
import re
import tomllib

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "story_scoring.toml")


def config():
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


# ---- text helpers -------------------------------------------------------------------------------------------------------------------------
def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", (text or "").lower())


def sentences(paragraphs):
    out = []
    for p in paragraphs:
        out += [s.strip() for s in re.findall(r"[^.!?]+[.!?]+", p)]
    return out


def numbered(paragraphs):
    """The paragraphs with each sentence numbered from 1 across the whole story, as the judge and editor are shown them."""
    n, out = 0, []
    for p in paragraphs:
        ps = []
        for s in re.findall(r"[^.!?]+[.!?]+", p):
            n += 1
            ps.append(f"[{n}] {s.strip()}")
        out.append(" ".join(ps))
    return out


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9>' ]", "", (s or "").lower().replace("’", "'"))).strip()


def normseq(s):
    return " > ".join(norm(p) for p in (s or "").split(">"))


def same_answer(kind, a, b):
    f = normseq if kind == "sequence" else norm
    return f(a) == f(b)


# ---- words as a score ---------------------------------------------------------------------------------------------------------------------
_KNOWN = {}


def known_words(path=None):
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


def stem_ok(w, ok):
    c = {w, w.rstrip("s"), w[:-2], w[:-1], w[:-3], w[:-3] + "e", w[:-2] + "e", w[:-1] + "e"}
    if len(w) > 2 and w[-1] == w[-2]:
        c.add(w[:-1])
    if w.endswith("ed") and len(w) > 4 and w[-3] == w[-4]:
        c.add(w[:-3])
    if w.endswith("ing") and len(w) > 5 and w[-4] == w[-5]:
        c.add(w[:-4])
    if w.endswith("ied") or w.endswith("ies"):
        c.add(w[:-3] + "y")
    return any(x in ok for x in c if x)


SCAFFOLD = {
    "blank", "happened", "happen", "first", "last", "colour", "story", "tap", "order", "word", "fits", "fit", "goes", "which", "what",
    "who", "where", "why", "how", "did", "does", "listen", "hear", "heard", "end", "next", "after", "before",
}  # fmt: skip


def exempt_words(spec):
    out = set(SCAFFOLD) | {w.lower() for w in spec.get("story_words", [])}
    for f in spec.get("key_facts", []):
        out |= {w.replace("'s", "") for w in tokens(f.get("text", ""))}
    return out


def word_score(spec, story, known=None):
    """(share of the story's words on the lists, unknown words); (None, []) when there is no list."""
    known = known_words() if known is None else known
    if not known:
        return None, []
    texts = [" ".join(story.get("paragraphs", []))] + [
        f"{q.get('prompt', '')} {' '.join(q.get('choices', []))}" for q in story.get("questions", [])
    ]
    ex = exempt_words(spec)
    toks = [w.replace("'s", "") for t in texts for w in tokens(t)]
    toks = [w for w in toks if not stem_ok(w, ex)]
    unk = [w for w in toks if not stem_ok(w, known)]
    return 1 - len(unk) / max(1, len(toks)), sorted(set(unk))


# ---- sounds alike (letters only, so no pronunciation dictionary is needed; the loop's espeak check is the stricter one) -------------------
def _tail(w):
    """The rime of a word, spelling-based: from the last vowel group (not a final silent e) to the end."""
    w = re.sub(r"e$", "", w) if len(w) > 3 and not re.search(r"[aeiou]e$", w[:-1]) else w
    m = list(re.finditer(r"[aeiouy]+", w))
    return w[m[-1].start() :] if m else w


def _lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (x != y)))
        d = n
    return d[-1]


def sounds_alike(a, b):
    wa, wb = tokens(a), tokens(b)
    if not wa or not wb or wa[-1] == wb[-1]:
        return False
    x, y = wa[-1], wb[-1]
    return (_tail(x) == _tail(y) and len(_tail(x)) >= 2) or (min(len(x), len(y)) >= 3 and _lev(x, y) <= 1)


AMERICAN = re.compile(
    r"\b(color|colors|mom|mommy|cookie|cookies|favorite|gray|neighbor|candy|sidewalk|vacation|truck|sneakers|pants|diaper|trash|yard|recess|flashlight)\b"
)


# ---- computed half ------------------------------------------------------------------------------------------------------------------------
def code_checks(spec, story, known=None):
    """[(where, message)] problems found by code: required wording, limits, skills, choice form, sound-alikes, American forms."""
    lim = spec.get("limits", {})
    probs = []
    paras = story.get("paragraphs", [])
    ss = sentences(paras)
    txt = " ".join(paras).lower()
    for f in spec.get("key_facts", []):
        if not any(re.search(r"\b" + re.escape(m.lower()), txt) for m in f.get("must_say", [])):
            probs.append(
                ("story", f"key fact {f['id']} ({f['text']}) is missing its required wording: one of {f['must_say']}")
            )
    for i, s in enumerate(ss, 1):
        if lim.get("max_words_per_sentence") and len(s.split()) > lim["max_words_per_sentence"]:
            probs.append(
                ("story", f"sentence {i} has {len(s.split())} words (limit {lim['max_words_per_sentence']}): {s}")
            )
    if lim.get("max_sentences") and len(ss) > lim["max_sentences"]:
        probs.append(("story", f"{len(ss)} sentences (limit {lim['max_sentences']})"))
    if lim.get("max_paragraphs") and len(paras) > lim["max_paragraphs"]:
        probs.append(("story", "too many paragraphs"))
    for q in story.get("questions", []):
        ch = q.get("choices", [])
        for c in ch:
            if lim.get("max_words_per_choice") and len(c.split()) > lim["max_words_per_choice"]:
                probs.append((q["id"], f"{q['id']}: choice too long ({len(c.split())} words): {c}"))
        if q.get("kind") == "sequence":
            if sorted(norm(x) for x in q.get("key", "").split(">")) != sorted(norm(x) for x in ch):
                probs.append((q["id"], f"{q['id']}: key is not an ordering of its cards"))
            continue
        if norm(q.get("key", "")) not in [norm(x) for x in ch]:
            probs.append((q["id"], f"{q['id']}: key is not among its choices"))
        for i in range(len(ch)):
            for j in range(i + 1, len(ch)):
                if sounds_alike(ch[i], ch[j]):
                    probs.append((q["id"], f"{q['id']}: choices '{ch[i]}' and '{ch[j]}' sound alike"))
        arts, pron = {"a", "an", "the"}, {"it", "he", "she", "they"}
        first = [(tokens(x) or [""])[0] for x in ch]
        if len({x.strip().endswith(".") for x in ch}) > 1 or len({x[:1].isupper() for x in ch}) > 1:
            probs.append((q["id"], f"{q['id']}: choices not alike in form (full stop or capital)"))
        if len({w in arts for w in first}) > 1 or len({w in pron for w in first}) > 1:
            probs.append((q["id"], f"{q['id']}: choices not alike in form (article or pronoun)"))
    blob = (
        txt
        + " "
        + " ".join(str(q.get(k, "")) for q in story.get("questions", []) for k in ("prompt", "key"))
        + " "
        + " ".join(c for q in story.get("questions", []) for c in q.get("choices", []))
    ).lower()
    m = AMERICAN.search(blob)
    if m:
        probs.append(("story", f"American form: {m.group(0)}"))
    return probs


def computed_scores(spec, story, known=None):
    """{category: 0..1 or None} for the computed half, plus the notes the loop shows an editor."""
    probs = code_checks(spec, story, known)
    kf = spec.get("key_facts", [])
    txt = " ".join(story.get("paragraphs", [])).lower()
    have = sum(any(re.search(r"\b" + re.escape(m.lower()), txt) for m in f.get("must_say", [])) for f in kf)
    ss = sentences(story.get("paragraphs", []))
    lim = spec.get("limits", {})
    over = [s for s in ss if lim.get("max_words_per_sentence") and len(s.split()) > lim["max_words_per_sentence"]]
    chs = [c for q in story.get("questions", []) for c in q.get("choices", [])]
    overc = [c for c in chs if lim.get("max_words_per_choice") and len(c.split()) > lim["max_words_per_choice"]]
    length = 1 - (len(over) + len(overc)) / max(1, len(ss) + len(chs))
    ws, _unk = word_score(spec, story, known)
    target = spec.get("word_score_target", 0.85)
    qs = story.get("questions", [])
    kinds = {q.get("kind") for q in qs} | {q.get("skill") for q in qs}
    need = list(
        dict.fromkeys(
            list(spec.get("required_kinds", ["detail", "gap", "order", "sequence"]))
            + list(spec.get("required_skills", []))
        )
    )
    skills = sum(k in kinds or (k == "gap" and "missing-word" in kinds) for k in need) / max(1, len(need))
    form_bad = {w for w, m in probs if "sound alike" in m or "not alike in form" in m}
    nq = max(1, len([q for q in qs if q.get("kind") != "sequence"]))
    return dict(
        key_facts=have / len(kf) if kf else 1.0,
        length=max(0.0, length),
        word_list=None if ws is None else min(1.0, ws / target),
        skills=skills,
        distractor_form=max(0.0, 1 - len(form_bad) / nq),
        british=0.0 if any("American" in m for _w, m in probs) else 1.0,
    )


# ---- judged half --------------------------------------------------------------------------------------------------------------------------
def judged_scores(story, judge):
    """{category: 0..1 or None} from a judge-story reading (its JSON): blind answers are compared with the keys here, not by the model."""
    if not isinstance(judge, dict):
        return dict.fromkeys(config()["judged"])
    got = {a.get("id"): a for a in judge.get("answers", [])}
    qs = story.get("questions", [])
    right = sum(
        1 for q in qs if q["id"] in got and same_answer(q.get("kind"), got[q["id"]].get("choice", ""), q.get("key", ""))
    )
    infer = [
        bool(a.get("needs_inference"))
        for q in qs
        if q["id"] in got and (a := got[q["id"]]) and q.get("skill") not in ("inference", "cause")
    ]
    sc = judge.get("scores", {})

    def five(k):
        v = sc.get(k)
        return None if not isinstance(v, (int, float)) else max(0.0, min(1.0, (float(v) - 1) / 4))

    kf = judge.get("key_facts", [])
    stated = [bool(f.get("stated")) for f in kf]
    evidence = (sum(stated) / len(stated) if stated else 1.0) * (1 - (sum(infer) / len(infer) if infer else 0.0))
    rl = judge.get("reading_level", {})
    rlv = five("vocabulary")
    reading = (
        (0.5 * (1.0 if rl.get("fits") else 0.0) + 0.5 * rlv) if rlv is not None else (1.0 if rl.get("fits") else 0.0)
    )
    return dict(
        blind_answers=right / max(1, len(qs)),
        evidence_stated=evidence,
        reading_level=reading,
        brief_fidelity=five("brief_fidelity"),
        narrative=five("narrative"),
        distractor_quality=five("distractors"),
        listening_only=five("listening_only"),
        subject_hook=five("subject_hook"),
    )


def composite(computed, judged, cfg=None):
    """(total 0..1, {category: weighted part}) with the gate: a story missing a key fact loses `missing_key_fact_penalty`. A category with no
    value (no word list, no subject hook, no judge reading yet) is left out and the rest rescaled, so a candidate is never scored on a missing
    measurement; `judged` None leaves the judged half out entirely (the computed total is then of the computed half alone)."""
    cfg = cfg or config()
    parts = {}
    w_all = 0.0
    for group, vals in (("computed", computed), ("judged", judged)):
        for k, w in cfg[group].items():
            v = (vals or {}).get(k)
            if v is None:
                continue
            parts[k] = w * v
            w_all += w
    total = sum(parts.values()) / w_all if w_all else 0.0
    if computed and computed.get("key_facts", 1.0) < 1.0:
        total = max(0.0, total - cfg["gate"]["missing_key_fact_penalty"])
    return total, parts


# ---- patches (edit-story) -----------------------------------------------------------------------------------------------------------------
def apply_patch(spec, story, edit, issues=()):
    """(new story, errors): the edit's exact replacements applied to a copy of the story, validated: each `before` found exactly once, each change
    has a reason, no sentence removed unless a reviewer issue names the story, no new content beyond a split or reword (more than 3 new words in
    added sentences), evidence kept (remapped by sentence text), the key facts' wording and the question kinds and skills kept, no American form."""
    new = copy.deepcopy(story)
    errs = []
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
            if len(sentences([a])) > len(sentences([b])) and len(set(tokens(a)) - set(tokens(b))) > 3:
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
            if fld == "key" and q[fld].count(b) != 1 and a in q[fld]:
                continue  # already changed together with its choice
            if q[fld].count(b) != 1:
                errs.append(f"{w}: before not found exactly once: {b!r}")
                continue
            q[fld] = q[fld].replace(b, a)
    new_s = sentences(new["paragraphs"])

    def carried(old_sentence):
        if old_sentence in new_s:
            return new_s.index(old_sentence) + 1
        ow = set(tokens(old_sentence))
        best = max(((len(ow & set(tokens(t))) / max(1, len(ow)), i) for i, t in enumerate(new_s, 1)), default=(0, 0))
        return best[1] if best[0] >= 0.6 else None

    for q, oq in zip(new["questions"], story["questions"]):
        ev = [carried(old_s[n - 1]) if 0 < n <= len(old_s) else None for n in oq.get("evidence", [])]
        q["evidence"] = sorted({e for e in ev if e}) or (
            list(oq.get("evidence", [])) if len(new_s) == len(old_s) else []
        )
    for u in (edit or {}).get("evidence_updates", []):
        q = next((q for q in new["questions"] if q["id"] == u.get("id")), None)
        if q:
            q["evidence"] = list(u.get("evidence", []))
    errs += [f"{q['id']}: evidence lost" for q in new["questions"] if not q.get("evidence")]
    kinds_before = {(q.get("kind"), q.get("skill")) for q in story["questions"]}
    kinds_after = {(q.get("kind"), q.get("skill")) for q in new["questions"]}
    if kinds_before - kinds_after:
        errs.append(f"question kinds or skills lost: {sorted(map(str, kinds_before - kinds_after))}")
    before_probs = {m for _w, m in code_checks(spec, story, known=set()) if m.startswith("key fact")}
    errs += [
        f"after edit: {m}"
        for _w, m in code_checks(spec, new, known=set())
        if (m.startswith("key fact") and m not in before_probs) or m.startswith("American")
    ]
    return new, errs


# ---- what the judge and editor are shown --------------------------------------------------------------------------------------------------
def public_spec(spec):
    """The spec as models see it: no regexes, no hidden fields (names starting with _)."""
    return {k: v for k, v in spec.items() if not k.startswith("_")}


def blind_context(spec, story):
    return dict(
        spec=public_spec(spec),
        title=story.get("title", ""),
        story=numbered(story.get("paragraphs", [])),
        questions=[
            dict(id=q["id"], kind=q["kind"], prompt=q["prompt"], choices=q["choices"])
            for q in story.get("questions", [])
        ],
    )


def edit_context(spec, story, issues):
    return dict(
        spec=public_spec(spec),
        title=story.get("title", ""),
        story=numbered(story.get("paragraphs", [])),
        questions=story.get("questions", []),
        issues=list(issues),
    )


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
            and (
                i.get("where") == f["where"]
                or (f["where"] == "story" and i.get("where") in ("story", None))
                or f["kind"] in ("american", "long_sentence")
            )
            for i in issues
        )
    return caught, len(planted)


def false_alarm(judge):
    """True when the judge raised a blocker on a story with nothing planted."""
    return any(isinstance(i, dict) and i.get("severity") == "blocker" for i in (judge or {}).get("issues", []))
