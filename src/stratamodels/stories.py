"""Short read-aloud stories with listening questions: the scoring the story roles (write-story, edit-story, judge-story) are chosen by.

The checks, the score, patch validation and the best-of-N loop are strata-python's `strata_python.stories` (0.7.4+), re-exported here; the
weights are story_scoring.toml, read here as DEFAULT_SCORING (the same values as the library's own). What is this repository's: the early-years
word list from the data folder and the eval-only parts at the end (reading a candidate's output, planted faults). The word lists are a score
only, never shown to a model. See docs/stories.md.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from strata_python.stories import (
    AMERICAN,
    SCAFFOLD,
    BestOfN,
    Candidate,
    apply_patch,
    blind_context,
    blockers,
    edit_context,
    exempt_words,
    norm,
    normseq,
    numbered,
    public_spec,
    same_answer,
    sentences,
    sounds_alike,
    stem_ok,
    tokens,
)
from strata_python.stories import best_of_n as _best_of_n
from strata_python.stories import code_checks as _code_checks
from strata_python.stories import composite as _composite
from strata_python.stories import computed_scores as _computed_scores
from strata_python.stories import judged_scores as _judged_scores
from strata_python.stories import score_candidate as _score_candidate
from strata_python.stories import weakest as _weakest
from strata_python.stories import word_score as _word_score

__all__ = [
    "ACCEPT",
    "AMERICAN",
    "DEFAULT_SCORING",
    "JUDGE_PRESET",
    "SCAFFOLD",
    "STRUCTURE_ROUNDS",
    "BestOfN",
    "Candidate",
    "apply_patch",
    "best_of_n",
    "blind_context",
    "blockers",
    "code_checks",
    "composite",
    "computed_scores",
    "config",
    "edit_context",
    "exempt_words",
    "false_alarm",
    "faults_caught",
    "judge_params",
    "judged_scores",
    "known_words",
    "norm",
    "normseq",
    "numbered",
    "public_spec",
    "same_answer",
    "score_candidate",
    "score_output",
    "sentences",
    "sounds_alike",
    "stem_ok",
    "story_of_output",
    "structure_checks",
    "structure_match",
    "structure_score",
    "structure_sentences",
    "structure_supports",
    "tokens",
    "weakest",
    "word_score",
]  # fmt: skip

Json = dict[str, Any]

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "story_scoring.toml")


def config() -> Json:
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


DEFAULT_SCORING: Json = config()  # story_scoring.toml: the weights, the gate and the targets


# The library's functions take the weights as `cfg` and fall back to their own built-in copy; here the fallback is story_scoring.toml, so editing
# that file changes every score and ranking in the evals (the two are the same values today; a test keeps them so).
def composite(
    computed: Mapping[str, float | None] | None,
    judged: Mapping[str, float | None] | None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    return _composite(computed, judged, DEFAULT_SCORING if cfg is None else cfg)


def judged_scores(
    story: Mapping[str, Any], judge: Mapping[str, Any] | None, cfg: Mapping[str, Any] | None = None
) -> dict[str, float | None]:
    return _judged_scores(story, judge, DEFAULT_SCORING if cfg is None else cfg)


def weakest(
    computed: Mapping[str, float | None],
    judged: Mapping[str, float | None] | None,
    cfg: Mapping[str, Any] | None = None,
    k: int = 3,
) -> list[str]:
    return _weakest(computed, judged, DEFAULT_SCORING if cfg is None else cfg, k)


def score_candidate(spec: Mapping[str, Any], story: Json, judge_reading: Json | None, **kw: Any) -> Candidate:
    kw["cfg"] = DEFAULT_SCORING if kw.get("cfg") is None else kw["cfg"]
    return _score_candidate(spec, story, judge_reading, **kw)


def best_of_n(
    spec: Mapping[str, Any],
    draft: Json,
    judge: Callable[[Json], Json | None],
    edit: Callable[[Json, list[Json], list[str]], Json | None],
    **kw: Any,
) -> BestOfN:
    kw["cfg"] = DEFAULT_SCORING if kw.get("cfg") is None else kw["cfg"]
    return _best_of_n(spec, draft, judge, edit, **kw)


# ---- strata-models' defaults over the library's functions: the early-years word list from <data>/story/words.txt ------------------------------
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
    return _computed_scores(
        spec, story, known_words() if known is None else known, DEFAULT_SCORING if cfg is None else cfg
    )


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


JUDGE_PRESET = "story-judge-v5"  # the score judge pass; v5 beat v1 on Ember, Iceman and Haiku (docs report 2026-12-11-story-judge-v5-ember)


def judge_params(item, output):
    """The params of the [score] judge pass on an output: the blind context of the story the output stands for."""
    story, errs = story_of_output(item, output)
    ref = item.get("reference") or {}
    if story is None or errs:
        story = ref.get("draft")  # a rejected patch is judged as the draft it leaves
    if story is None:
        return None
    return dict(preset=JUDGE_PRESET, context=blind_context(ref.get("spec", {}), story), max_tokens=3500)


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

MINOR_OK = {
    "sound_alike"
}  # a rhyming pair is a minor fault by the judge prompts' own severities: any severity counts as seeing it


def faults_caught(planted, judge):
    """(caught, planted) for one item: a planted fault is caught when the judge raised a blocker (any severity for a sound-alike pair, MINOR_OK) on its `where` (or on the story, for a story fault)
    of an accepted type; a `wrong_key` fault (the stored key was changed to a wrong choice) is caught when the judge's blind answer is not that key."""
    all_issues = [i for i in (judge or {}).get("issues", []) if isinstance(i, dict)]
    issues = [i for i in all_issues if i.get("severity") == "blocker"]
    answers = {a.get("id"): a for a in (judge or {}).get("answers", []) if isinstance(a, dict)}
    caught = 0
    for f in planted:
        if f["kind"] == "wrong_key":
            a = answers.get(f["where"])
            caught += bool(a) and not same_answer(f.get("qkind"), a.get("choice", ""), f["key"])
            continue
        ok = ACCEPT.get(f["kind"], set())
        pool = all_issues if f["kind"] in MINOR_OK else issues
        caught += any(
            i.get("type") in ok
            and (i.get("where") == f["where"] or (f["where"] == "story" and i.get("where") in ("story", None)))
            for i in pool
        )
    return caught, len(planted)


def false_alarm(judge):
    """True when the judge raised a blocker on a story with nothing planted."""
    return any(isinstance(i, dict) and i.get("severity") == "blocker" for i in (judge or {}).get("issues", []))


# ---- story structure (docs/stories.md, "What a story carries"): the shape of strata_python.stories.model, checked by code ---------------------
_NUMBER_WORDS = {
    w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])
}
_CAUSE_WORDS = re.compile(r"\b(because|so|that is why|that's why)\b", re.I)
_PRONOUNS = re.compile(r"\b(he|she|it|they|him|her|them|his|its|their)\b", re.I)


def _s(x: Any) -> str | None:
    """x if it is a string, else None: a reading's ids and references are used as dict keys and in membership tests, and a model can return a
    list or object where an id belongs."""
    return x if isinstance(x, str) else None


def _has_word(text: str, word: str) -> bool:
    return bool(word) and re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) is not None


def structure_sentences(story: Mapping[str, Any]) -> list[dict[str, str]]:
    """The story's sentences as the reading asks for them: {"id": "s1", "text": ...}; the ids are the pack's sentence ids."""
    return [dict(id=f"s{i + 1}", text=t) for i, t in enumerate(sentences(story.get("paragraphs", [])))]


def _entity_said(line: str, e: Mapping[str, Any]) -> bool:
    return _has_word(line, str(e.get("name", ""))) or _has_word(line, str(e.get("plural") or ""))


def _change_words(detail: str | None) -> tuple[str, str] | None:
    """The two words of a `change` relation's detail ("dark>light"); None unless exactly two different words (the
    same rule as strata_python.stories.model.change_words)."""
    parts = [w.strip() for w in (detail or "").split(">")]
    if len(parts) != 2 or not all(parts) or parts[0].lower() == parts[1].lower():
        return None
    return parts[0], parts[1]


def structure_checks(
    story: Mapping[str, Any], structure: Mapping[str, Any] | None
) -> tuple[list[tuple[str, bool]], list[str]]:
    """What a model's reading of a story's structure gets right, as (check, passed) pairs and the problems found. The sentences and their ids
    are the program's (`structure_sentences`); the model only describes them, in the shape of strata_python.stories.model (entities, events,
    facts, quantities, relations, seeds), so every check is of the description against the text: at least one entity and one event, every
    entity named in the story, every reference an event, quantity or relation makes declared and (for an event's actor and object) said in
    its sentence or covered by a pronoun, events in story order, a stated number equal to the number said there, a fact's evidence sentences
    and must-say words in the story, a cause link only forward and only where the later sentence says "because" or "so", a feeling, position
    or contains link between things that exist, a feeling or position word in the story, a fix link from an event to a later
    sentence's event (no detail), a change link of an entity and an event with a "before>after" detail of two story words, and wrong answers that are two different words
    or phrases and not the fact itself."""
    sents = structure_sentences(story)
    text = {s["id"]: s["text"] for s in sents}
    order = {s["id"]: i for i, s in enumerate(sents)}
    body = " ".join(text.values())
    st = structure if isinstance(structure, Mapping) else {}

    def rows(key: str) -> list[Mapping[str, Any]]:
        return [x for x in st.get(key, []) if isinstance(x, Mapping)]

    ents = {_s(e.get("id")): e for e in rows("entities") if _s(e.get("id")) is not None}
    events = {_s(e.get("id")): e for e in rows("events") if _s(e.get("id")) is not None}
    facts = {_s(f.get("id")): f for f in rows("facts") if _s(f.get("id")) is not None}
    checks: list[tuple[str, bool]] = []
    problems: list[str] = []

    def check(ok: bool, why: str) -> None:
        checks.append((why.split(":")[0], ok))
        if not ok:
            problems.append(why)

    check(bool(ents), "entities: the reading names no entity")
    check(bool(events), "events: the reading says no event")
    for e in ents.values():
        check(_entity_said(body, e), f"entity: {e.get('name')!r} is not in the story")
        sp = e.get("species")
        check(
            sp is None or (isinstance(sp, str) and bool(sp.strip())),
            f"entity: {e.get('name')!r} has the species {sp!r}",
        )
        if e.get("pronoun") or e.get("species"):
            check(
                e.get("kind") == "character",
                f"entity: {e.get('name')!r} is not a character, so has no pronoun or species",
            )
        check(
            e.get("pronoun") in (None, "he", "she", "they"),
            f"entity: {e.get('name')!r} has the pronoun {e.get('pronoun')!r}",
        )
    last = -1
    for ev in events.values():
        sid = _s(ev.get("sentence"))
        check(sid in text, f"event: {ev.get('id')!r} is in no sentence {sid!r}")
        if sid not in text:
            continue
        check(order[sid] >= last, f"order: event {ev.get('id')!r} goes back in the story")
        last = max(last, order[sid])
        for role in ("actor", "object", "place"):
            ref = _s(ev.get(role))
            if ev.get(role) is None:
                continue
            check(ref in ents, f"reference: event {ev.get('id')!r} {role} {ref!r} is not an entity")
            if ref in ents and role != "place":
                check(
                    _entity_said(text[sid], ents[ref]) or _PRONOUNS.search(text[sid]) is not None,
                    f"grounded: sentence {sid} does not say {ref!r}",
                )
    for f in facts.values():
        for sid in (_s(x) for x in f.get("evidence", [])):
            check(sid in text, f"fact: {f.get('id')!r} evidence {sid!r} is no sentence")
        must = f.get("must_say")
        for w in must if isinstance(must, list) else []:
            check(_has_word(body, str(w)), f"fact: must-say {w!r} is not in the story")
    for q in rows("quantities"):
        sid = _s(q.get("sentence"))
        check(_s(q.get("entity")) in ents, f"reference: quantity {q.get('id')!r} entity is not an entity")
        if sid in text:
            v = q.get("value")
            said = str(v) in re.findall(r"\d+", text[sid]) or any(
                _NUMBER_WORDS.get(w) == v for w in re.findall(r"[a-z]+", text[sid].lower())
            )
            check(said, f"count: sentence {sid} does not say the number {v}")
    for r in rows("relations"):
        a, b, kind, detail = _s(r.get("a")), _s(r.get("b")), r.get("kind"), r.get("detail")
        if kind == "cause":
            ok = a in events and b in events
            check(ok, f"cause: relation {r.get('id')!r} links things that are not events")
            if ok:
                sa, sb = _s(events[a].get("sentence")), _s(events[b].get("sentence"))
                check(
                    sa in order
                    and sb in order
                    and order[sa] <= order[sb]
                    and _CAUSE_WORDS.search(text[sb]) is not None,
                    f"cause: {a!r} is given as the reason for {b!r}, which is not the same or a later sentence saying 'because' or 'so'",
                )
        elif kind == "feeling":
            check(a in ents and b in events, f"feeling: relation {r.get('id')!r} needs an entity and an event")
            check(_has_word(body, str(detail or "")), f"feeling: {detail!r} is not a word of the story")
        elif kind == "fix":
            ok = a in events and b in events and a != b
            check(ok, f"fix: relation {r.get('id')!r} links things that are not two different events")
            check(not detail, f"fix: relation {r.get('id')!r} should have no detail")
            if ok:
                sa, sb = _s(events[a].get("sentence")), _s(events[b].get("sentence"))
                check(
                    sa in order and sb in order and order[sa] < order[sb],
                    f"fix: {b!r} is given as the fix for {a!r}, which is not an earlier event",
                )
        elif kind == "change":
            words = _change_words(str(detail) if detail is not None else None)
            check(a in ents and b in events, f"change: relation {r.get('id')!r} needs an entity and an event")
            check(words is not None, f"change: {detail!r} is not 'before>after', two different words")
            check(
                words is not None and all(_has_word(body, w) for w in words),
                f"change: {detail!r} is not two words of the story",
            )
        else:  # position, contains
            check(a in ents and b in ents, f"{kind}: relation {r.get('id')!r} links things that are not entities")
            if kind == "position":
                check(_has_word(body, str(detail or "")), f"position: {detail!r} is not a word of the story")
    for sd in rows("seeds"):
        raw = sd.get("wrong")
        wrong = [str(w).strip().lower() for w in (raw if isinstance(raw, list) else [])]
        fact = facts.get(_s(sd.get("fact")))
        check(fact is not None, f"seed: no fact {sd.get('fact')!r}")
        check(
            len(set(wrong)) >= 2 and (fact is None or str(fact.get("text", "")).strip().lower() not in wrong),
            f"seed: the wrong answers for {sd.get('fact')!r} are not two different answers that differ from the fact",
        )
    return checks, problems


def structure_score(story: Mapping[str, Any], structure: Mapping[str, Any] | None) -> float:
    """The share of `structure_checks` passed, 0..1; 0 when there is no structure to check."""
    checks, _ = structure_checks(story, structure)
    return sum(ok for _, ok in checks) / len(checks) if checks and structure else 0.0


STRUCTURE_ROUNDS = ("order", "scene", "feelings", "cause", "maths", "retell")


def structure_supports(structure: Mapping[str, Any] | None) -> dict[str, bool]:
    """Which round kinds a reading can feed, by the rules of strata_python.stories.supports for the kinds a reading alone decides (the others
    need questions or word timings): order needs events in three different sentences; scene a position (with its preposition) or contains
    link between two entities; feelings a feeling link (with its word) from an entity to an event; cause a cause link between two events;
    maths a quantity of an entity; retell a fact with must-say words."""
    st = structure if isinstance(structure, Mapping) else {}

    def rows(key: str) -> list[Mapping[str, Any]]:
        return [x for x in st.get(key, []) if isinstance(x, Mapping)]

    ents = {_s(e.get("id")) for e in rows("entities")} - {None}
    events = {_s(e.get("id")) for e in rows("events")} - {None}
    rel = rows("relations")
    return {
        "order": len({_s(e.get("sentence")) for e in rows("events")} - {None}) >= 3,
        "scene": any(
            r.get("kind") in ("position", "contains")
            and _s(r.get("a")) in ents
            and _s(r.get("b")) in ents
            and (r.get("kind") == "contains" or r.get("detail"))
            for r in rel
        ),
        "feelings": any(
            r.get("kind") == "feeling" and _s(r.get("a")) in ents and _s(r.get("b")) in events and r.get("detail")
            for r in rel
        ),
        "cause": any(r.get("kind") == "cause" and _s(r.get("a")) in events and _s(r.get("b")) in events for r in rel),
        "maths": any(_s(q.get("entity")) in ents for q in rows("quantities")),
        "retell": any(isinstance(f.get("must_say"), list) and f["must_say"] for f in rows("facts")),
    }


def structure_match(reading: Mapping[str, Any] | None, hand: Mapping[str, Any]) -> float:
    """How close a reading is to a hand-made one, 0..1: the mean of the F1 of its entity names and of its (sentence, actor, object) events,
    with entities compared by lower-case name. `hand` is {"entities": [name, ...], "events": [[sentence id, actor name | None, object name | None], ...]}."""
    st = reading if isinstance(reading, Mapping) else {}
    names = {
        _s(e.get("id")): str(e.get("name", "")).lower()
        for e in st.get("entities", [])
        if isinstance(e, Mapping) and _s(e.get("id"))
    }

    def f1(got: set[Any], want: set[Any]) -> float:
        hit = len(got & want)
        return 0.0 if not hit else 2 * hit / (len(got) + len(want))

    ents = set(names.values())
    evs = {
        (_s(e.get("sentence")), names.get(_s(e.get("actor"))), names.get(_s(e.get("object"))))
        for e in st.get("events", [])
        if isinstance(e, Mapping)
    }
    want_e = {n.lower() for n in hand.get("entities", [])}
    want_v = {(s, a and a.lower(), o and o.lower()) for s, a, o in hand.get("events", [])}
    return (f1(ents, want_e) + f1(evs, want_v)) / 2
