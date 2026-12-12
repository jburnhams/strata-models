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
    "structure_score",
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


# ---- story structure (docs/stories.md, "What a story carries"): checked by code, with no reference to compare to ---------------------------------
_NUMBER_WORDS = {
    w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])
}
_CAUSE_WORDS = re.compile(r"\b(because|so|that is why|that's why)\b", re.I)
_PRONOUNS = re.compile(r"\b(he|she|it|they|him|her|them|his|its|their)\b", re.I)


def _has_word(text: str, word: str) -> bool:
    return bool(word) and re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) is not None


def structure_checks(
    story: Mapping[str, Any], structure: Mapping[str, Any] | None
) -> tuple[list[tuple[str, bool]], list[str]]:
    """What a model's reading of a story's structure gets right, as (check, passed) pairs and the problems found. The sentences' text and
    numbers are the program's (`sentences`); the model only describes them, so every check is of the description against the text: every
    sentence described once in order, every entity named in the story and every one an event, state or count uses declared and (unless the
    sentence points to it by pronoun) said in that sentence, a stated count equal to the number said there, times that never go backwards,
    a cause link only forward and only where the sentence says "because" or "so", and each gap item's answer a word of its sentence with
    two wrong words that are not."""
    text = sentences(story.get("paragraphs", []))
    st = structure if isinstance(structure, Mapping) else {}
    ents = {e.get("id"): e for e in st.get("entities", []) if isinstance(e, Mapping)}
    described = [s for s in st.get("sentences", []) if isinstance(s, Mapping)]
    checks: list[tuple[str, bool]] = []
    problems: list[str] = []

    def check(ok: bool, why: str) -> None:
        checks.append((why.split(":")[0], ok))
        if not ok:
            problems.append(why)

    check(
        [s.get("n") for s in described] == list(range(1, len(text) + 1)),
        "sentences: not every numbered sentence described once, in order",
    )
    check(bool(ents), "entities: the reading names no entity")
    check(
        2 * sum(1 for s in described if s.get("events") or s.get("states")) >= len(text),
        "events: fewer than half the sentences say what happens",
    )
    body = " ".join(text)
    for e in ents.values():
        nm = str(e.get("name", ""))
        check(_has_word(body, nm) or _has_word(body, str(e.get("plural", ""))), f"entity: {nm!r} is not in the story")
    last_time = 0
    for s in described:
        n = s.get("n")
        if not isinstance(n, int) or not 1 <= n <= len(text):
            continue
        line = text[n - 1]
        uses = [
            ref
            for ev in s.get("events", [])
            if isinstance(ev, Mapping)
            for ref in (ev.get("actor"), ev.get("object"), ev.get("place"))
            if ref
        ] + [x.get("entity") for k in ("states", "counts") for x in s.get(k, []) if isinstance(x, Mapping)]
        for ref in uses:
            check(ref in ents, f"reference: sentence {n} uses {ref!r}, which is not an entity")
            e = ents.get(ref)
            if e is not None:
                said = _has_word(line, str(e.get("name", ""))) or _has_word(line, str(e.get("plural", "")))
                check(said or _PRONOUNS.search(line) is not None, f"grounded: sentence {n} does not say {ref!r}")
        for c in s.get("counts", []):
            if isinstance(c, Mapping):
                k = c.get("n")
                said = str(k) in re.findall(r"\d+", line) or any(
                    _NUMBER_WORDS.get(w) == k for w in re.findall(r"[a-z]+", line.lower())
                )
                check(said, f"count: sentence {n} does not say the number {k}")
        t = s.get("time")
        if s.get("events"):
            check(isinstance(t, int) and t >= last_time, f"time: sentence {n} goes back in time")
            last_time = max(last_time, t) if isinstance(t, int) else last_time
        else:
            check(t is None, f"time: sentence {n} has no event but a time")
        for target in s.get("cause_of", []):
            check(
                isinstance(target, int)
                and n < target <= len(text)
                and _CAUSE_WORDS.search(text[target - 1]) is not None,
                f"cause: sentence {n} is given as the reason for {target}, which is not a later sentence saying 'because' or 'so'",
            )
    for b in st.get("blanks", []):
        if not isinstance(b, Mapping):
            continue
        n, ans, near = b.get("sentence"), str(b.get("answer", "")), [str(w) for w in b.get("near", [])]
        line = text[n - 1] if isinstance(n, int) and 1 <= n <= len(text) else ""
        check(_has_word(line, ans), f"blank: {ans!r} is not a word of sentence {n}")
        check(
            len(set(near)) >= 2
            and ans.lower() not in {w.lower() for w in near}
            and not any(_has_word(line, w) for w in near),
            f"blank: the wrong words for sentence {n} are not two different words that the sentence lacks",
        )
    return checks, problems


def structure_score(story: Mapping[str, Any], structure: Mapping[str, Any] | None) -> float:
    """The share of `structure_checks` passed, 0..1; 0 when there is no structure to check."""
    checks, _ = structure_checks(story, structure)
    return sum(ok for _, ok in checks) / len(checks) if checks and structure else 0.0


def structure_supports(structure: Mapping[str, Any] | None) -> dict[str, bool]:
    """Which round kinds the structure can feed (docs/stories.md, "Round support is computed"): a gap needs a blank with two wrong words, a
    sequence three sentences with events at distinct times, a count a stated number, a cause a stated cause link, a picture a picturable sentence."""
    st = structure if isinstance(structure, Mapping) else {}
    ss = [s for s in st.get("sentences", []) if isinstance(s, Mapping)]
    return {
        "gap": any(len(b.get("near", [])) >= 2 for b in st.get("blanks", []) if isinstance(b, Mapping)),
        "sequence": len({s.get("time") for s in ss if s.get("events") and isinstance(s.get("time"), int)}) >= 3,
        "count": any(s.get("counts") for s in ss),
        "cause": any(s.get("cause_of") for s in ss),
        "picture": any(s.get("picturable") and s.get("events") for s in ss),
    }
