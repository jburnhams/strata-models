"""Short read-aloud stories with listening questions: the scoring the story roles (write-story, edit-story, judge-story) are chosen by.

The checks, the score, patch validation and the best-of-N loop are strata-python's `strata_python.stories` (0.7.4+), re-exported here; the
weights are story_scoring.toml, read here as DEFAULT_SCORING (the same values as the library's own). What is this repository's: the early-years
word list from the data folder and the eval-only parts at the end (reading a candidate's output, planted faults). The word lists are a score
only, never shown to a model. See docs/stories.md.
"""

from __future__ import annotations

import os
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
    "ACCEPT", "AMERICAN", "DEFAULT_SCORING", "SCAFFOLD", "BestOfN", "Candidate", "apply_patch", "best_of_n", "blind_context", "blockers",
    "code_checks", "composite", "computed_scores", "config", "edit_context", "exempt_words", "false_alarm", "faults_caught", "judge_params",
    "judged_scores", "known_words", "norm", "normseq", "numbered", "public_spec", "same_answer", "score_candidate", "score_output",
    "sentences", "sounds_alike", "stem_ok", "story_of_output", "tokens", "weakest", "word_score",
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
