"""Story scoring (stratamodels.stories): code checks, computed and judged halves, the composite and its gate, patches, planted-fault scoring,
and the metrics and score-pass hooks built on them."""

import pytest

from stratamodels import stories
from stratamodels.evals import core as C
from stratamodels.evals import metrics as M

SPEC = dict(
    brief="Pip finds a red hat that jumps.",
    key_facts=[
        dict(id="f1", text="The hat is red.", must_say=["red"]),
        dict(id="f2", text="The hat jumps.", must_say=["jump"]),
    ],
    limits=dict(max_words_per_sentence=7, max_sentences=9, max_paragraphs=3, max_words_per_choice=4),
    required_skills=["cause"],
)
STORY = dict(
    title="The Hat",
    paragraphs=["Pip found a red hat. The hat jumped. It was a good day."],
    questions=[
        dict(
            id="q1",
            kind="detail",
            skill="detail",
            prompt="What colour was the hat?",
            choices=["red", "blue"],
            key="red",
            evidence=[1],
        ),
        dict(
            id="q2",
            kind="gap",
            skill="missing-word",
            prompt="The hat blank.",
            choices=["jumped", "sat"],
            key="jumped",
            evidence=[2],
        ),
        dict(
            id="q3",
            kind="order",
            skill="order",
            prompt="Which first?",
            choices=["Pip ran", "Pip hid"],
            key="Pip ran",
            evidence=[1, 2],
        ),
        dict(
            id="q4",
            kind="sequence",
            skill="sequence",
            prompt="In order.",
            choices=["Pip ran", "Pip hid", "Pip sat"],
            key="Pip ran > Pip hid > Pip sat",
            evidence=[1, 2],
        ),
    ],
)


def test_text_helpers():
    assert stories.sentences(["A b. C d!", "E."]) == ["A b.", "C d!", "E."]
    assert stories.numbered(["A b. C d!", "E."]) == ["[1] A b. [2] C d!", "[3] E."]
    assert stories.norm("  Pip, found It! ") == "pip found it"
    assert stories.same_answer("sequence", "A > B.", "a>b")
    assert stories.same_answer("sequence", "A > B.", "a > b") is True
    assert stories.same_answer("detail", "Red.", "red")


def test_sounds_alike_by_spelling():
    assert stories.sounds_alike("a hat", "a cat")
    assert stories.sounds_alike("red", "bed")
    assert not stories.sounds_alike("red", "blue")
    assert not stories.sounds_alike("hat", "hat")
    assert not stories.sounds_alike("", "x")


def test_word_score_is_none_without_a_list_and_a_share_with_one():
    assert stories.word_score(SPEC, STORY, known=set())[0] is None
    sc, unk = stories.word_score(SPEC, STORY, known={"pip", "found", "a", "hat", "the", "it", "was", "good", "day"})
    assert 0 < sc < 1 and "pip" not in unk
    assert (
        stories.stem_ok("jumped", {"jump"})
        and stories.stem_ok("hopping", {"hop"})
        and stories.stem_ok("flies", {"fly"})
    )


def test_code_checks_find_each_kind_of_problem():
    assert stories.code_checks(SPEC, STORY, known=set()) == []
    bad = dict(
        STORY,
        paragraphs=["Pip found a hat that was on a long walk to see the nice cookie. It was nice."],
        questions=[
            dict(
                id="q1",
                kind="detail",
                prompt="x",
                choices=["a hat", "a cat", "The big long worded choice here"],
                key="nope",
                evidence=[1],
            ),
            dict(id="q2", kind="sequence", prompt="x", choices=["a", "b"], key="a > c", evidence=[1]),
            dict(id="q3", kind="detail", prompt="x", choices=["a bat", "It sat."], key="a bat", evidence=[1]),
        ],
    )
    text = " | ".join(m for _w, m in stories.code_checks(SPEC, bad, known=set()))
    for needle in (
        "key fact f1",
        "sentence 1 has",
        "choice too long",
        "key is not among",
        "not an ordering",
        "sound alike",
        "not alike in form",
        "American form: cookie",
    ):
        assert needle in text


def test_limits_on_sentence_and_paragraph_counts():
    spec = dict(SPEC, limits=dict(max_sentences=1, max_paragraphs=1))
    story = dict(STORY, paragraphs=["Pip found a red hat. The hat jumped.", "Again."])
    text = " ".join(m for _w, m in stories.code_checks(spec, story, known=set()))
    assert "3 sentences" in text and "too many paragraphs" in text


def test_computed_scores_and_composite_gate():
    comp = stories.computed_scores(SPEC, STORY, known=set())
    assert comp["key_facts"] == 1.0 and comp["word_list"] is None and comp["british"] == 1.0
    assert comp["skills"] < 1.0  # no cause question, as the spec requires
    total, parts = stories.composite(comp, None)
    assert 0.5 < total <= 1 and "word_list" not in parts
    missing = dict(STORY, paragraphs=["Pip found a hat."])
    comp2 = stories.computed_scores(SPEC, missing, known=set())
    total2, _ = stories.composite(comp2, None)
    assert (
        comp2["key_facts"] == 0.0 and total2 < total - 0.2
    )  # the gate takes its penalty off on top of the lost weight


JUDGE = dict(
    answers=[
        dict(id="q1", choice="Red", sentence=1, needs_inference=False),
        dict(id="q2", choice="sat", sentence=2, needs_inference=True),
    ],
    key_facts=[dict(id="f1", stated=True, sentence=1), dict(id="f2", stated=False, sentence=None)],
    reading_level=dict(estimate="Reception", fits=True),
    scores=dict(
        answerable=5,
        distractors=3,
        vocabulary=5,
        brevity=4,
        listening_only=5,
        brief_fidelity=4,
        narrative=3,
        subject_hook=None,
    ),
    issues=[],
)


def test_judged_scores_and_full_composite():
    js = stories.judged_scores(STORY, JUDGE)
    assert js["blind_answers"] == pytest.approx(1 / 4)  # q1 right; q2 wrong; q3, q4 unanswered
    assert js["evidence_stated"] == pytest.approx(0.5 * 0.5)
    assert js["distractor_quality"] == pytest.approx(0.5) and js["subject_hook"] is None
    assert js["reading_level"] == pytest.approx(1.0)
    assert all(v is None for v in stories.judged_scores(STORY, None).values())
    total, parts = stories.composite(stories.computed_scores(SPEC, STORY, known=set()), js)
    assert 0 < total < 1 and "subject_hook" not in parts and "blind_answers" in parts
    assert stories.composite({}, None)[0] == 0.0


def test_apply_patch_and_its_validation():
    ok = dict(
        changes=[dict(where="story", before="It was a good day.", after="It was fun.", because="shorter")],
        evidence_updates=[],
        declined=[],
    )
    new, errs = stories.apply_patch(SPEC, STORY, ok)
    assert errs == [] and "It was fun." in new["paragraphs"][0] and "good day" in STORY["paragraphs"][0]
    cases = {
        "not found exactly once": dict(where="story", before="nope", after="x", because="b"),
        "empty before or reason": dict(where="story", before="The hat", after="x", because=""),
        "adds new content": dict(
            where="story",
            before="The hat jumped.",
            after="The hat jumped. Then Pip ran to the big green hill.",
            because="b",
        ),
        "removed without a reviewer issue": dict(where="story", before="It was a good day.", after="", because="b"),
        "bad where": dict(where="q9.prompt", before="a", after="b", because="b"),
        "not present": dict(where="q1.choices", before="green", after="x", because="b"),
        "required wording": dict(where="story", before="red ", after="", because="b"),
        "American form": dict(where="story", before="good day", after="cookie day", because="b"),
    }
    for needle, ch in cases.items():
        _n, errs = stories.apply_patch(SPEC, STORY, dict(changes=[ch], evidence_updates=[]))
        assert any(needle in e for e in errs), (needle, errs)
    # a removal the reviewer named is allowed; a choice change moves the key with it; a key patch already applied is skipped
    _n, errs = stories.apply_patch(
        SPEC,
        STORY,
        dict(changes=[dict(where="story", before=" It was a good day.", after="", because="b")], evidence_updates=[]),
        issues=[dict(where="story")],
    )
    assert errs == []
    new, errs = stories.apply_patch(
        SPEC,
        STORY,
        dict(
            changes=[
                dict(where="q1.choices", before="red", after="scarlet", because="b"),
                dict(where="q1.key", before="red", after="scarlet", because="b"),
            ],
            evidence_updates=[],
        ),
    )
    assert errs == [] and new["questions"][0]["key"] == "scarlet"
    new, errs = stories.apply_patch(
        SPEC,
        STORY,
        dict(
            changes=[
                dict(where="q4.choices", before="Pip hid", after="Pip hopped", because="b"),
                dict(where="q2.prompt", before="The hat", after="The red hat", because="b"),
            ],
            evidence_updates=[dict(id="q2", evidence=[2])],
        ),
    )
    assert "Pip hopped" in new["questions"][3]["key"] and errs == []


def test_evidence_follows_a_split_sentence():
    split = dict(
        changes=[dict(where="story", before="It was a good day.", after="It was good. It was a day.", because="split")],
        evidence_updates=[],
    )
    new, errs = stories.apply_patch(SPEC, dict(STORY), split)
    assert errs == [] and new["questions"][0]["evidence"] == [1]
    lost = dict(
        changes=[dict(where="story", before="Pip found a red hat.", after="Pip got it. It was red.", because="reword")],
        evidence_updates=[],
    )
    _new, errs = stories.apply_patch(SPEC, STORY, lost)
    assert any("evidence lost" in e for e in errs)


def test_what_models_see_hides_keys_and_private_fields():
    spec = dict(SPEC, _hidden=1)
    ctx = stories.blind_context(spec, STORY)
    assert "_hidden" not in ctx["spec"] and all("key" not in q and "evidence" not in q for q in ctx["questions"])
    assert ctx["story"] == ["[1] Pip found a red hat. [2] The hat jumped. [3] It was a good day."]
    assert stories.edit_context(spec, STORY, [dict(where="q1")])["issues"] == [dict(where="q1")]


def test_output_to_story_judge_params_and_score():
    write_item = dict(reference=dict(spec=SPEC))
    out = dict(json=dict(title="T", paragraphs=STORY["paragraphs"], questions=STORY["questions"]))
    story, errs = stories.story_of_output(write_item, out)
    assert errs == [] and story["title"] == "T"
    assert stories.story_of_output(write_item, dict(json=dict(x=1))) == (None, ["answer is not a story"])
    assert stories.story_of_output(write_item, None) == (None, ["no JSON answer"])
    jp = stories.judge_params(write_item, out)
    assert jp["preset"] == "story-judge-v5" and "key" not in jp["context"]["questions"][0]
    assert stories.judge_params(write_item, None) is None
    total, _ = stories.score_output(write_item, out)
    with_judge = dict(out, scored=dict(result=dict(json=JUDGE)))
    assert stories.score_output(write_item, with_judge)[0] != total
    assert stories.score_output(write_item, None) == (0.0, {})
    edit_item = dict(reference=dict(spec=SPEC, draft=STORY, issues=[]))
    patch = dict(
        json=dict(
            changes=[dict(where="story", before="nope", after="x", because="b")], evidence_updates=[], declined=[]
        )
    )
    assert stories.story_of_output(edit_item, patch)[1]  # rejected
    assert (
        stories.judge_params(edit_item, patch)["context"]["title"] == "The Hat"
    )  # a rejected patch is judged as the draft it leaves
    assert stories.score_output(edit_item, patch)[0] > 0
    assert stories.judge_params(dict(reference={}), dict(json=dict(changes=[]))) is None


def test_planted_faults_caught_and_false_alarms():
    judge = dict(
        answers=[dict(id="q1", choice="blue")],
        issues=[
            dict(where="story", severity="blocker", type="missing-key-fact"),
            dict(where="q2", severity="blocker", type="sound-alike"),
            dict(where="q3", severity="minor", type="ambiguous"),
        ],
    )
    planted = [
        dict(kind="missing_key_fact", where="story"),
        dict(kind="sound_alike", where="q2"),
        dict(kind="unstated_cause", where="q3"),
        dict(kind="wrong_key", where="q1", key="red", qkind="detail"),
        dict(kind="american", where="story"),
    ]
    assert stories.faults_caught(planted, judge) == (
        3,
        5,
    )  # a minor does not count; american needs an american-english or other blocker
    assert (
        stories.false_alarm(judge)
        and not stories.false_alarm(dict(issues=[dict(severity="minor")]))
        and not stories.false_alarm(None)
    )


def test_metrics_on_stories():
    item = dict(reference=dict(spec=SPEC))
    out = dict(
        json=dict(title="T", paragraphs=STORY["paragraphs"], questions=STORY["questions"]),
        scored=dict(result=dict(json=JUDGE)),
    )
    assert 0 < M.METRICS["story_total"].score(item, out, None) < 1
    assert M.METRICS["story_total"].score(item, out, "boom") == 0.0
    assert 0 < M.METRICS["story_computed"].score(item, out, None) <= 1
    assert (
        M.METRICS["story_computed"].score(item, None, None) == 0.0
        and M.METRICS["story_computed"].score(item, out, "x") == 0.0
    )
    edit = dict(reference=dict(spec=SPEC, draft=STORY, issues=[]))
    good = dict(
        json=dict(
            changes=[dict(where="story", before="It was a good day.", after="It was fun.", because="b")],
            evidence_updates=[],
        )
    )
    bad = dict(json=dict(changes=[dict(where="story", before="zzz", after="x", because="b")], evidence_updates=[]))
    assert (
        M.METRICS["patch_valid"].score(edit, good, None) is True
        and M.METRICS["patch_valid"].score(edit, bad, None) is False
    )
    assert (
        M.METRICS["patch_valid"].score(edit, None, "e") is False
        and M.METRICS["patch_valid"].score(item, out, None) is None
    )
    assert M.METRICS["story_computed"].score(edit, bad, None) > 0  # the draft stands
    fi = dict(reference=dict(planted=[dict(kind="missing_key_fact", where="story")]))
    jout = dict(json=dict(issues=[dict(where="story", severity="blocker", type="missing-key-fact")], answers=[]))
    assert M.METRICS["fault_catch"].score(fi, jout, None) == (1, 1) and M.METRICS["fault_catch"].score(
        fi, None, "e"
    ) == (0, 1)
    assert M.METRICS["fault_catch"].score(dict(reference=dict(planted=[])), jout, None) is None
    assert M.METRICS["false_alarm"].score(dict(reference=dict(planted=[])), jout, None) is True
    assert (
        M.METRICS["false_alarm"].score(dict(reference=dict(planted=[])), jout, "e") is None
        and M.METRICS["false_alarm"].score(fi, jout, None) is None
    )


def test_score_pass_params_for_stories():
    spec = type("S", (), dict(score=dict(role="judge-story", story=True, params={"max_tokens": 9})))()
    item = dict(reference=dict(spec=SPEC))
    out = dict(json=dict(title="T", paragraphs=STORY["paragraphs"], questions=STORY["questions"]))
    p = C.score_params(spec, out, item)
    assert p["preset"] == "story-judge-v5"
    assert C.score_params(spec, None, item) is None
    plain = type("S", (), dict(score=dict(role="audio-quality")))()
    assert C.score_params(plain, dict(path="/x.wav"), None)["path"] == "/x.wav"


def test_review_cases_from_strata_python():
    assert stories.sentences(["Pip ran. Then he"]) == ["Pip ran.", "Then he"]
    assert not stories.stem_ok("dogs", {"do"}) and stories.stem_ok("liked", {"like"})
    spec = dict(key_facts=[dict(id="k1", text="A red hat", must_say=["red"])])
    assert any(
        w == "story" for w, _ in stories.code_checks(spec, dict(title="", paragraphs=["A redwood tree."], questions=[]))
    )
    zero = stories.composite({"key_facts": 0.0, "length": 1.0}, None)[0]
    assert zero < stories.composite({"key_facts": 1.0, "length": 1.0}, None)[0] - 0.19
    assert "_x" not in stories.public_spec({"a": {"_x": 1, "b": 2}, "_y": 3})["a"]
    assert (
        stories.judged_scores(STORY, {"answers": [], "reading_level": None, "scores": None, "key_facts": []})[
            "evidence_stated"
        ]
        is None
    )
    assert stories.DEFAULT_SCORING["targets"]["reception_word_score"] == 0.85  # the toml is the one config
    # an American-English or long-sentence blocker on another question is not a catch for a planted story-level fault
    judge = {"issues": [{"where": "q2", "severity": "blocker", "type": "american-english"}]}
    assert stories.faults_caught([{"kind": "american", "where": "story"}], judge) == (0, 1)


def test_weights_come_from_the_toml_and_match_the_library():
    from strata_python import stories as lib

    assert stories.DEFAULT_SCORING == lib.DEFAULT_SCORING
    heavy = {**stories.DEFAULT_SCORING, "computed": {"length": 1.0}, "judged": {}}
    assert stories.composite({"key_facts": 1.0, "length": 0.5}, None, heavy)[0] == 0.5
    assert (
        stories.composite({"key_facts": 1.0, "length": 0.0}, None)[0]
        == lib.composite({"key_facts": 1.0, "length": 0.0}, None)[0]
    )


def test_a_changed_penalty_in_the_toml_changes_the_eval_composite(monkeypatch):
    comp = {"key_facts": 0.0, "length": 1.0}
    before = stories.composite(comp, None)[0]
    changed = {**stories.DEFAULT_SCORING, "gate": {**stories.DEFAULT_SCORING["gate"], "missing_key_fact_penalty": 0.0}}
    monkeypatch.setattr(stories, "DEFAULT_SCORING", changed)
    assert stories.composite(comp, None)[0] > before


def test_every_cfg_wrapper_routes_the_toml_weights(monkeypatch):
    from strata_python import stories as lib

    comp = {"key_facts": 1.0, "length": 0.0, "word_list": 1.0}
    # same as the library while the two copies agree
    assert stories.weakest(comp, None) == lib.weakest(comp, None) and stories.weakest(comp, None, k=1) == lib.weakest(
        comp, None, k=1
    )
    spec = dict(key_facts=[dict(id="k1", text="A red hat", must_say=["red"])])
    story = dict(title="T", paragraphs=["A red hat."], questions=[])
    assert (
        stories.score_candidate(spec, story, None, round=0, parent=None).total
        == lib.score_candidate(spec, story, None, round=0, parent=None).total
    )
    # and the toml wins once it changes: only `length` counts, so it is the weakest and the total is its share alone
    only_length = {**stories.DEFAULT_SCORING, "computed": {"length": 1.0}, "judged": {}}
    monkeypatch.setattr(stories, "DEFAULT_SCORING", only_length)
    assert stories.weakest(comp, None) == ["length"]
    assert (
        stories.score_candidate(spec, story, None, round=0, parent=None).total
        == stories.composite(stories.computed_scores(spec, story), None)[0]
    )
    res = stories.best_of_n(spec, story, lambda s: None, lambda s, i, w: None, n=1)
    assert res.winner.total == stories.composite(stories.computed_scores(spec, story), None)[0]


def test_sound_alike_counts_at_any_severity_but_others_need_a_blocker():
    minor = {"issues": [{"where": "q2", "severity": "minor", "type": "sound-alike", "detail": "d", "fix": "f"}]}
    assert stories.faults_caught([{"kind": "sound_alike", "where": "q2"}], minor) == (1, 1)
    minor["issues"][0]["type"] = "distractor-also-true"
    assert stories.faults_caught([{"kind": "also_true", "where": "q2"}], minor) == (0, 1)


# ---- structure checks ------------------------------------------------------------------------------------------------------------------------
HATS = {
    "paragraphs": [
        "Pip had two red hats. It was cold. So he put one on. The hat was warm. Pip felt glad under the sun."
    ]
}
GOOD = {
    "entities": [
        {"id": "pip", "kind": "character", "name": "Pip", "plural": None},
        {"id": "hat", "kind": "object", "name": "hat", "plural": "hats"},
        {"id": "sun", "kind": "object", "name": "sun", "plural": None},
    ],
    "events": [
        {"id": "e1", "action": "had", "sentence": "s1", "actor": "pip", "object": "hat", "place": None, "caption": "Pip has hats"},
        {"id": "e2", "action": "put on", "sentence": "s3", "actor": "pip", "object": "hat", "place": None, "caption": None},
        {"id": "e3", "action": "felt", "sentence": "s5", "actor": "pip", "object": None, "place": None, "caption": None},
    ],
    "facts": [{"id": "f1", "kind": "colour", "text": "The hats are red.", "must_say": ["red hats"], "evidence": ["s1"]}],
    "quantities": [{"id": "q1", "kind": "count", "entity": "hat", "value": 2, "of": None, "sentence": "s1"}],
    "relations": [
        {"id": "r1", "kind": "cause", "a": "e1", "b": "e2", "detail": None},
        {"id": "r2", "kind": "feeling", "a": "pip", "b": "e3", "detail": "glad"},
        {"id": "r3", "kind": "position", "a": "pip", "b": "sun", "detail": "under"},
    ],
    "seeds": [{"fact": "f1", "wrong": ["The hats are blue.", "The hats are green."]}],
}  # fmt: skip


def test_a_faithful_structure_passes_every_check_and_says_what_it_supports():
    _checks, problems = stories.structure_checks(HATS, GOOD)
    assert problems == []
    assert stories.structure_score(HATS, GOOD) == 1.0
    assert stories.structure_supports(GOOD) == {
        "order": True,
        "scene": True,
        "feelings": True,
        "cause": True,
        "maths": True,
        "retell": True,
    }
    assert stories.structure_sentences(HATS)[2] == {"id": "s3", "text": "So he put one on."}


def test_a_structure_is_checked_against_the_text_it_describes():
    import copy

    bad = copy.deepcopy(GOOD)
    bad["entities"].append({"id": "cat", "kind": "character", "name": "cat", "plural": None})
    bad["events"][0]["actor"] = "dog"
    bad["events"][1]["sentence"] = "s9"
    bad["facts"][0]["must_say"] = ["blue hat"]
    bad["quantities"][0]["value"] = 7
    bad["relations"][0] = {"id": "r1", "kind": "cause", "a": "e2", "b": "e1", "detail": None}
    bad["relations"][1]["detail"] = "furious"
    bad["seeds"][0]["wrong"] = ["The hats are blue."]
    problems = stories.structure_checks(HATS, bad)[1]
    for starts in ("entity", "reference", "event", "fact", "count", "cause", "feeling", "seed"):
        assert any(p.startswith(starts) for p in problems), (starts, problems)
    assert 0 < stories.structure_score(HATS, bad) < 1


def test_no_structure_scores_nothing_and_supports_nothing():
    assert stories.structure_score(HATS, None) == 0.0
    assert not any(stories.structure_supports(None).values())
    assert stories.structure_checks(HATS, {})[0][0] == ("entities", False)


def test_an_empty_reading_does_not_score_full_marks():
    empty = dict(entities=[], events=[], facts=[], quantities=[], relations=[], seeds=[])
    problems = stories.structure_checks(HATS, empty)[1]
    assert any(p.startswith("entities") for p in problems) and any(p.startswith("events") for p in problems)
    assert stories.structure_score(HATS, empty) == 0.0


def test_events_going_back_in_the_story_are_reported():
    import copy

    reading = copy.deepcopy(GOOD)
    reading["events"][1]["sentence"], reading["events"][2]["sentence"] = "s5", "s3"
    problems = [p for p in stories.structure_checks(HATS, reading)[1] if p.startswith("order")]
    assert len(problems) == 1


def test_a_reading_is_matched_against_a_hand_made_one():
    hand = dict(
        entities=["Pip", "hat", "sun"], events=[["s1", "Pip", "hat"], ["s3", "Pip", "hat"], ["s5", "Pip", None]]
    )
    assert stories.structure_match(GOOD, hand) == 1.0
    assert stories.structure_match(None, hand) == 0.0
    half = dict(GOOD, events=GOOD["events"][:1])
    assert 0 < stories.structure_match(half, hand) < 1


def test_the_structure_metrics_score_a_reading_a_failure_and_no_json():
    from stratamodels.evals import metrics as M

    item = dict(reference=dict(story=HATS, hand=dict(entities=["Pip"], events=[["s1", "Pip", "hat"]])))
    assert M.METRICS["structure_valid"].score(item, dict(json=GOOD), None) == 1.0
    assert M.METRICS["structure_valid"].score(item, dict(json=GOOD), "boom") == 0.0
    assert M.METRICS["structure_valid"].score(item, "text", None) == 0.0
    assert M.METRICS["structure_supports"].score(item, dict(json=GOOD), None) == 1.0
    assert M.METRICS["structure_supports"].score(item, "text", None) == 0
    assert M.METRICS["structure_supports"].score(item, dict(json=GOOD), "boom") == 0
    assert 0 < M.METRICS["structure_match"].score(item, dict(json=GOOD), None) < 1
    assert M.METRICS["structure_match"].score(item, dict(json=GOOD), "boom") == 0.0
    assert M.METRICS["structure_match"].score(dict(reference=dict(story=HATS)), dict(json=GOOD), None) is None


def test_a_reading_with_lists_or_objects_for_ids_scores_zero_instead_of_crashing():
    bad = {
        "entities": [{"id": ["x"], "name": "hat"}],
        "events": [{"id": {"a": 1}, "sentence": ["s1"], "actor": ["p"], "object": None}],
        "facts": [{"id": 1, "evidence": [["s1"]], "must_say": "red"}],
        "quantities": [{"entity": [1], "sentence": {}}],
        "relations": [{"a": [1], "b": {}, "kind": "cause"}, {"a": 1, "b": 2, "kind": "position", "detail": None}],
        "seeds": [{"fact": [1], "wrong": "x"}],
    }
    story = {"paragraphs": ["The hat fell."]}
    assert stories.structure_score(story, bad) == 0.0
    assert not any(stories.structure_supports(bad).values())
    assert stories.structure_match(bad, {"entities": ["hat"], "events": []}) == 0.0


def test_a_story_score_is_cached_per_judge_preset_but_other_scores_are_not(monkeypatch):
    from types import SimpleNamespace

    story, plain = SimpleNamespace(score=dict(story=True)), SimpleNamespace(score=dict(metric="x"))
    k_story, k_plain = C.score_key(story), C.score_key(plain)
    monkeypatch.setattr(stories, "JUDGE_PRESET", "story-judge-v1")
    assert C.score_key(story) != k_story and C.score_key(plain) == k_plain


def test_a_cause_and_its_effect_may_share_one_sentence():
    import copy

    one = {"paragraphs": ["The floor was wet, so Mina wiped it."]}
    reading = copy.deepcopy(GOOD)
    reading["entities"] = [{"id": "mina", "kind": "character", "name": "Mina", "plural": None}]
    reading["events"] = [
        {
            "id": "e1",
            "action": "is wet",
            "sentence": "s1",
            "actor": None,
            "object": None,
            "place": None,
            "caption": None,
        },
        {
            "id": "e2",
            "action": "wipes",
            "sentence": "s1",
            "actor": "mina",
            "object": None,
            "place": None,
            "caption": None,
        },
    ]
    reading["facts"] = [
        {"id": "f1", "kind": "what", "text": "Mina wiped it.", "must_say": ["wiped"], "evidence": ["s1"]}
    ]
    reading["quantities"] = []
    reading["relations"] = [{"id": "r1", "kind": "cause", "a": "e1", "b": "e2", "detail": None}]
    reading["seeds"] = []
    assert [p for p in stories.structure_checks(one, reading)[1] if p.startswith("cause")] == []
    reading["relations"][0] = {"id": "r1", "kind": "cause", "a": "e2", "b": "e1", "detail": None}
    assert [
        p for p in stories.structure_checks(one, reading)[1] if p.startswith("cause")
    ] == []  # same sentence either way


def test_fix_and_change_links_are_held_to_the_text():
    import copy

    two = {
        "paragraphs": [
            "The cup fell and broke.",
            "Dad mended the cup with glue.",
            "The room was dark. Then Dad switched on the light.",
        ]
    }
    reading = copy.deepcopy(GOOD)
    reading["entities"] = [
        {"id": "cup", "kind": "object", "name": "cup", "plural": None},
        {"id": "dad", "kind": "character", "name": "Dad", "plural": None},
        {"id": "room", "kind": "place", "name": "room", "plural": None},
    ]

    def ev(i, sentence, actor=None, obj=None):
        return {
            "id": i,
            "action": "x",
            "sentence": sentence,
            "actor": actor,
            "object": obj,
            "place": None,
            "caption": None,
        }

    reading["events"] = [ev("e1", "s1", None, "cup"), ev("e2", "s2", "dad", "cup"), ev("e3", "s4", "dad", None)]
    reading["facts"] = [
        {"id": "f1", "kind": "what", "text": "Dad mended the cup.", "must_say": ["mended"], "evidence": ["s2"]}
    ]
    reading["quantities"] = []
    reading["seeds"] = []
    reading["relations"] = [
        {"id": "r1", "kind": "fix", "a": "e1", "b": "e2", "detail": None},
        {"id": "r2", "kind": "change", "a": "room", "b": "e3", "detail": "dark>light"},
    ]
    problems = stories.structure_checks(two, reading)[1]
    assert [p for p in problems if p.startswith(("fix", "change"))] == []
    reading["relations"] = [
        {"id": "r1", "kind": "fix", "a": "e2", "b": "e1", "detail": None},  # the fix must come later
        {"id": "r2", "kind": "fix", "a": "e1", "b": "e1", "detail": None},
        {"id": "r3", "kind": "change", "a": "room", "b": "e3", "detail": "dark>dark"},
        {"id": "r4", "kind": "change", "a": "room", "b": "e3", "detail": "dark>purple"},  # purple is not in the story
        {"id": "r5", "kind": "change", "a": "cup", "b": "e9", "detail": "dark>light"},
    ]
    got = [p for p in stories.structure_checks(two, reading)[1] if p.startswith(("fix", "change"))]
    assert len(got) >= 5
    assert any("not an earlier event" in p for p in got)
    assert any("two different words" in p for p in got)
    assert any("not two words of the story" in p for p in got)


def test_the_structure_preset_and_its_schema_name_fix_and_change():
    from stratamodels.runtimes import llama

    prompt, schema = llama.preset("story-structure-v2")
    kinds = schema["properties"]["relations"]["items"]["properties"]["kind"]["enum"]
    assert {"fix", "change"} <= set(kinds)
    assert 'A "change" is' in prompt and '"dark>light"' in prompt and "LATER event" in prompt


def test_a_pronoun_and_a_species_belong_to_a_character_and_the_pronoun_is_he_she_or_they():
    import copy

    ok = copy.deepcopy(GOOD)
    ok["entities"][0].update(pronoun="she", species="hen")
    assert not [p for p in stories.structure_checks(HATS, ok)[1] if "pronoun" in p or "species" in p]
    bad = copy.deepcopy(GOOD)
    bad["entities"][0]["pronoun"] = "it"
    bad["entities"][1].update(pronoun="he", species="hat")
    bad["entities"][2]["species"] = ""
    problems = stories.structure_checks(HATS, bad)[1]
    assert any("the species ''" in p for p in problems)
    assert any("the pronoun 'it'" in p for p in problems)
    assert any("'hat' is not a character" in p for p in problems)
    # the preset asks for both fields; the schema leaves the pronoun a string (an enum with null is refused by the Claude
    # structured-output schema check) and structure_checks holds it to he, she, they
    from stratamodels.runtimes import llama

    prompt, schema = llama.preset("story-structure-v2")
    props = schema["properties"]["entities"]["items"]["properties"]
    assert props["pronoun"]["type"] == ["string", "null"] and "enum" not in props["pronoun"] and "species" in props
    assert '"pronoun"' in prompt and '"species"' in prompt
