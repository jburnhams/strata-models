# Stories: write-story, edit-story, judge-story, describe-story

Short early-years read-aloud stories with listening questions. Three roles, all JSON in and out, run through the presets in
`src/stratamodels/runtimes/presets/story-*-v*.md` (a caller passes the `preset` param; v1 is the version the evals kept, and the role descriptions in `models.toml` name it). The design of the
exercises themselves (round types, matrix, spec block) lives in learning-research `exercises/stories/`.

| Role | Does | Input `context` | Answer |
|---|---|---|---|
| `write-story` | writes a story to a spec | the spec block (brief, key facts with `must_say` phrases, reading level, British English, limits, item types, required skills) | title, paragraphs, questions (key, evidence sentences) |
| `judge-story` | reads the story blind (does not see keys), answers each question, and lists issues with a severity | spec + story + questions without keys | answers, key-fact check, reading-level estimate, 1-5 scores, issues |
| `describe-story` | describes a finished story's structure sentence by sentence (the program owns the text and numbering) | the story | entities, events, states, counts, time, cause links, picturable sentences, up to three gap items (preset `story-structure-v2`); `stories.structure_checks` checks it against the text |
| `edit-story` | fixes the issues with a minimal patch | spec + story + issues + the weakest scored categories | changes (where, before, after, because), evidence updates, declined |

The verdict is derived in code, never taken from the model: a story passes when no issue is a blocker.

## Scoring (`src/stratamodels/story_scoring.toml`, code in `stratamodels/stories.py`)

The checks, score, patch validation and best-of-N loop are strata-python's `strata_python.stories` (0.7.4+), re-exported by `stratamodels/stories.py`; the eval-only parts (a candidate's output, planted faults) are here. Apps use the strata-python module directly (it carries its own built-in copy of the weights, the same values today; only `stratamodels.stories` reads `story_scoring.toml`).

One composite in 0..1 from two halves, weights in the config file (`story_scoring.toml`; here the library's copy is not used):

- **Computed (0.50):** key facts and required phrases present (0.20), sentence/paragraph/choice length limits (0.08), word-list coverage (0.07),
  required skills present (0.08), distractor form and sound-alikes (0.05), British English (0.02).
- **Judged (0.50), from a fixed judge reading:** blind answers match the keys, evidence stated outright, reading-level fit, brief fidelity,
  narrative quality, distractor quality, listening-only fit, subject hook. A category the judge did not return is left out and the rest rescaled.
- **Gate:** a story missing a key fact loses `missing_key_fact_penalty` (0.20) on top of its lost weight. That makes it very unlikely to beat one with all of them, not impossible: the best-of-N choice should also prefer candidates that keep every key fact when one exists.

The word lists (Dolch, Fry first 300, CDI, Flashtap words up to level 3, built by `scripts/evals/story_words.py` into `<data>/story/words.txt`)
are a **score only**: never a hard limit and never passed to a model. Length limits stay hard.

## Best-of-N

A caller (learning-research `tools/story_loop.py`) writes a draft, then up to N=3 edit rounds. Each round starts from the best-so-far candidate
and is told its weakest categories; every candidate is kept with its score breakdown, parent and patch; the best weighted total wins.
`apply_patch` rejects an unsafe patch (the `before` text must occur once; a split may add at most 3 new words and a reword 6; no sentence removed unless the
reviewer named the story; no lost key fact or evidence; no new code problem or American spelling), and a rejected patch leaves the draft standing.
It is a check on the patch, not a proof of minimality: it cannot tell a faithful reword from a larger one that stays under the limits.

## Evals

`evals/specs/story-write.toml`, `story-edit.toml`, `story-judge.toml`, `story-structure.toml`; datasets built by `scripts/evals/story_write.py`, `story_edit.py`,
`story_judge.py`, `story_structure.py` (and `story_words.py` for the word list). Candidates are small models (Ember, Spark, Haiku, and for the judge also the free OpenCode group's Iceman, glm-5.3, SubQ Savant; story-structure runs Ember, DeepSeek V4.1 Flash and Nemotron 3.5 Super, prompt v1 only) each with prompt
versions v1 to v3 (v4 for the judge and edit roles, v5 for the judge too), against a Sonnet baseline. The false-alarm guard rests on 13 clean stories, so a move of two stories (31 % to 15 %) is not evidence. Write and edit are scored by `story_total` (computed plus a fixed judge pass, Muse Ember, free; the Sonnet-judged reports are the cross-check: the `[score]`
section with `story = true`); judge by `fault_catch` (planted faults caught as blockers; a rhyming pair counts at any severity, as the prompts call it minor) with `false_alarm` (a blocker on a clean story) as
a guard. The judge dataset plants every applicable fault in each of the 13 stories (`STORY_JUDGE_FAULTS` caps it); each planted fault must be unambiguous: an also-true plant says the wrong choice in the story, a sound-alike plant passes `sounds_alike`. Prompts: v1 is the default for write and edit; the score judge pass and the recommended judge preset is **`story-judge-v5`** (`stories.JUDGE_PRESET`; on Ember, Iceman and Haiku it caught more faults than v1 and flagged no more clean stories) (v4 plus: `where` is exactly `story`, `qN` or `set`, and a question answered only by supplying an unstated reason is reported; on Ember it caught 99 % of 101 held-out planted faults against v1's 90 %, and 95 % against 85 % on the 79 it was written against; no Sonnet confirmation, as the Claude budget was spent; Jonathan chose v5 on 2026-12-12 after the Iceman and Haiku runs). v4 (judge: may report sound-alikes and long sentences, set-level check; edit: new-word cap, validate-first-time rules) did not clearly beat v1 for either role; the edit role stays on v1. Run `./strata-models eval run story-write --candidate ember-v1` and read `eval report`. See `docs/evals.md`.

## What a story carries

A story's sentences and their ids (`s1`, `s2`, ...) are the program's (`stories.structure_sentences`); the `describe-story` role (preset `story-structure-v2`, `max_tokens` 6000; its model runs Haiku at low effort) returns JSON in the shape of `strata_python.stories.model`, to put into a `Story` with the sentences, title and level: `entities` (id, kind character|object|place, name, plural), `events` (id, action, sentence id, actor, object, place, caption), `facts` (id, kind, text, must_say, evidence), `quantities` (id, kind, entity, value, of, sentence), `relations` (id, kind cause|feeling|position|contains, a, b, detail) and `seeds` (fact, wrong answers). Code checks every reading against the text (`stories.structure_checks`): at least one entity and one event, every entity named in the story, every reference declared, events in story order, a stated number equal to the number said, evidence sentences and must-say words in the story, cause links only forward to a sentence saying "because" or "so", feeling and position words in the story, wrong answers two different ones. The score is the share passed (`structure_valid`); it measures consistency with the text, not correctness, so `structure_match` also compares with hand-made readings of four stories.

## Round support is computed

`stories.structure_supports` says which round kinds a reading can feed, with no model, by the rules of `strata_python.stories.supports` for the kinds a reading alone decides: **order** needs events in three different sentences, **scene** a position (with its preposition) or contains link between two entities, **feelings** a feeling link (with its word) from an entity to an event, **cause** a cause link between two events, **maths** a quantity of an entity, **retell** a fact with must-say words. Detail and gap rounds need questions, and timed rounds word timings, so the structure reading does not decide them.

## judge-lesson (the lesson judge)

Lessons are the non-fiction sibling of stories (the strata-python package's `lessons` and `lessonspec` modules, an external dependency; the lessons are written to a spec built from the curriculum). The role `judge-lesson` (preset `lesson-judge-v1`, context `{spec, lesson}`, JSON out) checks each claim against the spec's programme passages (`supported`, `unchecked`, `contradicted`), each wrong version (`really_wrong`), each example (`ok` is false when it is not a true instance of its own claim, also fits another claim, or is held out but already said) and whether the lesson teaches the skill. One entry per claim and per wrong version is required; the caller (strata-agent's lesson task) decides pass from the flags and the full coverage, never from `verdict` alone. First pick Sonnet 5.5, unmeasured: compare candidates on real lessons before trusting a cheaper one (a lesson eval is left for the first batch; planted faults were judged unrepresentative, so the check is a person reading the claims the judge calls unchecked).
