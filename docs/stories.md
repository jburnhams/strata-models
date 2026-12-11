# Stories: write-story, edit-story, judge-story

Short early-years read-aloud stories with listening questions. Three roles, all JSON in and out, run through the presets in
`src/stratamodels/runtimes/presets/story-*-v*.md` (the chosen version is the role's `preset` param in `models.toml`). The design of the
exercises themselves (round types, matrix, spec block) lives in learning-research `exercises/stories/`.

| Role | Does | Input `context` | Answer |
|---|---|---|---|
| `write-story` | writes a story to a spec | the spec block (brief, key facts with `must_say` phrases, reading level, British English, limits, item types, required skills) | title, paragraphs, questions (key, evidence sentences) |
| `judge-story` | reads the story blind (does not see keys), answers each question, and lists issues with a severity | spec + story + questions without keys | answers, key-fact check, reading-level estimate, 1-5 scores, issues |
| `edit-story` | fixes the issues with a minimal patch | spec + story + issues + the weakest scored categories | changes (where, before, after, because), evidence updates, declined |

The verdict is derived in code, never taken from the model: a story passes when no issue is a blocker.

## Scoring (`src/stratamodels/story_scoring.toml`, code in `stratamodels/stories.py`)

One composite in 0..1 from two halves, weights in the config file only:

- **Computed (0.50):** key facts and required phrases present (0.20), sentence/paragraph/choice length limits (0.08), word-list coverage (0.07),
  required skills present (0.08), distractor form and sound-alikes (0.05), British English (0.02).
- **Judged (0.50), from a fixed judge reading:** blind answers match the keys, evidence stated outright, reading-level fit, brief fidelity,
  narrative quality, distractor quality, listening-only fit, subject hook. A category the judge did not return is left out and the rest rescaled.
- **Gate:** a story missing a key fact loses `missing_key_fact_penalty` on top, so it cannot beat one that has them all.

The word lists (Dolch, Fry first 300, CDI, Flashtap words up to level 3, built by `scripts/evals/story_words.py` into `<data>/story/words.txt`)
are a **score only**: never a hard limit and never passed to a model. Length limits stay hard.

## Best-of-N

A caller (learning-research `tools/story_loop.py`) writes a draft, then up to N=3 edit rounds. Each round starts from the best-so-far candidate
and is told its weakest categories; every candidate is kept with its score breakdown, parent and patch; the best weighted total wins.
`apply_patch` rejects an unsafe patch (the `before` text must occur once, more than a few new words need a reviewer issue, no lost key fact,
required skill or evidence, no American spellings), and a rejected patch leaves the draft standing.

## Evals

`evals/specs/story-write.toml`, `story-edit.toml`, `story-judge.toml`; datasets built by `scripts/evals/story_write.py`, `story_edit.py`,
`story_judge.py` (and `story_words.py` for the word list). Candidates are small models only (Ember, Spark, Haiku) each with three prompt
versions, against a Sonnet baseline. Write and edit are scored by `story_total` (computed plus a fixed judge pass, Muse Ember, free; the Sonnet-judged reports are the cross-check: the `[score]`
section with `story = true`); judge by `fault_catch` (planted faults caught as blockers) with `false_alarm` (a blocker on a clean story) as
a guard. Run `./strata-models eval run story-write --candidate ember-v1` and read `eval report`. See `docs/evals.md`.
