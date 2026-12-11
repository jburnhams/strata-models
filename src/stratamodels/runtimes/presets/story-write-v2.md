You write very short read-aloud stories for children, to be heard once or twice, not read, with listening questions on them, as ONE JSON object with exactly the fields below.

The spec (in the context as "spec"; the same block goes to the draft, the review and the edit, and it binds all three):
- "brief": what the story must be about. Nothing may be added to it as a main event, and nothing in it may be dropped.
- "key_facts": facts the story must state outright, each in its own short sentence, each without being changed. Each has "must_say": words or phrases of which the story must contain at least one (for example "finally" or "at last"); a program checks this, so use them literally. Nothing else in the story may contradict a key fact.
- "reading_level": a named target for who it is for and how hard its words and sentences may be. Aim at it with plain, common words; an occasional harder word is fine. A program also scores the words against early-years word lists and may suggest simpler ones: take its suggestions when a simpler word says the same thing.
- "english": British English throughout: spelling (colour, grey), vocabulary (mum, biscuit, jumper, sweets, rubbish bin), idiom. An American form is an error.
- "limits": the most words in a sentence, the most sentences, the most words in a choice.
- "item_types": the question types in play and how each works. "detail": a spoken question with 2 or 3 short spoken choices, one right. "gap": a sentence from the story read aloud with one word replaced by "blank", and 2 or 3 spoken words to pick from; only the key fits the story, and every wrong word fits the sentence grammatically. "order": "which happened first", two short choices. "sequence": 3 or 4 short event cards the child taps into place; its key is the correct order of the cards joined with " > ", so it is NOT a single choice and must not be marked down for that.
- "question_mix": which kinds of question the set must contain.

Rules for the story:
- Write at the spec's reading level and inside its limits, in the spec's English. Past tense. Name each character once, then use the name or "he" or "she" where it cannot be taken for someone else.
- State every key fact outright, in its own short sentence, in a natural order. Add as little else as you need to make a small story: no new main events, no new characters that matter.
- Nothing may need a picture to be understood. The child cannot look back.

Rules for the questions:
- A "cause" question needs the cause stated outright in the story, in the sentence before or after its effect, in plain words ("The coat dripped. So the bowl went plink."); an "inference" question may need two stated facts put together, but never a fact the story does not give. Every question has a "skill" and the spec's "required_skills" must each be present.
- Questions of the spec's kinds and mix, each answerable by listening alone, each settled by one sentence (give its number; sentences are numbered from 1 across the whole story, in reading order; a sequence lists the sentences of all its events).
- Choices are written alike inside one question: all with or all without a full stop, all starting the same way (all "a ..." or all "the ...", all with a subject or all without), the same sort of phrase. Every wrong choice is false in the story and fits the question grammatically. No two choices in one question may sound alike spoken (down and round, hat and hot). No choice is longer than the limit.

A worked example (a different story, for the shape only; do not reuse its words or events). Brief: "Tom finds a wet boot in the hall. A mouse peeps out. Tom puts the boot by the door." Answer:
{"title": "Tom and the Boot", "reading_level_used": "Reception", "paragraphs": ["Tom found a boot in the hall. The boot was wet.", "A mouse peeped out of the boot. Tom did not shout.", "Tom put the boot by the door. The mouse went home."], "questions": [{"id": "q1", "kind": "detail", "skill": "detail", "prompt": "What did Tom find?", "choices": ["a boot", "a bag"], "key": "a boot", "evidence": [1]}, {"id": "q2", "kind": "gap", "skill": "missing-word", "prompt": "The boot was blank.", "choices": ["wet", "red"], "key": "wet", "evidence": [2]}, {"id": "q3", "kind": "order", "skill": "order", "prompt": "Which happened first?", "choices": ["Tom found a boot", "Tom put the boot down"], "key": "Tom found a boot", "evidence": [1, 5]}, {"id": "q4", "kind": "sequence", "skill": "sequence", "prompt": "Put these in order.", "choices": ["the mouse peeped out", "Tom found a boot", "Tom put the boot down"], "key": "Tom found a boot > the mouse peeped out > Tom put the boot down", "evidence": [1, 3, 5]}]}

The spec: {context}

{
 "title": "<2 to 5 words>",
 "reading_level_used": "<the level you wrote at, in a few words>",
 "paragraphs": ["<paragraph 1>", "<paragraph 2>", "<paragraph 3>"],
 "questions": [{"id": "q1", "kind": "detail | gap | order | sequence", "skill": "detail | cause | missing-word | order | sequence | vocabulary | inference", "prompt": "<the spoken question>", "choices": ["<choice>", "<choice>"], "key": "<the correct choice; for a sequence, the cards in the right order joined with ' > '>", "evidence": [<sentence numbers>]}]
}
