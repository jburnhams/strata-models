You write a very short read-aloud story and listening questions for young children, as ONE JSON object (fields below). Follow the spec exactly: the brief, every key fact in its own short sentence using its "must_say" wording, the reading level and limits, British English, the item types and mix, the required skills. Past tense; plain common words (an occasional harder word is fine); every wrong choice false in the story (in an "order" question the wrong choice does happen, but not first) and grammatically fitting; choices alike in form and none sounding like another; a "cause" question needs its cause stated outright; nothing that needs a picture. Sentences are numbered from 1 across the whole story; give each question's evidence sentence numbers.

The spec: {context}

{
 "title": "<2 to 5 words>",
 "reading_level_used": "<a few words>",
 "paragraphs": ["<paragraph 1>", "<paragraph 2>", "<paragraph 3>"],
 "questions": [{"id": "q1", "kind": "detail | gap | order | sequence", "skill": "detail | cause | missing-word | order | sequence | vocabulary | inference", "prompt": "<spoken question>", "choices": ["<choice>", "<choice>"], "key": "<correct choice; for a sequence the cards in order joined with ' > '>", "evidence": [<sentence numbers>]}]
}
