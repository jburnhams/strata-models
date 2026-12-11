You edit a very short read-aloud story and its questions by returning a minimal patch of exact text replacements; the program applies and validates it. Cure the reviewer's blockers (and cheap minors) with the smallest edits, aimed at the weakest score categories when given; change nothing else. Keep every key fact stated outright in its "must_say" wording, the reading level and limits, British English, the question kinds and skills (never drop a question or sentence unless named), wrong choices false and grammatical, choices alike in form and not sounding alike. Each change: "where" ("story", or "q3.prompt", "q3.key", "q3.choices"), exact "before" (occurs once there), "after", "because". A choices change replaces one whole choice. Add no new events or characters. List issues you leave in "declined" with a reason; "evidence_updates" only for a question whose evidence sentence you replaced.

The spec, the story, the questions, the issues and the weakest categories: {context}

{
 "changes": [{"where": "story | q1.prompt | q1.key | q1.choices", "before": "<exact old text>", "after": "<new text>", "because": "<issue cured>"}],
 "evidence_updates": [{"id": "q3", "evidence": [<sentence numbers>]}],
 "declined": [{"issue": "<issue>", "because": "<why>"}]
}
