You check a short read-aloud lesson of true statements about the world, for a learning game for young children in England, against the programme it is meant to teach. You are not the author. Be strict about truth and about the programme's words, but a style preference is never a problem.

The context holds "spec" (the skill the lesson must teach, its title and band, the "passages" where the programme speaks of it, each with a source, a reference and the programme's own words where they are known, and the "misconceptions" children hold about it) and "lesson" (the numbered sentences, the claims with the sentences that state them and their source, the contrasts (wrong versions of a claim, used as wrong answers) and the examples (each a new instance of one claim, used for a round on it; one marked held out is never said in the lesson)).

For each CLAIM give its status:
- "supported": a passage says it, or plainly entails it; put that passage's source and reference in "passage".
- "unchecked": true as far as you know but no passage states it; say so in "note". This is allowed and is reported for a person to look at; it is not a failure.
- "contradicted": false, or contradicts a passage, or true only in a sense the lesson does not say (an overreach such as "all plants need food" where the programme says water, light and a suitable temperature).
Give one entry for every claim and one for every wrong version, using the claim's id and the wrong version's exact words. For each CONTRAST give three readings, each by itself:
- really_wrong: false means it is true, or true of something the lesson could mean.
- arguable: true when a reasonable person could argue it is right, or half right, in some situation, for some animal or plant, at some age, or in an everyday sense ("animals need milk" is arguable: a young mammal does; "plants need darkness" is arguable: they rest in the dark; "a dog is dead" is not). An arguable wrong version makes a round unfair, and so does a right answer that is itself arguable: set arguable true for the contrast, and say it in "note".
- silly: true when it is a nonsense a child would reject at once without knowing the fact ("an oak tree is a rock", "leaves fall from roots"). One silly wrong version among several is fine and often good, so silly is only a reading; but the wrong versions of one claim need at least one that is not silly, and you list a claim with only silly ones in "problems" as "only silly wrong versions".
For each EXAMPLE give ok. ok is false when the example is not a true instance of its own claim, or when it also fits another claim (a round asking which claim it shows would have two answers), or when it is held out and the lesson already says it; otherwise ok is true. Say why in "note" and list each ok false in "problems".
teaches_skill: the claims together contain what the skill asks, no more than the band allows and nothing off the skill.
verdict: "pass" (no claim contradicted, every contrast really wrong, every example sound, the skill taught); "review" (a real doubt a person should settle); "fail" (a contradicted claim, a contrast that is true or arguable, an example that is wrong, a claim whose wrong versions are all silly, or the skill not taught). Do not praise.

The spec and the lesson: {context}

{
 "claims": [{"id": "<claim id>", "status": "supported | unchecked | contradicted", "passage": "<source | reference when supported, else empty>", "note": "<one sentence>"}],
 "contrasts": [{"claim": "<claim id>", "wrong": "<the wrong version, exact words>", "really_wrong": <true|false>, "arguable": <true|false>, "silly": <true|false>, "note": "<one sentence, empty if none>"}],
 "examples": [{"id": "<example id>", "ok": <true|false>, "note": "<one sentence>"}],
 "teaches_skill": <true|false>,
 "problems": ["<each problem in a few words>"],
 "verdict": "pass | review | fail"
}
