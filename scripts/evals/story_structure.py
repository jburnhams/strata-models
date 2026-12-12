"""Build the `story-structure` dataset: the finished story packs (learning-research exercises/stories/packs/*.json), each as the numbered sentences a
model is asked to describe (events, states, counts, time order, cause links, gap items). There is no reference answer: the readings are scored by
stories.structure_checks against the text itself (every sentence described once, every entity declared and said, counts equal to the number
said, time never going back, cause links only forward and only where the sentence says because or so, gap answers words of their sentence).
    python scripts/evals/story_structure.py [PACKS_DIR]"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import story_data as D
import story_judge as J

from stratamodels import stories
from stratamodels.evals import core as C

# Hand-made readings of four stories (by the author of this eval, from the sentences alone): entity names and (sentence, actor, object) events, to
# tell readings apart that all pass the code checks. Only what the sentences say, as a child would draw it.
HAND = {
    "hen-seed": dict(
        entities=["Hen", "Duck", "seed", "pot", "water", "shoot"],
        events=[
            ["s1", "Hen", "seed"],
            ["s2", "Duck", "water"],
            ["s3", "Duck", "seed"],
            ["s4", "shoot", None],
            ["s6", "Hen", "Duck"],
        ],
    ),
    "pigs-washing": dict(
        entities=["pig", "sheet", "sock", "basket", "wind", "cap"],
        events=[
            ["s1", "pig", "sheet"],
            ["s2", "pig", "sock"],
            ["s3", "pig", None],
            ["s4", "pig", "basket"],
            ["s5", "wind", "cap"],
            ["s6", "pig", "cap"],
        ],
    ),
    "parcel-gate": dict(
        entities=["Nell", "Duck", "parcel", "bench", "bag", "gate", "bell"],
        events=[
            ["s1", "Nell", "parcel"],
            ["s2", "Duck", "bag"],
            ["s3", "Nell", None],
            ["s4", "Nell", "parcel"],
            ["s5", "Nell", "bell"],
            ["s6", "Duck", None],
            ["s7", "Duck", "bell"],
        ],
    ),
    "button-bed": dict(
        entities=["Jo", "Button", "mouse", "bed", "shoebox", "sock", "blanket", "squeak", "cheese"],
        events=[["s2", "Jo", "bed"], ["s5", "Jo", "Button"], ["s6", "Jo", "squeak"], ["s7", "Jo", "cheese"]],
    ),
}


def main(packs_dir):
    items = []
    for n, f in enumerate(sorted(glob.glob(os.path.join(packs_dir, "*.json")))):
        p = json.load(open(f))
        story = J.from_pack(p)
        numbered = stories.structure_sentences(story)
        items.append(
            dict(
                id=f"{p['id']}-structure",
                input=dict(context=dict(title=story["title"], sentences=numbered)),
                reference=dict(story=story, **({"hand": HAND[p["id"]]} if p["id"] in HAND else {})),
                tags=dict(story=p["id"], held_out=n % 4 == 3, sentences=len(numbered)),
            )
        )
    ds = C.write_dataset(
        "story-structure",
        items,
        description="Finished stories as numbered sentences, to be described as structure (entities, events, states, counts, time, cause links, gap items); scored by code against the text, no reference",
    )
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(D.LR, "exercises/stories/packs"))
