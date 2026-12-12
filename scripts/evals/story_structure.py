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


def main(packs_dir):
    items = []
    for n, f in enumerate(sorted(glob.glob(os.path.join(packs_dir, "*.json")))):
        p = json.load(open(f))
        story = J.from_pack(p)
        numbered = [dict(n=i + 1, text=t) for i, t in enumerate(stories.sentences(story["paragraphs"]))]
        items.append(
            dict(
                id=f"{p['id']}-structure",
                input=dict(context=dict(title=story["title"], sentences=numbered)),
                reference=dict(story=story),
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
