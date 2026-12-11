"""Build the `story-write` dataset: one item per story brief (the 13 trial stories plus held-out briefs), input = the spec the model gets
(`context`), reference = the full spec the checks use.   python scripts/evals/story_write.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import story_data as D

from stratamodels.evals import core as C


def main():
    m, specs = D.all_specs()
    items = []
    for sid, (st, held) in specs.items():
        items.append(
            dict(
                id=sid,
                input=dict(context=m.spec_for(st, False)),
                reference=dict(spec=D.ref_spec(m, st)),
                tags=dict(level=st["level"], held_out=held, skills=",".join(st.get("skills", []))),
            )
        )
    ds = C.write_dataset(
        "story-write",
        items,
        description="Story briefs with key facts, required wording, level and item types: 13 trial stories and held-out briefs",
    )
    print(f"{len(ds.items)} briefs, version {ds.version}")


if __name__ == "__main__":
    main()
