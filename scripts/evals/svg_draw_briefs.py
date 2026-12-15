"""Build the eval dataset `svg-draw-briefs`: words for a whole picture, taken from strata-agent's diagram brief corpus
(strata-agent `docs/diagram-briefs/`, public: counting ducks, a water cycle, a gingerbread scene, a heart, a castle village...), one item per brief:
input {prompt, width, height}, reference {}, tags {tier, kind (diagram | illustration)}.

The prompt is what strata-agent hands a specialist model for the whole brief (`specialist.brief_prompt`): the title and what each element is,
with no labels and no sizes (these models draw text badly, and the labels are the agent's to place). `kind` is a hand sort: briefs whose
subject is a scene or a creature are `illustration`, those that are mostly labelled parts, arrows or numbers are `diagram`.

    uv run python scripts/evals/svg_draw_briefs.py --briefs ~/code/github/strata-agent/docs/diagram-briefs/corpus
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from stratamodels.evals import core as C

# briefs about a scene, a character or a creature (the rest are diagrams: parts, flows, scales, tables)
ILLUSTRATION = {
    "t1-count-the-ducks", "t1-fox-and-moon", "t1-three-little-houses", "t2-bear-hunt-map", "t2-goldilocks-bears", "t3-gingerbread-scene",
    "t4-enchanted-forest-scene", "t5-castle-village-panorama", "hen-and-barn",
}  # fmt: skip


def prompt(brief):
    parts = [brief["title"].strip().rstrip(".") + "."]
    parts += [f"{e['what'].strip().rstrip('.')}." for e in brief.get("elements", [])]
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--briefs", required=True, help="strata-agent's corpus folder (t1-*.json ...) or the folder above it"
    )
    a = ap.parse_args()
    items = []
    for root, _dirs, files in os.walk(a.briefs):
        for name in sorted(files):
            m = re.match(r"^(t(\d)-[\w-]+|hen-and-barn)\.json$", name)
            if not m:
                continue
            with open(os.path.join(root, name), encoding="utf8") as f:
                brief = json.load(f)
            stem = m.group(1)
            items.append(
                dict(
                    id=stem,
                    input=dict(
                        prompt=prompt(brief), width=int(brief.get("width", 800)), height=int(brief.get("height", 600))
                    ),
                    reference={},
                    tags=dict(tier=int(m.group(2) or 1), kind="illustration" if stem in ILLUSTRATION else "diagram"),
                )
            )
    if not items:
        raise SystemExit(f"no briefs under {a.briefs}")
    random.Random(20261215).shuffle(items)  # a fixed shuffle, so a candidate on the first N items has a fair sample
    ds = C.write_dataset(
        "svg-draw-briefs",
        items,
        description=f"{len(items)} picture briefs of strata-agent's diagram corpus as words for a text-to-SVG model (no labels, no sizes)",
    )
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main()
