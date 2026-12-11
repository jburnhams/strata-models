"""Build the `story-edit` dataset from story-loop run records (out*.json written by story_loop.py): every state of a story that went to an
edit (the story, the issues the judge and code gave it, its weakest score categories). Held out: every fourth item.
    python scripts/evals/story_edit.py RUN.json [RUN.json ...]"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import story_data as D

from stratamodels import stories
from stratamodels.evals import core as C


def weakest(spec, story, judge, n=3):
    comp = stories.computed_scores(spec, story)
    jud = stories.judged_scores(story, judge)
    cfg = stories.config()
    deficits = []
    for group, vals in (("computed", comp), ("judged", jud)):
        for k, w in cfg[group].items():
            v = vals.get(k)
            if v is not None:
                deficits.append((w * (1 - v), k, round(v, 2)))
    return [dict(category=k, score=v) for d, k, v in sorted(deficits, reverse=True)[:n] if d > 0]


def main(paths):
    m, specs = D.all_specs()
    files = [f for p in paths for f in sorted(glob.glob(p)) if not f.endswith(".pack.json")]
    items = []
    for fi, f in enumerate(files):
        run = json.load(open(f))
        sid = run["id"]
        if sid not in specs:
            continue
        st = specs[sid][0]
        spec = D.ref_spec(m, st)
        for n, r in enumerate(run["run"]["rounds"]):
            if not r.get("edits"):
                continue
            issues = [i for i in r["judge"]["issues"] if i["severity"] == "blocker"] or r["judge"]["issues"]
            ctx = stories.edit_context(spec, r["story"], issues)
            ctx["weakest"] = weakest(spec, r["story"], r["judge"])
            items.append(
                dict(
                    id=f"{sid}-g{fi}-r{n + 1}",
                    input=dict(context=ctx),
                    reference=dict(spec=spec, draft=r["story"], issues=issues),
                    tags=dict(story=sid, round=n + 1, level=st["level"]),
                )
            )
    if not items:
        raise SystemExit("no edit rounds found in the run records: not overwriting the dataset")
    for i, it in enumerate(items):
        it["tags"]["held_out"] = i % 4 == 3
    ds = C.write_dataset(
        "story-edit",
        items,
        description="Stored story drafts with the issues a judge and the code found, for the edit-story role",
    )
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main(sys.argv[1:])
