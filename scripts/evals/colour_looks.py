"""Build the colour-transfer dataset: footage, a reference still with a look on it, and the footage with that look put on directly (the answer).

    .venv/bin/python scripts/evals/colour_looks.py /path/to/clean --name colour-looks [--frames 3] [--size 480]

The folder is the same as for colour_shots.py (clean pictures and clips, sub-folders named for the content). Each source i, for each look in
`evals.colour.LOOKS`, makes one item: the footage is source i's clean frames (optionally spoiled like a tape, `--tape`), the reference is the
frames of the NEXT source (i + 1, wrapping) with the look put on, and the truth is source i's clean frames with the same look. So the reference is
a different scene with the same look, as in real use (a still of another place, graded the way the footage should be), and the answer is known.
At least two sources are needed. `--tape` also spoils the footage in the `tape` way of colour_shots.py and the truth stays clean-with-look, so a
candidate must undo the tape's cast and apply the look in one cube (the render's own fix would do the first half; leave it off to measure the
transfer alone).

Item: input {source: [frame files], reference: [frame files]}, reference {truth: [frame files], look}, tags {kind: the look, content, source}."""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import colour_shots as S  # noqa: E402

from stratamodels import settings  # noqa: E402
from stratamodels.evals import colour as K  # noqa: E402
from stratamodels.evals import core as C  # noqa: E402


def build(folder: str, name: str, count: int = 3, size: int = 480, tape: bool = False):
    media = os.path.join(settings.data_dir(), "evals", "media", name)
    os.makedirs(media, exist_ok=True)
    found = S.sources(folder)
    if len(found) < 2:
        raise SystemExit("colour-transfer needs at least two sources: the reference is another source's frames")
    clean = {sid: S.frames_of(path, count, size) for sid, path, _ in found}
    items = []
    for i, (sid, _, content) in enumerate(found):
        other = found[(i + 1) % len(found)][0]
        footage = clean[sid]
        if tape:
            footage = [K.degrade(f, **S.KINDS["tape"]) for f in footage]
        src_paths = [
            S.save(os.path.join(media, f"{sid}-src{'-tape' if tape else ''}-{k}.png"), f) for k, f in enumerate(footage)
        ]
        for look in K.LOOKS:
            ref = [
                S.save(os.path.join(media, f"{other}-ref-{look}-{k}.png"), K.apply_look(f, look))
                for k, f in enumerate(clean[other])
            ]
            truth = [
                S.save(os.path.join(media, f"{sid}-truth-{look}-{k}.png"), K.apply_look(f, look))
                for k, f in enumerate(clean[sid])
            ]
            items.append(
                dict(
                    id=f"{sid}-{look}",
                    input=dict(
                        source=[os.path.abspath(p) for p in src_paths], reference=[os.path.abspath(p) for p in ref]
                    ),
                    reference=dict(truth=[os.path.abspath(p) for p in truth], look=look, reference_source=other),
                    tags=dict(kind=look, content=content or "other", source=sid),
                )
            )
    return C.write_dataset(
        name,
        items,
        description=f"{len(items)} footage-and-reference pairs: {len(found)} sources, each given {len(K.LOOKS)} looks by another source's frames, from {os.path.basename(os.path.abspath(folder))}",
    )


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("folder")
    a.add_argument("--name", required=True)
    a.add_argument("--frames", type=int, default=3)
    a.add_argument("--size", type=int, default=480)
    a.add_argument("--tape", action="store_true", help="spoil the footage like a tape too")
    o = a.parse_args(argv)
    ds = build(o.folder, o.name, o.frames, o.size, o.tape)
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main()
