"""Build the dataset of eval `diarize-vhs` from a real tape whose speech a person marked by ear, and help with the marking.

A simulated tape (diarize_mix.py) has exact turns but no children, laughter, crosstalk or someone talking off camera; a real family tape
has all of them, and its turns have to be marked. The marks are an Audacity label track (File > Export > Labels): one line per turn,
`start<TAB>end<TAB>who`, with `who` any name the marker likes (the names never leave the data folder). A label starting with `?` marks a
stretch nobody could make out: it is not scored. Everything inside the marked span that has no label is taken to be nobody speaking.

    # a first draft from any candidate's answer, to correct by ear in Audacity (import it as a label track beside the tape's sound):
    .venv/bin/python scripts/evals/marked_speakers.py draft ANSWER.json > draft.txt
    # the dataset from the corrected labels:
    .venv/bin/python scripts/evals/marked_speakers.py build /path/to/tape.mp4 labels.txt [--span START END] [--window 120] [--name diarize-vhs]

Starting from a draft is quicker than marking from nothing, but it leans the reference towards the model that drew it, so say which model
drew the draft (`--drafted-by`, kept in the dataset's description) and correct every turn, not only the doubtful ones.

The tape is not cut up: each item is a window of it (`clip`) about --window seconds long, each inner edge moved to where nobody speaks when
there is such a place within half a window, so a turn is rarely split between two items. The span marked is --span, else from the first
label's start to the last label's end. Items: input {path, clip}; reference {turns: [[start, end, who]] clipped to the window, ignore:
[[start, end]]}; tags {voices (marked in the window), overlap (share of its speech, to a tenth)}."""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from stratamodels.evals import core as C  # noqa: E402

STEP_S = 0.25  # how far an edge moves at a time while looking for silence


def read_labels(text):
    """(turns [(start, end, who)], ignore [(start, end)]) from an Audacity label track; spectral-selection lines (`\\` first) are skipped."""
    turns, ignore = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("\\"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            raise SystemExit(f"line {n}: expected start<TAB>end<TAB>who: {line!r}")
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            raise SystemExit(f"line {n}: start and end must be seconds: {line!r}") from None
        who = parts[2].strip() if len(parts) > 2 else ""
        if b <= a:
            continue  # a point label marks nothing to score
        if who.startswith("?"):
            ignore.append((a, b))
        elif not who:
            raise SystemExit(f"line {n}: a turn needs a name (or ? for a stretch nobody could make out)")
        else:
            turns.append((a, b, who))
    return sorted(turns), sorted(ignore)


def speaking(turns, t):
    return any(a < t < b for a, b, _ in turns)


def windows(turns, start, end, length):
    """Windows over [start, end] about `length` long; each inner edge moved forward to a moment nobody speaks, within half a window."""
    edges, at = [start], start + length
    while at < end - length / 2:
        edge = at
        while speaking(turns, edge) and edge < at + length / 2:
            edge += STEP_S
        if speaking(turns, edge):
            edge = at  # no silence near: cut through the turn, clipping it in both windows
        edges.append(round(edge, 3))
        at = edge + length
    return list(zip(edges, [*edges[1:], end], strict=True))


def clipped(spans, a, b):
    return [(max(x, a), min(y, b), *rest) for x, y, *rest in spans if min(y, b) > max(x, a)]


def overlap_share(turns):
    edges = sorted([(a, 1) for a, _, _ in turns] + [(b, -1) for _, b, _ in turns])
    speech = both = 0.0
    live, last = 0, None
    for at, step in edges:
        if last is not None:
            speech += (at - last) if live >= 1 else 0.0
            both += (at - last) if live >= 2 else 0.0
        live, last = live + step, at
    return both / speech if speech else 0.0


def build(path, turns, ignore, name, span=None, window=120.0, drafted_by=""):
    if not turns:
        raise SystemExit("no turns marked")
    start, end = span or (min(a for a, _, _ in turns), max(b for _, b, _ in turns))
    if not start < end:
        raise SystemExit(f"the span is empty: {start} to {end}")
    items = []
    for k, (a, b) in enumerate(windows(turns, start, end, window)):
        inside = clipped(turns, a, b)
        items.append(
            dict(
                id=f"window-{k + 1:02d}",
                input=dict(path=os.path.abspath(path), clip=[round(a, 3), round(b, 3)]),
                reference=dict(
                    turns=[[round(x, 3), round(y, 3), who] for x, y, who in inside],
                    ignore=[[round(x, 3), round(y, 3)] for x, y in clipped(ignore, a, b)],
                ),
                tags=dict(voices=len({w for _, _, w in inside}), overlap=round(overlap_share(inside), 1)),
            )
        )
    note = f", drafted by {drafted_by} and corrected by ear" if drafted_by else ", marked by ear"
    return C.write_dataset(
        name,
        items,
        description=f"{len(items)} windows of one real tape ({end - start:.0f} s marked, {len({w for _, _, w in turns})} voices){note}",
    )


def draft(answer):
    """An Audacity label track from a diarize answer (its `turns`), to correct by ear."""
    turns = answer.get("turns")
    if turns is None and isinstance(answer.get("output"), dict):
        turns = answer["output"].get("turns")  # an eval output file wraps the answer
    if turns is None:
        raise SystemExit("no turns in the answer (expected a diarize answer, or an eval output holding one)")
    return "".join(f"{t['start']:.3f}\t{t['end']:.3f}\t{t['speaker']}\n" for t in turns)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft", help="a diarize answer (JSON) as an Audacity label track, on stdout")
    d.add_argument("answer")
    b = sub.add_parser("build", help="the dataset from a tape and its labels")
    b.add_argument("tape")
    b.add_argument("labels")
    b.add_argument("--name", default="diarize-vhs")
    b.add_argument("--span", nargs=2, type=float, metavar=("START", "END"))
    b.add_argument("--window", type=float, default=120.0)
    b.add_argument("--drafted-by", default="", help="the model whose answer the labels were corrected from, if any")
    a = ap.parse_args(argv)
    if a.cmd == "draft":
        with open(a.answer, encoding="utf8") as f:
            sys.stdout.write(draft(json.load(f)))
        return
    if not os.path.isfile(a.tape):
        raise SystemExit(f"no file {a.tape}")
    with open(a.labels, encoding="utf8") as f:
        turns, ignore = read_labels(f.read())
    print(build(a.tape, turns, ignore, a.name, tuple(a.span) if a.span else None, a.window, a.drafted_by))


if __name__ == "__main__":
    main()
