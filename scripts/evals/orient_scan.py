"""Build the dataset `orient-scan` (eval decide-orient): upright pictures and book pages turned by a known angle, as strata-scan sees a sideways or upside-down scan.

    uv run python scripts/evals/orient_scan.py --data DIR [--photos 60] [--plates 30] [--seed 20261211]

Sources (all upright): the camera previews of `photos-described-120`, pictures of `image-kind`, and the book pages of `ocr-pages`, `ocr-hard` and
`page-layout`. Each is made at 0, 90, 180 and 270 degrees clockwise with ffmpeg (a longest side of 1024 px, as strata-scan's preview), and the item says
the clockwise turn that makes it upright again (reference.cw: a picture turned 90 clockwise needs 270). strata-scan's two prompts (orient.py) are in
the item (`prompt`, for the vision-language baseline) beside the same question as a decide request (`state`, `questions`). Writes DIR/evals/datasets/orient-scan.jsonl
and the turned pictures under DIR/evals/images/orient-scan/. Labels are free, so there is no hand labelling; handwritten photo backs are not covered."""

import argparse
import json
import os
import random
import subprocess

PAGE_PROMPT = (
    "Look at this scanned document page. Which clockwise rotation (0, 90, 180, or 270 degrees) makes the text "
    "right-side up and readable? Answer with ONLY a single number: 0, 90, 180, or 270."
)
PHOTO_PROMPT = (
    "Look at this scanned photograph or handwritten photograph back. Which clockwise rotation (0, 90, 180, or 270 degrees) "
    "makes the photograph or handwriting right-side up? Answer with ONLY a single number: 0, 90, 180, or 270."
)
FILTERS = {0: "null", 90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}
TOP_OPTIONS = [
    {"id": "top", "label": "the top of the scene is at the top edge: the picture is the right way up"},
    {
        "id": "right",
        "label": "the top of the scene is at the right edge: the picture is turned a quarter turn clockwise",
    },
    {"id": "bottom", "label": "the top of the scene is at the bottom edge: the picture is upside down"},
    {
        "id": "left",
        "label": "the top of the scene is at the left edge: the picture is turned a quarter turn anticlockwise",
    },
]
TOP_QUESTION = "Look at where the top of the scene is now: where is the sky, the top of the page or the top of the head? Is the picture the right way up, or is it turned so that the top of the scene is at another edge?"
OPTIONS = [
    {"id": str(a), "label": f"turn {a} degrees clockwise" if a else "already upright: no turn"}
    for a in (0, 90, 180, 270)
]


def items(path):
    return [json.loads(x) for x in open(path, encoding="utf8") if x.strip() and not x.startswith("#")]


def turn(src, dst, angle):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    vf = f"scale='if(gt(iw,ih),min(1024,iw),-2)':'if(gt(iw,ih),-2,min(1024,ih))',{FILTERS[angle]}"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", vf, "-frames:v", "1", "-update", "1", dst], check=True
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the data folder (STRATAMODELS_DATA)")
    ap.add_argument("--photos", type=int, default=60)
    ap.add_argument("--plates", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()
    ev = os.path.join(a.data, "evals")
    rng = random.Random(a.seed)

    def pick(name, n):
        rows = [r for r in items(os.path.join(ev, "datasets", name + ".jsonl")) if os.path.isfile(r["input"]["image"])]
        rng.shuffle(rows)
        return rows[:n] if n else rows

    sources = [("photo", r) for r in pick("photos-described-120", a.photos)] + [
        ("photo", r) for r in pick("image-kind", a.plates)
    ]
    sources += [("page", r) for n in ("ocr-pages", "ocr-hard", "page-layout") for r in pick(n, 0)]
    seen, unique = set(), []
    for kind, r in sources:  # the page datasets share pages (the same id in two of them): one each
        if (kind, r["id"]) not in seen:
            seen.add((kind, r["id"]))
            unique.append((kind, r))
    sources = unique
    rng.shuffle(sources)  # a sample (`items = N` of a spec) then holds photos, plates and pages alike
    out = os.path.join(ev, "datasets", "orient-scan.jsonl")
    n = 0
    with open(out, "w", encoding="utf8") as f:
        f.write(
            f"# {len(sources)} upright pictures and pages, each turned 0, 90, 180 and 270 degrees clockwise (scripts/evals/orient_scan.py), seed {a.seed}\n"
        )
        for kind, r in sources:
            ins = PAGE_PROMPT if kind == "page" else PHOTO_PROMPT
            q = ins.split(" Answer with ONLY")[0] + " Pick the turn."
            for angle in (0, 90, 180, 270):
                iid = f"{kind}-{r['id']}-r{angle}"
                dst = os.path.join(ev, "images", "orient-scan", f"{iid}.jpg")
                turn(r["input"]["image"], dst, angle)
                row = dict(
                    id=iid,
                    input=dict(
                        image=dst,
                        prompt=ins,
                        state=f"A scanned {'document page' if kind == 'page' else 'photograph or handwritten photograph back'}, as it came off the scanner.",
                        questions=dict(turn=dict(type="choice", instructions=q, options=OPTIONS)),
                    ),
                    reference=dict(cw=(360 - angle) % 360, shown=angle),
                    tags=dict(kind=kind, shown=angle, source=r["id"]),
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} items -> {out}")
    # the same pictures asked another way (dataset orient-scan-top): where the top of the scene is now, which a model sees, instead of which clockwise
    # turn puts it right, which it must work out: the first run confused the two quarter turns (docs evals/2026-12-11-decide-orient.md)
    top = os.path.join(ev, "datasets", "orient-scan-top.jsonl")
    with open(out, encoding="utf8") as f, open(top, "w", encoding="utf8") as g:
        for line in f:
            if line.startswith("#"):
                g.write(line.rstrip() + "; questions: where is the top of the scene now\n")
                continue
            row = json.loads(line)
            row["input"]["questions"] = dict(turn=dict(type="choice", instructions=TOP_QUESTION, options=TOP_OPTIONS))
            g.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
