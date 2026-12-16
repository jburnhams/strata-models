"""Build the eval `diagram-arms-blind` from a folder of drawings exported by strata-agent (`strata-agent diagram-export`): people judge, blind and
in pairs, the drawings of the same brief made by a specialist text-to-SVG model alone, by strata-agent's author agent alone, and by the agent
started from a specialist's drawing, with the brief's whole spec beside the pictures.

    strata-agent diagram-export --experiment NAME ... --corpus <strata-agent>/docs/diagram-briefs/corpus --out EXPORT
    uv run python scripts/evals/diagram_arms_blind.py --export EXPORT

Writes the dataset (one item per brief: input.prompt the title and intent, input.context the spec as text: what to draw, labels, how the
pieces relate, what a judge should look for), and for each arm folder `<data>/evals/recorded/diagram-arms-<arm>.jsonl`, the records the `recorded`
runtime replays (keyed by the item's prompt), with the SVG and PNG copied under `<data>/generated/recorded/diagram-arms/<arm>/`. A brief an arm
has no drawing for has no record, which counts against that arm. The models and candidates are in models.toml and evals/specs/diagram-arms-blind.toml."""

import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from stratamodels import settings
from stratamodels.evals import core as C

SHAPES = re.compile(r"<(path|rect|circle|ellipse|polygon|polyline|line|text)\b")  # as the svg-draw runtime counts them


def spec_text(brief):
    """The brief's spec as the plain text a judge reads beside the pictures."""
    spec = brief.get("spec") or {}
    out = [f"{brief['title']}  ({brief.get('width', 800)} x {brief.get('height', 600)})"]
    if spec.get("intent"):
        out.append(f"Intent: {spec['intent']}")
    for fact in spec.get("facts") or []:
        out.append(f"Fact: {fact}")
    if brief.get("elements"):
        out.append("Draw:")
        out += [f"  - {e['id']}: {e['what']}" for e in brief["elements"]]
    if brief.get("labels"):
        out.append("Labels: " + "; ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in brief["labels"]))
    if brief.get("relations"):
        out.append("Arrangement:")
        out += [f"  - {r['a']} {str(r['relation']).replace('_', ' ')} {r['b']}" for r in brief["relations"]]
    if brief.get("requirements"):
        out.append("Requirements:")
        out += [f"  - {r}" for r in brief["requirements"]]
    if spec.get("checks"):
        out.append("A judge looks for:")
        out += [f"  - {c['look_for']} (fails if: {c['fail_if']})" for c in spec["checks"]]
    return "\n".join(out)


def slug(arm):
    """An arm label as a file name: `agent+omnisvg-4b` (the agent started from that model's drawing) is `agent-from-omnisvg-4b`."""
    return arm.replace("+", "-from-")


def arm_records(export, arm, drawings, briefs, data):
    """The records of one arm: {key (the item's prompt): output}, copying its files under the data folder."""
    dest = os.path.join(data, "generated", "recorded", "diagram-arms", slug(arm))
    os.makedirs(dest, exist_ok=True)
    records = {}
    for d in drawings:
        stem = d["brief"]
        svg_in, png_in = (os.path.join(export, arm, f"{stem}.{ext}") for ext in ("svg", "png"))
        if not (os.path.isfile(svg_in) and os.path.isfile(png_in)):
            continue
        svg_out, png_out = (os.path.join(dest, f"{stem}.{ext}") for ext in ("svg", "png"))
        shutil.copyfile(svg_in, svg_out)
        shutil.copyfile(png_in, png_out)
        text = open(svg_out, encoding="utf8").read()
        shapes = len(SHAPES.findall(text))
        complete = text.rstrip().endswith("</svg>")
        records[prompt(briefs[stem])] = dict(
            out=svg_out,
            path=png_out,
            svg=text,
            valid=shapes > 0
            and complete,  # as the svg-draw runtime reports them: a drawing with no shape, or cut off, is not usable
            complete=complete,
            shapes=shapes,
            seconds=float(d["seconds"])
            if isinstance(d.get("seconds"), int | float)
            else None,  # unknown is not instant
            fidelity=d.get("fidelity"),
            width=int(briefs[stem].get("width", 800)),
            height=int(briefs[stem].get("height", 600)),
        )
    return records


def prompt(brief):
    return brief["title"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--export",
        required=True,
        help="the folder `strata-agent diagram-export` wrote (manifest.json and a folder per arm)",
    )
    a = ap.parse_args()
    with open(os.path.join(a.export, "manifest.json"), encoding="utf8") as f:
        manifest = json.load(f)
    briefs = manifest["briefs"]
    data = settings.data_dir()
    arms = {}
    for d in manifest["drawings"]:
        arms.setdefault(d["arm"], []).append(d)
    os.makedirs(os.path.join(data, "evals", "recorded"), exist_ok=True)
    for arm, drawings in sorted(arms.items()):
        records = arm_records(a.export, arm, drawings, briefs, data)
        path = os.path.join(data, "evals", "recorded", f"diagram-arms-{slug(arm)}.jsonl")
        with open(path, "w", encoding="utf8") as f:
            for key, output in records.items():
                f.write(json.dumps({"key": key, "output": output}, ensure_ascii=False) + "\n")
        print(f"{arm}: {len(records)} drawings")
    items = []
    for stem, brief in sorted(briefs.items()):
        m = re.match(r"^t(\d)-", stem)
        items.append(
            dict(
                id=stem,
                input=dict(
                    prompt=prompt(brief),
                    context=spec_text(brief),
                    width=int(brief.get("width", 800)),
                    height=int(brief.get("height", 600)),
                ),
                reference={},
                tags=dict(tier=int(m.group(1)) if m else 1),
            )
        )
    ds = C.write_dataset(
        "diagram-arms-blind",
        items,
        description=f"{len(items)} diagram briefs, with each brief's spec as context, drawn by specialists, the agent, and the agent from a specialist's drawing",
    )
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main()
