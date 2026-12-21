#!/usr/bin/env python3
"""Build the real-picture corpus (v2) for the picture-match eval, as the caller JSONL `picture_match.py build --jsonl` reads.

Pool: Etch's own approved Noto pictures (small ones, so the dataset stays light). A held-out set of other Etch concepts is
the adjudicated unknowns: their pictures are not in the pool, so no known concept is right for them. A concept's second render
is the same picture mirrored and scaled a little (a different drawing of the same thing for the image modes). Query wording
for known concepts (two other names and a one-line description) comes from the `free` model group of strata-models, once,
and is saved in the JSONL: nothing else calls a model here and the result is deterministic from the saved file.

    python scripts/evals/picture_match_corpus.py --etch-json etch.json --taxonomy concepts.csv \
        --models-url http://127.0.0.1:8366 --out /tmp/picture-match-v2.jsonl [--known 340] [--unknown 80]  (the committed v2)

`etch.json` is {"items": [...GET /api/pictures rows...], "svg": {picture id: svg}} read from a running Etch; the taxonomy is
taxonomies' domains/pictures/concepts.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from xml.etree.ElementTree import fromstring as parse_xml

MAX_SVG = 6000
STOP = {"a", "an", "the", "of", "with", "and", "face", "in", "on", "man", "woman"}
SEED = 20261222


def h(text: str) -> int:
    return int(hashlib.sha256(f"{SEED}:{text}".encode()).hexdigest()[:12], 16)


def tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", name.lower()) if t not in STOP}


ALLOWED = {"svg", "g", "rect", "path", "circle", "ellipse"}  # what the eval's SVG check accepts


def plain(svg: str) -> bool:
    if any(t in svg.casefold() for t in ("<!", "<?", "&#", "href", " on")):
        return False
    try:
        return all(n.tag.rsplit("}", 1)[-1] in ALLOWED for n in parse_xml(svg).iter())  # noqa: S314
    except Exception:
        return False


def mirrored(svg: str) -> str:
    """The same picture, flipped and a little smaller: a second drawing of the concept that is not byte-identical."""
    m = re.match(r"(<svg[^>]*>)(.*)(</svg>)$", svg, re.S)
    if not m:
        raise SystemExit("unexpected svg shape")
    vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
    w = int(vb.group(1)) if vb else 128
    return f'{m.group(1)}<g transform="translate({w * 0.96:.1f} {w * 0.04:.1f}) scale(-0.92 0.92)">{m.group(2)}</g>{m.group(3)}'


def ask(url: str, names: list[str]) -> dict[str, dict[str, object]]:
    prompt = (
        "For each picture name below, give two other everyday words or short phrases a person might use for the same thing "
        "(not the name itself, not a plural of it, not a more general category) and one plain sentence describing what the "
        "picture shows without using the name. Reply with only JSON: an object keyed by the exact name, each value "
        '{"other_names": [two strings], "description": string}.\n\n' + "\n".join(f"- {n}" for n in names)
    )
    body = json.dumps({"model": "free", "messages": [{"role": "user", "content": prompt}], "max_tokens": 6000}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"content-type": "application/json"})
    last: Exception | None = None
    for _ in range(3):
        try:
            text = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                return json.loads(m.group(0))
            last = ValueError("no JSON in the answer")
        except (OSError, ValueError, KeyError) as e:
            last = e
    raise SystemExit(
        f"the model failed three times on {names[0]!r}..{names[-1]!r}: {last}; rerun to resume from the cache"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etch-json", required=True)
    ap.add_argument("--taxonomy", required=True)
    ap.add_argument("--models-url", default="http://127.0.0.1:8366")
    ap.add_argument("--out", required=True)
    ap.add_argument("--known", type=int, default=340)
    ap.add_argument("--unknown", type=int, default=80)
    ap.add_argument("--cache", help="JSON file the generated wording is read from (and saved to)")
    a = ap.parse_args()

    etch = json.load(open(a.etch_json, encoding="utf-8"))
    svgs = {int(k): v for k, v in etch["svg"].items()}
    tax = {r["name"]: r for r in csv.DictReader(open(a.taxonomy, encoding="utf-8"))}
    pool = []
    for p in etch["items"]:
        s = svgs.get(p["id"])
        row = tax.get(p["name"])
        if p["look"] != "noto" or not s or len(s) > MAX_SVG or not plain(s) or row is None or row.get("same_as_ids"):
            continue
        pool.append({"id": p["id"], "name": p["name"], "group": row["subject_group"], "svg": s})
    pool.sort(key=lambda c: h(c["name"]))
    known = pool[: a.known]
    known_tokens = set().union(*(tokens(c["name"]) for c in known))
    unknown = [c for c in pool[a.known :] if not tokens(c["name"]) & known_tokens][: a.unknown]
    if len(unknown) < a.unknown:
        sys.exit(f"only {len(unknown)} unknowns share no word with the known names; lower --unknown")

    wording: dict[str, dict[str, object]] = {}
    if a.cache and Path(a.cache).is_file():
        wording = json.load(open(a.cache, encoding="utf-8"))
    todo = [c["name"] for c in known if c["name"] not in wording]
    for i in range(0, len(todo), 25):
        batch = todo[i : i + 25]
        for name, v in ask(a.models_url, batch).items():
            wording[name] = v
        print(f"asked {i + len(batch)}/{len(todo)}", file=sys.stderr)
        if a.cache:
            json.dump(wording, open(a.cache, "w", encoding="utf-8"), indent=1, sort_keys=True)

    all_names = {c["name"].lower() for c in pool}
    used: set[str] = set()
    rows: list[dict[str, object]] = [
        {
            "record": "corpus",
            "version": "v2",
            "seed": SEED,
            "source": {
                "name": "etch-library-pictures",
                "material": "Etch's approved Noto emoji pictures (Apache-2.0) with taxonomy names; query wording written once by a free model, "
                "unknowns are other Etch concepts held out of the pool.",
                "licence": "Noto Emoji: Apache-2.0; wording CC0.",
                "etch_source_revision": "etch-library-2026-12-21",
                "source_note": "Real pictures, model-written aliases; not human adjudicated beyond the held-out unknowns.",
            },
        }
    ]
    items: list[dict[str, object]] = []
    dropped: list[str] = []
    for c in known:
        w = wording.get(c["name"]) or wording.get(c["name"].lower()) or {}
        others = [str(x).strip().lower() for x in (w.get("other_names") or []) if str(x).strip()]
        others = [x for x in dict.fromkeys(others) if x not in all_names and x != c["name"].lower() and x not in used]
        desc = str(w.get("description") or "").strip()
        if len(others) < 2 or not desc:
            dropped.append(c["name"])
            continue  # no usable wording: the concept stays out of the corpus
        used.update(others[:2])
        cid = f"etch.{c['id']}"
        split = "tune" if h(cid) % 100 < 35 else "holdout"
        rows.append(
            {
                "record": "concept",
                "concept_id": cid,
                "label": c["name"],
                "aliases": others[:2],
                "description": desc,
                "split": split,
                "renders": [{"variant": "outline", "svg": c["svg"]}, {"variant": "bold", "svg": mirrored(c["svg"])}],
            }
        )
        hard = f"visually-similar:{c['group']}"
        for n, (kind, text, variant, tag_kind) in enumerate(
            [
                ("alias", others[0], "outline", "known_combined"),
                ("description", desc, "bold", "known_combined"),
                ("alias2", others[1], "outline", "known_image"),
            ]
        ):
            base = {"concept_id": cid, "tags": {"split": split, "family": cid, "kind": tag_kind, "hard_negative": hard}}
            svg = c["svg"] if variant == "outline" else mirrored(c["svg"])
            items.append(
                {
                    **base,
                    "record": "item",
                    "item_id": f"{cid}.{kind}.{n}.{split}",
                    "query": {"text": text, "svg": svg, "image_kind": variant, "text_kind": kind},
                }
            )
    for c in unknown:
        uid = f"unknown.{c['id']}"
        split = "tune" if h(uid) % 100 < 35 else "holdout"
        rows.append(
            {
                "record": "unknown",
                "unknown_id": uid,
                "text": c["name"],
                "svg": c["svg"],
                "split": split,
                "adjudication": {
                    "known_concept": None,
                    "reviewer": "held out of the pool: its picture is not in the catalogue",
                },
            }
        )
        for kind in ("combined", "image"):
            items.append(
                {
                    "record": "item",
                    "item_id": f"{uid}.{kind}",
                    "unknown_id": uid,
                    "tags": {"split": split, "family": uid, "kind": "unknown"},
                    "query": {"text": c["name"], "svg": c["svg"], "text_kind": "unknown", "image_kind": "outline"},
                }
            )
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in [*rows, *items]:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    if dropped:
        print(f"left out for lack of usable wording ({len(dropped)}): {', '.join(dropped)}", file=sys.stderr)
    kn = sum(1 for r in rows if r["record"] == "concept")
    print(f"{kn} known concepts, {len(unknown)} unknowns, {len(items)} items", file=sys.stderr)


if __name__ == "__main__":
    main()
