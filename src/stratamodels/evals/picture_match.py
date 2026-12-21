"""Versioned picture/concept retrieval: synthetic seed corpus and evaluation adapter.

The small authored corpus is NOT an Etch library export or a remote-quality benchmark. Every SVG is
inline, deterministic and shape-only; its content hash is pinned in the manifest and eval spec. All
model scores come from explicitly requested free local strata-models roles. Thresholds are fitted once
from concept-disjoint tune rows, then frozen for holdout. Etch's unmeasured 0.3 is not a sentinel or
production decision.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import fromstring as parse_xml

import numpy as np

from stratamodels.evals import stats as Stats

SCHEMA_VERSION = 1
MANIFEST_SCHEMA = "picture-match-manifest-v1"
MODES = {"text", "image", "combined"}
SEED = 20261221
RENDER_PX = 256
SOURCE = {
    "name": "etch-concepts-synthetic",
    "version": "v1",
    "material": "Authored small synthetic SVG seed/adjudication set; not an Etch deployment export.",
    "etch_source_revision": "014c8c8d2c28a94a697edd2a694ef8e4d3341629",
    "source_note": "Concept-level benchmark seed. No Etch asset library or private deployment detail copied; draft 0.3 not adopted.",
    "licence": "CC0-1.0 for authored text/drawings; independent Etch source material is not copied.",
}
CONCEPTS = [
    dict(
        concept_id="bat.animal",
        label="bat",
        aliases=["flying fox", "chiropteran"],
        description="A small winged mammal with outstretched webbed wings.",
    ),
    dict(
        concept_id="bat.sport",
        label="bat",
        aliases=["baseball bat", "cricket bat"],
        description="A rounded wooden club used to strike a ball in sport.",
    ),
    dict(
        concept_id="crane.bird",
        label="crane",
        aliases=["wading bird", "long-necked bird"],
        description="A tall wading bird with long legs and a long curved neck.",
    ),
    dict(
        concept_id="crane.machine",
        label="crane",
        aliases=["lifting crane", "tower crane"],
        description="A construction machine with a lattice boom, cables and a lifting hook.",
    ),
    dict(
        concept_id="palm.tree",
        label="palm",
        aliases=["palm tree", "coconut palm"],
        description="A tropical tree with a tall trunk and broad fan-like fronds.",
    ),
    dict(
        concept_id="palm.hand",
        label="palm",
        aliases=["palm of hand", "open hand"],
        description="The open inner surface of a human hand, showing five fingers.",
    ),
    dict(
        concept_id="organ.instrument",
        label="organ",
        aliases=["pipe organ", "keyboard organ"],
        description="A musical instrument with rows of pipes and a keyboard.",
    ),
    dict(
        concept_id="organ.body",
        label="organ",
        aliases=["body organ", "lungs"],
        description="Paired lungs and airways, internal organs of the human body.",
    ),
    dict(
        concept_id="club.society",
        label="club",
        aliases=["social club", "club members"],
        description="A group of people meeting as members of a social association.",
    ),
    dict(
        concept_id="club.weapon",
        label="club",
        aliases=["wooden club", "cudgel"],
        description="A heavy wooden striking weapon with a broad rounded end.",
    ),
    dict(
        concept_id="nail.metal",
        label="nail",
        aliases=["iron nail", "metal spike"],
        description="A straight pointed metal fastener with a flat wide head.",
    ),
    dict(
        concept_id="needle.sewing",
        label="needle",
        aliases=["sewing needle", "thread and needle"],
        description="A slender sewing implement with a sharp point, an eye and thread.",
    ),
]
SHAPES = {
    "bat.animal": '<path d="M 24 68 Q 50 30 74 62 L 99 42 L 104 75 Q 128 96 152 75 L 157 42 L 182 62 Q 206 30 232 68 Q 207 67 195 116 L 169 93 Q 154 118 128 130 Q 102 118 87 93 L 61 116 Q 49 67 24 68 Z"/><circle cx="115" cy="75" r="4"/><circle cx="141" cy="75" r="4"/>',
    "bat.sport": '<path d="M 48 201 L 67 214 L 187 94 Q 221 48 202 35 Q 183 22 146 66 Z"/><path d="M 37 221 L 54 204"/><circle cx="182" cy="184" r="24"/>',
    "crane.bird": '<path d="M 54 181 Q 53 128 91 132 Q 136 144 123 92 Q 116 60 144 47 Q 159 40 167 58 L 195 64 L 165 74 Q 149 70 149 95 Q 169 150 117 174 Z"/><path d="M 96 175 L 92 221 M 116 174 L 125 221 M 84 221 L 98 221 M 74 152 Q 108 116 118 156"/>',
    "crane.machine": '<path d="M 75 221 L 75 65 M 75 5 L 36 90 M 75 91 L 165 47 M 75 118 L 137 54 M 75 148 L 108 62 M 56 221 L 94 221"/><path d="M 53 166 L 96 166 L 96 220 L 53 220 Z M 191 40 L 191 163 Q 191 189 172 181 Q 164 173 177 165"/><path d="M 45 182 L 17 182 L 17 206 L 45 206 Z"/>',
    "palm.tree": '<path d="M 113 229 Q 128 163 125 83 M 140 229 Q 128 162 125 83 M 125 83 Q 51 65 31 106 Q 80 81 125 83 M 125 83 Q 70 10 67 35 Q 102 49 125 83 M 125 83 Q 127 10 146 23 Q 150 48 125 83 M 125 83 Q 198 22 205 51 Q 177 68 125 83 M 125 83 Q 209 96 229 122 Q 170 105 125 83"/><circle cx="116" cy="87" r="9"/><circle cx="136" cy="91" r="9"/>',
    "palm.hand": '<path d="M 67 226 L 61 157 L 28 111 Q 21 98 30 92 Q 38 86 47 97 L 76 126 L 69 49 Q 68 29 82 29 Q 94 29 96 46 L 100 98 L 100 31 Q 100 16 113 16 Q 127 16 128 32 L 128 99 L 130 41 Q 131 24 144 27 Q 155 30 156 45 L 154 107 Q 165 50 177 55 Q 188 61 183 78 L 177 146 Q 172 181 151 205 L 153 226 Z"/><path d="M 68 226 L 152 226 M 95 139 Q 123 154 153 137 M 92 168 Q 122 184 147 166"/>',
    "organ.instrument": '<path d="M 40 213 L 216 213 L 216 226 L 40 226 Z M 53 109 L 207 109 L 207 191 L 53 191 Z M 65 112 L 65 65 L 81 65 L 81 112 M 89 112 L 89 44 L 105 44 L 105 112 M 113 112 L 113 27 L 129 27 L 129 112 M 137 112 L 137 44 L 165 44 L 165 112 M 181 112 L 181 82 L 195 82 L 195 112"/><rect x="71" y="164" width="117" height="17"/><path d="M 86 164 L 86 181 M 101 164 L 101 181 M 116 164 L 116 181 M 131 164 L 131 181 M 146 164 L 146 181 M 161 164 L 161 181 M 176 164 L 176 181"/>',
    "organ.body": '<path d="M 103 60 Q 58 37 40 77 Q 20 115 40 176 Q 51 214 86 188 L 99 153 L 98 101 L 91 92 L 91 69 Z M 125 60 Q 171 37 190 77 Q 210 115 190 176 Q 180 214 144 188 L 131 153 L 132 101 L 140 69 Z"/><path d="M 114 23 L 114 116 L 88 141 M 114 116 L 140 141 M 98 26 L 130 26 M 104 44 L 125 44 M 47 93 Q 73 88 88 107 M 181 93 Q 156 88 141 107"/>',
    "club.society": '<circle cx="128" cy="59" r="24"/><circle cx="54" cy="96" r="20"/><circle cx="202" cy="96" r="20"/><path d="M 89 153 Q 90 96 128 96 Q 166 96 167 153 L 167 190 L 89 190 Z M 19 168 Q 20 126 54 126 Q 84 126 86 162 L 82 190 L 19 190 Z M 170 162 Q 172 126 202 126 Q 236 126 237 168 L 237 190 L 174 190 Z M 83 209 L 173 209 M 83 226 L 173 226"/>',
    "club.weapon": '<path d="M 46 224 Q 27 212 39 193 L 138 67 Q 135 19 166 20 Q 198 9 212 41 Q 236 58 211 86 Q 216 117 181 126 L 69 214 Q 58 232 46 224 Z M 138 67 Q 162 78 181 126 M 46 195 L 69 214 M 164 37 L 172 58 M 191 31 L 195 51 M 184 87 L 202 94"/>',
    "nail.metal": '<path d="M 69 42 L 190 42 L 190 63 L 69 63 Z M 84 64 L 173 64 L 161 219 L 146 235 L 131 221 L 115 65 Z M 137 82 L 160 82 M 138 97 L 158 97 M 77 28 L 181 28"/>',
    "needle.sewing": '<path d="M 53 213 Q 19 207 31 185 L 186 29 Q 199 15 210 23 Q 221 35 208 48 L 71 204 Q 62 214 53 213 Z"/><ellipse cx="196" cy="39" rx="5" ry="12" transform="rotate(42 196 39)"/><path d="M 55 194 Q 30 146 70 108 M 94 84 L 82 57"/>',
}
UNKNOWN_SVGS = {
    "telescope": '<path d="M 61 85 L 166 42 L 188 100 L 85 137 Z M 155 48 L 181 37 L 200 94 L 173 105 M 113 117 L 75 221 M 113 117 L 160 221 M 113 117 L 116 221 M 97 137 L 130 137"/><circle cx="116" cy="131" r="13"/>',
    "umbrella": '<path d="M 21 115 Q 66 11 128 24 Q 209 29 235 115 Q 207 96 182 115 Q 155 96 128 115 Q 101 96 74 115 Q 47 96 21 115 Z M 128 25 L 128 204 Q 129 232 155 226 Q 175 219 163 202 M 128 16 L 128 25 M 74 115 Q 83 44 128 24 M 182 115 Q 174 44 128 24"/>',
    "saxophone": '<path d="M 87 39 Q 96 19 117 39 L 145 61 L 160 49 Q 139 155 184 188 Q 232 171 208 127 L 173 142 Q 182 148 169 162 Q 142 199 110 172 Q 90 154 84 127 L 59 57 Z M 92 65 L 109 61 M 97 83 L 114 78 M 101 101 L 119 96 M 106 119 L 125 113 M 113 138 L 131 130"/>',
    "bicycle": '<circle cx="63" cy="167" r="48"/><circle cx="193" cy="167" r="48"/><path d="M 63 167 L 112 105 L 137 167 Z M 63 167 L 137 167 L 175 96 L 193 167 M 96 102 L 127 102 M 167 91 L 188 91 M 174 97 L 164 78 M 137 167 L 155 137 M 103 106 L 93 85 L 76 85"/>',
}


class PictureMatchError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode() if not isinstance(value, bytes) else value).hexdigest()


def checked_svg(text: Any) -> Any:
    """Parse only bounded, shape-only SVG; reject DTD/entity expansion before ElementTree sees it."""
    if not isinstance(text, str) or not text.startswith("<svg") or len(text.encode()) > 100_000:
        raise PictureMatchError("bounded inline SVG required")
    if any(token in text.casefold() for token in ("<!", "<?", "&#")):
        raise PictureMatchError("SVG declarations, comments and entities are not allowed")
    try:
        root = parse_xml(text)  # noqa: S314 -- bounded above; DTD, entities and processing instructions rejected
    except Exception as error:
        raise PictureMatchError(f"invalid inline SVG: {error}") from error
    allowed = {"svg", "g", "rect", "path", "circle", "ellipse"}
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] not in allowed:
            raise PictureMatchError("SVG must contain only shape elements")
        if any(key.rsplit("}", 1)[-1].casefold().startswith("on") or "href" in key.casefold() for key in node.attrib):
            raise PictureMatchError("SVG scripts and external references are not allowed")
    return root


def safe_svg(kind: str, bold: bool = False) -> str:
    if kind not in SHAPES and kind not in UNKNOWN_SVGS:
        raise PictureMatchError(f"unknown synthetic drawing {kind}")
    stroke, dx = (9, 3) if bold else (5, 0)
    text = f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256"><rect width="256" height="256" fill="white"/><g transform="translate({dx} 0)" fill="none" stroke="black" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{(SHAPES | UNKNOWN_SVGS)[kind]}</g></svg>'
    root = checked_svg(text)
    if any(e.tag.rsplit("}", 1)[-1] not in {"svg", "g", "rect", "path", "circle", "ellipse"} for e in root.iter()):
        raise PictureMatchError("seed SVG contains a disallowed element")
    return text


def split_concepts(ids: list[str], seed: int) -> dict[str, str]:
    if len(ids) != len(set(ids)) or len(ids) < 4:
        raise PictureMatchError("at least four distinct concepts are required")
    tune = min(len(ids) - 2, max(2, round(len(ids) * 0.35)))
    chosen = set(sorted(ids, key=lambda cid: sha(f"{seed}:{cid}"))[:tune])
    return {cid: ("tune" if cid in chosen else "holdout") for cid in ids}


def make_corpus(definitions: list[dict[str, Any]] | None = None, seed: int = SEED) -> dict[str, Any]:
    rows = definitions if definitions is not None else CONCEPTS
    splits = split_concepts([str(c["concept_id"]) for c in rows], seed)
    concepts = []
    for c in sorted(rows, key=lambda c: c["concept_id"]):
        cid = c["concept_id"]
        if not str(c.get("label", "")).strip() or not str(c.get("description", "")).strip():
            raise PictureMatchError("concept needs label and description")
        renders = [{"variant": v, "svg": safe_svg(c.get("drawing", cid), v == "bold")} for v in ("outline", "bold")]
        for r in renders:
            r["sha256"] = sha(r["svg"].encode())
        row = dict(
            concept_id=cid,
            label=str(c["label"]).strip(),
            aliases=list(c.get("aliases", [])),
            description=str(c["description"]).strip(),
            split=splits[cid],
            renders=renders,
        )
        row["source_sha256"] = sha(row)
        concepts.append(row)
    unknowns = []
    for n, kind in enumerate(("telescope", "umbrella", "saxophone", "bicycle")):
        row = dict(
            unknown_id=f"unknown.{kind}",
            text=f"A drawing of a {kind}",
            svg=safe_svg(kind),
            split="tune" if n < 2 else "holdout",
            adjudication={"known_concept": None, "reviewer": "authored control: no known concept matches"},
        )
        row["source_sha256"] = sha(row)
        unknowns.append(row)
    return dict(schema_version=SCHEMA_VERSION, seed=seed, source=SOURCE, concepts=concepts, unknowns=unknowns)


def tags_for(cid: str) -> str:
    prefix = cid.split(".", 1)[0]
    return ("ambiguous-sense:" if prefix in {"bat", "crane", "palm", "organ", "club"} else "visually-similar:") + prefix


def build_items(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    """A concept split partitions all its aliases/images; the pinned catalogue is shared by both cohorts.

    Every concept is an eligible negative on holdout (trimming to only holdout concepts would inflate
    retrieval). A query's exact SVG is excluded from its pooled references. Tune examples are emitted
    only for tune concepts. Labels ambiguous between senses are not duplicated across those senses.
    """
    concepts = sorted(corpus["concepts"], key=lambda c: c["concept_id"])
    index = {c["concept_id"]: i for i, c in enumerate(concepts)}
    items: list[dict[str, Any]] = []
    for c in concepts:
        cid, split = c["concept_id"], c["split"]
        images = {r["variant"]: r for r in c["renders"]}
        aliases = list(c["aliases"])
        # Identical query construction on both cohorts: no split-identifying wording.
        # Hard-negative labels stay ambiguous deliberately, but aliases/descriptions and
        # all query renders are disjoint between tune and holdout.
        # One common item shape feeds all three candidate modalities. The third query
        # uses the second alias when a candidate selects text, and its render otherwise.
        queries = [("alias", aliases[0], "outline"), ("description", c["description"], "bold")]
        for n, (kind, text, variant) in enumerate(queries):
            query = {"text": text, "svg": images[variant]["svg"], "image_kind": variant, "text_kind": kind}
            items.append(
                dict(
                    id=f"{cid}.{kind}.combined.{n}.{split}",
                    input={"query": query, "split": split},
                    reference={"answer": index[cid], "concept_id": cid},
                    tags={"split": split, "family": cid, "kind": "known_combined", "hard_negative": tags_for(cid)},
                )
            )
        variant, text = "outline", aliases[1] if len(aliases) > 1 else str(c["label"])
        query = {"text": text, "svg": images[variant]["svg"], "image_kind": variant, "text_kind": "alias"}
        items.append(
            dict(
                id=f"{cid}.image.{variant}.{split}",
                input={"query": query, "split": split},
                reference={"answer": index[cid], "concept_id": cid},
                tags={"split": split, "family": cid, "kind": "known_image", "hard_negative": tags_for(cid)},
            )
        )
    for u in corpus.get("unknowns", []):
        for kind, query in (
            ("combined", {"text": u["text"], "svg": u["svg"], "text_kind": "unknown", "image_kind": "outline"}),
            ("image", {"text": u["text"], "svg": u["svg"], "text_kind": "unknown", "image_kind": "outline"}),
        ):
            items.append(
                dict(
                    id=f"{u['unknown_id']}.{kind}",
                    input={"query": query, "split": u["split"]},
                    reference={"answer": None, "unknown_id": u["unknown_id"], "adjudication": u["adjudication"]},
                    tags={"split": u["split"], "family": u["unknown_id"], "kind": "unknown", "adjudicated": True},
                )
            )
    validate_items(items, corpus)
    return items


def no_leaking_concepts(concepts: list[dict[str, Any]]) -> list[str]:
    errors, seen = [], {}
    for c in concepts:
        # The short label is deliberately shared by hard-negative senses. It is a
        # catalogue label, not a query, so do not confuse that ambiguity with leakage.
        for value in [c.get("concept_id"), *(c.get("aliases") or [])]:
            key = str(value).casefold()
            if key in seen and seen[key] != c.get("split"):
                errors.append(f"concept/alias leaks across splits: {value}")
            seen[key] = c.get("split")
        for r in c.get("renders") or []:
            key = str(r.get("sha256"))
            if key in seen and seen[key] != c.get("split"):
                errors.append(f"image variant leaks across splits: {c.get('concept_id')}")
            seen[key] = c.get("split")
    return errors


def validate_corpus(corpus: dict[str, Any]) -> None:
    if not isinstance(corpus, dict) or corpus.get("schema_version") != SCHEMA_VERSION:
        raise PictureMatchError(f"corpus schema must be {SCHEMA_VERSION}")
    if isinstance(seed := corpus.get("seed"), bool) or not isinstance(seed, int):
        raise PictureMatchError("corpus seed must be an integer")
    rows = corpus.get("concepts")
    if not isinstance(rows, list) or len(rows) < 4 or not all(isinstance(c, dict) for c in rows):
        raise PictureMatchError("at least four concept records are required")
    errors = no_leaking_concepts(rows)
    if errors:
        raise PictureMatchError("; ".join(errors))
    ids = set()
    for c in rows:
        cid = c.get("concept_id")
        if not isinstance(cid, str) or not cid or cid in ids:
            raise PictureMatchError("concept ids must be unique non-empty strings")
        ids.add(cid)
        if (
            c.get("split") not in {"tune", "holdout"}
            or not isinstance(c.get("label"), str)
            or not isinstance(c.get("aliases"), list)
            or not all(isinstance(a, str) for a in c["aliases"])
            or not isinstance(c.get("description"), str)
            or not c["description"].strip()
        ):
            raise PictureMatchError(f"{cid}: invalid split/label/aliases/description")
        if not isinstance(c.get("renders"), list) or not c["renders"]:
            raise PictureMatchError(f"{cid}: no SVG variants")
        for r in c["renders"]:
            if not isinstance(r, dict) or sha(str(r.get("svg", "")).encode()) != r.get("sha256"):
                raise PictureMatchError(f"{cid}: SVG hash mismatch")
            checked_svg(r["svg"])
    for row in [*rows, *(corpus.get("unknowns") or [])]:
        if not isinstance(row, dict):
            raise PictureMatchError("unknown and concept rows must be objects")
        clean = {k: v for k, v in row.items() if k != "source_sha256"}
        if sha(clean) != row.get("source_sha256"):
            raise PictureMatchError(f"{row.get('concept_id', row.get('unknown_id'))}: source hash mismatch")
    for split in ("tune", "holdout"):
        if sum(c["split"] == split for c in rows) < 2:
            raise PictureMatchError("both cohorts need at least two concepts")
    for u in corpus.get("unknowns") or []:
        if (
            not isinstance(u.get("adjudication"), dict)
            or u["adjudication"].get("known_concept") is not None
            or u.get("split") not in {"tune", "holdout"}
            or not isinstance(u.get("svg"), str)
        ):
            raise PictureMatchError("unknown controls need explicit adjudication, null target, SVG and split")


def validate_item(row: dict[str, Any]) -> dict[str, Any]:
    import copy

    item = copy.deepcopy(row)
    if not isinstance(item.get("id"), str) or not item["id"] or not re.fullmatch(r"[A-Za-z0-9_.:+#@/-]+", item["id"]):
        raise PictureMatchError("item needs a safe non-empty id")
    inp, tags, ref = item.get("input"), item.get("tags") or {}, item.get("reference") or {}
    if (
        not isinstance(inp, dict)
        or not isinstance(inp.get("query"), dict)
        or not (inp["query"].get("text") or inp["query"].get("svg"))
    ):
        raise PictureMatchError(f"{item['id']}: query needs text and/or SVG")
    if (
        tags.get("split") not in {"tune", "holdout"}
        or not tags.get("family")
        or inp.get("split", tags["split"]) != tags["split"]
    ):
        raise PictureMatchError(f"{item['id']}: missing/contradictory split/family")
    if tags.get("kind") == "unknown":
        if (
            ref.get("answer") is not None
            or ref.get("query") is not None
            or not isinstance(ref.get("adjudication"), dict)
            or ref["adjudication"].get("known_concept") is not None
        ):
            raise PictureMatchError(f"{item['id']}: unknown is not adjudicated or has a target")
    elif isinstance(ref.get("answer"), bool) or not isinstance(ref.get("answer"), int) or ref["answer"] < 0:
        raise PictureMatchError(f"{item['id']}: known row needs a corpus index")
    return item


def validate_items(items: list[dict[str, Any]], corpus: dict[str, Any]) -> None:
    rows = sorted(corpus["concepts"], key=lambda c: c["concept_id"])
    by_id = {c["concept_id"]: c["split"] for c in rows}
    ids: set[str] = set()
    for raw in items:
        item = validate_item(raw)
        if item["id"] in ids:
            raise PictureMatchError(f"duplicate query id: {item['id']}")
        ids.add(item["id"])
        tags, ref = item["tags"], item["reference"]
        if tags["kind"] == "unknown":
            continue
        target = ref["answer"]
        if (
            target >= len(rows)
            or tags["family"] != rows[target]["concept_id"]
            or ref.get("concept_id") not in {None, tags["family"]}
            or by_id[tags["family"]] != tags["split"]
        ):
            raise PictureMatchError(f"{item['id']}: concept/target/split mismatch")
    if not all(
        {r["tags"]["split"] for r in items if r["tags"]["kind"] == "unknown"} >= {"tune", "holdout"} for _ in [0]
    ):
        raise PictureMatchError("unknown controls required in both cohorts")
    held_out = {
        (key, i["input"]["query"].get(key))
        for i in items
        if i["tags"]["split"] == "holdout"
        for key in ("text", "svg")
        if i["input"]["query"].get(key) is not None
    }
    for query in (r["input"]["query"] for r in items if r["tags"]["split"] == "tune"):
        for key in ("text", "svg"):
            if query.get(key) is not None and (key, query.get(key)) in held_out:
                raise PictureMatchError(f"tune query {key} used in holdout")


def build_manifest(corpus: dict[str, Any], dataset: list[dict[str, Any]]) -> tuple[bytes, dict[str, Any]]:
    validate_corpus(corpus)
    raw = ("\n".join(canonical(x) for x in dataset) + "\n").encode()
    source_sha = sha(corpus)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "dataset": "picture-match",
        "dataset_sha256": sha(raw),
        "corpus": corpus,
        "corpus_sha256": source_sha,
        "source_sha256": source_sha,
        "seed": corpus["seed"],
        "source_snapshot": sha(canonical(dataset)),
        "n_items": len(dataset),
        "n_known": sum(i["reference"]["answer"] is not None for i in dataset),
        "n_unknown": sum(i["tags"]["kind"] == "unknown" for i in dataset),
        "counts_by_split": {s: sum(i["tags"]["split"] == s for i in dataset) for s in ("tune", "holdout")},
        "preregistered": {
            "unknown_far_max_tune": 0.25,
            "minimum_known_coverage_tune": 0.25,
            "weight": "fixed candidate-only text_weight; no data-derived fusion choice",
            "threshold": "highest (correct-accept + 1-FAR)/2, then coverage, highest threshold, lower margin",
            "holdout": "untouched; no fit or model choice",
            "etch_0_3": "explicitly not used",
        },
    }
    manifest["configuration_sha256"] = sha({k: v for k, v in manifest.items() if k != "configuration_sha256"})
    return raw, manifest


def build_dataset(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    # Each query includes SVG: one common item feeds image and combined comparisons; text uses only text.
    return build_items(corpus)


def write_artifacts(out: str | os.PathLike[str], corpus: dict[str, Any] | None = None) -> dict[str, Any]:
    from strata_python.files import write_bytes_atomic

    folder = Path(out)
    corpus = make_corpus() if corpus is None else corpus
    items = build_dataset(corpus)
    validate_items(items, corpus)
    raw, manifest = build_manifest(corpus, items)
    folder.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(folder / "picture-match.jsonl", raw)
    write_bytes_atomic(folder / f"corpus-{corpus['source']['version']}.json", (canonical(corpus) + "\n").encode())
    write_bytes_atomic(
        folder / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    )
    if (folder.parent / "specs").is_dir():
        write_spec(manifest, folder.parent / "specs/picture-match.toml")
    return read_manifest(folder / "manifest.json")


def read_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(path)
    if path.name != "manifest.json":
        raise PictureMatchError("manifest path must name manifest.json")
    folder, m = path.parent, json.loads(path.read_bytes())
    if m.get("schema_version") != MANIFEST_SCHEMA:
        raise PictureMatchError("unsupported manifest")
    validate_corpus(m["corpus"])
    m["corpus"] = json.loads((folder / f"corpus-{m['corpus']['source']['version']}.json").read_text(encoding="utf-8"))
    validate_corpus(m["corpus"])
    if sha(m["corpus"]) != m.get("source_sha256"):
        raise PictureMatchError("manifest corpus source SHA mismatch")
    if m.get("configuration_sha256") != sha({k: v for k, v in m.items() if k != "configuration_sha256"}):
        raise PictureMatchError("manifest configuration SHA mismatch")
    if m.get("dataset") != "picture-match":
        raise PictureMatchError("manifest configuration SHA mismatch: invalid pinned dataset")
    raw = (folder / "picture-match.jsonl").read_bytes()
    if sha(raw) != m["dataset_sha256"]:
        raise PictureMatchError("manifest configuration SHA mismatch: dataset content differs")
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    validate_items(rows, m["corpus"])
    if m.get("source_snapshot") != sha(canonical(rows)) or m.get("n_items") != len(rows):
        raise PictureMatchError("manifest snapshot does not match the pinned corpus")
    return m


def write_spec(manifest: dict[str, Any], path: str | os.PathLike[str]) -> None:
    metrics = [
        f"{s}_{m}"
        for s in ("tune", "holdout")
        for m in (
            "mrr",
            "hit_at_1",
            "hit_at_3",
            "coverage",
            "correct_accept",
            "wrong_accept",
            "false_accept",
            "abstention",
        )
    ] + ["latency_s", "cost_usd"]
    lines = [
        'name = "picture-match"',
        "question = "
        + json.dumps(
            "Free local text/image/combined retrieval on the fixed corpus "
            f"{manifest['corpus']['source'].get('name', '')} {manifest['corpus']['source'].get('version', '')}; "
            "not a production-quality or remote-quality benchmark."
        ),
        'role = "text-embed"',
        'dataset = "picture-match"',
        "metrics = " + json.dumps(metrics),
        'splits = ["tune", "holdout"]',
        "",
        "[decision]",
        'primary = "tune_mrr"',
        "degrade_accept = false",
        "min_effect = 0.02",
        'text = "Pre-registered candidate-only fixes; threshold fitted once on tune. Holdout untouched, no Etch route/threshold selection. Tune-MRR minimum effect .02, candidate order tie; threshold maximises (correct-accept + 1 - unknown FAR)/2 subject to FAR<=.25 and known coverage>=.25; ties favour coverage, high threshold then lower margin. 0.3 is NOT a production value."',
        "",
        "[decision.preregistered]",
        f'configuration_sha256 = "{manifest["configuration_sha256"]}"',
        "minimum_effect = 0.02",
        "unknown_far_max_tune = 0.25",
        "known_coverage_min_tune = 0.25",
        'b16 = "No registered ViT-B/16 in models.toml; no substitute assumed"',
        "",
    ]
    for name, model, _role, mode, weight in (
        ("bge-match", "bge-m3", "text-embed", "text", None),
        ("b32-text", "clip-vit-b-32", "image-embed", "text", None),
        ("b32-image", "clip-vit-b-32", "image-embed", "image", None),
        *[
            ("b32-combined-" + str(int(w * 100)), "clip-vit-b-32", "image-embed", "combined", w)
            for w in (0.25, 0.5, 0.75)
        ],
        ("bigG-text", "clip-vit-bigg", "image-embed", "text", None),
        ("bigG-image", "clip-vit-bigg", "image-embed", "image", None),
        *[
            ("bigG-combined-" + str(int(w * 100)), "clip-vit-bigg", "image-embed", "combined", w)
            for w in (0.25, 0.5, 0.75)
        ],
    ):
        params = {
            "picture_match_corpus": f"picture-match/corpus-{manifest['corpus']['source']['version']}.json",
            "picture_match_sha256": manifest["corpus_sha256"],
            "picture_match_mode": mode,
            "picture_match_text_weight": weight if weight is not None else 0.5,
            "picture_match_text_model": model,
            "picture_match_role": "image-embed" if mode != "text" or model != "bge-m3" else "",
        }
        p = ", ".join(f"{k} = {json.dumps(v)}" for k, v in params.items())
        lines += [
            "[[candidates]]",
            f'name = "{name}"',
            f'model = "{model}"',
            'note = "Explicit local free model; no catalogue or paid calls"',
            f"params = {{ {p} }}",
            "",
        ]
    from strata_python.files import write_bytes_atomic

    write_bytes_atomic(Path(path), "\n".join(lines).encode())


def renderer_provenance() -> dict[str, Any]:
    import importlib.util

    spec = importlib.util.find_spec("strata_python.svg.render")
    if spec is None:
        return {"backend": "strata_python.svg.render not installed", "local_only": True}
    return {
        "backend": "strata_python.svg.render.render_svg_to_png",
        "version": version("strata-python"),
        "size": RENDER_PX,
        "background": "#ffffff",
        "system_fonts": False,
        "local_only": True,
    }


@functools.lru_cache(maxsize=128)
def materialize_raster(svg: str, root: str) -> str:
    import importlib.util

    spec = importlib.util.find_spec("strata_python.svg.render")
    if spec is None:
        raise PictureMatchError("SVG rasterization requires strata_python.svg.render")
    from importlib import import_module

    module = import_module("strata_python.svg.render")
    from strata_python.files import write_bytes_atomic

    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (hashlib.sha256(svg.encode()).hexdigest()[:16] + ".png")
    if not path.exists():
        png = module.render_svg_to_png(svg, width=RENDER_PX, height=RENDER_PX, background="#ffffff", font_files=())
        write_bytes_atomic(path, png)
    return str(path)


def corpus_path(value: str, source: str) -> Path:
    path = Path(value)
    base = Path(source)
    candidates = [path] if path.is_absolute() else [base.parent.parent / path, base.parent / path, path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise PictureMatchError(f"unknown versioned corpus {value!r}")


def read_corpus_jsonl(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Caller fixtures: a corpus header followed by concept and adjudicated-unknown records."""
    concepts, unknowns, header = [], [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            kind = row.get("record")
            if kind == "corpus" and header is None:
                header, concepts, unknowns = row, [], []
            elif header is not None and kind == "concept":
                concepts.append({k: v for k, v in row.items() if k != "record"})
            elif header is not None and kind == "unknown":
                unknowns.append({k: v for k, v in row.items() if k != "record"})
            elif header is not None and kind == "item":
                # Query rows are validated separately by write_supplied_artifacts.
                continue
            else:
                raise PictureMatchError("JSONL needs one corpus header then concept/unknown/item records")
    if not header or not header.get("version"):
        raise PictureMatchError("versioned corpus header required")
    result = {
        "schema_version": SCHEMA_VERSION,
        "seed": header.get("seed", SEED),
        "source": dict(header.get("source") or {}, version=header["version"]),
        "concepts": sorted(concepts, key=lambda c: c["concept_id"]),
        "unknowns": unknowns,
    }
    for group in (result["concepts"], result["unknowns"]):
        for row in group:
            if not isinstance(row.get("split"), str):
                row["split"] = row.get("tags", {}).get("split")
            if row["split"] not in ("tune", "holdout"):
                ident = row.get("concept_id", row.get("unknown_id"))
                row["split"] = (
                    "tune" if int(sha(f"{result['seed']}:{ident}:default-cohort")[:8], 16) % 3 == 0 else "holdout"
                )
            row.pop("tags", None)
    for u in result["unknowns"]:
        if not u.get("svg") and u.get("renders"):
            u["svg"] = u["renders"][0].get("svg")
        u["text"] = str(u.get("text") or u["unknown_id"])
        u["source_sha256"] = sha({k: v for k, v in u.items() if k != "source_sha256"})
    for concept in result["concepts"]:
        if (
            not concept.get("label")
            or not concept.get("description")
            or not isinstance(concept.get("aliases"), list)
            or concept.get("split") not in ("tune", "holdout")
            or not concept.get("renders")
        ):
            raise PictureMatchError("a caller concept requires label, aliases, description, split and renders")
        for render in concept["renders"]:
            render["sha256"] = sha(render["svg"].encode())
        concept["source_sha256"] = sha({k: v for k, v in concept.items() if k != "source_sha256"})
    validate_corpus(result)
    return result


def write_supplied_artifacts(source: str | os.PathLike[str], out: str | os.PathLike[str]) -> dict[str, Any]:
    corpus = read_corpus_jsonl(source)
    items, seen = [], set()
    for line in Path(source).read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("record") == "item":
            row = dict(row)
            row["id"] = row.get("item_id", row.get("id"))
            tags = dict(row.get("tags") or {})
            inp = dict(row.get("input") or {})
            if "query" in row:
                inp["query"] = row["query"]
            if not isinstance(inp.get("query"), dict) or not inp["query"].get("text") or not inp["query"].get("svg"):
                raise PictureMatchError("a caller item requires both text and inline SVG")
            ref = dict(row.get("reference") or {})
            if "target" in row:
                target = row["target"]
            elif "concept_id" in row:
                target = row["concept_id"]
            else:
                target = ref.get("concept_id")
            unknown_id = row.get("unknown_id", ref.get("unknown_id"))
            if target is None and unknown_id is None and len(corpus["unknowns"]) == 1:
                unknown_id = corpus["unknowns"][0]["unknown_id"]
            split = tags.get("split") or inp.get("split")
            if target is not None:
                ref["answer"] = next((i for i, c in enumerate(corpus["concepts"]) if c["concept_id"] == target), None)
                if ref["answer"] is None:
                    raise PictureMatchError("caller target is not a pinned concept")
                ref["concept_id"] = target
            else:
                known_ids = {u["unknown_id"]: u for u in corpus["unknowns"]}
                unknown = known_ids.get(unknown_id)
                if unknown is None:
                    raise PictureMatchError("caller unknown must reference an adjudicated unrepresented id")
                ref.update(answer=None, unknown_id=unknown_id, adjudication=unknown["adjudication"])
                split = split or unknown["split"]
            inp.setdefault("split", split)
            tags.update(split=split, family=target or unknown_id)
            tags.setdefault("kind", "unknown" if ref.get("answer") is None else "known_combined")
            if not isinstance(inp["query"], dict) or not inp["query"].get("text") or not inp["query"].get("svg"):
                raise PictureMatchError("a caller item requires both text and inline SVG")
            if tags.get("kind") == "unknown" and target is not None:
                raise PictureMatchError("unknown classifier label must not carry a target index")
            item = validate_item(
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"item_id", "target", "unknown_id", "concept_id", "query", "input", "reference", "tags"}
                }
                | {"input": inp, "reference": ref, "tags": tags}
            )
            if item["id"] in seen:
                raise PictureMatchError("duplicate query id")
            seen.add(item["id"])
            items.append(item)
    try:
        items = items or build_dataset(corpus)
    except KeyError as missing:
        raise PictureMatchError(
            f"no items supplied and the corpus renders lack {missing}: default items need the seed corpus's outline and bold variants"
        ) from missing
    raw, manifest = build_manifest(corpus, items)
    manifest["source_jsonl_sha256"] = sha(Path(source).read_bytes())
    manifest["configuration_sha256"] = sha({k: v for k, v in manifest.items() if k != "configuration_sha256"})
    folder = Path(out)
    previous_path = folder / "manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    if previous_path.is_file() and previous.get("source_jsonl_sha256") != manifest["source_jsonl_sha256"]:
        raise PictureMatchError("caller source SHA256 mismatch")
    validate_items(items, corpus)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    from strata_python.files import write_bytes_atomic

    write_bytes_atomic(folder / f"corpus-{corpus['source']['version']}.json", (canonical(corpus) + "\n").encode())
    write_bytes_atomic(folder / "picture-match.jsonl", raw)
    write_bytes_atomic(folder / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    if (folder.parent / "specs").is_dir():
        write_spec(manifest, folder.parent / "specs/picture-match.toml")
    result = read_manifest(folder / "manifest.json")
    if items:
        verify = [
            validate_item(json.loads(line))
            for line in (folder / "picture-match.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        validate_items(verify, read_manifest(folder / "manifest.json")["corpus"])
    return result


@functools.lru_cache(maxsize=4)
def _pinned(path_text: str, _mtime: int, _size: int, source_sha: Any, want_tune: bool, _neighbours: tuple = ()):
    """The corpus (and its tune rows from the neighbouring manifest) of a candidate, read and checked once. A real corpus is
    megabytes and every item of every candidate asks for it again: without this a run re-parses and re-validates it per item."""
    path = Path(path_text)
    corpus = json.loads(path.read_text(encoding="utf-8"))
    validate_corpus(corpus)
    manifest_path = path.parent / "manifest.json"
    if not (want_tune and manifest_path.is_file()):
        if source_sha != sha(corpus):
            raise PictureMatchError("candidate/source SHA mismatch")
        return corpus, None
    source_manifest = read_manifest(manifest_path)
    if source_manifest["source_sha256"] != source_sha:
        raise PictureMatchError("manifest and source corpus SHA mismatch")
    if source_sha != sha(corpus):
        raise PictureMatchError("candidate/source SHA mismatch")
    rows = [
        json.loads(line)
        for line in (path.parent / f"{source_manifest['dataset']}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validate_items(rows, corpus)
    tune = [
        {
            "query": row["input"]["query"],
            "target": row["reference"]["answer"],
            "split": row["tags"]["split"],
            "kind": "unknown" if row["reference"]["answer"] is None else "known",
            "adjudication": row["reference"].get("adjudication"),
        }
        for row in rows
        if row["tags"]["split"] == "tune"
    ]
    return corpus, tune


def _neighbour_stamps(path: Path) -> tuple:
    """Size and time of the manifest and dataset beside a corpus, so a regenerated dataset is not served from the cache."""
    stamps = []
    for name in ("manifest.json", "picture-match.jsonl"):
        try:
            st = (path.parent / name).stat()
            stamps.append((name, st.st_mtime_ns, st.st_size))
        except OSError:
            stamps.append((name, 0, 0))
    return tuple(stamps)


def _resolve(ref: dict[str, Any]):
    path = Path(str(ref["path"]))
    stat = path.stat()
    return _pinned(str(path), stat.st_mtime_ns, stat.st_size, ref["sha256"], True, _neighbour_stamps(path))


def _configure(item: dict[str, Any], source: str, extra: dict[str, Any]) -> dict[str, Any]:
    name = extra.get("picture_match_corpus") or extra.get("corpus")
    if not isinstance(name, str) or not name:
        raise PictureMatchError("candidate must name picture_match_corpus")
    path = corpus_path(name, source)
    source_sha = extra.get("picture_match_sha256") or extra.get("corpus_sha256")
    stat = path.stat()
    explicit_tune = "picture_match_tune" in extra
    corpus, tune_rows = _pinned(
        str(path), stat.st_mtime_ns, stat.st_size, source_sha, not explicit_tune, _neighbour_stamps(path)
    )
    if tune_rows is not None:
        extra = dict(extra, picture_match_tune=tune_rows)
    mode = extra.get("picture_match_mode") or extra.get("mode")
    if mode not in MODES:
        raise PictureMatchError("mode is text, image, or combined")
    tags, ref = item.get("tags") or {}, item.get("reference") or {}
    if tags.get("split") not in ("tune", "holdout"):
        raise PictureMatchError(f"{item['id']}: no split")
    reference = dict(ref, split=tags["split"], kind=tags.get("kind", "known"), id=item["id"])
    weight = float(extra.get("picture_match_text_weight", extra.get("text_weight", 0.5)))
    if not 0 <= weight <= 1:
        raise PictureMatchError("combined fusion weight must be between zero and one")
    # Only tune rows enter the payload. There is no holdout-derived fit, even on a partial run.
    tune = []
    for row in extra.get("picture_match_tune", []):
        if row["split"] != "tune":
            raise PictureMatchError("non-tune tune payload")
        tune.append(dict(row, kind="unknown" if row.get("target") is None else "known"))
    del corpus  # checked above; the job carries a reference to it
    tune_part = {"tune": tune} if explicit_tune or not tune_rows else {}
    return {
        "protocol": "picture-match-v1",
        "mode": mode,
        # The corpus and the tune rows are megabytes for a real corpus: a job carries where they are and their hash, and
        # the worker reads them once (`_resolve`). Keeping them in every job's params wrote gigabytes into the queue.
        "corpus_ref": {"path": str(path), "sha256": source_sha},
        "corpus_source_sha256": source_sha,
        "text_weight": weight,
        **tune_part,
        "reference": reference,
        "query": dict(item["input"]["query"]),
        "text_model": extra.get("picture_match_text_model") or "bge-m3",
        "text_index": extra.get("picture_match_text_index", "description"),
        "min_coverage": float(extra.get("picture_match_min_coverage", 0.25)),
        "max_unknown_far": float(extra.get("picture_match_max_unknown_far", 0.25)),
        "item_id": item["id"],
    }


def config_for(
    corpus: dict[str, Any], mode: str, source_sha: str, extra: dict[str, Any], tune: list[dict[str, Any]]
) -> dict[str, Any]:
    """Small in-process controller configuration; it never fabricates embeddings."""
    if mode not in MODES:
        raise PictureMatchError("mode is text, image or combined")
    return {
        "protocol": "picture-match-v1",
        "corpus": corpus,
        "corpus_source_sha256": source_sha,
        "mode": mode,
        "text_weight": 0.5,
        "text_model": "bge-m3",
        "tune": tune,
        **extra,
    }


def prepare_params(item: dict[str, Any], extra: dict[str, Any], source: str) -> dict[str, Any]:
    from stratamodels.evals import core

    validate_item(item)
    return {"picture_match": _configure(item, source, core.expand_params(extra))}


def _prepare_params(
    item: dict[str, Any], cand_params: dict[str, Any], source: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compatibility wrapper for the eval runtime; no old job shape is inferred."""
    return prepare_params(item, {**cand_params, **(extra or {})}, source)


def vector(value: Any) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or not np.linalg.norm(a):
        raise PictureMatchError("backend returned a malformed or zero embedding")
    return a


def mean_vectors(vectors: list[np.ndarray], label: str) -> np.ndarray:
    if not vectors:
        raise PictureMatchError(f"no reference embeddings for {label}")
    return vector(np.mean(np.stack([vector(v) for v in vectors]), axis=0))


def result_vector(result: Any, text: bool = True) -> list[float]:
    if not isinstance(result, dict):
        raise PictureMatchError("embedding backend must return an object")
    values = result.get("vectors") or result.get("texts") or result.get("images") or result.get("embedding")
    if isinstance(values, list) and values and np.asarray(values).ndim == 2:
        if len(values) != 1:
            raise PictureMatchError("single query must have one vector")
        values = values[0]
    if values is None:
        raise PictureMatchError("embedding response has no vectors")
    return vector(values).tolist()


class _CorpusIndex:
    """Cache actual text/render vectors; never invent a vector for a missing reference."""

    def __init__(self, corpus, mode, embed, text_model="synthetic-control", text_embed=None, text_index="description"):
        if mode not in MODES:
            raise PictureMatchError("mode must be text, image or combined")
        validate_corpus(corpus)
        self.corpus = sorted(corpus["concepts"], key=lambda c: c["concept_id"])
        self.ids = [c["concept_id"] for c in self.corpus]
        self.mode, self.embed, self.text_model = mode, embed, str(text_model)
        if not self.text_model and mode in ("text", "combined"):
            raise PictureMatchError("combined requires an explicit text model")
        self.text_embed, self.text_index = text_embed, text_index
        if text_index not in ("description", "label"):
            raise PictureMatchError("reference field is label or description")
        self.cache: dict[tuple[str, str], np.ndarray] = {}
        self.dims: dict[str, int] = {}
        self.texts: dict[str, np.ndarray] = {}
        self.images: dict[str, list[np.ndarray]] = {}
        self.seconds = {"text": 0.0, "image": 0.0}
        self.calls = 0
        self.raster_seconds = 0.0
        self.fitted = None
        self.failed_queries: list[str] = []
        self._scratch = tempfile.TemporaryDirectory(prefix="strata-picture-match-")
        self.load()

    def _one(self, kind: str, source: str) -> np.ndarray:
        key = (kind, source)
        if key in self.cache:
            return self.cache[key]
        if (kind == "text" and not isinstance(source, str)) or not source.strip():
            self.failed_queries.append("query_missing_text")
            raise PictureMatchError("text query/reference is empty")
        started = time.perf_counter()
        if kind == "svg":
            svg_period_start = time.perf_counter()
            path = materialize_raster(source, self._scratch.name)
            self.raster_seconds += time.perf_counter() - svg_period_start
            result = self.embed({"path": path}, "svg")
        elif self.text_embed is not None:
            result = self.text_embed([source])
        else:
            result = self.embed({"texts": [source], "picture_match_text": True}, "text")
        self.seconds["image" if kind == "svg" else "text"] += time.perf_counter() - started
        current = vector(result_vector(result))
        self.dims["image" if kind == "svg" else "text"] = len(current)
        for (previous_kind, _), earlier in self.cache.items():
            if (previous_kind == "svg") == (kind == "svg") and len(earlier) != len(current):
                raise PictureMatchError("embedding tower returned inconsistent dimensions")
        self.cache[key] = current
        self.calls += 1
        return current

    def text(self, value: str) -> np.ndarray:
        return self._one("text", value)

    def image(self, svg: str) -> np.ndarray:
        if not isinstance(svg, str) or not svg.startswith("<svg") or len(svg.encode()) > 100_000:
            raise PictureMatchError("bounded inline SVG required")
        checked_svg(svg)
        return self._one("svg", svg)

    def load(self, text_index: str | None = None) -> None:
        text_index = text_index or self.text_index
        if text_index not in ("description", "label"):
            raise PictureMatchError("reference field is label or description")
        self.text_index = text_index
        if self.texts or self.images:
            return
        if self.mode in ("text", "combined"):
            for c in self.corpus:
                self.texts[c["concept_id"]] = self.text(c[text_index])
        if self.mode in ("image", "combined"):
            for c in self.corpus:
                self.images[c["concept_id"]] = [self.image(r["svg"]) for r in c["renders"]]

    def query_vector(self, query, text_index: str | None = None):
        self.load(text_index)
        if self.mode == "text":
            return "text", self.text(query.get("text", ""))
        if self.mode == "image":
            return "image", self.image(query.get("svg", ""))
        return "combined", {"text": self.text(query.get("text", "")), "image": self.image(query.get("svg", ""))}

    @staticmethod
    def cosine(a, b) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def lattice(self, query, text_index: str | None = None, text_weight: float = 0.5, exclude: bool = True):
        text_index = text_index or self.text_index
        self.query_vector(query, text_index)
        if not 0 <= float(text_weight) <= 1:
            raise PictureMatchError("text_weight must be in [0,1]")
        q = None if self.mode == "image" else self.text(query.get("text", ""))
        img = None if self.mode == "text" else self.image(query.get("svg", ""))
        result = []
        for c in self.corpus:
            cid, parts = c["concept_id"], []
            if q is not None:
                parts.append(self.cosine(q, self.texts[cid]))
            if img is not None:
                refs = [
                    v for v, r in zip(self.images[cid], c["renders"]) if not exclude or r["svg"] != query.get("svg")
                ]
                if not refs:
                    raise PictureMatchError(f"exact query excludes every reference variant for {cid}")
                reference = refs[0] if len(refs) == 1 else mean_vectors(refs, cid)
                parts.append(self.cosine(img, reference))
            score = float(text_weight) * parts[0] + (1 - float(text_weight)) * parts[1] if len(parts) == 2 else parts[0]
            if not math.isfinite(score):
                raise PictureMatchError("non-finite lattice score")
            result.append(score)
        return result


def wire_float(value: float) -> float | str:
    """Infinity is an internal cutpoint; public job JSON uses explicit, lossless sentinels."""
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    if not math.isfinite(value):
        raise PictureMatchError("NaN is not a valid threshold")
    return float(value)


def ordered_rank(scores: Sequence[float], target: int | None) -> int | None:
    """Rank-known cohorts only; an unknown response has no answer rank, not a bogus rank 1."""
    if target is None:
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order.index(target) + 1


def _top(record: dict[str, Any]) -> int | None:
    scores = record.get("scores") or []
    return None if not scores else min(range(len(scores)), key=lambda i: (-scores[i], i))


def _accepted(record: dict[str, Any], threshold: float, margin: float = 0.0, **_: Any) -> bool:
    if not record.get("scores"):
        return False
    ranked = sorted(record["scores"])
    return ranked[-1] >= threshold and (ranked[-1] - ranked[-2] if len(ranked) > 1 else math.inf) >= margin


def threshold_curve(records: list[dict[str, Any]], margin: float = 0.0) -> list[dict[str, Any]]:
    known, unknown = (
        [r for r in records if r.get("target") is not None],
        [r for r in records if r.get("target") is None],
    )
    values = [max(r["scores"]) for r in records if r.get("scores")]
    rows = []
    for threshold in [float("-inf"), *sorted(set(values)), float("inf")]:
        accepted_known = [_accepted(r, threshold, margin) for r in known]
        right = sum(a and _top(r) == r["target"] for a, r in zip(accepted_known, known))
        accepted_unknown = [_accepted(r, threshold, margin) for r in unknown]
        rows.append(
            {
                "threshold": threshold,
                "margin": margin,
                "coverage": sum(accepted_known) / len(known) if known else math.nan,
                "correct_accept": right / len(known) if known else math.nan,
                "wrong_accept": sum(a and _top(r) != r["target"] for a, r in zip(accepted_known, known)) / len(known)
                if known
                else math.nan,
                "unknown_false_accept": sum(accepted_unknown) / len(unknown) if unknown else math.nan,
            }
        )
    return rows


def fit_threshold(
    records: list[dict[str, Any]], *, max_unknown_far: float = 0.25, min_coverage: float = 0.25
) -> dict[str, Any]:
    """Fit once, on tune scores only, with explicit acceptance/abstention semantics.

    Only observed scores are cutpoints: an interior midpoint would invent a way to split
    tied scores. +/-inf are the always/never-accept rules. No holdout label or score reaches
    this function, and a failed feasibility search becomes explicit abstention rather than
    a silent arbitrary default such as 0.3.
    """
    if not records or any(r.get("split") != "tune" for r in records):
        raise PictureMatchError("thresholds may only be fitted on tune rows")
    known, unknown = (
        [r for r in records if r.get("target") is not None],
        [r for r in records if r.get("target") is None],
    )
    if len(known) + len(unknown) != len(records) or not known or not unknown:
        raise PictureMatchError("threshold fit needs known and adjudicated unknown tune rows")
    if not 0 <= max_unknown_far <= 1 or not 0 <= min_coverage <= 1:
        raise PictureMatchError("coverage and FAR limits must lie in [0, 1]")
    curve = threshold_curve(records)
    eligible = [
        row for row in curve if row["coverage"] >= min_coverage and row["unknown_false_accept"] <= max_unknown_far
    ]
    if eligible:
        best = max(
            eligible,
            key=lambda p: (
                (p["correct_accept"] + 1 - p["unknown_false_accept"]) / 2,
                p["coverage"],
                p["threshold"],
                -p["margin"],
            ),
        )
        return {
            **best,
            "n_tune_known": len(known),
            "n_tune_unknown": len(unknown),
            "feasible": True,
            "selection": "max (correct-accept + 1-FAR)/2, coverage, threshold, then lower margin; tune only",
        }
    reject = next(row for row in curve if math.isinf(row["threshold"]) and row["threshold"] > 0)
    return {
        **reject,
        "n_tune_known": len(known),
        "n_tune_unknown": len(unknown),
        "feasible": False,
        "selection": "no feasible tune operating point; explicit abstention",
    }


def evaluate(
    index: _CorpusIndex, query: dict[str, Any], target: int | None, split: str, kind: str = "known", **options: Any
) -> dict[str, Any]:
    if target is not None and (
        isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(index.ids)
    ):
        raise PictureMatchError("target outside pinned corpus")
    if (kind == "unknown") != (target is None) or split not in ("tune", "holdout"):
        raise PictureMatchError("known rows need a target; unknown rows need a null target")
    if split == "holdout" and index.fitted is None:
        raise PictureMatchError("holdout requires a fitted tune-only threshold")
    scores = index.lattice(query, str(options.get("text_index", "description")), float(options.get("text_weight", 0.5)))
    row = {"scores": scores, "target": target, "split": split, "kind": kind}
    decision = dict(index.fitted or {"threshold": float("-inf"), "margin": 0.0})
    # The operating point is frozen once on tune. During fitting, every tune row is
    # scored but not accepted using a threshold derived from itself.
    accepted = _accepted(row, decision["threshold"], decision.get("margin", 0))
    top = _top(row)
    rank = ordered_rank(scores, target) if target is not None else None
    top_score = scores[top] if top is not None else math.nan
    return {
        "split": split,
        "target": target,
        "kind": kind,
        "lattice": scores,
        "scores": scores,
        "answer": index.ids[top] if accepted and top is not None else None,
        "top_concept": index.ids[top] if top is not None else None,
        "target_concept": index.ids[target] if target is not None else None,
        "accepted": accepted,
        "correct_accept": accepted and top == target and target is not None,
        "wrong_accept": accepted and top != target and target is not None,
        "false_accept": accepted and target is None,
        "rank": rank,
        "rr": (1.0 / rank if rank is not None else 0.0),
        "score": top_score,
        "runner_up": sorted(scores)[-2] if len(scores) > 1 else None,
        "threshold": wire_float(decision["threshold"]),
        "margin": wire_float(decision.get("margin", 0)),
        "decision": {"threshold": wire_float(decision["threshold"]), "margin": wire_float(decision.get("margin", 0))},
        "embedding_calls": index.calls,
        "embedding_dim_vectors": index.dims,
        "reference_index": index.ids,
        "lattice_seconds": index.seconds,
        "raster_seconds": index.raster_seconds,
    }


_INDEX_LOCK = threading.RLock()
KEEP_INDEXES = 16  # candidates whose index is kept after their handle goes (a vector is a few KB; the corpus is shared)
_KEPT: collections.OrderedDict[tuple[str, tuple], Any] = collections.OrderedDict()


def dispatch(
    handle: dict[str, Any], params: dict[str, Any], embed: Callable[[Any, str], Any], runtime_tower: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Internal prepared worker protocol. The runtime wraps this in one ordinary job result."""
    cfg = params.get("picture_match")
    if not isinstance(cfg, dict) or cfg.get("protocol") != "picture-match-v1":
        raise PictureMatchError("prepared picture_match-v1 protocol required")
    corpus, mode, query, ref = cfg.get("corpus"), cfg.get("mode"), cfg.get("query"), cfg.get("reference")
    corpus_ref = cfg.get("corpus_ref")
    if corpus_ref is not None:
        corpus, pinned_tune = _resolve(corpus_ref)  # read, validated and hashed once per process
        corpus_hash = str(corpus_ref["sha256"])
        tune_key = f"pinned:{corpus_hash}"
        if "tune" not in cfg and pinned_tune is not None:
            cfg = dict(cfg, tune=pinned_tune)
        else:
            tune_key = sha(cfg.get("tune"))
    else:
        validate_corpus(corpus)
        corpus_hash = sha(corpus)
        tune_key = sha(cfg.get("tune"))
    if (
        corpus_hash != cfg.get("corpus_source_sha256")
        or mode not in MODES
        or not isinstance(query, dict)
        or not isinstance(ref, dict)
    ):
        raise PictureMatchError("invalid or unpinned eval corpus/query")
    if runtime_tower not in ("image", "text") or (runtime_tower == "text") != (
        mode == "text" and str(handle.get("key", "")).split("~", 1)[0] == "bge-m3"
    ):
        raise PictureMatchError(
            "unexpected embedding runtime: the selected model must implement its declared text/image/combined tower"
        )
    # A text-mode candidate uses the explicit model in its own job (BGE or CLIP).
    # Only combined/image candidates may name a separate text tower.
    text_model = str(handle.get("key") if mode == "text" else cfg.get("text_model") or handle.get("key") or "")
    if not str(handle.get("key") or "") or (mode == "combined" and not text_model):
        raise PictureMatchError("explicitly named free local models are required")
    text_backend = None
    release: Callable[[], None] = lambda: None
    if runtime_tower == "image" and mode == "combined" and str(handle["key"]) != text_model:
        # A second model's text tower would need a child job while this job holds the GPU slot (a one-slot
        # deadlock) and could route caller text beyond this worker; combined uses the image model's own tower.
        raise PictureMatchError(
            "combined mode uses the selected image model's own text tower; cross-model text is not supported"
        )
    # The fitted state is a function of the complete pinned configuration, not arrival
    # order. Include tune data and constraints so another config cannot reuse its threshold.
    cache = handle.setdefault("_picture_match_index_cache", {})
    idx_key = (
        corpus_hash,
        mode,
        float(cfg.get("text_weight", 0.5)),
        text_model,
        cfg.get("text_index", "description"),
        tune_key,
        float(cfg.get("max_unknown_far", 0.25)),
        float(cfg.get("min_coverage", 0.25)),
    )
    ready = None
    _INDEX_LOCK.acquire()  # the kept indexes are shared by every job thread, and a kept index is bound to one job's model
    try:
        # A hashed handle is a snapshot, not an empty index: keep the already-fitted
        # thresholds when a later job supplies the same corpus and tuning constraints.
        ready = cache.get(idx_key)
        if ready is None:
            # The index outlives the handle: an eval runs in rungs, the model is unloaded between them, and a real corpus
            # costs about a minute of rendering and embedding per candidate to rebuild. Vectors depend only on the model.
            ready = _KEPT.get((str(handle.get("key")), idx_key))
            if ready is not None:
                ready.embed = embed  # the new handle's model, not the unloaded one's
                ready.text_embed = text_backend
                _KEPT.move_to_end((str(handle.get("key")), idx_key))
                cache[idx_key] = ready
        if ready is None:
            ready = _CorpusIndex(
                corpus,
                mode,
                embed,
                text_model=text_model,
                text_embed=text_backend,
                text_index=cfg.get("text_index", "description"),
            )
            cache[idx_key] = ready
            _KEPT[(str(handle.get("key")), idx_key)] = ready
            while len(_KEPT) > KEEP_INDEXES:
                _KEPT.popitem(last=False)
        index = ready
        if index.fitted is None:
            if not cfg.get("tune"):
                raise PictureMatchError("no tune rows; refusing to fit from holdout")
            records = []
            for row in cfg["tune"]:
                if row.get("split") != "tune" or (row.get("query") or {}).get("kind") == "holdout":
                    raise PictureMatchError("leaked holdout tune row")
                kind = row.get("kind") or ("unknown" if row["target"] is None else "known")
                if "kind" in row and kind != ("unknown" if row["target"] is None else "known"):
                    raise PictureMatchError("tune row target/kind mismatch")
                records.append(
                    evaluate(
                        index,
                        row["query"],
                        row["target"],
                        "tune",
                        kind,
                        text_weight=cfg["text_weight"],
                        text_index=cfg.get("text_index", "description"),
                    )
                )
            index.fitted = fit_threshold(
                records,
                max_unknown_far=float(cfg.get("max_unknown_far", 0.25)),
                min_coverage=float(cfg.get("min_coverage", 0.25)),
            )
        result = evaluate(
            index,
            query,
            ref.get("answer"),
            ref.get("split", "holdout"),
            ref.get("kind", "known"),
            text_index=cfg.get("text_index", "description"),
            text_weight=cfg.get("text_weight", 0.5),
        )
        dimensions = {
            kind: sorted({len(v) for (tower, _), v in index.cache.items() if (tower == "svg") == (kind == "image")})
            for kind in ("text", "image")
        }
        dimensions = {kind: sizes for kind, sizes in dimensions.items() if sizes}
        result["provenance"] = {
            "model": handle["key"],
            "role": "text-embed" if runtime_tower == "text" else "image-embed",
            "text_model": handle["key"] if mode == "text" else text_model if mode == "combined" else None,
            "image_model": handle["key"] if mode in ("image", "combined") else None,
            "loaded_model": handle.get("name"),
            "revision": handle.get("revision"),
            "mode": mode,
            "dimension": dimensions,
            "corpus_sha256": cfg["corpus_source_sha256"],
            "configuration_sha256": sha(
                {
                    k: cfg[k]
                    for k in (
                        "corpus_source_sha256",
                        "mode",
                        "text_weight",
                        "text_index",
                        "text_model",
                        "max_unknown_far",
                        "min_coverage",
                    )
                }
            ),
            "seed": corpus["seed"],
            "renderer": renderer_provenance(),
            "synthetic_corpus": bool(corpus.get("source", {}).get("name") == SOURCE["name"]),
            "synthetic_scores": False,
            "model_selection": False,
        }
        result["tune_fit"] = {k: wire_float(v) if isinstance(v, float) else v for k, v in index.fitted.items()}
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise PictureMatchError(f"eval result must be JSON serializable: {error}") from error
        return result, dict(ref)
    finally:
        if ready is not None:
            # A kept index must not hold the model: its embed function closes over the handle, and the model is unloaded
            # between rungs to free the card.
            ready.embed = None
            ready.text_embed = None
        _INDEX_LOCK.release()
        release()


def _outcome(item: dict[str, Any], output: Any, error: Any = None) -> dict[str, Any]:
    ref = dict(item.get("reference") or {})
    tags = item.get("tags") or {}
    if isinstance(output, (tuple, list)):
        if len(output) != 2:
            raise PictureMatchError("discriminant cache rows must be (output, error)")
        output, cached_error = output
        if cached_error and not error:
            error = cached_error
    result = output if isinstance(output, dict) else {}
    returned_reference = result.get("reference")
    if isinstance(returned_reference, dict):
        ref.update(returned_reference)
    ref.update(split=tags.get("split", ref.get("split")), kind=tags.get("kind", ref.get("kind")))
    known = ref.get("kind") != "unknown"
    concept = ref.get("concept_id") if known else None
    base = {
        "id": item["id"],
        "concept": concept,
        "split": ref.get("split"),
        "kind": ref.get("kind"),
        "family": tags.get("family", concept) if known else ref.get("unknown_id", tags.get("family", "unknown")),
        "variant": ref.get("variant")
        or ((item.get("input") or {}).get("query") or {}).get("text_kind")
        or tags.get("kind"),
        "ambiguous": str(tags.get("hard_negative") or "").startswith("ambiguous-sense:"),
        "visual_negative": bool(ref.get("visual_negative", False))
        or str(tags.get("hard_negative") or "").startswith("visually-similar:"),
    }
    if error or output is None:
        return {
            **base,
            "error": str(error) if error else "output absent",
            "rank": None,
            "hit1": None,
            "hit3": None,
            "rr": None,
            "accepted": False,
            "correct": False,
            "wrong": False,
            "unknown_far": None,
            "abstained": None,
            "threshold": None,
        }
    raw_scores = result.get("scores") or result.get("lattice")
    if not isinstance(raw_scores, list) or not raw_scores:
        raise PictureMatchError("discriminant result must contain a nonempty numeric score lattice")
    try:
        scores = [float(score) for score in raw_scores]
    except (TypeError, ValueError) as exc:
        raise PictureMatchError("discriminant result must contain a nonempty numeric score lattice") from exc
    if not all(math.isfinite(score) for score in scores):
        raise PictureMatchError("discriminant score lattice must be finite")
    if any(isinstance(score, bool) for score in raw_scores) or not all(
        isinstance(score, int | float) for score in raw_scores
    ):
        raise PictureMatchError("discriminant score lattice must contain numbers, not strings")
    reference_ids = result.get("reference_index")
    if reference_ids is not None and (
        not isinstance(reference_ids, list)
        or len(reference_ids) != len(scores)
        or any(not isinstance(reference_id, str) for reference_id in reference_ids)
    ):
        raise PictureMatchError("reference_index must be one concept ID per score")
    target = result.get("target")
    if isinstance(reference_ids, list) and isinstance(target, str) and target in reference_ids:
        target = reference_ids.index(target)
    if isinstance(target, bool) or not (target is None or (isinstance(target, int) and 0 <= target < len(scores))):
        raise PictureMatchError("result target must be null or an integer within its score lattice")
    if (target is None) != (not known):
        raise PictureMatchError("result target disagrees with unknown-name adjudication")
    if (
        isinstance(reference_ids, list)
        and target is not None
        and concept is not None
        and reference_ids[target] != concept
    ):
        raise PictureMatchError("known result target does not match its labelled concept")
    fit = result.get("tune_fit")
    fit = fit if isinstance(fit, dict) else {}
    threshold = fit.get("threshold", result.get("threshold"))
    if threshold is None:
        raise PictureMatchError("result must carry its frozen threshold")
    threshold = threshold_number(threshold)
    row = {"scores": scores, "target": target}
    accepted = _accepted(row, threshold, threshold_number(fit.get("margin", result.get("margin", 0))))
    ranked = ordered_rank(scores, target)
    top_index = _top(row)
    return {
        **base,
        "error": None,
        "top": result.get("top_concept"),
        "rank": ranked,
        "hit1": ranked == 1 if known else None,
        "hit3": ranked is not None and ranked <= 3 if known else None,
        "rr": 1.0 / ranked if ranked is not None else 0.0 if known else None,
        "accepted": accepted,
        "correct": accepted and top_index == target if known else False,
        "wrong": accepted and top_index != target if known else False,
        "unknown_far": accepted if not known else None,
        "abstained": not accepted if not known else None,
        "threshold": threshold,
    }


def _cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    known = [r for r in rows if r["concept"] is not None]
    unknown = [r for r in rows if r["concept"] is None and r["kind"] == "unknown"]
    scored = [r for r in known if r["error"] is None]
    unknown_scored = [r for r in unknown if r["error"] is None]
    return {
        "n": len(rows),
        "known": len(scored),
        "known_total": len(known),
        "unknown": len(unknown_scored),
        "unknown_total": len(unknown),
        "errors": sum(r["error"] is not None for r in rows),
        "mrr": sum(r["rr"] for r in scored) / len(scored) if scored else None,
        "hit_at_1": sum(r["hit1"] for r in scored) / len(scored) if scored else None,
        "hit_at_3": sum(r["hit3"] for r in scored) / len(scored) if scored else None,
        "coverage": sum(r["accepted"] for r in scored) / len(scored) if scored else None,
        "correct_accept_coverage": sum(r["correct"] for r in scored) / len(scored) if scored else None,
        "false_accept": sum(r["unknown_far"] for r in unknown_scored) / len(unknown_scored) if unknown_scored else None,
        "abstention": sum(r["abstained"] for r in unknown_scored) / len(unknown_scored) if unknown_scored else None,
        "wrong_accepts": sum(r["wrong"] for r in known),
        "correct_accepts": sum(r["correct"] for r in known),
        "rejected_misses": sum(not r["correct"] for r in known),
    }


def discriminant_report(
    items: list[dict[str, Any]], results: list[Any], baseline: list[Any] | None = None
) -> dict[str, Any]:
    """Interpretable deviations on an explicitly synthetic corpus; not a claim about real Etch drawings."""
    rows = [
        _outcome(it, *(value if isinstance(value, (tuple, list)) else (value, None)))
        for it, value in zip(items, results, strict=True)
    ]
    out: dict[str, Any] = {
        "scope": "synthetic seed cohort only; no production threshold or model adopted",
        "execution": {
            "complete": sum(not r["error"] for r in rows),
            "failed": sum(bool(r["error"]) for r in rows),
            "total": len(rows),
        },
        "error_types": {
            "wrong_accept": sum(bool(r["error"] is None and r["wrong"]) for r in rows),
            "abstained_miss": sum(r["rank"] is not None and not r["accepted"] for r in rows),
            "unknown_false_accept": sum(bool(r["unknown_far"]) for r in rows),
        },
        "items": rows,
        "by_split": {},
    }
    for split in ("tune", "holdout"):
        sub = [r for r in rows if r["split"] == split]
        data = {"all": _cohort(sub)}
        data["kind"] = {
            str(k): _cohort([r for r in sub if r["kind"] == k]) for k in sorted({r["kind"] for r in sub}, key=str)
        }
        for dimension in ("family", "variant", "concept"):
            data[dimension] = {
                str(k): _cohort([r for r in sub if r[dimension] == k])
                for k in sorted({r[dimension] for r in sub}, key=str)
            }
        for flag in ("ambiguous", "visual_negative"):
            data[flag] = {
                "true": _cohort([r for r in sub if r[flag]]),
                "false": _cohort([r for r in sub if not r[flag]]),
            }
        out[split] = data
    if baseline is not None:
        base = [
            _outcome(it, *(v if isinstance(v, (tuple, list)) else (v, None)))
            for it, v in zip(items, baseline, strict=True)
        ]
        for row, other in zip(rows, base, strict=True):
            if row["id"] != other["id"] or row["split"] != other["split"]:
                raise ValueError(f"baseline comparison row mismatch: {row['id']} != {other['id']}")
            row["delta"] = {
                "correct_accept": int(row["correct"]) - int(other["correct"]),
                "rank": None if row["rank"] is None or other["rank"] is None else other["rank"] - row["rank"],
            }
        out["paired_vs_text_baseline"] = {
            "correct_accept_wins": sum(r["delta"]["correct_accept"] > 0 for r in rows),
            "correct_accept_losses": sum(r["delta"]["correct_accept"] < 0 for r in rows),
            "correct_accept_ties": sum(r["delta"]["correct_accept"] == 0 for r in rows),
        }
        out["paired_metrics_vs_baseline"] = {}

        def compare(subset: list[dict[str, Any]]) -> dict[str, Any]:
            """Only outcomes defined on both candidates are compared; ranks never apply to unknowns."""
            pairs = [
                (r, b) for r, b in zip(rows, base, strict=True) if r in subset and not r["error"] and not b["error"]
            ]
            metrics = {}
            for metric in ("hit1", "hit3", "rr", "accepted", "correct", "wrong", "unknown_far", "abstained"):
                left, right = zip(*[(r[metric], b[metric]) for r, b in pairs]) if pairs else ((), ())
                powered = [(r, b) for r, b in pairs if r[metric] is not None and b[metric] is not None]
                sample = [left[pairs.index(pair)] for pair in powered], [right[pairs.index(pair)] for pair in powered]
                diff = Stats.paired_diff(sample[1], sample[0])  # baseline first: candidate minus baseline
                # A report is JSON, not a numpy debug dump: absent estimates are null.
                metrics[metric] = {
                    k: None
                    if isinstance(v, float) and math.isnan(v)
                    else wire_float(float(v))
                    if isinstance(v, float)
                    else v
                    for k, v in diff.items()
                }
            return {"n_paired": len(pairs), "metrics": metrics}

        for split in ("tune", "holdout"):
            sub = [r for r in rows if r["split"] == split]
            groups: dict[str, Any] = {"all": compare(sub)}
            for dimension in ("kind", "family", "variant", "concept"):
                groups[dimension] = {
                    str(k): compare([r for r in sub if r[dimension] == k])
                    for k in sorted({r[dimension] for r in sub}, key=str)
                }
            out["paired_metrics_vs_baseline"][split] = groups
    out["by_split"] = {split: out[split]["all"] for split in ("tune", "holdout")}
    return out


def threshold_number(value: float | str) -> float:
    if value == "+inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    number = float(value)
    if math.isnan(number):
        raise PictureMatchError("NaN is not a valid threshold")
    return number


def _profile(split: str, metric: str):
    def profile(item: Any, output: Any, error: Any = None) -> float | None:
        if error or not isinstance(output, dict):
            return None
        reference = output.get("reference") or (item or {}).get("reference") or {}
        item_tags = (item or {}).get("tags") or {}
        split_name = reference.get("split", item_tags.get("split"))
        kind = reference.get("kind", item_tags.get("kind", "known"))
        if split_name != split:
            return None
        target = reference.get("answer")
        decision = output.get("decision") if split != "tune" else output.get("tune_fit")
        if not decision:
            decision = {"threshold": output.get("threshold"), "margin": output.get("margin", 0)}
        if split == "tune" and output.get("operating_point"):
            decision = output["operating_point"]
        if not isinstance(decision, dict) or decision.get("threshold") is None:
            return None
        scored = {"scores": output.get("lattice") or output.get("scores") or [], "target": target}
        accepted = _accepted(
            scored, threshold_number(decision["threshold"]), threshold_number(decision.get("margin", 0))
        )
        top = _top(scored)
        if metric in ("coverage", "false_accept", "abstention"):
            if metric == "abstention":
                return float(not accepted)
            if target is None:
                return float(accepted) if metric == "false_accept" and kind == "unknown" else None
            if metric == "false_accept":
                return None
            return float(accepted)
        if target is None:
            return None
        if metric == "mrr":
            rank = ordered_rank(scored["scores"], target)
            return 1.0 / rank if rank is not None else 0.0
        if metric.startswith("hit_at_"):
            rank = ordered_rank(scored["scores"], target)
            return float(rank is not None and rank <= int(metric.removeprefix("hit_at_")))
        if metric == "correct_accept":
            return float(accepted and top == target)
        if metric == "wrong_accept":
            return float(accepted and top != target)
        raise PictureMatchError(f"unknown picture-match metric {metric}")

    return profile


def profile_metrics() -> list[Any]:
    from stratamodels.evals.metrics import Metric

    names = ("mrr", "hit_at_1", "hit_at_3", "coverage", "false_accept", "abstention", "correct_accept", "wrong_accept")
    lower = {"abstention", "wrong_accept", "false_accept"}
    return [
        Metric(
            f"{split}_{metric}",
            "mean" if metric == "mrr" else "binary",
            "lower" if metric in lower else "higher",
            f"{split} picture-match {metric}; known-only ranks/coverage and adjudicated unknown false accepts are distinct cohorts.",
            score=_profile(split, metric),
        )
        for split in ("tune", "holdout")
        for metric in names
    ]
