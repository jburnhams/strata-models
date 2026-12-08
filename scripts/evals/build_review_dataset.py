"""Builds the one-shot review dataset: each PR's numbered diff as one job, with the reviewer comments a consensus wants as the reference.

The inputs are the caller's, not this repo's: a folder of per-PR diffs ({repo, number, head, merge_base, chars, diff}), the consensus
labels (consensus.json: candidate id -> "wanted" | "not_wanted") and the candidate list (candidates.jsonl: reviewer comments with path,
line and ref). The output is a JSON-lines file for the data folder's evals/datasets (it names private PRs, so it stays out of git).

Usage: build_review_dataset.py <diffs-dir> <consensus.json> <candidates.jsonl> <out.jsonl> [--max-chars 150000]
"""

import argparse
import hashlib
import json
import pathlib

SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {
        "path": {"type": "string"}, "line": {"type": "integer"},
        "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
        "title": {"type": "string"}, "body": {"type": "string"}},
        "required": ["path", "line", "severity", "title", "body"], "additionalProperties": False}}},
    "required": ["findings"],
    "additionalProperties": False,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("diffs")
    ap.add_argument("consensus")
    ap.add_argument("candidates")
    ap.add_argument("out")
    ap.add_argument("--max-chars", type=int, default=150_000)
    a = ap.parse_args()
    consensus = json.loads(pathlib.Path(a.consensus).read_text())
    cands = [json.loads(line) for line in pathlib.Path(a.candidates).read_text().splitlines() if line.strip()]
    wanted: dict[str, list[dict]] = {}
    for c in cands:
        if c.get("source") == "reviewer" and consensus.get(c["id"]) == "wanted":
            wanted.setdefault(c["ref"], []).append({"path": c["path"], "line": int(c["line"]), "id": c["id"]})
    rows, skipped = [], []
    for f in sorted(pathlib.Path(a.diffs).glob("*.json")):
        d = json.loads(f.read_text())
        ref = f"jburnhams/{d['repo']}#{d['number']}"
        if d["chars"] > a.max_chars:
            skipped.append((ref, d["chars"]))
            continue
        rows.append({
            "id": f"{d['repo']}#{d['number']}",
            "input": {"prompt": "Review this pull request diff.\n\n" + d["diff"], "schema": SCHEMA, "max_tokens": 8000},
            "reference": {"wanted": wanted.get(ref, [])},
            "tags": {"repo": d["repo"], "head": d["head"], "chars": d["chars"]},
        })
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    pathlib.Path(a.out).write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()[:12]
    print(f"{len(rows)} items written to {a.out} (sha {digest}); skipped over {a.max_chars} chars: {skipped}")


if __name__ == "__main__":
    main()
