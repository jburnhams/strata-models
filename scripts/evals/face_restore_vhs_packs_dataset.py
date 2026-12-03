"""Build a local-only VHS face restoration eval dataset (`face-restore-vhs-packs-archive`).

Evaluates `face-restore-ref` (`ReF-LDM` vs `c5-blend`) directly on RAW VHS face crops (no SeedVR2 pre-generation),
comparing three conditioning reference pools:
  - `raw_vhs`: top-5 sharpest real VHS stills (disjoint from test crops & held-out truth)
  - `pack`: the 5-pose generated reference pack (`?variant=crop`)
  - `mix`: 3 generated pack poses (`front`, `left_30`, `right_30`) + 2 sharpest real VHS stills

Privacy (D1, D26): outputs go under gitignored `data/evals/` with anonymous `p<id>` tags.

Usage:
    uv run python scripts/evals/face_restore_vhs_packs_dataset.py --register
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_generate_dataset import DEFAULT_URL, _embed_adaface, _get, _post, _save_head_crop

CAST_IDS = (1, 11, 12, 15, 16)
POSES = ("front", "left_30", "right_30", "left_45", "right_45")  # the five poses a complete pack has (faces/packs.py)
MIX_POSES = ("front", "left_30", "right_30")


def _unit_mean(vecs: list[list[float]]) -> list[float]:
    dim = len(vecs[0])
    acc = [0.0] * dim
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        for i, x in enumerate(v):
            acc[i] += x / n
    mn = math.sqrt(sum(x * x for x in acc)) or 1.0
    return [x / mn for x in acc]


def build_dataset(url: str, crops_dir: Path, *, per_person: int = 5) -> list[dict]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    person_holdout_embs: dict[int, list[list[float]]] = {}
    person_data: dict[int, dict] = {}

    for pid in CAST_IDS:
        # 1. Fetch newly generated 5-pose reference pack crops
        packs = _get(url, f"/api/identities/{pid}/reference-packs").get("items") or []
        if not packs:
            raise RuntimeError(f"no reference pack for identity {pid}")
        pk = packs[0]
        pack_id = pk["id"]
        done = {s["pose"]: s for s in pk.get("slots") or [] if s.get("status") == "done"}
        if set(done) != set(POSES):
            raise RuntimeError(
                f"identity {pid}: pack {pack_id} must have all of {list(POSES)} done, has {sorted(done)}"
            )
        pack_refs: list[dict] = []
        for pose in POSES:
            # The pack id is in the name: a newer pack for the same person must not reuse an older pack's cached pictures.
            rp = crops_dir / f"p{pid}_pack{pack_id}_{pose}.png"
            if not rp.is_file():
                with urllib.request.urlopen(
                    f"{url.rstrip('/')}/api/identities/{pid}/reference-packs/{pack_id}/images/{pose}?variant=crop",
                    timeout=30,
                ) as r:
                    rp.write_bytes(r.read())
            pack_refs.append({"path": str(rp), "pose": pose})

        # 2. Fetch real 1989 VHS faces via POST /api/identities/{pid}/references (k=40, max_age_gap_years=1.0)
        sel = _post(
            url,
            f"/api/identities/{pid}/references",
            {"target_taken_at": 629683200.0, "k": 40, "max_age_gap_years": 1.0, "strategy": "d17"},
        )
        sel_refs = sel.get("references") or []

        # Save crops for top 16 faces (first 5 = raw_vhs refs, next 5 = test degraded inputs, next 6 = held-out truth)
        saved_crops: list[dict] = []
        for r in sel_refs:
            fid = int(r["face_id"])
            f = _get(url, f"/api/faces/{fid}")
            img = _get(url, f"/api/faces/images/{f['image_id']}")
            if img.get("capture_type") != "video_frame":  # a VHS experiment: no ordinary photos from the same year
                continue
            src = img.get("path")
            if not src or not os.path.isfile(str(src)):
                continue
            cp = crops_dir / f"p{pid}_vhs_f{fid}.jpg"
            if not cp.is_file() and not _save_head_crop(str(src), f["box"], cp):
                continue
            saved_crops.append({"face_id": fid, "path": str(cp), "det_score": float(f.get("det_score") or 0.0)})
            if len(saved_crops) >= 16:
                break

        if len(saved_crops) < 12:
            raise RuntimeError(f"identity {pid} only has {len(saved_crops)} readable VHS faces")

        raw_vhs_refs = [{"path": c["path"], "face_id": c["face_id"]} for c in saved_crops[:5]]
        test_crops = saved_crops[5 : 5 + per_person]
        holdout_crops = saved_crops[5 + per_person : 5 + per_person + 6]

        holdout_embs = [e for e in _embed_adaface(url, [{"path": c["path"]} for c in holdout_crops]) if e]
        person_holdout_embs[pid] = holdout_embs
        person_data[pid] = {
            "pack_refs": pack_refs,
            "raw_vhs_refs": raw_vhs_refs,
            "mix_refs": [r for r in pack_refs if r["pose"] in MIX_POSES] + raw_vhs_refs[:2],
            "test_crops": test_crops,
        }
        print(
            f"p{pid}: {len(pack_refs)} pack refs, {len(raw_vhs_refs)} raw VHS refs, "
            f"{len(test_crops)} test crops, {len(holdout_embs)} holdout truth",
            flush=True,
        )

    items: list[dict] = []
    for pid in CAST_IDS:
        pd = person_data[pid]
        truth_embedding = _unit_mean(person_holdout_embs[pid])
        sibling_embs = [e for other_pid, embs in person_holdout_embs.items() if other_pid != pid for e in embs[:3]]

        # Embed union of all ref paths for accurate per-arm face_copy_paste scoring
        union_paths = list(
            dict.fromkeys(
                [r["path"] for r in pd["raw_vhs_refs"]]
                + [r["path"] for r in pd["pack_refs"]]
                + [r["path"] for r in pd["mix_refs"]]
            )
        )
        union_embs = _embed_adaface(url, [{"path": p} for p in union_paths])
        ref_embs_by_path = {p: emb for p, emb in zip(union_paths, union_embs, strict=True) if emb}
        test_embs = _embed_adaface(url, [{"path": c["path"]} for c in pd["test_crops"]])

        for idx, (tc, deg_emb) in enumerate(zip(pd["test_crops"], test_embs, strict=True)):
            items.append(
                {
                    "id": f"p{pid}_vhs_{idx}",
                    "input": {
                        "path": tc["path"],
                        "references": pd["raw_vhs_refs"],
                        "ref_sets": {
                            "raw_vhs": pd["raw_vhs_refs"],
                            "pack": pd["pack_refs"],
                            "mix": pd["mix_refs"],
                        },
                    },
                    "reference": {
                        "truth_embedding": truth_embedding,
                        "degraded_embedding": deg_emb,
                        "ref_embeddings": [
                            ref_embs_by_path[r["path"]] for r in pd["raw_vhs_refs"] if r["path"] in ref_embs_by_path
                        ],
                        "ref_embeddings_by_path": ref_embs_by_path,
                        "sibling_embeddings": sibling_embs,
                    },
                }
            )
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--name", default="face-restore-vhs-packs-archive")
    ap.add_argument("--out", default="data/evals/datasets/face-restore-vhs-packs-archive.jsonl")
    ap.add_argument("--crops-dir", default="data/evals/face-restore-vhs-packs-crops")
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()

    items = build_dataset(args.url, Path(args.crops_dir))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"Wrote {len(items)} items to {out_path}")
    if args.register:
        _post(
            args.url,
            f"/api/evals/datasets/{args.name}",
            {"items": items, "description": "Raw VHS face restoration: raw VHS refs vs generated 5-pose packs"},
        )
        print(f"Registered dataset {args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
