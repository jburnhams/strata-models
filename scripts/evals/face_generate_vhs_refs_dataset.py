"""Build a local-only VHS reference-count & per-pose selection eval dataset (`face-generate-vhs-refs-archive`).

Evaluates InstantID SDXL specifically on VHS `video_frame` stills from `strata-reels` across all 5 target poses
(`front` 0 deg, `left_30` -30 deg, `right_30` +30 deg, `left_45` -45 deg, `right_45` +45 deg), comparing:
  - `d17`: shared D17-ranked VHS refs (N = 4, 8, 16, 24)
  - `pose_matched`: VHS refs closest to each slot's target yaw (N = 5, 8, 16 per pose)

Holds out 6 diverse VHS faces per person (never in conditioning refs) for ground-truth AdaFace identity scoring,
plus sibling/other-cast embeddings for `face_sibling_margin`.

Privacy (D1, D26): outputs go under gitignored `data/evals/` with anonymous `p<id>` tags.

Usage:
    uv run python scripts/evals/face_generate_vhs_refs_dataset.py --register
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_generate_dataset import DEFAULT_URL, _embed_adaface, _get, _post, _save_head_crop

POSES: tuple[tuple[str, float], ...] = (
    ("front", 0.0),
    ("left_30", -30.0),
    ("right_30", 30.0),
    ("left_45", -45.0),
    ("right_45", 45.0),
)

DEFAULT_PEOPLE: tuple[tuple[int, str], ...] = (
    (1, "boy"),
    (11, "man"),
    (12, "girl"),
    (15, "girl"),
    (16, "woman"),
)


def _all_confirmed_vhs(url: str, pid: int) -> list[dict]:
    out: list[dict] = []
    for off in range(0, 5000, 500):
        page = _get(url, f"/api/identities/{pid}/faces?status=confirmed&limit=500&offset={off}")["items"]
        out.extend(f for f in page if f.get("capture_type") == "video_frame" and f.get("taken_at") is not None)
        if len(page) < 500:
            break
    return out


def _yaw_of(face: dict) -> float | None:
    pose = face.get("pose")
    if isinstance(pose, list) and len(pose) >= 2:
        return float(pose[1])
    return None


def build_vhs_dataset(
    url: str,
    crops_dir: Path,
    *,
    holdout_per_person: int = 6,
    max_shared: int = 24,
    max_per_pose: int = 16,
) -> list[dict]:
    image_cache: dict[int, dict] = {}

    def _get_img(iid: int) -> dict:
        if iid not in image_cache:
            image_cache[iid] = _get(url, f"/api/faces/images/{iid}")
        return image_cache[iid]

    person_vhs: dict[int, list[dict]] = {}
    person_holdout_embs: dict[int, list[list[float]]] = {}
    person_pool: dict[int, list[dict]] = {}
    person_age: dict[int, float] = {}

    for pid, _gender in DEFAULT_PEOPLE:
        vhs = _all_confirmed_vhs(url, pid)
        # Materialise head crops for every usable VHS face
        usable: list[dict] = []
        for f in vhs:
            if not f.get("box"):
                continue
            img = _get_img(int(f["image_id"]))
            src = img.get("path")
            if not src or not os.path.isfile(str(src)):
                continue
            fid = int(f["id"])
            crop_p = crops_dir / f"p{pid}_f{fid}.jpg"
            if not _save_head_crop(str(src), f["box"], crop_p):
                continue
            usable.append(
                {
                    "face_id": fid,
                    "image_id": int(f["image_id"]),
                    "path": str(crop_p),
                    "age_years": f.get("effective_age_years") or f.get("implied_age_years"),
                    "iod_px": float(f.get("iod_px") or 0.0),
                    "det_score": float(f.get("det_score") or 0.0),
                    "yaw": _yaw_of(f),
                    "taken_at": float(f["taken_at"]),
                }
            )
        if len(usable) < holdout_per_person + 8:
            print(f"Skipping p{pid}: only {len(usable)} usable VHS faces", file=sys.stderr)
            continue
        # Sort by sharpness/size and pick evenly spaced holdout faces across the quality distribution
        usable.sort(key=lambda x: (x["iod_px"], x["det_score"]), reverse=True)
        step = max(1, len(usable) // holdout_per_person)
        holdout_idx = {i * step for i in range(holdout_per_person) if i * step < len(usable)}
        holdout = [usable[i] for i in sorted(holdout_idx)]
        pool = [usable[i] for i in range(len(usable)) if i not in holdout_idx]

        # Embed holdout faces with AdaFace in one batch for ground-truth identity scoring
        h_embs = [e for e in _embed_adaface(url, [{"path": h["path"]} for h in holdout]) if e]
        if not h_embs:
            continue
        person_vhs[pid] = usable
        person_holdout_embs[pid] = h_embs
        person_pool[pid] = pool
        ages = [float(x["age_years"]) for x in usable if x["age_years"] is not None]
        person_age[pid] = round(sum(ages) / len(ages), 1) if ages else 10.0

    items: list[dict] = []
    for pid, gender in DEFAULT_PEOPLE:
        if pid not in person_pool:
            continue
        pool = person_pool[pid]
        target_age = person_age[pid]
        sibling_embs = [emb for other_pid, embs in person_holdout_embs.items() if other_pid != pid for emb in embs[:3]]

        # Shared D17-like ranking (IOD + frontal preference)
        def _shared_score(r: dict) -> float:
            iod_term = min(1.5, math.sqrt(max(r["iod_px"], 16.0) / 64.0))
            yaw_pen = 1.0 / (1.0 + abs(r["yaw"] or 0.0) / 45.0)
            return iod_term * yaw_pen

        shared_sorted = sorted(pool, key=_shared_score, reverse=True)[:max_shared]
        shared_total = sum(_shared_score(r) for r in shared_sorted) or 1.0
        shared_refs = [
            {
                "path": r["path"],
                "face_id": r["face_id"],
                "age_years": round(float(r["age_years"]), 2) if r["age_years"] is not None else None,
                "age_gap_years": 0.0,
                "weight": round(_shared_score(r) / shared_total, 6),
                "iod_px": round(r["iod_px"], 1),
                "yaw": round(r["yaw"], 2) if r["yaw"] is not None else None,
            }
            for r in shared_sorted
        ]

        pose_refs_by_name: dict[str, list[dict]] = {}
        union_paths: list[str] = []
        seen_paths: set[str] = set()
        for r in shared_refs:
            if r["path"] not in seen_paths:
                seen_paths.add(r["path"])
                union_paths.append(r["path"])

        for pose_name, target_yaw in POSES:
            # Per-pose ranking: closest yaw to target_yaw, weighted by IOD
            def _pose_score(r: dict, ty: float = target_yaw) -> float:
                yaw = r["yaw"]
                ang = abs(yaw - ty) if yaw is not None else 45.0
                iod_term = min(1.5, math.sqrt(max(r["iod_px"], 16.0) / 64.0))
                return iod_term * math.exp(-ang / 20.0)

            pose_sorted = sorted(pool, key=_pose_score, reverse=True)[:max_per_pose]
            pose_total = sum(_pose_score(r) for r in pose_sorted) or 1.0
            pose_refs = [
                {
                    "path": r["path"],
                    "face_id": r["face_id"],
                    "age_years": round(float(r["age_years"]), 2) if r["age_years"] is not None else None,
                    "age_gap_years": 0.0,
                    "weight": round(_pose_score(r) / pose_total, 6),
                    "iod_px": round(r["iod_px"], 1),
                    "yaw": round(r["yaw"], 2) if r["yaw"] is not None else None,
                }
                for r in pose_sorted
            ]
            pose_refs_by_name[pose_name] = pose_refs
            for r in pose_refs:
                if r["path"] not in seen_paths:
                    seen_paths.add(r["path"])
                    union_paths.append(r["path"])

        union_embs = _embed_adaface(url, [{"path": p} for p in union_paths])
        ref_embs_by_path = {p: emb for p, emb in zip(union_paths, union_embs, strict=True) if emb}
        shared_embs = [ref_embs_by_path[r["path"]] for r in shared_refs if r["path"] in ref_embs_by_path]

        for pose_name, target_yaw in POSES:
            pose_refs = pose_refs_by_name[pose_name]
            item_paths = {r["path"] for r in shared_refs} | {r["path"] for r in pose_refs}
            item_embs_by_path = {p: ref_embs_by_path[p] for p in item_paths if p in ref_embs_by_path}
            holdouts = person_holdout_embs[pid]
            dim = len(holdouts[0])
            mean_t = [0.0] * dim
            for vec in holdouts:
                vnorm = math.sqrt(sum(x * x for x in vec)) or 1.0
                for j, x in enumerate(vec):
                    mean_t[j] += x / vnorm
            mnorm = math.sqrt(sum(x * x for x in mean_t)) or 1.0
            truth_embedding = [x / mnorm for x in mean_t]
            items.append(
                {
                    "id": f"p{pid}_{pose_name}",
                    "input": {
                        "target_age": round(target_age),
                        "gender": gender,
                        "pose": pose_name,
                        "target_yaw": target_yaw,
                        "references": shared_refs,
                        "ref_sets": {
                            "d17": shared_refs,
                            "pose_matched": pose_refs,
                        },
                    },
                    "reference": {
                        "target_age": target_age,
                        "target_yaw": target_yaw,
                        "truth_embedding": truth_embedding,
                        "truth_embeddings": holdouts,
                        "ref_embeddings": shared_embs,
                        "ref_embeddings_by_path": item_embs_by_path,
                        "near_ref_embeddings": shared_embs,
                        "sibling_embeddings": sibling_embs,
                    },
                }
            )
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--name", default="face-generate-vhs-refs-archive")
    ap.add_argument("--out", default="data/evals/datasets/face-generate-vhs-refs-archive.jsonl")
    ap.add_argument("--crops-dir", default="data/evals/face-generate-vhs-crops")
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    crops_dir = Path(args.crops_dir).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    items = build_vhs_dataset(args.url, crops_dir)
    out_path.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    print(f"Wrote {len(items)} VHS pose items -> {out_path}")

    if args.register:
        resp = _post(
            args.url,
            "/api/evals/datasets",
            {
                "name": args.name,
                "role": "face-generate",
                "path": str(out_path),
                "description": "VHS video_frame reference-count & per-pose conditioning eval (5 people x 5 poses)",
            },
        )
        print("Registered dataset:", resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
