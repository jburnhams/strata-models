"""Build a local-only reference-count & selection-strategy eval dataset for `face-generate` (InstantID SDXL).

Reuses the exact held-out targets from `face-generate-archive.jsonl` (so metrics are directly comparable to F18) and
builds up to 16 event-separated conditioning references per target under 5 selection strategies:
  - `d17`: production `POST /api/identities/{id}/references` (strategy="d17": age kernel x quality norm x pose diversity)
  - `nearest_date`: pure chronological proximity (`strategy="nearest_date"`)
  - `farthest_point`: maximal pose diversity (`strategy="farthest_point"`)
  - `frontal_only`: D17 ranking filtered to near-frontal source faces (`|yaw| <= 15 deg`)
  - `highest_iod`: event-day deduped sharpest/largest faces (`iod_px` descending, ignoring age gap)

Each reference entry includes `{path, face_id, age_years, age_gap_years, weight, iod_px, yaw}` so `face-generate` can
sweep `max_refs = 1, 2, 4, 8, 16` and compare unweighted vs D17-weighted mean embeddings.

Privacy (visual-research D1, D26): outputs go under gitignored `data/evals/` with anonymous `p<id>` tags.

Usage:
    uv run python scripts/evals/face_generate_refs_dataset.py --register
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_generate_dataset import DEFAULT_URL, _embed_adaface, _get, _post, _save_head_crop


def _parse_item_ids(item_id: str) -> tuple[int, int]:
    # Format: p<pid>_f<fid>
    p_part, f_part = item_id.split("_f", 1)
    return int(p_part.lstrip("p")), int(f_part)


def build_refs_dataset(
    url: str,
    base_jsonl: Path,
    crops_dir: Path,
    *,
    max_refs: int = 16,
    min_iod: float = 40.0,
    min_det: float = 0.75,
) -> list[dict]:
    base_items = [json.loads(line) for line in base_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_cache: dict[int, dict] = {}
    faces_by_person: dict[int, dict[int, dict]] = {}

    def _get_img(iid: int) -> dict:
        if iid not in image_cache:
            image_cache[iid] = _get(url, f"/api/faces/images/{iid}")
        return image_cache[iid]

    def _get_faces(pid: int) -> dict[int, dict]:
        if pid not in faces_by_person:
            items = _get(url, f"/api/identities/{pid}/faces?status=confirmed&limit=5000")["items"]
            faces_by_person[pid] = {int(f["id"]): f for f in items}
        return faces_by_person[pid]

    def _materialise_refs(pid: int, raw_refs: list[dict], target_age: float) -> list[dict]:
        by_id = _get_faces(pid)
        out: list[dict] = []
        for r in raw_refs:
            fid = int(r["face_id"])
            f = by_id.get(fid)
            if f is None or not f.get("box") or not f.get("kps"):
                continue
            img = _get_img(int(f["image_id"]))
            src = img.get("path")
            if not src or not os.path.isfile(str(src)):
                continue
            crop_p = crops_dir / f"p{pid}_f{fid}.jpg"
            if not _save_head_crop(str(src), f["box"], crop_p):
                continue
            age_y = f.get("implied_age_years")
            gap = r.get("age_gap_years")
            if gap is None and age_y is not None:
                gap = abs(float(age_y) - target_age)
            pose = r.get("pose") or []
            yaw = round(float(pose[1]), 2) if len(pose) >= 2 else None
            out.append(
                {
                    "path": str(crop_p),
                    "face_id": fid,
                    "age_years": round(float(age_y), 2) if age_y is not None else None,
                    "age_gap_years": round(float(gap), 2) if gap is not None else None,
                    "weight": round(float(r.get("weight") or 1.0), 6),
                    "iod_px": round(float(f.get("iod_px") or 0.0), 1),
                    "yaw": yaw,
                }
            )
            if len(out) >= max_refs:
                break
        return out

    drafts: list[dict] = []
    need_embed: dict[int, dict] = {}

    for base in base_items:
        pid, target_fid = _parse_item_ids(base["id"])
        by_id = _get_faces(pid)
        target_face = by_id.get(target_fid)
        if target_face is None:
            continue
        target_img = _get_img(int(target_face["image_id"]))
        target_taken_at = target_img.get("taken_at")
        if target_taken_at is None:
            continue
        target_taken_at = float(target_taken_at)
        target_age = float(base["input"]["target_age"])

        common_body = {
            "target_taken_at": target_taken_at,
            "min_iod_px": min_iod,
            "exclude_image_ids": [int(target_face["image_id"])],
            "exclude_day_window_s": 86400.0,
        }

        d17_raw = _post(url, f"/api/identities/{pid}/references", {**common_body, "k": max_refs, "strategy": "d17"})
        nearest_raw = _post(
            url, f"/api/identities/{pid}/references", {**common_body, "k": max_refs, "strategy": "nearest_date"}
        )
        farthest_raw = _post(
            url, f"/api/identities/{pid}/references", {**common_body, "k": max_refs, "strategy": "farthest_point"}
        )
        # Eligible pool (non-generated, non-hidden-opt-in, >= min_det & min_iod, > 24h from target)
        tags_resp = _get(url, "/api/faces/tags")
        hidden_opt_in = {
            str(t["tag"]) for t in (tags_resp.get("items") or []) if t.get("opt_in") and not t.get("share_named")
        }
        best_per_day: dict[str, dict] = {}
        frontal_per_day: dict[str, dict] = {}
        for fid, f in by_id.items():
            if float(f.get("det_score") or 0.0) < min_det or float(f.get("iod_px") or 0.0) < min_iod:
                continue
            if not f.get("box") or not f.get("kps"):
                continue
            img = _get_img(int(f["image_id"]))
            if img.get("capture_type") in {"generated", "derivative"}:
                continue
            if set(img.get("tags") or ()) & hidden_opt_in:
                continue
            ta = img.get("taken_at")
            src = img.get("path")
            if ta is None or not src or not os.path.isfile(str(src)):
                continue
            if abs(float(ta) - target_taken_at) <= 86400.0:
                continue
            day = str(int(float(ta) // 86400))
            age_gap = abs(float(ta) - target_taken_at) / (365.25 * 86400.0)
            rec = {
                "face_id": fid,
                "iod_px": float(f["iod_px"]),
                "det_score": float(f["det_score"]),
                "age_gap_years": age_gap,
                "pose": f.get("pose") or [],
                "weight": 1.0,
            }
            prev = best_per_day.get(day)
            key = (rec["iod_px"], rec["det_score"])
            if prev is None or key > (float(prev["iod_px"]), float(prev["det_score"])):
                best_per_day[day] = rec
            pose = rec["pose"]
            if isinstance(pose, list) and len(pose) >= 2 and abs(float(pose[1])) <= 15.0:
                fprev = frontal_per_day.get(day)
                if fprev is None or (age_gap, -rec["iod_px"]) < (
                    float(fprev["age_gap_years"]),
                    -float(fprev["iod_px"]),
                ):
                    frontal_per_day[day] = rec

        # Frontal-only: filter near-frontal |yaw| <= 15 deg BEFORE day-dedup, then rank by age proximity + sharpness
        frontal_raw = sorted(frontal_per_day.values(), key=lambda r: (float(r["age_gap_years"]), -float(r["iod_px"])))[
            :max_refs
        ]

        # Highest-IOD: rank all eligible day-deduped confirmed faces by IOD before truncating
        highest_iod_raw = sorted(best_per_day.values(), key=lambda r: (r["iod_px"], r["det_score"]), reverse=True)[
            :max_refs
        ]

        ref_sets = {
            "d17": _materialise_refs(pid, d17_raw.get("references") or [], target_age),
            "nearest_date": _materialise_refs(pid, nearest_raw.get("references") or [], target_age),
            "farthest_point": _materialise_refs(pid, farthest_raw.get("references") or [], target_age),
            "frontal_only": _materialise_refs(pid, frontal_raw, target_age),
            "highest_iod": _materialise_refs(pid, highest_iod_raw, target_age),
        }
        if not ref_sets["d17"]:
            continue

        # Collect all unique faces referenced across all pools so we can embed them with untouched AdaFace
        for pool in ref_sets.values():
            for entry in pool:
                fid = entry["face_id"]
                if fid not in need_embed:
                    f = by_id[fid]
                    img = _get_img(int(f["image_id"]))
                    need_embed[fid] = {"path": str(img["path"]), "kps": f["kps"], "crop_path": entry["path"]}

        drafts.append({"base": base, "ref_sets": ref_sets})

    ordered_ids = sorted(need_embed)
    judge_inputs = [{"path": need_embed[fid]["path"], "kps": need_embed[fid]["kps"]} for fid in ordered_ids]
    embs = _embed_adaface(url, judge_inputs)
    emb_by_crop = {need_embed[fid]["crop_path"]: emb for fid, emb in zip(ordered_ids, embs)}

    final_items: list[dict] = []
    for d in drafts:
        base = d["base"]
        ref_sets = d["ref_sets"]
        item_paths = {entry["path"] for pool in ref_sets.values() for entry in pool}
        by_path = {p: emb_by_crop[p] for p in sorted(item_paths) if p in emb_by_crop}
        final_items.append(
            {
                "id": base["id"],
                "tags": list(base.get("tags") or []),
                "input": {
                    "references": ref_sets["d17"],
                    "ref_sets": ref_sets,
                    "target_age": base["input"]["target_age"],
                    "person_id": base["input"]["person_id"],
                    "age_band": base["input"]["age_band"],
                },
                "reference": {
                    **base["reference"],
                    "ref_embeddings": [by_path[e["path"]] for e in ref_sets["d17"] if e["path"] in by_path],
                    "ref_embeddings_by_path": by_path,
                },
            }
        )
    return final_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--base", default="data/evals/datasets/face-generate-archive.jsonl")
    ap.add_argument("--name", default="face-generate-refs-archive")
    ap.add_argument("--max-refs", type=int, default=16)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    crops_dir = Path("data/evals") / f"{args.name}-crops" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    items = build_refs_dataset(args.url, Path(args.base), crops_dir, max_refs=args.max_refs)
    out_jsonl = Path(args.out) if args.out else Path("data/evals/datasets") / f"{args.name}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")

    counts = {
        mode: round(sum(len(it["input"]["ref_sets"][mode]) for it in items) / max(len(items), 1), 1)
        for mode in ("d17", "nearest_date", "farthest_point", "frontal_only", "highest_iod")
    }
    mean_gaps = {
        mode: round(
            sum(
                sum(abs(r["age_gap_years"]) for r in it["input"]["ref_sets"][mode] if r["age_gap_years"] is not None)
                / max(len(it["input"]["ref_sets"][mode]), 1)
                for it in items
            )
            / max(len(items), 1),
            2,
        )
        for mode in ("d17", "nearest_date", "farthest_point", "frontal_only", "highest_iod")
    }
    print(f"Wrote {len(items)} items -> {out_jsonl}")
    print(f"Mean refs available per mode: {counts}")
    print(f"Mean age gap (years) per mode: {mean_gaps}")


if __name__ == "__main__":
    main()
