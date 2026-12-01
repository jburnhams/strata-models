"""Build a local-only F18 identity-conditioned portrait generation eval dataset from verified DOB-annotated people
in strata-models' face store (`visual-research/design/faces/experiments.md` F18 / G-E1).

For each held-out sharp target face (IOD >= 40 px, det_score >= 0.75):
  - Saves padded head-and-shoulders reference crops (2.6x face box) under gitignored `data/evals/<name>/crops/`
    so every conditioning reference contains only the verified subject with full head/hair context.
  - Selects up to 4 event-separated `near_age` references (other UTC days, within ±3 years of target age).
  - Selects up to 4 event-separated `cross_age` references (other UTC days, >= 8 years gap when available, else
    farthest available days) to directly test cross-decade target-age reference synthesis.
  - Computes untouched `face-judge` (AdaFace IR-101) embeddings for held-out truth, conditioning references, and
    nearest other family members (`sibling_embeddings`).

Privacy (visual-research D1, D26): outputs go under gitignored `data/evals/` with anonymous `p<id>` tags; names and
photos are never written to tracked files.

Usage:
    STRATA_DB_LIVE=1 STRATA_DB_DATABASE=omarchy uv run python scripts/evals/face_generate_dataset.py \\
        --name face-generate-archive --per-person 4 --register
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps
from strata_python.clients.faces import age_band

DEFAULT_URL = os.environ.get("STRATA_MODELS_URL", "http://127.0.0.1:8366").rstrip("/")
CROP_SCALE = 2.6
CROP_MAX_SIDE = 768


def _get(url: str, path: str) -> dict:
    with urllib.request.urlopen(url + path, timeout=30) as resp:
        return json.loads(resp.read())


def _post(url: str, path: str, body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def _day_key(taken_at: float) -> str:
    return datetime.datetime.fromtimestamp(taken_at, tz=datetime.UTC).strftime("%Y-%m-%d")


def _open_upright(path: str) -> Image.Image:
    try:
        from strata_python import images as _sp_images

        return _sp_images.open_upright(path).convert("RGB")
    except Exception:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")


def _save_head_crop(src_path: str, box: list[float], dst_path: Path) -> bool:
    if dst_path.is_file():
        return True
    try:
        im = _open_upright(src_path)
    except Exception:
        return False
    w, h = im.size
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 1.0) * CROP_SCALE
    # Shift slightly up so hair and shoulders are both framed nicely
    cy_shifted = cy - side * 0.04
    ix0 = max(0, int(round(cx - side * 0.5)))
    iy0 = max(0, int(round(cy_shifted - side * 0.5)))
    ix1 = min(w, int(round(cx + side * 0.5)))
    iy1 = min(h, int(round(cy_shifted + side * 0.5)))
    if ix1 - ix0 < 40 or iy1 - iy0 < 40:
        return False
    crop = im.crop((ix0, iy0, ix1, iy1))
    if max(crop.size) > CROP_MAX_SIDE:
        crop.thumbnail((CROP_MAX_SIDE, CROP_MAX_SIDE), Image.Resampling.LANCZOS)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst_path, format="JPEG", quality=95)
    return True


def _embed_adaface(url: str, items: list[dict]) -> list[list[float]]:
    """Run `face-judge` (AdaFace IR-101) via strata-models HTTP jobs API in batches of 64."""
    import time

    out: list[list[float]] = []
    for i in range(0, len(items), 64):
        chunk = items[i : i + 64]
        job = _post(url, "/api/jobs", {"role": "face-judge", "params": {"items": chunk}})
        jid = job["id"]
        while job.get("status") in {"queued", "running"}:
            time.sleep(0.5)
            job = _get(url, f"/api/jobs/{jid}")
        if job.get("status") != "done":
            raise RuntimeError(f"face-judge job failed: {job.get('error') or job.get('status')}")
        res_items = (job.get("result") or {}).get("items") or []
        out.extend([it["embedding"] for it in res_items])
    return out


def build_dataset(
    url: str,
    out_dir: Path,
    *,
    per_person: int = 4,
    num_refs: int = 4,
    min_iod: float = 40.0,
    min_det: float = 0.75,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    crops_dir = out_dir / "crops"
    people = [p for p in _get(url, "/api/identities?limit=1000")["items"] if p["fields"].get("birth_date")]
    image_cache: dict[int, dict] = {}

    def _get_img(iid: int) -> dict:
        if iid not in image_cache:
            image_cache[iid] = _get(url, f"/api/faces/images/{iid}")
        return image_cache[iid]

    # Collect one sharp face per UTC day per person
    pool_by_person: dict[int, list[dict]] = {}
    for p in people:
        pid = int(p["id"])
        faces = _get(url, f"/api/identities/{pid}/faces?status=confirmed&limit=5000")["items"]
        best_per_day: dict[str, dict] = {}
        for f in faces:
            if float(f.get("det_score") or 0.0) < min_det:
                continue
            if float(f.get("iod_px") or 0.0) < min_iod:
                continue
            age = f.get("implied_age_years")
            if age is None or not f.get("box") or not f.get("kps"):
                continue
            img = _get_img(int(f["image_id"]))
            taken_at = img.get("taken_at")
            path = img.get("path")
            if taken_at is None or not path or not os.path.isfile(path):
                continue
            day = _day_key(float(taken_at))
            rec = {
                "face_id": int(f["id"]),
                "image_id": int(f["image_id"]),
                "person_id": pid,
                "path": str(path),
                "box": f["box"],
                "kps": f["kps"],
                "iod_px": float(f["iod_px"]),
                "det_score": float(f["det_score"]),
                "taken_at": float(taken_at),
                "day": day,
                "age_years": float(age),
                "age_band": age_band(float(age)),
            }
            prev = best_per_day.get(day)
            if prev is None or (rec["iod_px"], rec["det_score"]) > (prev["iod_px"], prev["det_score"]):
                best_per_day[day] = rec
        recs = sorted(best_per_day.values(), key=lambda r: r["age_years"])
        if len(recs) >= num_refs + 2:
            pool_by_person[pid] = recs

    # Sample targets across each person's age span (evenly spaced quantiles so cross-age spans are well covered)
    selected_targets: list[dict] = []
    for _pid, recs in sorted(pool_by_person.items()):
        n = len(recs)
        if n <= per_person:
            chosen = list(recs)
        else:
            idxs = sorted({int(round(i * (n - 1) / max(per_person - 1, 1))) for i in range(per_person)})
            chosen = [recs[i] for i in idxs]
        selected_targets.extend(chosen)

    # Collect all unique faces needing AdaFace embeddings + head crops
    face_by_id: dict[int, dict] = {}
    items_draft: list[dict] = []
    for target in selected_targets:
        pid = target["person_id"]
        others = [r for r in pool_by_person[pid] if r["day"] != target["day"]]
        if len(others) < num_refs:
            continue
        # Near-age references: closest in chronological age (within ±3y preferred, else nearest)
        by_near = sorted(others, key=lambda r: (abs(r["age_years"] - target["age_years"]), -r["iod_px"]))
        near_refs = by_near[:num_refs]
        # Cross-age references: farthest in chronological age (>= 8y gap if available)
        by_far = sorted(others, key=lambda r: (-abs(r["age_years"] - target["age_years"]), -r["iod_px"]))
        cross_refs = by_far[:num_refs]

        # Save head crops for all selected refs
        near_entries: list[dict] = []
        for r in near_refs:
            crop_p = crops_dir / f"p{pid}_f{r['face_id']}.jpg"
            if _save_head_crop(r["path"], r["box"], crop_p):
                near_entries.append(
                    {
                        "path": str(crop_p),
                        "face_id": r["face_id"],
                        "age_years": round(r["age_years"], 2),
                        "age_gap_years": round(r["age_years"] - target["age_years"], 2),
                    }
                )
                face_by_id[r["face_id"]] = r
        cross_entries: list[dict] = []
        for r in cross_refs:
            crop_p = crops_dir / f"p{pid}_f{r['face_id']}.jpg"
            if _save_head_crop(r["path"], r["box"], crop_p):
                cross_entries.append(
                    {
                        "path": str(crop_p),
                        "face_id": r["face_id"],
                        "age_years": round(r["age_years"], 2),
                        "age_gap_years": round(r["age_years"] - target["age_years"], 2),
                    }
                )
                face_by_id[r["face_id"]] = r
        if not near_entries or not cross_entries:
            continue
        face_by_id[target["face_id"]] = target
        items_draft.append(
            {
                "target": target,
                "near": near_entries,
                "cross": cross_entries,
            }
        )

    # Also embed up to 3 representative faces per person for sibling/other-family gallery embeddings
    rep_ids_by_person: dict[int, list[int]] = {}
    for pid, recs in pool_by_person.items():
        picks = rng.sample(recs, min(3, len(recs)))
        rep_ids_by_person[pid] = [r["face_id"] for r in picks]
        for r in picks:
            face_by_id[r["face_id"]] = r

    # Batch-embed all unique faces with untouched AdaFace (`face-judge`)
    ordered_ids = sorted(face_by_id)
    judge_inputs = [{"path": face_by_id[fid]["path"], "kps": face_by_id[fid]["kps"]} for fid in ordered_ids]
    embs = _embed_adaface(url, judge_inputs)
    emb_by_id = dict(zip(ordered_ids, embs))

    # Build final eval dataset items
    final_items: list[dict] = []
    for d in items_draft:
        t = d["target"]
        pid = t["person_id"]
        sibling_embs = [
            emb_by_id[fid] for other_pid, fids in rep_ids_by_person.items() if other_pid != pid for fid in fids
        ]
        near_gap = sum(abs(r["age_gap_years"]) for r in d["near"]) / len(d["near"])
        cross_gap = sum(abs(r["age_gap_years"]) for r in d["cross"]) / len(d["cross"])
        final_items.append(
            {
                "id": f"p{pid}_f{t['face_id']}",
                "tags": [f"p{pid}", f"band_{t['age_band']}", "has_cross_8y" if cross_gap >= 8.0 else "narrow_span"],
                "input": {
                    "references": d["near"],
                    "cross_age_references": d["cross"],
                    "target_age": round(t["age_years"], 2),
                    "person_id": f"p{pid}",
                    "age_band": t["age_band"],
                },
                "reference": {
                    "truth_embedding": emb_by_id[t["face_id"]],
                    "ref_embeddings": [emb_by_id[r["face_id"]] for r in d["near"]],
                    "cross_ref_embeddings": [emb_by_id[r["face_id"]] for r in d["cross"]],
                    "sibling_embeddings": sibling_embs,
                    "target_age_years": round(t["age_years"], 2),
                    "mean_near_gap_years": round(near_gap, 2),
                    "mean_cross_gap_years": round(cross_gap, 2),
                },
            }
        )
    return final_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--name", default="face-generate-archive")
    ap.add_argument("--per-person", type=int, default=4)
    ap.add_argument("--num-refs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    ap.add_argument("--pose-out", default="", help="Optional path to also emit the 5-angle pose eval dataset JSONL")
    args = ap.parse_args()

    crops_root = Path("data/evals") / f"{args.name}-crops"
    crops_root.mkdir(parents=True, exist_ok=True)
    items = build_dataset(args.url, crops_root, per_person=args.per_person, num_refs=args.num_refs, seed=args.seed)
    out_jsonl = Path(args.out) if args.out else Path("data/evals/datasets") / f"{args.name}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items to {out_jsonl}")

    if args.pose_out:
        poses = (
            ("front", 0.0),
            ("left_30", -30.0),
            ("right_30", 30.0),
            ("left_45", -45.0),
            ("right_45", 45.0),
        )
        by_person: dict[str, list[dict]] = {}
        for it in items:
            by_person.setdefault(it["input"]["person_id"], []).append(it)
        pose_items: list[dict] = []
        for pid, group in sorted(by_person.items()):
            base = group[len(group) // 2]
            for pose_name, yaw in poses:
                pose_items.append(
                    {
                        "id": f"{base['id']}_{pose_name}",
                        "tags": [pid, f"pose_{pose_name}", "turned" if abs(yaw) > 0 else "frontal"],
                        "input": {**base["input"], "pose": pose_name, "target_yaw": yaw},
                        "reference": {**base["reference"], "pose": pose_name, "target_yaw": yaw},
                    }
                )
        pose_path = Path(args.pose_out)
        pose_path.parent.mkdir(parents=True, exist_ok=True)
        with pose_path.open("w", encoding="utf-8") as fh:
            for it in pose_items:
                fh.write(json.dumps(it) + "\n")
        print(f"wrote {len(pose_items)} pose items to {pose_path}")
    for it in items:
        ref = it["reference"]
        print(
            f"  {it['id']}: age={ref['target_age_years']:.1f}y "
            f"near_gap={ref['mean_near_gap_years']:.1f}y cross_gap={ref['mean_cross_gap_years']:.1f}y "
            f"tags={it['tags']}"
        )


if __name__ == "__main__":
    main()
