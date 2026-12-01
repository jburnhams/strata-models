"""Build a frozen, private face-restoration oracle dataset (WP0) for `strata-reels` people.

Follows visual-research `design/faces/experiments.md` (Common Rules):
- Splits targets and references by person and by event (never same image or same day).
- Respects `consent.allow_compose` (identities with `allow_compose: false` are excluded).
- Never writes family names into the dataset JSONL (uses anonymous `p<identity_id>`).
- Keeps all crops and manifests strictly local under `data/evals/` (gitignored).

Usage:
    # 1. Inspect readiness of people appearing in strata-reels (anonymized by default)
    uv run python scripts/evals/face_oracle.py readiness [--tag strata-reels] [--show-names]

    # 2. Build frozen synthetic-VHS + real-VHS oracle datasets in data/evals/datasets/
    uv run python scripts/evals/face_oracle.py build [--name face-oracle] [--tag strata-reels] [--embed]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import os
import sys
from collections import defaultdict
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from strata_python.clients import faces as fs  # noqa: E402
from strata_python.clients import models as sm  # noqa: E402

from stratamodels.evals import core as C  # noqa: E402

CROP_SIZE = 512
CROP_PAD = 1.6
DEFAULT_SCALES = (4, 8, 16)
DEFAULT_MIN_IOD = 40.0
DEFAULT_MIN_WIDTH = 96.0
EXCLUDED_REF_TAGS = frozenset({"strata-reels", "face-tracks-eval"})


def day_key(taken_at: float | None, image_id: int) -> str:
    """Calendar day key (`YYYY-MM-DD`) for event-disjoint splitting, falling back to `img:<id>` when undated."""
    if taken_at is None:
        return f"img:{image_id}"
    dt = datetime.datetime.fromtimestamp(float(taken_at), tz=datetime.UTC)
    return dt.strftime("%Y-%m-%d")


def is_sharp_face(
    face: dict[str, Any], *, min_iod: float = DEFAULT_MIN_IOD, min_width: float = DEFAULT_MIN_WIDTH
) -> bool:
    """Whether a face meets the sharp-reference native-pixel floor."""
    iod = face.get("iod_px")
    if iod is not None and float(iod) >= min_iod:
        return True
    width = face.get("width_px")
    return width is not None and float(width) >= min_width


def crop_bounds(w: int, h: int, box: list[float], pad: float = CROP_PAD) -> tuple[int, int, int, int]:
    """Square padded crop bounds `(left, top, right, bottom)` clamped to `(w, h)`."""
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0, 1.0) * pad
    half = side / 2.0
    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half)))
    right = min(w, int(round(cx + half)))
    bottom = min(h, int(round(cy + half)))
    if right <= left or bottom <= top:
        return 0, 0, w, h
    return left, top, right, bottom


def transform_kps(
    kps: list[list[float]] | None,
    bounds: tuple[int, int, int, int],
    size: int = CROP_SIZE,
) -> list[list[float]] | None:
    """Map 5-point landmarks from original image pixels into the resized `(size, size)` crop."""
    if not kps or len(kps) != 5:
        return None
    left, top, right, bottom = bounds
    cw = max(1, right - left)
    ch = max(1, bottom - top)
    sx = size / cw
    sy = size / ch
    return [[(float(x) - left) * sx, (float(y) - top) * sy] for x, y in kps]


def align_crop(img: Image.Image, box: list[float], size: int = CROP_SIZE, pad: float = CROP_PAD) -> Image.Image:
    """Extract a square upright RGB face crop padded by `pad` around `box` (`[x0, y0, x1, y1]`) and resized to `size`."""
    rgb = img.convert("RGB")
    bounds = crop_bounds(rgb.size[0], rgb.size[1], box, pad=pad)
    crop = rgb.crop(bounds)
    return crop.resize((size, size), Image.Resampling.LANCZOS)


def _seed_for(*parts: object) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode("utf8")).digest()
    return int.from_bytes(h[:8], "little")


def degrade_crop(img: Image.Image, scale: int, *, seed: int) -> Image.Image:
    """Deterministic synthetic VHS / low-res degradation at `scale` (4, 8, or 16):
    Gaussian blur -> downscale/upscale -> horizontal chroma smear -> tape grain -> mild JPEG ringing."""
    if scale < 2:
        raise ValueError(f"scale must be >= 2, got {scale}")
    rgb = img.convert("RGB")
    w, h = rgb.size
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=max(0.8, scale * 0.22)))
    small_w = max(8, w // scale)
    small_h = max(8, h // scale)
    down = blurred.resize((small_w, small_h), Image.Resampling.BOX)
    up = down.resize((w, h), Image.Resampling.BICUBIC)

    # VHS chroma smear: blur Cb and Cr channels more strongly than Y
    ycbcr = up.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    chroma_blur = max(1.0, scale * 0.45)
    cb_ch = cb_ch.filter(ImageFilter.GaussianBlur(radius=chroma_blur))
    cr_ch = cr_ch.filter(ImageFilter.GaussianBlur(radius=chroma_blur))
    smeared = Image.merge("YCbCr", (y_ch, cb_ch, cr_ch)).convert("RGB")

    # Deterministic tape grain
    rng = np.random.default_rng(seed)
    arr = np.asarray(smeared, dtype=np.float32)
    sigma = {4: 4.0, 8: 6.0, 16: 8.0}.get(scale, 6.0)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    noisy = Image.fromarray(np.clip(arr + noise, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # Mild JPEG ringing pass
    quality = {4: 75, 8: 60, 16: 45}.get(scale, 60)
    buf = io.BytesIO()
    noisy.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def split_targets_and_references(
    faces: list[dict[str, Any]],
    *,
    targets_per_person: int = 3,
    refs_per_person: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split one person's sharp faces into event-disjoint (target_faces, reference_faces).
    Targets and references never share an `image_id` or a calendar `day_key`."""
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in faces:
        by_day[day_key(f.get("taken_at"), int(f["image_id"]))].append(f)

    # Pick the sharpest face per day so every selected face is from a distinct event day
    best_per_day: list[tuple[str, dict[str, Any]]] = []
    for dk, group in by_day.items():
        group_sorted = sorted(
            group,
            key=lambda x: (float(x.get("iod_px") or 0.0), float(x.get("det_score") or 0.0), -int(x["id"])),
            reverse=True,
        )
        best_per_day.append((dk, group_sorted[0]))

    # Deterministic ordering by day_key so frozen splits are reproducible
    best_per_day.sort(key=lambda pair: (pair[0], int(pair[1]["id"])))
    if len(best_per_day) < 2:
        return [], []

    n_targets = min(targets_per_person, max(1, len(best_per_day) // 3))
    # Spread targets evenly across the timeline; remaining days form the reference pool
    step = len(best_per_day) / n_targets
    target_indices = {min(len(best_per_day) - 1, int(round((i + 0.5) * step)) - 1) for i in range(n_targets)}
    # Guarantee at least one day stays in references
    if len(target_indices) >= len(best_per_day):
        target_indices.remove(max(target_indices))

    targets = [best_per_day[i][1] for i in sorted(target_indices)]
    ref_candidates = [best_per_day[i][1] for i in range(len(best_per_day)) if i not in target_indices]
    ref_candidates.sort(
        key=lambda x: (float(x.get("iod_px") or 0.0), float(x.get("det_score") or 0.0), -int(x["id"])),
        reverse=True,
    )
    refs = ref_candidates[:refs_per_person]
    return targets, refs


def filter_disjoint_references(target: dict[str, Any], ref_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only references that do not share `image_id` or calendar `day_key` with `target`."""
    t_img = int(target["image_id"])
    t_day = day_key(target.get("taken_at"), t_img)
    return [
        r
        for r in ref_entries
        if int(r["image_id"]) != t_img and day_key(r.get("taken_at"), int(r["image_id"])) != t_day
    ]


def _allow_compose(identity: dict[str, Any]) -> bool:
    fields = identity.get("fields") or {}
    consent = fields.get("consent") or {}
    return consent.get("allow_compose") is not False


def _sibling_ids(identity: dict[str, Any]) -> list[int]:
    fields = identity.get("fields") or {}
    rels = fields.get("relatives") or []
    return [int(r["identity_id"]) for r in rels if r.get("relation") in ("sibling", "twin") and r.get("identity_id")]


def _open_image(path: str) -> Image.Image:
    try:
        from strata_python import images as sp_images

        return sp_images.open_upright(path)
    except Exception:
        return Image.open(path)


def collect_people(
    tag: str | None, *, all_people: bool = False, limit_people: int = 50
) -> tuple[list[int], dict[int, list[dict[str, Any]]]]:
    """Return `(identity_ids, vhs_faces_by_identity)` from the live face store."""
    vhs_by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if tag:
        for img in fs.images(tag=tag):
            for f in img.faces:
                if f.status == "confirmed" and f.identity_id is not None:
                    vhs_by_id[int(f.identity_id)].append(
                        {
                            "id": int(f.id),
                            "image_id": int(img.id),
                            "path": img.path,
                            "taken_at": img.taken_at,
                            "box": list(f.box),
                            "kps": [list(p) for p in f.kps],
                            "iod_px": f.iod_px,
                            "width_px": f.width_px,
                            "det_score": f.det_score,
                            "tags": list(img.tags),
                        }
                    )
    if all_people:
        people = sorted(fs.identities(), key=lambda p: p.faces, reverse=True)[:limit_people]
        ids = [int(p.id) for p in people]
    else:
        ids = sorted(vhs_by_id.keys(), key=lambda i: (-len(vhs_by_id[i]), i))
    return ids, vhs_by_id


def fetch_sharp_faces(
    identity_id: int,
    image_cache: dict[int, dict[str, Any]],
    *,
    min_iod: float,
    min_width: float,
    exclude_tags: frozenset[str] = EXCLUDED_REF_TAGS,
    page_size: int = 500,
) -> list[dict[str, Any]]:
    """Fetch confirmed sharp non-VHS faces with existing local files for `identity_id` across all pages."""
    sharp: list[dict[str, Any]] = []
    offset = 0
    while True:
        raw_faces = (
            sm.request("GET", f"/api/identities/{identity_id}/faces?limit={page_size}&offset={offset}").get("items")
            or []
        )
        for f in raw_faces:
            if not is_sharp_face(f, min_iod=min_iod, min_width=min_width):
                continue
            img_id = int(f["image_id"])
            img = image_cache.get(img_id)
            if img is None:
                img = sm.request("GET", f"/api/faces/images/{img_id}")
                image_cache[img_id] = img
            tags = set(img.get("tags") or [])
            if tags & exclude_tags:
                continue
            path = img.get("path")
            if not isinstance(path, str) or not os.path.isfile(path):
                continue
            sharp.append(
                {
                    "id": int(f["id"]),
                    "image_id": img_id,
                    "path": path,
                    "taken_at": img.get("taken_at"),
                    "box": list(f["box"]),
                    "kps": list(f.get("kps") or []),
                    "iod_px": f.get("iod_px"),
                    "width_px": f.get("width_px"),
                    "det_score": f.get("det_score"),
                }
            )
        if len(raw_faces) < page_size:
            break
        offset += len(raw_faces)
    return sharp


def cmd_readiness(args: argparse.Namespace) -> None:
    ids, vhs_by_id = collect_people(args.tag, all_people=args.all_people, limit_people=args.limit_people)
    excl = EXCLUDED_REF_TAGS | ({args.tag} if args.tag else set())
    image_cache: dict[int, dict[str, Any]] = {}
    header = f"{'person':<10} {'vhs':>5} {'sharp':>6} {'days':>5} {'birth':>6} {'sibs':>5} {'compose':>8}"
    if args.show_names:
        header += "  name"
    print(header)
    print("-" * len(header))
    ready_synth = ready_vhs = 0
    for pid in ids:
        ident = sm.request("GET", f"/api/identities/{pid}")
        sharp = fetch_sharp_faces(pid, image_cache, min_iod=args.min_iod, min_width=args.min_width, exclude_tags=excl)
        days = len({day_key(f.get("taken_at"), int(f["image_id"])) for f in sharp})
        has_bd = bool((ident.get("fields") or {}).get("birth_date"))
        sibs = len(_sibling_ids(ident))
        allow = _allow_compose(ident)
        vhs_n = len(vhs_by_id.get(pid, []))
        if allow and days >= 2:
            ready_synth += 1
            if vhs_n > 0:
                ready_vhs += 1
        row = f"{f'p{pid}':<10} {vhs_n:>5} {len(sharp):>6} {days:>5} {('yes' if has_bd else 'no'):>6} {sibs:>5} {('yes' if allow else 'no'):>8}"
        if args.show_names:
            row += f"  {ident.get('name') or ''}"
        print(row)
    print(f"\nTotal: {len(ids)} people | ready for synthetic arm: {ready_synth} | ready for real-VHS arm: {ready_vhs}")


def _embed_paths(path_kps: dict[str, list[list[float]] | None]) -> dict[str, list[float]]:
    if not path_kps:
        return {}
    entries = list(path_kps.items())
    out: dict[str, list[float]] = {}
    for start in range(0, len(entries), 64):
        chunk = entries[start : start + 64]
        req_items = [{"path": p, **({"kps": k} if k else {})} for p, k in chunk]
        ans = sm.FaceJudgeAnswer.from_json(sm.face_judge(req_items, app="face-oracle"))
        for (p, _), item in zip(chunk, ans.items, strict=True):
            out[p] = item.embedding
    return out


def cmd_build(args: argparse.Namespace) -> None:
    scales = [int(s) for s in args.scales.split(",") if s.strip()]
    ids, vhs_by_id = collect_people(args.tag, all_people=args.all_people, limit_people=args.limit_people)
    excl = EXCLUDED_REF_TAGS | ({args.tag} if args.tag else set())
    image_cache: dict[int, dict[str, Any]] = {}
    crop_root = os.path.join(os.path.dirname(C.datasets_dir()), "face-oracle", args.name)
    os.makedirs(crop_root, exist_ok=True)

    identities: dict[int, dict[str, Any]] = {}
    sharp_by_id: dict[int, list[dict[str, Any]]] = {}
    refs_paths_by_id: dict[int, list[str]] = {}

    for pid in ids:
        ident = sm.request("GET", f"/api/identities/{pid}")
        identities[pid] = ident
        if not _allow_compose(ident):
            continue
        sharp_by_id[pid] = fetch_sharp_faces(
            pid, image_cache, min_iod=args.min_iod, min_width=args.min_width, exclude_tags=excl
        )

    synth_items: list[dict[str, Any]] = []
    vhs_items: list[dict[str, Any]] = []
    crop_kps_by_path: dict[str, list[list[float]] | None] = {}

    def save_crop(face: dict[str, Any], subdir: str, label: str) -> tuple[str, list[list[float]] | None]:
        folder = os.path.join(crop_root, subdir)
        os.makedirs(folder, exist_ok=True)
        out_path = os.path.abspath(os.path.join(folder, f"{label}.png"))
        im = _open_image(str(face["path"]))
        bounds = crop_bounds(im.size[0], im.size[1], face["box"])
        ckps = transform_kps(face.get("kps"), bounds)
        if not os.path.isfile(out_path):
            im.convert("RGB").crop(bounds).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.LANCZOS).save(
                out_path, format="PNG"
            )
        crop_kps_by_path[out_path] = ckps
        return out_path, ckps

    for pid in ids:
        ident = identities[pid]
        if not _allow_compose(ident):
            continue
        sharp = sharp_by_id.get(pid) or []
        targets, refs = split_targets_and_references(
            sharp, targets_per_person=args.targets_per_person, refs_per_person=args.refs_per_person
        )
        if not targets or not refs:
            continue
        person_tag = f"p{pid}"
        has_bd = bool((ident.get("fields") or {}).get("birth_date"))
        sib_ids = _sibling_ids(ident)

        ref_entries: list[dict[str, Any]] = []
        ref_paths: list[str] = []
        for r in refs:
            rp, rkps = save_crop(r, os.path.join(person_tag, "refs"), f"f{r['id']}")
            ref_paths.append(rp)
            ref_entries.append(
                {
                    "path": rp,
                    "face_id": int(r["id"]),
                    "image_id": int(r["image_id"]),
                    "taken_at": r.get("taken_at"),
                    "iod_px": r.get("iod_px"),
                    "kps": rkps,
                }
            )
        refs_paths_by_id[pid] = ref_paths

        # Synthetic arm
        for t in targets:
            tp, tkps = save_crop(t, os.path.join(person_tag, "targets"), f"f{t['id']}")
            t_img = Image.open(tp).convert("RGB")
            for sc in scales:
                deg_dir = os.path.join(crop_root, person_tag, f"x{sc}")
                os.makedirs(deg_dir, exist_ok=True)
                deg_path = os.path.abspath(os.path.join(deg_dir, f"f{t['id']}.png"))
                if not os.path.isfile(deg_path):
                    degrade_crop(t_img, sc, seed=_seed_for(pid, t["id"], sc)).save(deg_path, format="PNG")
                crop_kps_by_path[deg_path] = tkps
                synth_items.append(
                    {
                        "id": f"{person_tag}-f{t['id']}-x{sc}",
                        "input": {
                            "path": deg_path,
                            "scale": sc,
                            "person_id": person_tag,
                            "taken_at": t.get("taken_at"),
                            "kps": tkps,
                            "references": ref_entries,
                        },
                        "reference": {
                            "truth_path": tp,
                            "person_id": person_tag,
                            "taken_at": t.get("taken_at"),
                            "kps": tkps,
                            "sibling_ids": [f"p{s}" for s in sib_ids],
                        },
                        "tags": {
                            "person": person_tag,
                            "scale": f"x{sc}",
                            "arm": "synthetic",
                            "has_sibling": bool(sib_ids),
                            "has_birth_date": has_bd,
                        },
                    }
                )

        # Real VHS arm
        vhs_faces = [
            f for f in vhs_by_id.get(pid, []) if isinstance(f.get("path"), str) and os.path.isfile(str(f["path"]))
        ]
        if vhs_faces:
            vhs_faces.sort(key=lambda x: (float(x.get("det_score") or 0.0), -int(x["id"])), reverse=True)
            held_out_truth, _ = save_crop(targets[0], os.path.join(person_tag, "targets"), f"f{targets[0]['id']}")
            for vf in vhs_faces[: args.vhs_per_person]:
                vhs_refs = filter_disjoint_references(vf, ref_entries)
                if not vhs_refs:
                    continue
                vp, vkps = save_crop(vf, os.path.join(person_tag, "vhs"), f"f{vf['id']}")
                vhs_items.append(
                    {
                        "id": f"{person_tag}-vhs-f{vf['id']}",
                        "input": {
                            "path": vp,
                            "person_id": person_tag,
                            "taken_at": vf.get("taken_at"),
                            "kps": vkps,
                            "references": vhs_refs,
                        },
                        "reference": {
                            "truth_path": held_out_truth,
                            "person_id": person_tag,
                            "taken_at": vf.get("taken_at"),
                            "kps": vkps,
                            "sibling_ids": [f"p{s}" for s in sib_ids],
                        },
                        "tags": {
                            "person": person_tag,
                            "arm": "real_vhs",
                            "has_sibling": bool(sib_ids),
                            "has_birth_date": has_bd,
                        },
                    }
                )

    if args.embed and (synth_items or vhs_items):
        # Fetch consent-eligible sibling reference crops independently of whether those siblings appear in the footage
        needed_sibs = {
            int(s[1:])
            for ds_items in (synth_items, vhs_items)
            for it in ds_items
            for s in (it["reference"].get("sibling_ids") or [])
        } - set(refs_paths_by_id)
        for sid in sorted(needed_sibs):
            sib_ident = identities.get(sid) or sm.request("GET", f"/api/identities/{sid}")
            if not _allow_compose(sib_ident):
                continue
            sib_sharp = sharp_by_id.get(sid)
            if sib_sharp is None:
                sib_sharp = fetch_sharp_faces(
                    sid, image_cache, min_iod=args.min_iod, min_width=args.min_width, exclude_tags=excl
                )
            if not sib_sharp:
                continue
            by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for sf in sib_sharp:
                by_day[day_key(sf.get("taken_at"), int(sf["image_id"]))].append(sf)
            best_sib = [
                max(g, key=lambda x: (float(x.get("iod_px") or 0.0), float(x.get("det_score") or 0.0), -int(x["id"])))
                for g in by_day.values()
            ]
            best_sib.sort(
                key=lambda x: (float(x.get("iod_px") or 0.0), float(x.get("det_score") or 0.0), -int(x["id"])),
                reverse=True,
            )
            refs_paths_by_id[sid] = [
                save_crop(sf, os.path.join(f"p{sid}", "refs"), f"f{sf['id']}")[0]
                for sf in best_sib[: args.refs_per_person]
            ]

        embs = _embed_paths(crop_kps_by_path)
        for dataset in (synth_items, vhs_items):
            for it in dataset:
                ref = it["reference"]
                inp = it["input"]
                ref["truth_embedding"] = embs.get(ref["truth_path"])
                ref["degraded_embedding"] = embs.get(inp["path"])
                ref["ref_embeddings"] = [embs[r["path"]] for r in inp["references"] if r["path"] in embs]
                sib_embs: list[list[float]] = []
                for sid_str in ref.get("sibling_ids") or []:
                    sid = int(sid_str[1:])
                    for sp in refs_paths_by_id.get(sid, []):
                        if sp in embs:
                            sib_embs.append(embs[sp])
                ref["sibling_embeddings"] = sib_embs

    if synth_items:
        ds = C.write_dataset(
            f"{args.name}-synth",
            synth_items,
            description=f"{len(synth_items)} synthetic VHS-degraded face crops across {len({i['tags']['person'] for i in synth_items})} people (scales {scales})",
        )
        print(f"wrote {ds.name} (version={ds.version}, items={len(ds.items)})")
    if vhs_items:
        ds = C.write_dataset(
            f"{args.name}-vhs",
            vhs_items,
            description=f"{len(vhs_items)} real {args.tag} face crops across {len({i['tags']['person'] for i in vhs_items})} people",
        )
        print(f"wrote {ds.name} (version={ds.version}, items={len(ds.items)})")
    if not synth_items and not vhs_items:
        print("no eligible people found (need allow_compose != false and >= 2 sharp event days)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn in (("readiness", cmd_readiness), ("build", cmd_build)):
        p = sub.add_parser(name)
        p.add_argument("--tag", default="strata-reels", help="face store tag for VHS footage (default: strata-reels)")
        p.add_argument("--all-people", action="store_true", help="include top confirmed people across all apps")
        p.add_argument("--limit-people", type=int, default=50)
        p.add_argument("--min-iod", type=float, default=DEFAULT_MIN_IOD)
        p.add_argument("--min-width", type=float, default=DEFAULT_MIN_WIDTH)
        if name == "readiness":
            p.add_argument(
                "--show-names", action="store_true", help="print names locally on stdout (never written to files)"
            )
        else:
            p.add_argument(
                "--name", default="face-oracle", help="dataset name prefix (writes <name>-synth and <name>-vhs)"
            )
            p.add_argument("--scales", default="4,8,16", help="comma-separated synthetic degradation scales")
            p.add_argument("--targets-per-person", type=int, default=3)
            p.add_argument("--refs-per-person", type=int, default=5)
            p.add_argument("--vhs-per-person", type=int, default=3)
            p.add_argument(
                "--embed", action="store_true", help="precompute face-judge embeddings for truth/input/refs/siblings"
            )
        p.set_defaults(func=fn)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
