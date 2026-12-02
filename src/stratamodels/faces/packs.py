"""Target-age multi-pose reference packs for confirmed identities (role `face-generate`, InstantID SDXL).

Generates and manages 5-angle (`front`, `left_30`, `right_30`, `left_45`, `right_45`) high-resolution synthesised
reference packs at a requested `target_age`, stored cleanly apart from real archive faces under
`<data_dir>/generated/reference-packs/p<identity_id>/<pack_id>/` (visual-research D12, D15, D20, D24).
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from stratamodels import settings
from stratamodels.faces import select as face_select

POSES: tuple[tuple[str, float], ...] = (
    ("front", 0.0),
    ("left_30", -30.0),
    ("right_30", 30.0),
    ("left_45", -45.0),
    ("right_45", 45.0),
)
POSE_YAW = dict(POSES)
VALID_GENDERS = frozenset({"person", "man", "woman", "boy", "girl", "child"})
PACK_ID_RE = re.compile(r"^pack_[0-9a-f]{12}$")
CROP_SCALE = 2.6
CROP_MAX_SIDE = 768
_PACK_LOCK = threading.Lock()


def _packs_root(identity_id: int) -> Path:
    return Path(settings.data_dir()) / "generated" / "reference-packs" / f"p{int(identity_id)}"


def _pack_dir(identity_id: int, pack_id: str) -> Path:
    if not PACK_ID_RE.match(pack_id):
        raise ValueError(f"invalid pack id {pack_id!r}")
    return _packs_root(identity_id) / pack_id


def _manifest_path(pack_dir: Path) -> Path:
    return pack_dir / "manifest.json"


def _write_manifest(pack_dir: Path, data: dict[str, Any]) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    tmp = pack_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(_manifest_path(pack_dir))


def _read_manifest(pack_dir: Path) -> dict[str, Any] | None:
    p = _manifest_path(pack_dir)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_birth_timestamp(raw: str | None) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    parts = raw.strip().split("-")
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 7
        day = int(parts[2]) if len(parts) > 2 else (15 if len(parts) > 1 else 1)
        return datetime.datetime(year, month, day, tzinfo=datetime.UTC).timestamp()
    except (ValueError, IndexError):
        return None


def _open_upright(path: str) -> Image.Image:
    try:
        from strata_python import images as _sp_images

        return _sp_images.open_upright(path).convert("RGB")
    except Exception:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")


def _save_head_crop(src_path: str, box: list[float] | None, dst_path: Path) -> bool:
    if dst_path.is_file():
        return True
    try:
        im = _open_upright(src_path)
    except Exception:
        return False
    w, h = im.size
    if box and len(box) >= 4:
        x0, y0, x1, y1 = [float(v) for v in box[:4]]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0, 1.0) * CROP_SCALE
        cy_s = cy - side * 0.04
        ix0 = max(0, int(round(cx - side * 0.5)))
        iy0 = max(0, int(round(cy_s - side * 0.5)))
        ix1 = min(w, int(round(cx + side * 0.5)))
        iy1 = min(h, int(round(cy_s + side * 0.5)))
        if ix1 - ix0 >= 40 and iy1 - iy0 >= 40:
            im = im.crop((ix0, iy0, ix1, iy1))
    if max(im.size) > CROP_MAX_SIDE:
        im.thumbnail((CROP_MAX_SIDE, CROP_MAX_SIDE), Image.Resampling.LANCZOS)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst_path, format="JPEG", quality=95)
    return True


def _check_compose_consent(fs: Any, identity_id: int) -> dict[str, Any]:
    ident = fs.identity(identity_id)
    fields = ident.get("fields") or {}
    consent = fields.get("consent") if isinstance(fields.get("consent"), dict) else {}
    if consent.get("allow_compose") is False:
        raise ValueError("reference generation is disabled for this person (allow_compose is false)")
    return ident


def _pick_conditioning_refs(
    fs: Any,
    identity_id: int,
    target_age: float,
    refs_dir: Path,
    *,
    max_refs: int = 24,
) -> list[dict[str, Any]]:
    """Select up to `max_refs` eligible confirmed sharp faces closest to `target_age` via D17 `select_references()`
    (preserving consent, capture-type, and opt-in tag exclusions) and write padded head-and-shoulders crops inside
    `refs_dir` so multi-person archive photos never confuse InstantID."""
    ident = _check_compose_consent(fs, identity_id)
    fields = ident.get("fields") or {}
    birth_ts = _parse_birth_timestamp(fields.get("birth_date"))
    target_ts = (birth_ts + float(target_age) * 365.2425 * 86400.0) if birth_ts is not None else None

    # Enforce age-appropriate windows so adult or undated photos never contaminate child packs.
    # Only widen or fall back to undated photos when the tighter window yields no readable refs.
    age_windows: tuple[float | None, ...] = (
        ((3.0, 5.0, None) if float(target_age) < 16.0 else (8.0, 15.0, None)) if target_ts is not None else (None,)
    )
    by_id: dict[int, dict[str, Any]] = {}
    faces_loaded = False
    img_cache: dict[int, dict[str, Any]] = {}
    any_selected = False
    out: list[dict[str, Any]] = []

    def _ensure_faces(wanted_ids: set[int]) -> None:
        nonlocal faces_loaded
        if faces_loaded or not (wanted_ids - set(by_id)):
            return
        offset = 0
        while wanted_ids - set(by_id):
            page = fs.faces_of(identity_id, status="confirmed", limit=500, offset=offset)
            if not page:
                faces_loaded = True
                break
            for f in page:
                by_id[int(f["id"])] = f
            if len(page) < 500:
                faces_loaded = True
                break
            offset += len(page)

    for window in age_windows:
        sel = face_select.select_references(
            fs,
            identity_id,
            target_taken_at=target_ts,
            k=max(max_refs * 2, 32),
            max_age_gap_years=window,
            strategy="d17",
        )
        if sel.get("allowed") is False:
            raise ValueError(str(sel.get("reason") or "reference generation is disabled for this person"))
        selected_refs = list(sel.get("references") or [])
        if not selected_refs:
            continue
        any_selected = True
        _ensure_faces({int(ref["face_id"]) for ref in selected_refs})
        window_out: list[dict[str, Any]] = []
        for ref in selected_refs:
            fid = int(ref["face_id"])
            f = by_id.get(fid)
            if f is None:
                continue
            iid = int(f["image_id"])
            if iid not in img_cache:
                img_cache[iid] = fs.image(iid)
            img = img_cache[iid]
            orig = img.get("path")
            use_orig = bool(orig and os.path.isfile(str(orig)))
            src = str(orig) if use_orig else None
            box = f.get("box")
            if src is None:
                med = img.get("medium")
                cand = os.path.join(settings.data_dir(), str(med)) if med else None
                if not cand or not os.path.isfile(cand):
                    continue
                src = cand
                # Scale original-pixel box coordinates to the downscaled medium copy so cropping stays on the target person
                if box and len(box) >= 4:
                    orig_w = int(img.get("width") or 0)
                    if orig_w <= 0:
                        continue
                    try:
                        med_w = _open_upright(src).size[0]
                    except (OSError, ValueError):
                        continue
                    if med_w <= 0:
                        continue
                    scale = med_w / orig_w
                    box = [float(v) * scale for v in box[:4]]
            dst = refs_dir / f"ref_{fid}.jpg"
            if not _save_head_crop(src, box, dst):
                continue
            age_y = f.get("implied_age_years") if f.get("implied_age_years") is not None else f.get("age_years")
            window_out.append(
                {
                    "face_id": fid,
                    "image_id": iid,
                    "path": str(dst),
                    "age_years": round(float(age_y), 2) if age_y is not None else None,
                    "weight": round(float(ref["weight"]) if ref.get("weight") is not None else 1.0, 6),
                }
            )
            if len(window_out) >= max_refs:
                break
        if window_out:
            out = window_out
            break
    if not any_selected:
        raise ValueError("this person has no eligible confirmed faces yet")
    if not out:
        raise ValueError("no readable eligible confirmed face images found for this person")
    return out


def _hydrate_pack(pack_dir: Path, data: dict[str, Any], job_store: Any) -> dict[str, Any]:
    with _PACK_LOCK:
        latest = _read_manifest(pack_dir)
        if latest is not None:
            data = latest
        changed = False
        for slot in data.get("slots") or []:
            if slot.get("status") not in ("queued", "running"):
                continue
            jid = slot.get("job_id")
            if not jid:
                continue
            job = job_store.get(jid)
            if not job:
                continue
            st = job.get("status")
            if st != slot.get("status"):
                slot["status"] = st
                changed = True
            if st == "done":
                res = job.get("result") or {}
                slot["path"] = res.get("path") or slot.get("path")
                slot["portrait_path"] = res.get("portrait_path") or slot.get("portrait_path")
                slot["detected_yaw"] = res.get("detected_yaw")
                slot["detected_pose"] = res.get("detected_pose")
                slot["seconds"] = res.get("seconds")
                slot["error"] = None
                changed = True
            elif st in ("failed", "cancelled"):
                slot["error"] = job.get("error") or f"job {st}"
                changed = True
        if changed:
            _write_manifest(pack_dir, data)
        return _public_pack(data)


def _public_pack(data: dict[str, Any]) -> dict[str, Any]:
    iid = int(data["identity_id"])
    pid = str(data["id"])
    slots = []
    for sl in data.get("slots") or []:
        pose = sl["pose"]
        has_img = sl.get("status") == "done" and bool(sl.get("portrait_path") or sl.get("path"))
        slots.append(
            {
                "pose": pose,
                "target_yaw": sl.get("target_yaw"),
                "job_id": sl.get("job_id"),
                "status": sl.get("status"),
                "detected_yaw": sl.get("detected_yaw"),
                "seconds": sl.get("seconds"),
                "seed": sl.get("seed"),
                "error": sl.get("error"),
                "portrait_url": f"/api/identities/{iid}/reference-packs/{pid}/images/{pose}?variant=portrait"
                if has_img
                else None,
                "crop_url": f"/api/identities/{iid}/reference-packs/{pid}/images/{pose}?variant=crop"
                if has_img
                else None,
            }
        )
    return {
        "id": pid,
        "identity_id": iid,
        "target_age": data.get("target_age"),
        "gender": data.get("gender"),
        "pinned": bool(data.get("pinned", False)),
        "evidence_class": "synthesised",
        "model": data.get("model"),
        "created_at": data.get("created_at"),
        "conditioning_refs": [
            {"face_id": r["face_id"], "age_years": r.get("age_years")} for r in (data.get("conditioning_refs") or [])
        ],
        "slots": slots,
    }


def create_pack(
    fs: Any,
    scheduler: Any,
    identity_id: int,
    *,
    target_age: float,
    gender: str | None = None,
    poses: list[str] | None = None,
    seed: int | None = None,
    controlnet_scale: float = 0.85,
    ip_adapter_scale: float = 0.90,
    guidance_scale: float = 4.5,
    steps: int = 20,
    model: str | None = None,
) -> dict[str, Any]:
    if not (0.5 <= float(target_age) <= 115.0):
        raise ValueError("target_age must be between 0.5 and 115")
    norm_gender = gender.strip().lower() if isinstance(gender, str) and gender.strip() else None
    if norm_gender is not None and norm_gender not in VALID_GENDERS:
        raise ValueError(f"gender must be one of {sorted(VALID_GENDERS)}")

    req_poses = list(poses) if poses else [p for p, _ in POSES]
    if not req_poses:
        raise ValueError("select at least one pose")
    for p in req_poses:
        if p not in POSE_YAW:
            raise ValueError(f"unknown pose {p!r}; expected one of {list(POSE_YAW)}")

    pack_id = f"pack_{uuid.uuid4().hex[:12]}"
    pdir = _pack_dir(identity_id, pack_id)
    refs_dir = pdir / "refs"
    cond_refs = _pick_conditioning_refs(fs, identity_id, float(target_age), refs_dir)
    ref_items = [{"path": r["path"], "weight": float(r.get("weight") or 1.0)} for r in cond_refs]

    resolved = scheduler.registry.resolve("face-generate", model, "strata-models")
    base_seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000

    slots: list[dict[str, Any]] = []
    for idx, pose in enumerate(req_poses):
        slot_seed = base_seed + idx
        out_path = str(pdir / f"{pose}.png")
        params: dict[str, Any] = {
            "references": ref_items,
            "max_refs": len(ref_items),
            "use_ref_weights": True,
            "target_age": float(target_age),
            "pose": pose,
            "controlnet_scale": float(controlnet_scale),
            "ip_adapter_scale": float(ip_adapter_scale),
            "guidance_scale": float(guidance_scale),
            "steps": int(steps),
            "seed": slot_seed,
            "out": out_path,
        }
        if norm_gender:
            params["gender"] = norm_gender
        job = scheduler.submit("face-generate", params, "strata-models", "normal", resolved.key)
        slots.append(
            {
                "pose": pose,
                "target_yaw": POSE_YAW[pose],
                "job_id": job["id"],
                "status": job.get("status", "queued"),
                "path": out_path,
                "portrait_path": str(pdir / f"{pose}-portrait.png"),
                "detected_yaw": None,
                "seed": slot_seed,
                "error": None,
            }
        )

    manifest = {
        "id": pack_id,
        "identity_id": int(identity_id),
        "target_age": round(float(target_age), 2),
        "gender": norm_gender,
        "pinned": False,
        "model": resolved.key,
        "controlnet_scale": float(controlnet_scale),
        "ip_adapter_scale": float(ip_adapter_scale),
        "guidance_scale": float(guidance_scale),
        "steps": int(steps),
        "created_at": time.time(),
        "conditioning_refs": cond_refs,
        "slots": slots,
    }
    _write_manifest(pdir, manifest)
    return _hydrate_pack(pdir, manifest, scheduler.store)


def list_packs(identity_id: int, job_store: Any) -> list[dict[str, Any]]:
    root = _packs_root(identity_id)
    if not root.is_dir():
        return []
    packs: list[tuple[float, dict[str, Any]]] = []
    for entry in root.iterdir():
        if not entry.is_dir() or not PACK_ID_RE.match(entry.name):
            continue
        data = _read_manifest(entry)
        if data is None:
            continue
        hydrated = _hydrate_pack(entry, data, job_store)
        packs.append((float(data.get("created_at") or 0.0), hydrated))
    packs.sort(key=lambda t: t[0], reverse=True)
    return [p for _, p in packs]


def patch_pack(identity_id: int, pack_id: str, job_store: Any, *, pinned: bool | None = None) -> dict[str, Any]:
    pdir = _pack_dir(identity_id, pack_id)
    with _PACK_LOCK:
        data = _read_manifest(pdir)
        if data is None:
            raise KeyError(f"reference pack {pack_id!r} not found")
        if pinned is not None:
            data["pinned"] = bool(pinned)
            _write_manifest(pdir, data)
    return _hydrate_pack(pdir, data, job_store)


def regenerate_slot(
    fs: Any,
    scheduler: Any,
    identity_id: int,
    pack_id: str,
    *,
    pose: str,
    seed: int | None = None,
) -> dict[str, Any]:
    if pose not in POSE_YAW:
        raise ValueError(f"unknown pose {pose!r}")
    _check_compose_consent(fs, identity_id)
    pdir = _pack_dir(identity_id, pack_id)
    data = _read_manifest(pdir)
    if data is None:
        raise KeyError(f"reference pack {pack_id!r} not found")
    ref_items = [
        {"path": r["path"], "weight": float(r.get("weight") or 1.0)}
        for r in (data.get("conditioning_refs") or [])
        if os.path.isfile(r["path"])
    ]
    if not ref_items:
        raise ValueError("conditioning reference crops are no longer on disk")

    slot = next((s for s in data.get("slots") or [] if s.get("pose") == pose), None)
    new_seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000
    out_path = str(pdir / f"{pose}.png")
    params: dict[str, Any] = {
        "references": ref_items,
        "max_refs": len(ref_items),
        "use_ref_weights": True,
        "target_age": float(data["target_age"]),
        "pose": pose,
        "controlnet_scale": float(data.get("controlnet_scale") if data.get("controlnet_scale") is not None else 0.85),
        "ip_adapter_scale": float(data.get("ip_adapter_scale") if data.get("ip_adapter_scale") is not None else 0.90),
        "guidance_scale": float(data.get("guidance_scale") if data.get("guidance_scale") is not None else 4.5),
        "steps": int(data.get("steps") or 20),
        "seed": new_seed,
        "out": out_path,
    }
    if data.get("gender"):
        params["gender"] = data["gender"]
    job = scheduler.submit("face-generate", params, "strata-models", "normal", data.get("model"))
    updated = {
        "pose": pose,
        "target_yaw": POSE_YAW[pose],
        "job_id": job["id"],
        "status": job.get("status", "queued"),
        "path": out_path,
        "portrait_path": str(pdir / f"{pose}-portrait.png"),
        "detected_yaw": None,
        "seed": new_seed,
        "error": None,
    }
    with _PACK_LOCK:
        latest = _read_manifest(pdir)
        if latest is None:
            raise KeyError(f"reference pack {pack_id!r} not found")
        slot = next((s for s in latest.get("slots") or [] if s.get("pose") == pose), None)
        if slot is not None:
            slot.update(updated)
        else:
            latest.setdefault("slots", []).append(updated)
        _write_manifest(pdir, latest)
    return _hydrate_pack(pdir, latest, scheduler.store)


def delete_pack(identity_id: int, pack_id: str, *, scheduler: Any = None) -> bool:
    pdir = _pack_dir(identity_id, pack_id)
    with _PACK_LOCK:
        if not pdir.is_dir():
            return False
        data = _read_manifest(pdir)
        if data is not None and scheduler is not None:
            job_store = getattr(scheduler, "store", None)
            cancel = getattr(scheduler, "cancel", None)
            for slot in data.get("slots") or []:
                jid = slot.get("job_id")
                if not jid:
                    continue
                live = job_store.get(jid) if job_store is not None else None
                st = (live or {}).get("status") or slot.get("status")
                if st == "running":
                    raise ValueError("cannot delete pack while a pose is still generating")
                if st == "queued" and callable(cancel):
                    cancel(jid)
        shutil.rmtree(pdir)
        return True


def slot_image_path(identity_id: int, pack_id: str, pose: str, *, variant: str = "portrait") -> Path:
    if pose not in POSE_YAW:
        raise ValueError(f"unknown pose {pose!r}")
    pdir = _pack_dir(identity_id, pack_id)
    data = _read_manifest(pdir)
    if data is None:
        raise KeyError(f"reference pack {pack_id!r} not found")
    slot = next((s for s in data.get("slots") or [] if s.get("pose") == pose), None)
    if slot is None:
        raise KeyError(f"pose {pose!r} not in pack {pack_id!r}")
    raw = (
        slot.get("crop_path") or slot.get("path")
        if variant == "crop"
        else (slot.get("portrait_path") or slot.get("path"))
    )
    if not raw or not os.path.isfile(str(raw)):
        raise KeyError(f"image not ready for pose {pose!r}")
    return Path(str(raw))
