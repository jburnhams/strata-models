"""C4 reference selection for longitudinal face restoration (`visual-research/design/faces/system.md` D17).

Selects verified, consent-checked, event-deduplicated reference faces for an identity, ranked by:
  - AdaFace/MagFace pre-normalisation quality `norm` (never detector score)
  - Native inter-ocular distance `iod_px`
  - Feature-specific age kernel `K(|Δa|)` (narrower for children when `birth_date` is known)
  - Greedy pose diversity across the selected `k` (~5) references

Unverified (`suggested`) faces and `generated`/`derivative` captures are always excluded, never down-weighted.
If `identity.fields.consent.allow_compose` is `False`, selection returns `allowed=False` with an empty list."""

from __future__ import annotations

import datetime
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from strata_python.clients.faces import face_geometry

from stratamodels.db.models import Face, FaceEmbedding, FaceImage, FaceImageTag, FaceTag, Identity
from stratamodels.faces.store import NotFound

DEFAULT_QUALITY_MODEL = "adaface-ir101-webface12m"
EXCLUDED_CAPTURE_TYPES = frozenset({"generated", "derivative"})
SECONDS_PER_YEAR = 365.25 * 86400.0


def _birth_year(fields: dict[str, Any]) -> int | None:
    raw = fields.get("birth_date")
    if isinstance(raw, str) and len(raw) >= 4 and raw[:4].isdigit():
        return int(raw[:4])
    return None


def _is_child_at(fields: dict[str, Any], target_taken_at: float | None) -> bool:
    by = _birth_year(fields)
    if by is None or target_taken_at is None:
        return False
    target_year = datetime.datetime.fromtimestamp(float(target_taken_at), tz=datetime.UTC).year
    return (target_year - by) < 16


def age_kernel(age_gap_years: float | None, *, is_child: bool = False, feature: str = "identity") -> float:
    """Feature- and age-band-specific temporal kernel `K(|Δa|)` in `(0, 1]`."""
    if age_gap_years is None:
        return 0.05
    if is_child:
        tau = 2.5
    elif feature == "skin":
        tau = 4.0
    else:
        tau = 10.0
    return math.exp(-abs(float(age_gap_years)) / tau)


def quality_score(norm: float | None, iod_px: float | None) -> float:
    """Reference quality `Q` from AdaFace/MagFace pre-normalisation `norm` and native `iod_px`."""
    norm_val = float(norm) if norm is not None else 20.0
    norm_term = max(0.25, min(2.0, norm_val / 20.0))
    iod_val = float(iod_px) if iod_px is not None else 32.0
    iod_term = min(1.5, math.sqrt(max(iod_val, 16.0) / 64.0))
    return norm_term * iod_term


def pose_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Angular distance (degrees) between two `[yaw, pitch, ...]` head poses."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    dy = float(a[0]) - float(b[0])
    dp = float(a[1]) - float(b[1])
    return math.hypot(dy, dp)


def _day_key(
    taken_at: float | None,
    image_id: int,
    *,
    capture_type: str | None = None,
    taken_precision: str | None = None,
) -> str:
    if taken_at is None or capture_type == "video_frame" or taken_precision in ("month", "year", "circa"):
        return f"img:{image_id}"
    return datetime.datetime.fromtimestamp(float(taken_at), tz=datetime.UTC).strftime("%Y-%m-%d")


def rank_candidates(
    candidates: list[dict[str, Any]],
    *,
    k: int = 5,
    is_child: bool = False,
    strategy: str = "d17",
) -> list[dict[str, Any]]:
    """Deduplicate by event day and select up to `k` references with normalised weights."""
    if k <= 0 or not candidates:
        return []

    # Compute base score for each candidate
    scored: list[dict[str, Any]] = []
    for c in candidates:
        gap = c.get("age_gap_years")
        q = quality_score(c.get("norm"), c.get("iod_px"))
        kern = age_kernel(gap, is_child=is_child)
        base = 1.0 / (1.0 + (abs(float(gap)) if gap is not None else 50.0)) if strategy == "nearest_date" else q * kern
        item = dict(c)
        item["score"] = float(base)
        scored.append(item)

    # Collapse bursts / rescans: keep the highest-scoring face per calendar day (except video frames / coarse dates)
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in scored:
        by_day[
            _day_key(
                item.get("taken_at"),
                int(item["image_id"]),
                capture_type=item.get("capture_type"),
                taken_precision=item.get("taken_precision"),
            )
        ].append(item)
    pool = [
        max(group, key=lambda x: (float(x["score"]), float(x.get("iod_px") or 0.0), -int(x["face_id"])))
        for group in by_day.values()
    ]

    # Greedy selection with pose diversity (or pure score for nearest_date)
    pool.sort(key=lambda x: (float(x["score"]), -int(x["face_id"])), reverse=True)
    if strategy == "nearest_date" or len(pool) <= 1:
        picked = pool[:k]
    else:
        picked = [pool.pop(0)]
        while len(picked) < k and pool:
            best_idx = 0
            best_val = -1.0
            for idx, cand in enumerate(pool):
                min_d = min(pose_distance(cand.get("pose") or (), p.get("pose") or ()) for p in picked)
                if strategy == "farthest_point":
                    val = min_d + 1e-4 * float(cand["score"])
                else:
                    val = float(cand["score"]) * (1.0 + 0.25 * min(min_d, 60.0) / 30.0)
                if val > best_val:
                    best_val = val
                    best_idx = idx
            picked.append(pool.pop(best_idx))

    total = sum(float(r["score"]) for r in picked) or 1.0
    out: list[dict[str, Any]] = []
    for r in picked:
        row = dict(r)
        row["weight"] = round(float(r["score"]) / total, 6)
        row["score"] = round(float(r["score"]), 6)
        out.append(row)
    return out


def select_references(
    store: Any,
    identity_id: int,
    *,
    target_taken_at: float | None = None,
    k: int = 5,
    max_age_gap_years: float | None = None,
    min_iod_px: float | None = None,
    min_norm: float | None = None,
    exclude_image_ids: Sequence[int] = (),
    exclude_refs: Sequence[str] = (),
    exclude_day_window_s: float | None = None,
    tags: Sequence[str] | None = None,
    include: Sequence[str] = (),
    quality_model: str = DEFAULT_QUALITY_MODEL,
    strategy: str = "d17",
) -> dict[str, Any]:
    """Select verified, consent-checked reference faces for `identity_id` from `FaceStore`."""
    excl_imgs = {int(i) for i in exclude_image_ids}
    excl_refs = {str(r) for r in exclude_refs}
    want_tags = set(tags) if tags is not None else None
    inc_tags = set(include)

    with store.session() as s:
        root = store._root(s, int(identity_id))
        ident = s.get(Identity, root)
        if ident is None:
            raise NotFound(f"no such person: {identity_id}")
        fields = dict(ident.fields or {})
        consent = fields.get("consent") if isinstance(fields.get("consent"), dict) else {}
        if consent.get("allow_compose") is False:
            return {
                "identity_id": root,
                "allowed": False,
                "reason": "consent_disallowed",
                "references": [],
                "target_taken_at": target_taken_at,
            }

        # Confirmed faces only (unverified/suggested are excluded, D17)
        confirmed_ids = [
            fid for fid, a in store._current(s).items() if a.identity_id == root and a.status == "confirmed"
        ]
        if not confirmed_ids:
            return {
                "identity_id": root,
                "allowed": True,
                "reason": None,
                "references": [],
                "target_taken_at": target_taken_at,
            }

        rows = s.execute(
            sa.select(Face, FaceImage).join(FaceImage, Face.image_id == FaceImage.id).where(Face.id.in_(confirmed_ids))
        ).all()

        # Fetch tags and opt-in settings for candidate images
        img_ids = list({img.id for _, img in rows})
        img_tags: dict[int, set[str]] = defaultdict(set)
        for iid, tag in s.execute(
            sa.select(FaceImageTag.image_id, FaceImageTag.tag).where(FaceImageTag.image_id.in_(img_ids))
        ).all():
            img_tags[int(iid)].add(str(tag))

        allowed_opt_in = inc_tags | (want_tags or set())
        opt_in_hidden = {
            str(t.tag)
            for t in s.scalars(sa.select(FaceTag).where(FaceTag.opt_in.is_(True))).all()
            if not t.share_named and str(t.tag) not in allowed_opt_in
        }

        # Fetch AdaFace quality norms when backfilled
        norms: dict[int, float] = {}
        for fid, nval in s.execute(
            sa.select(FaceEmbedding.face_id, FaceEmbedding.norm).where(
                FaceEmbedding.face_id.in_(confirmed_ids),
                FaceEmbedding.model == quality_model,
                FaceEmbedding.norm.is_not(None),
            )
        ).all():
            if nval is not None:
                norms[int(fid)] = float(nval)

        cands: list[dict[str, Any]] = []
        for face, img in rows:
            if img.id in excl_imgs or img.ref in excl_refs:
                continue
            if img.capture_type in EXCLUDED_CAPTURE_TYPES:
                continue
            tset = img_tags.get(img.id, set())
            if want_tags is not None and not (tset & want_tags):
                continue
            if tset & opt_in_hidden:
                continue
            taken_at = float(img.taken_at) if img.taken_at is not None else None
            if (
                exclude_day_window_s is not None
                and taken_at is not None
                and target_taken_at is not None
                and abs(taken_at - float(target_taken_at)) <= float(exclude_day_window_s)
            ):
                continue
            gap = (
                abs(taken_at - float(target_taken_at)) / SECONDS_PER_YEAR
                if taken_at is not None and target_taken_at is not None
                else None
            )
            if max_age_gap_years is not None and (gap is None or gap > float(max_age_gap_years)):
                continue
            box = [float(face.x0), float(face.y0), float(face.x1), float(face.y1)]
            kps = list(face.kps) if face.kps else []
            _w, _h, iod = face_geometry(box, kps)
            if min_iod_px is not None and (iod is None or iod < float(min_iod_px)):
                continue
            norm = norms.get(face.id)
            if min_norm is not None and (norm is None or norm < float(min_norm)):
                continue
            cands.append(
                {
                    "face_id": int(face.id),
                    "image_id": int(img.id),
                    "path": img.path,
                    "taken_at": taken_at,
                    "capture_type": img.capture_type,
                    "taken_precision": img.taken_precision,
                    "age_gap_years": round(gap, 4) if gap is not None else None,
                    "norm": norm,
                    "iod_px": round(iod, 2) if iod is not None else None,
                    "pose": [float(v) for v in (face.pose or [])],
                    "box": box,
                    "kps": kps,
                }
            )

        picked = rank_candidates(
            cands,
            k=max(0, int(k)),
            is_child=_is_child_at(fields, target_taken_at),
            strategy=strategy,
        )
        return {
            "identity_id": root,
            "allowed": True,
            "reason": None,
            "references": picked,
            "target_taken_at": target_taken_at,
        }
