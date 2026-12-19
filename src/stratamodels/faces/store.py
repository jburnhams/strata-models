"""The face store: one database of faces, embeddings and people for every app (tables in db/models.py, the face section).

What lives here is record keeping and search; what a match means stays in the calling app (auto-approve thresholds, review workflow,
consent). Decided with the owner 2026-11-25:
  - one global identity per person; each app may add its own fields (identity_app_metadata), which win when that app reads the person;
  - every picture carries its app as a tag; search and clustering cover every tag except opt-in ones (face_tags.opt_in, e.g. other people's
    children), which count only when the caller names them; an opt-in tag with share_named (2026-11-28) still lends its faces a person
    confirmed for someone to every search, so naming a face on a family tape helps recognise that person in other apps;
  - merges across apps are suggested here and made by a person, never automatically; undone by clearing `merged_into`;
  - decisions about faces are append-only (face_assignments), the newest not undone wins, and a batch undoes as one;
  - one global layer of decisions (2026-11-26): a confirmation counts for every app, its app kept as the source. An app's possible labels
    (face_hints: names on a picture, or on a face) are not decisions; `propose` turns hints that agree into `suggested` faces for a person.

Every call opens its own session (as store.Store does), so the API's threads never share one. Times are epoch seconds."""

import dataclasses
import threading
import time
from collections import defaultdict
from typing import Any, cast

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session
from strata_python.clients.faces import (
    AGE_SOURCES,
    CAPTURE_TYPES,
    DATE_PRECISIONS,
    DATE_SOURCES,
    age_at,
    age_band,
    face_geometry,
    validate_identity_fields,
)
from strata_python.db.vectors import nearest

from stratamodels.db.models import (
    Face,
    FaceAgeAssertion,
    FaceAssignment,
    FaceBatch,
    FaceEmbedding,
    FaceHint,
    FaceImage,
    FaceImageTag,
    FaceTag,
    Identity,
    IdentityAppMetadata,
    IdentityNotSame,
)
from stratamodels.faces import propose as plan_hints

STATUSES = ("confirmed", "rejected", "suggested")
HINT_STATUSES = ("possible", "confirmed")
CHUNK = 5000
REVIEW_MIN_CONFIRMED = 3  # confirmed faces before a person's own faces, not an app's labels, rank their suggestions
REVIEW_POOL = 2000  # most confident suggestions grouped for the first round
CHECK_MIN_DISTANCE = 0.6  # cosine distance from the centre of a person's faces beyond which a confirmed face is doubtful (most sit under 0.45)
REVIEW_MAX = 10000  # faces in one answer: a person's whole list above a likeness, at once
REVIEW_CLUSTER = 0.35  # tight: the first round should be faces that are surely one person  # ids per IN (...) when reading many pictures' faces
CLUSTER_THRESHOLD = 0.55  # cosine distance on ArcFace embeddings: conservative (strata-360's `who`; bright-horizons' unknown groups used 0.55)
MAX_CLUSTER = 5000  # faces grouped at once: average linkage keeps an n x n distance matrix (5000: 100 MB of float32)
IDENTIFY_MAX_DISTANCE = 0.5  # a confirmed face further than this from a new face is not evidence of who it is
SUGGEST_MAX_DISTANCE = 0.6  # identity centroids further apart than this are not worth a person's look
TRACK_SUGGEST = (
    10,
    0.5,
    0.6,
)  # a group's nearest confirmed faces, how near, and the share one person must hold to be suggested (the face-tracks eval's labelling, 2026-11-27)
EXEMPLARS = 30  # confirmed faces per identity used for its centroid in merge suggestions (the best detected)


@dataclasses.dataclass(frozen=True)
class State:
    """A face's current state: its newest decision not undone, with the person read through merges."""

    face_id: int
    status: str
    identity_id: int | None
    app: str
    source: str
    confidence: float | None
    at: float


class NotFound(KeyError):
    """No such picture, face, identity or batch (a 404 through strata_python.web's handlers)."""


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def face_row(f, state=None):
    w_px, h_px, iod_px = face_geometry((f.x0, f.y0, f.x1, f.y1), f.kps)
    out = dict(
        id=f.id,
        image_id=f.image_id,
        box=[f.x0, f.y0, f.x1, f.y1],
        width_px=w_px,
        height_px=h_px,
        iod_px=iod_px,
        det_score=f.det_score,
        kps=f.kps or [],
        pose=f.pose or [],
        found_by=f.found_by,
        rotation=f.rotation,
        identity_id=None,
        status=None,
        decided_by=None,
        decided_app=None,
    )
    if state is not None:
        out.update(identity_id=state.identity_id, status=state.status, decided_by=state.source, decided_app=state.app)
    return out


def default_bar():
    """(min_score, min_px) from the service's settings: faces_min_score and faces_min_px."""
    from stratamodels import settings

    return settings.faces_min_score(), settings.faces_min_px()


class FaceStore:
    def __init__(self, engine, clock=time.time, bar=default_bar):
        """`bar` gives (min_score, min_px): the faces worth a person's look or a match, read on every query so a changed setting applies at
        once. Faces under it are kept (a lower bar later brings them back) but never searched, grouped, suggested or proposed."""
        self.engine, self.clock, self.bar = engine, clock, bar
        self._assign_lock = threading.Lock()

    def usable(self, min_score=None):
        """The store's one bar for a face worth matching: the detector's score at least faces_min_score (or `min_score` when higher), and the
        box's shorter side at least faces_min_px of the picture's pixels. Applied here, in every search, grouping, review and proposal, so
        no app has to filter tiny or doubtful faces itself."""
        score, px = self.bar()
        if min_score is not None:
            score = max(score, float(min_score))
        conds = []
        if score > 0:
            conds.append(Face.det_score >= score)
        if px > 0:
            conds += [Face.x1 - Face.x0 >= px, Face.y1 - Face.y0 >= px]
        return sa.and_(sa.true(), *conds)

    def session(self):
        return Session(self.engine, expire_on_commit=False)

    # ---- tags --------------------------------------------------------------------------------------------------------------------------
    def _scope(self, s, tags=None, include=(), named_too=False):
        """A condition on FaceImage.id: pictures with any of `tags` (when given), never one with an opt-in tag that is not in `include` or
        `tags` (naming a tag in `tags` counts as asking for it). `named_too` lets in the pictures of opt-in tags that share their named
        faces; the caller must then keep only their confirmed faces (`_shared_named`)."""
        conds = []
        if tags:
            conds.append(FaceImage.id.in_(sa.select(FaceImageTag.image_id).where(FaceImageTag.tag.in_(list(tags)))))
        hidden = self._hidden(s, tags, include)
        if named_too:
            hidden = [t for t in hidden if t not in self._sharing(s)]
        if hidden:
            conds.append(FaceImage.id.not_in(sa.select(FaceImageTag.image_id).where(FaceImageTag.tag.in_(hidden))))
        return sa.and_(sa.true(), *conds)

    def _hidden(self, s, tags=None, include=()):
        """The opt-in tags the caller did not ask for."""
        allowed = set(include or ()) | set(tags or ())
        return [t for t in s.scalars(sa.select(FaceTag.tag).where(FaceTag.opt_in.is_(True))) if t not in allowed]

    def _sharing(self, s):
        """The opt-in tags whose named faces count everywhere."""
        return set(s.scalars(sa.select(FaceTag.tag).where(FaceTag.opt_in.is_(True), FaceTag.share_named.is_(True))))

    def _shared_named(self, s, tags=None, include=()):
        """With `_scope(named_too=True)`: a condition on Face.id that keeps, of the pictures in scope only through a sharing tag, just the
        faces confirmed for someone, so the nearest-neighbour limit counts only faces that can be answered. None when no tag shares."""
        partial = [t for t in self._hidden(s, tags, include) if t in self._sharing(s)]
        if not partial:
            return None
        lent = sa.select(FaceImageTag.image_id).where(FaceImageTag.tag.in_(partial))
        named = []
        for part in _chunks(list(s.scalars(sa.select(Face.id).where(Face.image_id.in_(lent)).order_by(Face.id)))):
            named += [
                f for f, a in self._current(s, part).items() if a.status == "confirmed" and a.identity_id is not None
            ]
        return sa.or_(Face.image_id.not_in(lent), Face.id.in_(named)) if named else Face.image_id.not_in(lent)

    def tags(self):
        with self.session() as s:
            counts = dict(s.execute(sa.select(FaceImageTag.tag, sa.func.count()).group_by(FaceImageTag.tag)).all())
            opt = {t.tag: t for t in s.scalars(sa.select(FaceTag))}
            return [
                dict(
                    tag=t,
                    images=counts.get(t, 0),
                    opt_in=bool(opt[t].opt_in) if t in opt else False,
                    share_named=bool(opt[t].share_named) if t in opt else False,
                    note=opt[t].note if t in opt else "",
                )
                for t in sorted(set(counts) | set(opt))
            ]

    def set_tag(self, tag, opt_in, note=None, share_named=None):
        """Sets a tag's opt-in (and, when given, whether its named faces count everywhere; left as it was when None)."""
        tag = str(tag).strip()
        if not tag:
            raise ValueError("a tag needs a name")
        with self.session() as s:
            row = s.get(FaceTag, tag)
            if row is None:
                row = FaceTag(tag=tag, updated_at=self.clock())
                s.add(row)
            row.opt_in, row.updated_at = bool(opt_in), self.clock()
            if share_named is not None:
                row.share_named = bool(share_named)
            if note is not None:
                row.note = str(note)[:500]
            s.commit()
            return dict(tag=tag, opt_in=bool(opt_in), share_named=bool(row.share_named))

    # ---- pictures and faces --------------------------------------------------------------------------------------------------------------
    def _current(self, s, face_ids=None):
        """face id -> its newest assignment not undone (a FaceAssignment), for the given faces (all when None)."""
        live = sa.or_(
            FaceAssignment.batch_id.is_(None),
            FaceAssignment.batch_id.in_(sa.select(FaceBatch.id).where(FaceBatch.undone_at.is_(None))),
        )
        newest_stmt = (
            sa.select(sa.func.max(FaceAssignment.id).label("max_id")).where(live).group_by(FaceAssignment.face_id)
        )
        if face_ids is not None:
            if not face_ids:
                return {}
            newest_stmt = newest_stmt.where(FaceAssignment.face_id.in_(list(face_ids)))
        newest = newest_stmt.subquery()
        # Full-table scans resolve merges via one merge-graph query; small per-image/per-face lookups use _root (session identity map).
        parent_of = self._merge_graph(s)[0] if face_ids is None else None
        out = {}
        roots = {}
        rows = s.execute(
            sa.select(
                FaceAssignment.face_id,
                FaceAssignment.status,
                FaceAssignment.identity_id,
                FaceAssignment.app,
                FaceAssignment.source,
                FaceAssignment.confidence,
                FaceAssignment.at,
            ).join(newest, FaceAssignment.id == newest.c.max_id)
        )
        for face_id, status, who, app, source, confidence, at in rows:
            if who is not None:  # read through merges (a copy: the row itself is never changed)
                if who in roots:
                    who = roots[who]
                else:
                    resolved = self._resolve_root(parent_of, who) if parent_of is not None else self._root(s, who)
                    who = roots.setdefault(who, resolved)
            out[face_id] = State(face_id, status, who, app, source, confidence, at)
        return out

    def _image_dict(self, s, img):
        faces = list(s.scalars(sa.select(Face).where(Face.image_id == img.id).order_by(Face.id)))
        state = self._current(s, [f.id for f in faces])
        tags = list(
            s.scalars(sa.select(FaceImageTag.tag).where(FaceImageTag.image_id == img.id).order_by(FaceImageTag.tag))
        )
        return dict(
            id=img.id,
            app=img.app,
            ref=img.ref,
            path=img.path,
            url=img.url,
            tags=tags,
            width=img.width,
            height=img.height,
            taken_at=img.taken_at,
            capture_type=img.capture_type,
            taken_precision=img.taken_precision,
            taken_source=img.taken_source,
            medium=img.medium,
            rotation=img.rotation,
            rotation_source=img.rotation_source,
            model=img.model,
            settings_hash=img.settings_hash,
            created_at=img.created_at,
            faces=[face_row(f, state.get(f.id)) for f in faces],
        )

    def find_image(self, app, ref):
        with self.session() as s:
            img = s.scalar(sa.select(FaceImage).where(FaceImage.app == app, FaceImage.ref == ref))
            return None if img is None else self._image_dict(s, img)

    def image(self, image_id):
        with self.session() as s:
            img = s.get(FaceImage, int(image_id))
            if img is None:
                raise NotFound(f"no such picture: {image_id}")
            return self._image_dict(s, img)

    def images(self, app=None, tags=None, include=(), before=None, limit=50):
        with self.session() as s:
            q = (
                sa.select(FaceImage)
                .where(self._scope(s, tags, include))
                .order_by(FaceImage.id.desc())
                .limit(max(1, min(int(limit), 500)))
            )
            if app:
                q = q.where(FaceImage.app == app)
            if before:
                q = q.where(FaceImage.id < int(before))
            return [self._image_dict(s, i) for i in s.scalars(q)]

    def is_current(self, app, ref, model, settings_hash):
        """Whether `app`'s `ref` was already indexed with this model and settings (an index call then needs no job)."""
        img = self.find_image(app, ref)
        return img is not None and img["model"] == model and img["settings_hash"] == settings_hash

    def save_image(
        self,
        *,
        app,
        ref,
        faces,
        model,
        settings_hash=None,
        path=None,
        url=None,
        tags=(),
        taken_at=None,
        capture_type=None,
        taken_precision=None,
        taken_source=None,
        width=0,
        height=0,
        medium=None,
    ):
        """Store one indexed picture and its faces. `faces` are the detector's faces: {bbox | box, det_score, kps?, pose?, embedding?,
        norm?, found_by?}. Indexing the same (app, ref) again with another model adds that model's embeddings to the faces it finds again (the box
        overlapping by IoU 0.5 or more), so decisions about them stand; faces it no longer finds stay if anyone decided about them."""
        app, ref = str(app)[:64], str(ref)[:512]
        if not app or not ref:
            raise ValueError("app and ref are needed")
        if capture_type is not None and capture_type not in CAPTURE_TYPES:
            raise ValueError(f"invalid capture_type {capture_type!r}: expected one of {CAPTURE_TYPES}")
        if taken_precision is not None and taken_precision not in DATE_PRECISIONS:
            raise ValueError(f"invalid taken_precision {taken_precision!r}: expected one of {DATE_PRECISIONS}")
        if taken_source is not None and taken_source not in DATE_SOURCES:
            raise ValueError(f"invalid taken_source {taken_source!r}: expected one of {DATE_SOURCES}")
        now = self.clock()
        with self.session() as s:
            img = s.scalar(sa.select(FaceImage).where(FaceImage.app == app, FaceImage.ref == ref))
            if img is None:
                img = FaceImage(app=app, ref=ref, created_at=now)
                s.add(img)
            img.path, img.url = path or img.path, url or img.url
            img.width, img.height = int(width or img.width or 0), int(height or img.height or 0)
            img.taken_at = taken_at if taken_at is not None else img.taken_at
            if capture_type is not None:
                img.capture_type = capture_type
            if taken_precision is not None:
                img.taken_precision = taken_precision
            if taken_source is not None:
                img.taken_source = taken_source
            img.medium = medium or img.medium
            img.model, img.settings_hash = model, settings_hash
            s.flush()
            for t in {app, *(str(t).strip()[:128] for t in tags if str(t).strip())}:
                if s.get(FaceImageTag, (img.id, t)) is None:
                    s.add(FaceImageTag(image_id=img.id, tag=t))
            old = list(s.scalars(sa.select(Face).where(Face.image_id == img.id)))
            decided = (
                set(s.scalars(sa.select(FaceAssignment.face_id).where(FaceAssignment.face_id.in_([f.id for f in old]))))
                if old
                else set()
            )
            kept = set()
            for d in faces:
                box = [float(v) for v in (d.get("box") or d.get("bbox"))[:4]]
                match = max(old, key=lambda f: iou(box, (f.x0, f.y0, f.x1, f.y1)), default=None)
                if (
                    match is not None
                    and match.id not in kept
                    and iou(box, (match.x0, match.y0, match.x1, match.y1)) >= 0.5
                ):
                    f = match
                else:
                    f = Face(
                        image_id=img.id,
                        x0=box[0],
                        y0=box[1],
                        x1=box[2],
                        y1=box[3],
                        det_score=float(d.get("det_score") or 0.0),
                        created_at=now,
                    )
                    s.add(f)
                f.x0, f.y0, f.x1, f.y1 = box
                f.det_score = float(d.get("det_score") or f.det_score or 0.0)
                f.kps, f.pose = d.get("kps") or f.kps, d.get("pose") or f.pose
                f.found_by = str(d.get("found_by") or f.found_by or "scan")[:32]
                s.flush()
                kept.add(f.id)
                if d.get("embedding") is not None:
                    norm = float(d["norm"]) if d.get("norm") is not None else None
                    e = s.scalar(
                        sa.select(FaceEmbedding).where(FaceEmbedding.face_id == f.id, FaceEmbedding.model == model)
                    )
                    if e is None:
                        s.add(
                            FaceEmbedding(
                                face_id=f.id,
                                model=model,
                                vector=[float(v) for v in d["embedding"]],
                                created_at=now,
                                settings_hash=settings_hash,
                                norm=norm,
                            )
                        )
                    else:
                        e.vector, e.settings_hash, e.created_at, e.norm = (
                            [float(v) for v in d["embedding"]],
                            settings_hash,
                            now,
                            norm,
                        )
            for f in old:
                if f.id not in kept and f.id not in decided:
                    s.delete(f)
            s.commit()
            return self._image_dict(s, img)

    def update_image_dates(self, app, items):
        """Bulk-update capture date metadata (`taken_at`, `taken_precision`, `taken_source`, optional `capture_type`)
        on existing indexed images in one transaction, without re-running detection or touching faces/embeddings.
        Each item specifies either `ref` (matched with `app`) or `image_id`. Passing `taken_at=None` clears the date."""
        app_str = str(app or "").strip()[:64]
        if not app_str:
            raise ValueError("app is needed")
        if not items:
            return dict(updated=0, missing=0)
        validated = []
        for it in items:
            ref = it.get("ref")
            image_id = it.get("image_id")
            if ref is None and image_id is None:
                raise ValueError("each item needs ref or image_id")
            prec = it.get("taken_precision")
            if prec is not None and prec not in DATE_PRECISIONS:
                raise ValueError(f"invalid taken_precision {prec!r}: expected one of {DATE_PRECISIONS}")
            src = it.get("taken_source")
            if src is not None and src not in DATE_SOURCES:
                raise ValueError(f"invalid taken_source {src!r}: expected one of {DATE_SOURCES}")
            ctype = it.get("capture_type")
            if ctype is not None and ctype not in CAPTURE_TYPES:
                raise ValueError(f"invalid capture_type {ctype!r}: expected one of {CAPTURE_TYPES}")
            taken_at = None if it.get("taken_at") is None else float(it["taken_at"])
            validated.append(
                dict(
                    ref=None if ref is None else str(ref)[:512],
                    image_id=None if image_id is None else int(image_id),
                    taken_at=taken_at,
                    taken_precision=prec,
                    taken_source=src,
                    capture_type=ctype,
                )
            )
        with self.session() as s:
            by_ref: dict[str, FaceImage] = {}
            by_id: dict[int, FaceImage] = {}
            refs = list({v["ref"] for v in validated if v["ref"] is not None})
            for part in _chunks(refs):
                for img in s.scalars(sa.select(FaceImage).where(FaceImage.app == app_str, FaceImage.ref.in_(part))):
                    by_ref[img.ref] = img
            ids = list({v["image_id"] for v in validated if v["image_id"] is not None})
            for part in _chunks(ids):
                for img in s.scalars(sa.select(FaceImage).where(FaceImage.app == app_str, FaceImage.id.in_(part))):
                    by_id[img.id] = img
            updated = missing = 0
            for v in validated:
                img = by_id.get(v["image_id"]) if v["image_id"] is not None else by_ref.get(v["ref"])
                if img is None:
                    missing += 1
                    continue
                img.taken_at = v["taken_at"]
                img.taken_precision = v["taken_precision"]
                img.taken_source = v["taken_source"]
                if v["capture_type"] is not None:
                    img.capture_type = v["capture_type"]
                updated += 1
            s.commit()
            return dict(updated=updated, missing=missing)

    def save_embeddings(self, *, model, items, settings_hash=None):
        """Upsert embeddings (and optional quality `norm`) for existing faces by `face_id`, for backfilling a second
        recogniser (such as `face-judge` AdaFace) without re-running detection. `items` are `{face_id, embedding, norm?}`."""
        model = str(model)[:128]
        if not model:
            raise ValueError("model is required")
        now = self.clock()
        saved = 0
        with self.session() as s:
            for item in items:
                fid = int(item["face_id"])
                if s.get(Face, fid) is None:
                    raise NotFound(f"no such face: {fid}")
                vec = [float(v) for v in item["embedding"]]
                norm = float(item["norm"]) if item.get("norm") is not None else None
                e = s.scalar(sa.select(FaceEmbedding).where(FaceEmbedding.face_id == fid, FaceEmbedding.model == model))
                if e is None:
                    s.add(
                        FaceEmbedding(
                            face_id=fid,
                            model=model,
                            vector=vec,
                            created_at=now,
                            settings_hash=settings_hash,
                            norm=norm,
                        )
                    )
                else:
                    e.vector, e.settings_hash, e.created_at, e.norm = vec, settings_hash, now, norm
                saved += 1
            s.commit()
        return dict(model=model, saved=saved)

    def faces_missing_embedding(self, model, *, status="confirmed", after=0, limit=500):
        """Faces lacking an embedding for `model` (default: confirmed faces only), ordered by face id (`Face.id > after`
        for cursor paging past permanently skipped faces), with the picture path/medium, size, box and landmarks needed
        to run a second recogniser (`face-judge`)."""
        model = str(model)[:128]
        if not model:
            raise ValueError("model is required")
        cap = max(1, min(int(limit), 5000))
        with self.session() as s:
            has_model = sa.select(FaceEmbedding.face_id).where(FaceEmbedding.model == model)
            if status is not None:
                state = self._current(s)
                want = sorted(fid for fid, st in state.items() if st.status == status and fid > int(after))
                rows = []
                for part in _chunks(want):
                    rows.extend(
                        s.execute(
                            sa.select(Face, FaceImage)
                            .join(FaceImage, Face.image_id == FaceImage.id)
                            .where(Face.id.in_(part), ~Face.id.in_(has_model))
                            .order_by(Face.id)
                        )
                    )
                    if len(rows) >= cap:
                        break
            else:
                rows = list(
                    s.execute(
                        sa.select(Face, FaceImage)
                        .join(FaceImage, Face.image_id == FaceImage.id)
                        .where(~Face.id.in_(has_model), Face.id > int(after))
                        .order_by(Face.id)
                        .limit(cap)
                    )
                )
            out = []
            for f, img in rows[:cap]:
                out.append(
                    dict(
                        face_id=f.id,
                        image_id=img.id,
                        path=img.path,
                        medium=img.medium,
                        width=img.width,
                        height=img.height,
                        box=[f.x0, f.y0, f.x1, f.y1],
                        kps=f.kps or [],
                    )
                )
            return out

    def delete_images(self, *, ids=None, app=None, tag=None, dry_run=True):
        """Remove pictures from the store with everything hanging on them: their faces, embeddings, decisions (assignments) and hints. Pick
        them by `ids`, `app`, `tag` (pictures matching every one given; `ids=[]` matches none); at least one is needed, so nothing removes the whole store.
        `dry_run` (the default) only counts. Answers {images, faces, decisions, confirmed, hints, deleted, media}: `confirmed` is how many of
        the faces a person had named (their decisions go too), `media` the kept copies no other picture uses (for the caller to remove)."""
        if ids is None and not app and not tag:
            raise ValueError("say which pictures: ids, app or tag")
        with self.session() as s:
            q = sa.select(FaceImage.id)
            if (
                ids is not None
            ):  # an empty list matches nothing: it never widens the other selectors to all their pictures
                q = q.where(FaceImage.id.in_([int(i) for i in ids]))
            if app:
                q = q.where(FaceImage.app == str(app))
            if tag:
                q = q.where(FaceImage.id.in_(sa.select(FaceImageTag.image_id).where(FaceImageTag.tag == str(tag))))
            images = list(s.scalars(q))
            faces = []
            for part in _chunks(images):
                faces += list(s.scalars(sa.select(Face.id).where(Face.image_id.in_(part))))
            state = self._current(s, faces) if faces else {}
            decisions = hints = 0
            for part in _chunks(faces):
                decisions += s.scalar(sa.select(sa.func.count()).where(FaceAssignment.face_id.in_(part))) or 0
            for part in _chunks(images):
                hints += s.scalar(sa.select(sa.func.count()).where(FaceHint.image_id.in_(part))) or 0
            media = set()
            for part in _chunks(images):
                media.update(m for m in s.scalars(sa.select(FaceImage.medium).where(FaceImage.id.in_(part))) if m)
            if media:  # a kept copy is named by its content: another picture may share it
                media -= set(
                    s.scalars(
                        sa.select(FaceImage.medium).where(
                            FaceImage.medium.in_(sorted(media)), FaceImage.id.not_in(images)
                        )
                    )
                )
            out = dict(
                images=len(images),
                faces=len(faces),
                decisions=decisions,
                confirmed=sum(1 for a in state.values() if a.status == "confirmed"),
                hints=hints,
                deleted=False,
                media=sorted(media),
                face_ids=faces,
            )
            if dry_run or not images:
                return out
            for part in _chunks(faces):  # by hand, not by ON DELETE CASCADE: SQLite enforces it only when asked to
                s.execute(sa.delete(FaceAssignment).where(FaceAssignment.face_id.in_(part)))
                s.execute(sa.delete(FaceHint).where(FaceHint.face_id.in_(part)))
                s.execute(sa.delete(FaceEmbedding).where(FaceEmbedding.face_id.in_(part)))
            for part in _chunks(images):
                s.execute(sa.delete(FaceHint).where(FaceHint.image_id.in_(part)))
                s.execute(sa.delete(Face).where(Face.image_id.in_(part)))
                s.execute(sa.delete(FaceImageTag).where(FaceImageTag.image_id.in_(part)))
                s.execute(sa.delete(FaceImage).where(FaceImage.id.in_(part)))
            s.commit()
            out["deleted"] = True
            return out

    def face(self, face_id):
        with self.session() as s:
            f = s.get(Face, int(face_id))
            if f is None:
                raise NotFound(f"no such face: {face_id}")
            img = s.get(FaceImage, f.image_id)
            return dict(face_row(f, self._current(s, [f.id]).get(f.id)), app=img.app, ref=img.ref)

    def embedding(self, face_id, model):
        with self.session() as s:
            v = s.scalar(
                sa.select(FaceEmbedding.vector).where(
                    FaceEmbedding.face_id == int(face_id), FaceEmbedding.model == model
                )
            )
            if v is None:
                if s.get(Face, int(face_id)) is None:
                    raise NotFound(f"no such face: {face_id}")
                raise ValueError(f"face {face_id} has no {model} embedding yet")
            return v

    def image_for_face(self, face_id):
        with self.session() as s:
            f = s.get(Face, int(face_id))
            if f is None:
                raise NotFound(f"no such face: {face_id}")
            img = s.get(FaceImage, f.image_id)
            return dict(
                path=img.path,
                medium=img.medium,
                width=img.width,
                height=img.height,
                box=[f.x0, f.y0, f.x1, f.y1],
                turn=f.rotation if f.rotation is not None else img.rotation or 0,
            )

    def set_rotation(self, image_id, turns, *, source="human"):
        """Say how many quarter turns clockwise (0-3, on top of the EXIF turn) make a picture upright: a person's answer clears its faces' own rotations, so every face
        follows it (an automatic one leaves them). Answers the face ids whose crops changed. `source` is `human` or `auto`; an automatic one never replaces a human one."""
        turns = int(turns)
        if turns not in (0, 1, 2, 3):
            raise ValueError("turns is 0, 1, 2 or 3 quarter turns clockwise")
        if source not in ("human", "auto"):
            raise ValueError("source is human or auto")
        with self.session() as s:
            img = s.get(FaceImage, int(image_id))
            if img is None:
                raise NotFound(f"no such picture: {image_id}")
            faces = list(s.scalars(sa.select(Face).where(Face.image_id == img.id)))
            # one conditional write: an automatic answer never replaces a person's, even when two requests overlap
            stmt = sa.update(FaceImage).where(FaceImage.id == img.id).values(rotation=turns, rotation_source=source)
            if source == "auto":
                stmt = stmt.where(sa.or_(FaceImage.rotation_source.is_(None), FaceImage.rotation_source != "human"))
            if s.execute(stmt).rowcount == 0:
                return []
            if (
                source == "human"
            ):  # a person's answer for the picture is for every face in it; an automatic one leaves their own turns alone
                for f in faces:
                    f.rotation = None
            s.commit()
            return [f.id for f in faces]

    def rotation_candidates(self, *, after=0, limit=100, recheck=False, scan=2000):
        """Pictures worth looking at for a turn: a kept copy, not yet checked (`rotation` null; with `recheck`, also those an automatic check found upright),
        and every landmarked face lying the same quarter turn off upright by its eye line. Reads the `scan` pictures after id `after`; answers
        ({image_id, medium, turns, faces} for up to `limit` of them, the last picture id read), so a caller pages on with it."""
        from stratamodels.faces.orientation import candidate_turns

        with self.session() as s:
            q = sa.select(FaceImage.id, FaceImage.medium).where(
                FaceImage.id > int(after), FaceImage.medium.is_not(None)
            )
            if recheck:
                q = q.where(
                    sa.or_(
                        FaceImage.rotation.is_(None),
                        sa.and_(FaceImage.rotation_source == "auto", FaceImage.rotation == 0),
                    )
                )
            else:
                q = q.where(FaceImage.rotation.is_(None))
            rows = list(s.execute(q.order_by(FaceImage.id).limit(max(1, int(scan)))))
            if not rows:
                return [], int(after)
            by: dict[int, list] = {}
            for f in s.scalars(sa.select(Face).where(Face.image_id.in_([r[0] for r in rows]))):
                by.setdefault(f.image_id, []).append(dict(kps=f.kps))
            out, last = [], rows[-1][0]
            for image_id, medium in rows:
                turns = candidate_turns(by.get(image_id, []))
                if turns:
                    out.append(dict(image_id=image_id, medium=medium, turns=turns, faces=len(by[image_id])))
                    if len(out) >= int(limit):
                        last = image_id
                        break
            return out, last

    def set_face_rotation(self, face_id, turns):
        """A face's own quarter turns clockwise to upright, when it differs from its picture's (None: follow the picture)."""
        if turns is not None and int(turns) not in (0, 1, 2, 3):
            raise ValueError("turns is 0, 1, 2, 3 or null")
        with self.session() as s:
            f = s.get(Face, int(face_id))
            if f is None:
                raise NotFound(f"no such face: {face_id}")
            f.rotation = None if turns is None else int(turns)
            s.commit()
            return f.id

    # ---- search and clustering -----------------------------------------------------------------------------------------------------------
    def search(self, vector, model, *, k=20, tags=None, include=(), named=None, max_distance=None, exclude=()):
        """The faces nearest `vector` among `model`'s embeddings, in scope (tags, opt-in), closest first. `named` True/False keeps faces with or
        without a confirmed person. The confirmed faces of an opt-in tag that shares them are in scope too (never its other faces, which are
        left out before the index's limit, so they never crowd out a face that can be answered). Asks the index for more than `k` when it
        must filter after it (named), so the answer is still k long."""
        k = max(1, min(int(k), 500))
        with self.session() as s:
            stmt = (
                sa.select(FaceEmbedding)
                .join(Face, Face.id == FaceEmbedding.face_id)
                .join(FaceImage, FaceImage.id == Face.image_id)
                .where(
                    FaceEmbedding.model == model,
                    self._scope(s, tags, include, named_too=named is not False),
                    self.usable(),
                )
            )
            if exclude:
                stmt = stmt.where(FaceEmbedding.face_id.not_in([int(x) for x in exclude]))
            lent = self._shared_named(s, tags, include) if named is not False else None
            if lent is not None:
                stmt = stmt.where(lent)
            want = k if named is None else k * 5 + 50
            hits = nearest(s, FaceEmbedding.vector, vector, k=want, select=stmt, max_distance=max_distance)
            state = self._current(s, [e.face_id for e, _ in hits])
            out = []
            for e, d in hits:
                st = state.get(e.face_id)
                is_named = st is not None and st.status == "confirmed" and st.identity_id is not None
                if named is not None and bool(named) != is_named:
                    continue
                f = s.get(Face, e.face_id)
                img = s.get(FaceImage, f.image_id)
                out.append(dict(face=face_row(f, st), distance=round(float(d), 6), app=img.app, ref=img.ref))
                if len(out) >= k:
                    break
            return out

    def identify(self, vector, model, *, k=15, max_distance=IDENTIFY_MAX_DISTANCE, tags=None, include=(), top=5):
        """Who a face is: the confirmed people among its `k` nearest confirmed faces closer than `max_distance`, best first. Each has `votes`
        (how many of the nearest faces are theirs), `best` and `mean` distance. Empty when nobody is close enough: an unknown face."""
        hits = self.search(vector, model, k=k, tags=tags, include=include, named=True, max_distance=max_distance)
        by: dict[int, list[float]] = {}
        for h in hits:
            by.setdefault(int(h["face"]["identity_id"]), []).append(float(h["distance"]))
        ranked = sorted(by.items(), key=lambda kv: (-len(kv[1]), min(kv[1])))[: max(1, int(top))]
        out = []
        with self.session() as s:
            for iid, ds in ranked:
                row = s.get(Identity, self._root(s, iid))
                if row is None:
                    continue
                name = row.name or (row.fields or {}).get("name")
                out.append(
                    dict(
                        identity_id=iid,
                        name=name,
                        votes=len(ds),
                        best=round(min(ds), 6),
                        mean=round(sum(ds) / len(ds), 6),
                    )
                )
        return out

    def cluster(
        self,
        model,
        *,
        tags=None,
        include=(),
        threshold=None,
        min_size=2,
        limit=MAX_CLUSTER,
        min_score=None,
        suggested=True,
    ):
        """Faces nobody has decided about (no confirmed person, not rejected), grouped by average linkage on cosine distance, largest group first.
        The newest `limit` faces in scope are grouped. `suggested` False leaves out faces waiting on a suggestion too (they are decided on
        their person's page, not as unnamed)."""
        from scipy.cluster.hierarchy import fcluster, linkage

        t = CLUSTER_THRESHOLD if threshold is None else float(threshold)
        limit = max(2, min(int(limit), MAX_CLUSTER))
        with self.session() as s:
            q = (
                sa.select(FaceEmbedding.face_id)
                .join(Face, Face.id == FaceEmbedding.face_id)
                .join(FaceImage, FaceImage.id == Face.image_id)
                .where(FaceEmbedding.model == model, self._scope(s, tags, include), self.usable(min_score))
                .order_by(Face.id.desc())
            )
            state = self._current(s)
            free = [f for f in s.scalars(q) if f not in state or (suggested and state[f].status == "suggested")][
                :limit
            ]  # an undone decision frees the face
            rows = (
                s.execute(
                    sa.select(FaceEmbedding.face_id, FaceEmbedding.vector).where(
                        FaceEmbedding.model == model, FaceEmbedding.face_id.in_(free)
                    )
                ).all()
                if free
                else []
            )
        if len(rows) < max(2, min_size):
            return []
        ids = np.array([r[0] for r in rows])
        E = np.array([r[1] for r in rows], dtype=np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        lab = fcluster(linkage(E, "average", metric="cosine"), t, "distance")
        groups = defaultdict(list)
        for i, c in zip(ids, lab, strict=True):
            groups[int(c)].append(int(i))
        out = [dict(faces=sorted(g), size=len(g)) for g in groups.values() if len(g) >= min_size]
        out.sort(key=lambda g: (-g["size"], g["faces"][0]))
        return out

    def group_tracks(self, model, tracks, *, apart=(), threshold=None, tags=None, include=(), suggest=TRACK_SUGGEST):
        """A video's face tracks (strata_python face-tracks answers: [{key, embedding}]) grouped into people, for an app to name a group at a
        time instead of a track: average linkage on the tracks' embeddings (`group_apart`), never putting two tracks in one group when
        `apart` says they were seen together (two faces in one frame are two people). Each group gets the known person its mean embedding
        is nearest, when the `suggest` (k, max distance, share) nearest confirmed faces in scope mostly agree; it is only a suggestion, and
        nothing is stored. Largest group first. Nothing here reads the tracks back: an app keeps them, and asks again after a change.
        A track that names its stored stills (`faces`) and has none over the store's bar is not grouped but answered in `hidden`, so an app
        never has to judge tiny or doubtful faces itself. Returns {groups, hidden}."""
        tracks = list(tracks)
        named = [int(f) for t in tracks for f in (t.get("faces") or [])]
        if named:
            with self.session() as s:
                ok = set(s.scalars(sa.select(Face.id).where(Face.id.in_(named), self.usable())))
            hidden = [str(t["key"]) for t in tracks if t.get("faces") and not ok & {int(f) for f in t["faces"]}]
            tracks = [t for t in tracks if str(t["key"]) not in set(hidden)]
        else:
            hidden = []
        keys = [str(t["key"]) for t in tracks]
        if len(set(keys)) != len(keys):
            raise ValueError("every track needs a key of its own")
        if len(keys) > MAX_CLUSTER:
            raise ValueError(f"at most {MAX_CLUSTER} tracks are grouped at once, not {len(keys)}")
        if not keys:
            return dict(groups=[], hidden=hidden)
        E = np.array([t["embedding"] for t in tracks], dtype=np.float32)
        if E.ndim != 2:
            raise ValueError("every track needs an embedding of the same length")
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        index = {k: i for i, k in enumerate(keys)}
        pairs = [(index[str(a)], index[str(b)]) for a, b in apart if str(a) in index and str(b) in index]
        t = CLUSTER_THRESHOLD if threshold is None else float(threshold)
        k, max_distance, share = suggest
        groups = group_apart(E, pairs, t)
        means = np.array([E[m].mean(axis=0) for m in groups], dtype=np.float32).reshape(len(groups), E.shape[1])
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-9)
        nearest_named = self._named_nearest(model, means, k=k, max_distance=max_distance, tags=tags, include=include)
        out = []
        for members, hits in zip(groups, nearest_named, strict=True):
            out.append(dict(tracks=[keys[i] for i in members], size=len(members), suggested=self._vote(hits, share)))
        out.sort(key=lambda g: (-g["size"], index[g["tracks"][0]]))
        return dict(groups=out, hidden=hidden)

    def _named_nearest(self, model, queries, *, k, max_distance=None, tags=None, include=()):
        """For each row of `queries` (unit vectors), what `search(..., named=True)` answers (the `k` nearest confirmed faces in scope, as
        hits with `face.identity_id`), from one read of the confirmed faces' vectors instead of a search each: a search here is an exact
        scan of every face (the scope's filters keep Postgres off the vector index), about 0.4 s on omarchy's 225,000 faces, so a tape's
        31 groups took 14 s (2026-11-28). Confirmed faces are a few tens of thousands at most, read once and compared in numpy."""
        if not len(queries):
            return []
        with self.session() as s:
            ever = sa.select(FaceAssignment.face_id).where(FaceAssignment.status == "confirmed")
            stmt = (
                sa.select(FaceEmbedding.face_id, FaceEmbedding.vector)
                .join(Face, Face.id == FaceEmbedding.face_id)
                .join(FaceImage, FaceImage.id == Face.image_id)
                .where(
                    FaceEmbedding.model == model,
                    FaceEmbedding.face_id.in_(ever),
                    FaceEmbedding.vector.is_not(None),
                    self._scope(s, tags, include, named_too=True),
                    self.usable(),
                )
            )
            lent = self._shared_named(s, tags, include)
            if lent is not None:
                stmt = stmt.where(lent)
            rows = s.execute(stmt).all()
            state = {}
            for part in _chunks([int(f) for f, _ in rows]):
                state.update(
                    self._current(s, part)
                )  # the newest decision not undone: confirmed still, and for whom (through merges)
            keep = [
                (int(f), v)
                for f, v in rows
                if (st := state.get(int(f))) and st.status == "confirmed" and st.identity_id is not None
            ]
            if not keep:
                return [[] for _ in range(len(queries))]
            V = np.array([list(v) for _, v in keep], dtype=np.float32)
            V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
            D = 1.0 - np.asarray(queries, dtype=np.float32) @ V.T  # cosine distance, as pgvector's <=>
            out = []
            for row in D:
                order = np.argsort(row, kind="stable")[:k]
                out.append(
                    [
                        dict(
                            face=face_row(s.get(Face, keep[i][0]), state[keep[i][0]]), distance=round(float(row[i]), 6)
                        )
                        for i in order
                        if max_distance is None or row[i] <= max_distance
                    ]
                )
            return out

    def _vote(self, hits, share):
        """The person most of `hits` (confirmed faces) are, with their name and share, or None when no one holds `share` of them (and two)."""
        with self.session() as s:
            votes = defaultdict(int)
            for h in hits:
                votes[self._root(s, h["face"]["identity_id"])] += 1
            if not votes:
                return None
            who, n = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
            if n < max(2, share * len(hits)):
                return None
            return dict(
                identity_id=who,
                name=self._identity_dict(s, s.get(Identity, who))["name"],
                share=round(n / len(hits), 3),
            )

    # ---- people ----------------------------------------------------------------------------------------------------------------------------
    def _merge_graph(self, s):
        """(parent_of, children_of) for merged identities, loaded in one query."""
        parent_of = {}
        children_of = defaultdict(list)
        for mid, target in s.execute(
            sa.select(Identity.id, Identity.merged_into).where(Identity.merged_into.is_not(None))
        ):
            parent_of[mid] = target
            children_of[target].append(mid)
        return parent_of, children_of

    @staticmethod
    def _resolve_root(parent_of, identity_id):
        seen = set()
        i = int(identity_id)
        while i in parent_of and i not in seen:
            seen.add(i)
            i = parent_of[i]
        return i

    @staticmethod
    def _members_from(children_of, root_id):
        out, todo, seen = [root_id], [root_id], {root_id}
        while todo:
            nxt = []
            for p in todo:
                for k in children_of.get(p, ()):
                    if k not in seen:
                        seen.add(k)
                        nxt.append(k)
            todo = nxt
            out += todo
        return out

    def _root(self, s, identity_id):
        """The identity a merged one now lives in (following merges; a loop is impossible, merge refuses one)."""
        seen = set()
        i = int(identity_id)
        while i not in seen:
            seen.add(i)
            row = s.get(Identity, i)
            if row is None or row.merged_into is None:
                return i
            i = row.merged_into
        return i

    def _members(self, s, root_id):
        """A person and everyone merged into them (directly or through another merge), the person first."""
        out, todo = [root_id], [root_id]
        while todo:
            kids = list(s.scalars(sa.select(Identity.id).where(Identity.merged_into.in_(todo))))
            todo = [k for k in kids if k not in out]
            out += todo
        return out

    def _identity_dict(self, s, row, app=None, counts=None, *, members=None, merged=None, metas=None):
        # An app's fields and id for a merged person stay on the merged row (so an unmerge gives them back) and are read
        # through the survivor; the survivor's own win where both have them.
        if members is None:
            members = self._members(s, row.id)
        rank = {m: i for i, m in enumerate(members)}
        if metas is None:
            metas = list(s.scalars(sa.select(IdentityAppMetadata).where(IdentityAppMetadata.identity_id.in_(members))))
        metas = sorted(metas, key=lambda m: -rank[m.identity_id])
        apps = {}
        for m in metas:
            had = apps.get(m.app, dict(app_ref=None, fields={}))
            apps[m.app] = dict(app_ref=m.app_ref or had["app_ref"], fields=dict(had["fields"], **(m.fields or {})))
        glob = dict(row.fields or {})
        fields = dict(glob, **({"name": row.name} if row.name else {}))
        if app and app in apps:
            fields.update(apps[app]["fields"])
        if counts is None:
            counts = self._face_counts(s, [row.id])
        if merged is None:
            merged = sorted(s.scalars(sa.select(Identity.id).where(Identity.merged_into == row.id)))
        return dict(
            id=row.id,
            name=fields.get("name"),
            fields=fields,
            global_fields=glob,
            apps=apps,
            merged_into=row.merged_into,
            merged=merged,
            faces=counts.get(row.id, (0, 0))[0],
            suggested=counts.get(row.id, (0, 0))[1],
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def _tagged(self, s, face_ids, tag):
        """The faces among `face_ids` whose picture carries `tag` (a source: an app's name, or a tag it gave)."""
        out = set()
        for part in _chunks(sorted(face_ids)):
            out.update(
                s.scalars(
                    sa.select(Face.id)
                    .join(FaceImageTag, FaceImageTag.image_id == Face.image_id)
                    .where(Face.id.in_(part), FaceImageTag.tag == str(tag))
                )
            )
        return out

    def _face_counts(self, s, identity_ids=None, tag=None, *, merge_graph=None):
        """identity id -> [confirmed, suggested] faces, counting the faces of identities merged into it; with `tag`, only faces of pictures
        carrying it."""
        out = defaultdict(lambda: [0, 0])
        parent_of, children_of = merge_graph if merge_graph is not None else self._merge_graph(s)
        live = sa.or_(
            FaceAssignment.batch_id.is_(None),
            FaceAssignment.batch_id.in_(sa.select(FaceBatch.id).where(FaceBatch.undone_at.is_(None))),
        )
        newest = (
            sa.select(sa.func.max(FaceAssignment.id).label("max_id"))
            .where(live)
            .group_by(FaceAssignment.face_id)
            .subquery()
        )
        stmt = (
            sa.select(FaceAssignment.identity_id, FaceAssignment.status, sa.func.count())
            .join(newest, FaceAssignment.id == newest.c.max_id)
            .where(FaceAssignment.identity_id.is_not(None), FaceAssignment.status.in_(("confirmed", "suggested")))
            .group_by(FaceAssignment.identity_id, FaceAssignment.status)
        )
        if tag:
            stmt = (
                stmt.join(Face, Face.id == FaceAssignment.face_id)
                .join(FaceImageTag, FaceImageTag.image_id == Face.image_id)
                .where(FaceImageTag.tag == str(tag))
            )
        if identity_ids is not None:
            expanded = set()
            for ident_id in identity_ids:
                expanded.update(self._members_from(children_of, self._resolve_root(parent_of, ident_id)))
            if not expanded:
                return out
            stmt = stmt.where(FaceAssignment.identity_id.in_(expanded))
        for ident_id, status, n in s.execute(stmt):
            root = self._resolve_root(parent_of, ident_id)
            out[root][0 if status == "confirmed" else 1] += int(n)
        return out

    def identity(self, identity_id, app=None):
        with self.session() as s:
            row = s.get(Identity, self._root(s, identity_id))
            if row is None:
                raise NotFound(f"no such person: {identity_id}")
            return self._identity_dict(s, row, app)

    def identities(self, app=None, q=None, app_ref=None, limit=200, tag=None):
        """People, as `app` sees them. With `tag` (a source), only people with a face in pictures carrying it, their counts of those faces."""
        with self.session() as s:
            limit = max(1, min(int(limit), 2000))
            merge_graph = self._merge_graph(s)
            parent_of, children_of = merge_graph
            stmt = sa.select(Identity).where(Identity.merged_into.is_(None)).order_by(Identity.id)
            if app_ref is not None:  # the app's id may sit on a person since merged into another: answer the survivor
                owners = s.scalars(
                    sa.select(IdentityAppMetadata.identity_id).where(
                        IdentityAppMetadata.app == app, IdentityAppMetadata.app_ref == str(app_ref)
                    )
                )
                stmt = stmt.where(Identity.id.in_({self._resolve_root(parent_of, o) for o in owners}))
            if (
                not q
            ):  # a text search reads every person and limits after matching, so a match past the first `limit` is found
                stmt = stmt.limit(limit)
            counts = self._face_counts(s, tag=tag, merge_graph=merge_graph)
            if tag:  # a source's people: every one with a face there, however far down the list
                stmt = stmt.where(Identity.id.in_([i for i, c in counts.items() if c[0] or c[1]]))
            rows = list(s.scalars(stmt))
            members_by_id = {r.id: self._members_from(children_of, r.id) for r in rows}
            all_members = sorted({m for ms in members_by_id.values() for m in ms})
            metas_by_member = defaultdict(list)
            for part in _chunks(all_members):
                for m in s.scalars(sa.select(IdentityAppMetadata).where(IdentityAppMetadata.identity_id.in_(part))):
                    metas_by_member[m.identity_id].append(m)
            out = [
                self._identity_dict(
                    s,
                    r,
                    app,
                    counts,
                    members=members_by_id[r.id],
                    merged=sorted(children_of.get(r.id, ())),
                    metas=[m for mid in members_by_id[r.id] for m in metas_by_member.get(mid, ())],
                )
                for r in rows
            ]
            if q:
                needle = str(q).lower()
                out = [
                    i
                    for i in out
                    if any(
                        needle in str(v).lower()
                        for v in [i["name"], *i["fields"].values(), *(m["app_ref"] for m in i["apps"].values())]
                        if v
                    )
                ][:limit]
            return out

    def create_identity(self, name=None, fields=None, app=None, app_fields=None, app_ref=None):
        now = self.clock()
        cleaned = validate_identity_fields(fields or {})
        with self.session() as s:
            row = Identity(
                created_at=now,
                updated_at=now,
                name=(str(name).strip()[:300] or None) if name else None,
                fields=cleaned,
            )
            s.add(row)
            s.flush()
            if app and (app_fields is not None or app_ref is not None):
                self._set_app(s, row.id, app, app_fields or {}, app_ref)
            s.commit()
            return self._identity_dict(s, row, app)

    def update_identity(self, identity_id, name=None, fields=None):
        with self.session() as s:
            row = s.get(Identity, self._root(s, identity_id))
            if row is None:
                raise NotFound(f"no such person: {identity_id}")
            if name is not None:
                row.name = str(name).strip()[:300] or None
            if fields is not None:
                merged = dict(row.fields or {})
                for k, v in fields.items():
                    if v is None:
                        merged.pop(k, None)
                    else:
                        merged[k] = v
                row.fields = validate_identity_fields(merged)
            row.updated_at = self.clock()
            s.commit()
            return self._identity_dict(s, row)

    def _set_app(self, s, identity_id, app, fields, app_ref):
        app = str(app)[:64]
        if app_ref is not None:
            taken = s.scalar(
                sa.select(IdentityAppMetadata).where(
                    IdentityAppMetadata.app == app, IdentityAppMetadata.app_ref == str(app_ref)
                )
            )
            if taken is not None and taken.identity_id != identity_id:
                if self._root(s, taken.identity_id) != self._root(s, identity_id):
                    raise ValueError(f"{app} already calls person {taken.identity_id} {app_ref!r}")
                app_ref = None  # a person merged into this one holds it, and it is already read through this one
        m = s.get(IdentityAppMetadata, (identity_id, app))
        if m is None:
            m = IdentityAppMetadata(identity_id=identity_id, app=app, updated_at=self.clock())
            s.add(m)
        m.fields, m.updated_at = dict(fields or {}), self.clock()
        if app_ref is not None:
            m.app_ref = str(app_ref)[:256]

    def set_app_fields(self, identity_id, app, fields, app_ref=None):
        with self.session() as s:
            row = s.get(Identity, self._root(s, identity_id))
            if row is None:
                raise NotFound(f"no such person: {identity_id}")
            self._set_app(s, row.id, app, fields, app_ref)
            s.commit()
            return self._identity_dict(s, row, app)

    def _latest_ages(self, s: Session, face_ids):
        """Latest effective age assertion per face id: newest `source='human'` row wins when non-null; if the latest
        human confirmation was cleared (`age_years is None`), fall back to the newest `source='model'` estimate."""
        if not face_ids:
            return {}
        human: dict[int, FaceAgeAssertion] = {}
        model: dict[int, FaceAgeAssertion] = {}
        for part in _chunks(list({int(fid) for fid in face_ids})):
            rows = s.scalars(
                sa.select(FaceAgeAssertion)
                .where(FaceAgeAssertion.face_id.in_(part))
                .order_by(FaceAgeAssertion.at, FaceAgeAssertion.id)
            ).all()
            for r in rows:
                if r.source == "human":
                    human[r.face_id] = r
                elif r.source == "model":
                    model[r.face_id] = r
        best: dict[int, FaceAgeAssertion] = {}
        for fid in set(human) | set(model):
            h = human.get(fid)
            m = model.get(fid)
            if h is not None and h.age_years is not None:
                best[fid] = h
            elif m is not None and m.age_years is not None:
                best[fid] = m
            elif h is not None:
                best[fid] = h
            elif m is not None:
                best[fid] = m
        return best

    def set_face_ages(self, items, *, app="strata-models"):
        """Record append-only age assertions or model guesses on existing faces (D12).
        Each item is `{face_id, age_years?, age_min?, age_max?, source?: 'human'|'model', model?, confidence?, note?}`."""
        if not items:
            return 0
        now = self.clock()
        app_str = str(app or "strata-models")[:64]
        validated = []
        for it in items:
            fid = int(it["face_id"])
            source = str(it.get("source") or "human")
            if source not in AGE_SOURCES:
                raise ValueError(f"unknown age source {source!r}; expected one of {AGE_SOURCES}")
            age_years = None if it.get("age_years") is None else float(it["age_years"])
            age_min = None if it.get("age_min") is None else float(it["age_min"])
            age_max = None if it.get("age_max") is None else float(it["age_max"])
            for label, val in (("age_years", age_years), ("age_min", age_min), ("age_max", age_max)):
                if val is not None and not (0.0 <= val <= 120.0):
                    raise ValueError(f"{label} must be in [0, 120], got {val}")
            if age_min is not None and age_max is not None and age_min > age_max:
                raise ValueError(f"age_min ({age_min}) must be <= age_max ({age_max})")
            validated.append(
                dict(
                    face_id=fid,
                    source=source,
                    app=app_str,
                    at=now,
                    age_years=age_years,
                    age_min=age_min,
                    age_max=age_max,
                    model=None if it.get("model") is None else str(it["model"])[:128],
                    confidence=None if it.get("confidence") is None else float(it["confidence"]),
                    note=None if it.get("note") is None else str(it["note"])[:500],
                )
            )
        with self.session() as s:
            fids = list({v["face_id"] for v in validated})
            found: set[int] = set()
            for part in _chunks(fids):
                found.update(s.scalars(sa.select(Face.id).where(Face.id.in_(part))).all())
            missing = sorted(set(fids) - found)
            if missing:
                raise NotFound(f"no such face: {missing[0]}")
            for v in validated:
                s.add(FaceAgeAssertion(**v))
            s.commit()
            return len(validated)

    def faces_missing_age(
        self,
        *,
        identity_id: int | None = None,
        face_ids: list[int] | None = None,
        status: str | None = "confirmed",
        include_dated: bool = False,
        force: bool = False,
        limit: int = 200,
    ):
        """Faces needing a model age estimate, ordered by detection quality (or explicit `face_ids`).
        Skips faces that already have a non-null age assertion (unless `force=True`) or a DOB-implied age
        (unless `include_dated=True`). Safe for large Postgres archives (chunked queries)."""
        cap = max(1, min(int(limit), 2000))
        with self.session() as s:
            birth_by_ident: dict[int, str | None] = {}
            target_ids: list[int]
            state_map = {}

            if face_ids is not None:
                target_ids = list(dict.fromkeys(int(fid) for fid in face_ids))[:cap]
                if not target_ids:
                    return []
                state_map = self._current(s, target_ids)
            elif identity_id is not None:
                root = self._root(s, identity_id)
                ident = s.get(Identity, root)
                if ident is None:
                    raise NotFound(f"no such person: {identity_id}")
                raw_b = (ident.fields or {}).get("birth_date")
                birth_by_ident[root] = raw_b if isinstance(raw_b, str) else None
                state_map = self._current(s)
                target_ids = [
                    a.face_id
                    for a in state_map.values()
                    if a.identity_id == root and (status is None or a.status == status)
                ]
                if not target_ids:
                    return []
            else:
                state_map = self._current(s)
                target_ids = [a.face_id for a in state_map.values() if status is None or a.status == status]
                if not target_ids:
                    return []

            # Preload birth dates for any identities referenced by target faces when include_dated=False.
            if not include_dated:
                need_idents = {
                    a.identity_id
                    for fid in target_ids
                    if (a := state_map.get(fid)) is not None and a.identity_id is not None
                } - set(birth_by_ident)
                for part in _chunks(list(need_idents)):
                    for ident_row in s.scalars(sa.select(Identity).where(Identity.id.in_(part))).all():
                        raw_b = (ident_row.fields or {}).get("birth_date")
                        birth_by_ident[ident_row.id] = raw_b if isinstance(raw_b, str) else None

            existing_ages = {} if force else self._latest_ages(s, target_ids)
            rows_all: list[tuple[Face, FaceImage]] = []
            for part in _chunks(target_ids):
                rows_all.extend(
                    s.execute(
                        sa.select(Face, FaceImage)
                        .join(FaceImage, Face.image_id == FaceImage.id)
                        .where(Face.id.in_(part))
                    ).all()
                )
            rows_all.sort(key=lambda pair: (-float(pair[0].det_score or 0.0), pair[0].id))

            out = []
            for f, img in rows_all:
                if len(out) >= cap:
                    break
                if not force:
                    a_row = existing_ages.get(f.id)
                    if a_row is not None and a_row.age_years is not None:
                        continue
                if not include_dated:
                    st = state_map.get(f.id)
                    b_str = birth_by_ident.get(st.identity_id) if st is not None and st.identity_id else None
                    if age_at(b_str, img.taken_at) is not None:
                        continue
                out.append(
                    dict(
                        face_id=f.id,
                        image_id=img.id,
                        path=img.path,
                        medium=img.medium,
                        width=img.width,
                        height=img.height,
                        box=[f.x0, f.y0, f.x1, f.y1],
                        kps=f.kps or [],
                    )
                )
            return out

    def faces_of(self, identity_id, status="confirmed", limit=500, offset=0):
        """The faces assigned to a person (and to anyone merged into them) whose current state is `status`, best detected first; `offset`
        skips that many (pages of a long list). Enriched with image capture date (`taken_at`) and chronological age fields."""
        with self.session() as s:
            root = self._root(s, identity_id)
            ident = s.get(Identity, root)
            if ident is None:
                raise NotFound(f"no such person: {identity_id}")
            birth_date = (ident.fields or {}).get("birth_date")
            birth_str = birth_date if isinstance(birth_date, str) else None
            ids = [a.face_id for a in self._current(s).values() if a.identity_id == root and a.status == status]
            if not ids:
                return []
            rows = list(
                s.execute(
                    sa.select(Face, FaceImage)
                    .join(FaceImage, Face.image_id == FaceImage.id)
                    .where(Face.id.in_(ids))
                    .order_by(Face.det_score.desc(), Face.id)
                    .offset(max(0, int(offset)))
                    .limit(max(1, min(int(limit), 5000)))
                )
            )
            fids = [f.id for f, _ in rows]
            state = self._current(s, fids)
            ages = self._latest_ages(s, fids)
            out = []
            for f, img in rows:
                d = face_row(f, state.get(f.id))
                a = ages.get(f.id)
                implied = age_at(birth_str, img.taken_at)
                if a is not None and a.source == "human" and a.age_years is not None:
                    eff = a.age_years
                elif implied is not None:
                    eff = implied
                elif a is not None and a.age_years is not None:
                    eff = a.age_years
                else:
                    eff = None
                d.update(
                    turn=f.rotation if f.rotation is not None else img.rotation or 0,
                    taken_at=img.taken_at,
                    taken_precision=img.taken_precision,
                    capture_type=img.capture_type,
                    age_years=a.age_years if a is not None else None,
                    age_min=a.age_min if a is not None else None,
                    age_max=a.age_max if a is not None else None,
                    age_source=a.source if a is not None else None,
                    age_model=a.model if a is not None else None,
                    implied_age_years=implied,
                    effective_age_years=eff,
                    age_band=age_band(eff),
                )
                out.append(d)
            return out

    def review(
        self,
        identity_id,
        model,
        limit=48,
        min_confirmed=REVIEW_MIN_CONFIRMED,
        pool=REVIEW_POOL,
        threshold=REVIEW_CLUSTER,
        min_likeness=None,
        tag=None,
    ):
        """The next round of a person's suggested faces to decide, most certain first, scored afresh on every call (so each round a person
        confirms makes the next one surer). The model of the person: with `min_confirmed` confirmed faces, the centre of their densest bunch
        (up to EXEMPLARS*10 best detected); before that, the largest group (average linkage at `threshold`) among their `pool` most confident
        suggestions, every face of which an app already says may be them. A suggested face nearer a face rejected for this person than the
        model is left out of the round (it looks like the one that was not them). Answers {basis, basis_faces, suggested, confirmed, near
        (within 0.3 / 0.4 / 0.5), counts (how many are at least each likeness 0.50-0.95, likeness = 1 - distance), left_out, items: faces with
        `distance`, closest first}. `min_likeness` keeps only the faces at least that alike (with a large `limit`: all of them at once); `tag`
        only the suggestions from pictures carrying it (one source, such as a video eval's stills)."""
        from scipy.cluster.hierarchy import fcluster, linkage

        centres: list[np.ndarray] = []
        with self.session() as s:
            root = self._root(s, identity_id)
            ident = s.get(Identity, root)
            if ident is None:
                raise NotFound(f"no such person: {identity_id}")
            raw_dob = (ident.fields or {}).get("birth_date")
            dob = raw_dob if isinstance(raw_dob, str) and raw_dob.strip() else None
            state = self._current(s)
            mine = {f: a for f, a in state.items() if a.identity_id == root}
            sug = [f for f, a in mine.items() if a.status == "suggested"]
            if (
                tag and sug
            ):  # one source's suggestions only (the model of the person is still built from all their faces)
                keep = self._tagged(s, sug, tag)
                sug = [f for f in sug if f in keep]
            if (
                sug
            ):  # a suggestion under the store's bar is not offered (it stays, and comes back if the bar is lowered)
                ok = set()
                for part in _chunks(sorted(sug)):
                    ok.update(s.scalars(sa.select(Face.id).where(Face.id.in_(part), self.usable())))
                sug = [f for f in sug if f in ok]
            conf = [f for f, a in mine.items() if a.status == "confirmed"]
            rej = [f for f, a in mine.items() if a.status == "rejected"]
            out = dict(basis=None, basis_faces=0, suggested=len(sug), confirmed=len(conf), near={}, counts={}, items=[])
            if not sug:
                return out
            emb = {}
            for part in _chunks(sorted(sug + rej)):
                for fid, vec in s.execute(
                    sa.select(FaceEmbedding.face_id, FaceEmbedding.vector).where(
                        FaceEmbedding.model == model, FaceEmbedding.face_id.in_(part)
                    )
                ):
                    emb[fid] = plan_hints.unit(np.array(vec, dtype=np.float64))
            if len(conf) >= min_confirmed:
                c_rows = list(
                    s.execute(
                        sa.select(FaceEmbedding.vector, FaceImage.taken_at)
                        .join(Face, Face.id == FaceEmbedding.face_id)
                        .join(FaceImage, FaceImage.id == Face.image_id)
                        .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(conf), self.usable())
                        .order_by(Face.det_score.desc())
                        .limit(EXEMPLARS * 10)
                    )
                )
                if c_rows:
                    vecs = [plan_hints.unit(np.array(v, dtype=np.float64)) for v, _ in c_rows]
                    centres = [plan_hints.centroid(np.array(vecs))]
                    if dob:
                        by_band: dict[str, list[np.ndarray]] = defaultdict(list)
                        for vec, taken_at in zip(vecs, (t for _, t in c_rows), strict=True):
                            band = age_band(age_at(dob, taken_at))
                            if band:
                                by_band[band].append(vec)
                        for b_vecs in by_band.values():
                            if len(b_vecs) >= 3:
                                centres.append(plan_hints.centroid(np.array(b_vecs)))
                    out.update(basis="confirmed", basis_faces=len(vecs))
        cand = [f for f in sug if f in emb]
        if not cand:
            return out
        if not centres:
            best = sorted(cand, key=lambda f: -(mine[f].confidence or 0.0))[: max(2, int(pool))]
            X = np.array([emb[f] for f in best])
            if len(best) > 1:
                lab = fcluster(linkage(X, "average", metric="cosine"), float(threshold), "distance")
                top = max(sorted(set(lab.tolist())), key=lambda c: int((lab == c).sum()))
                group = X[lab == top]
            else:
                group = X
            centres = [plan_hints.unit(group.mean(0))]
            out.update(basis="group", basis_faces=len(group))
        A = np.array([emb[f] for f in cand])
        C_mat = np.array(centres)
        d = (1.0 - A @ C_mat.T).min(1)
        if rej and any(f in emb for f in rej):
            R = np.array([emb[f] for f in rej if f in emb])
            nearest_rej = (1.0 - A @ R.T).min(1)
            keep = nearest_rej >= d
        else:
            keep = np.ones(len(cand), dtype=bool)
        out["near"] = {k: int(((d < float(k)) & keep).sum()) for k in ("0.3", "0.4", "0.5")}
        out["counts"] = {f"{x / 100:.2f}": int(((1.0 - d >= x / 100 - 1e-9) & keep).sum()) for x in range(50, 100, 5)}
        out["left_out"] = int((~keep).sum())
        if min_likeness is not None:
            keep = keep & (1.0 - d >= float(min_likeness) - 1e-9)
        order = [int(i) for i in np.argsort(d) if keep[i]][: max(1, min(int(limit), REVIEW_MAX))]
        with self.session() as s:
            faces = {}
            for part in _chunks([cand[i] for i in order]):
                faces.update({f.id: f for f in s.scalars(sa.select(Face).where(Face.id.in_(part)))})
        out["items"] = [dict(face_row(faces[cand[i]], mine[cand[i]]), distance=round(float(d[i]), 6)) for i in order]
        return out

    def changes(self, since=0, *, limit=500, app=None, status=None, undone_since=None):
        """Decisions made after `since` (an earlier answer's `next`), oldest first: what another app reads to follow the store (a face
        confirmed as a person, rejected, suggested). Each has the decision's id, face, picture (`app`/`ref` it was indexed under), person,
        status, who decided (`app`, `source`) and when. `app` and `status` narrow it. `undone` is true when its batch has since been undone
        (a decision undone later than it was read is only seen again through `undone_batches`: batches undone at or after `undone_since`).
        `next` is where to carry on: the last id answered, or `since` when nothing is new."""
        limit = max(1, min(int(limit), 2000))
        with self.session() as s:
            q = (
                sa.select(FaceAssignment, Face.image_id, FaceImage.app, FaceImage.ref, FaceBatch.undone_at)
                .join(Face, Face.id == FaceAssignment.face_id)
                .join(FaceImage, FaceImage.id == Face.image_id)
                .outerjoin(FaceBatch, FaceBatch.id == FaceAssignment.batch_id)
                .where(FaceAssignment.id > int(since))
                .order_by(FaceAssignment.id)
                .limit(limit)
            )
            if app:
                q = q.where(FaceAssignment.app == app)
            if status:
                q = q.where(FaceAssignment.status == status)
            rows = s.execute(q).all()
            items = [
                dict(
                    id=a.id,
                    face_id=a.face_id,
                    image_id=image_id,
                    image_app=image_app,
                    image_ref=image_ref,
                    status=a.status,
                    identity_id=a.identity_id,
                    app=a.app,
                    source=a.source,
                    confidence=a.confidence,
                    at=a.at,
                    batch_id=a.batch_id,
                    undone=undone_at is not None,
                )
                for a, image_id, image_app, image_ref, undone_at in rows
            ]
            undone = []
            if undone_since is not None:
                undone = list(
                    s.scalars(
                        sa.select(FaceBatch.id).where(FaceBatch.undone_at >= float(undone_since)).order_by(FaceBatch.id)
                    )
                )
            return dict(items=items, next=items[-1]["id"] if items else int(since), undone_batches=undone)

    def together(self, identity_id, limit=12):
        """The people confirmed in the same pictures as this person, most pictures first: `pictures` they share, and the person's own count
        (`of`), so a share reads as "in 40 of 200". Read-only; merged people count as their survivor."""
        limit = max(1, min(int(limit), 100))
        with self.session() as s:
            root = self._root(s, identity_id)
            if s.get(Identity, root) is None:
                raise NotFound(f"no such person: {identity_id}")
            members = set(self._members(s, root))
            current = self._current(s)
            theirs = {a.face_id for a in current.values() if a.status == "confirmed" and a.identity_id in members}
            if not theirs:
                return dict(of=0, items=[])
            images = set()
            for part in _chunks(sorted(theirs)):
                images.update(i for (i,) in s.execute(sa.select(Face.image_id).where(Face.id.in_(part))))
            others = []
            for part in _chunks(sorted(images)):
                rows = s.execute(sa.select(Face.id, Face.image_id).where(Face.image_id.in_(part)))
                others.extend((f, i) for f, i in rows if f not in theirs)
            state = {}
            for part in _chunks([f for f, _ in others]):
                state.update(self._current(s, part))
            shared: dict[int, set[int]] = {}
            roots: dict[int, int] = {}
            for fid, image_id in others:
                a = state.get(fid)
                if (
                    a is not None
                    and a.status == "confirmed"
                    and a.identity_id is not None
                    and a.identity_id not in members
                ):
                    if a.identity_id not in roots:
                        roots[a.identity_id] = self._root(s, a.identity_id)
                    shared.setdefault(roots[a.identity_id], set()).add(image_id)
            ranked = sorted(shared.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:limit]
            items = []
            for iid, imgs in ranked:
                row = s.get(Identity, iid)
                name = (row.name or (row.fields or {}).get("name")) if row is not None else None
                items.append(dict(identity_id=iid, name=name, pictures=len(imgs)))
            return dict(of=len(images), items=items)

    def check(
        self,
        identity_id,
        model,
        limit=48,
        min_confirmed=REVIEW_MIN_CONFIRMED,
        others=200,
        min_distance=CHECK_MIN_DISTANCE,
    ):
        """Confirmed faces of a person that look doubtful, the most doubtful first. A face is doubtful when it sits far from the centre of the
        person's densest bunch of confirmed faces (`distance`), or closer to another person's centre than to this one's (`closer_to`, with
        that person's id; each other person is their `others` most confident confirmed faces, centre as in `review`). Needs `min_confirmed`
        confirmed faces to say anything. Only doubtful faces are answered: at least `min_distance` from the centre (default 0.6, cosine; a
        person's faces mostly sit under 0.45) or nearer someone else, so a clean person gets none. Answers {confirmed, basis_faces, doubtful (how many
        there are in all), items (at most `limit`): faces with `distance`, `margin` (own distance minus the
        nearest other person's: positive means closer to someone else; None when nobody else has enough faces to compare with) and `closer_to`}; nothing is changed (the cost grows with the number of people with confirmed faces: one read of each), a person rejects a face in the
        usual way (`assign` with status `rejected`)."""
        with self.session() as s:
            root = self._root(s, identity_id)
            if s.get(Identity, root) is None:
                raise NotFound(f"no such person: {identity_id}")
            state = self._current(s)
            by_person: dict[int, list[int]] = defaultdict(list)
            for f, a in state.items():
                if a.status == "confirmed" and a.identity_id is not None:
                    by_person[a.identity_id].append(f)
            mine = by_person.get(root, [])
            out = dict(confirmed=len(mine), basis_faces=0, doubtful=0, items=[])
            if len(mine) < min_confirmed:
                return out
            emb: dict[int, np.ndarray] = {}
            for part in _chunks(sorted(mine)):
                for fid, vec in s.execute(
                    sa.select(FaceEmbedding.face_id, FaceEmbedding.vector)
                    .join(Face, Face.id == FaceEmbedding.face_id)
                    .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(part), self.usable())
                ):
                    emb[fid] = plan_hints.unit(np.array(vec, dtype=np.float64))
            if len(emb) < min_confirmed:
                return out
            centre = plan_hints.centroid(np.array(list(emb.values())))
            out["basis_faces"] = len(emb)
            rivals: dict[int, np.ndarray] = {}
            for pid, fids in by_person.items():
                if pid == root or len(fids) < min_confirmed:
                    continue
                rows: list[tuple[float, Any]] = []
                for part in _chunks(
                    sorted(fids)
                ):  # every confirmed face counts: the model's embeddings and the bar apply before the cap
                    rows += list(
                        s.execute(
                            sa.select(Face.det_score, FaceEmbedding.vector)
                            .join(Face, Face.id == FaceEmbedding.face_id)
                            .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(part), self.usable())
                            .order_by(Face.det_score.desc())
                            .limit(int(others))
                        )
                    )
                rows = sorted(rows, key=lambda r: -float(r[0] or 0.0))[: int(others)]
                if len(rows) >= min_confirmed:
                    rivals[pid] = plan_hints.centroid(plan_hints.unit(np.array([r[1] for r in rows], dtype=np.float64)))
        ids = list(emb)
        A = np.array([emb[f] for f in ids])
        d = 1.0 - A @ centre
        margin: np.ndarray | None = None
        closer: list[int | None] = [None] * len(ids)
        if rivals:
            pids = list(rivals)
            dr = 1.0 - A @ np.array([rivals[p] for p in pids]).T
            j = dr.argmin(1)
            margin = d - dr[np.arange(len(ids)), j]
            closer = [pids[k] if margin[i] > 0 else None for i, k in enumerate(j)]
        keep = (d >= float(min_distance)) if margin is None else ((d >= float(min_distance)) | (margin > 0))
        out["doubtful"] = int(keep.sum())
        rank = (-d,) if margin is None else (-d, ~(margin > 0))
        order = [int(i) for i in np.lexsort(rank) if keep[i]][: max(1, min(int(limit), REVIEW_MAX))]
        with self.session() as s:
            faces = {}
            for part in _chunks([ids[i] for i in order]):
                faces.update({f.id: f for f in s.scalars(sa.select(Face).where(Face.id.in_(part)))})
        out["items"] = [
            dict(
                face_row(faces[ids[i]], state[ids[i]]),
                distance=round(float(d[i]), 6),
                margin=None if margin is None else round(float(margin[i]), 6),
                closer_to=closer[i],
            )
            for i in order
            if ids[i] in faces  # a picture deleted since the first read
        ]
        return out

    # ---- decisions -------------------------------------------------------------------------------------------------------------------------
    def assign(self, face_ids, identity_id, app, status="confirmed", source="human", confidence=None, note=None):
        if status not in STATUSES:
            raise ValueError(f"status is one of {', '.join(STATUSES)}, not {status!r}")
        if identity_id is None and status != "rejected":
            raise ValueError("only a rejection may name no person (the face is not a face)")
        face_ids = sorted({int(f) for f in face_ids})
        if not face_ids:
            raise ValueError("no faces given")
        now = self.clock()
        with self._assign_lock, self.session() as s:
            root = None
            if identity_id is not None:
                root = self._root(s, identity_id)
                if s.get(Identity, root) is None:
                    raise NotFound(f"no such person: {identity_id}")
            found = set(s.scalars(sa.select(Face.id).where(Face.id.in_(face_ids))))
            missing = [f for f in face_ids if f not in found]
            if missing:
                raise NotFound(f"no such face: {missing[0]}")
            b = FaceBatch(kind="assign", app=str(app)[:64], at=now, note=(str(note)[:500] if note else None))
            s.add(b)
            s.flush()
            for f in face_ids:
                s.add(
                    FaceAssignment(
                        face_id=f,
                        status=status,
                        app=b.app,
                        at=now,
                        identity_id=root,
                        source=str(source)[:16],
                        batch_id=b.id,
                        confidence=confidence,
                    )
                )
            s.commit()
            return b.id

    def undo(self, batch_id):
        with self.session() as s:
            b = s.get(FaceBatch, int(batch_id))
            if b is None:
                raise NotFound(f"no such batch: {batch_id}")
            if b.kind not in ("assign", "hint"):
                raise ValueError(f"batch {batch_id} is a {b.kind}: undo a merge with unmerge")
            if b.undone_at is None:
                b.undone_at = self.clock()
                s.commit()
            return dict(id=b.id, undone_at=b.undone_at)

    def merge(self, identity_id, into, app):
        """Merge one person into another: a person's decision (the service only suggests). Their faces are read through `into` from now on."""
        with self._assign_lock, self.session() as s:
            a, b = self._root(s, identity_id), self._root(s, into)
            if s.get(Identity, a) is None or s.get(Identity, b) is None:
                raise NotFound(f"no such person: {identity_id if s.get(Identity, a) is None else into}")
            if a == b:
                raise ValueError("they are already the same person")
            row = s.get(Identity, a)
            row.merged_into, row.updated_at = b, self.clock()
            s.add(FaceBatch(kind="merge", app=str(app)[:64], at=self.clock(), note=f"{a} into {b}"))
            s.commit()
            return self._identity_dict(s, s.get(Identity, b), app)

    def unmerge(self, identity_id):
        with self.session() as s:
            row = s.get(Identity, int(identity_id))
            if row is None:
                raise NotFound(f"no such person: {identity_id}")
            row.merged_into, row.updated_at = None, self.clock()
            s.commit()
            return self._identity_dict(s, row)

    def not_same(self, a, b):
        a, b = sorted((int(a), int(b)))
        if a == b:
            raise ValueError("a person is the same as themself")
        with self.session() as s:
            for i in (a, b):
                if s.get(Identity, i) is None:
                    raise NotFound(f"no such person: {i}")
            if s.get(IdentityNotSame, (a, b)) is None:
                s.add(IdentityNotSame(a=a, b=b, at=self.clock()))
                s.commit()
        return dict(a=a, b=b)

    def merge_suggestions(self, model, limit=50, max_distance=SUGGEST_MAX_DISTANCE):
        """Pairs of people whose confirmed faces sit close: the distance between their centroids (of up to EXEMPLARS best faces each), closest
        first, leaving out pairs a person said are different. For a person to confirm; nothing is merged here. A person with no confirmed face
        yet (one `propose` made from an app's hints) is compared by their suggested faces (`basis_a`/`basis_b` say which)."""
        with self.session() as s:
            by_person, suggested = defaultdict(list), defaultdict(list)
            for a in self._current(s).values():
                if a.status == "confirmed" and a.identity_id is not None:
                    by_person[a.identity_id].append(a.face_id)
                elif a.status == "suggested" and a.identity_id is not None:
                    suggested[a.identity_id].append(a.face_id)
            basis = dict.fromkeys(by_person, "confirmed")
            for (
                pid,
                fids,
            ) in suggested.items():  # a person proposed from hints has only suggested faces until someone confirms one
                if pid not in by_person:
                    by_person[pid], basis[pid] = fids, "suggested"
            cent = {}
            for pid, fids in by_person.items():
                rows = s.execute(
                    sa.select(FaceEmbedding.vector)
                    .join(Face, Face.id == FaceEmbedding.face_id)
                    .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(fids), self.usable())
                    .order_by(Face.det_score.desc())
                    .limit(EXEMPLARS)
                ).all()
                if rows:
                    E = np.array([r[0] for r in rows], dtype=np.float64)
                    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
                    c = E.mean(0)
                    cent[pid] = c / max(np.linalg.norm(c), 1e-9)
            apart = {(r.a, r.b) for r in s.scalars(sa.select(IdentityNotSame))}
            apps = defaultdict(set)
            for m in s.scalars(sa.select(IdentityAppMetadata)):
                apps[m.identity_id].add(m.app)
        ids = sorted(cent)
        if len(ids) < 2:
            return []
        C = np.array([cent[i] for i in ids])
        D = 1.0 - C @ C.T
        out = []
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                if (a, b) in apart or D[x, y] > max_distance:
                    continue
                out.append(
                    dict(
                        a=a,
                        b=b,
                        distance=round(float(D[x, y]), 6),
                        apps_a=sorted(apps[a]),
                        apps_b=sorted(apps[b]),
                        basis_a=basis[a],
                        basis_b=basis[b],
                    )
                )
        out.sort(key=lambda p: p["distance"])
        return out[: max(1, min(int(limit), 500))]

    # ---- hints: an app's possible labels, and proposing from them --------------------------------------------------------------------------
    def add_hints(self, app, hints, note=None):
        """Store an app's possible labels in one batch (undone as one). Each hint: {image_id, app_ref, face_id?, name?, status?}; `face_id`
        must be a face of that picture. A hint the app already has (same picture, face, app_ref and status, batch not undone) is skipped.
        Returns {batch, added, skipped}."""
        app = str(app or "")[:64]
        if not app:
            raise ValueError("hints need an app")
        rows = []
        for h in hints:
            ref = str(h.get("app_ref") or "").strip()[:256]
            if not ref or h.get("image_id") is None:
                raise ValueError("a hint needs image_id and app_ref")
            status = h.get("status") or "possible"
            if status not in HINT_STATUSES:
                raise ValueError(f"a hint's status is one of {', '.join(HINT_STATUSES)}, not {status!r}")
            face_id = None if h.get("face_id") is None else int(h["face_id"])
            name = (str(h["name"]).strip()[:300] or None) if h.get("name") else None
            rows.append((int(h["image_id"]), face_id, ref, name, status))
        if not rows:
            raise ValueError("no hints given")
        now = self.clock()
        with self.session() as s:
            images = {r[0] for r in rows}
            found = set()
            for part in _chunks(sorted(images)):
                found |= set(s.scalars(sa.select(FaceImage.id).where(FaceImage.id.in_(part))))
            missing = sorted(images - found)
            if missing:
                raise NotFound(f"no such picture: {missing[0]}")
            want = sorted({r[1] for r in rows if r[1] is not None})
            face_img = {}
            for part in _chunks(want):
                face_img.update(s.execute(sa.select(Face.id, Face.image_id).where(Face.id.in_(part))).all())
            for img, f, *_ in rows:
                if f is not None and face_img.get(f) != img:
                    raise ValueError(f"face {f} is not in picture {img}")
            have = {(h.image_id, h.face_id, h.app_ref, h.status) for h in self._live_hints(s, app, images)}
            b = FaceBatch(kind="hint", app=app, at=now, note=(str(note)[:500] if note else None))
            s.add(b)
            s.flush()
            added = 0
            for img, f, ref, name, status in rows:
                if (img, f, ref, status) in have:
                    continue
                have.add((img, f, ref, status))
                s.add(
                    FaceHint(
                        app=app, image_id=img, app_ref=ref, at=now, face_id=f, name=name, status=status, batch_id=b.id
                    )
                )
                added += 1
            s.commit()
            return dict(batch=b.id, added=added, skipped=len(rows) - added)

    def _live_hints(self, s, app, images=None):
        live = sa.or_(
            FaceHint.batch_id.is_(None),
            FaceHint.batch_id.in_(sa.select(FaceBatch.id).where(FaceBatch.undone_at.is_(None))),
        )
        q = sa.select(FaceHint).where(FaceHint.app == app, live).order_by(FaceHint.id)
        if images is None:
            return list(s.scalars(q))
        out = []
        for part in _chunks(sorted(images)):
            out += list(s.scalars(q.where(FaceHint.image_id.in_(part))))
        return out

    def hints(self, app, image_id=None, app_ref=None, limit=500):
        """An app's hints (batches not undone), oldest first, optionally for one picture or one of its people."""
        with self.session() as s:
            rows = self._live_hints(s, str(app), None if image_id is None else [int(image_id)])
            if app_ref is not None:
                rows = [h for h in rows if h.app_ref == str(app_ref)]
            return [
                dict(
                    id=h.id,
                    app=h.app,
                    image_id=h.image_id,
                    face_id=h.face_id,
                    app_ref=h.app_ref,
                    name=h.name,
                    status=h.status,
                    batch=h.batch_id,
                    at=h.at,
                )
                for h in rows[: max(1, min(int(limit), 5000))]
            ]

    def _faces_with_embeddings(self, s, model, images):
        out = defaultdict(list)
        for part in _chunks(sorted(images)):
            for fid, img, score, vec in s.execute(
                sa.select(Face.id, Face.image_id, Face.det_score, FaceEmbedding.vector)
                .join(FaceEmbedding, FaceEmbedding.face_id == Face.id)
                .where(FaceEmbedding.model == model, Face.image_id.in_(part), self.usable())
                .order_by(Face.id)
            ):
                out[img].append((fid, plan_hints.unit(np.array(vec, dtype=np.float64)), float(score)))
        return dict(out)

    def propose(
        self,
        app,
        model,
        *,
        dry_run=True,
        groups=False,
        tags=None,
        include=(),
        limit=None,
        exclude_faces=None,
        max_per_person=None,
        person_budgets=None,
        batch_id=None,
        **params,
    ):
        """Turn an app's hints into suggested faces (faces/propose.py says how). `dry_run` (the default) only counts. Otherwise each person
        who qualifies gets the global person their app_ref points at (identity_app_metadata), or a new one named from the hint, and their
        suggestions are written as one batch (`suggested`, source `hint`, confidence 1 - distance), undone as one. `groups` also weighs the
        unnamed groups of FaceStore.cluster (tags, include, limit: its scope). Returns {people: [...], qualifying, suggested, batch}."""
        p = plan_hints.Params(**{k: v for k, v in params.items() if v is not None})
        app = str(app)
        group_list = []
        if groups:
            found = self.cluster(
                model,
                tags=tags,
                include=include,
                min_size=p.group_min,
                min_score=p.min_score or None,
                limit=MAX_CLUSTER if limit is None else limit,
            )
            group_list = [list(cast(list[int], g["faces"])) for g in found]
        with self.session() as s:
            rows = self._live_hints(s, app)
            images = {h.image_id for h in rows}
            if images:
                in_scope: set[int] = set()
                for part in _chunks(sorted(images)):
                    in_scope.update(
                        s.scalars(
                            sa.select(FaceImage.id).where(
                                FaceImage.id.in_(part), self._scope(s, tags, include, named_too=False)
                            )
                        )
                    )
                rows = [h for h in rows if h.image_id in in_scope]
                images = in_scope
            if group_list:
                members = sorted({f for g in group_list for f in g})
                for part in _chunks(members):
                    images |= set(s.scalars(sa.select(Face.image_id).where(Face.id.in_(part))))
            faces = self._faces_with_embeddings(s, model, images)
            state = self._current(s)
            mapped = {}
            for m in s.scalars(sa.select(IdentityAppMetadata).where(IdentityAppMetadata.app == app)):
                if m.app_ref:
                    mapped[m.app_ref] = self._root(s, m.identity_id)
            by_person = defaultdict(list)
            for a in state.values():
                if a.status == "confirmed" and a.identity_id is not None:
                    by_person[a.identity_id].append(a.face_id)
            confirmed = {}
            for ref, pid in mapped.items():
                fids = by_person.get(pid)
                if fids:
                    confirmed[ref] = [
                        plan_hints.unit(np.array(v, dtype=np.float64))
                        for (v,) in s.execute(
                            sa.select(FaceEmbedding.vector)
                            .join(Face, Face.id == FaceEmbedding.face_id)
                            .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(fids))
                            .order_by(Face.det_score.desc())
                            .limit(200)
                        )
                    ]
        hints = [plan_hints.Hint(h.image_id, h.app_ref, h.face_id, h.name, h.status) for h in rows]
        decided_for_plan = set(state) | (set(exclude_faces) if exclude_faces else set())
        people = plan_hints.plan(hints, faces, decided_for_plan, confirmed, group_list, p)
        if max_per_person is not None or person_budgets is not None:
            remaining_by_pid: dict[int, int] = dict(person_budgets or {})
            for ref, who in people.items():
                pid = mapped.get(ref)
                cap = remaining_by_pid.get(pid, max_per_person) if pid is not None else max_per_person
                if cap is not None:
                    allowed = max(0, cap)
                    if len(who.suggestions) > allowed:
                        who.suggestions.sort(key=lambda x: x[1])
                        del who.suggestions[allowed:]
                    if pid is not None:
                        remaining_by_pid[pid] = max(0, allowed - len(who.suggestions))
        planned_fids = sorted({f for who in people.values() for f, _d, _h in who.suggestions})
        planned_by_identity: dict[int, list[int]] = defaultdict(list)
        out = []
        for ref, who in people.items():
            row = who.summary()
            pid = mapped.get(ref)
            row["identity_id"] = pid
            if pid is not None and who.suggestions:
                planned_by_identity[pid].extend(int(f) for f, _d, _h in who.suggestions)
            out.append(row)
        result = dict(
            app=app,
            model=model,
            dry_run=bool(dry_run),
            params=dataclasses.asdict(p),
            hinted_pictures=len({h.image_id for h in rows}),
            people=out,
            qualifying=sum(1 for w in people.values() if w.qualifies),
            suggested=sum(len(w.suggestions) for w in people.values()),
            groups=len(group_list),
            batch=None,
            created=0,
            planned_face_ids=planned_fids,
            planned_by_identity=dict(planned_by_identity),
        )
        if dry_run or not result["suggested"]:
            return result
        now = self.clock()
        with self._assign_lock, self.session() as s:
            if batch_id is None:
                b = FaceBatch(kind="assign", app=app[:64], at=now, note=f"propose from {app} hints")
                s.add(b)
                s.flush()
                use_batch_id = b.id
            else:
                use_batch_id = int(batch_id)
            for row, who in zip(out, people.values(), strict=True):
                if not who.suggestions:
                    continue
                pid = row["identity_id"]
                if pid is None:
                    ident = Identity(created_at=now, updated_at=now, name=who.name or who.app_ref, fields={})
                    s.add(ident)
                    s.flush()
                    self._set_app(s, ident.id, app, {}, who.app_ref)
                    pid = row["identity_id"] = ident.id
                    result["created"] += 1
                for f, d, _how in who.suggestions:
                    s.add(
                        FaceAssignment(
                            face_id=f,
                            status="suggested",
                            app=app[:64],
                            at=now,
                            identity_id=pid,
                            source="hint",
                            batch_id=use_batch_id,
                            confidence=round(max(0.0, 1.0 - d), 6),
                        )
                    )
            s.commit()
            result["batch"] = use_batch_id
        return result

    def refresh_suggestions(
        self,
        model,
        *,
        identity_id=None,
        app="strata-models",
        dry_run=False,
        include_hints=True,
        max_distance=0.45,
        margin=0.05,
        min_confirmed=1,
        max_per_person=2000,
        tags=None,
        include=(),
    ):
        """Unified batch suggestion generator: runs hint-based `propose` (when `include_hints` and `identity_id is None`)
        and confirmed-face embedding matching across undecided usable faces in scope.

        Uses per-age-band centroids (plus overall dense centroid) per confirmed person, enforces a cross-person `margin`
        against all other confirmed identities (protecting siblings/relatives) and a rejection margin against faces
        already rejected for that person, and keeps at most one face per person per image. Writes normal `suggested`
        rows in a `FaceBatch` so `review()` and `/faces` counts work identically for everyone."""
        app_str = str(app or "strata-models")[:64]
        max_distance = float(max_distance)
        margin = float(margin)
        min_confirmed = max(1, int(min_confirmed))
        max_per_person = max(1, int(max_per_person))

        hint_suggested = 0
        batches: list[int] = []
        hint_apps: list[str] = []
        planned_hint_fids: set[int] = set()
        planned_hint_by_id: dict[int, list[int]] = defaultdict(list)
        hint_used_by_id: dict[int, int] = defaultdict(int)
        if include_hints and identity_id is None:
            with self.session() as s:
                hint_apps = list(s.scalars(sa.select(FaceHint.app).distinct()))
            for h_app in hint_apps:
                r = self.propose(
                    h_app,
                    model,
                    dry_run=True,
                    tags=tags,
                    include=include,
                    exclude_faces=planned_hint_fids,
                    max_distance=max_distance,
                    margin=margin,
                    max_per_person=max_per_person,
                    person_budgets={pid_k: max(0, max_per_person - n) for pid_k, n in hint_used_by_id.items()},
                )
                hint_suggested += int(r.get("suggested") or 0)
                raw_by_id = r.get("planned_by_identity")
                if isinstance(raw_by_id, dict):
                    for pid_k, fids_v in raw_by_id.items():
                        if isinstance(fids_v, list):
                            hint_used_by_id[int(pid_k)] += len(fids_v)
                            planned_hint_by_id[int(pid_k)].extend(int(f) for f in fids_v)
                raw_planned = r.get("planned_face_ids")
                if isinstance(raw_planned, list):
                    planned_hint_fids.update(int(f) for f in raw_planned)

        with self.session() as s:
            target_root = None
            if identity_id is not None:
                target_root = self._root(s, identity_id)
                if s.get(Identity, target_root) is None:
                    raise NotFound(f"no such person: {identity_id}")
            state = self._current(s)
            conf_by_id: dict[int, list[int]] = defaultdict(list)
            rej_by_id: dict[int, list[int]] = defaultdict(list)
            existing_fids_by_id: dict[int, list[int]] = defaultdict(list)
            for fid, a in state.items():
                if a.identity_id is None:
                    continue
                if a.status == "confirmed":
                    conf_by_id[a.identity_id].append(fid)
                    existing_fids_by_id[a.identity_id].append(fid)
                elif a.status == "suggested":
                    existing_fids_by_id[a.identity_id].append(fid)
                elif a.status == "rejected":
                    rej_by_id[a.identity_id].append(fid)
            for pid_k, fids_v in planned_hint_by_id.items():
                existing_fids_by_id[pid_k].extend(fids_v)

            qual_pids = [pid for pid, fids in conf_by_id.items() if len(fids) >= min_confirmed]
            dob_by_id: dict[int, str | None] = {}
            for part in _chunks(qual_pids):
                for ident in s.scalars(sa.select(Identity).where(Identity.id.in_(part))):
                    raw_dob = (ident.fields or {}).get("birth_date")
                    dob_by_id[ident.id] = raw_dob if isinstance(raw_dob, str) and raw_dob.strip() else None

            centroids: dict[int, list[np.ndarray]] = {}
            exemplar_include = tuple({*include, *(tags or ())})
            exemplar_scope = self._scope(s, None, exemplar_include, named_too=True)
            for pid in qual_pids:
                rows = list(
                    s.execute(
                        sa.select(FaceEmbedding.vector, FaceImage.taken_at)
                        .join(Face, Face.id == FaceEmbedding.face_id)
                        .join(FaceImage, FaceImage.id == Face.image_id)
                        .where(
                            FaceEmbedding.model == model,
                            FaceEmbedding.face_id.in_(conf_by_id[pid]),
                            exemplar_scope,
                            self.usable(),
                        )
                        .order_by(Face.det_score.desc())
                        .limit(EXEMPLARS * 10)
                    )
                )
                if len(rows) < min_confirmed:
                    continue
                vecs = [plan_hints.unit(np.array(v, dtype=np.float64)) for v, _ in rows]
                c_list = [plan_hints.centroid(np.array(vecs))]
                dob = dob_by_id.get(pid)
                if dob:
                    by_band: dict[str, list[np.ndarray]] = defaultdict(list)
                    for vec, taken_at in zip(vecs, (t for _, t in rows), strict=True):
                        band = age_band(age_at(dob, taken_at))
                        if band:
                            by_band[band].append(vec)
                    for b_vecs in by_band.values():
                        if len(b_vecs) >= 3:
                            c_list.append(plan_hints.centroid(np.array(b_vecs)))
                centroids[pid] = c_list

            def _write_hints(shared_batch_id: int | None, vetoed: set[int]) -> tuple[int, int | None]:
                if dry_run or not hint_apps or hint_suggested <= 0:
                    return hint_suggested, shared_batch_id
                written = 0
                used_by_id: dict[int, int] = defaultdict(int)
                excl = set(vetoed)
                bid = shared_batch_id
                for h_app in hint_apps:
                    r_live = self.propose(
                        h_app,
                        model,
                        dry_run=False,
                        tags=tags,
                        include=include,
                        exclude_faces=excl,
                        max_distance=max_distance,
                        margin=margin,
                        max_per_person=max_per_person,
                        person_budgets={pid_k: max(0, max_per_person - n) for pid_k, n in used_by_id.items()},
                        batch_id=bid,
                    )
                    written += int(r_live.get("suggested") or 0)
                    if r_live.get("batch") is not None and bid is None:
                        bid = int(r_live["batch"])
                    raw_by_id_live = r_live.get("planned_by_identity")
                    if isinstance(raw_by_id_live, dict):
                        for pid_k, fids_v in raw_by_id_live.items():
                            if isinstance(fids_v, list):
                                used_by_id[int(pid_k)] += len(fids_v)
                    raw_pl = r_live.get("planned_face_ids")
                    if isinstance(raw_pl, list):
                        excl.update(int(f) for f in raw_pl)
                return written, bid

            target_set = {target_root} if target_root is not None else set(centroids)
            if not centroids or (target_root is not None and target_root not in centroids):
                written_hints, bid = _write_hints(None, set())
                out_batches = [bid] if bid is not None else []
                return dict(
                    model=model,
                    dry_run=bool(dry_run),
                    identity_id=target_root,
                    hint_suggested=written_hints,
                    embed_suggested=0,
                    suggested=written_hints,
                    by_person=[],
                    batch=bid,
                    batches=out_batches,
                )

            # Validate planned hints for existing identities against the same cross-person, rejection, and occupancy checks.
            vetoed_hint_fids: set[int] = set()
            rej_scope = self._scope(s, None, tuple({*include, *(tags or ())}), named_too=False)
            if planned_hint_by_id:
                hint_fid_list = sorted({fid for fids in planned_hint_by_id.values() for fid in fids})
                hint_vec_by_fid: dict[int, tuple[int, np.ndarray]] = {}
                for part in _chunks(hint_fid_list):
                    for fid, img_id, vec in s.execute(
                        sa.select(FaceEmbedding.face_id, Face.image_id, FaceEmbedding.vector)
                        .join(Face, Face.id == FaceEmbedding.face_id)
                        .where(FaceEmbedding.model == model, FaceEmbedding.face_id.in_(part))
                    ):
                        u = np.asarray(vec, dtype=np.float32)
                        u /= max(float(np.linalg.norm(u)), 1e-9)
                        hint_vec_by_fid[int(fid)] = (int(img_id), u)
                for pid_h, fids_h in list(planned_hint_by_id.items()):
                    if pid_h not in centroids:
                        continue
                    occ_imgs: set[int] = set()
                    persisted_fids = [f for f in existing_fids_by_id.get(pid_h, []) if f not in planned_hint_fids]
                    for part in _chunks(persisted_fids):
                        occ_imgs.update(s.scalars(sa.select(Face.image_id).where(Face.id.in_(part))))
                    rej_mat_h = None
                    rej_fids_h = rej_by_id.get(pid_h)
                    if rej_fids_h:
                        rv_h = []
                        for part in _chunks(rej_fids_h):
                            for (rv,) in s.execute(
                                sa.select(FaceEmbedding.vector)
                                .join(Face, Face.id == FaceEmbedding.face_id)
                                .join(FaceImage, FaceImage.id == Face.image_id)
                                .where(
                                    FaceEmbedding.model == model,
                                    FaceEmbedding.face_id.in_(part),
                                    rej_scope,
                                    self.usable(),
                                )
                            ):
                                rv_h.append(rv)
                        if rv_h:
                            R_h = np.asarray(rv_h, dtype=np.float32)
                            R_h /= np.maximum(np.linalg.norm(R_h, axis=1, keepdims=True), 1e-9)
                            rej_mat_h = R_h
                    kept_h: list[int] = []
                    for fid in fids_h:
                        info = hint_vec_by_fid.get(fid)
                        if info is None:
                            kept_h.append(fid)
                            continue
                        img_id, u = info
                        d_self = min(float(1.0 - np.dot(u, c)) for c in centroids[pid_h])
                        d_other = min(
                            (
                                float(1.0 - np.dot(u, c))
                                for other_pid, c_list in centroids.items()
                                if other_pid != pid_h
                                for c in c_list
                            ),
                            default=2.0,
                        )
                        if (
                            img_id in occ_imgs
                            or d_other - d_self < margin
                            or (rej_mat_h is not None and float((1.0 - rej_mat_h @ u).min()) < d_self)
                        ):
                            vetoed_hint_fids.add(fid)
                            planned_hint_fids.discard(fid)
                            hint_used_by_id[pid_h] = max(0, hint_used_by_id[pid_h] - 1)
                            hint_suggested = max(0, hint_suggested - 1)
                            continue
                        occ_imgs.add(img_id)
                        kept_h.append(fid)
                    planned_hint_by_id[pid_h] = kept_h
                    existing_fids_by_id[pid_h] = persisted_fids + kept_h

            cand_rows = list(
                s.execute(
                    sa.select(FaceEmbedding.face_id, Face.image_id, FaceEmbedding.vector)
                    .join(Face, Face.id == FaceEmbedding.face_id)
                    .join(FaceImage, FaceImage.id == Face.image_id)
                    .where(
                        FaceEmbedding.model == model,
                        self._scope(s, tags, include, named_too=False),
                        self.usable(),
                    )
                )
            )
            decided_ids = set(state) | planned_hint_fids
            cands = [(fid, img_id, vec) for fid, img_id, vec in cand_rows if fid not in decided_ids]

            pids = sorted(centroids)
            col_slices: list[tuple[int, int]] = []
            c_vecs: list[np.ndarray] = []
            for pid in pids:
                start_col = len(c_vecs)
                c_vecs.extend(centroids[pid])
                col_slices.append((start_col, len(c_vecs)))
            C_all = np.asarray(c_vecs, dtype=np.float32)

            raw_hits: dict[int, list[tuple[int, int, float, np.ndarray]]] = defaultdict(list)
            chunk_size = 10_000
            for i0 in range(0, len(cands), chunk_size):
                chunk = cands[i0 : i0 + chunk_size]
                U = np.asarray([v for _, _, v in chunk], dtype=np.float32)
                U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
                D_all = 1.0 - U @ C_all.T
                P_d = np.empty((len(chunk), len(pids)), dtype=np.float32)
                for j, (c0, c1) in enumerate(col_slices):
                    P_d[:, j] = D_all[:, c0:c1].min(axis=1)
                best_j = np.argmin(P_d, axis=1)
                best_d = P_d[np.arange(len(chunk)), best_j]
                if len(pids) > 1:
                    P_masked = P_d.copy()
                    P_masked[np.arange(len(chunk)), best_j] = np.inf
                    second_d = P_masked.min(axis=1)
                else:
                    second_d = np.full(len(chunk), 2.0, dtype=np.float32)
                for row_i, (fid, img_id, _) in enumerate(chunk):
                    pid = pids[int(best_j[row_i])]
                    d = float(best_d[row_i])
                    if pid not in target_set or d > max_distance:
                        continue
                    if float(second_d[row_i]) - d < margin:
                        continue
                    raw_hits[pid].append((fid, img_id, d, U[row_i]))

            rej_scope = self._scope(s, None, tuple({*include, *(tags or ())}), named_too=False)
            chosen: dict[int, list[tuple[int, int, float]]] = {}
            for pid, rows in raw_hits.items():
                rej_fids = rej_by_id.get(pid)
                rej_mat = None
                if rej_fids:
                    r_vecs = []
                    for part in _chunks(rej_fids):
                        for (rv,) in s.execute(
                            sa.select(FaceEmbedding.vector)
                            .join(Face, Face.id == FaceEmbedding.face_id)
                            .join(FaceImage, FaceImage.id == Face.image_id)
                            .where(
                                FaceEmbedding.model == model,
                                FaceEmbedding.face_id.in_(part),
                                rej_scope,
                                self.usable(),
                            )
                        ):
                            r_vecs.append(rv)
                    if r_vecs:
                        R = np.asarray(r_vecs, dtype=np.float32)
                        R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)
                        rej_mat = R
                rows.sort(key=lambda x: x[2])
                seen_imgs: set[int] = set()
                for part in _chunks(existing_fids_by_id.get(pid, [])):
                    seen_imgs.update(s.scalars(sa.select(Face.image_id).where(Face.id.in_(part))))
                budget = max(0, max_per_person - hint_used_by_id.get(pid, 0))
                if budget == 0:
                    continue
                kept: list[tuple[int, int, float]] = []
                for fid, img_id, d, u_vec in rows:
                    if img_id in seen_imgs:
                        continue
                    if rej_mat is not None and float((1.0 - rej_mat @ u_vec).min()) < d:
                        continue
                    seen_imgs.add(img_id)
                    kept.append((fid, img_id, d))
                    if len(kept) >= budget:
                        break
                if kept:
                    chosen[pid] = kept

            total_embed = sum(len(v) for v in chosen.values())
            batch_id: int | None = None
            if not dry_run and hint_suggested > 0:
                hint_suggested, batch_id = _write_hints(None, vetoed_hint_fids)
                if batch_id is not None:
                    batches.append(batch_id)
            final_chosen: dict[int, list[tuple[int, int, float]]] = chosen
            if not dry_run and total_embed > 0:
                all_fids = [fid for kept in chosen.values() for fid, _, _ in kept]
                all_imgs = sorted({img_id for kept in chosen.values() for _, img_id, _ in kept})
                with self._assign_lock, self.session() as ws:
                    # Revalidate both undecided face state and per-person image occupancy under the assignment lock.
                    img_faces: list[tuple[int, int]] = []
                    for part in _chunks(all_imgs):
                        img_faces.extend(ws.execute(sa.select(Face.id, Face.image_id).where(Face.image_id.in_(part))))
                    all_check_fids = list({*all_fids, *(fid for fid, _ in img_faces)})
                    fresh: dict[int, FaceAssignment] = {}
                    for part in _chunks(all_check_fids):
                        fresh.update(self._current(ws, part))
                    img_of_fid = dict(img_faces)
                    occupied_by_pid: dict[int, set[int]] = defaultdict(set)
                    for fid, a in fresh.items():
                        if a.identity_id is not None and a.status in ("confirmed", "suggested"):
                            im_id = img_of_fid.get(fid)
                            if im_id is not None:
                                occupied_by_pid[a.identity_id].add(im_id)
                    final_chosen: dict[int, list[tuple[int, int, float]]] = {}
                    for pid, kept in chosen.items():
                        root_pid = self._root(ws, pid)
                        occ = occupied_by_pid[root_pid]
                        still_open = final_chosen.setdefault(root_pid, [])
                        for fid, img_id, d in kept:
                            if fid in fresh or img_id in occ:
                                continue
                            occ.add(img_id)
                            still_open.append((fid, img_id, d))
                        if not still_open:
                            final_chosen.pop(root_pid, None)
                    total_embed = sum(len(v) for v in final_chosen.values())
                    if total_embed > 0:
                        now = self.clock()
                        if batch_id is None:
                            note = (
                                f"suggest for person {target_root}"
                                if target_root is not None
                                else "suggest from confirmed faces"
                            )
                            b = FaceBatch(kind="assign", app=app_str, at=now, note=note)
                            ws.add(b)
                            ws.flush()
                            batch_id = b.id
                            batches.append(b.id)
                        for pid, kept in final_chosen.items():
                            for fid, _img_id, d in kept:
                                ws.add(
                                    FaceAssignment(
                                        face_id=fid,
                                        status="suggested",
                                        app=app_str,
                                        at=now,
                                        identity_id=pid,
                                        source="embed",
                                        batch_id=batch_id,
                                        confidence=round(max(0.0, 1.0 - d), 6),
                                    )
                                )
                        ws.commit()

            return dict(
                model=model,
                dry_run=bool(dry_run),
                identity_id=target_root,
                hint_suggested=hint_suggested,
                embed_suggested=total_embed,
                suggested=hint_suggested + total_embed,
                by_person=[{"identity_id": pid, "suggested": len(kept)} for pid, kept in sorted(final_chosen.items())],
                batch=batch_id,
                batches=batches,
            )


def _chunks(ids, n=CHUNK):
    for i in range(0, len(ids), n):
        yield ids[i : i + n]


def group_apart(E, apart, threshold):
    """Rows of `E` (unit vectors) grouped by average linkage on cosine distance, cut at `threshold`, with no group holding both rows of a
    pair in `apart`. The whole set is grouped as `cluster` does (scipy); a group that holds such a pair (rare: two people who look alike
    seen together) is grouped again on its own, merging the nearest two parts that may be one person until none is within the threshold,
    so its tracks still join whoever they are nearest. Groups as lists of row numbers, each sorted, in order of their first row."""
    n = len(E)
    if n == 1:
        return [[0]]
    from scipy.cluster.hierarchy import fcluster, linkage

    D = np.clip(1.0 - E @ E.T, 0.0, 2.0)
    labels = fcluster(linkage(D[np.triu_indices(n, 1)], "average"), threshold, "distance")
    groups = defaultdict(list)
    for row, c in enumerate(labels):
        groups[int(c)].append(row)
    partner = defaultdict(set)
    for a, b in apart:
        if a != b:
            partner[a].add(b)
            partner[b].add(a)
    out = []
    for rows in groups.values():
        inside = set(rows)
        if any(partner[r] & inside for r in rows):
            out += _apart(D[np.ix_(rows, rows)], rows, partner, threshold)
        else:
            out.append(sorted(rows))
    return sorted(out, key=lambda g: g[0])


def _apart(D, rows, partner, threshold):
    """Average linkage with cannot-link pairs, step by step (Lance-Williams), on one group's rows: small, so n^3 is nothing."""
    parts = [[r] for r in rows]
    d = D.astype(np.float64).copy()
    np.fill_diagonal(d, np.inf)
    where = {r: i for i, r in enumerate(rows)}
    no = np.zeros(d.shape, dtype=bool)
    for r in rows:
        for p in partner[r]:
            if p in where:
                no[where[r], where[p]] = True
    alive = np.ones(len(rows), dtype=bool)
    while True:
        m = np.where(no | ~alive[:, None] | ~alive[None, :], np.inf, d)
        i, j = divmod(int(np.argmin(m)), len(rows))
        if not m[i, j] <= threshold:
            break
        ni, nj = len(parts[i]), len(parts[j])
        d[i, :] = d[:, i] = (ni * d[i, :] + nj * d[j, :]) / (ni + nj)
        d[i, i] = np.inf
        no[i, :] |= no[j, :]
        no[:, i] = no[i, :]
        parts[i] += parts[j]
        parts[j] = []
        alive[j] = False
    return [sorted(p) for p in parts if p]
