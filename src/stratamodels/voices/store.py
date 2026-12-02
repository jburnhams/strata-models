"""The shared voice store: one database of voice clips, speaker embeddings and speaker identities for every app
(tables in db/models.py, the voice section), linked directly to the shared `identities` table used by `faces/`.

Every call opens its own SQLAlchemy Session, matching `FaceStore` and `Store`, so FastAPI worker threads never share
a session. Times are epoch seconds.
"""

from __future__ import annotations

import dataclasses
import time
from collections import defaultdict
from typing import Any

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session
from strata_python.db.vectors import nearest

from stratamodels.db.models import (
    Identity,
    VoiceAssignment,
    VoiceBatch,
    VoiceClip,
    VoiceEmbedding,
)

STATUSES = ("confirmed", "rejected", "suggested")
EMBEDDING_DIM = 192


@dataclasses.dataclass(frozen=True)
class VoiceState:
    """A voice clip's current state: its newest non-undone decision, with merged identities resolved."""

    voice_clip_id: int
    status: str
    identity_id: int | None
    app: str
    source: str
    confidence: float | None
    at: float


class NotFound(KeyError):
    """No such voice clip, identity or batch."""


def _normalise(vec: list[float] | np.ndarray) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != EMBEDDING_DIM:
        raise ValueError(f"voice embedding must have {EMBEDDING_DIM} dimensions, got {arr.size}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("voice embedding must have non-zero norm")
    return (arr / norm).tolist()


def _clip_row(clip: VoiceClip, state: VoiceState | None = None, model: str | None = None) -> dict[str, Any]:
    return {
        "id": clip.id,
        "app": clip.app,
        "ref": clip.ref,
        "path": clip.path,
        "clip_start": clip.clip_start,
        "clip_end": clip.clip_end,
        "duration_s": clip.duration_s,
        "taken_at": clip.taken_at,
        "source_kind": clip.source_kind,
        "metadata": dict(clip.metadata_json or {}),
        "identity_id": None if state is None else state.identity_id,
        "status": None if state is None else state.status,
        "model": model,
    }


class VoiceStore:
    """SQLAlchemy-backed store for voice clips, embeddings, search, identity centroids and undoable assignments."""

    def __init__(self, engine: sa.Engine) -> None:
        self.engine = engine

    # ---- internal helpers ----------------------------------------------------------------------------------------

    def _resolve_merges(self, s: Session) -> dict[int, int]:
        rows = s.execute(sa.select(Identity.id, Identity.merged_into).where(Identity.merged_into.is_not(None))).all()
        parent = {int(r[0]): int(r[1]) for r in rows if r[1] is not None}
        resolved: dict[int, int] = {}
        for iid in parent:
            cur = iid
            seen: set[int] = set()
            while cur in parent and cur not in seen:
                seen.add(cur)
                cur = parent[cur]
            resolved[iid] = cur
        return resolved

    def _canonical(self, s: Session, identity_id: int) -> int:
        row = s.get(Identity, int(identity_id))
        if row is None:
            raise NotFound(f"identity {identity_id}")
        merges = self._resolve_merges(s)
        return merges.get(row.id, row.id)

    def _states(self, s: Session, clip_ids: list[int] | None = None) -> dict[int, VoiceState]:
        q = (
            sa.select(VoiceAssignment)
            .outerjoin(VoiceBatch, VoiceAssignment.batch_id == VoiceBatch.id)
            .where(sa.or_(VoiceAssignment.batch_id.is_(None), VoiceBatch.undone_at.is_(None)))
            .order_by(VoiceAssignment.id.desc())
        )
        if clip_ids is not None:
            if not clip_ids:
                return {}
            q = q.where(VoiceAssignment.voice_clip_id.in_(clip_ids))
        merges = self._resolve_merges(s)
        out: dict[int, VoiceState] = {}
        for row in s.scalars(q).all():
            if row.voice_clip_id in out:
                continue
            iid = None if row.identity_id is None else merges.get(row.identity_id, row.identity_id)
            out[row.voice_clip_id] = VoiceState(
                voice_clip_id=row.voice_clip_id,
                status=row.status,
                identity_id=iid,
                app=row.app,
                source=row.source,
                confidence=row.confidence,
                at=row.at,
            )
        return out

    def _latest_models(self, s: Session, clip_ids: list[int]) -> dict[int, str]:
        if not clip_ids:
            return {}
        rows = s.execute(
            sa.select(VoiceEmbedding.voice_clip_id, VoiceEmbedding.model)
            .where(VoiceEmbedding.voice_clip_id.in_(clip_ids))
            .order_by(VoiceEmbedding.id.desc())
        ).all()
        out: dict[int, str] = {}
        for cid, model in rows:
            if int(cid) not in out:
                out[int(cid)] = str(model)
        return out

    # ---- clips & embeddings --------------------------------------------------------------------------------------

    def find_clip(self, app: str, ref: str, *, model: str | None = None) -> tuple[dict[str, Any], bool] | None:
        """Return `(clip_dict, has_embedding_for_model)` if `(app, ref)` exists, else None."""
        with Session(self.engine) as s:
            clip = s.scalar(sa.select(VoiceClip).where(VoiceClip.app == app, VoiceClip.ref == ref))
            if clip is None:
                return None
            states = self._states(s, [clip.id])
            has_emb = False
            chosen_model = model
            if model is not None:
                has_emb = (
                    s.scalar(
                        sa.select(VoiceEmbedding.id).where(
                            VoiceEmbedding.voice_clip_id == clip.id,
                            VoiceEmbedding.model == model,
                        )
                    )
                    is not None
                )
            if not has_emb:
                latest = self._latest_models(s, [clip.id])
                chosen_model = latest.get(clip.id)
            return _clip_row(clip, states.get(clip.id), chosen_model), has_emb

    def upsert_clip(
        self,
        *,
        app: str,
        ref: str,
        path: str | None,
        clip_start: float | None = None,
        clip_end: float | None = None,
        duration_s: float | None = None,
        taken_at: float | None = None,
        source_kind: str | None = None,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
        model: str | None = None,
        settings_hash: str | None = None,
    ) -> dict[str, Any]:
        """Create or update `(app, ref)` and optionally upsert its embedding for `model`."""
        now = time.time()
        norm_vec = None if embedding is None else _normalise(embedding)
        if norm_vec is not None and not model:
            raise ValueError("model is required when storing an embedding")
        with Session(self.engine) as s:
            clip = s.scalar(sa.select(VoiceClip).where(VoiceClip.app == app, VoiceClip.ref == ref))
            if clip is None:
                clip = VoiceClip(
                    app=app,
                    ref=ref,
                    created_at=now,
                    path=path,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    duration_s=duration_s,
                    taken_at=taken_at,
                    source_kind=source_kind,
                    metadata_json=dict(metadata or {}),
                )
                s.add(clip)
                s.flush()
            else:
                if path is not None:
                    clip.path = path
                if clip_start is not None:
                    clip.clip_start = clip_start
                if clip_end is not None:
                    clip.clip_end = clip_end
                if duration_s is not None:
                    clip.duration_s = duration_s
                if taken_at is not None:
                    clip.taken_at = taken_at
                if source_kind is not None:
                    clip.source_kind = source_kind
                if metadata is not None:
                    clip.metadata_json = dict(metadata)

            if norm_vec is not None and model is not None:
                existing = s.scalar(
                    sa.select(VoiceEmbedding).where(
                        VoiceEmbedding.voice_clip_id == clip.id,
                        VoiceEmbedding.model == model,
                    )
                )
                if existing is None:
                    s.add(
                        VoiceEmbedding(
                            voice_clip_id=clip.id,
                            model=model,
                            vector=norm_vec,
                            created_at=now,
                            settings_hash=settings_hash,
                        )
                    )
                else:
                    existing.vector = norm_vec
                    existing.settings_hash = settings_hash
                    existing.created_at = now
            s.commit()
            states = self._states(s, [clip.id])
            chosen_model = model or self._latest_models(s, [clip.id]).get(clip.id)
            return _clip_row(clip, states.get(clip.id), chosen_model)

    def get_clip(self, clip_id: int) -> dict[str, Any]:
        with Session(self.engine) as s:
            clip = s.get(VoiceClip, int(clip_id))
            if clip is None:
                raise NotFound(f"voice clip {clip_id}")
            states = self._states(s, [clip.id])
            models = self._latest_models(s, [clip.id])
            return _clip_row(clip, states.get(clip.id), models.get(clip.id))

    def get_embedding(self, clip_id: int, model: str) -> list[float]:
        with Session(self.engine) as s:
            emb = s.scalar(
                sa.select(VoiceEmbedding).where(
                    VoiceEmbedding.voice_clip_id == int(clip_id),
                    VoiceEmbedding.model == model,
                )
            )
            if emb is None:
                raise NotFound(f"voice embedding for clip {clip_id} model {model}")
            return [float(x) for x in emb.vector]

    def list_clips(
        self,
        *,
        app: str | None = None,
        ref: str | None = None,
        identity_id: int | None = None,
        source_kind: str | None = None,
        limit: int = 200,
        before: int | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(int(limit), 1000))
        with Session(self.engine) as s:
            q = sa.select(VoiceClip).order_by(VoiceClip.id.desc())
            if app is not None:
                q = q.where(VoiceClip.app == app)
            if ref is not None:
                q = q.where(VoiceClip.ref == ref)
            if source_kind is not None:
                q = q.where(VoiceClip.source_kind == source_kind)
            if before is not None:
                q = q.where(VoiceClip.id < int(before))

            target_iid = None if identity_id is None else self._canonical(s, identity_id)
            if target_iid is None:
                rows = s.scalars(q.limit(limit + 1)).all()
                has_more = len(rows) > limit
                rows = rows[:limit]
                ids = [r.id for r in rows]
                states = self._states(s, ids)
                models = self._latest_models(s, ids)
                items = [_clip_row(r, states.get(r.id), models.get(r.id)) for r in rows]
                next_cursor = rows[-1].id if has_more and rows else None
                return {"items": items, "next": next_cursor}

            # Filtered by identity: check current non-undone states
            all_rows = s.scalars(q).all()
            states = self._states(s, [r.id for r in all_rows])
            matched = [r for r in all_rows if (st := states.get(r.id)) is not None and st.identity_id == target_iid]
            has_more = len(matched) > limit
            page = matched[:limit]
            models = self._latest_models(s, [r.id for r in page])
            items = [_clip_row(r, states.get(r.id), models.get(r.id)) for r in page]
            next_cursor = page[-1].id if has_more and page else None
            return {"items": items, "next": next_cursor}

    # ---- search & identify ---------------------------------------------------------------------------------------

    def search(
        self,
        *,
        vector: list[float],
        model: str,
        k: int = 10,
        named: bool | None = None,
        max_distance: float | None = None,
        exclude_clip_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Nearest voice clips under `model` by cosine distance."""
        q_vec = _normalise(vector)
        k = max(1, min(int(k), 500))
        with Session(self.engine) as s:
            where: list[sa.ColumnElement[bool]] = [VoiceEmbedding.model == model]
            if exclude_clip_id is not None:
                where.append(VoiceEmbedding.voice_clip_id != int(exclude_clip_id))
            if named is not None:
                all_states = self._states(s)
                named_ids = [
                    cid for cid, st in all_states.items() if st.status == "confirmed" and st.identity_id is not None
                ]
                if named:
                    if not named_ids:
                        return []
                    where.append(VoiceEmbedding.voice_clip_id.in_(named_ids))
                elif named_ids:
                    where.append(VoiceEmbedding.voice_clip_id.not_in(named_ids))
            emb_rows = nearest(
                s,
                VoiceEmbedding.vector,
                q_vec,
                k=k,
                where=where,
                max_distance=max_distance,
            )
            if not emb_rows:
                return []
            clip_ids = [e.voice_clip_id for e, _ in emb_rows]
            clips_by_id = {c.id: c for c in s.scalars(sa.select(VoiceClip).where(VoiceClip.id.in_(clip_ids))).all()}
            states = self._states(s, clip_ids)

            hits: list[dict[str, Any]] = []
            for emb, dist in emb_rows:
                clip = clips_by_id.get(emb.voice_clip_id)
                if clip is None:
                    continue
                st = states.get(clip.id)
                hits.append(
                    {
                        "clip": _clip_row(clip, st, model),
                        "distance": round(dist, 6),
                        "similarity": round(1.0 - dist, 6),
                    }
                )
            return hits

    def identify(
        self,
        *,
        vector: list[float],
        model: str,
        k: int = 5,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """Rank identities by cosine similarity between `vector` and each identity's unit-normalised centroid of
        confirmed voice clips under `model`."""
        q = np.asarray(_normalise(vector), dtype=np.float32)
        k = max(1, min(int(k), 100))
        with Session(self.engine) as s:
            states = self._states(s)
            confirmed_by_clip = {
                cid: st.identity_id
                for cid, st in states.items()
                if st.status == "confirmed" and st.identity_id is not None
            }
            if not confirmed_by_clip:
                return []
            emb_rows = s.scalars(
                sa.select(VoiceEmbedding).where(
                    VoiceEmbedding.model == model,
                    VoiceEmbedding.voice_clip_id.in_(list(confirmed_by_clip.keys())),
                )
            ).all()
            if not emb_rows:
                return []

            vecs_by_id: dict[int, list[np.ndarray]] = defaultdict(list)
            for emb in emb_rows:
                iid = confirmed_by_clip.get(emb.voice_clip_id)
                if iid is not None:
                    vecs_by_id[iid].append(np.asarray(emb.vector, dtype=np.float32))

            if not vecs_by_id:
                return []

            identities = {
                row.id: row
                for row in s.scalars(sa.select(Identity).where(Identity.id.in_(list(vecs_by_id.keys())))).all()
            }

            scored: list[dict[str, Any]] = []
            for iid, vecs in vecs_by_id.items():
                centroid = np.mean(np.stack(vecs, axis=0), axis=0)
                norm = float(np.linalg.norm(centroid))
                if norm <= 0.0:
                    continue
                centroid = centroid / norm
                sim = float(np.dot(q, centroid))
                if min_similarity is not None and sim < min_similarity:
                    continue
                person = identities.get(iid)
                scored.append(
                    {
                        "identity_id": iid,
                        "name": None if person is None else person.name,
                        "similarity": round(sim, 6),
                        "distance": round(1.0 - sim, 6),
                        "clips": len(vecs),
                    }
                )
            scored.sort(key=lambda r: r["similarity"], reverse=True)
            return scored[:k]

    # ---- assignments & batches -----------------------------------------------------------------------------------

    def assign(
        self,
        *,
        clip_ids: list[int],
        identity_id: int | None,
        app: str,
        status: str = "confirmed",
        source: str = "human",
        confidence: float | None = None,
        note: str | None = None,
    ) -> int:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status!r}: expected one of {STATUSES}")
        if not clip_ids:
            raise ValueError("clip_ids must not be empty")
        if status == "confirmed" and identity_id is None:
            raise ValueError("confirmed assignment requires identity_id")
        now = time.time()
        with Session(self.engine) as s:
            canonical_iid = None if identity_id is None else self._canonical(s, identity_id)
            unique_ids = list(dict.fromkeys(int(c) for c in clip_ids))
            found_ids = set(s.scalars(sa.select(VoiceClip.id).where(VoiceClip.id.in_(unique_ids))).all())
            missing = [cid for cid in unique_ids if cid not in found_ids]
            if missing:
                raise NotFound(f"voice clips {missing}")

            batch = VoiceBatch(kind="assign", app=app, at=now, note=note)
            s.add(batch)
            s.flush()
            for cid in unique_ids:
                s.add(
                    VoiceAssignment(
                        voice_clip_id=cid,
                        status=status,
                        app=app,
                        at=now,
                        identity_id=canonical_iid,
                        source=source,
                        batch_id=batch.id,
                        confidence=confidence,
                    )
                )
            s.commit()
            return batch.id

    def undo(self, batch_id: int) -> None:
        with Session(self.engine) as s:
            batch = s.get(VoiceBatch, int(batch_id))
            if batch is None:
                raise NotFound(f"voice batch {batch_id}")
            if batch.undone_at is None:
                batch.undone_at = time.time()
                s.commit()

    def identity_voices(self, identity_id: int, *, status: str = "confirmed", limit: int = 200) -> dict[str, Any]:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status!r}: expected one of {STATUSES}")
        limit = max(1, min(int(limit), 1000))
        with Session(self.engine) as s:
            canonical = self._canonical(s, identity_id)
            states = self._states(s)
            clip_ids = [cid for cid, st in states.items() if st.identity_id == canonical and st.status == status]
            if not clip_ids:
                return {"identity_id": canonical, "items": []}
            rows = s.scalars(
                sa.select(VoiceClip).where(VoiceClip.id.in_(clip_ids)).order_by(VoiceClip.id.desc()).limit(limit)
            ).all()
            models = self._latest_models(s, [r.id for r in rows])
            return {
                "identity_id": canonical,
                "items": [_clip_row(r, states.get(r.id), models.get(r.id)) for r in rows],
            }
