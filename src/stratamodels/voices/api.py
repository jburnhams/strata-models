"""The shared voice store's HTTP API, mounted by server/app.py (client: `strata_python.clients.voices`).

POST /api/voices/clips                 {app, ref, path?, clip?, duration_s?, taken_at?, source_kind?, metadata?, embedding?, model?, priority?}
                                       embed via `speaker-embedding` (or store imported embedding) and upsert clip (idempotent on app+ref)
GET  /api/voices/clips?app=&ref=&identity_id=&source_kind=&before=&limit=
GET  /api/voices/clips/{id}
POST /api/voices/search                {app, clip_id | embedding | path, clip?, k?, named?, max_distance?, model?}
POST /api/voices/identify              {app, clip_id | embedding | path, clip?, k?, min_similarity?, model?}
POST /api/voices/assign                {clip_ids, identity_id, app, status?, source?, confidence?, note?} -> {batch}
POST /api/voices/batches/{id}/undo     undo an assignment batch
GET  /api/identities/{id}/voices?status=confirmed&limit=200
"""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from stratamodels.voices.store import NotFound, VoiceStore

ROLE = "speaker-embedding"
EMBED_TIMEOUT_S = 300.0


class IndexVoiceIn(BaseModel):
    app: str
    ref: str
    path: str | None = None
    clip: list[float] | None = None
    duration_s: float | None = None
    taken_at: float | None = None
    source_kind: str | None = None
    metadata: dict[str, Any] | None = None
    embedding: list[float] | None = None
    model: str | None = None
    priority: str = "normal"


class SearchVoiceIn(BaseModel):
    app: str
    clip_id: int | None = None
    embedding: list[float] | None = None
    path: str | None = None
    clip: list[float] | None = None
    k: int = 10
    named: bool | None = None
    max_distance: float | None = None
    model: str | None = None


class IdentifyVoiceIn(BaseModel):
    app: str
    clip_id: int | None = None
    embedding: list[float] | None = None
    path: str | None = None
    clip: list[float] | None = None
    k: int = 5
    min_similarity: float | None = None
    model: str | None = None


class AssignVoiceIn(BaseModel):
    clip_ids: list[int] = Field(default_factory=list)
    identity_id: int | None = None
    app: str
    status: str = "confirmed"
    source: str = "human"
    confidence: float | None = None
    note: str | None = None


def _parse_clip(clip: list[float] | None) -> tuple[float | None, float | None]:
    if clip is None:
        return None, None
    if len(clip) != 2:
        raise ValueError("clip must be [start, end]")
    start, end = float(clip[0]), float(clip[1])
    if end <= start:
        raise ValueError(f"clip end ({end}) must be greater than start ({start})")
    return start, end


def mount(app, scheduler, store: VoiceStore | None = None) -> None:
    s = scheduler
    vs = store or VoiceStore(s.store.engine)
    app.state.voices = vs

    @app.exception_handler(NotFound)
    def not_found(_req: Request, e: Exception):
        return JSONResponse(status_code=404, content={"detail": str(e.args[0] if e.args else e)})

    def bad(e: Exception):
        raise HTTPException(400, str(e)) from None

    def resolve_model(model: str | None = None, app_name: str | None = None) -> tuple[str, str | None]:
        m = s.registry.resolve(ROLE, model, app_name)
        return m.key, m.settings_hash

    def embed_audio(
        path: str,
        clip: list[float] | None,
        app_name: str,
        priority: str = "normal",
        model: str | None = None,
        timeout: float = EMBED_TIMEOUT_S,
    ) -> tuple[list[float], str, str | None]:
        if not path or not os.path.isfile(path):
            raise ValueError(f"no such audio file: {path!r}")
        item: dict[str, Any] = {"path": os.path.abspath(path)}
        if clip is not None:
            start, end = _parse_clip(clip)
            item["clip"] = [start, end]
        prio = priority if priority in ("high", "normal", "low") else "normal"
        j = s.submit(ROLE, {"items": [item]}, app_name, prio, model)
        end_t = time.monotonic() + timeout
        while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end_t:
            j = s.wait(j["id"], min(30.0, max(end_t - time.monotonic(), 0.0)))
        if j["status"] == "failed":
            raise HTTPException(422, j.get("error") or "the speaker-embedding job failed")
        if j["status"] != "done":
            raise HTTPException(504, f"speaker-embedding job {j['id']} is still {j['status']}")
        result = j.get("result") or {}
        embs = result.get("embeddings") or []
        if not embs or not embs[0]:
            raise HTTPException(422, "speaker-embedding job returned no embedding")
        return [float(x) for x in embs[0]], str(j["model"]), j.get("settings_hash")

    def resolve_query_vector(
        *,
        app_name: str,
        clip_id: int | None,
        embedding: list[float] | None,
        path: str | None,
        clip: list[float] | None,
        model: str | None,
    ) -> tuple[list[float], str]:
        chosen = sum(x is not None for x in (clip_id, embedding, path))
        if chosen != 1:
            raise ValueError("give exactly one of clip_id, embedding or path")
        if clip_id is not None:
            key = model if model else resolve_model(None, app_name)[0]
            return vs.get_embedding(clip_id, key), key
        if embedding is not None:
            key = model if model else resolve_model(None, app_name)[0]
            return [float(x) for x in embedding], key
        if path is None:
            raise ValueError("give exactly one of clip_id, embedding or path")
        vec, used_model, _ = embed_audio(path, clip, app_name, priority="high", model=model)
        return vec, used_model

    @app.post("/api/voices/clips")
    def post_voice_clip(b: IndexVoiceIn):
        try:
            clip_start, clip_end = _parse_clip(b.clip)
            if b.embedding is not None:
                key, sh = resolve_model(b.model, b.app) if not b.model else (b.model, None)
                return vs.upsert_clip(
                    app=b.app,
                    ref=b.ref,
                    path=b.path,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    duration_s=b.duration_s,
                    taken_at=b.taken_at,
                    source_kind=b.source_kind,
                    metadata=b.metadata,
                    embedding=b.embedding,
                    model=key,
                    settings_hash=sh,
                )
            key, _ = resolve_model(b.model, b.app)
            existing = vs.find_clip(b.app, b.ref, model=key)
            if existing is not None and existing[1]:
                return existing[0]
            if not b.path:
                raise ValueError("path or embedding is required")
            vec, used_model, sh = embed_audio(b.path, b.clip, b.app, priority=b.priority, model=b.model)
            return vs.upsert_clip(
                app=b.app,
                ref=b.ref,
                path=os.path.abspath(b.path),
                clip_start=clip_start,
                clip_end=clip_end,
                duration_s=b.duration_s,
                taken_at=b.taken_at,
                source_kind=b.source_kind,
                metadata=b.metadata,
                embedding=vec,
                model=used_model,
                settings_hash=sh,
            )
        except ValueError as e:
            bad(e)

    @app.get("/api/voices/clips")
    def get_voice_clips(
        app_name: str | None = Query(None, alias="app"),
        ref: str | None = None,
        identity_id: int | None = None,
        source_kind: str | None = None,
        before: int | None = None,
        limit: int = 200,
    ):
        return vs.list_clips(
            app=app_name,
            ref=ref,
            identity_id=identity_id,
            source_kind=source_kind,
            limit=limit,
            before=before,
        )

    @app.get("/api/voices/clips/{clip_id:int}")
    def get_voice_clip(clip_id: int):
        return vs.get_clip(clip_id)

    @app.post("/api/voices/search")
    def post_voice_search(b: SearchVoiceIn):
        try:
            vec, key = resolve_query_vector(
                app_name=b.app,
                clip_id=b.clip_id,
                embedding=b.embedding,
                path=b.path,
                clip=b.clip,
                model=b.model,
            )
            hits = vs.search(
                vector=vec,
                model=key,
                k=b.k,
                named=b.named,
                max_distance=b.max_distance,
                exclude_clip_id=b.clip_id,
            )
            return {"hits": hits, "model": key}
        except ValueError as e:
            bad(e)

    @app.post("/api/voices/identify")
    def post_voice_identify(b: IdentifyVoiceIn):
        try:
            vec, key = resolve_query_vector(
                app_name=b.app,
                clip_id=b.clip_id,
                embedding=b.embedding,
                path=b.path,
                clip=b.clip,
                model=b.model,
            )
            matches = vs.identify(vector=vec, model=key, k=b.k, min_similarity=b.min_similarity)
            return {"matches": matches, "model": key}
        except ValueError as e:
            bad(e)

    @app.post("/api/voices/assign")
    def post_voice_assign(b: AssignVoiceIn):
        try:
            batch_id = vs.assign(
                clip_ids=b.clip_ids,
                identity_id=b.identity_id,
                app=b.app,
                status=b.status,
                source=b.source,
                confidence=b.confidence,
                note=b.note,
            )
            return {"batch": batch_id}
        except ValueError as e:
            bad(e)

    @app.post("/api/voices/batches/{batch_id:int}/undo")
    def post_voice_undo(batch_id: int):
        vs.undo(batch_id)
        return {"ok": True}

    @app.get("/api/identities/{identity_id:int}/voices")
    def get_identity_voices(identity_id: int, status: str = "confirmed", limit: int = 200):
        try:
            return vs.identity_voices(identity_id, status=status, limit=limit)
        except ValueError as e:
            bad(e)
