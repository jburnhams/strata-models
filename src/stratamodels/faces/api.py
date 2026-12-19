"""The face store's HTTP API, mounted by server/app.py (the client is strata_python.clients.faces).

  POST /api/faces/images                 {app, ref, path?, url?, tags?, taken_at?, priority?, det_thresh?, force?, faces?, model?, width?, height?} index one picture:
                                         run the `faces` role on `path` (or take `faces` an app already has, made with `model`), keep a 1600 px
                                         WebP copy, store faces and embeddings. Indexing the same ref with the same model and settings again
                                         answers the stored picture without a job (unless `force`).
  GET  /api/faces/images?app=&ref=&tag=&include=&before=&limit=   indexed pictures, newest first
  GET  /api/faces/images/{id}            one picture with its faces and each face's person
  GET  /api/faces/images/{id}/picture    the kept medium copy (to show a face in its picture)
  DELETE /api/faces/images/{id}          one picture out of the store, with its faces, embeddings, decisions and hints
  POST /api/faces/images/delete          {ids?, app?, tag?, dry_run?} many at once (pictures matching every one given; dry_run, the default,
                                         only counts): {images, faces, decisions, confirmed, hints, deleted}
  GET  /api/faces/{id}                   one face; GET /api/faces/{id}/crop?px=160&pad=1.6 its crop (cached WebP)
  POST /api/faces/search                 {app, face_id | embedding | path, k?, tags?, include?, named?, max_distance?, model?} nearest faces
  POST /api/faces/cluster                {app, tags?, include?, threshold?, min_size?, limit?, min_score?, model?, suggested?} undecided faces, grouped
                                         (`suggested` false: not the faces waiting on a suggestion)
  POST /api/faces/group-tracks           {app, tracks: [{key, embedding, faces?}], apart?: [[key, key]], threshold?, model?, tags?, include?} a
                                         video's face tracks grouped into people (never two seen together in one group), each group with a
                                         known person suggested when the confirmed faces nearest it agree; a track whose stored stills
                                         (`faces`) are all under the bar is `hidden`: {model, groups: [{tracks, size, suggested}], hidden}
  POST /api/faces/assign                 {face_ids, identity_id, app, status?, source?, confidence?, note?} -> {batch}
  POST /api/faces/batches/{id}/undo        an assign batch, a hints batch or a propose run
  POST /api/faces/hints                  {app, hints: [{image_id, app_ref, face_id?, name?, status?}], note?} an app's possible labels -> {batch, added, skipped}
  GET  /api/faces/hints?app=&image_id=&app_ref=&limit=   an app's hints
  POST /api/faces/propose                {app, dry_run?, groups?, tags?, include?, limit?, model?, min_seeds?, min_purity?, max_distance?, margin?,
                                         min_score?, group_share?, group_min?} turn the app's hints into suggested faces (dry_run, the default,
                                         only counts); nothing is ever confirmed here
  GET  /api/faces/tags; PUT /api/faces/tags/{tag} {opt_in, share_named?, note?}
  GET  /api/identities?app=&q=&app_ref=&limit=&tag=   people (as `app` sees them; `faces` confirmed, `suggested` waiting; `tag`: only
                                         people with faces in pictures carrying it, counting those); POST /api/identities {name?, fields?, app?, app_fields?, app_ref?}
  GET/PATCH /api/identities/{id}         one person (?app=); {name?, fields?} change the global ones
  PUT  /api/identities/{id}/apps/{app}   {fields, app_ref?} an app's own fields for a person
  GET  /api/identities/{id}/review?limit=48&min_likeness=&tag=   the next round of their suggested faces, most certain first, each with its `distance` to
                                         the person (their confirmed faces once there are 3, else the tightest group of the suggestions)
  GET  /api/identities/{id}/together?limit=12   the people confirmed in the same pictures, most shared first (`pictures`), `of` the person's own pictures
  GET  /api/identities/{id}/check?limit=48&min_distance=0.6   confirmed faces that look doubtful (at least that far from the person's centre, or nearer another person's), most
                                         doubtful first, `doubtful` says how many in all, each with `distance`, `margin` and `closer_to`; changes nothing
  POST /api/identities/{id}/montage-set  {n, start?, end? (Unix times or dates: 1999, 1999-07, 1999-07-04; left out: the earliest and latest there is, a picture with a wrong
                                         date counting at the date its estimated age gives when that is earlier), use_ages?, width?, height?, eye_x?, eye_y?, iod?,
                                         tolerance_years?, iters?, seed?, measure_light?} the best n of the person's confirmed faces between the dates for
                                         a montage of aligned faces: ages spread evenly, large frontal faces with picture left after the cut, pose and
                                         light alike, one a day, pictures whose date the age model disagrees with left out; each pick with where it
                                         goes in the frame (`alignment`) and its pixels (`source`: the original when readable, else the kept copy)
  GET  /api/identities/{id}/faces?status=confirmed&limit=&offset=   a person's faces in that state (`suggested`: waiting for a person), best first
  POST /api/identities/{id}/merge {into, app}; POST /api/identities/{id}/unmerge; POST /api/identities/not-same {a, b}
  GET  /api/identities/merge-suggestions?limit=&model=

The `model` of a search or clustering defaults to the `faces` role's model: embeddings of different models are never compared. Every face is
stored, but search, clustering, review and propose only see faces over the store's bar (settings faces_min_score and faces_min_px), so a
caller never has to leave out tiny or doubtful faces itself; `min_score` on a clustering can only raise the bar."""

import contextlib
import glob
import hashlib
import logging
import os
import shutil
import threading
import time
from typing import Any, cast

from fastapi import HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from stratamodels import settings
from stratamodels.faces import orientation
from stratamodels.faces.propose import HINT_RUN_MIN_PURITY, HINT_RUN_MIN_SEEDS
from stratamodels.faces.store import IDENTIFY_MAX_DISTANCE, STATUSES, FaceStore, NotFound

ROLE = "faces"
FIELDS = ["bbox", "kps", "det_score", "embedding", "pose"]
MEDIUM_PX, MEDIUM_QUALITY = 1600, 80  # the kept copy: about 200 KB a photo as WebP (decided 2026-11-25)
INDEX_TIMEOUT_S = 600
PILLOW_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


class IndexIn(BaseModel):
    app: str
    ref: str
    path: str | None = None
    url: str | None = None
    tags: list[str] = Field(default_factory=list)
    taken_at: float | None = None
    capture_type: str | None = None
    taken_precision: str | None = None
    taken_source: str | None = None
    priority: str = "low"
    det_thresh: float | None = None
    force: bool = False
    faces: list[dict] | None = None
    model: str | None = None
    width: int | None = None
    height: int | None = None


class SearchIn(BaseModel):
    app: str
    face_id: int | None = None
    embedding: list[float] | None = None
    path: str | None = None
    k: int = 20
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    named: bool | None = None
    max_distance: float | None = None
    model: str | None = None


class IdentifyIn(BaseModel):
    app: str
    path: str
    k: int = 15
    max_distance: float | None = None
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    model: str | None = None


class ClusterIn(BaseModel):
    app: str
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    threshold: float | None = None
    min_size: int = 2
    limit: int = 5000
    min_score: float | None = None
    model: str | None = None
    suggested: bool = True


class TrackIn(BaseModel):
    key: str
    embedding: list[float]
    faces: list[int] = Field(default_factory=list)


class GroupTracksIn(BaseModel):
    app: str
    tracks: list[TrackIn]
    apart: list[tuple[str, str]] = Field(default_factory=list)
    threshold: float | None = None
    model: str | None = None
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)


class AssignIn(BaseModel):
    face_ids: list[int]
    identity_id: int | None
    app: str
    status: str = "confirmed"
    source: str = "human"
    confidence: float | None = None
    note: str | None = None


class HintsIn(BaseModel):
    app: str
    hints: list[dict]
    note: str | None = None


class ProposeIn(BaseModel):
    app: str
    dry_run: bool = True
    groups: bool = False
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    limit: int | None = None
    model: str | None = None
    min_seeds: int | None = None
    min_purity: float | None = None
    max_distance: float | None = None
    margin: float | None = None
    min_score: float | None = None
    group_share: float | None = None
    group_min: int | None = None


class SuggestIn(BaseModel):
    app: str = "strata-models"
    identity_id: int | None = None
    dry_run: bool = False
    include_hints: bool = True
    max_distance: float = 0.45
    margin: float = 0.05
    min_confirmed: int = 1
    max_per_person: int = 2000
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    model: str | None = None


class DeleteIn(BaseModel):
    ids: list[int] | None = None
    app: str | None = None
    tag: str | None = None
    dry_run: bool = True


class TagIn(BaseModel):
    opt_in: bool
    share_named: bool | None = None  # left as it was when not given
    note: str | None = None


class IdentityIn(BaseModel):
    name: str | None = None
    fields: dict = Field(default_factory=dict)
    app: str | None = None
    app_fields: dict | None = None
    app_ref: str | None = None


class IdentityPatch(BaseModel):
    name: str | None = None
    fields: dict | None = None


class AppFieldsIn(BaseModel):
    fields: dict = Field(default_factory=dict)
    app_ref: str | None = None


class MontageIn(BaseModel):
    n: int = Field(ge=1, le=500)
    start: float | str | None = None  # left out: the earliest date available
    end: float | str | None = None  # left out: the latest
    use_ages: bool | None = (
        None  # pictures with a missing or wrong date count at the date their estimated age gives (default: when start is left out)
    )
    width: int = Field(default=512, ge=64, le=4096)
    height: int = Field(default=512, ge=64, le=4096)
    eye_x: float = 0.5
    eye_y: float = 0.40
    iod: float = Field(default=0.28, gt=0.05, lt=0.8)
    tolerance_years: float = Field(default=3.0, ge=0.5)
    iters: int = Field(default=4000, ge=0, le=100000)
    seed: int = 0
    measure_light: bool = True


class MergeIn(BaseModel):
    into: int
    app: str


class NotSameIn(BaseModel):
    a: int
    b: int


class EmbeddingItemIn(BaseModel):
    face_id: int
    embedding: list[float]
    norm: float | None = None


class EmbeddingsIn(BaseModel):
    model: str
    items: list[EmbeddingItemIn]
    settings_hash: str | None = None


class BackfillIn(BaseModel):
    role: str = "face-judge"
    model: str | None = None
    app: str = "strata-models"
    status: str | None = "confirmed"
    after: int = 0
    limit: int = 500
    batch_size: int = 64
    dry_run: bool = False


class ReferencesIn(BaseModel):
    target_taken_at: float | None = None
    k: int = 5
    max_age_gap_years: float | None = None
    min_iod_px: float | None = None
    min_norm: float | None = None
    exclude_image_ids: list[int] = Field(default_factory=list)
    exclude_refs: list[str] = Field(default_factory=list)
    exclude_day_window_s: float | None = None
    tags: list[str] | None = None
    include: list[str] = Field(default_factory=list)
    strategy: str = "d17"


class ReferencePackCreateIn(BaseModel):
    target_age: float
    gender: str | None = None
    poses: list[str] | None = None
    seed: int | None = None
    controlnet_scale: float = 0.85
    steps: int = 20
    model: str | None = None


class ReferencePackPatchIn(BaseModel):
    pinned: bool | None = None


class ReferencePackRegenerateIn(BaseModel):
    pose: str
    seed: int | None = None


class FaceAgeItemIn(BaseModel):
    face_id: int
    age_years: float | None = None
    age_min: float | None = None
    age_max: float | None = None
    source: str = "human"
    model: str | None = None
    confidence: float | None = None
    note: str | None = None


class FaceAgesIn(BaseModel):
    app: str = "strata-models"
    items: list[FaceAgeItemIn]


class EstimateAgesIn(BaseModel):
    identity_id: int | None = None
    face_ids: list[int] | None = None
    role: str = "face-age"
    model: str | None = None
    app: str = "strata-models"
    status: str | None = "confirmed"
    include_dated: bool = False
    force: bool = False
    tta: int = 1
    limit: int = 200
    batch_size: int = 32
    dry_run: bool = False


class ImageDateItemIn(BaseModel):
    ref: str | None = None
    image_id: int | None = None
    taken_at: float | None = None
    taken_precision: str | None = None
    taken_source: str | None = None
    capture_type: str | None = None


class RotationCheckIn(BaseModel):
    image_ids: list[int] | None = (
        None  # check these pictures (candidate or not); else page through the unchecked candidates
    )
    limit: int = 100  # candidates looked at in one call
    after: int = 0  # the picture id to page on from (answered as `next`)
    min_gain: float = orientation.MIN_GAIN  # how much more upright the best turn must look than the picture as it is
    dry_run: bool = True
    recheck: bool = False  # also look again at pictures an earlier automatic check found upright
    priority: str = "low"
    app: str = "strata-models"


class RotationIn(BaseModel):
    turns: int | None  # quarter turns clockwise that make it upright (0-3); null on a face: follow its picture
    source: str = "human"


def upright(path: str, turns: int, out: str) -> str:
    """The picture at `path` turned `turns` quarter turns clockwise, written to `out` (WebP) unless it is there; answers the file to serve."""
    if not turns or turns % 4 == 0:
        return path
    if not os.path.isfile(out):
        from PIL import Image

        os.makedirs(os.path.dirname(out), exist_ok=True)
        part = f"{out}.part.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}"  # one staging file a writer: two misses at once must not share it
        with Image.open(path) as im:
            im.transpose(
                {1: Image.Transpose.ROTATE_270, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_90}[turns % 4]
            ).save(part, "WEBP", quality=90)
        os.replace(part, out)
    return out


class ImageDatesIn(BaseModel):
    app: str
    items: list[ImageDateItemIn]


class EstimateBirthDateIn(BaseModel):
    app: str = "strata-models"
    max_faces: int = 8
    save: bool = True
    force: bool = False
    model: str | None = None


def faces_dir():
    return os.path.join(settings.data_dir(), "faces")


def picture_size(path):
    """(width, height) of the picture as the faces runtime and the crops see it (upright: a phone photo taken on its side has its stored
    sides swapped), in any format strata-python's images reads, else (0, 0). Imported faces' boxes are in these pixels, and a crop from
    the kept copy scales them by the copy's width over this."""
    from strata_python import images

    try:
        return images.size_upright(path)
    except (OSError, ValueError, SyntaxError):
        return 0, 0


def detection_hash(settings_hash, det_thresh):
    """The stored signature of an indexing: the model's settings plus the detection threshold asked for, so asking again at another
    threshold runs again instead of answering the faces found at the old one."""
    if det_thresh is None:
        return settings_hash
    return hashlib.sha256(f"{settings_hash}|det_thresh={float(det_thresh)}".encode()).hexdigest()[:16]


def medium_copy(path):
    """The kept 1600 px WebP of a picture, relative to the data folder; None when Pillow cannot read it (a raw, a video: the app's own copy is
    then the only one, and the face store shows crops without their picture)."""
    from strata_python import images

    try:
        out = images.thumbnail(
            path, MEDIUM_PX, cache_dir=os.path.join(faces_dir(), "medium"), fmt="webp", quality=MEDIUM_QUALITY
        )
    except (OSError, ValueError, SyntaxError):  # PIL.UnidentifiedImageError is an OSError
        return None
    return os.path.relpath(out, settings.data_dir())


def mount(app, scheduler, store: FaceStore | None = None):
    s = scheduler
    fs = store or FaceStore(s.store.engine)
    app.state.faces = fs

    @app.exception_handler(NotFound)
    def not_found(_req: Request, e: Exception):
        return JSONResponse(status_code=404, content=dict(detail=str(e.args[0] if e.args else e)))

    def bad(e):
        raise HTTPException(400, str(e)) from None

    def role_model(model=None, app_name=None):
        m = s.registry.resolve(ROLE, model, app_name)
        return m.key, m.settings_hash

    _log = logging.getLogger(__name__)
    _refresh_lock = threading.Lock()
    _refresh_timers: dict[int, threading.Timer] = {}

    def schedule_suggest(identity_id: int | None, delay_s: float = 2.0) -> None:
        """Debounced background per-person suggestion refresh triggered when faces are confirmed/rejected/merged."""
        if identity_id is None or getattr(s, "registry", None) is None:
            return
        if os.environ.get("STRATA_FACES_AUTO_SUGGEST", "1") == "0":
            return
        pid = int(identity_id)

        def _run() -> None:
            with _refresh_lock:
                _refresh_timers.pop(pid, None)
            try:
                model = role_model(None, "strata-models")[0]
                fs.refresh_suggestions(model, identity_id=pid, include_hints=False)
            except Exception:
                _log.exception("background suggestion refresh failed for identity %s", pid)

        with _refresh_lock:
            old = _refresh_timers.pop(pid, None)
            if old is not None:
                old.cancel()
            t = threading.Timer(delay_s, _run)
            t.daemon = True
            _refresh_timers[pid] = t
            t.start()

    def embed_pictures(paths, app_name, priority="low", timeout=INDEX_TIMEOUT_S, model=None):
        """The image-embed role on some pictures, waited for: one vector each, in order. `model` pins the embedder (the orientation head is fit for one)."""
        j = s.submit(
            orientation.MODEL_ROLE,
            dict(paths=list(paths)),
            app_name,
            priority if priority in ("high", "normal", "low") else "low",
            model,
        )
        end = time.monotonic() + timeout
        while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end:
            j = s.wait(j["id"], min(30.0, max(end - time.monotonic(), 0.0)))
        if j["status"] != "done":
            raise HTTPException(
                504 if j["status"] not in ("failed", "cancelled") else 422,
                j.get("error") or f"the image-embed job {j['id']} is {j['status']}",
            )
        return j["result"]["images"]

    def check_rotation(items, app_name, priority="low", min_gain=orientation.MIN_GAIN, dry_run=True):
        """Look at each picture turned 0-3 quarter turns and say which way is up: [{image_id, turns, gain, turned}]. `items`: {image_id, medium, turns?}. Unless
        `dry_run`, a clear answer is stored as an automatic rotation (never over a person's) and an unclear one marks the picture checked, upright."""
        import tempfile

        from PIL import Image

        out: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="rotation-") as tmp:
            paths, keep = [], []
            for it in items:
                med = os.path.join(settings.data_dir(), it["medium"]) if it.get("medium") else None
                if not med or not os.path.isfile(med):
                    continue
                with Image.open(med) as im:
                    im = im.convert("RGB")
                    im.thumbnail((448, 448))
                    for r in range(4):
                        p = os.path.join(tmp, f"{it['image_id']}_{r}.png")
                        im.rotate(-90 * r, expand=True).save(p)
                        paths.append(p)
                keep.append(it)
            vectors = embed_pictures(paths, app_name, priority, model=orientation.head()["model"]) if paths else []
            for n, it in enumerate(keep):
                turns, gain = orientation.decide(vectors[4 * n : 4 * n + 4])
                sure = orientation.confident(turns, gain, min_gain)
                row = dict(
                    image_id=it["image_id"],
                    turns=turns if sure else 0,
                    gain=round(gain, 4),
                    turned=sure,
                    eye_line=it.get("turns"),
                )
                if not dry_run:
                    fids = fs.set_rotation(it["image_id"], row["turns"], source="auto")
                    _forget_turned(it["image_id"], fids)  # whatever was cut and kept under an earlier turn is cut again
                out.append(row)
        return out

    def schedule_rotation_check(image_id: int | None) -> None:
        """After a picture is indexed: when every face in it lies the same way off upright, look at the picture four ways in the background and, if it is clearly
        on its side, store the turn (automatic, never over a person's). Never blocks or fails the index call."""
        if (
            image_id is None
            or getattr(s, "registry", None) is None
            or os.environ.get("STRATA_FACES_AUTO_ROTATE", "1") == "0"
        ):
            return

        def _run() -> None:
            try:
                from stratamodels.faces.orientation import candidate_turns

                img = fs.image(image_id)
                if img["rotation"] is not None or not img["medium"]:
                    return
                turns = candidate_turns(img["faces"])
                if turns:
                    check_rotation(
                        [dict(image_id=image_id, medium=img["medium"], turns=turns)],
                        "strata-models",
                        "low",
                        dry_run=False,
                    )
            except Exception:
                _log.exception("background rotation check failed for picture %s", image_id)

        threading.Thread(target=_run, daemon=True, name=f"rotation-{image_id}").start()

    def detect(path, app_name, priority="normal", det_thresh=None, model=None, timeout=INDEX_TIMEOUT_S):
        """Run the faces role on one picture and wait for it: (result, model key, settings hash)."""
        params = dict(path=path, fields=FIELDS)
        if det_thresh is not None:
            params["det_thresh"] = float(det_thresh)
        j = s.submit(ROLE, params, app_name, priority if priority in ("high", "normal", "low") else "low", model)
        end = time.monotonic() + timeout
        while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end:
            j = s.wait(j["id"], min(30.0, max(end - time.monotonic(), 0.0)))
        if j["status"] == "failed":
            raise HTTPException(422, j.get("error") or "the faces job failed")
        if j["status"] != "done":
            raise HTTPException(504, f"faces job {j['id']} is still {j['status']}")
        return j["result"], j["model"], j.get("settings_hash")

    def _invalidate_face_crops(face_ids) -> None:
        by_face = os.path.join(faces_dir(), "crops", "by-face")
        if not face_ids or not os.path.isdir(by_face):
            return
        for fid in face_ids:
            for cp in glob.glob(os.path.join(by_face, f"{int(fid)}_*.webp")):
                try:
                    os.remove(cp)
                except OSError:
                    pass

    @app.post("/api/faces/rotation/check")
    def post_rotation_check(b: RotationCheckIn):
        """Find pictures lying on their side. With `image_ids`, look at those pictures; otherwise page (`after`, answered as `next`) through the unchecked pictures
        whose faces all lie the same quarter turn off upright by their eye lines, and confirm each by looking at the picture four ways (CLIP embeddings and a
        small head, `faces/orientation.py`). `dry_run` (the default) only reports; otherwise a clear answer is stored as an automatic rotation and an unclear
        one marks the picture checked."""
        if b.image_ids is not None:
            items = []
            for i in b.image_ids[:500]:
                try:
                    img = fs.image(i)
                except NotFound as e:
                    raise HTTPException(404, str(e)) from None
                items.append(dict(image_id=i, medium=img["medium"]))
            nxt = None
        else:
            items, nxt = fs.rotation_candidates(after=b.after, limit=max(1, min(b.limit, 500)), recheck=b.recheck)
        rows = check_rotation(items, b.app, b.priority, b.min_gain, b.dry_run)
        return dict(
            dry_run=b.dry_run,
            looked_at=len(rows),
            turned=sum(1 for r in rows if r["turned"]),
            next=nxt if nxt not in (None, b.after) else None,  # more pictures to read when the last read moved on
            items=rows,
        )

    @app.post("/api/faces/images")
    def post_image(b: IndexIn):
        prev = fs.find_image(b.app, b.ref)
        prev_fids = [int(f["id"]) for f in cast(list[dict[str, Any]], prev.get("faces") or [])] if prev else []
        try:
            if b.faces is not None:
                if not b.model:
                    raise ValueError("faces made elsewhere need the model that made their embeddings")
                faces = [dict(f, found_by=f.get("found_by") or "import") for f in b.faces]
                here = bool(b.path and os.path.isfile(b.path))
                medium = medium_copy(b.path) if here else None
                w, h = (b.width, b.height) if b.width and b.height else picture_size(b.path) if here else (0, 0)
                res = fs.save_image(
                    app=b.app,
                    ref=b.ref,
                    faces=faces,
                    model=b.model,
                    settings_hash=None,
                    path=b.path,
                    url=b.url,
                    tags=b.tags,
                    taken_at=b.taken_at,
                    capture_type=b.capture_type,
                    taken_precision=b.taken_precision,
                    taken_source=b.taken_source,
                    width=w,
                    height=h,
                    medium=medium,
                )
                if prev_fids:
                    _invalidate_face_crops({*prev_fids, *(int(f["id"]) for f in (res.get("faces") or ()))})
                schedule_rotation_check(res.get("id"))
                return res
            if not b.path or not os.path.isfile(b.path):
                raise ValueError(f"no such picture: {b.path!r}")
            key, sh = role_model(b.model, b.app)
            if not b.force and fs.is_current(b.app, b.ref, key, detection_hash(sh, b.det_thresh)):
                return fs.find_image(b.app, b.ref)
        except ValueError as e:
            bad(e)
        r, key, sh = detect(b.path, b.app, b.priority, b.det_thresh, b.model)
        try:
            res = fs.save_image(
                app=b.app,
                ref=b.ref,
                faces=r.get("faces") or [],
                model=key,
                settings_hash=detection_hash(sh, b.det_thresh),
                path=b.path,
                url=b.url,
                tags=b.tags,
                taken_at=b.taken_at,
                capture_type=b.capture_type,
                taken_precision=b.taken_precision,
                taken_source=b.taken_source,
                width=r.get("width") or 0,
                height=r.get("height") or 0,
                medium=medium_copy(b.path),
            )
            if prev_fids:
                _invalidate_face_crops({*prev_fids, *(int(f["id"]) for f in (res.get("faces") or ()))})
            schedule_rotation_check(res.get("id"))
            return res
        except ValueError as e:
            bad(e)

    @app.get("/api/faces/images")
    def get_images(
        app_name: str | None = Query(None, alias="app"),
        ref: str | None = None,
        tag: list[str] | None = Query(None),
        include: list[str] | None = Query(None),
        before: int | None = None,
        limit: int = 50,
    ):
        if app_name and ref:
            one = fs.find_image(app_name, ref)
            return dict(items=[one] if one else [], next=None)
        items = fs.images(app_name, tag, include or (), before, limit)
        return dict(items=items, next=items[-1]["id"] if len(items) >= max(1, min(limit, 500)) else None)

    @app.get("/api/faces/images/{image_id:int}")
    def get_image(image_id: int):
        return fs.image(image_id)

    @app.patch("/api/faces/images/dates")
    def patch_image_dates(b: ImageDatesIn):
        try:
            return fs.update_image_dates(b.app, [it.model_dump() for it in b.items])
        except ValueError as e:
            bad(e)

    @app.get("/api/faces/images/{image_id:int}/picture")
    def get_picture(image_id: int):
        """The kept copy, turned upright when the picture was found to lie on its side (`rotation`); the faces' boxes are in the un-turned picture."""
        img = fs.image(image_id)
        p = os.path.join(settings.data_dir(), img["medium"]) if img["medium"] else None
        if p is None or not os.path.isfile(p):
            raise HTTPException(404, "no copy of this picture is kept")
        turns = int(img.get("rotation") or 0)
        p = upright(p, turns, os.path.join(faces_dir(), "upright", f"{image_id}_{turns}_{os.stat(p).st_mtime_ns}.webp"))
        return FileResponse(
            p, media_type="image/webp", headers={"Cache-Control": "no-cache"}
        )  # revalidated: a turn leaves the URL as it was for other callers

    def _forget_turned(image_id: int, face_ids) -> None:
        _invalidate_face_crops({int(f) for f in face_ids})
        for name in glob.glob(os.path.join(faces_dir(), "upright", f"{int(image_id)}_*")):
            with contextlib.suppress(OSError):
                os.remove(name)

    @app.put("/api/faces/images/{image_id:int}/rotation")
    def put_image_rotation(image_id: int, b: RotationIn):
        """Say how many quarter turns clockwise make this picture upright (on top of its EXIF turn); previews and every face's crop follow. 0: it is upright."""
        if b.turns is None:
            raise HTTPException(400, "turns is 0, 1, 2 or 3")
        try:
            fids = fs.set_rotation(image_id, b.turns, source=b.source)
        except NotFound as e:
            raise HTTPException(404, str(e)) from None
        except ValueError as e:
            bad(e)
        _forget_turned(image_id, fids)
        return fs.image(image_id)

    @app.put("/api/faces/{face_id:int}/rotation")
    def put_face_rotation(face_id: int, b: RotationIn):
        """Turn one face upright without its picture (a person lying down in an upright picture); null follows the picture again."""
        if b.source != "human":
            raise HTTPException(400, "a face is turned by a person (source human) for now")
        try:
            fs.set_face_rotation(face_id, b.turns)
        except NotFound as e:
            raise HTTPException(404, str(e)) from None
        except ValueError as e:
            bad(e)
        _invalidate_face_crops({int(face_id)})
        return fs.face(face_id)

    def delete(ids=None, app_name=None, tag=None, dry_run=True):
        try:
            out: dict[str, Any] = fs.delete_images(ids=ids, app=app_name, tag=tag, dry_run=dry_run)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        media = out.pop("media")
        deleted_fids = out.pop("face_ids", ())
        if out["deleted"]:
            root = os.path.realpath(faces_dir())
            for m in media:
                p = os.path.realpath(os.path.join(settings.data_dir(), m))
                if p.startswith(root + os.sep) and os.path.isfile(p):
                    os.remove(p)
            _invalidate_face_crops(deleted_fids)
        return out

    @app.delete("/api/faces/images/{image_id:int}")
    def delete_image(image_id: int):
        fs.image(image_id)  # 404 when there is no such picture
        return delete(ids=[image_id], dry_run=False)

    @app.post("/api/faces/images/delete")
    def delete_images(b: DeleteIn):
        return delete(b.ids, b.app, b.tag, b.dry_run)

    @app.get("/api/faces/tags")
    def get_tags():
        return dict(items=fs.tags())

    @app.put("/api/faces/tags/{tag}")
    def put_tag(tag: str, b: TagIn):
        try:
            return fs.set_tag(tag, b.opt_in, b.note, b.share_named)
        except ValueError as e:
            bad(e)

    @app.get("/api/faces/{face_id:int}")
    def get_face(face_id: int):
        return fs.face(face_id)

    _CROP_HEADERS = {"Cache-Control": "public, max-age=3600, stale-while-revalidate=86400"}

    def _crop_fast_path(face_id: int, px: int, pad: float) -> tuple[str, int, float]:
        px_c = max(32, min(int(px), 1024))
        pad_c = round(min(max(float(pad), 1.0), 4.0), 2)
        name = f"{int(face_id)}_{px_c}.webp" if pad_c == 1.6 else f"{int(face_id)}_{px_c}_{pad_c:.2f}.webp"
        return os.path.join(faces_dir(), "crops", "by-face", name), px_c, pad_c

    def _serve_crop(face_id: int, px: int = 160, pad: float = 1.6):
        """Serve a face's crop with a zero-DB deterministic cache path (`faces/crops/by-face/{id}_{px}.webp`).
        For small thumbnails (`px <= 256`), cuts from the 1600 px WebP `medium` copy first (20-30x faster than
        decoding full-res HEIC/RAW/JPEG originals), falling back to the original if `medium` is missing."""
        fast_path, px_c, pad_c = _crop_fast_path(face_id, px, pad)
        if os.path.isfile(fast_path):
            return FileResponse(fast_path, media_type="image/webp", headers=_CROP_HEADERS)

        from strata_python import images

        info: dict[str, Any] = fs.image_for_face(face_id)
        cache = os.path.join(faces_dir(), "crops")
        x0, y0, x1, y1 = (float(v) for v in info["box"])
        src, box = info["path"], (x0, y0, x1, y1)

        def _from_medium() -> str:
            if not info["medium"]:
                raise OSError("no medium copy")
            med = os.path.join(settings.data_dir(), info["medium"])
            if not os.path.isfile(med):
                raise OSError("medium copy missing")
            k = 1.0
            if info["width"] and info["height"]:
                from PIL import Image

                with Image.open(med) as im:
                    k = im.width / info["width"]
            return images.crop(med, (x0 * k, y0 * k, x1 * k, y1 * k), px_c, cache_dir=cache, pad=pad_c)

        def _from_original() -> str:
            if not (src and os.path.isfile(src)):
                raise OSError("original not here")
            return images.crop(src, box, px_c, cache_dir=cache, pad=pad_c)

        order = (_from_medium, _from_original) if px_c <= 256 else (_from_original, _from_medium)
        out = None
        last_err: Exception | None = None
        for fn in order:
            try:
                out = fn()
                break
            except (OSError, ValueError, SyntaxError) as e:
                last_err = e
        if out is None:
            if not info["medium"] and not (src and os.path.isfile(src)):
                raise HTTPException(404, "neither the picture nor a copy of it is here") from None
            raise HTTPException(404, f"cannot cut this face: {last_err}") from None

        os.makedirs(os.path.dirname(fast_path), exist_ok=True)
        tmp = f"{fast_path}.part.{threading.get_ident()}"
        try:
            if (
                upright(out, int(info.get("turn") or 0), tmp) == out
            ):  # a face on its side is turned upright as it is cached
                shutil.copyfile(out, tmp)
            os.replace(tmp, fast_path)
            return FileResponse(fast_path, media_type="image/webp", headers=_CROP_HEADERS)
        except OSError:
            if info.get("turn"):  # never hand out the unturned crop with a long cache
                raise HTTPException(503, "cannot turn this face upright just now") from None
            return FileResponse(out, media_type="image/webp", headers=_CROP_HEADERS)

    @app.get("/api/faces/crops/{face_id:int}_{px:int}.webp")
    def get_crop_static(face_id: int, px: int):
        return _serve_crop(face_id, px, 1.6)

    @app.get("/api/faces/{face_id:int}/crop")
    def get_crop(face_id: int, px: int = 160, pad: float = 1.6):
        return _serve_crop(face_id, px, pad)

    def query_vector(b, model):
        if b.face_id is not None:
            return fs.embedding(b.face_id, model), [b.face_id]
        if b.embedding is not None:
            return b.embedding, []
        if b.path:
            if not os.path.isfile(b.path):
                raise ValueError(f"no such picture: {b.path!r}")
            r, _, _ = detect(b.path, b.app, "high", None, model)
            faces = [f for f in r.get("faces") or [] if f.get("embedding")]
            if not faces:
                raise ValueError("no face found in that picture")
            big = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
            return big["embedding"], []
        raise ValueError("give face_id, embedding or path")

    @app.post("/api/faces/search")
    def post_search(b: SearchIn):
        try:
            model = b.model or role_model(None, b.app)[0]
            v, exclude = query_vector(b, model)
            hits = fs.search(
                v,
                model,
                k=b.k,
                tags=b.tags,
                include=b.include,
                named=b.named,
                max_distance=b.max_distance,
                exclude=exclude,
            )
        except ValueError as e:
            bad(e)
        return dict(model=model, hits=hits)

    def identify_picture(path, b):
        model = b.model or role_model(None, b.app)[0]
        r, _, _ = detect(path, b.app, "high", None, model)
        faces = []
        for f in r.get("faces") or []:
            if not f.get("embedding"):
                continue
            people = fs.identify(
                f["embedding"],
                model,
                k=b.k,
                max_distance=b.max_distance if b.max_distance is not None else IDENTIFY_MAX_DISTANCE,
                tags=b.tags,
                include=b.include,
            )
            faces.append(dict(box=f.get("bbox"), det_score=f.get("det_score"), people=people))
        return dict(model=model, width=r.get("width"), height=r.get("height"), faces=faces)

    @app.post("/api/faces/identify")
    async def post_identify(request: Request, app_name: str = Query("faces-web", alias="app")):
        """Who is in a picture: each face found, with the confirmed people it looks like (none: unknown). Send JSON with a `path` on the
        server, or the picture itself as the request body (any image type; `app` in the query)."""
        import tempfile

        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        try:
            if ctype in ("", "application/json"):
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("send a JSON object with app and path")
                b = IdentifyIn(**body)
                if not os.path.isfile(b.path):
                    raise ValueError(f"no such picture: {b.path!r}")
                return await run_in_threadpool(identify_picture, b.path, b)
            data = await request.body()
            if not data or len(data) > 40 * 1024 * 1024:
                raise ValueError("send a picture of up to 40 MB")
            b = IdentifyIn(app=app_name, path="")
            with tempfile.TemporaryDirectory(prefix="identify-") as d:
                p = os.path.join(d, "picture")
                with open(p, "wb") as fh:
                    fh.write(data)
                return await run_in_threadpool(identify_picture, p, b)
        except ValueError as e:
            bad(e)

    @app.get("/api/faces/changes")
    def get_changes(
        since: int = 0,
        limit: int = 500,
        app_name: str | None = Query(None, alias="app"),
        status: str | None = None,
        undone_since: float | None = None,
    ):
        if status is not None and status not in STATUSES:
            raise HTTPException(400, f"status is one of {', '.join(STATUSES)}")
        return fs.changes(since, limit=limit, app=app_name, status=status, undone_since=undone_since)

    @app.post("/api/faces/cluster")
    def post_cluster(b: ClusterIn):
        model = b.model or role_model(None, b.app)[0]
        return dict(
            model=model,
            clusters=fs.cluster(
                model,
                tags=b.tags,
                include=b.include,
                threshold=b.threshold,
                min_size=b.min_size,
                limit=b.limit,
                min_score=b.min_score,
                suggested=b.suggested,
            ),
        )

    @app.post("/api/faces/group-tracks")
    def post_group_tracks(b: GroupTracksIn):
        model = b.model or role_model(None, b.app)[0]
        try:
            found = fs.group_tracks(
                model,
                [t.model_dump() for t in b.tracks],
                apart=b.apart,
                threshold=b.threshold,
                tags=b.tags,
                include=b.include,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return dict(model=model, **found)

    @app.post("/api/faces/assign")
    def post_assign(b: AssignIn):
        try:
            batch = fs.assign(b.face_ids, b.identity_id, b.app, b.status, b.source, b.confidence, b.note)
        except ValueError as e:
            bad(e)
        if b.identity_id is not None and b.status in ("confirmed", "rejected"):
            schedule_suggest(b.identity_id)
        return dict(batch=batch)

    @app.post("/api/faces/embeddings")
    def post_embeddings(b: EmbeddingsIn):
        try:
            return fs.save_embeddings(
                model=b.model,
                items=[it.model_dump() for it in b.items],
                settings_hash=b.settings_hash,
            )
        except ValueError as e:
            bad(e)

    @app.post("/api/faces/ages")
    def post_face_ages(b: FaceAgesIn):
        try:
            saved = fs.set_face_ages([it.model_dump() for it in b.items], app=b.app)
        except ValueError as e:
            bad(e)
        return dict(saved=saved)

    def _resolve_face_crop_item(row: dict[str, Any]) -> dict[str, Any] | None:
        orig = row["path"] if row["path"] and os.path.isfile(row["path"]) else None
        # Fall back to the 1600 px WebP medium copy for HEIC/RAW originals or missing originals.
        orig_ok = orig is not None and os.path.splitext(orig)[1].lower() in PILLOW_EXTS
        src = orig if orig_ok else None
        if src is None and row["medium"]:
            cand = os.path.join(settings.data_dir(), row["medium"])
            if os.path.isfile(cand):
                src = cand
        if src is None and orig is not None:
            src = orig
        if src is None:
            return None
        use_orig = src == row["path"]
        scale = 1.0
        if not use_orig:
            orig_w = int(row.get("width") or 0)
            med_w, _ = picture_size(src)
            if orig_w <= 0 or med_w <= 0:
                return None
            scale = med_w / orig_w
        it: dict[str, Any] = dict(path=src)
        if row["kps"]:
            it["kps"] = [[float(p[0]) * scale, float(p[1]) * scale] for p in row["kps"]]
        if row["box"]:
            it["box"] = [float(v) * scale for v in row["box"]]
        return it

    @app.post("/api/faces/estimate-ages")
    def post_estimate_ages(b: EstimateAgesIn):
        try:
            m = s.registry.resolve(b.role, b.model, b.app)
        except ValueError as e:
            bad(e)
        todo = fs.faces_missing_age(
            identity_id=b.identity_id,
            face_ids=b.face_ids,
            status=b.status,
            include_dated=b.include_dated,
            force=b.force,
            limit=b.limit,
        )
        if b.dry_run or not todo:
            return dict(model=m.key, pending=len(todo), saved=0, skipped=0, dry_run=b.dry_run)
        saved = skipped = 0
        batch_size = max(1, min(int(b.batch_size), 200))
        tta = max(1, min(int(b.tta), 5))
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            req_items = []
            valid_faces = []
            for row in chunk:
                it = _resolve_face_crop_item(row)
                if it is None:
                    skipped += 1
                    continue
                req_items.append(it)
                valid_faces.append(row["face_id"])
            if not req_items:
                continue
            j = s.submit(b.role, dict(items=req_items, tta=tta), b.app, "low", m.key)
            end = time.monotonic() + INDEX_TIMEOUT_S
            while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end:
                time.sleep(0.05)
                j = s.store.get(j["id"])
            if j["status"] != "done":
                raise HTTPException(502, j.get("error") or f"{b.role} job {j['status']}")
            res = (j.get("result") or {}).get("items") or []
            if len(res) != len(valid_faces):
                raise HTTPException(502, f"{b.role} returned {len(res)} items for {len(valid_faces)} faces")
            to_save = []
            for fid, r in zip(valid_faces, res, strict=True):
                age_val = max(0.0, min(120.0, float(r["age"])))
                to_save.append(dict(face_id=fid, age_years=round(age_val, 2), source="model", model=m.key))
            saved += fs.set_face_ages(to_save, app=b.app)
        return dict(model=m.key, pending=len(todo), saved=saved, skipped=skipped, dry_run=False)

    @app.post("/api/faces/backfill-embeddings")
    def post_backfill_embeddings(b: BackfillIn):
        try:
            m = s.registry.resolve(b.role, b.model, b.app)
        except ValueError as e:
            bad(e)
        todo = fs.faces_missing_embedding(m.key, status=b.status, after=b.after, limit=b.limit)
        next_after = todo[-1]["face_id"] if todo else None
        if b.dry_run or not todo:
            return dict(model=m.key, pending=len(todo), saved=0, skipped=0, next_after=next_after, dry_run=b.dry_run)
        saved = skipped = 0
        batch_size = max(1, min(int(b.batch_size), 500))
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            req_items = []
            valid_faces = []
            for row in chunk:
                it = _resolve_face_crop_item(row)
                if it is None:
                    skipped += 1
                    continue
                req_items.append(it)
                valid_faces.append(row["face_id"])
            if not req_items:
                continue
            j = s.submit(b.role, dict(items=req_items), b.app, "low", m.key)
            end = time.monotonic() + INDEX_TIMEOUT_S
            while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end:
                time.sleep(0.05)
                j = s.store.get(j["id"])
            if j["status"] != "done":
                raise HTTPException(502, j.get("error") or f"{b.role} job {j['status']}")
            res = (j.get("result") or {}).get("items") or []
            if len(res) != len(valid_faces):
                raise HTTPException(502, f"{b.role} returned {len(res)} items for {len(valid_faces)} faces")
            to_save = [
                dict(face_id=fid, embedding=r["embedding"], norm=r.get("norm"))
                for fid, r in zip(valid_faces, res, strict=True)
            ]
            saved += fs.save_embeddings(model=m.key, items=to_save, settings_hash=m.settings_hash)["saved"]
        return dict(model=m.key, pending=len(todo), saved=saved, skipped=skipped, next_after=next_after, dry_run=False)

    @app.post("/api/faces/batches/{batch_id:int}/undo")
    def post_undo(batch_id: int):
        try:
            return fs.undo(batch_id)
        except ValueError as e:
            bad(e)

    @app.post("/api/faces/hints", status_code=201)
    def post_hints(b: HintsIn):
        try:
            return fs.add_hints(b.app, b.hints, b.note)
        except ValueError as e:
            bad(e)

    @app.get("/api/faces/hints")
    def get_hints(
        app_name: str = Query(..., alias="app"),
        image_id: int | None = None,
        app_ref: str | None = None,
        limit: int = 500,
    ):
        return dict(items=fs.hints(app_name, image_id, app_ref, limit))

    @app.post("/api/faces/propose")
    def post_propose(b: ProposeIn):
        model = b.model or role_model(None, b.app)[0]
        params = {
            k: v
            for k, v in b.model_dump(
                include={"min_seeds", "min_purity", "max_distance", "margin", "min_score", "group_share", "group_min"}
            ).items()
            if v is not None
        }
        params.setdefault("min_seeds", HINT_RUN_MIN_SEEDS)
        params.setdefault("min_purity", HINT_RUN_MIN_PURITY)
        try:
            return fs.propose(
                b.app,
                model,
                dry_run=b.dry_run,
                groups=b.groups,
                tags=b.tags,
                include=b.include,
                limit=b.limit,
                **params,
            )
        except (ValueError, TypeError) as e:
            bad(e)

    @app.post("/api/faces/suggest")
    def post_suggest(b: SuggestIn):
        model = b.model or role_model(None, b.app)[0]
        try:
            return fs.refresh_suggestions(
                model,
                identity_id=b.identity_id,
                app=b.app,
                dry_run=b.dry_run,
                include_hints=b.include_hints,
                max_distance=b.max_distance,
                margin=b.margin,
                min_confirmed=b.min_confirmed,
                max_per_person=b.max_per_person,
                tags=b.tags,
                include=b.include,
            )
        except (ValueError, TypeError) as e:
            bad(e)

    @app.get("/api/identities")
    def get_identities(
        app_name: str | None = Query(None, alias="app"),
        q: str | None = None,
        app_ref: str | None = None,
        limit: int = 200,
        tag: str | None = None,
    ):
        return dict(items=fs.identities(app_name, q, app_ref, limit, tag=tag))

    @app.post("/api/identities", status_code=201)
    def post_identity(b: IdentityIn):
        try:
            return fs.create_identity(b.name, b.fields, b.app, b.app_fields, b.app_ref)
        except ValueError as e:
            bad(e)

    @app.get("/api/identities/merge-suggestions")
    def get_suggestions(limit: int = 50, model: str | None = None):
        model = model or role_model()[0]
        return dict(model=model, items=fs.merge_suggestions(model, limit))

    @app.post("/api/identities/not-same")
    def post_not_same(b: NotSameIn):
        try:
            return fs.not_same(b.a, b.b)
        except ValueError as e:
            bad(e)

    @app.get("/api/identities/{identity_id:int}")
    def get_identity(identity_id: int, app_name: str | None = Query(None, alias="app")):
        return fs.identity(identity_id, app_name)

    @app.patch("/api/identities/{identity_id:int}")
    def patch_identity(identity_id: int, b: IdentityPatch):
        try:
            return fs.update_identity(identity_id, b.name, b.fields)
        except ValueError as e:
            bad(e)

    @app.put("/api/identities/{identity_id:int}/apps/{app_name}")
    def put_app_fields(identity_id: int, app_name: str, b: AppFieldsIn):
        try:
            return fs.set_app_fields(identity_id, app_name, b.fields, b.app_ref)
        except ValueError as e:
            bad(e)

    @app.get("/api/identities/{identity_id:int}/faces")
    def get_identity_faces(identity_id: int, status: str = "confirmed", limit: int = 500, offset: int = 0):
        return dict(items=fs.faces_of(identity_id, status, limit, offset))

    @app.post("/api/identities/{identity_id:int}/references")
    def post_identity_references(identity_id: int, b: ReferencesIn):
        from stratamodels.faces import select as face_select

        if b.strategy not in ("d17", "nearest_date", "farthest_point"):
            bad(f"unknown strategy {b.strategy!r}")
        if b.k < 0 or b.k > 50:
            bad("k must be in [0, 50]")
        return face_select.select_references(
            fs,
            identity_id,
            target_taken_at=b.target_taken_at,
            k=b.k,
            max_age_gap_years=b.max_age_gap_years,
            min_iod_px=b.min_iod_px,
            min_norm=b.min_norm,
            exclude_image_ids=b.exclude_image_ids,
            exclude_refs=b.exclude_refs,
            exclude_day_window_s=b.exclude_day_window_s,
            tags=b.tags,
            include=b.include,
            strategy=b.strategy,
        )

    @app.get("/api/identities/{identity_id:int}/review")
    def get_review(
        identity_id: int,
        limit: int = 48,
        model: str | None = None,
        min_likeness: float | None = None,
        tag: str | None = None,
    ):
        return fs.review(identity_id, model or role_model()[0], limit, min_likeness=min_likeness, tag=tag)

    @app.get("/api/identities/{identity_id:int}/together")
    def get_together(identity_id: int, limit: int = 12):
        return fs.together(identity_id, limit)

    @app.get("/api/identities/{identity_id:int}/check")
    def get_check(identity_id: int, limit: int = 48, model: str | None = None, min_distance: float | None = None):
        return fs.check(
            identity_id,
            model or role_model()[0],
            limit,
            **({} if min_distance is None else {"min_distance": min_distance}),
        )

    @app.post("/api/identities/{identity_id:int}/montage-set")
    def post_montage_set(identity_id: int, b: MontageIn):
        from strata_python import montage as strata_montage

        from stratamodels.faces import montage as face_montage

        def crop_path(face_id: int) -> str | None:
            try:
                r = _serve_crop(face_id, 160)
            except HTTPException:
                return None
            return getattr(r, "path", None)

        try:
            return face_montage.select(
                fs,
                identity_id,
                n=b.n,
                start=b.start,
                end=b.end,
                use_ages=b.use_ages,
                target=strata_montage.Target(b.width, b.height, b.eye_x, b.eye_y, b.iod),
                tolerance_years=b.tolerance_years,
                iters=b.iters,
                seed=b.seed,
                measure_light=b.measure_light,
                crop_path=crop_path,
                medium_px=MEDIUM_PX,
            )
        except NotFound as e:
            raise HTTPException(404, str(e)) from None
        except ValueError as e:
            bad(e)

    @app.post("/api/identities/{identity_id:int}/merge")
    def post_merge(identity_id: int, b: MergeIn):
        try:
            res = fs.merge(identity_id, b.into, b.app)
        except ValueError as e:
            bad(e)
        schedule_suggest(b.into)
        return res

    @app.post("/api/identities/{identity_id:int}/unmerge")
    def post_unmerge(identity_id: int):
        return fs.unmerge(identity_id)

    @app.post("/api/identities/{identity_id:int}/estimate-birth-date")
    def post_estimate_birth_date(identity_id: int, b: EstimateBirthDateIn):
        import datetime
        import statistics

        ident = fs.identity(identity_id)
        fields = dict(ident.get("fields") or {})
        existing_dob = fields.get("birth_date")
        existing_src = fields.get("birth_source")
        if existing_dob and not b.force and existing_src != "inferred":
            return dict(
                identity_id=identity_id,
                birth_date=existing_dob,
                birth_precision=fields.get("birth_precision"),
                birth_source=existing_src,
                n_faces=0,
                saved=False,
                skipped=True,
            )

        max_n = max(1, min(int(b.max_faces), 32))
        dated: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = fs.faces_of(identity_id, status="confirmed", limit=500, offset=offset)
            if not page:
                break
            dated.extend(f for f in page if f.get("taken_at") is not None)
            if len(dated) >= max_n or len(page) < 500:
                break
            offset += len(page)
        dated.sort(key=lambda f: float(f.get("det_score") or 0.0), reverse=True)
        chosen = dated[:max_n]
        if not chosen:
            return dict(
                identity_id=identity_id,
                birth_date=existing_dob,
                birth_precision=fields.get("birth_precision"),
                birth_source=existing_src,
                n_faces=0,
                saved=False,
                skipped=True,
            )

        birth_ts_samples: list[float] = []
        new_age_items: list[dict[str, Any]] = []
        job_errors: list[str] = []
        img_cache: dict[int, dict[str, Any]] = {}
        sec_per_year = 365.2425 * 86400.0

        for f in chosen:
            taken_at = float(f["taken_at"])
            est_age = f.get("age_years")
            if est_age is None:
                iid = int(f["image_id"])
                if iid not in img_cache:
                    img_cache[iid] = fs.image(iid)
                img = img_cache[iid]
                orig = img.get("path") if img.get("path") and os.path.isfile(str(img["path"])) else None
                orig_ok = orig is not None and os.path.splitext(str(orig))[1].lower() in PILLOW_EXTS
                src = str(orig) if orig_ok else None
                if src is None and img.get("medium"):
                    cand = os.path.join(settings.data_dir(), str(img["medium"]))
                    if os.path.isfile(cand):
                        src = cand
                if src is None and orig is not None:
                    src = str(orig)
                if src is None:
                    continue
                scale = 1.0
                if src != img.get("path"):
                    orig_w = int(img.get("width") or 0)
                    med_w, _ = picture_size(src)
                    if orig_w <= 0 or med_w <= 0:
                        continue
                    scale = med_w / orig_w
                params: dict[str, Any] = dict(path=src)
                if f.get("box"):
                    params["box"] = [float(v) * scale for v in f["box"]]
                if f.get("kps"):
                    params["kps"] = [[float(p[0]) * scale, float(p[1]) * scale] for p in f["kps"]]
                j = s.submit("face-age", params, b.app, "high", b.model)
                end = time.monotonic() + INDEX_TIMEOUT_S
                while j["status"] not in ("done", "failed", "cancelled") and time.monotonic() < end:
                    time.sleep(0.05)
                    j = s.store.get(j["id"])
                if j["status"] != "done":
                    job_errors.append(str(j.get("error") or f"face-age job {j['status']}"))
                    continue
                res = j.get("result") or {}
                if res.get("age") is None:
                    continue
                est_age = float(res["age"])
                new_age_items.append(
                    dict(
                        face_id=int(f["id"]),
                        age_years=round(est_age, 2),
                        source="model",
                        model=str(res.get("model") or j.get("model") or "face-age"),
                    )
                )
            birth_ts_samples.append(taken_at - float(est_age) * sec_per_year)

        if new_age_items:
            fs.set_face_ages(new_age_items, app=b.app)

        if not birth_ts_samples:
            if job_errors:
                raise HTTPException(502, job_errors[0])
            return dict(
                identity_id=identity_id,
                birth_date=existing_dob,
                birth_precision=fields.get("birth_precision"),
                birth_source=existing_src,
                n_faces=0,
                saved=False,
                skipped=True,
            )

        med_birth_ts = float(statistics.median(birth_ts_samples))
        epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)
        est_year = (epoch + datetime.timedelta(seconds=med_birth_ts)).year
        cur_year = datetime.datetime.now(tz=datetime.UTC).year
        est_year = max(1850, min(cur_year, est_year))
        birth_date = str(est_year)
        saved = False
        if b.save:
            # Re-read the identity right before saving so concurrent human edits are never overwritten.
            latest_fields = dict(fs.identity(identity_id).get("fields") or {})
            latest_dob = latest_fields.get("birth_date")
            latest_src = latest_fields.get("birth_source")
            if latest_dob and not b.force and latest_src != "inferred":
                return dict(
                    identity_id=identity_id,
                    birth_date=latest_dob,
                    birth_precision=latest_fields.get("birth_precision"),
                    birth_source=latest_src,
                    n_faces=len(birth_ts_samples),
                    saved=False,
                    skipped=True,
                )
            updated_fields = {
                **latest_fields,
                "birth_date": birth_date,
                "birth_precision": "circa",
                "birth_source": "inferred",
            }
            try:
                fs.update_identity(identity_id, fields=updated_fields)
            except ValueError:
                return dict(
                    identity_id=identity_id,
                    birth_date=latest_dob,
                    birth_precision=latest_fields.get("birth_precision"),
                    birth_source=latest_src,
                    n_faces=len(birth_ts_samples),
                    saved=False,
                    skipped=True,
                )
            saved = True

        return dict(
            identity_id=identity_id,
            birth_date=birth_date,
            birth_precision="circa",
            birth_source="inferred",
            n_faces=len(birth_ts_samples),
            saved=saved,
            skipped=False,
        )

    @app.get("/api/identities/{identity_id:int}/reference-packs")
    def get_reference_packs(identity_id: int):
        from stratamodels.faces import packs as face_packs

        fs.identity(identity_id)
        return dict(items=face_packs.list_packs(identity_id, s.store))

    @app.post("/api/identities/{identity_id:int}/reference-packs", status_code=201)
    def post_reference_pack(identity_id: int, b: ReferencePackCreateIn):
        from stratamodels.faces import packs as face_packs

        try:
            return face_packs.create_pack(
                fs,
                s,
                identity_id,
                target_age=b.target_age,
                gender=b.gender,
                poses=b.poses,
                seed=b.seed,
                controlnet_scale=b.controlnet_scale,
                steps=b.steps,
                model=b.model,
            )
        except ValueError as e:
            bad(e)

    @app.patch("/api/identities/{identity_id:int}/reference-packs/{pack_id}")
    def patch_reference_pack(identity_id: int, pack_id: str, b: ReferencePackPatchIn):
        from stratamodels.faces import packs as face_packs

        try:
            return face_packs.patch_pack(identity_id, pack_id, s.store, pinned=b.pinned)
        except ValueError as e:
            bad(e)
        except KeyError as e:
            raise HTTPException(404, str(e)) from None

    @app.post("/api/identities/{identity_id:int}/reference-packs/{pack_id}/regenerate")
    def post_regenerate_pack_slot(identity_id: int, pack_id: str, b: ReferencePackRegenerateIn):
        from stratamodels.faces import packs as face_packs

        try:
            return face_packs.regenerate_slot(fs, s, identity_id, pack_id, pose=b.pose, seed=b.seed)
        except ValueError as e:
            bad(e)
        except KeyError as e:
            raise HTTPException(404, str(e)) from None

    @app.delete("/api/identities/{identity_id:int}/reference-packs/{pack_id}")
    def delete_reference_pack(identity_id: int, pack_id: str):
        from stratamodels.faces import packs as face_packs

        try:
            deleted = face_packs.delete_pack(identity_id, pack_id, scheduler=s)
        except ValueError as e:
            bad(e)
        if not deleted:
            raise HTTPException(404, f"reference pack {pack_id!r} not found")
        return dict(deleted=True)

    @app.get("/api/identities/{identity_id:int}/reference-packs/{pack_id}/images/{pose}")
    def get_reference_pack_image(identity_id: int, pack_id: str, pose: str, variant: str = "portrait"):
        from stratamodels.faces import packs as face_packs

        try:
            path = face_packs.slot_image_path(identity_id, pack_id, pose, variant=variant)
        except ValueError as e:
            bad(e)
        except KeyError as e:
            raise HTTPException(404, str(e)) from None
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    return fs
