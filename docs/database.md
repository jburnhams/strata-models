# The database

strata-models keeps everything it decides and does in its schema, `stratamodels`, of the shared `omarchy` PostgreSQL database, through the
`strata_python.db` (the `[db]` extra of [strata-python](https://github.com/jburnhams/strata-python), which replaced the git-pinned `omarchy-db` on
2026-11-14 with the same naming convention, so no revision drifts): models in `src/stratamodels/db/models.py`, Alembic revisions in `migrations/`
(`strata-db revision`, `strata-db check` on SQLite and Postgres), migrated by the service at start.

**Service environment.** A real Postgres is opt-in: the service unit sets `STRATA_DB_LIVE=1` and `STRATA_DB_DATABASE` (the shared database's
name; strata-python is public, so it has no built-in name). Without them the service refuses to start rather than guess. `STRATA_DB_URL` or
`STRATAMODELS_DATABASE_URL` point it anywhere else (a path means SQLite).

| Area | Tables | Filled by |
|---|---|---|
| Registry | `models`, `roles`, `model_roles` | `registry.seed` from `models.toml` at start; edits from `PUT /api/roles/{key}`, `PUT /api/models/{key}`, `strata-models role` |
| Config | `settings` | `settings.bind` at start (copies `~/.strata-models/settings.json` into an empty table); `PUT /api/settings`, `strata-models set` |
| Preferences | `preferences` | an app's own model and default params for a role: `PUT/DELETE /api/preferences/{app}/{role}`, `strata-models prefer` |
| Requests | `jobs`, `results`, `files` | the scheduler: every run and lease (a run with the load options and `settings_hash` it started with), each run's output (dropped after a week), the paths a job read or wrote (never the bytes) |
| Evals | `eval_datasets`, `eval_items`, `eval_experiments`, `eval_candidates`, `eval_results`, `eval_judgments` (people's, and model judges' with `judge` set), `eval_summaries` | spec TOMLs and dataset JSONLs imported when new or changed; `PUT /api/evals/{name}/spec`; runs and the Judge tab; `eval_summaries` worked out in the background after runs, judgments, spec edits and at start |
| Faces | `face_images`, `face_image_tags`, `face_tags`, `faces`, `face_embeddings` (pgvector `public.vector(512)`, HNSW cosine index), `identities`, `identity_app_metadata`, `face_batches`, `face_assignments`, `face_hints`, `identity_not_same` | every app's indexed pictures (`POST /api/faces/images`), the people in them and the decisions about them: see [Faces](#faces) |

**Files are seeds.** `models.toml`, `evals/specs/*.toml` and the dataset `.jsonl` files are imported when they are new or changed. A row edited
here (`edited`) is no longer overwritten by its file: the choice made here stands. `strata-models seed --follow role:KEY` (or
`POST /api/registry/seed?follow=role:KEY`) hands a row back to its file. So a pull request that adds a model or an experiment still takes effect
at the next start.

**Never against the live database from a branch.** Tests pin `STRATAMODELS_DATABASE_URL` to a temporary SQLite file (`strata_env` in `pyproject.toml`), and strata-python's guard refuses a real Postgres during tests. The CLI
only creates the tables of an empty database and refuses one at another revision (`Store.connect(migrate='new')`); only the service migrates, at
start, so the live schema changes when matching code is deployed.

## Faces

One face store for every app (design, survey and decisions: the face database proposal of 2026-11-25). Code: `faces/store.py` (the store),
`faces/api.py` (the routes, listed in its docstring); apps call it through `strata_python.clients.faces`.

- **A picture** (`face_images`) is one per `app` + `ref` (the app's own id), with the path or URL of the original, optional capture metadata
  (`capture_type`: `born_digital`, `scan_print`, `scan_negative`, `rephotographed`, `video_frame`, `derivative`, `generated`; `taken_at`
  with `taken_precision` and `taken_source`), and `medium`, a 1600 px WebP copy kept under the data folder so a face can still be shown in
  its picture when the original is out of reach. Crops are cut on demand and cached (`faces/crops`), from the original when it is readable,
  else from the copy.
  Any format strata-python's `images` reads is a picture: JPEG, PNG, WebP, AVIF, TIFF, HEIC/HEIF, JPEG XL and camera raw files
  (developed by LibRaw), always turned by their EXIF orientation, so `width` and `height` and every box are in the upright picture's pixels.
  Face responses also report computed native pixel geometry (`width_px`, `height_px`, `iod_px` from the eye landmarks).
- **Tags** (`face_image_tags`): every picture carries its app's name and any tags the app gave. A tag marked `opt_in` in `face_tags` (a sensitive
  set, such as a nursery's) is left out of every search and clustering unless the caller names it in `include`. With `share_named` (owner,
  2026-11-28) its faces a person confirmed for someone are still searched everywhere, so a family tape's named faces help recognise those
  people in other apps; its other faces stay out.
- **The bar** (owner, 2026-11-27): every face the detector finds is stored, but only faces at least `faces_min_score` (detector score,
  default 0.7) and `faces_min_px` (the shorter side of the box in the picture's pixels, default 40) are ever searched, clustered, reviewed,
  proposed or used for merge suggestions. Both are service settings (Settings page), read on every query, so a change applies at once and
  a lower bar brings stored faces back; no app filters tiny or doubtful faces itself. A clustering's `min_score` can only raise it.
  Faces a person already decided about stay on their person's page whatever the bar.
- **Sources:** every tag is a source (an app's name, or a tag it gave, such as a video eval's stills). `GET /api/identities?tag=` lists
  only people with faces there, counting those; `GET /api/identities/{id}/review?tag=` offers only that source's suggestions (scored
  against all the person's confirmed faces); `cluster`'s `tags` groups only its faces. The web app's Faces screens share one Source
  picker (`?source=`).
- **Deleting** (`DELETE /api/faces/images/{id}`, `POST /api/faces/images/delete {ids?, app?, tag?, dry_run}`): pictures go with their
  faces, embeddings, decisions and hints, and their kept copy when no other picture uses it (cached crops stay until the cache is cleared).
  The bulk form counts first (`dry_run` is the default) and says how many confirmed faces would go; it needs at least one of ids, app and
  tag, all of which must match. For pictures an eval or a trial put in, under their own app or tag.
- **Embeddings** (`face_embeddings`) are per face and model (with optional pre-normalisation feature `norm` for quality scoring such as
  AdaFace): indexing again with another model keeps the faces (matched by box overlap, IoU 0.5) and their decisions, and adds the new
  model's embedding; `FaceStore.save_embeddings` backfills another model by `face_id` without re-running detection. Searches compare only
  one model's embeddings.
- **People** (`identities`) are global; `fields` holds validated shared profile data (`birth_date`, `birth_precision`, `birth_source`,
  `death_date`, `death_precision`, `death_source`, `relatives` as `[{identity_id, relation}]`, `consent.allow_compose`) alongside any app-specific keys, and `identity_app_metadata` holds
  an app's own fields and its id for the person, which override the global fields when that app reads them. A merge points `merged_into` at
  the surviving person and is undone with an unmerge; nothing merges by itself: `merge-suggestions` ranks pairs whose centroids are close,
  minus pairs marked `identity_not_same`.
- **Decisions** (`face_assignments`) are append-only, grouped in `face_batches`; a face's newest decision whose batch is not undone wins, so any
  batch is undone in one step.
- **One global layer of decisions** (owner, 2026-11-26): a confirmation counts for every app, with its app kept as the source; there is no
  per-app confirmed layer.
- **Possible labels** (`face_hints`) are what an app knows before anyone picks a face: "these people are in this picture" (a Google Photos
  name tag: `face_id` empty) or "this face is this person" in the app's terms (bright-horizons' approved faces: `face_id` set). Each names the
  app's key for the person (`app_ref`, the same key as `identity_app_metadata.app_ref`) and how sure the app is (`possible`, or `confirmed`
  by a person in that app). Stored in `face_batches` of kind `hint`, so an import is undone in one step. Hints never decide a face.
- **Grouping a video's tracks** (`POST /api/faces/group-tracks`, `FaceStore.group_tracks`): an app sends a video's face tracks (from the
  `face-tracks` role: a key and the track's embedding each, and the pairs seen in the same frame as `apart`) and gets them grouped into
  people to name a group at a time: average linkage at the clustering threshold, never two tracks seen together in one group, each group
  with the known person most of the 10 confirmed faces nearest it (within 0.5, 60 %) are, as a suggestion. A track that names its
  stored stills (`faces`) and has none over the bar is answered in `hidden`, not grouped. Stateless: the app keeps its
  tracks and stores their stills as pictures when it wants them named (strata-reels does both).
- **Proposing** (`POST /api/faces/propose`, `FaceStore.propose`, planned in `faces/propose.py`) turns an app's hints into `suggested`
  decisions for a person to confirm: seeds are the faces that can only be one person (a face hint; the one face of a picture whose only
  hinted person is them; faces already confirmed for the global person their app_ref maps to), faces the detector scored under 0.7
  left out of everything; a person qualifies with 10+ seeds, 85 %+ of
  them within 0.5 of their centroid (the propose endpoint starts at 1 seed and no purity minimum, so every name with a seed is proposed for approval); in each of their hinted pictures the clearly closest face (within 0.5, 0.05 ahead of the next face and
  of any other hinted person) is suggested; with `groups`, an unnamed group mostly in one person's pictures is suggested whole. A person
  with no global person yet gets a new one named from the hint, mapped by app_ref. A dry run (the default) only counts; a real run is one
  `assign` batch (source `hint`), undone as one. Faces anyone already decided about are left alone, so a second run adds only what is new.
  Merge suggestions compare a person who has no confirmed face yet by their suggested faces.
  A person confirms suggestions on the person's page in the web app (Suggested: a page of 200 at a time, confirm the chosen or all, or
  "not this person", which records a rejection); `GET /api/identities` counts `suggested` beside `faces` (confirmed), and the Unnamed
  groups screen asks `cluster` with `suggested: false`, so a face waiting on a suggestion is not shown as unnamed.
  Thousands of suggestions for one person are reviewed in rounds (`GET /api/identities/{id}/review`): the most certain first, scored
  afresh on every call against the person's own confirmed faces once there are 3 (centre of their densest bunch), before that against
  the largest tight group (average linkage at 0.35) of their 2000 most confident suggestions; a suggestion nearer a face rejected for
  them than to that centre is left out. So each round confirmed makes the next one surer, with nothing to re-run.
  `min_likeness` (likeness = 1 - distance) returns every suggestion at least that alike at once (up to 10,000), and `counts` says how many
  there are at each likeness from 50 to 95 %; the web app switches to that once a person has more than 40 confirmed faces (default 70 %).
- **Who is this?** (`POST /api/faces/identify`, `FaceStore.identify`): the faces in one picture, each with the confirmed people it looks like. Body: JSON `{app, path, k=15, max_distance=0.5, tags, include, model}` for a picture on the server, or the picture itself (any image content type, `?app=`, up to 40 MB). Each person has `votes` (of the `k` nearest confirmed faces), `best` and `mean` distance; `people` is empty for a face nobody is close to. Read-only; the picture is not kept.
- **Change feed** (`GET /api/faces/changes?since=0&limit=500&app=&status=&undone_since=`, `FaceStore.changes`): decisions after `since`, oldest first, with `next` to carry on from (the last id, or `since` when nothing is new). Each: `id`, `face_id`, `image_id`, `image_app`/`image_ref` (the picture's key in the app that indexed it), `status`, `identity_id`, `app`, `source`, `confidence`, `at`, `batch_id`, `undone`. `undone_batches` lists batches undone at or after `undone_since`.
- **Together** (`GET /api/identities/{id}/together?limit=12`, `FaceStore.together`): the people confirmed in the same pictures as a person, most shared pictures first (`pictures`), with `of` the person's own pictures; merged people count as their survivor. Read-only.
- **Checking confirmations** (`GET /api/identities/{id}/check`, `FaceStore.check`): a person's confirmed faces ranked by how doubtful they are: far from the centre of the person's densest bunch (`distance`), or nearer another person's centre (`margin` > 0, `closer_to`). Only faces at least `min_distance` (0.6) from the centre, or nearer someone else, are answered (`doubtful` counts them all); read-only; needs 3 confirmed faces.
- **Rotation** (`face_images.rotation`, `rotation_source` human|auto, `faces.rotation`): quarter turns clockwise, on top of the EXIF turn (already applied when faces are found), that make a picture, or one face of it, upright; null is not checked, 0 checked. A face's own value wins, else its picture's (`turn` in `faces_of` rows). `PUT /api/faces/images/{id}/rotation` and `PUT /api/faces/{id}/rotation` set them (an `auto` answer never replaces a `human` one); the picture preview and every crop are then served upright, while boxes and landmarks stay in the picture as it was when the faces were found. **Finding them**: `faces/orientation.py` and `POST /api/faces/rotation/check` (candidates: every landmarked face lies the same quarter turn off upright by its eye line; confirmed by looking at the picture four ways with CLIP embeddings and a small head, `orientation.npz`; a clear turn is stored with `rotation_source` auto, an unclear one marks the picture checked with 0). Run at index time in the background unless `STRATA_FACES_AUTO_ROTATE=0`.
- **Montage set** (`POST /api/identities/{id}/montage-set`, `faces/montage.py`): the best N confirmed faces of a person between two dates (Unix times or `1999`, `1999-07`, `1999-07-04`) for a montage of aligned faces, chosen by `strata_python.montage`: one a day, ages spread evenly, large frontal faces with picture left after the eye-aligned cut, pose and light alike; a picture whose date the age model's stored estimates disagree with (or that has none) is not dropped but counted at the date its estimated age gives (needs a birth date) and scored as less reliably dated, so a reliably dated one is preferred; even coverage of the range outweighs the pictures' own scores (`WEIGHTS`), and the shortlist keeps the best of every stretch of the range so a sparse early year is not lost to a dense one. Each pick carries its `alignment` (scale, rotation, offset, coverage) and `source` (the original when readable, else the kept copy). Refused when `consent.allow_compose` is false. `start` and `end` are optional (left out: the earliest and latest date available); those picks say `dated_by: "age"` (`use_ages: false` leaves them out as before). Each pick has `rotate`, the quarter turns clockwise that bring the face upright from its eye line (a scan or picture on its side).
- **Montage set** (`POST /api/identities/{id}/montage-set`, `faces/montage.py`): the best N confirmed faces of a person between two dates (Unix times or `1999`, `1999-07`, `1999-07-04`) for a montage of aligned faces, chosen by `strata_python.montage`: one a day, ages spread evenly, large frontal faces with picture left after the eye-aligned cut, pose and light alike; a picture whose date the age model's stored estimates disagree with (or that has none) is not dropped but counted at the date its estimated age gives (needs a birth date) and scored as less reliably dated, so a reliably dated one is preferred; even coverage of the range outweighs the pictures' own scores (`WEIGHTS`), and the shortlist keeps the best of every stretch of the range so a sparse early year is not lost to a dense one. Each pick carries its `alignment` (scale, rotation, offset, coverage) and `source` (the original when readable, else the kept copy). Refused when `consent.allow_compose` is false. `start` and `end` are optional (left out: the earliest and latest date available); those picks say `dated_by: "age"` (`use_ages: false` leaves them out as before). Each pick has `rotate`, the stored quarter turns clockwise that bring the face upright (its own, else its picture's; see Rotation).
- **pgvector** lives in `public` and the service's connection searches only `stratamodels`, so the type, operator and operator class are
  schema-qualified (`strata_python.db.vectors`). SQLite (tests) keeps vectors as text and searches in Python.
