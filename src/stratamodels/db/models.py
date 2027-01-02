"""The service's tables in its schema (`stratamodels`) of the shared database. Times are epoch seconds (float): the same on SQLite and Postgres, and
what the web app formats anyway.

  registry      models, roles, model_roles (which roles a model may serve; a role's `model` is the one chosen for it)
  config        settings (the service's own: folders, VRAM reserve), preferences (an app's own choice of model or default params for a role)
  requests      jobs (every run and lease), results (a run's output, dropped after a week), files (paths a job read or wrote: never the bytes)
  spend         api_calls (every call to a cloud API, with its tokens and cost: what the budgets count), api_batches (calls sent as one batch)
  faces         face_images (+ face_image_tags, face_tags), faces, face_embeddings, identities (+ identity_app_metadata, identity_not_same),
                face_assignments, face_batches: one face store for every app (stratamodels.faces)
  evals         eval_datasets + eval_items, eval_experiments + eval_candidates, eval_results (cached outputs), eval_judgments (blind A/B choices, people's and model judges')

Files in the repository (models.toml, evals/specs/*.toml, dataset .jsonl files) are SEEDS: imported at start, and followed while the row has not
been edited here (`edited`); see registry.seed and evals.core."""

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column
from strata_python.db import make_base
from strata_python.db.vectors import Vector, hnsw_index

if (
    TYPE_CHECKING
):  # ty refuses a base whose type is `type[...]` (what make_base() is annotated to return): give it the class itself
    from strata_python.db.models import DataclassBase as Base
else:
    Base = make_base()


class Job(Base):
    """One request to the GPU: `kind` run (a model job for `role`) or lease (an app holding the GPU for its own kernels). The queue is the rows with
    status queued; history is everything else, kept so the web app can show who used the GPU, for what and how long."""

    __tablename__ = "jobs"
    __table_args__ = (sa.Index("ix_jobs_app_submit_key", "app", "submit_key", unique=True),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    kind: Mapped[str] = mapped_column(sa.String(16), index=True)  # run | lease
    app: Mapped[str] = mapped_column(sa.String(64), index=True)  # who asked: bright-horizons, strata-360, ...
    priority: Mapped[str] = mapped_column(
        sa.String(16)
    )  # high | normal | low (interactive or batch on rows from before 2026-11-14)
    status: Mapped[str] = mapped_column(
        sa.String(16), index=True
    )  # queued | running | done | failed | cancelled | expired
    submitted_at: Mapped[float]
    role: Mapped[str | None] = mapped_column(sa.String(64), default=None, index=True)
    model: Mapped[str | None] = mapped_column(sa.String(128), default=None)
    options: Mapped[dict | None] = mapped_column(
        sa.JSON, default=None
    )  # a run: the model's load options it ran with (models.toml's, merged with the job's own), recorded when it starts
    settings_hash: Mapped[str | None] = mapped_column(
        sa.String(16), default=None
    )  # a run: registry.settings_hash of the model as it ran (runtime, file, options); apps key their caches on it
    note: Mapped[str | None] = mapped_column(
        sa.String(300), default=None
    )  # a lease's reason ("arena build"), shown in the queue
    params: Mapped[dict | None] = mapped_column(sa.JSON, default=None)
    error: Mapped[str | None] = mapped_column(sa.Text, default=None)
    vram_gb: Mapped[float | None] = mapped_column(default=None)  # a lease: what the app said it needs
    ttl_s: Mapped[float | None] = mapped_column(default=None)  # a lease: expires this long after its last heartbeat
    started_at: Mapped[float | None] = mapped_column(default=None)
    finished_at: Mapped[float | None] = mapped_column(default=None)
    heartbeat_at: Mapped[float | None] = mapped_column(default=None)
    load_s: Mapped[float | None] = mapped_column(
        default=None
    )  # time spent loading the model for this job (0 when it was resident)
    run_s: Mapped[float | None] = mapped_column(default=None)
    submit_key: Mapped[str | None] = mapped_column(
        sa.String(200), default=None
    )  # the caller's own name for the submission: the same app and key again is this job, not a new one


class EvalResult(Base):
    """One model output for one eval item, keyed by everything that decides it (role, model, load options, the job's params, the item): the same
    candidate on the same item is never run twice, across experiments. Outputs are kept (they are what a report's examples and the judging page show)."""

    __tablename__ = "eval_results"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    key: Mapped[str] = mapped_column(sa.String(64), unique=True)
    dataset: Mapped[str] = mapped_column(sa.String(128), index=True)
    item_id: Mapped[str] = mapped_column(sa.String(256))
    role: Mapped[str] = mapped_column(sa.String(64))
    model: Mapped[str] = mapped_column(sa.String(128))
    created_at: Mapped[float]
    output: Mapped[dict | None] = mapped_column(sa.JSON, default=None)
    error: Mapped[str | None] = mapped_column(sa.Text, default=None)
    run_s: Mapped[float | None] = mapped_column(default=None)
    load_s: Mapped[float | None] = mapped_column(default=None)
    job_id: Mapped[int | None] = mapped_column(default=None)


class EvalJudgment(Base):
    """A person's blind choice between two candidates' outputs for one item (or a tie): what metrics cannot measure (is this transcript better,
    is this caption right). Analysed with Bradley-Terry. A model judge's verdict on the same pair is a row too, with `judge` set (evals.judges):
    kept beside people's to measure how far the judge agrees with them, never counted as a person's."""

    __tablename__ = "eval_judgments"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    experiment: Mapped[str] = mapped_column(sa.String(128), index=True)
    item_id: Mapped[str] = mapped_column(sa.String(256))
    a: Mapped[str] = mapped_column(sa.String(128))
    b: Mapped[str] = mapped_column(sa.String(128))
    winner: Mapped[str] = mapped_column(sa.String(128))  # a's name, b's name, or 'tie'
    rater: Mapped[str] = mapped_column(sa.String(64))
    at: Mapped[float]
    note: Mapped[str | None] = mapped_column(sa.String(500), default=None)
    a_key: Mapped[str | None] = mapped_column(
        sa.String(64), default=None
    )  # the result keys of the two outputs judged: a judgment counts only
    b_key: Mapped[str | None] = mapped_column(
        sa.String(64), default=None
    )  # while they are still the candidates' outputs
    judge: Mapped[str | None] = mapped_column(
        sa.String(32), default=None, index=True
    )  # a model judge's config hash (evals.judges.judge_key; `rater` is its name); None: a person
    detail: Mapped[dict | None] = mapped_column(
        sa.JSON, default=None
    )  # a model judge's answers: each order it was asked in, what it said and why, whether they agreed


class EvalSummary(Base):
    """An experiment's analysis (evals.core.analyse, NaN as null), worked out in the background when its outputs, judgments or spec change, so the
    page reads it instead of waiting for the bootstraps. `signature` is what it was worked out from (evals.summaries.signature)."""

    __tablename__ = "eval_summaries"
    experiment: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    signature: Mapped[str] = mapped_column(sa.String(64))
    result: Mapped[dict] = mapped_column(sa.JSON)
    computed_at: Mapped[float]
    seconds: Mapped[float]


class JobResult(Base):
    """A run's output (JSON: embeddings, transcripts, the path of a generated picture). Kept apart from the job row so the history stays small:
    results go after a week (Store.prune), the job rows stay."""

    __tablename__ = "results"
    job_id: Mapped[int] = mapped_column(sa.ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    output: Mapped[dict | None] = mapped_column(sa.JSON)
    created_at: Mapped[float]


class JobFile(Base):
    """A file a job read (`input`: the picture or audio it was given) or wrote (`output`: a generated picture). Only the path: the bytes stay on
    disk where the app or the service put them. Lets anyone ask which job made a file, or what a job touched."""

    __tablename__ = "files"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    job_id: Mapped[int] = mapped_column(sa.ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    direction: Mapped[str] = mapped_column(sa.String(8))  # input | output
    path: Mapped[str] = mapped_column(sa.String(1024), index=True)
    created_at: Mapped[float]


class ApiCall(Base):
    """One call to a paid or rate-limited cloud API (Claude API, Google AI Studio, NVIDIA NIM): its tokens and what it cost, priced from the
    model's `price` in models.toml when it was made. The ledger the budgets are counted from (spend.py): kept for good, unlike results."""

    __tablename__ = "api_calls"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    at: Mapped[float] = mapped_column(index=True)
    provider: Mapped[str] = mapped_column(
        sa.String(16), index=True
    )  # claude | gemini | nim | meta | subq | openrouter | vercel (the key it spent)
    model: Mapped[str] = mapped_column(sa.String(128))  # the vendor's model id
    app: Mapped[str | None] = mapped_column(sa.String(64), default=None)
    job_id: Mapped[int | None] = mapped_column(
        default=None, index=True
    )  # no foreign key: a call from the CLI has no job
    tokens_in: Mapped[int] = mapped_column(default=0)  # uncached input
    tokens_out: Mapped[int] = mapped_column(default=0)  # output, thinking included
    cache_read: Mapped[int] = mapped_column(default=0)
    cache_write: Mapped[int] = mapped_column(default=0)
    cost_usd: Mapped[float] = mapped_column(default=0.0)  # what was charged for the call (0 while a model is free)
    list_cost_usd: Mapped[float | None] = mapped_column(
        default=None
    )  # what it costs at the list price (spend.list_price): null on rows from before this column, which count as cost_usd
    ok: Mapped[bool] = mapped_column(default=True)
    error: Mapped[str | None] = mapped_column(sa.Text, default=None)
    seconds: Mapped[float | None] = mapped_column(default=None)
    model_key: Mapped[str | None] = mapped_column(
        sa.String(128), default=None
    )  # the registry's model (claude-haiku-5-5-api)
    finish: Mapped[str | None] = mapped_column(sa.String(32), default=None)  # the vendor's stop reason
    request: Mapped[dict | None] = mapped_column(
        sa.JSON, default=None
    )  # what was sent: text in full, pictures as their paths, settings
    response: Mapped[str | None] = mapped_column(sa.Text, default=None)  # the answer's text (up to 100 000 characters)
    batch: Mapped[str | None] = mapped_column(
        sa.String(128), default=None, index=True
    )  # the vendor's batch id when it went through a batch API (at its discount); None: a call made at once
    served_by: Mapped[str | None] = mapped_column(
        sa.String(64), default=None
    )  # the vendor that actually answered, where the key's provider routes (OpenRouter: "Perplexity", "DeepInfra"...)


class ApiBatch(Base):
    """One batch of calls sent through a vendor's batch API (the Claude Message Batches API: half price, answered within a day), made from
    queued jobs that asked for it (`batch` in their params; batches.py). Open while `status` is submitted: the service polls it, and after a
    restart picks it up again instead of failing its jobs. Each job's call is still its own row of api_calls once the results are in."""

    __tablename__ = "api_batches"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    provider: Mapped[str] = mapped_column(sa.String(16))  # the key it spends (claude)
    model_key: Mapped[str] = mapped_column(sa.String(128))  # the registry's model the jobs ran on
    submitted_at: Mapped[float]
    status: Mapped[str] = mapped_column(sa.String(16), index=True)  # submitted | ended | failed
    jobs: Mapped[dict] = mapped_column(sa.JSON)  # job id (as text) -> the worst case its call holds of the budget, USD
    vendor_id: Mapped[str | None] = mapped_column(sa.String(128), default=None)  # the vendor's batch id (msgbatch_...)
    vendor_status: Mapped[str | None] = mapped_column(sa.String(32), default=None)  # in_progress | canceling | ended
    counts: Mapped[dict | None] = mapped_column(sa.JSON, default=None)  # the vendor's request counts at the last poll
    polled_at: Mapped[float | None] = mapped_column(default=None)
    ended_at: Mapped[float | None] = mapped_column(default=None)
    error: Mapped[str | None] = mapped_column(sa.Text, default=None)
    snapshot: Mapped[dict | None] = mapped_column(
        sa.JSON, default=None
    )  # what collecting it needs, as it was sent: the model's runtime and options, each job's request (batches.snapshot)


# ---- registry and config -----------------------------------------------------------------------------------------------------------------
class ModelRow(Base):
    """A model the service knows: how it is loaded (runtime, name, options) and what it costs. A runtime this service does not implement marks one
    that is known (an app loads it itself today) but not served here yet."""

    __tablename__ = "models"
    key: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    runtime: Mapped[str] = mapped_column(sa.String(64))
    name: Mapped[str] = mapped_column(sa.String(300))
    vram_gb: Mapped[float]
    updated_at: Mapped[float]
    licence: Mapped[str] = mapped_column(sa.String(300), default="")
    source: Mapped[str] = mapped_column(sa.String(500), default="")
    used_by: Mapped[list] = mapped_column(
        sa.JSON, default_factory=list
    )  # apps that use it (or loaded it themselves before)
    options: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)  # passed to the runtime's load
    seed_hash: Mapped[str | None] = mapped_column(
        sa.String(32), default=None
    )  # the models.toml entry it was last imported from
    edited: Mapped[bool] = mapped_column(
        default=False, server_default=sa.false()
    )  # changed here: models.toml no longer overwrites it
    context_tokens: Mapped[int | None] = mapped_column(default=None)  # the tokens the model reads at once, where known
    capabilities: Mapped[list] = mapped_column(
        sa.JSON, default_factory=list
    )  # what roles with `needs` match on (`json-schema`, ...); not the Model config page's tools/images/audio


class RoleRow(Base):
    """A job kind apps ask for (`faces`, `transcribe`), never a file: `model` is the one chosen for it, by an eval where there was one."""

    __tablename__ = "roles"
    key: Mapped[str] = mapped_column(sa.String(64), primary_key=True)
    model: Mapped[str] = mapped_column(sa.ForeignKey("models.key", onupdate="CASCADE"))
    updated_at: Mapped[float]
    description: Mapped[str] = mapped_column(sa.String(500), default="")
    seed_hash: Mapped[str | None] = mapped_column(sa.String(32), default=None)
    edited: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    needs: Mapped[list] = mapped_column(
        sa.JSON, default_factory=list
    )  # capabilities a model needs to serve it: any model that has them may (a matched role)
    min_context: Mapped[int | None] = mapped_column(default=None)  # tokens, checked where a model's context is known
    pinned: Mapped[bool] = mapped_column(
        default=False, server_default=sa.false()
    )  # only `model` serves it, whatever its capabilities


class ModelRole(Base):
    """Which roles a model may serve (a job may name any model listed under its role)."""

    __tablename__ = "model_roles"
    model: Mapped[str] = mapped_column(
        sa.ForeignKey("models.key", ondelete="CASCADE", onupdate="CASCADE"), primary_key=True
    )
    role: Mapped[str] = mapped_column(sa.String(64), primary_key=True)
    position: Mapped[int] = mapped_column(default=0)


class ModelConfig(Base):
    """A model's groups (any of small, small-fast, medium, large, comma-separated, or "" for none), its priority within it (lower is tried first; NULL: the catalogue's)
    and the capabilities it takes (tools, images, audio): what routing's model
    groups read (stratamodels.modelconfig). Seeded from catalogue.toml; a row edited on the Model config page is kept (`edited`)."""

    __tablename__ = "model_config"
    key: Mapped[str] = mapped_column(
        sa.ForeignKey("models.key", ondelete="CASCADE", onupdate="CASCADE"), primary_key=True
    )
    updated_at: Mapped[float]
    size: Mapped[str] = mapped_column(sa.String(64), default="")  # the groups, comma-separated (routing.groups_of)
    capabilities: Mapped[list] = mapped_column(sa.JSON, default_factory=list)
    edited: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    priority: Mapped[int | None] = mapped_column(default=None)


class Setting(Base):
    """The service's settings (data_dir, models_dir, vram_reserve_gb); environment variables still override them."""

    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(sa.String(64), primary_key=True)
    value: Mapped[str] = mapped_column(sa.String(1024))
    updated_at: Mapped[float]


class Preference(Base):
    """An app's own choice for a role: the model its jobs run on when they name none, and params added under every job's own (e.g. strata-360's
    transcribe jobs default to language "en"). The role's model stays everyone else's."""

    __tablename__ = "preferences"
    __table_args__ = (sa.UniqueConstraint("app", "role"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    app: Mapped[str] = mapped_column(sa.String(64))
    role: Mapped[str] = mapped_column(sa.ForeignKey("roles.key", ondelete="CASCADE", onupdate="CASCADE"))
    updated_at: Mapped[float]
    model: Mapped[str | None] = mapped_column(
        sa.ForeignKey("models.key", ondelete="SET NULL", onupdate="CASCADE"), default=None
    )
    params: Mapped[dict | None] = mapped_column(sa.JSON, default=None)
    note: Mapped[str | None] = mapped_column(sa.String(500), default=None)


# ---- evals: datasets and experiments -----------------------------------------------------------------------------------------------------
class EvalDataset(Base):
    """A versioned set of items (version = hash of the items as imported or written). Items name files by path; the files stay where they are."""

    __tablename__ = "eval_datasets"
    name: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    version: Mapped[str] = mapped_column(sa.String(32))
    n: Mapped[int]
    updated_at: Mapped[float]
    description: Mapped[str] = mapped_column(sa.Text, default="")
    source: Mapped[str | None] = mapped_column(sa.String(1024), default=None)  # the .jsonl it was imported from


class EvalItem(Base):
    __tablename__ = "eval_items"
    __table_args__ = (sa.UniqueConstraint("dataset", "item_id"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    dataset: Mapped[str] = mapped_column(sa.ForeignKey("eval_datasets.name", ondelete="CASCADE"), index=True)
    item_id: Mapped[str] = mapped_column(sa.String(256))
    position: Mapped[int]
    input: Mapped[dict] = mapped_column(sa.JSON)  # job params; paths absolute
    reference: Mapped[dict | None] = mapped_column(sa.JSON, default=None)
    tags: Mapped[dict | None] = mapped_column(sa.JSON, default=None)
    extra: Mapped[dict | None] = mapped_column(sa.JSON, default=None)  # any other fields of the item, kept as they were


class EvalExperiment(Base):
    """An experiment: the spec as a whole (`spec`, validated by evals.core.parse_spec, so new spec fields need no migration) and the fields worth
    querying by in columns."""

    __tablename__ = "eval_experiments"
    name: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    question: Mapped[str] = mapped_column(sa.Text)
    role: Mapped[str] = mapped_column(sa.String(64), index=True)
    dataset: Mapped[str] = mapped_column(sa.String(128))
    baseline: Mapped[str] = mapped_column(sa.String(128))
    spec: Mapped[dict] = mapped_column(sa.JSON)
    updated_at: Mapped[float]
    source: Mapped[str | None] = mapped_column(sa.String(1024), default=None)  # the TOML it was imported from
    seed_hash: Mapped[str | None] = mapped_column(sa.String(32), default=None)
    edited: Mapped[bool] = mapped_column(default=False, server_default=sa.false())


class EvalCandidate(Base):
    __tablename__ = "eval_candidates"
    experiment: Mapped[str] = mapped_column(
        sa.ForeignKey("eval_experiments.name", ondelete="CASCADE"), primary_key=True
    )
    name: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    model: Mapped[str] = mapped_column(
        sa.String(128), index=True
    )  # not a foreign key: a candidate may be a model not registered yet
    position: Mapped[int]
    params: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)
    options: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)
    note: Mapped[str] = mapped_column(sa.String(500), default="")


# ---- faces: one store of faces, embeddings and people for every app (stratamodels.faces) -------------------------------------------------
class FaceImage(Base):
    """A picture (or video frame) an app indexed. The original stays where the app keeps it (`path`, or `url`); `medium` is the copy kept here
    (1600 px WebP) so a face can be shown in its picture when the original is a raw, a video frame or on a share that is offline. `ref` is
    the app's own key for it (a sha256, a photo id, `clip:frame`)."""

    __tablename__ = "face_images"
    __table_args__ = (sa.UniqueConstraint("app", "ref"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    app: Mapped[str] = mapped_column(sa.String(64), index=True)
    ref: Mapped[str] = mapped_column(sa.String(512))
    created_at: Mapped[float]
    path: Mapped[str | None] = mapped_column(sa.String(1024), default=None)
    url: Mapped[str | None] = mapped_column(sa.String(1024), default=None)
    width: Mapped[int] = mapped_column(default=0)
    height: Mapped[int] = mapped_column(default=0)
    taken_at: Mapped[float | None] = mapped_column(
        default=None
    )  # when the picture was taken, so a child's faces near the same date count most
    capture_type: Mapped[str | None] = mapped_column(
        sa.String(32), default=None
    )  # born_digital | scan_print | scan_negative | rephotographed | video_frame | derivative | generated
    taken_precision: Mapped[str | None] = mapped_column(
        sa.String(16), default=None
    )  # second | day | month | year | circa
    taken_source: Mapped[str | None] = mapped_column(sa.String(16), default=None)  # exif | human | inferred
    medium: Mapped[str | None] = mapped_column(
        sa.String(1024), default=None
    )  # the kept copy, relative to the data folder
    model: Mapped[str | None] = mapped_column(
        sa.String(128), default=None
    )  # the model and settings it was last indexed with
    settings_hash: Mapped[str | None] = mapped_column(sa.String(32), default=None)
    rotation: Mapped[int | None] = mapped_column(
        sa.SmallInteger, default=None
    )  # quarter turns clockwise, on top of the EXIF turn, that make the picture upright (a scan lying on its side); None not checked, 0 checked
    rotation_source: Mapped[str | None] = mapped_column(sa.String(16), default=None)  # auto | human


class FaceImageTag(Base):
    """A picture's tags: its app's name, and any the app adds (a project, a race, `nursery`). Searches filter on these."""

    __tablename__ = "face_image_tags"
    image_id: Mapped[int] = mapped_column(sa.ForeignKey("face_images.id", ondelete="CASCADE"), primary_key=True)
    tag: Mapped[str] = mapped_column(sa.String(128), primary_key=True, index=True)


class FaceTag(Base):
    """A tag's own settings: `opt_in` leaves its pictures out of every search and clustering that does not name it (other people's
    children); `share_named` (owner, 2026-11-28) lets its faces a person confirmed for someone count in every search all the same, so a
    family tape's named faces help recognise those people elsewhere while its unnamed faces stay out."""

    __tablename__ = "face_tags"
    tag: Mapped[str] = mapped_column(sa.String(128), primary_key=True)
    updated_at: Mapped[float]
    opt_in: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    share_named: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    note: Mapped[str] = mapped_column(sa.String(500), default="")


class Face(Base):
    """A face found in a picture: its box (x0, y0, x1, y1) in the original's upright pixels, kept once whatever embedding model comes later."""

    __tablename__ = "faces"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    image_id: Mapped[int] = mapped_column(sa.ForeignKey("face_images.id", ondelete="CASCADE"), index=True)
    x0: Mapped[float]
    y0: Mapped[float]
    x1: Mapped[float]
    y1: Mapped[float]
    det_score: Mapped[float]
    created_at: Mapped[float]
    kps: Mapped[list | None] = mapped_column(sa.JSON, default=None)
    pose: Mapped[list | None] = mapped_column(sa.JSON, default=None)
    found_by: Mapped[str] = mapped_column(sa.String(32), default="scan")  # scan | view | import
    rotation: Mapped[int | None] = mapped_column(
        sa.SmallInteger, default=None
    )  # quarter turns clockwise that make this face upright when it differs from its picture's (a person lying down in an upright picture); None: the picture's


class FaceEmbedding(Base):
    """A face's embedding from one model (and settings): a better model is a backfill beside the old one, never a migration. 512 numbers
    (ArcFace and its kin); a model of another size would get its own column, since an HNSW index needs one size."""

    __tablename__ = "face_embeddings"
    __table_args__ = (sa.UniqueConstraint("face_id", "model"), hnsw_index("face_embeddings_vector_hnsw", "vector"))
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    face_id: Mapped[int] = mapped_column(sa.ForeignKey("faces.id", ondelete="CASCADE"), index=True)
    model: Mapped[str] = mapped_column(sa.String(128), index=True)
    vector: Mapped[list[float]] = mapped_column(Vector(512))
    created_at: Mapped[float]
    settings_hash: Mapped[str | None] = mapped_column(sa.String(32), default=None)
    norm: Mapped[float | None] = mapped_column(
        default=None
    )  # pre-normalisation feature norm (AdaFace/MagFace quality Q)


class Identity(Base):
    """One person, across every app. `fields` are the global ones (name aside); each app's own are in identity_app_metadata and win when that
    app reads. A merged person points at the one it was merged into: nothing else is rewritten, so unmerging clears one column."""

    __tablename__ = "identities"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    created_at: Mapped[float]
    updated_at: Mapped[float]
    name: Mapped[str | None] = mapped_column(sa.String(300), default=None)
    fields: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)
    merged_into: Mapped[int | None] = mapped_column(
        sa.ForeignKey("identities.id", ondelete="SET NULL"), default=None, index=True
    )


class IdentityAppMetadata(Base):
    """An app's own view of a person: its key for them (`app_ref`: a bright-horizons child, strata-360's `me`) and fields that override the
    global ones when that app reads the person (a name, a kind)."""

    __tablename__ = "identity_app_metadata"
    __table_args__ = (sa.UniqueConstraint("app", "app_ref"),)
    identity_id: Mapped[int] = mapped_column(sa.ForeignKey("identities.id", ondelete="CASCADE"), primary_key=True)
    app: Mapped[str] = mapped_column(sa.String(64), primary_key=True)
    updated_at: Mapped[float]
    app_ref: Mapped[str | None] = mapped_column(sa.String(256), default=None)
    fields: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)


class FaceBatch(Base):
    """One click, import or automatic run that assigned faces: undoing it undoes all of its decisions."""

    __tablename__ = "face_batches"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    kind: Mapped[str] = mapped_column(sa.String(32))  # assign | merge | import | hint | propose
    app: Mapped[str] = mapped_column(sa.String(64))
    at: Mapped[float]
    note: Mapped[str | None] = mapped_column(sa.String(500), default=None)
    undone_at: Mapped[float | None] = mapped_column(default=None)


class FaceAssignment(Base):
    """A decision about a face, append-only: the newest one not undone is its state. `confirmed` (it is this person), `rejected` (it is not:
    with no person, not a face at all) or `suggested` (an app's proposal waiting for a person)."""

    __tablename__ = "face_assignments"
    __table_args__ = (sa.CheckConstraint("status in ('confirmed','rejected','suggested')", name="status_valid"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    face_id: Mapped[int] = mapped_column(sa.ForeignKey("faces.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(sa.String(16))
    app: Mapped[str] = mapped_column(sa.String(64))
    at: Mapped[float]
    identity_id: Mapped[int | None] = mapped_column(
        sa.ForeignKey("identities.id", ondelete="CASCADE"), index=True, default=None
    )
    source: Mapped[str] = mapped_column(sa.String(16), default="human")  # human | auto | import
    batch_id: Mapped[int | None] = mapped_column(
        sa.ForeignKey("face_batches.id", ondelete="SET NULL"), index=True, default=None
    )
    confidence: Mapped[float | None] = mapped_column(default=None)


class FaceHint(Base):
    """A possible label an app has for a picture, before anyone says which face it is: "these people are in this photo" (a Google Photos
    name tag; `face_id` empty) or "this face is this person" in the app's own terms (bright-horizons' approved faces; `face_id` set).
    `app_ref` is the app's key for the person (as in identity_app_metadata), `name` what to call them. `status` is how sure the app is:
    `possible`, or `confirmed` by a person in that app. Hints never decide a face: the propose step turns agreeing hints into `suggested`
    face_assignments for a person to confirm. Grouped in face_batches (kind `hint`), so an import is undone in one step."""

    __tablename__ = "face_hints"
    __table_args__ = (sa.CheckConstraint("status in ('possible','confirmed')", name="status_valid"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    app: Mapped[str] = mapped_column(sa.String(64), index=True)
    image_id: Mapped[int] = mapped_column(sa.ForeignKey("face_images.id", ondelete="CASCADE"), index=True)
    app_ref: Mapped[str] = mapped_column(sa.String(256))
    at: Mapped[float]
    face_id: Mapped[int | None] = mapped_column(sa.ForeignKey("faces.id", ondelete="CASCADE"), index=True, default=None)
    name: Mapped[str | None] = mapped_column(sa.String(300), default=None)
    status: Mapped[str] = mapped_column(sa.String(16), default="possible")
    batch_id: Mapped[int | None] = mapped_column(
        sa.ForeignKey("face_batches.id", ondelete="SET NULL"), index=True, default=None
    )


class IdentityNotSame(Base):
    """Two people a person said are different: never suggested for a merge again."""

    __tablename__ = "identity_not_same"
    a: Mapped[int] = mapped_column(sa.ForeignKey("identities.id", ondelete="CASCADE"), primary_key=True)
    b: Mapped[int] = mapped_column(sa.ForeignKey("identities.id", ondelete="CASCADE"), primary_key=True)
    at: Mapped[float]


class FaceAgeAssertion(Base):
    """An append-only chronological age assertion or model guess on one face (visual-research D12).
    Human confirmations (`source='human'`) always take precedence over model guesses (`source='model'`).
    `age_years=None` on a newer human row clears an earlier confirmation."""

    __tablename__ = "face_age_assertions"
    __table_args__ = (sa.CheckConstraint("source in ('human','model')", name="age_source_valid"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    face_id: Mapped[int] = mapped_column(sa.ForeignKey("faces.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(sa.String(16), default="human")
    app: Mapped[str] = mapped_column(sa.String(64), default="strata-models")
    at: Mapped[float] = mapped_column(default=0.0)
    age_years: Mapped[float | None] = mapped_column(default=None)
    age_min: Mapped[float | None] = mapped_column(default=None)
    age_max: Mapped[float | None] = mapped_column(default=None)
    model: Mapped[str | None] = mapped_column(sa.String(128), default=None)
    confidence: Mapped[float | None] = mapped_column(default=None)
    note: Mapped[str | None] = mapped_column(sa.String(500), default=None)


# ---- voice store (shares `identities` with the face store) ------------------------------------------------------------------------------
class VoiceClip(Base):
    """One voice recording or diarized speaker clip indexed by an app. `(app, ref)` is the app's own unique key
    (e.g. a studio take id in `strata-voice` or `<media_id>:<speaker>` in `strata-reels`)."""

    __tablename__ = "voice_clips"
    __table_args__ = (sa.UniqueConstraint("app", "ref"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    app: Mapped[str] = mapped_column(sa.String(64), index=True)
    ref: Mapped[str] = mapped_column(sa.String(256))
    created_at: Mapped[float]
    path: Mapped[str | None] = mapped_column(sa.String(1024), default=None)
    clip_start: Mapped[float | None] = mapped_column(default=None)
    clip_end: Mapped[float | None] = mapped_column(default=None)
    duration_s: Mapped[float | None] = mapped_column(default=None)
    taken_at: Mapped[float | None] = mapped_column(default=None)
    source_kind: Mapped[str | None] = mapped_column(sa.String(32), default=None)  # studio | diarized | separated | raw
    metadata_json: Mapped[dict] = mapped_column(sa.JSON, default_factory=dict)


class VoiceEmbedding(Base):
    """A voice clip's unit-normalised speaker embedding from one model (192-d: TitaNet-Large / ECAPA-TDNN)."""

    __tablename__ = "voice_embeddings"
    __table_args__ = (
        sa.UniqueConstraint("voice_clip_id", "model"),
        hnsw_index("voice_embeddings_vector_hnsw", "vector"),
    )
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    voice_clip_id: Mapped[int] = mapped_column(sa.ForeignKey("voice_clips.id", ondelete="CASCADE"), index=True)
    model: Mapped[str] = mapped_column(sa.String(128), index=True)
    vector: Mapped[list[float]] = mapped_column(Vector(192))
    created_at: Mapped[float]
    settings_hash: Mapped[str | None] = mapped_column(sa.String(32), default=None)


class VoiceBatch(Base):
    """One click, import or automatic run that assigned voice clips: undoing it undoes all of its decisions."""

    __tablename__ = "voice_batches"
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    kind: Mapped[str] = mapped_column(sa.String(32))  # assign | import
    app: Mapped[str] = mapped_column(sa.String(64))
    at: Mapped[float]
    note: Mapped[str | None] = mapped_column(sa.String(500), default=None)
    undone_at: Mapped[float | None] = mapped_column(default=None)


class VoiceAssignment(Base):
    """Append-only decision about a voice clip: the newest row whose batch is not undone is its state.
    Links directly to the shared `identities` table."""

    __tablename__ = "voice_assignments"
    __table_args__ = (sa.CheckConstraint("status in ('confirmed','rejected','suggested')", name="voice_status_valid"),)
    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    voice_clip_id: Mapped[int] = mapped_column(sa.ForeignKey("voice_clips.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(sa.String(16))
    app: Mapped[str] = mapped_column(sa.String(64))
    at: Mapped[float]
    identity_id: Mapped[int | None] = mapped_column(
        sa.ForeignKey("identities.id", ondelete="CASCADE"), index=True, default=None
    )
    source: Mapped[str] = mapped_column(sa.String(16), default="human")  # human | auto | import
    batch_id: Mapped[int | None] = mapped_column(
        sa.ForeignKey("voice_batches.id", ondelete="SET NULL"), index=True, default=None
    )
    confidence: Mapped[float | None] = mapped_column(default=None)
