"""Job rows in the database (`jobs`, with each run's output in `results` and the paths it read or wrote in `files`): a thin, thread-safe layer the
scheduler and the API share. A row comes back as one dict, `result` included, as it did when the output was a column of the job. Every call opens its own session, so the worker thread
and the web requests never share one; calls are also serialised by a lock, which costs nothing at this volume and makes the in-memory SQLite
store (one shared connection) safe across threads."""

import functools
import json
import threading
import time

import sqlalchemy as sa
from sqlalchemy.orm import Session

from stratamodels.db.models import ApiBatch, ApiCall, Job, JobFile, JobResult

FIELDS = [c.name for c in Job.__table__.columns]
FINISHED = ("done", "failed", "cancelled", "expired")
PATH_KEYS = (
    "path",
    "paths",
    "ref_images",
    "images",
    "audio",
    "files",
    "shots",
    "source",
    "reference",
    "cube",
    "base_cube",
)  # shots: colour-estimate's frames, a list of lists; source, reference (frames) and cube/base_cube: colour-transfer / colour-set-match


def row(j, result=True, output=None):
    d = {k: getattr(j, k) for k in FIELDS}
    if result:
        d["result"] = output
    if d["started_at"] is not None:
        d["wait_s"] = round(d["started_at"] - d["submitted_at"], 3)
    return d


def batch_row(b):
    return {c.name: getattr(b, c.name) for c in ApiBatch.__table__.columns}


def paths(x, key=None):
    """The absolute file paths in a job's params or result: values under keys named path/paths/ref_images/..., or ending in _path(s)."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k.startswith("__"):
                continue
            out += paths(v, k)
    elif isinstance(x, (list, tuple)):
        for v in x:
            out += paths(v, key)
    elif (
        isinstance(x, str)
        and key
        and (key in PATH_KEYS or key.endswith(("_path", "_paths")))
        and (x.startswith("/") or (len(x) > 2 and x[1] == ":" and x[2] in "\\/"))
    ):
        out.append(x)
    return out


def _files(s, job_id, direction, data, at):
    seen = set()
    for p in paths(data):
        if p not in seen and len(p) <= 1024:
            seen.add(p)
            s.add(JobFile(job_id=job_id, direction=direction, path=p, created_at=at))


def _output(s, job_id):
    r = s.get(JobResult, job_id)
    return r.output if r else None


# The params keys the scheduler reads from a queued row to decide what runs next (scheduler.OPTIONS, GROUP, AFTER; batches.BATCH; the
# allowLarge reason; a lease's pid). The dispatcher's scan takes only these from the database, not the prompts and pictures beside them.
LIGHT_KEYS = ("__options__", "__group__", "__after__", "batch", "allowLarge", "pid")
SUMMARY_CHARS = 200  # a params value longer than this is cut in a summary (the status response)


def summarise(params, limit=SUMMARY_CHARS):
    """A job's params as the status response shows them: every top-level key kept, a long string cut with its length, a large list
    or object replaced by a note of its size. The full params are on GET /api/jobs/{id}."""
    if not isinstance(params, dict):
        return params
    out = {}
    for k, v in params.items():
        if isinstance(v, str) and len(v) > limit:
            out[k] = f"{v[:limit]}... ({len(v)} chars)"
        elif isinstance(v, (list, dict)):
            n = len(json.dumps(v, default=str))
            out[k] = v if n <= limit else f"<{type(v).__name__} of {len(v)}, {n} bytes>"
        else:
            out[k] = v
    return out


def clean(v):
    """`v` without NUL characters in any string (keys too): Postgres cannot hold `\\u0000` in a value it reads as JSON, so one in a queued job's params
    (a PDF's text a review tool read, 2026-12-13) made every scan of the queue fail and stopped all work for an hour."""
    if isinstance(v, str):
        return v.replace("\x00", "")
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, dict):
        return {clean(k): clean(x) for k, x in v.items()}
    return v


def summary_row(j):
    """A job row with its params summarised (and `params_summary` true), for the status response."""
    if j is None or not isinstance(j.get("params"), dict):
        return j
    return {**j, "params": summarise(j["params"]), "params_summary": True}


def locked(fn):
    @functools.wraps(fn)
    def run(self, *a, **kw):
        with self.lock:
            return fn(self, *a, **kw)

    return run


class Store:
    def __init__(self, engine, clock=time.time):
        self.engine, self.clock, self.lock = engine, clock, threading.RLock()
        engine.stratamodels_lock = (
            self.lock
        )  # evals open their own sessions on this engine: they take the same lock (see evals.core.session)

    @classmethod
    def connect(cls, url_or_app="stratamodels", migrate=True):
        """The service's database (strata_python.db: STRATA_DB_URL, STRATAMODELS_DATABASE_URL, or schema `stratamodels` of the shared database named in STRATA_DB_DATABASE, which needs STRATA_DB_LIVE=1). `migrate`: True brings it to
        head (the service, at start); 'new' only creates the tables of a database that has none and refuses one at another revision (the CLI:
        a command run from a branch must never migrate the live database under the running service); False leaves it as it is."""
        from strata_python.db import connect

        e = connect(url_or_app)
        if e.dialect.name == "postgresql":
            fast_commits(e)
        if migrate == "new":
            have, head = revisions(e)
            if have is None:
                project().upgrade(e)
            elif have != head:
                raise StaleDatabase(
                    f"the database is at revision {have}, this code expects {head}: deploy the matching service (it migrates at start) or run `strata-db migrate --live`"
                )
        elif migrate:
            project().upgrade(e)
        return cls(e)

    @locked
    def add(self, **kw):
        if "params" in kw:
            kw["params"] = clean(kw["params"])
        kw.setdefault("submitted_at", self.clock())
        kw.setdefault("status", "queued")
        with Session(self.engine, expire_on_commit=False) as s:
            j = Job(**kw)
            s.add(j)
            s.flush()
            if j.kind == "run":
                _files(s, j.id, "input", j.params, j.submitted_at)
            s.commit()
            return row(j)

    @locked
    def add_many(self, rows):
        """Queue many jobs in one transaction (a bulk submission); returns their ids, in order."""
        at = self.clock()
        with Session(self.engine, expire_on_commit=False) as s:
            jobs = [
                Job(
                    **{
                        "submitted_at": at,
                        "status": "queued",
                        **{**kw, **({"params": clean(kw["params"])} if "params" in kw else {})},
                    }
                )
                for kw in rows
            ]
            s.add_all(jobs)
            s.flush()
            for j in jobs:
                _files(s, j.id, "input", j.params, at)
            s.commit()
            return [j.id for j in jobs]

    @locked
    def submitted(self, app, keys):
        """{submit_key: job id} for those of `app`'s keys that already have a job."""
        with Session(self.engine) as s:
            found = s.execute(sa.select(Job.submit_key, Job.id).where(Job.app == app, Job.submit_key.in_(keys))).all()
            return {str(k): i for k, i in found}

    @locked
    def update(self, job_id, **kw):
        """Change a job; `result=` stores its output (in results, with the paths it wrote in files)."""
        has, result = "result" in kw, kw.pop("result", None)
        with Session(self.engine, expire_on_commit=False) as s:
            j = s.get(Job, job_id)
            if j is None:
                return None
            for k, v in kw.items():
                setattr(j, k, v)
            if has:
                at = j.finished_at or self.clock()
                r = s.get(JobResult, job_id)
                if r is None:
                    s.add(JobResult(job_id=job_id, output=result, created_at=at))
                else:
                    r.output = result
                _files(s, job_id, "output", result, at)
            s.commit()
            return row(j, output=_output(s, job_id))

    @locked
    def claim(self, job_id, **kw):
        """Start a queued job: the update happens only while it is still queued (a lease withdrawn meanwhile stays withdrawn). Returns the row, or None."""
        with Session(self.engine, expire_on_commit=False) as s:
            n = s.execute(sa.update(Job).where(Job.id == job_id, Job.status == "queued").values(**kw)).rowcount
            s.commit()
            return row(s.get(Job, job_id), output=_output(s, job_id)) if n else None

    @locked
    def get(self, job_id, result=True):
        with Session(self.engine) as s:
            j = s.get(Job, job_id)
            return row(j, result, _output(s, job_id) if result else None) if j else None

    @locked
    def files(self, job_id=None, path=None):
        """Paths a job read or wrote, or the jobs that read or wrote `path`."""
        q = sa.select(JobFile).order_by(JobFile.id)
        if job_id is not None:
            q = q.where(JobFile.job_id == job_id)
        if path is not None:
            q = q.where(JobFile.path == path)
        with Session(self.engine) as s:
            return [
                dict(job_id=f.job_id, direction=f.direction, path=f.path, created_at=f.created_at) for f in s.scalars(q)
            ]

    @locked
    def queued(self, light=False):
        """The queued jobs, oldest first. `light`: only the params keys the scheduler decides on (LIGHT_KEYS), read in the database, so the
        prompts and pictures of a long queue are neither fetched nor parsed (the dispatcher scans the queue at every step)."""
        if not light:
            with Session(self.engine) as s:
                return [row(j, False) for j in s.scalars(sa.select(Job).where(Job.status == "queued").order_by(Job.id))]
        q = self._light(sa.select).where(Job.status == "queued").order_by(Job.id)
        return self._light_rows(q)

    def repair_nul(self, everything=False):
        """Take the NUL characters out of the params of the queued and running jobs (every job with `everything`): they came in before `clean`
        was applied on submit, or by another path. Returns how many jobs it changed. The jobs are found by the text of their params (a NUL is
        the six characters `\\u0000` there, which Postgres will not parse as JSON but will search as text) and changed as Python values."""
        n = 0
        text = sa.cast(Job.params, sa.Text)
        where = [text.like("%\\u0000%", escape="/")]
        if not everything:
            where.append(Job.status.in_(("queued", "running")))
        with Session(self.engine) as s:
            for j in s.scalars(sa.select(Job).where(*where)):
                fixed = clean(j.params)
                if fixed != j.params:
                    j.params = fixed
                    n += 1
            s.commit()
        return n

    @staticmethod
    def _light_cols():
        return [c for c in Job.__table__.c if c.name != "params"]

    def _light(self, select):
        """`select` of every column but the params, with only the LIGHT_KEYS values taken from them in the database (labels p0, p1, ...)."""
        return select(*self._light_cols(), *[Job.params[k].label(f"p{i}") for i, k in enumerate(LIGHT_KEYS)])

    def _light_rows(self, q):
        """The rows of a `_light` query, the LIGHT_KEYS that are set as their `params`."""
        try:
            return self._light_read(q)
        except (
            sa.exc.DataError
        ):  # a job with a NUL in its params: the database cannot read it as JSON. Clean them, and read again
            if not self.repair_nul(everything=True):
                raise
            return self._light_read(q)

    def _light_read(self, q):
        cols = self._light_cols()
        out = []
        with Session(self.engine) as s:
            for r in s.execute(q).mappings():
                d = {c.name: r[c.name] for c in cols}
                d["params"] = {k: r[f"p{i}"] for i, k in enumerate(LIGHT_KEYS) if r[f"p{i}"] is not None}
                if d["started_at"] is not None:
                    d["wait_s"] = round(d["started_at"] - d["submitted_at"], 3)
                out.append(d)
        return out

    @locked
    def api_call_times(self, provider, since, model=None, model_key=None):
        """Epoch times of the ledger's calls to `provider` since `since`, for the vendor's model id `model` or the registry key `model_key`
        (cloud.seed: a rate limit counts from them again after a restart)."""
        q = sa.select(ApiCall.at).where(ApiCall.provider == provider, ApiCall.at >= since)
        match = [ApiCall.model == model] if model else []
        match += [ApiCall.model_key == model_key] if model_key else []
        if match:
            q = q.where(sa.or_(*match))
        with Session(self.engine) as s:
            return [float(t) for t in s.scalars(q)]

    @locked
    def open_by_model(self):
        """{model key: its queued and running run jobs}: what balances equal-priority models in a group (Scheduler.load_of)."""
        with Session(self.engine) as s:
            q = (
                sa.select(Job.model, sa.func.count())
                .where(Job.status.in_(("queued", "running")), Job.kind == "run")
                .group_by(Job.model)
            )
            return dict(map(tuple, s.execute(q).all()))

    @locked
    def running(self):
        with Session(self.engine) as s:
            return [row(j, False) for j in s.scalars(sa.select(Job).where(Job.status == "running").order_by(Job.id))]

    @locked
    def list(self, status=None, role=None, app=None, kind=None, before=None, limit=50, light=False):
        """Newest first, `limit` rows before job id `before` (the cursor), without results. `light`: only the LIGHT_KEYS of the params, read in
        the database (the prompts of 500 rows are tens of MB: the Jobs page and `strata-models jobs` never show them)."""
        q = (
            (self._light(sa.select) if light else sa.select(Job))
            .order_by(Job.id.desc())
            .limit(max(1, min(int(limit), 500)))
        )
        for col, v in ((Job.status, status), (Job.role, role), (Job.app, app), (Job.kind, kind)):
            if v:
                q = q.where(col == v)
        if before:
            q = q.where(Job.id < int(before))
        if light:
            return self._light_rows(q)
        with Session(self.engine) as s:
            return [row(j, False) for j in s.scalars(q)]

    @locked
    def recover(self):
        """At start: jobs a previous run left running cannot finish, so they fail (the apps that asked have long stopped waiting); returns how many.
        A job in an open batch is the exception: the vendor is still answering it, and the batcher picks it up again."""
        with Session(self.engine) as s:
            batched = [
                int(k) for b in s.scalars(sa.select(ApiBatch).where(ApiBatch.status == "submitted")) for k in b.jobs
            ]
            q = sa.update(Job).where(Job.status == "running")
            if batched:
                q = q.where(Job.id.not_in(batched))
            n = s.execute(
                q.values(status="failed", error="the service restarted while this ran", finished_at=self.clock())
            ).rowcount
            s.commit()
            return n

    @locked
    def add_batch(self, **kw):
        with Session(self.engine, expire_on_commit=False) as s:
            b = ApiBatch(**kw)
            s.add(b)
            s.commit()
            return batch_row(b)

    @locked
    def update_batch(self, batch_id, **kw):
        with Session(self.engine, expire_on_commit=False) as s:
            b = s.get(ApiBatch, batch_id)
            if b is None:
                return None
            for k, v in kw.items():
                setattr(b, k, v)
            s.commit()
            return batch_row(b)

    @locked
    def batches(self, status=None, limit=50):
        """Newest first (status submitted: the open ones, every one of them)."""
        q = sa.select(ApiBatch).order_by(ApiBatch.id.desc())
        q = q.where(ApiBatch.status == status) if status else q.limit(max(1, min(int(limit), 500)))
        with Session(self.engine) as s:
            return [batch_row(b) for b in s.scalars(q)]

    @locked
    def usage(self, since):
        """Per app and role since `since`: jobs, failures, GPU seconds (run time, plus lease hold time)."""
        held = sa.func.coalesce(Job.finished_at, self.clock()) - Job.started_at
        q = (
            sa.select(
                Job.app,
                Job.kind,
                Job.role,
                sa.func.count(),
                sa.func.sum(sa.case((Job.status == "failed", 1), else_=0)),
                sa.func.sum(sa.case((Job.kind == "lease", held), else_=sa.func.coalesce(Job.run_s, 0.0))),
            )
            .where(Job.submitted_at >= since, Job.started_at.is_not(None))
            .group_by(Job.app, Job.kind, Job.role)
            .order_by(Job.app, Job.kind, Job.role)
        )
        with Session(self.engine) as s:
            return [
                dict(app=a, kind=k, role=r, jobs=int(n), failed=int(f or 0), gpu_s=round(float(g or 0.0), 1))
                for a, k, r, n, f, g in s.execute(q)
            ]

    @locked
    def used(self, since):
        """(model, hour number since the epoch, whether any job then was high priority) for the model jobs submitted since `since`."""
        hour = sa.cast(sa.func.floor(Job.submitted_at / 3600.0), sa.Integer)
        q = (
            sa.select(Job.model, hour, sa.func.max(sa.case((Job.priority.in_(("high", "interactive")), 1), else_=0)))
            .where(Job.kind == "run", Job.submitted_at >= since, Job.model.is_not(None))
            .group_by(Job.model, hour)
        )
        with Session(self.engine) as s:
            return [(m, int(h), bool(w)) for m, h, w in s.execute(q)]

    @locked
    def add_api_call(self, **kw):
        """One row of the cloud API ledger (spend.record); returns it as a dict."""
        with Session(self.engine) as s:
            r = ApiCall(**kw)
            s.add(r)
            s.commit()
            return {c.name: getattr(r, c.name) for c in ApiCall.__table__.columns}

    @locked
    def api_spent(self, provider, since, batch=None):
        """(USD, calls) a provider's key spent since `since`; `batch` True: only the calls sent in a batch, False: only those made at once."""
        q = sa.select(sa.func.coalesce(sa.func.sum(ApiCall.cost_usd), 0.0), sa.func.count()).where(
            ApiCall.provider == provider, ApiCall.at >= since
        )
        if batch is not None:
            q = q.where(ApiCall.batch.is_not(None) if batch else ApiCall.batch.is_(None))
        with Session(self.engine) as s:
            usd, n = s.execute(q).one()
            return float(usd or 0.0), int(n)

    @locked
    def api_list_cost(self, provider, since):
        """USD at list price of a provider's calls since `since`: what a free daily allowance (Cloudflare's Neurons) has used."""
        q = sa.select(sa.func.coalesce(sa.func.sum(ApiCall.list_cost_usd), 0.0)).where(
            ApiCall.provider == provider, ApiCall.at >= since
        )
        with Session(self.engine) as s:
            return float(s.execute(q).scalar() or 0.0)

    @locked
    def api_breakdown(self, since):
        """Per provider, model and app since `since`: calls, failures, tokens and USD, and how many of the calls and dollars went in batches."""
        q = (
            sa.select(
                ApiCall.provider,
                ApiCall.model,
                ApiCall.app,
                sa.func.count(),
                sa.func.sum(sa.case((ApiCall.ok.is_(False), 1), else_=0)),
                sa.func.sum(ApiCall.tokens_in + ApiCall.cache_read + ApiCall.cache_write),
                sa.func.sum(ApiCall.tokens_out),
                sa.func.sum(ApiCall.cost_usd),
                sa.func.sum(sa.case((ApiCall.batch.is_not(None), 1), else_=0)),
                sa.func.sum(sa.case((ApiCall.batch.is_not(None), ApiCall.cost_usd), else_=0.0)),
            )
            .where(ApiCall.at >= since)
            .group_by(ApiCall.provider, ApiCall.model, ApiCall.app)
            .order_by(ApiCall.provider, ApiCall.model, ApiCall.app)
        )
        with Session(self.engine) as s:
            return [
                dict(
                    provider=p,
                    model=m,
                    app=a,
                    calls=int(n),
                    failed=int(f or 0),
                    tokens_in=int(ti or 0),
                    tokens_out=int(to or 0),
                    cost_usd=float(c or 0.0),
                    batch_calls=int(bn or 0),
                    batch_cost_usd=float(bc or 0.0),
                )
                for p, m, a, n, f, ti, to, c, bn, bc in s.execute(q)
            ]

    @locked
    def api_log(self, provider=None, model=None, app=None, ok=None, since=None, before=None, limit=50, batch=None):
        """Ledger rows newest first, filtered, without the request and response bodies (`api_call` has them); cursor `before` = the last id."""
        q = sa.select(*[c for c in ApiCall.__table__.columns if c.name not in ("request", "response")]).order_by(
            ApiCall.id.desc()
        )
        for col, v in ((ApiCall.provider, provider), (ApiCall.model, model), (ApiCall.app, app), (ApiCall.ok, ok)):
            if v is not None:
                q = q.where(col == v)
        if since is not None:
            q = q.where(ApiCall.at >= since)
        if before is not None:
            q = q.where(ApiCall.id < before)
        if batch is not None:  # True: only calls sent in a batch; False: only those made at once
            q = q.where(ApiCall.batch.is_not(None) if batch else ApiCall.batch.is_(None))
        with Session(self.engine) as s:
            return [dict(r._mapping) for r in s.execute(q.limit(max(1, min(int(limit), 500))))]

    @locked
    def api_per_task(self, since=0.0):
        """Per (role, model key): jobs that called a cloud API since `since`, their mean USD and tokens (a job's calls summed first, so a
        Gemini job that fell from the free key to the paid one counts once), and how many of those jobs failed."""
        per_job = (
            sa.select(
                ApiCall.job_id.label("job_id"),
                sa.func.max(ApiCall.model_key).label("model_key"),
                sa.func.sum(ApiCall.cost_usd).label("usd"),
                sa.func.sum(ApiCall.tokens_in + ApiCall.cache_read + ApiCall.cache_write).label("tin"),
                sa.func.sum(ApiCall.tokens_out).label("tout"),
            )
            .where(ApiCall.at >= since, ApiCall.job_id.is_not(None))
            .group_by(ApiCall.job_id)
            .subquery()
        )
        q = (
            sa.select(
                Job.role,
                per_job.c.model_key,
                sa.func.count(),
                sa.func.avg(per_job.c.usd),
                sa.func.avg(per_job.c.tin),
                sa.func.avg(per_job.c.tout),
                sa.func.sum(sa.case((Job.status == "failed", 1), else_=0)),
            )
            .join(Job, Job.id == per_job.c.job_id)
            .group_by(Job.role, per_job.c.model_key)
        )
        with Session(self.engine) as s:
            return {
                (r, m): dict(
                    n=int(n),
                    usd=float(u or 0.0),
                    tokens_in=float(ti or 0.0),
                    tokens_out=float(to or 0.0),
                    failed=int(f or 0),
                )
                for r, m, n, u, ti, to, f in s.execute(q)
            }

    @locked
    def api_call(self, call_id):
        """One ledger row with what was sent and what came back, or None."""
        with Session(self.engine) as s:
            r = s.get(ApiCall, call_id)
            return None if r is None else {c.name: getattr(r, c.name) for c in ApiCall.__table__.columns}

    @locked
    def api_points(self, since):
        """(at, provider, model, app, cost_usd, tokens, ok, batch) of every call since `since`, oldest first: what the charts bucket."""
        q = (
            sa.select(
                ApiCall.at,
                ApiCall.provider,
                ApiCall.model,
                ApiCall.app,
                ApiCall.cost_usd,
                ApiCall.tokens_in + ApiCall.cache_read + ApiCall.cache_write + ApiCall.tokens_out,
                ApiCall.ok,
                ApiCall.batch.is_not(None),
            )
            .where(ApiCall.at >= since)
            .order_by(ApiCall.at)
        )
        with Session(self.engine) as s:
            return [tuple(r) for r in s.execute(q)]

    @locked
    def api_rows(self, since, until=None, provider=None, model=None, app=None, ok=None, batch=None):
        """The ledger's columns the spend groupings count (spend.groups), for the calls since `since` (and before `until`), filtered as
        api_log filters them. `batch` is True/False: sent in a batch or not (the batch id itself is not needed)."""
        q = sa.select(
            ApiCall.at,
            ApiCall.provider,
            ApiCall.model,
            ApiCall.app,
            ApiCall.tokens_in,
            ApiCall.cache_read,
            ApiCall.cache_write,
            ApiCall.tokens_out,
            ApiCall.cost_usd,
            ApiCall.ok,
            ApiCall.batch.is_not(None).label("batch"),
        ).where(ApiCall.at >= since)
        if until is not None:
            q = q.where(ApiCall.at < until)
        for col, v in ((ApiCall.provider, provider), (ApiCall.model, model), (ApiCall.app, app), (ApiCall.ok, ok)):
            if v is not None:
                q = q.where(col == v)
        if batch is not None:
            q = q.where(ApiCall.batch.is_not(None) if batch else ApiCall.batch.is_(None))
        with Session(self.engine) as s:
            return [dict(r._mapping) for r in s.execute(q.order_by(ApiCall.at))]

    @locked
    def call_health(self, since, recent_since=None):
        """Per registry model, its cloud calls since `since` (epoch seconds): {model key: {n, failed, median_s, s_per_kw, median_weight}}. The ledger's rows (every
        call made at once, a failed one too, not those sent through a batch API, whose seconds are the batch's wait: each a model of a group that
        a job tried): the free group's speed and reliability, whatever the job's own row says after it moved on."""
        from stratamodels import routing

        q = sa.select(
            ApiCall.model_key,
            ApiCall.ok,
            ApiCall.seconds,
            ApiCall.at,
            ApiCall.tokens_in,
            ApiCall.cache_read,
            ApiCall.cache_write,
            ApiCall.tokens_out,
        ).where(
            ApiCall.at >= since, ApiCall.model_key.is_not(None), ApiCall.batch.is_(None)
        )  # a batched call's seconds are the batch's wait (hours), not the model's speed
        by = {}
        with Session(self.engine) as s:
            for key, ok, secs, at, t_in, t_cr, t_cw, t_out in s.execute(q):
                d = by.setdefault(key, dict(n=0, failed=0, secs=[], recent=[], weights=[], timed=0.0))
                d["n"] += 1
                d["failed"] += 0 if ok else 1
                if recent_since is not None and at >= recent_since:
                    d["recent"].append((at, bool(ok)))
                if ok and secs is not None:
                    d["secs"].append(float(secs))
                    w = routing.call_weight(t_in, t_cr, t_cw, t_out)
                    if (
                        w > 0
                    ):  # the call's size in token-equivalents: a bigger request is allowed more seconds (`routing.call_weight`)
                        d["weights"].append(w)
                        d["timed"] += float(secs)
        out = {}
        for key, d in by.items():
            secs = sorted(d["secs"])
            out[key] = dict(n=d["n"], failed=d["failed"], median_s=round(secs[len(secs) // 2], 3) if secs else None)
            if d["weights"]:
                ws = sorted(d["weights"])
                out[key].update(
                    s_per_kw=round(
                        d["timed"] / sum(ws) * 1000, 4
                    ),  # seconds per 1,000 token-equivalents over its answered calls
                    median_weight=round(ws[len(ws) // 2], 1),
                )
            if (
                recent_since is not None
            ):  # the last minutes alone: a model that has just started to fail every call (a quota used up)
                streak = 0
                for _at, ok in sorted(d["recent"], reverse=True):  # newest first: the failures since its last answer
                    if ok:
                        break
                    streak += 1
                out[key].update(recent_n=len(d["recent"]), recent_streak=streak)
        return out

    @locked
    def job_usage(self, since):
        """Per model, its model jobs (kind run) that finished since `since`: {model key: {jobs, failed, run_s (all, seconds), mean_run_s, median_run_s}}.
        Local models are counted from here (they have no ledger rows); the leaderboard reads it for every model."""
        q = sa.select(Job.model, Job.status, Job.run_s).where(
            Job.kind == "run", Job.status.in_(("done", "failed")), Job.finished_at >= since, Job.model.is_not(None)
        )
        by = {}
        with Session(self.engine) as s:
            for model, status, run_s in s.execute(q):
                d = by.setdefault(model, dict(jobs=0, failed=0, secs=[]))
                d["jobs"] += 1
                d["failed"] += status == "failed"
                if status == "done" and run_s is not None:
                    d["secs"].append(float(run_s))
        out = {}
        for model, d in by.items():
            secs = sorted(d["secs"])
            out[model] = dict(
                jobs=d["jobs"],
                failed=d["failed"],
                run_s=round(sum(secs), 3),
                mean_run_s=round(sum(secs) / len(secs), 3) if secs else None,
                median_run_s=round(secs[len(secs) // 2], 3) if secs else None,
            )
        return out

    @locked
    def api_usage(self, since):
        """Per registry model (`model_key`), its ledger rows since `since`: {model key: {calls, failed, tokens_in, tokens_out, cost_usd, list_cost_usd, last_at}}, every call counted, a batched one too. The speed
        comes from `call_health`, which leaves batches out."""
        q = (
            sa.select(
                ApiCall.model_key,
                sa.func.count(),
                sa.func.sum(sa.case((ApiCall.ok.is_(False), 1), else_=0)),
                sa.func.sum(ApiCall.tokens_in + ApiCall.cache_read + ApiCall.cache_write),
                sa.func.sum(ApiCall.tokens_out),
                sa.func.sum(ApiCall.cost_usd),
                sa.func.sum(sa.func.coalesce(ApiCall.list_cost_usd, ApiCall.cost_usd)),
                sa.func.max(ApiCall.at),
            )
            .where(ApiCall.at >= since, ApiCall.model_key.is_not(None))
            .group_by(ApiCall.model_key)
        )
        with Session(self.engine) as s:
            return {
                k: dict(
                    calls=int(n),
                    failed=int(f or 0),
                    tokens_in=int(ti or 0),
                    tokens_out=int(to or 0),
                    cost_usd=float(c or 0.0),
                    list_cost_usd=float(lc or 0.0),
                    last_at=last,
                )
                for k, n, f, ti, to, c, lc, last in s.execute(q)
            }

    @locked
    def model_stats(self):
        """Per model: jobs run, mean run seconds, last finished time."""
        q = (
            sa.select(Job.model, sa.func.count(), sa.func.avg(Job.run_s), sa.func.max(Job.finished_at))
            .where(Job.kind == "run", Job.status == "done")
            .group_by(Job.model)
        )
        with Session(self.engine) as s:
            return {
                m: dict(jobs=int(n), mean_run_s=round(float(a), 3) if a is not None else None, last_at=l)
                for m, n, a, l in s.execute(q)
            }

    @locked
    def prune(self, keep_s=7 * 86400):
        """Drop results older than `keep_s` (embeddings and transcripts are the apps' to keep); the job rows and their file paths stay for the history."""
        with Session(self.engine) as s:
            n = s.execute(sa.delete(JobResult).where(JobResult.created_at < self.clock() - keep_s)).rowcount
            s.commit()
            return n


class StaleDatabase(RuntimeError):
    """The database is at another schema revision than this code."""


def project():
    import os

    from strata_python.db import Project

    return Project.load(
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "pyproject.toml")
    )


def revisions(engine):
    """(the database's revision or None, this code's head)."""
    from alembic.script import ScriptDirectory
    from strata_python.db.migrations import current, make_config

    p = project()
    head = ScriptDirectory.from_config(make_config(p.migrations_dir, p.metadata, None)).get_current_head()
    return current(engine, p.schema if engine.dialect.name == "postgresql" else None), head


def fast_commits(engine):
    """Commit without waiting for the WAL flush (synchronous_commit off) on the service's own connections: each commit was 17 ms on omarchy,
    and a job takes three (queued, started, finished), which was most of a quick job's overhead. A crash can lose the last few hundred
    milliseconds of job rows, never corrupt them; the apps that asked get their answer over HTTP either way."""
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _off(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("SET synchronous_commit TO OFF")
        cur.close()
        if not getattr(dbapi_conn, "autocommit", True):
            dbapi_conn.commit()

    return engine


def memory_store(clock=time.time):
    """An in-memory SQLite store built by the migrations, not create_all, so the tests exercise them (tests, and `serve --memory` for a demo
    without a database)."""
    from sqlalchemy.pool import StaticPool

    e = sa.create_engine("sqlite://", connect_args=dict(check_same_thread=False), poolclass=StaticPool)
    project().upgrade(e)
    return Store(e, clock)
