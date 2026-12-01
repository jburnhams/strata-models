"""The Evals part of the API (mounted by server/app.py):

GET  /api/evals                              experiments (spec, how many outputs are in) and datasets
PUT  /api/evals/datasets/{name}              {items, description?} upsert a versioned dataset (JSONL + DB)
PUT  /api/evals/{name}/spec                  {spec as JSON, the TOML's fields} add or change an experiment in the database (its file no longer overwrites it)
PUT  /api/evals/{name}/outputs/{candidate}   {records: [{item_id, output?, error?, run_s?, load_s?}]} upsert externally computed candidate outputs
GET  /api/evals/{name}                       the analysis: every metric with its interval, comparisons with the baseline, the decision; kept in
                                             the database and worked out in the background (summary: computed_at, seconds, stale)
POST /api/evals/{name}/run                   run what is missing, in the background, through the queue (batch); progress in GET .../status
     ?candidate=&limit=&recover=1            recover: take the outputs of jobs that already finished with the same params (a run lost to a restart)
POST /api/evals/{name}/refresh                work the kept analysis out again (outputs changed from outside the service)
GET  /api/evals/{name}/status
GET  /api/evals/{name}/progress              where a run stands, however it was started (the CLI too): per candidate its outputs in and failed,
                                             per pipeline step how many items have it; the queue's eval jobs on this dataset's items (running
                                             and queued, what each runs); and what the analysis is doing while it is worked out
GET  /api/evals/{name}/report                the standard write-up, as Markdown
GET  /api/evals/{name}/pair                  a blind pair to judge: one item, two candidates' outputs as X and Y (a token says which is which);
                                             end results only: a pipeline's intermediate steps are left out
GET  /api/evals/{name}/outputs[?item_id=]    every candidate's full output per item, a pipeline's every step (what it was sent, what it answered)
POST /api/evals/{name}/judgments             {token, winner: x | y | tie, rater?, note?}
GET  /api/evals/{name}/media/{item_id}       the item's input file (`path`: audio, video; else `image`), for the judging page; only files a dataset names
     ?file=PATH                              instead one of the item's reference media (`reference.preview`, `reference.crops[].path`: the
                                             source made playable, e.g. a VHS clip deinterlaced and enlarged nearest-neighbour), never another file
GET  /api/evals/{name}/verdicts/{item_id}    every judgment of an item, people's and model judges' (shown once a person has judged it)
POST /api/evals/{name}/judges/{judge}/run    a model judge judges what it has still to judge (?limit=N), in the background (evals.judges)
GET  /api/evals/{name}/judges/status         those runs' progress
GET  /api/evals/{name}/judges/{judge}/disagreements   the pairs a judge answered differently from a person, with both outputs, and those marked borderline
POST /api/evals/{name}/judgments/{id}/borderline      {borderline: bool} mark a person's judgment as borderline (either answer fine): left out of judge agreement
A person's judgment also starts every judge with `auto = true` on that pair, in the background."""

import base64
import hashlib
import hmac
import json
import mimetypes
import os
import random
import secrets
import threading
import time

from fastapi import HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel
from sqlalchemy import select

from stratamodels.db.models import EvalJudgment, EvalResult
from stratamodels.evals import core as C
from stratamodels.evals import metrics as M
from stratamodels.evals import report as R
from stratamodels.evals.summaries import Summaries, finite

SECRET = secrets.token_bytes(
    16
)  # signs judging tokens for this process's life: a token says which output was X without the page knowing


class BorderlineIn(BaseModel):
    borderline: bool = True


class JudgmentIn(BaseModel):
    token: str
    winner: str
    rater: str = "jonathan"
    note: str | None = None


def _sign(d):
    raw = base64.urlsafe_b64encode(json.dumps(d).encode()).decode()
    return raw + "." + hmac.new(SECRET, raw.encode(), hashlib.sha256).hexdigest()[:24]


def _unsign(tok):
    raw, _, sig = tok.rpartition(".")
    if not raw or not hmac.compare_digest(sig, hmac.new(SECRET, raw.encode(), hashlib.sha256).hexdigest()[:24]):
        raise HTTPException(400, "this pair has expired: load a new one")
    return json.loads(base64.urlsafe_b64decode(raw))


def same(x, y, kind=None):
    """Whether two outputs say the same thing (similarity 1)."""
    from stratamodels.evals import similarity as SIM

    return SIM.similarity(x, y, kind) >= 0.9999


MEDIA_EXT = (".flac", ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".osv", ".insv")
MEDIA_TYPES = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
}


def reference_media(it):
    """The files an item's reference names for viewing: `preview` and each of `crops[].path` (a dataset builder's playable copies of the source)."""
    ref = it.get("reference") if isinstance(it.get("reference"), dict) else {}
    out = {ref["preview"]} if isinstance(ref.get("preview"), str) else set()
    for c in ref.get("crops") or []:
        if isinstance(c, dict) and isinstance(c.get("path"), str):
            out.add(c["path"])
    return out


PAIR_SCORE_S = 1.0  # at most this long scoring new pairs in one /pair request (the scores are kept, the rest scored in the background): the most different of those scored is shown
CONTEXT_S = 2.0  # seconds either side of a phrase in a ?cut=1 answer


def mount(app, scheduler):
    from fastapi.responses import JSONResponse

    @app.exception_handler(C.EvalError)
    def eval_error(_request, e):
        """An experiment that cannot be read (its dataset missing, a bad spec) is a 400 with the reason on every endpoint, not a bare 500."""
        return JSONResponse(status_code=400, content=dict(detail=str(e)))

    runs = {}
    engine = lambda: scheduler.store.engine
    sims = {}  # sims: (result key, result key) -> similarity, outputs never change under a key
    scoring = set()  # experiments whose unscored pairs a background thread is scoring

    def score_later(name, todo, kind):
        """Score pairs a /pair request had no time for, in one background thread per experiment, so later requests rank them all."""
        from stratamodels.evals import similarity as SIM

        if name in scoring:
            return
        scoring.add(name)

        def work():
            try:
                for oa, ob, key in todo:
                    if key not in sims:
                        sims[key] = SIM.similarity(oa, ob, kind)
                        time.sleep(0)  # let the requests in between
            finally:
                scoring.discard(name)

        threading.Thread(target=work, name=f"pair-scores-{name}", daemon=True).start()

    summaries = app.state.eval_summaries = Summaries(engine)
    judging = {}  # (experiment, judge) -> run state; one run per judge at a time
    judging_lock = threading.Lock()

    def start_judge(s, judge, limit=None, only=None):
        """Run a judge in the background; a run already going for it is left to finish (an auto pair it misses is judged on the next run)."""
        from stratamodels.evals import judges as J

        k = (s.name, judge)
        with judging_lock:
            if judging.get(k, {}).get("state") == "running":
                return judging[k]
            st = judging[k] = dict(state="running", judge=judge, started_at=time.time(), log=[])

        def go():
            try:
                j = J.find(s, judge)
                st["result"] = J.run_judge(
                    s,
                    engine(),
                    judge,
                    J.asker_for(j, C.SchedulerExecutor(scheduler)),
                    limit=limit,
                    only=only,
                    log=st["log"].append,
                )
                st["state"] = "done"
            except Exception as e:
                st["state"], st["error"] = "failed", f"{type(e).__name__}: {e}"
            st["finished_at"] = time.time()
            summaries.refresh(s.name)

        started = dict(st, log=[])  # a snapshot: a run with nothing to judge can finish before the response is written
        threading.Thread(target=go, name=f"judge-{s.name}-{judge}", daemon=True).start()
        return started

    def analysis(s):
        """The analysis as kept in the database, worked out in the background when what it reads changes (evals.summaries)."""
        return summaries.get(s)

    def spec_or_404(name):
        try:
            return C.load_spec(name, engine())
        except C.EvalError as e:
            raise HTTPException(404 if "no experiment" in str(e) else 400, str(e))

    @app.get("/api/evals")
    def get_evals():
        """Each experiment with how many of its outputs are in: no analysis here. A dataset is read once however many experiments share it,
        and the outputs are counted in one query for all of them (each experiment's own query was most of a slow list)."""
        eng = engine()
        out, sets, keys = [], {}, {}
        for name, s in C.list_specs(eng).items():
            if isinstance(s, C.EvalError):
                out.append(dict(name=name, error=str(s)))
                continue
            if s.dataset not in sets:
                try:
                    sets[s.dataset] = C.load_dataset(s.dataset, engine=eng)
                except C.EvalError as e:
                    sets[s.dataset] = e
            ds = sets[s.dataset]
            if isinstance(ds, C.EvalError):
                out.append(dict(s.to_json(), error=str(ds)))
                continue
            keys[name] = [C.result_key(s, c, it) for c in s.candidates for it in ds.items]
            out.append(dict(s.to_json(), total=len(keys[name]), running=runs.get(name, {}).get("state") == "running"))
        have = C.cached_failed(eng, {k for ks in keys.values() for k in ks})
        for e in out:
            if e["name"] in keys:
                e["outputs"] = sum(k in have for k in keys[e["name"]])
        return dict(experiments=out, datasets=C.list_datasets(engine=eng))

    @app.put("/api/evals/datasets/{name}")
    def put_dataset(name: str, d: dict):
        try:
            ds = C.save_dataset(engine(), name, d.get("items"), description=d.get("description", ""))
        except C.EvalError as e:
            raise HTTPException(400, str(e))
        summaries.refresh_dataset(name, force=True)
        return ds.to_json()

    @app.put("/api/evals/{name}/spec")
    def put_spec(name: str, d: dict):
        d = {**d, "name": name}
        try:
            out = C.save_spec(engine(), d).to_json()
        except C.EvalError as e:
            raise HTTPException(400, str(e))
        summaries.refresh(name)
        return out

    @app.put("/api/evals/{name}/outputs/{candidate}")
    def put_outputs(name: str, candidate: str, d: dict):
        s = spec_or_404(name)
        try:
            res, affected = C.record_outputs(s, engine(), candidate, d.get("records"), return_affected=True)
        except C.EvalError as e:
            raise HTTPException(400, str(e))
        for exp_name in affected:
            summaries.refresh(exp_name, force=True)
        return res

    @app.get("/api/evals/{name}")
    def get_eval(name: str):
        s = spec_or_404(name)
        try:
            return finite(analysis(s))
        except C.EvalError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/evals/{name}/run", status_code=202)
    def post_run(name: str, candidate: str | None = None, limit: int | None = None, recover: bool = False):
        s = spec_or_404(name)
        if runs.get(name, {}).get("state") == "running":
            return runs[name]
        st = runs[name] = dict(state="running", started_at=time.time(), log=[])

        def go():
            try:
                res, state = (
                    C.run(
                        s,
                        engine(),
                        C.SchedulerExecutor(scheduler),
                        candidates=[candidate] if candidate else None,
                        limit=limit,
                        recover=recover,
                        log=lambda m: st["log"].append(m),
                    ),
                    "done",
                )
            except Exception as e:
                res, state = None, "failed"
                st["error"] = f"{type(e).__name__}: {e}"
            # queued before the state says finished, so whoever waits on the run finds the refresh queued; forced: a [score] pass changes
            # outputs in place, which the signature does not see
            summaries.refresh_dataset(
                s.dataset, force=True
            )  # this experiment and every other sharing these outputs (the same keys) read the new readings
            if res is not None:
                st["result"] = res
            st["finished_at"] = time.time()
            st["state"] = state

        threading.Thread(target=go, name=f"eval-{name}", daemon=True).start()
        return st

    @app.post("/api/evals/{name}/refresh", status_code=202)
    def post_refresh(name: str):
        spec_or_404(name)
        summaries.refresh(name, force=True)
        return dict(ok=True)

    @app.get("/api/evals/{name}/status")
    def get_run_status(name: str):
        return runs.get(name, dict(state="idle", log=[]))

    @app.get("/api/evals/{name}/progress")
    def get_progress(name: str):
        s = spec_or_404(name)
        ds = C.load_dataset(s.dataset, engine=engine())
        eng = engine()
        cands = []
        for c in s.candidates:
            items = C.sample(c, ds.items, eng)  # what a run runs: a sampled candidate's total is its sample
            rows = C.cached_failed(eng, [C.result_key(s, c, it) for it in items])
            steps = []
            if c.stages and len(rows) < len(
                items
            ):  # each step's answers in, read from the cache as a run would (stops at a missing one)
                got = [0] * len(c.stages)
                bad = [0] * len(c.stages)
                for it in items:
                    keys = C.stage_keys(eng, c, it)
                    have = C.cached_failed(eng, keys)
                    for lvl, k in enumerate(keys):
                        if k in have:
                            got[lvl] += 1
                            bad[lvl] += have[k]
                steps = [
                    dict(role=st["role"], model=st["model"], done=got[i], failed=bad[i])
                    for i, st in enumerate(c.stages)
                ]
            cands.append(
                dict(
                    name=c.name,
                    total=len(items),
                    done=len(rows),
                    failed=sum(rows.values()),
                    steps=steps,
                )
            )
        # the queue's jobs for this dataset's items: an eval job names its item's files in its params (several experiments may share them)
        files = {v for it in ds.items for v in (it.get("input") or {}).values() if isinstance(v, str)}
        ids = {v: it["id"] for it in ds.items for v in (it.get("input") or {}).values() if isinstance(v, str)}
        jobs = []
        st = scheduler.store
        for j in [*st.running(), *st.queued()]:
            if j.get("app") != "evals" or j.get("kind") == "lease":
                continue
            p = j.get("params") or {}
            hit = next((v for v in p.values() if isinstance(v, str) and v in files), None)
            if hit is None:
                continue
            jobs.append(
                dict(
                    id=j["id"],
                    status=j["status"],
                    role=j.get("role"),
                    model=j.get("model"),
                    item=ids.get(hit),
                    submitted_at=j.get("submitted_at"),
                    started_at=j.get("started_at"),
                )
            )
        run = runs.get(name)
        return finite(
            dict(
                candidates=cands,
                jobs=jobs,
                run=dict(state=run["state"], log=run["log"][-5:]) if run else None,
                analysis=summaries.working.get(name),
                now=time.time(),
            )
        )

    @app.get("/api/evals/{name}/report", response_class=PlainTextResponse)
    def get_report(name: str):
        s = spec_or_404(name)
        res = analysis(s)
        if (res.get("summary") or {}).get(
            "pending"
        ):  # the first analysis is still being worked out: say so rather than wait for it
            step = (res["summary"].get("progress") or {}).get("step") or "starting"
            return PlainTextResponse(
                f"# {name}\n\nThe results are still being worked out ({step}); the write-up follows once they are.\n",
                status_code=202,
            )
        ds, outs, _ = C.outputs_for(s, engine())
        return R.render(
            res,
            R.worst(
                s,
                outs,
                ds.items,
                s.primary if s.primary != "judged" else next((m for m in s.metrics if M.METRICS[m].score), s.primary),
            ),
            pipelines=R.pipelines(s, outs, ds.items),
        )

    @app.get("/api/evals/{name}/pair")
    def get_pair(name: str):
        s = spec_or_404(name)
        if len(s.candidates) < 2:
            raise HTTPException(400, "an experiment needs two candidates to judge")
        ds, outs, _ = C.outputs_for(s, engine())
        from stratamodels.evals import similarity as SIM

        todo = []
        for i in range(len(ds.items)):
            ok = [c.name for c in s.candidates if c.judge and outs[c.name][i] and not outs[c.name][i][1]]
            todo += [(i, a, b) for n, a in enumerate(ok) for b in ok[n + 1 :]]
        todo = [
            p for p in todo if s.offers(p[1], p[2])
        ]  # named pairs only, or head to head with the baseline when decided so
        if not todo:
            return dict(pair=None)
        current = {(c.name, it["id"]): C.result_key(s, c, it) for c in s.candidates for it in ds.items}
        with C.session(engine()) as ses:  # a judgment of outputs that are no longer the candidates' does not count
            judged = {
                (j.item_id, frozenset((j.a, j.b)))
                for j in ses.scalars(
                    select(EvalJudgment).where(EvalJudgment.experiment == name, EvalJudgment.judge.is_(None))
                )  # people's: a model judge's verdicts do not make a pair judged
                if j.a_key and current.get((j.a, j.item_id)) == j.a_key and current.get((j.b, j.item_id)) == j.b_key
            }
        unjudged = lambda p: (ds.items[p[0]]["id"], frozenset(p[1:])) not in judged
        new = [p for p in todo if unjudged(p)]
        random.shuffle(new)
        old = [p for p in todo if not unjudged(p)]
        random.shuffle(old)

        keys = {}

        def key_of(i, a, b):
            if (i, a, b) not in keys:
                oa, ob = C.without_pipeline(outs[a][i][0]), C.without_pipeline(outs[b][i][0])
                keys[(i, a, b)] = (
                    oa,
                    ob,
                    (
                        s.similarity,
                        hashlib.sha256(json.dumps([oa, ob], sort_keys=True, default=str).encode()).hexdigest(),
                    ),
                )  # the outputs themselves: a rerun after forget, or another kind, is scored again
            return keys[(i, a, b)]

        fresh, later, start = [], [], time.monotonic()
        for order in (new, old):  # pairs not judged yet first; once every differing one is judged, judged ones again
            for i, a, b in order:
                oa, ob, key = key_of(i, a, b)
                if key not in sims:
                    if fresh and time.monotonic() - start > PAIR_SCORE_S:
                        later.append(
                            (oa, ob, key)
                        )  # thousands of long descriptions took minutes to score: the rest are scored in the background
                        continue
                    sims[key] = SIM.similarity(oa, ob, s.similarity or None)
                if sims[key] < 0.9999:
                    fresh.append((sims[key], i, a, b))  # identical outputs teach nothing: not shown
            if fresh:
                break
        if later:
            score_later(name, later, s.similarity or None)
        if not fresh:
            return dict(pair=None)
        least = min(p[0] for p in fresh)
        sim, i, a, b = random.choice([p for p in fresh if p[0] <= least + 0.02])  # and of those the most different
        if random.random() < 0.5:
            a, b = b, a  # which side is X is random
        it = ds.items[i]
        known_same = lambda p: sims.get(key_of(*p)[2], 0.0) >= 0.9999
        left = sum(1 for p in todo if unjudged(p) and not known_same(p))
        return dict(
            remaining=left,
            pair=dict(
                similarity=round(sim, 3),
                item_id=it["id"],
                input={k: v for k, v in it["input"].items() if k != "path"},
                has_media=isinstance(it["input"].get("path"), str),
                reference=it.get("reference"),
                x=C.without_pipeline(outs[a][i][0]),
                y=C.without_pipeline(outs[b][i][0]),
                token=_sign(
                    dict(
                        e=name,
                        i=it["id"],
                        x=a,
                        y=b,
                        xk=C.result_key(s, s.candidate(a), it),
                        yk=C.result_key(s, s.candidate(b), it),
                        xr=C._h(C._canon(C.without_pipeline(outs[a][i][0])), 16),
                        yr=C._h(C._canon(C.without_pipeline(outs[b][i][0])), 16),
                    )
                ),
            ),
        )

    @app.get("/api/evals/{name}/judges/{judge}/disagreements")
    def get_disagreements(name: str, judge: str):
        from stratamodels.evals import judges as J

        s = spec_or_404(name)
        if not any(j["name"] == judge for j in s.judges):
            raise HTTPException(404, f"no judge {judge!r} in {name}")
        return finite(dict(judge=judge, pairs=J.disagreements(s, engine(), judge)))

    @app.post("/api/evals/{name}/judgments/{judgment_id}/borderline")
    def post_borderline(name: str, judgment_id: int, b: BorderlineIn):
        from stratamodels.evals import judges as J

        spec_or_404(name)
        try:
            out = J.mark_borderline(engine(), name, judgment_id, b.borderline)
        except KeyError:
            raise HTTPException(404, f"no judgment {judgment_id} by a person in {name}")
        summaries.refresh(name)  # the signature reads the marks: the kept analysis goes stale and is worked out again
        return out

    @app.post("/api/evals/{name}/judgments", status_code=201)
    def post_judgment(name: str, b: JudgmentIn):
        d = _unsign(b.token)
        if d["e"] != name:
            raise HTTPException(400, "this pair belongs to another experiment")
        if b.winner not in ("x", "y", "tie"):
            raise HTTPException(400, "winner is x, y or tie")
        win = d["x"] if b.winner == "x" else d["y"] if b.winner == "y" else "tie"
        s = spec_or_404(name)
        with C.session(engine()) as ses:
            if d.get("xr") is not None or d.get("yr") is not None:
                by_k = {
                    r.key: r
                    for r in ses.scalars(select(EvalResult).where(EvalResult.key.in_([d.get("xk"), d.get("yk")])))
                }
                for key_field, rev_field in (("xk", "xr"), ("yk", "yr")):
                    row = by_k.get(d.get(key_field))
                    if (
                        row is None
                        or row.output is None
                        or C._h(C._canon(C.without_pipeline(C.scored_view(s, row.output))), 16) != d.get(rev_field)
                    ):
                        raise HTTPException(400, "this pair's outputs changed: load a new one")
            ses.add(
                EvalJudgment(
                    experiment=name,
                    item_id=d["i"],
                    a=d["x"],
                    b=d["y"],
                    winner=win,
                    rater=b.rater[:64],
                    at=time.time(),
                    note=(b.note or None) and b.note[:500],
                    a_key=d.get("xk"),
                    b_key=d.get("yk"),
                )
            )
            ses.commit()
        summaries.refresh(name)
        for j in s.judges:
            if j["auto"]:
                start_judge(s, j["name"], only=(d["i"], d["x"], d["y"]))
        return dict(ok=True, item_id=d["i"], x=d["x"], y=d["y"], winner=win)

    @app.get("/api/evals/{name}/verdicts/{item_id}")
    def get_verdicts(name: str, item_id: str):
        from stratamodels.evals import judges as J

        return dict(item_id=item_id, judgments=J.verdicts_on(engine(), spec_or_404(name), item_id))

    @app.post("/api/evals/{name}/judges/{judge}/run", status_code=202)
    def post_judge_run(name: str, judge: str, limit: int | None = None):
        s = spec_or_404(name)
        if not any(j["name"] == judge for j in s.judges):
            raise HTTPException(404, f"{name}: no judge {judge!r}")
        return start_judge(s, judge, limit=limit)

    @app.get("/api/evals/{name}/judges/status")
    def get_judge_status(name: str):
        return {j: st for (e, j), st in judging.items() if e == name}

    @app.get("/api/evals/{name}/outputs")
    def get_outputs(name: str, item_id: str | None = None):
        s = spec_or_404(name)
        ds, outs, runs = C.outputs_for(s, engine())
        items = []
        for i, it in enumerate(ds.items):
            if item_id is not None and it["id"] != item_id:
                continue
            items.append(
                dict(
                    id=it["id"],
                    input={k: v for k, v in it["input"].items() if k != "path"},
                    has_media=isinstance(it["input"].get("path"), str),
                    reference=it.get("reference"),
                    outputs={
                        c.name: (
                            None
                            if outs[c.name][i] is None
                            else dict(output=outs[c.name][i][0], error=outs[c.name][i][1], **(runs[c.name][i] or {}))
                        )
                        for c in s.candidates
                    },
                )
            )
        if item_id is not None and not items:
            raise HTTPException(404, f"no item {item_id!r}")
        return finite(dict(candidates=[c.to_json() for c in s.candidates], items=items))

    @app.get("/api/evals/{name}/media/{item_id}")
    def get_media(name: str, item_id: str, cut: bool = False, file: str | None = None):
        s = spec_or_404(name)
        it = next((x for x in C.load_dataset(s.dataset, engine=engine()).items if x["id"] == item_id), None)
        if file is not None:
            if not it or file not in reference_media(it) or not os.path.isfile(file):
                raise HTTPException(404, "no such file for this item")
            ext = os.path.splitext(file)[1].lower()
            return FileResponse(
                file, media_type=MEDIA_TYPES.get(ext) or mimetypes.guess_type(file)[0] or "application/octet-stream"
            )
        # the input file: a recording or video (`path`), else the picture candidates work from (`image`: the scan a page-build rebuilds), shown
        # beside the outputs on the Judge and Outputs tabs
        p = it and (it["input"].get("path") or it["input"].get("image"))
        if not isinstance(p, str) or not os.path.isfile(p):
            raise HTTPException(404, "no file for this item")
        clip = it["input"].get("clip")
        ext = os.path.splitext(p)[1].lower()
        if cut and clip and ext in MEDIA_EXT:  # ?cut=1: just the phrase with a little either side
            import subprocess

            a, b = max(float(clip[0]) - CONTEXT_S, 0.0), float(clip[1]) + CONTEXT_S
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    f"{a:.2f}",
                    "-to",
                    f"{b:.2f}",
                    "-i",
                    p,
                    "-vn",
                    "-ac",
                    "1",
                    "-f",
                    "wav",
                    "-",
                ],
                capture_output=True,
            )
            if r.returncode == 0 and r.stdout:
                return Response(content=r.stdout, media_type="audio/wav")
        # the whole file, with ranges and its real type (Python's mimetypes does not know .flac here): the page cues it to the phrase
        return FileResponse(
            p, media_type=MEDIA_TYPES.get(ext) or mimetypes.guess_type(p)[0] or "application/octet-stream"
        )
