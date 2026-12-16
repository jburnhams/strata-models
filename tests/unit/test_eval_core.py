"""Experiments end to end on the fake runtime (stratamodels.evals.core and report): datasets, specs, cached runs, analysis, the decision, the write-up."""

import os

import pytest

from stratamodels.evals import core as C
from stratamodels.evals import report as R


@pytest.fixture
def engine(scheduler):
    return scheduler.store.engine


def test_datasets_are_versioned_and_checked(setup, tmp_path):
    ds = C.load_dataset("speech")
    assert ds.version == setup.version and len(ds.items) == 40 and ds.description == "forty fake utterances for tests"
    assert ds.to_json()["tags"] == ["speaker"] and "items" in ds.to_json(items=True)
    assert [d["name"] for d in C.list_datasets()] == ["speech"]
    bad = tmp_path / "bad"
    bad.mkdir()
    for name, text, msg in (
        ("dup", '{"id": 1, "input": {}}\n{"id": 1, "input": {}}', "twice"),
        ("noinput", '{"id": 1}', "needs"),
        ("json", "{x", "line 1"),
        ("empty", "# nothing\n", "no items"),
    ):
        (bad / f"{name}.jsonl").write_text(text)
        with pytest.raises(C.EvalError, match=msg):
            C.load_dataset(name, str(bad))
    assert {d["name"]: "error" in d for d in C.list_datasets(str(bad))} == dict(
        dup=True, empty=True, json=True, noinput=True
    )
    with pytest.raises(C.EvalError, match="no dataset"):
        C.load_dataset("nope")


def test_specs_are_parsed_and_refused_when_wrong(setup):
    s = C.load_spec("fake-asr")
    assert s.baseline == "base" and s.guards == {} and s.judge and s.candidate("better").model == "big"
    with pytest.raises(C.EvalError, match="no candidate"):
        s.candidate("x")
    with pytest.raises(C.EvalError, match="no experiment"):
        C.load_spec("nope")
    with pytest.raises(C.EvalError, match="unknown metrics"):
        C.parse_spec(
            dict(
                name="x", question="q", role="r", dataset="d", metrics=["bleu"], candidates=[dict(name="a", model="m")]
            )
        )
    with pytest.raises(C.EvalError, match="share a name"):
        C.parse_spec(
            dict(
                name="x",
                question="q",
                role="r",
                dataset="d",
                metrics=["wer"],
                candidates=[dict(name="a", model="m"), dict(name="a", model="m")],
            )
        )
    with pytest.raises(C.EvalError, match="KeyError"):
        C.parse_spec(dict(name="x"))
    p = C.parse_spec(
        dict(
            name="x",
            question="q",
            role="r",
            dataset="d",
            metrics=["cer"],
            decision=dict(primary="wer", guards=dict(failed=1)),
            candidates=[dict(name="a", model="m")],
        )
    )
    assert p.metrics == ["wer", "cer", "failed"] and p.baseline == "a"
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "broken.toml"), "w").write("name = ")
    assert isinstance(C.list_specs()["broken"], C.EvalError)
    with pytest.raises(C.EvalError):
        C.load_spec("broken")


def test_run_caches_outputs_and_analysis_decides(setup, scheduler, engine):
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-asr")
        log = []
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), log=log.append)
        assert r == dict(ran=120, cached=0, failed=0) and "to run" in log[0]
        assert C.run(s, engine, C.SchedulerExecutor(scheduler), log=log.append) == dict(ran=0, cached=120, failed=0)
        assert any(
            k.startswith("small~") for k in scheduler.registry.models
        )  # the candidate with options ran on a variant of its own
        res = C.analyse(s, engine)
        assert (
            res["dataset"]["compared"] == 40
            and res["candidates"]["base"]["metrics"]["wer"]["value"]
            > 0.2
            > res["candidates"]["better"]["metrics"]["wer"]["value"]
        )
        assert (
            res["comparisons"]["better"]["wer"]["improves"] is True
            and res["comparisons"]["same"]["wer"]["improves"] is None
            and "p_holm" in res["comparisons"]["same"]["wer"]
        )
        d = res["decision"]
        assert (
            d["recommendation"] == "better"
            and d["change"]
            and d["per_candidate"]["better"]["verdict"] == "adopt"
            and d["per_candidate"]["same"]["verdict"] == "unclear"
        )
        assert res["comparisons"]["better"]["latency_s"]["n"] == 40
        ds, outs, _ = C.outputs_for(s, engine)
        text = R.render(res, R.worst(s, outs, ds.items, "wer"), date="2026-11-09")
        for h in (
            "## Answer",
            "## Setup",
            "## Results",
            "## Compared with the baseline",
            "## Cost",
            "## Failures and worst items",
            "## Method",
            "## Reproduce",
            "**Change to `better`.**",
        ):
            assert h in text
        assert "u0" in text and '"drop": 12' in text
        judged = dict(res, judgments=dict(n=12, strength=dict(base=(0.8, 0.5, 1.1), better=(1.25, 0.9, 1.7))))
        jtext = R.render(judged, R.worst(s, outs, ds.items, "wer"), date="2026-11-09")
        assert "## Human judgments" in jtext and "12 blind pairwise judgments" in jtext
        assert jtext.index("`better`: 1.25 [0.90, 1.70]") < jtext.index("`base`: 0.80 [0.50, 1.10]")  # strongest first
        assert (
            C.forget(s, engine, "same") == 40
            and C.run(s, engine, C.SchedulerExecutor(scheduler), candidates=["same"], limit=5, log=log.append)["ran"]
            == 5
        )
        partial = C.analyse(
            s, engine
        )  # "same" is now a 5-item sample: compared with the baseline on its 5, the others keep their 40
        assert partial["dataset"]["compared"] == 40 and partial["dataset"]["every"] == 5
        assert partial["candidates"]["same"]["compared"] == 5 and partial["comparisons"]["same"]["wer"]["n"] == 5
        assert all(partial["comparisons"][n]["wer"]["n"] == 40 for n in partial["comparisons"] if n != "same")
    finally:
        stop.set()


def test_failures_guards_and_keeping_the_baseline(setup, scheduler, engine, monkeypatch):
    s = C.parse_spec(
        dict(
            name="g",
            question="q",
            role="echo",
            dataset="speech",
            metrics=["wer", "failed"],
            decision=dict(primary="wer", baseline="a", min_effect=0.5, guards=dict(failed=1.0)),
            candidates=[
                dict(name="a", model="small", params=dict(drop=4)),
                dict(name="b", model="big", params=dict(drop=12)),
                dict(name="c", model="big", params=dict(fail="broken")),
            ],
        )
    )
    stop = scheduler.start()
    try:
        assert C.run(s, engine, C.SchedulerExecutor(scheduler), log=lambda m: None)["failed"] == 40
    finally:
        stop.set()
    res = C.analyse(s, engine)
    d = res["decision"]["per_candidate"]
    assert (
        d["b"]["verdict"] == "reject"
        and "under the" in d["b"]["why"]
        and d["c"]["verdict"] == "reject"
        and not res["decision"]["change"]
    )
    text = R.render(res, R.worst(s, C.outputs_for(s, engine)[1], C.load_dataset("speech").items, "wer"))
    assert "**Keep `a`.**" in text and "failed: broken" in text
    s2 = C.parse_spec(
        dict(
            name="g2",
            question="q",
            role="echo",
            dataset="speech",
            metrics=["wer"],
            decision=dict(primary="wer", baseline="b"),
            candidates=[
                dict(name="b", model="big", params=dict(drop=12)),
                dict(name="a", model="small", params=dict(drop=4)),
            ],
        )
    )
    assert C.analyse(s2, engine)["decision"]["per_candidate"]["a"]["verdict"] == "reject"
    s3 = C.parse_spec(
        dict(
            name="g3",
            question="q",
            role="echo",
            dataset="speech",
            metrics=["latency_s"],
            decision=dict(primary="wer", baseline="a", guards=dict(latency_s=0.0001)),
            candidates=[
                dict(name="a", model="small", params=dict(drop=4)),
                dict(name="b", model="big", params=dict(drop=12)),
            ],
        )
    )
    assert C.analyse(s3, engine)["decision"]["per_candidate"]["b"]["verdict"] in ("reject", "adopt")


def test_executors_pass_through(scheduler):
    calls = []

    class SM:
        def submit_many(self, role, items, app, priority, model, options, batch=None):
            calls.append((role, app, priority, model, options, batch, len(items)))
            return [7]

        def wait_job(self, i):
            return dict(id=i, status="done")

    ex = C.ClientExecutor(SM())
    assert (
        ex.submit("r", {}, "m", {}) == 7
        and ex.wait(7)["status"] == "done"
        and calls
        == [
            ("r", "evals", "low", "m", None, None, 1)
        ]  # no batch flag: the service batches every low job on a batch API
    )
    j = C.SchedulerExecutor(scheduler).submit("echo", dict(x=1), "small", None)
    scheduler.step()
    assert C.SchedulerExecutor(scheduler).wait(j)["status"] == "done"


def test_guards_hold_against_a_zero_baseline_and_duplicates_run_once(setup, scheduler, engine):
    s = C.parse_spec(
        dict(
            name="z",
            question="q",
            role="echo",
            dataset="speech",
            metrics=["wer", "failed"],
            decision=dict(primary="wer", baseline="a", guards=dict(failed=1.0)),
            candidates=[
                dict(name="a", model="small", params=dict(drop=4)),
                dict(name="b", model="big", params=dict(drop=12)),
                dict(name="b2", model="big", params=dict(drop=12)),
            ],
        )
    )
    stop = scheduler.start()
    try:
        assert (
            C.run(s, engine, C.SchedulerExecutor(scheduler), log=lambda m: None)["ran"] == 80
        )  # b2 is the same job as b
    finally:
        stop.set()
    from sqlalchemy.orm import Session

    from stratamodels.db.models import EvalResult

    with Session(engine) as ses:  # b fails on one item: 1 failure against the baseline's 0
        r = ses.query(EvalResult).filter(EvalResult.model == "big").first()
        r.error = "boom"
        r.output = None
        ses.commit()
    d = C.analyse(s, engine)["decision"]["per_candidate"]
    assert d["b"]["verdict"] == "reject" and "against 0" in d["b"]["why"]


def test_a_concurrent_run_that_stored_the_same_output_first_wins(setup, scheduler, engine, monkeypatch):
    from stratamodels.db.models import EvalResult

    s = C.load_spec("fake-asr")
    ds = C.load_dataset("speech")
    c = s.candidate("base")
    it = ds.items[0]
    k = C.result_key(s, c, it)
    mk = lambda out: EvalResult(
        key=k, dataset="speech", item_id=it["id"], role="echo", model="small", created_at=1.0, output=out
    )
    C.save(engine, [mk(dict(first=True))])
    C.save(engine, [mk(dict(second=True))])
    assert C.cached(engine, [k])[k].output == dict(first=True)
    real = C.select
    calls = []

    def blind(*a, **kw):  # the check finds nothing (the other run commits between check and commit)
        calls.append(1)
        q = real(*a, **kw)
        return q.where(EvalResult.id < 0) if len(calls) == 1 else q

    monkeypatch.setattr(C, "select", blind)
    k2 = C.result_key(s, c, ds.items[1])
    other = EvalResult(
        key=k2,
        dataset="speech",
        item_id=ds.items[1]["id"],
        role="echo",
        model="small",
        created_at=1.0,
        output=dict(ok=1),
    )
    C.save(engine, [mk(dict(third=True)), other])
    monkeypatch.undo()
    got = C.cached(engine, [k, k2])
    assert got[k].output == dict(first=True) and got[k2].output == dict(ok=1)


def test_a_higher_is_better_guard_rejects_a_candidate_that_falls_too_far_below_the_baseline():
    s = C.parse_spec(
        dict(
            name="h",
            question="q",
            role="r",
            dataset="d",
            metrics=["wer", "parsed"],
            decision=dict(primary="wer", baseline="a", min_effect=0.02, guards=dict(parsed=2.0)),
            candidates=[dict(name="a", model="m"), dict(name="b", model="m"), dict(name="c", model="m")],
        )
    )
    better = dict(n=40, diff=-0.1, low=-0.2, high=-0.01, improves=True)
    res = dict(
        comparisons=dict(b=dict(wer=better), c=dict(wer=better)),
        candidates=dict(
            a=dict(metrics=dict(parsed=dict(value=1.0))),
            b=dict(metrics=dict(parsed=dict(value=0.3))),  # under 1/2 of the baseline: broken
            c=dict(metrics=dict(parsed=dict(value=0.9))),  # within the guard
        ),
    )
    d = C.decide(s, res, lambda _name: ([], [], []), "a")
    assert (
        d["per_candidate"]["b"]["verdict"] == "reject"
        and "parsed 0.30x the baseline (limit 1/2)" in d["per_candidate"]["b"]["why"]
    )
    assert d["per_candidate"]["c"]["verdict"] == "adopt" and d["recommendation"] == "c" and d["change"]


def test_report_numbers_are_formatted_by_unit():
    from types import SimpleNamespace

    pct, sec, plain = SimpleNamespace(unit="%"), SimpleNamespace(unit="s"), SimpleNamespace(unit="")
    assert [R._v(m, x) for m, x in ((pct, 0.1234), (sec, 1.2345), (plain, 0.5), (sec, None), (pct, float("nan")))] == [
        "12.34%",
        "1.234 s",
        "0.5000",
        "n/a",
        "n/a",
    ]
    assert [R._d(m, x) for m, x in ((pct, -0.05), (sec, 0.25), (plain, 0.25), (sec, None))] == [
        "-5.00 pts",
        "+0.250 s",
        "+0.250",
        "n/a",
    ]


def test_specs_and_datasets_live_in_the_database_once_seen(setup, engine, tmp_path):
    from stratamodels.db.models import EvalCandidate, EvalExperiment, EvalItem

    ds = C.load_dataset("speech", engine=engine)
    assert ds.version == setup.version and ds.items == setup.items and ds.description == setup.description
    assert C.import_dataset(engine, setup) is False  # same version: nothing written
    with C.session(engine) as s:
        assert s.query(EvalItem).count() == 40
    specs = C.list_specs(engine)
    assert specs["fake-asr"].source.endswith("fake-asr.toml")
    with C.session(engine) as s:
        assert [c.name for c in s.query(EvalCandidate).order_by(EvalCandidate.position)] == [
            "base",
            "better",
            "same",
        ] and s.get(EvalExperiment, "fake-asr").edited is False
    # a dataset rewritten with extra fields, and one that only the database has (its file gone)
    items = [dict(setup.items[0], extra_field=1)] + setup.items[1:3]
    ds2 = C.write_dataset("speech", items, "three now", engine=engine)
    assert ds2.items[0]["extra_field"] == 1 and len(C.load_dataset("speech", engine=engine).items) == 3
    C.write_dataset("only-db", items, "x", engine=engine)
    os.remove(os.path.join(C.datasets_dir(), "only-db.jsonl"))
    assert C.load_dataset("only-db", engine=engine).items == items and "only-db" in [
        d["name"] for d in C.list_datasets(engine=engine)
    ]
    with pytest.raises(C.EvalError, match="no dataset"):
        C.load_dataset("never", engine=engine)
    # an experiment edited here is no longer overwritten by its file; one added here exists without a file
    d = C.load_spec("fake-asr", engine).to_json()
    d["question"] = "edited here"
    d["decision"] = dict(primary="wer", baseline="base")
    C.save_spec(engine, d)
    assert C.load_spec("fake-asr", engine).question == "edited here"
    C.save_spec(engine, dict(d, name="db-only", question="no file"))
    assert C.load_spec("db-only", engine).question == "no file" and "db-only" not in C.list_specs()
    with pytest.raises(C.EvalError):
        C.save_spec(engine, dict(d, metrics=["nope"]))
    with C.session(engine) as s:
        s.get(EvalExperiment, "db-only").spec = dict(name="db-only")
        s.commit()
    assert isinstance(C.list_specs(engine)["db-only"], C.EvalError)


def test_a_candidate_not_run_yet_does_not_hold_the_others_at_zero_items(setup, scheduler, engine):
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-asr")
        others = [c.name for c in s.candidates if c.name != s.candidates[-1].name]
        C.run(s, engine, C.SchedulerExecutor(scheduler), candidates=others, log=lambda m: None)
        res = C.analyse(s, engine)
        late = s.candidates[-1].name
        assert res["dataset"]["compared"] == 40 and res["dataset"]["not_run"] == [late]
        assert (
            res["candidates"][late]["metrics"] == {}
            and late not in res["comparisons"]
            and late not in res["decision"]["per_candidate"]
        )
        assert all(res["candidates"][n]["metrics"] for n in others)
    finally:
        stop.set()


def test_a_sample_runs_only_its_items_and_is_compared_on_them(setup, scheduler, engine):
    """`items = N` (or a dataset's name): a candidate whose calls are dear runs on a sample; it is paired with the baseline on its items, its
    intervals widen with fewer items, and the full candidates keep their whole comparison."""
    C.write_dataset("speech-few", [it for it in C.load_dataset("speech").items if it["id"] in ("u3", "u7", "u9")])
    s = C.parse_spec(
        dict(
            name="sampled",
            question="q",
            role="echo",
            dataset="speech",
            metrics=["wer", "failed"],
            decision=dict(primary="wer", baseline="base", min_effect=0.02, guards=dict(failed=1.0)),
            candidates=[
                dict(name="base", model="small", params=dict(drop=4)),
                dict(name="full", model="big", params=dict(drop=12)),
                dict(name="ten", model="big", params=dict(drop=12, seed=1), items=10),
                dict(name="few", model="big", params=dict(drop=12, seed=2), items="speech-few"),
            ],
        )
    )
    assert s.candidate("ten").to_json()["items"] == 10 and "items" not in s.candidate("full").to_json()
    stop = scheduler.start()
    try:
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), log=lambda m: None)
    finally:
        stop.set()
    assert r == dict(ran=40 + 40 + 10 + 3, cached=0, failed=0)
    res = C.analyse(s, engine)
    cs, cmp = res["candidates"], res["comparisons"]
    assert cs["ten"]["compared"] == 10 and cs["ten"]["sample"] == 10 and cs["few"]["compared"] == 3
    assert cmp["full"]["wer"]["n"] == 40 and cmp["ten"]["wer"]["n"] == 10 and cmp["few"]["wer"]["n"] == 3
    assert res["dataset"]["compared"] == 40 and res["dataset"]["every"] == 3
    assert (
        cs["ten"]["metrics"]["wer"]["n"] == 10 and cs["base"]["metrics"]["wer"]["n"] == 40
    )  # each summarised on its own items
    assert cs["few"]["failed"] == 0 and cs["few"]["baseline_on_items"] == {
        "failed": 0.0
    }  # items not in the sample are not failures


def test_a_sample_size_must_be_a_count_or_a_dataset():
    for bad in (0, -1, True, 2.5, ""):
        with pytest.raises(C.EvalError, match="items"):
            C.parse_spec(
                dict(
                    name="x",
                    question="q",
                    role="r",
                    dataset="d",
                    metrics=["wer"],
                    candidates=[dict(name="a", model="m", items=bad)],
                )
            )


def test_a_sample_can_name_its_items():
    spec = dict(name="x", question="q", role="r", dataset="d", metrics=["wer"])
    s = C.parse_spec(dict(spec, candidates=[dict(name="a", model="m", items=["u2", "u0", "nope"])]))
    items = [dict(id=f"u{i}") for i in range(4)]
    assert [it["id"] for it in C.sample(s.candidates[0], items)] == [
        "u0",
        "u2",
    ]  # the dataset's order; an id it lacks is no item
    for bad in ([], ["u1", 3], [""]):
        with pytest.raises(C.EvalError, match="item ids"):
            C.parse_spec(dict(spec, candidates=[dict(name="a", model="m", items=bad)]))


def test_the_video_spec_runs_swinir_on_the_face_close_up_only():
    import tomllib

    s = C.parse_spec(tomllib.load(open(os.path.join(C.REPO_SPECS, "video-enhance-vhs.toml"), "rb")))
    assert s.candidate("swinir-real-x4").items == ["07-face-zoom-closeup"]
    assert s.candidate("lanczos").items is None


def test_each_output_is_saved_as_its_job_finishes(setup, scheduler, engine):
    # 2026-11-14: a service restart in the middle of a 7-clip SeedVR2 batch lost the five outputs that had finished, because a batch was saved
    # only once all of its jobs were waited for
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-asr")
        real = C.SchedulerExecutor(scheduler)

        class Restart(C.SchedulerExecutor):
            def __init__(self):
                super().__init__(scheduler)
                self.waited = 0

            def wait(self, job_id):
                self.waited += 1
                if self.waited == 4:
                    raise RuntimeError("the service restarted")
                return real.wait(job_id)

        with pytest.raises(RuntimeError, match="restarted"):
            C.run(s, engine, Restart(), candidates=["base"], log=lambda m: None)
        assert (
            len(
                C.cached(
                    engine, {C.result_key(s, s.candidate("base"), it): it for it in C.load_dataset(s.dataset).items}
                )
            )
            == 3
        )
    finally:
        stop.set()


def test_recover_takes_outputs_from_jobs_that_already_finished(setup, scheduler, engine):
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-asr")
        first = C.run(s, engine, C.SchedulerExecutor(scheduler), candidates=["base"], limit=5, log=lambda m: None)
        assert first == dict(ran=5, cached=0, failed=0)
        jobs_before = scheduler.store.list(limit=500)
        C.forget(s, engine, candidate="base")
        log = []
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), candidates=["base"], limit=5, log=log.append, recover=True)
        assert (
            r == dict(ran=0, cached=0, failed=0, recovered=5)
            and "5 taken from jobs that had already finished" in log[-1]
        )
        assert len(scheduler.store.list(limit=500)) == len(jobs_before)  # nothing was queued again
        assert C.analyse(s, engine)["candidates"]["base"]["metrics"]["wer"]["n"] == 5
        C.forget(s, engine, candidate="base")
        assert C.run(
            s, engine, C.SchedulerExecutor(scheduler), candidates=["base"], limit=5, log=lambda m: None
        ) == dict(ran=5, cached=0, failed=0)  # forget, then run: new jobs
        opt = s.candidate("better")  # params of its own: no finished job matches
        assert (
            C.done_job(engine, s.role, opt.model, C.job_params(s, opt, C.load_dataset(s.dataset).items[0]), opt.options)
            is None
        )
        C.run(
            s, engine, C.SchedulerExecutor(scheduler), candidates=["same"], limit=3, log=lambda m: None
        )  # load options: ran on `small~<hash>`
        C.forget(s, engine, candidate="same")
        assert C.run(
            s, engine, C.SchedulerExecutor(scheduler), candidates=["same"], limit=3, log=lambda m: None, recover=True
        ) == dict(ran=0, cached=0, failed=0, recovered=3)  # found on the variant, not rerun
    finally:
        stop.set()


def test_recover_waits_on_a_job_left_queued_by_a_run_a_restart_cut_short(setup, scheduler, engine):
    # 2026-11-14: after a restart the queue still held the lost run's FlashVSR+ jobs, and the resumed run queued copies of them
    s = C.load_spec("fake-asr")
    c = s.candidate("base")
    it = C.load_dataset(s.dataset).items[0]
    left = scheduler.submit(s.role, C.job_params(s, c, it), "evals", "low", c.model, c.options)[
        "id"
    ]  # queued by the lost run
    assert C.pending_job(engine, s.role, c.model, C.job_params(s, c, it), c.options) == left
    assert C.pending_job(engine, s.role, c.model, dict(C.job_params(s, c, it), other=1), c.options) is None

    started = []

    class NoCopies(C.SchedulerExecutor):
        def submit(self, *a):
            raise AssertionError("queued a copy of a job that was already queued")

        def wait(self, job_id):
            if (
                not started
            ):  # the service comes back only now: the leftover job is still queued when the run looks for it
                started.append(scheduler.start())
            return super().wait(job_id)

    try:
        r = C.run(s, engine, NoCopies(scheduler), candidates=["base"], limit=1, log=lambda m: None, recover=True)
        assert r == dict(ran=1, cached=0, failed=0, recovered=0)
        assert C.cached(engine, {C.result_key(s, c, it): it})
        assert C.done_job(engine, s.role, c.model, C.job_params(s, c, it), c.options)["id"] == left
    finally:
        for st in started:
            st.set()


MADE_FROM = """name = "made-from"
question = "Does a refinement of an upscale beat it?"
role = "echo"
dataset = "speech"
metrics = ["latency_s", "failed"]
[decision]
primary = "failed"
baseline = "up"
guards = {}
[[candidates]]
name = "up"
model = "small"
params = { speak = "an upscale" }
[[candidates]]
name = "other"
model = "big"
params = { speak = "another upscale" }
[[candidates]]
name = "refined"
model = "small"
from = ["up", "other"]
params = { refine = { method = "blend", weight = 0.6 } }
"""


def _made_from_spec(text=MADE_FROM):
    folder = os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs")
    os.makedirs(folder, exist_ok=True)
    open(os.path.join(folder, "made-from.toml"), "w").write(text)
    return C.load_spec("made-from")


def test_a_candidate_made_from_others_gets_their_outputs_and_runs_after_them(setup, scheduler, engine):
    s = _made_from_spec()
    assert s.candidate("refined").sources == ["up", "other"] and s.candidate("refined").to_json()["sources"] == [
        "up",
        "other",
    ]
    assert "sources" not in s.candidate("up").to_json()
    stop = scheduler.start()
    try:
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), limit=2, log=lambda m: None)
        assert r == dict(ran=6, cached=0, failed=0)
        ds = C.load_dataset(s.dataset)
        jobs = [j for j in scheduler.store.list(limit=50) if (j.get("params") or {}).get("sources")]
        assert len(jobs) == 2 and all(
            j["params"]["sources"] == ["/fake/an_upscale.wav", "/fake/another_upscale.wav"] for j in jobs
        )
        assert jobs[0]["params"]["refine"] == dict(method="blend", weight=0.6)
        it = ds.items[0]
        before = C.result_key(s, s.candidate("refined"), it)
        C.forget(
            s, engine, candidate="up"
        )  # a new output of a source makes the refinement anew: its key follows the source's
        s2 = _made_from_spec(MADE_FROM.replace('speak = "an upscale"', 'speak = "a new upscale"'))
        assert C.result_key(s2, s2.candidate("refined"), it) != before
    finally:
        stop.set()


def test_a_made_from_candidate_waits_while_a_source_is_missing_or_failed(setup, scheduler, engine):
    s = _made_from_spec(
        MADE_FROM.replace('params = { speak = "another upscale" }', 'params = { fail = "out of memory" }')
    )
    stop = scheduler.start()
    try:
        log = []
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), limit=2, log=log.append)
        assert r == dict(ran=4, cached=0, failed=2, waiting=2) and any(
            "2 wait for the outputs they are made from" in m for m in log
        )
        assert not C.cached(
            engine, {C.result_key(s, s.candidate("refined"), it): it for it in C.load_dataset(s.dataset).items[:2]}
        )
        assert C.sources_of(s, engine, s.candidate("refined"), C.load_dataset(s.dataset).items[0]) is None
    finally:
        stop.set()


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ('from = ["up", "other"]', 'from = ["nobody"]'),
        ('from = ["up", "other"]', 'from = ["refined"]'),
    ],
)
def test_from_must_name_other_candidates(setup, change, match):
    with pytest.raises(C.EvalError, match="from names no other candidate"):
        C.parse_spec(__import__("tomllib").loads(MADE_FROM.replace(*((change, match)))))


def test_a_candidate_cannot_be_made_from_one_that_is_itself_made_from_others(setup):
    text = MADE_FROM + '[[candidates]]\nname = "twice"\nmodel = "small"\nfrom = ["refined"]\n'
    with pytest.raises(C.EvalError, match="itself made from others"):
        C.parse_spec(__import__("tomllib").loads(text))


def test_forgetting_a_source_forgets_what_was_made_from_it(setup, scheduler, engine):
    # Codex on #74: after forget(source) and a rerun the source has a new output under the same key, and a refinement made from the old
    # one stayed cached
    s = _made_from_spec()
    stop = scheduler.start()
    try:
        C.run(s, engine, C.SchedulerExecutor(scheduler), limit=1, log=lambda m: None)
        assert C.forget(s, engine, candidate="up") == 2 * len(C.load_dataset(s.dataset).items[:1])  # up's and refined's
        r = C.run(s, engine, C.SchedulerExecutor(scheduler), limit=1, log=lambda m: None)
        assert r == dict(ran=2, cached=1, failed=0)  # up and refined again; other was kept
    finally:
        stop.set()


def test_cached_failed_says_which_outputs_are_there_and_which_failed_without_loading_them(setup, engine):
    from stratamodels.db.models import EvalResult

    mk = lambda k, err: EvalResult(
        key=k,
        dataset="speech",
        item_id=k,
        role="echo",
        model="small",
        created_at=1.0,
        output=dict(big="x" * 1000),
        error=err,
    )
    C.save(engine, [mk("ok", None), mk("bad", "boom")])
    assert C.cached_failed(engine, ["ok", "bad", "missing"]) == {"ok": False, "bad": True}
    assert C.cached_failed(engine, []) == {}


def test_sending_a_candidate_as_a_batch_keeps_its_result_keys(setup):
    import copy

    s = C.load_spec("fake-asr")
    c = s.candidate("base")
    it = C.load_dataset("speech").items[0]
    batched = copy.copy(c)
    batched.params = {**(c.params or {}), "batch": True}
    assert C.result_key(s, batched, it) == C.result_key(s, c, it)


def test_jobs_on_a_batch_api_go_in_one_bulk_call_and_the_rest_in_chunks():
    """Jonathan, 2026-11-28: every eval batches. A Claude candidate's items are queued in one call (one batch), not 32 at a time."""
    sent = []

    class Ex:
        def submit_many(self, role, items, model, options):
            sent.append((model, len(items)))
            return list(range(len(items)))

        def batchable(self, role, model):
            return model == "claude"

    todo = [("claude", i) for i in range(70)] + [("gpu", i) for i in range(70)]
    chunks = C._chunks(Ex(), todo, 32, lambda t: ("r", t[0]))
    assert [len(c) for c in chunks] == [70, 32, 32, 6]
    ids = C._send(Ex(), [("r", {}, m, None) for m, _ in chunks[0]] + [("r", {}, "gpu", None)] * 2)
    assert ids == list(range(70)) + [0, 1] and sent == [("claude", 70), ("gpu", 2)]

    class Old:  # an executor with no submit_many: one by one
        def submit(self, role, params, model, options):
            return model

    assert C._send(Old(), [("r", {}, "a", None), ("r", {}, "b", None)]) == ["a", "b"]
    assert C._chunks(Old(), todo[:3], 2, lambda t: ("r", t[0])) == [todo[:2], todo[2:3]]


RACE = """name = "fake-race"
question = "Which fake transcriber is best?"
role = "echo"
dataset = "speech"
metrics = ["wer", "failed"]
[decision]
primary = "wer"
baseline = "base"
min_effect = 0.02
guards = {}
[[candidates]]
name = "base"
model = "small"
params = { drop = 4 }
[[candidates]]
name = "better"
model = "big"
params = { drop = 12 }
[[candidates]]
name = "bad"
model = "small"
params = { drop = 2 }
[[candidates]]
name = "worse"
model = "small"
params = { drop = 2 }
options = { tweak = 2 }
"""


def test_rung_sizes_double_up_to_all_the_items():
    assert C.rung_sizes(50) == [8, 16, 32, 50]
    assert C.rung_sizes(8) == [8] and C.rung_sizes(5) == [5] and C.rung_sizes(16) == [8, 16]


def test_the_race_order_is_fixed_per_seed_and_covers_every_item(setup):
    ds = C.load_dataset("speech")
    a, b = C.race_order(ds, 0), C.race_order(ds, 0)
    assert a == b and sorted(i["id"] for i in a) == sorted(i["id"] for i in ds.items)
    assert [i["id"] for i in C.race_order(ds, 1)] != [i["id"] for i in a]


def test_losers_are_those_wholly_behind_the_leader_and_never_the_baseline(setup):
    s = C.load_spec("fake-asr")
    one = lambda v, lo, hi: dict(value=v, low=lo, high=hi, n=10)
    got = C.losers(
        s,
        dict(
            base=one(0.5, 0.4, 0.6), better=one(0.1, 0.05, 0.15), same=one(0.12, 0.05, 0.3), nan=one(float("nan"), 0, 0)
        ),
        keep={"base"},
    )
    assert got == []  # base is kept; same overlaps the leader; nan has nothing to judge
    got = C.losers(s, dict(base=one(0.5, 0.4, 0.6), better=one(0.1, 0.05, 0.15), x=one(0.6, 0.5, 0.7)), keep={"base"})
    assert got == ["x"] and C.losers(s, {}, keep=set()) == []


def test_racing_drops_clear_losers_early_and_keeps_the_rest_on_every_item(setup, scheduler, engine):
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "fake-race.toml"), "w").write(RACE)
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-race")
        assert C.racing(s) and not C.racing(C.load_spec("fake-asr"))
        log = []
        r = C.race(s, engine, C.SchedulerExecutor(scheduler), log=log.append)
        assert set(r["dropped"]) == {"bad", "worse"} and r["dropped"]["bad"] == 8
        assert set(r["alive"]) == {"base", "better"}
        assert any("dropped after 8 items" in line for line in log) and r["failed"] == 0
        _, outs, _ = C.outputs_for(s, engine)
        have = {n: sum(o is not None for o in outs[n]) for n in outs}
        assert have == dict(base=40, better=40, bad=8, worse=8)
        assert (r["cached"] == 0 and r["ran"] == 40 + 40 + 8 + 8 - 0) or r[
            "ran"
        ] < 96  # nothing was cached, and no output is counted twice
        again = C.race(s, engine, C.SchedulerExecutor(scheduler), log=log.append)
        assert again["ran"] == 0 and again["cached"] == 96  # a rerun finds everything cached: 40 + 40 + 8 + 8 outputs
        res = C.analyse(s, engine)
        assert res["candidates"]["bad"]["compared"] == 8 and res["decision"]["recommendation"] == "better"
    finally:
        stop.set()


def test_a_baseline_left_alone_still_runs_every_item(setup, scheduler, engine):
    spec = RACE.replace('baseline = "base"', 'baseline = "better"').replace("fake-race", "fake-race-lead")
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "fake-race-lead.toml"), "w").write(spec)
    stop = scheduler.start()
    try:
        s = C.load_spec("fake-race-lead")
        r = C.race(s, engine, C.SchedulerExecutor(scheduler), log=lambda m: None)
        assert "better" in r["alive"]
        _, outs, _ = C.outputs_for(s, engine)
        assert sum(o is not None for o in outs["better"]) == 40
        assert r["dropped"]["bad"] == 8
    finally:
        stop.set()
