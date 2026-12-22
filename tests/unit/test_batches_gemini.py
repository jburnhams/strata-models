"""Jobs sent through the Gemini Batch API (stratamodels.batches, the batch_* functions of runtimes/gemini.py), the vendor faked at its HTTP
calls. The shapes are the real API's (a batch tried on 2026-12-09)."""

import json
from types import SimpleNamespace

import pytest
from cloudfakes import key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import batches, settings, spend
from stratamodels.registry import Registry
from stratamodels.runtimes import RunError, claude, cloud, delegate, gemini, meta
from stratamodels.scheduler import Scheduler
from stratamodels.store import memory_store

PRICE = dict(input=1.0, output=5.0)  # USD per million tokens: the batch price is half
HOST = "https://generativelanguage.googleapis.com"


class Google:
    """The Files and Batch APIs behind cloud.send: the uploaded lines, the batch's state, and its results file."""

    def __init__(self):
        self.calls, self.uploaded, self.made = [], [], []
        self.state, self.stats, self.lines, self.refuse = "BATCH_STATE_RUNNING", {}, [], None
        self.upload_url = HOST + "/upload/v1beta/files?upload_id=1"

    def __call__(self, url, data=None, headers=None, method="POST", timeout=600):
        self.calls.append((method, url, headers))
        if self.refuse:
            raise self.refuse
        if url == HOST + "/upload/v1beta/files":
            return b"{}", {"x-goog-upload-url": self.upload_url}
        if url == self.upload_url:
            self.uploaded.append([json.loads(line) for line in data.decode().splitlines()])
            return json.dumps({"file": {"name": "files/in"}}).encode(), {}
        if url.endswith(":batchGenerateContent"):
            self.made.append((url, json.loads(data)))
            return json.dumps({"name": f"batches/b{len(self.made)}"}).encode(), {}
        if url.startswith(HOST + "/download/"):
            return "".join(json.dumps(x) + "\n" for x in self.lines).encode(), {}
        done = self.state in gemini.ENDED
        b = dict(metadata=dict(state=self.state, batchStats=self.stats), done=done)
        if done and self.lines:
            b["response"] = {"responsesFile": "files/out"}
        return json.dumps(b).encode(), {}


def reply(text="a harbour", tokens_in=1000, tokens_out=200, finish="STOP"):
    return dict(
        candidates=[dict(content=dict(parts=[dict(text=text)]), finishReason=finish)],
        usageMetadata=dict(promptTokenCount=tokens_in, candidatesTokenCount=tokens_out),
        modelVersion="gemini-x",
    )


def model(keys, **options):
    return dict(
        runtime="gemini-api",
        roles=["caption"],
        vram_gb=0,
        options=dict(model="gemini-x", price=PRICE, keys=keys, **options),
    )


@pytest.fixture
def sch(clock, tmp_path, monkeypatch):
    reg = Registry.from_dict(
        dict(
            roles=dict(caption=dict(model="paid")),
            models=dict(paid=model(["gemini"]), mixed=model(["gemini-free", "gemini"]), free=model(["gemini-free"])),
        )
    )
    st = memory_store(clock)
    settings.bind(st.engine)
    spend.bind(st)
    monkeypatch.setattr(spend, "_reserved", {})
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-key", GEMINI_FREE_API_KEY="free-key")
    s = Scheduler(st, reg, str(tmp_path / "models"), probe=lambda: None, clock=clock)
    s.google = Google()
    monkeypatch.setattr(cloud, "send", s.google)
    settings.save(dict(gemini_budget_usd=1.0))
    yield s
    spend.bind(None)
    settings.bind(None)


def caption(sch, n, model="paid", priority="low", **params):
    items = [dict(prompt=f"describe {i}", max_tokens=100, **params) for i in range(n)]
    return [sch.store.get(i) for i in sch.submit_many("caption", items, "app", priority=priority, model=model)]


def marked(jobs):
    return {batches.wants(j["params"]) for j in jobs}


def test_which_jobs_are_batched_depends_on_the_models_keys(sch):
    assert marked(caption(sch, 1)) == {True}  # as Claude
    assert marked(caption(sch, 1, priority="high")) == {False}
    assert marked(caption(sch, 2, priority="high")) == {True}
    assert marked(caption(sch, 1, model="mixed")) == {True}  # the free key first: still batched
    assert marked(caption(sch, 1, model="mixed", priority="high")) == {False}
    assert marked(caption(sch, 25, model="free")) == {False}  # never on the free key
    models = sch.registry.models
    assert [sch.batcher.one_lot(models[k]) for k in ("paid", "mixed", "free")] == [True, True, False]


def test_image_generation_models_are_always_batched_even_at_high_priority(clock, tmp_path, monkeypatch):
    reg = Registry.from_dict(
        dict(
            roles={"image-generate": dict(model="nb3"), "custom-img": dict(model="mode_only")},
            models=dict(
                nb3=dict(
                    runtime="gemini-api",
                    roles=["image-generate"],
                    vram_gb=0,
                    options=dict(
                        model="gemini-nano-banana-3",
                        mode="image",
                        max_image_size="8K",
                        price=dict(input=1.5, output=7.5, image_output=30.0),
                        keys=["gemini"],
                    ),
                ),
                role_only=dict(
                    runtime="gemini-api",
                    roles=["image-generate"],
                    vram_gb=0,
                    options=dict(model="gemini-x", price=PRICE, keys=["gemini"]),
                ),
                mode_only=dict(
                    runtime="gemini-api",
                    roles=["custom-img"],
                    vram_gb=0,
                    options=dict(model="gemini-x", mode="image", price=PRICE, keys=["gemini"]),
                ),
                local_img=dict(
                    runtime="venv-worker",
                    roles=["image-generate"],
                    vram_gb=8,
                    options=dict(worker="flux"),
                ),
            ),
        )
    )
    st = memory_store(clock)
    settings.bind(st.engine)
    spend.bind(st)
    monkeypatch.setattr(spend, "_reserved", {})
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-key")
    s = Scheduler(st, reg, str(tmp_path / "models"), probe=lambda: None, clock=clock)
    google = Google()
    monkeypatch.setattr(cloud, "send", google)
    settings.save(dict(gemini_budget_usd=10.0))
    try:
        # Both signals tested independently: role-only (no mode="image") and mode-only (no image-generate role)
        j_role = s.submit("image-generate", dict(prompt="a fox"), "web", priority="high", model="role_only")
        j_mode = s.submit("custom-img", dict(prompt="a fox"), "web", priority="high", model="mode_only")
        assert batches.wants(j_role["params"]) is True
        assert batches.wants(j_mode["params"]) is True

        # Single high-priority submit and single-item submit_many are both batched on nb3
        j_single = s.submit("image-generate", dict(prompt="a fox"), "web", priority="high", model="nb3")
        (j_bulk_id,) = s.submit_many("image-generate", [dict(prompt="a fox")], "web", priority="high", model="nb3")
        assert batches.wants(j_single["params"]) is True
        assert batches.wants(s.store.get(j_bulk_id)["params"]) is True

        # Size-group requests resolving to a batchable image model are also batched (with GROUP stripped)
        monkeypatch.setattr(
            s,
            "_resolve",
            lambda role, model, app, params, options, prefer=None, reasons=(None,): (reg.models["nb3"], ["role_only"]),
        )
        monkeypatch.setattr(s, "_grouped", lambda model, m: model == "medium")
        j_grp = s.submit("image-generate", dict(prompt="a fox"), "web", priority="high", model="medium")
        (j_grp_bulk_id,) = s.submit_many(
            "image-generate", [dict(prompt="a fox")], "web", priority="high", model="medium"
        )
        assert batches.wants(j_grp["params"]) is True and "_group" not in j_grp["params"]
        assert batches.wants(s.store.get(j_grp_bulk_id)["params"]) is True
        assert "_group" not in s.store.get(j_grp_bulk_id)["params"]

        # End-to-end: stepping the batcher actually uploads and submits the batched high-priority image jobs
        sent_batches = s.batcher.step()
        nb3_batch = next(b for b in sent_batches if b["model_key"] == "nb3")
        assert nb3_batch["vendor_id"].startswith("batches/") and len(nb3_batch["jobs"]) == 4

        # Local non-batchable image models are unaffected
        monkeypatch.undo()
        key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-key")
        j_local = s.submit("image-generate", dict(prompt="a fox"), "web", priority="high", model="local_img")
        assert batches.wants(j_local["params"]) is False
    finally:
        spend.bind(None)
        settings.bind(None)


def test_batch_min_of_each_runtime():
    assert batches.batch_min(claude, {}) == 1
    assert batches.batch_min(meta, {}) is None  # Meta has no batch API
    assert batches.batch_min(gemini, {}) is None
    assert batches.batch_min(gemini, dict(keys=["gemini", "gemini-free"])) == 1
    assert batches.batch_min(gemini, dict(keys=["gemini-free", "gemini"])) == 1


def test_only_a_model_whose_single_calls_are_batched_is_asked_through_the_service(sch, monkeypatch):
    monkeypatch.setattr(delegate, "_registry", lambda: sch.registry)
    assert [delegate._as_job(k) for k in ("paid", "mixed", "free")] == [True, True, False]


def test_a_batch_is_uploaded_with_the_paid_key_and_collected_at_half_price(sch, clock):
    jobs = caption(sch, 3, schema=dict(type="object"))
    (b,) = sch.batcher.step()
    (sent,) = sch.google.uploaded
    assert [x["key"] for x in sent] == [f"job-{j['id']}" for j in jobs]
    assert sent[0]["request"]["contents"] == [{"role": "user", "parts": [{"text": "describe 0"}]}]
    assert sent[0]["request"]["generationConfig"]["responseMimeType"] == "application/json"
    url, made = sch.google.made[0]
    assert url == HOST + "/v1beta/models/gemini-x:batchGenerateContent"
    assert made["batch"]["input_config"] == {"file_name": "files/in"}
    assert {h["x-goog-api-key"] for _, _, h in sch.google.calls} == {"paid-key"}
    assert (b["vendor_id"], b["provider"], b["status"]) == ("batches/b1", "gemini", "submitted")
    held = spend.state("gemini")["reserved"]
    assert held == pytest.approx(sum(b["jobs"].values()), abs=1e-6) and held > 0  # the state is rounded

    sch.google.stats = dict(requestCount="3")
    clock.t += 61
    (b,) = sch.batcher.step()
    assert (b["vendor_status"], b["counts"]["processing"]) == ("in_progress", 3)

    sch.google.state = "BATCH_STATE_SUCCEEDED"
    sch.google.stats = dict(requestCount="3", successfulRequestCount="2", failedRequestCount="1")
    sch.google.lines = [
        dict(key=f"job-{jobs[0]['id']}", response=reply('{"a": 1}')),
        dict(key=f"job-{jobs[1]['id']}", error=dict(code=3, message="bad picture")),
        dict(key=f"job-{jobs[2]['id']}", response=reply("", finish="SAFETY")),
    ]
    clock.t += 61
    (b,) = sch.batcher.step()
    assert b["status"] == "ended" and b["counts"]["succeeded"] == 2
    done, bad, blocked = (sch.store.get(j["id"]) for j in jobs)
    half = (1000 * 1.0 + 200 * 5.0) / 1e6 / 2
    assert done["status"] == "done" and done["result"]["json"] == {"a": 1}
    assert done["result"]["cost_usd"] == pytest.approx(half, abs=1e-6)
    assert (done["result"]["batch"], done["result"]["provider"]) == ("batches/b1", "gemini")
    assert bad["status"] == "failed" and "bad picture" in bad["error"]
    assert blocked["status"] == "failed" and "declined" in blocked["error"]
    st = spend.state("gemini")
    assert st["reserved"] == 0 and st["batch_calls"] == 3
    assert st["spent"] == pytest.approx(2 * half)  # the errored one costs nothing


def test_a_chat_answer_from_a_batch_reads_as_one_made_at_once(sch):
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]
    (j,) = (sch.store.get(i) for i in sch.submit_many("caption", [dict(messages=msgs)], "app", model="paid"))
    (b,) = sch.batcher.step()
    assert b["jobs"][str(j["id"])] < 0.011  # a picture is bounded as IMAGE_TOKENS, not as its base64
    sch.google.state = "BATCH_STATE_SUCCEEDED"
    sch.google.lines = [dict(key=f"job-{j['id']}", response=reply("hi", finish="MAX_TOKENS")), dict(key="other")]
    sch.batcher.poll(b)
    r = sch.store.get(j["id"])["result"]
    assert (r["finish"], r["stop_reason"], r["batch_id"], r["tool_calls"]) == ("length", "length", "batches/b1", [])


@pytest.mark.parametrize(("state", "count"), [("BATCH_STATE_EXPIRED", "expired"), ("BATCH_STATE_FAILED", "errored")])
def test_a_batch_that_ends_without_results_fails_its_jobs_at_no_cost(sch, state, count):
    (j,) = caption(sch, 1)
    (b,) = sch.batcher.step()
    sch.google.state, sch.google.stats = state, dict(requestCount="1")
    b = sch.batcher.poll(b)
    assert b["status"] == "ended" and b["counts"][count] == 1
    assert "without an answer" in sch.store.get(j["id"])["error"]
    assert spend.state("gemini")["spent"] == 0 and spend.state("gemini")["reserved"] == 0


@pytest.mark.parametrize(
    ("break_it", "why"),
    [
        (lambda g: setattr(g, "refuse", cloud.HttpError(400, "nope")), "refused the batch"),
        (lambda g: setattr(g, "refuse", RunError("could not reach it")), "could not reach"),
        (lambda g: setattr(g, "upload_url", "https://elsewhere.example/u"), "no upload address"),
    ],
)
def test_a_batch_that_cannot_be_sent_fails_its_jobs_and_frees_the_budget(sch, break_it, why):
    break_it(sch.google)
    (j,) = caption(sch, 1)
    (b,) = sch.batcher.step()
    assert b["status"] == "failed" and why in sch.store.get(j["id"])["error"]
    assert spend.state("gemini")["reserved"] == 0


def test_an_unreadable_answer_to_the_upload_is_a_run_error(sch, monkeypatch):
    replies = [(b"{}", {"x-goog-upload-url": HOST + "/u"}), (b"not json", {})]
    monkeypatch.setattr(cloud, "send", lambda *a, **kw: replies.pop(0))
    with pytest.raises(RunError, match="could not be read"):
        gemini.batch_submit(dict(model="gemini-x"), [("job-1", {})])


def test_without_the_paid_key_a_batch_is_not_sent(sch, tmp_path, monkeypatch):
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-key")
    with pytest.raises(RunError, match="GEMINI_API_KEY"):
        gemini.batch_submit(SimpleNamespace(), [])
    assert sch.google.calls == []


def test_the_jobs_own_options_decide_whether_it_is_batched(sch):
    j = sch.submit("caption", dict(prompt="p"), "app", priority="low", model="paid", options=dict(keys=["gemini-free"]))
    assert not batches.wants(j["params"])
    (i,) = sch.submit_many(
        "caption", [dict(prompt="p")], "app", priority="low", model="free", options=dict(keys=["gemini"])
    )
    assert batches.wants(sch.store.get(i)["params"])


def test_the_reservation_bounds_documents_and_definitions_by_their_bytes():
    def part(mime):
        return dict(contents=[dict(role="user", parts=[dict(inline_data=dict(mime_type=mime, data="A" * 50_000))])])

    assert gemini._bound(part("image/png")) < 11_000 < 50_000 < gemini._bound(part("application/pdf"))
    tool = dict(contents=[], tools=[dict(properties=dict(inline_data="B" * 50_000))])
    assert gemini._bound(tool) > 50_000


def test_the_reservation_covers_a_price_that_rises_before_the_batch_ends(sch, monkeypatch):
    handle = dict(price=[PRICE, dict({"from": "2027-01-01"}, input=2.0, output=10.0)], effort=None)
    monkeypatch.setattr(spend, "clock", lambda: 1_798_700_000.0)  # 2026-12-31
    _, later, _ = gemini.batch_request(handle, dict(prompt="p"))
    monkeypatch.setattr(spend, "clock", lambda: 1_797_000_000.0)  # mid December
    _, now, _ = gemini.batch_request(handle, dict(prompt="p"))
    assert later == pytest.approx(2 * now)
