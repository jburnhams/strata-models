"""The HTTP API (stratamodels.server.app) over the fake scheduler: jobs, waiting, leases, the registry, status, usage, settings."""

import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import uvicorn
from cloudfakes import ledger  # noqa: F401  (fixture)
from fastapi.testclient import TestClient

from stratamodels import gpu
from stratamodels.registry import Registry
from stratamodels.server import app as server_app
from stratamodels.server.app import create_app
from stratamodels.store import summary_row


@pytest.fixture
def client(scheduler):
    h = gpu.History(scheduler.probe, every_s=5)
    h.sample()
    return TestClient(create_app(scheduler, h))


def worker(scheduler, n=1):
    """Handle `n` jobs or leases on a thread, as the real worker would, so a waiting request sees the job finish. It keeps stepping until
    each has turned up (up to 30 s): a fixed sleep raced a slow runner's request, which then waited forever for a step already taken."""

    def go():
        end = time.monotonic() + 30
        done = 0
        while done < n and time.monotonic() < end:
            time.sleep(0.02)
            if scheduler.step() is not None:
                done += 1

    t = threading.Thread(target=go)
    t.start()
    return t


def test_landing_page_and_built_static_index(scheduler, tmp_path, monkeypatch):
    monkeypatch.setattr(server_app, "STATIC", str(tmp_path / "none"))
    c = TestClient(create_app(scheduler))
    assert "strata-models" in c.get("/").text and c.get("/api/health").json() == dict(
        ok=True, version="0.1.0", gpu=True
    )
    assert c.get("/api/gpu/history").json() == dict(every_s=None, samples=[])
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<h1>built</h1>", encoding="utf8")
    (static / "assets" / "a.js").write_text("1", encoding="utf8")
    monkeypatch.setattr(server_app, "STATIC", str(static))
    c2 = TestClient(create_app(scheduler))
    assert c2.get("/").text == '<base href="./"><h1>built</h1>' and c2.get("/assets/a.js").text == "1"
    assert (
        c2.get("/evals/x").text == '<base href="../"><h1>built</h1>'
    )  # a reload deep in the app gets its page, based back at the root
    assert c2.get("/api/nothing").status_code == 404


def test_many_jobs_in_one_call(client, scheduler):
    r = client.post("/api/jobs/bulk", json=dict(role="echo", items=[dict(x=1), dict(x=2)], app="bh", priority="low"))
    assert r.status_code == 201 and r.json() == dict(ids=[1, 2])
    assert [(j["params"], j["priority"]) for j in scheduler.store.queued()] == [(dict(x=1), "low"), (dict(x=2), "low")]
    assert client.post("/api/jobs/bulk", json=dict(role="nope", items=[{}])).status_code in (400, 404, 422)
    assert len(scheduler.store.queued()) == 2  # nothing queued for a refused call


def test_a_submission_named_twice_is_one_job(client, scheduler):
    def send(items, keys, app="bh"):
        body = dict(role="echo", items=items, app=app, priority="low", keys=keys)
        return client.post("/api/jobs/bulk", json=body)

    first = send([dict(x=1)], ["run 1 turn 0"]).json()["ids"]
    assert send([dict(x=1)], ["run 1 turn 0"]).json()["ids"] == first
    assert send([dict(x=2), dict(x=1)], ["run 2 turn 0", "run 1 turn 0"]).json()["ids"][1] == first[0]
    assert len(scheduler.store.queued()) == 2
    assert send([dict(x=1)], ["run 1 turn 0"], app="other").json()["ids"] != first  # a name is the app's own
    scheduler.store.update(first[0], status="failed")
    assert send([dict(x=1)], ["run 1 turn 0"]).json()["ids"] == first  # whatever became of it
    for bad in (["a", "a"], ["a"], ["a", ""], ["a", "k" * 201], ["a", "b\x00"]):
        assert send([dict(x=1), dict(x=2)], bad).status_code == 400
    assert len(scheduler.store.queued()) == 2


def test_a_name_asked_for_twice_at_once_queues_one_job(scheduler, monkeypatch):
    """The second call arrives while the first is between its lookup and its insert."""
    real, both = scheduler.store.submitted, threading.Barrier(2)

    def slow(app, keys):
        found = real(app, keys)
        with contextlib.suppress(threading.BrokenBarrierError):  # with the lock, only one call is ever here
            both.wait(timeout=0.5)
        return found

    monkeypatch.setattr(scheduler.store, "submitted", slow)
    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(lambda _: scheduler.submit_many("echo", [dict(x=1)], "bh", keys=["k"]), range(2)))
    assert ids[0] == ids[1] and len(scheduler.store.queued()) == 1


def test_submit_poll_and_list_jobs(client, scheduler):
    j = client.post("/api/jobs", json=dict(role="echo", params=dict(x=1), app="bh")).json()
    assert j["status"] == "queued" and client.get(f"/api/jobs/{j['id']}").json()["status"] == "queued"
    t = worker(scheduler)
    done = client.get(f"/api/jobs/{j['id']}", params=dict(wait=5)).json()
    t.join()
    assert done["status"] == "done" and done["result"]["echo"] == dict(x=1)
    for _ in range(3):
        client.post("/api/jobs", json=dict(role="echo", app="other"))
    page = client.get("/api/jobs", params=dict(limit=2)).json()
    assert [x["id"] for x in page["items"]] == [4, 3] and page["next"] == 3
    assert [x["id"] for x in client.get("/api/jobs", params=dict(before=3, limit=2)).json()["items"]] == [2, 1]
    assert [x["app"] for x in client.get("/api/jobs", params=dict(app="bh")).json()["items"]] == ["bh"] and client.get(
        "/api/jobs", params=dict(app="bh")
    ).json()["next"] is None
    assert client.delete("/api/jobs/4").json()["status"] == "cancelled"
    assert client.get("/api/jobs/99").status_code == 404
    assert client.post("/api/jobs", json=dict(role="nope", app="x")).status_code == 400
    assert (
        client.post("/api/jobs", json=dict(role="echo", app="x", priority="now"))
        .json()["detail"]
        .startswith("priority")
    )


def test_a_single_job_is_high_priority_and_never_batched(client, scheduler):
    j = client.post("/api/jobs", json=dict(role="echo", params=dict(x=1, batch=True), app="bh")).json()
    assert (j["priority"], j["params"]) == ("high", dict(x=1))
    assert (
        client.post("/api/jobs", json=dict(role="echo", app="bh", priority="interactive")).json()["priority"] == "high"
    )
    for path, body in (("/api/jobs", dict(role="echo")), ("/api/run/echo", {})):
        for p in ("normal", "low"):
            r = client.post(path, json=dict(body, app="bh", priority=p))
            assert r.status_code == 400 and "POST /api/jobs/bulk" in r.json()["detail"]
    assert len(scheduler.store.queued()) == 2


def test_run_waits_for_the_result_or_says_why_not(client, scheduler):
    t = worker(scheduler)
    r = client.post("/api/run/echo", json=dict(params=dict(y=2), app="s360"))
    t.join()
    assert r.status_code == 200 and r.json()["result"]["echo"] == dict(y=2) and r.json()["priority"] == "high"
    t = worker(scheduler)
    r = client.post("/api/run/echo", json=dict(params=dict(fail="no such audio file"), app="s360"))
    t.join()
    assert r.status_code == 422 and r.json()["detail"] == "no such audio file" and r.json()["job"]["status"] == "failed"
    r = client.post("/api/run/echo", json=dict(app="s360", timeout=0.1))
    assert r.status_code == 504 and r.json()["job"]["status"] == "queued"


def test_leases_over_http(client, scheduler):
    lease = client.post("/api/leases", json=dict(app="strata-stills", vram_gb=4, note="arena")).json()
    assert lease["status"] == "queued" and lease["vram_gb"] == 4
    t = worker(scheduler)
    got = client.get(f"/api/leases/{lease['id']}", params=dict(wait=5)).json()
    t.join()
    assert got["status"] == "running"
    assert client.post(f"/api/leases/{lease['id']}/heartbeat").json()["heartbeat_at"] is not None
    assert client.delete(f"/api/leases/{lease['id']}").json()["status"] == "done"
    assert client.post(f"/api/leases/{lease['id']}/heartbeat").status_code == 400
    j = client.post("/api/jobs", json=dict(role="echo", app="x")).json()
    assert client.get(f"/api/leases/{j['id']}").status_code == 400


def test_status_registry_models_and_usage(client, scheduler):
    client.post("/api/jobs", json=dict(role="echo", app="bh"))
    scheduler.step()
    st = client.get("/api/status").json()
    assert (
        st["gpu"]["name"] == "Fake RTX" and st["resident"][0]["model"] == "small" and st["budget"]["reserve_mb"] == 1024
    )
    reg = client.get("/api/registry").json()
    m = {x["key"]: x for x in reg["models"]}
    assert (
        m["small"]["resident"]
        and m["small"]["stats"]["jobs"] == 1
        and m["small"]["missing"] == []
        and m["planned"]["served"] is False
        and m["big"]["stats"] is None
    )
    assert (
        client.post("/api/models/big/load").status_code == 202
        and client.post("/api/models/planned/load").status_code == 400
    )
    scheduler.step()
    assert "big" in scheduler.resident
    assert client.get("/api/gpu/history").json()["every_s"] == 5
    u = client.get("/api/usage", params=dict(hours=1)).json()
    assert u["hours"] == 1 and u["rows"][0]["app"] == "bh"


def test_settings_roundtrip_and_main(client, scheduler, tmp_path, monkeypatch):
    assert client.put("/api/settings", json=dict(models_dir="relative")).status_code == 400
    assert client.put("/api/settings", json=dict(vram_reserve_gb=99)).status_code == 400
    r = client.put("/api/settings", json=dict(models_dir=str(tmp_path / "w"), vram_reserve_gb=2)).json()
    assert (
        r["models_dir"] == str(tmp_path / "w")
        and r["vram_reserve_gb"] == 2
        and scheduler.reserve_mb == 2048
        and scheduler.models_dir == str(tmp_path / "w")
    )
    assert client.get("/api/settings").json() == r
    assert client.put("/api/settings", json=dict(gpu_jobs=40)).status_code == 400
    assert (
        client.put("/api/settings", json=dict(whole_card_gb=8.5)).json()["whole_card_gb"] == 8.5
        and scheduler.whole_card_mb == 8.5 * 1024
    )
    assert (
        client.put("/api/settings", json=dict(idle_unload_min=5)).json()["idle_unload_min"] == 5
        and scheduler.idle_unload_s == 300
    )
    r = client.put("/api/settings", json=dict(faces_min_score=0.65, faces_min_px=32)).json()
    assert (r["faces_min_score"], r["faces_min_px"]) == (0.65, 32)
    assert client.put("/api/settings", json=dict(faces_min_score=3)).status_code == 400
    assert set(client.get("/api/memory").json()) >= {"rss_mb", "malloc_free_mb"}
    r = client.put("/api/settings", json=dict(gpu_jobs=3, cpu_jobs=6)).json()
    assert (r["gpu_jobs"], r["cpu_jobs"]) == (3, 6) and (scheduler.gpu_jobs, scheduler.cpu_jobs) == (3, 6)
    runs = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, log_level: runs.append((host, port)))
    monkeypatch.setattr(gpu, "query", lambda *a, **k: None)
    server_app.main(["--port", "8366", "--memory"])
    assert runs == [("127.0.0.1", 8366)]


def test_generated_pictures_gallery_files_and_uploads(client, scheduler, tmp_path):
    import os

    from stratamodels import settings

    gen = os.path.join(settings.data_dir(), "generated", "2026-11-09")
    os.makedirs(gen)
    pic = os.path.join(gen, "a.png")
    open(pic, "wb").write(b"png")
    j = scheduler.store.add(
        kind="run",
        role="image-generate",
        model="flux3-klein",
        app="web",
        priority="interactive",
        params=dict(prompt="a fox"),
    )
    scheduler.store.update(
        j["id"],
        status="done",
        result=dict(path=pic, width=1024, height=1024, seed=1, steps=16, seconds=9.5, peak_vram_mb=6100),
        finished_at=1.0,
    )
    k = scheduler.store.add(
        kind="run",
        role="image-generate",
        model="flux3-klein",
        app="web",
        priority="interactive",
        params=dict(prompt="broken"),
    )
    scheduler.store.update(k["id"], status="done", result={})
    g = client.get("/api/images").json()
    assert [x["prompt"] for x in g["items"]] == ["a fox"] and g["items"][0]["seconds"] == 9.5 and g["next"] is None
    assert client.get("/api/images", params=dict(limit=1)).json()["next"] == k["id"]
    assert client.get("/api/images/file", params=dict(path=pic)).content == b"png"
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"no")
    assert (
        client.get("/api/images/file", params=dict(path=str(secret))).status_code == 404
        and client.get("/api/images/file", params=dict(path=os.path.join(gen, "..", "..", "..", "x"))).status_code
        == 404
    )
    # a page page-build drew (<data>/pages) is shown on an eval's Judge and Outputs tabs
    pages = os.path.join(os.environ["STRATAMODELS_DATA"], "pages")
    os.makedirs(pages, exist_ok=True)
    with open(os.path.join(pages, "abc.png"), "wb") as f:
        f.write(b"page")
    assert client.get("/api/images/file", params=dict(path=os.path.join(pages, "abc.png"))).content == b"page"
    up = client.post("/api/images/upload", params=dict(name="ref.jpg"), content=b"jpegdata").json()["path"]
    assert up.endswith(".jpg") and client.get("/api/images/file", params=dict(path=up)).content == b"jpegdata"
    assert (
        client.post("/api/images/upload", params=dict(name="x.exe"), content=b"x").status_code == 400
        and client.post("/api/images/upload", content=b"").status_code == 400
    )


def test_registry_preferences_and_files_through_the_api(client, scheduler):
    from stratamodels import registry as reg

    reg.save_model(scheduler.store.engine, "small", roles=["echo"], runtime="fake", vram_gb=2)
    reg.save_model(scheduler.store.engine, "big", roles=["echo"], runtime="fake", vram_gb=6)
    reg.set_role(scheduler.store.engine, "echo", "small")
    scheduler.reload_registry()
    assert (
        client.put("/api/roles/echo", json=dict(model="big")).json()["roles"][0]["model"] == "big"
        and scheduler.registry.resolve("echo").key == "big"
    )
    assert client.put("/api/roles/echo", json=dict(model="nope")).status_code == 400
    m = client.put("/api/models/tiny", json=dict(runtime="fake", vram_gb=0.5, roles=["echo"])).json()["models"]
    assert any(x["key"] == "tiny" and x["served"] for x in m)
    sized = client.put("/api/models/tiny", json=dict(context_tokens=32000)).json()["models"]
    assert next(x for x in sized if x["key"] == "tiny")["context_tokens"] == 32000
    kept = client.put("/api/models/tiny", json=dict(vram_gb=0.6)).json()["models"]
    assert (
        next(x for x in kept if x["key"] == "tiny")["context_tokens"] == 32000
    )  # an edit that does not mention it keeps it
    cleared = client.put("/api/models/tiny", json=dict(context_tokens=None)).json()["models"]
    assert next(x for x in cleared if x["key"] == "tiny")["context_tokens"] is None  # null says unknown
    assert (
        client.put("/api/preferences/bh/echo", json=dict(model="tiny", params=dict(k=1))).json()["items"][0]["model"]
        == "tiny"
    )
    assert client.put("/api/preferences/bh/echo", json={}).status_code == 400
    j = client.post("/api/jobs", json=dict(role="echo", app="bh", params=dict(path="/p/a.wav"))).json()
    assert j["model"] == "tiny" and j["params"] == dict(k=1, path="/p/a.wav")
    assert (
        client.get("/api/files", params=dict(job=j["id"])).json()["items"][0]["path"] == "/p/a.wav"
        and client.get("/api/files", params=dict(path="/p/a.wav")).json()["items"][0]["job_id"] == j["id"]
    )
    assert client.get("/api/files").status_code == 400
    assert client.delete("/api/preferences/bh/echo").json()["items"] == []
    assert client.post("/api/registry/seed", params=dict(follow="nope")).status_code == 400
    out = client.post("/api/registry/seed", params=dict(follow="role:echo")).json()
    assert "role faces" in out["added"] and scheduler.registry.resolve("faces").key == "buffalo_l"


def test_spend_budgets_series_and_request_log(client, scheduler, monkeypatch):
    from stratamodels import settings, spend

    monkeypatch.setattr(spend, "clock", scheduler.clock)
    monkeypatch.setattr(spend, "_reserved", {})
    assert client.put("/api/settings", json=dict(claude_rollover="soon")).status_code == 400
    assert client.put("/api/settings", json=dict(claude_budget_usd=-1)).status_code == 400
    r = client.put(
        "/api/settings", json=dict(claude_budget_usd=100, claude_rollover="2026-12-08", gemini_budget_usd=10)
    ).json()
    assert (r["claude_budget_usd"], r["claude_rollover"], r["gemini_budget_usd"], r["gemini_rollover"]) == (
        100.0,
        "2026-12-08",
        10.0,
        None,
    )
    assert client.put("/api/settings", json=dict(claude_rollover="")).json()["claude_rollover"] is None
    settings.save(dict(claude_rollover="2026-12-08"))
    now = scheduler.clock()
    with spend.job("evals", 9):
        spend.record(
            spend.reserve("claude", 0.5),
            "claude-haiku-5-5",
            0.5,
            now=now,
            tokens_in=10,
            tokens_out=2,
            request=dict(prompt="hi"),
            response="ok",
        )
    spend.record(("nim", 0), "nvidia/x", 0.0, now=now, ok=False, error="HTTP 429")
    s = client.get("/api/spend").json()
    claude = next(p for p in s["providers"] if p["provider"] == "claude")
    assert (
        (claude["budget"], claude["calls"], claude["left"]) == (100.0, 1, 99.5)
        and s["keys"] == dict.fromkeys(spend.PROVIDERS, False)
        and s["warn_at"] == [0.5, 0.8, 1.0]
    )
    ser = client.get("/api/spend/series", params=dict(days=7, bucket="hour")).json()
    assert (
        ser["bucket_s"] == 3600.0
        and {p["provider"] for p in ser["points"]} == {"claude", "nim"}
        and len(ser["breakdown"]) == 2
    )
    assert client.get("/api/spend/series", params=dict(bucket="week")).status_code == 400
    filtered = client.get("/api/spend/series", params=dict(provider="claude", app="evals")).json()
    assert [p["provider"] for p in filtered["points"]] == ["claude"]
    assert [r["provider"] for r in filtered["breakdown"]] == ["claude"] and filtered["options"] == dict(
        models=["claude-haiku-5-5", "nvidia/x"], apps=["evals"]
    )
    grouped = client.get("/api/spend/groups", params=dict(by="provider,model", days=7)).json()
    assert grouped["by"] == ["provider", "model"] and [
        (g["provider"], g["model"], g["calls"]) for g in grouped["groups"]
    ] == [
        ("claude", "claude-haiku-5-5", 1),
        ("nim", "nvidia/x", 1),
    ]
    assert client.get("/api/spend/groups", params=dict(by="cost")).status_code == 400
    assert client.get("/api/spend/groups", params=dict(by="app,app,model")).status_code == 400
    assert client.get("/api/spend/groups", params=dict(by="app", since=5, until=4)).status_code == 400
    page = client.get("/api/spend/calls", params=dict(limit=1)).json()
    assert len(page["calls"]) == 1 and page["next"] == page["calls"][0]["id"]
    assert client.get("/api/spend/calls", params=dict(before=page["next"])).json()["next"] is None
    calls = client.get("/api/spend/calls").json()["calls"]
    assert [c["provider"] for c in calls] == ["nim", "claude"] and "response" not in calls[0]
    assert [
        c["provider"] for c in client.get("/api/spend/calls", params=dict(app="evals", ok=True, days=1)).json()["calls"]
    ] == ["claude"]
    assert client.get("/api/spend/calls", params=dict(batch=True)).json()["calls"] == []  # none went in a batch
    assert len(client.get("/api/spend/calls", params=dict(batch=False)).json()["calls"]) == 2
    one = client.get(f"/api/spend/calls/{calls[1]['id']}").json()
    assert (one["request"], one["response"], one["job_id"]) == ({"prompt": "hi"}, "ok", 9)
    assert client.get("/api/spend/calls/999").status_code == 404
    spend.bind(None)


def test_catalogue_route_and_allowances(client):
    from stratamodels import routing

    cat = client.get("/api/catalogue").json()
    assert "codex" in {b["key"] for b in cat["backends"]} and "agy" not in {b["key"] for b in cat["backends"]}
    assert any(o["key"] == "claude-opus-5-5" for o in cat["offers"])
    r = client.get("/api/route/echo", params=dict(allowance="false")).json()
    assert r["pick"] == "small" and r["goal"] == "cheapest" and {o["key"] for o in r["options"]} == {"small", "big"}
    assert all(o["cost"]["lane"] == "gpu" for o in r["options"])
    r = client.get("/api/route/echo", params=dict(goal="best", private="true", min_tier=1)).json()
    assert r["private"] and r["min_tier"] == 1 and r["pick"] == "small"
    assert client.get("/api/route/nope").status_code == 404
    got = client.get("/api/roles/echo/models").json()
    assert got["role"] == "echo" and got["current"] == "small"
    assert {m["key"] for m in got["models"]} == {"small", "big"}
    assert [m["key"] for m in got["models"] if m["current"]] == ["small"]
    assert all(m["kind"] == "local" and m["leaves"] is False for m in got["models"])
    assert client.get("/api/roles/nope/models").status_code == 404
    bad = client.get("/api/route/echo", params=dict(goal="fast"))
    assert bad.status_code == 400 and "goal is one of" in bad.json()["detail"]

    class Fixed(routing.Allowances):
        def left(self, backend, model=None):
            return dict(left=0.5, detail=f"{backend} {model}")

    client.app.state.allowances = Fixed(client.app.state.catalogue)
    a = client.get("/api/allowances").json()
    assert "local-gpu" not in a and "agy" not in a and a["codex"]["left"] == 0.5
    assert a["claude-api"]["detail"] == "claude-api claude-haiku-5-5" and a["gemini-free"]["left"] == 0.5


def test_the_api_thread_pool_is_larger_than_the_work_that_can_wait_on_it(scheduler):
    """Outstanding chat requests each hold a pool thread until their job ends; past the default 40 every other call waited (2026-12-12)."""
    import anyio.to_thread

    with TestClient(create_app(scheduler)) as c:  # the context runs the startup handler

        async def tokens():
            return anyio.to_thread.current_default_thread_limiter().total_tokens

        pool = c.portal.call(tokens)
        assert pool == server_app.API_THREADS
        assert pool > 40  # past anyio's default, which the blocking handlers used up on 2026-12-12
        assert c.get("/api/health").status_code == 200


def test_waiting_chat_requests_hold_no_thread_so_other_calls_stay_fast(ledger, tmp_path):  # noqa: F811
    """60 chat requests wait on queued jobs (more than the 40 default pool threads); /api/health still answers at once. When the wait held
    a pool thread this took as long as the jobs (2-22 s on 2026-12-12)."""
    import asyncio

    import httpx

    from stratamodels.registry import Model, Registry, Role
    from stratamodels.scheduler import Scheduler

    reg = Registry(
        roles={"chat": Role(key="chat", model="fake-chat", description="chat")},
        models={"fake-chat": Model(key="fake-chat", runtime="fake", name="Fake", vram_gb=0.0, roles=["chat"])},
    )
    app = create_app(Scheduler(ledger, reg, str(tmp_path), get_runtime=lambda _name: None))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            body = dict(messages=[{"role": "user", "content": "hi"}])
            waiting = [
                asyncio.create_task(c.post("/v1/chat/completions", json=body, headers={"X-Strata-Timeout": "3"}))
                for _ in range(60)
            ]
            await asyncio.sleep(1.0)  # all submitted and waiting
            t0 = time.monotonic()
            h = await c.get("/api/health")
            fast = time.monotonic() - t0
            done = await asyncio.gather(*waiting)
            return h.status_code, fast, [r.status_code for r in done]

    status, fast, codes = asyncio.run(go())
    assert status == 200 and fast < 1.0, fast
    assert set(codes) == {504}  # nothing ran the jobs: each timed out waiting, none hung


def test_job_list_reads_the_scheduling_keys_only_and_the_job_has_its_params_whole(client, scheduler):
    big = "x" * 5000
    j = scheduler.store.add(
        kind="run",
        role="text",
        model="fake-text",
        app="strata-agent",
        priority="normal",
        params=dict(prompt=big, max_tokens=50, messages=[{"role": "user", "content": big}], small=[1, 2], batch=True),
    )
    row = next(r for r in client.get("/api/jobs?limit=5").json()["items"] if r["id"] == j["id"])
    p = row["params"]
    assert row["params_scheduling_keys_only"] is True and "params_summary" not in row and bool(p["batch"])
    # the list reads only the scheduling keys: no prompt, no other params
    assert "prompt" not in p and "messages" not in p and "max_tokens" not in p
    whole = client.get("/api/jobs?limit=5&full=true").json()["items"]
    assert next(r for r in whole if r["id"] == j["id"])["params"]["prompt"] == big
    assert client.get(f"/api/jobs/{j['id']}").json()["params"]["prompt"] == big  # one job: whole
    queued = next(q for q in client.get("/api/status").json()["queued"] if q["id"] == j["id"])
    assert "prompt" not in queued["params"] and bool(
        queued["params"].get("batch")
    )  # the queue scan keeps what decides, not the prompt


def test_status_summarises_a_long_prompt_and_a_big_list(scheduler):
    big = "x" * 5000
    j = scheduler.store.add(
        kind="run",
        role="text",
        model="fake-text",
        app="strata-agent",
        priority="normal",
        params=dict(prompt=big, max_tokens=50, messages=[{"role": "user", "content": big}], small=[1, 2]),
    )
    p = summary_row(scheduler.store.get(j["id"]))["params"]
    assert p["max_tokens"] == 50 and p["small"] == [1, 2]
    assert len(p["prompt"]) < 300 and p["prompt"].endswith("(5000 chars)") and p["messages"].startswith("<list of 1")
    assert summary_row(dict(id=1, params=None))["params"] is None


def test_the_light_queue_scan_keeps_the_scheduling_keys_and_no_prompt(scheduler):
    from stratamodels.store import LIGHT_KEYS

    store = scheduler.store
    j = store.add(
        kind="run",
        role="text",
        model="fake-text",
        app="a",
        priority="normal",
        params={
            "prompt": "p" * 1000,
            "__options__": {"k": 1},
            "__after__": 7,
            "allowLarge": "why",
            "pid": 3,
            "other": 1,
        },
    )
    plain = next(q for q in store.queued() if q["id"] == j["id"])
    light = next(q for q in store.queued(light=True) if q["id"] == j["id"])
    assert light["params"] == {k: v for k, v in plain["params"].items() if k in LIGHT_KEYS}
    assert {k: v for k, v in light.items() if k != "params"} == {k: v for k, v in plain.items() if k != "params"}


def test_slow_endpoints_are_cached_and_a_burst_computes_once():
    import threading

    from stratamodels.server.app import TtlCache

    now = [0.0]
    cache = TtlCache(clock=lambda: now[0])
    calls = []

    def compute():
        calls.append(1)
        time.sleep(0.05)
        return len(calls)

    out = []
    ts = [threading.Thread(target=lambda: out.append(cache.get("k", 10, compute))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out == [1] * 8 and len(calls) == 1  # eight callers, one computation
    now[0] = 5.0
    assert cache.get("k", 10, compute) == 1  # inside the TTL
    now[0] = 11.0
    assert cache.get("k", 10, compute) == 2  # after it
    assert cache.get("other", 10, compute) == 3  # keys are separate


def test_a_wait_on_an_expired_lease_or_finished_job_returns_at_once(client, scheduler):
    j = scheduler.store.add(kind="lease", role="lease", model="", app="a", priority="normal", params={}, vram_gb=1.0)
    scheduler.store.update(j["id"], status="expired")
    t0 = time.monotonic()
    r = client.get(f"/api/leases/{j['id']}?wait=30")
    assert r.status_code == 200 and r.json()["status"] == "expired" and time.monotonic() - t0 < 2.0


def test_usage_is_priced_at_the_models_list_price(scheduler):
    price = [dict(input=1.0, output=2.0, promo=True), dict(input=2.0, output=10.0, cache_read=0.1)]
    scheduler.registry = Registry.from_dict(
        dict(
            roles=dict(chat=dict(model="paid")),
            models=dict(
                paid=dict(runtime="fake", roles=["chat"], vram_gb=0, options=dict(price=price)),
                plan=dict(runtime="fake", roles=["chat"], vram_gb=0),
                covered=dict(
                    runtime="fake", roles=["chat"], vram_gb=0, options=dict(list_price=dict(input=3.0, output=0.0))
                ),
            ),
        )
    )
    client = TestClient(create_app(scheduler))
    usage = dict(tokens_in=1_000_000, tokens_out=100_000, cache_read=2_000_000)

    def ask(model, *requests):
        return client.post("/api/list-cost", json=dict(model=model, requests=requests)).json()["list_cost_usd"]

    assert ask("paid", usage) == pytest.approx(2.0 + 1.0 + 0.2)  # the price outside the promotion
    assert ask("paid", usage, usage) == pytest.approx(2 * 3.2)
    # A model the service does not serve; the long-context rate applies to the request that crosses it, not to a turn's sum.
    short = dict(tokens_in=200_000)
    assert ask("gpt-6.2-sol", short, short) == pytest.approx(0.8)
    assert ask("gpt-6.2-sol", dict(tokens_in=400_000)) == pytest.approx(1.6)
    assert ask("covered", dict(tokens_in=1_000_000)) == pytest.approx(3.0)
    for unpriced in ("plan", "unknown"):
        assert ask(unpriced, usage) is None
