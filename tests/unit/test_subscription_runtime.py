"""runtimes/subscription.py: agy-cli and codex-cli, the subscription CLIs behind the queue. The CLI calls themselves (evals.cloud) are tested
in test_record_cloud.py; here the call and the allowance reading are faked (a true external: a paid plan), and one integration test runs a
fake binary as a real subprocess (tests/integration/test_subscription_cli.py)."""

import subprocess
from types import SimpleNamespace

import pytest

from stratamodels import registry, routing, runtimes
from stratamodels.evals import cloud as clis
from stratamodels.runtimes import RunError, subscription


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    subscription.forget_allowance()
    monkeypatch.setattr(subscription, "binary", lambda cli: f"/usr/bin/{cli}")
    yield
    subscription.forget_allowance()


def model(runtime="agy-cli", key="m", **options):
    return SimpleNamespace(key=key, runtime=runtime, options=dict(dict(model="gemini-4-argon-medium"), **options))


def roomy(_model):
    return [("Gemini 4 Argon 5h", 0.8, "2026-11-30T12:00:00Z"), ("Gemini 4 Argon weekly", 0.6, None)]


def test_load_reads_the_options_and_refuses_what_cannot_run(monkeypatch):
    h = subscription.load(model(effort="high", timeout=300, parallel=3), "/m")
    assert h == dict(
        key="m", cli="agy", model="gemini-4-argon-medium", effort="high", timeout=300, min_left=0.10, parallel=3
    )
    c = subscription.load(model("codex-cli", model="gpt-6.1-sol"), "/m")
    assert (c["cli"], c["min_left"], c["timeout"], c["parallel"]) == (
        "codex",
        0.30,
        600,
        2,
    )  # codex keeps 30 % (catalogue)
    o = subscription.load(model("opencode-cli", model="opencode/deepseek-v4.1-flash-free"), "/m")
    assert (o["cli"], o["min_left"], o["timeout"], o["parallel"]) == (
        "opencode",
        0.0,
        600,
        2,
    )  # OpenCode's free models are outside Go: no default reserve; a Go model sets its own min_left
    assert subscription.load(model(min_left=0), "/m")["min_left"] == 0.0
    for bad, msg in (
        (model("claude-api"), "not a subscription CLI"),
        (SimpleNamespace(key="m", runtime="agy-cli", options={}), "names no agy model slug"),
        (model(effort="max"), "effort is one of"),
    ):
        with pytest.raises(RunError, match=msg):
            subscription.load(bad, "/m")
    monkeypatch.setattr(subscription, "binary", lambda cli: None)
    with pytest.raises(RunError, match="no agy command on this machine"):
        subscription.load(model(), "/m")


def test_run_sends_the_cloud_params_and_answers_like_an_api_model(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    seen = {}

    def call(system, text, images, schema, model, effort, timeout):
        seen.update(system=system, text=text, images=images, schema=schema, model=model, effort=effort, timeout=timeout)
        return dict(text='```json\n{"ok": true}\n```', usage=dict(input_tokens=11, output_tokens=4))

    h = subscription.load(model(effort="medium"), "/m")
    ticks = iter([10.0, 12.5])
    r = subscription.run(
        h,
        dict(prompt="judge", system="be fair", image=str(img), schema={"type": "object"}, max_tokens=99, seed=1),
        call=call,
        usage=roomy,
        clock=lambda: next(ticks),
    )
    assert seen == dict(
        system="be fair",
        text="judge",
        images=[str(img)],
        schema={"type": "object"},
        model="gemini-4-argon-medium",
        effort="medium",  # the model's default; a job's effort wins (below)
        timeout=600,
    )
    assert r == dict(
        text='```json\n{"ok": true}\n```',
        json={"ok": True},
        tokens_in=11,
        tokens_out=4,
        cost_usd=0.0,
        seconds=2.5,
        model="m",
        provider="agy",
        finish=None,
    )
    r = subscription.run(
        h, dict(prompt="hi", effort="low"), call=lambda *a, **k: seen.update(k) or dict(text="hello"), usage=roomy
    )
    assert (r["text"], "json" in r, r["tokens_in"], seen["effort"]) == ("hello", False, 0, "low")


def test_opencode_free_models_skip_the_allowance_and_report_their_tokens():
    h = subscription.load(model("opencode-cli", model="opencode/deepseek-v4.1-flash-free"), "/m")

    def usage(_m):
        raise AssertionError("a free model is outside Go: the allowance must not be read")

    r = subscription.run(
        h,
        dict(prompt="hi", system="be brief", schema={"type": "object"}),
        call=lambda *a, **k: dict(text='{"ok": true}', usage=dict(input_tokens=8, output_tokens=3)),
        usage=usage,
    )
    assert (r["json"], r["tokens_in"], r["tokens_out"], r["provider"]) == ({"ok": True}, 8, 3, "opencode")


def test_an_opencode_go_model_reads_the_go_windows_and_stops_at_its_reserve():
    h = subscription.load(model("opencode-cli", model="opencode-go/kimi-k3", min_left=0.10), "/m")

    def usage(m):
        assert m == "opencode-go/kimi-k3"
        return [("opencode 5h", 0.05, "2026-12-03T18:00:00Z"), ("opencode weekly", 0.4, None)]

    called = []
    with pytest.raises(RunError, match=r"opencode 5h has 5% left \(the reserve is 10%\), resets 2026-12-03T18:00:00Z"):
        subscription.run(h, dict(prompt="x"), call=lambda *a, **k: called.append(1), usage=usage)
    assert not called  # nothing is sent once the reserve is reached
    subscription.forget_allowance()
    roomy = lambda _m: [("opencode 5h", 0.6, None), ("opencode weekly", 0.4, None)]
    r = subscription.run(
        h,
        dict(prompt="x"),
        call=lambda *a, **k: dict(text="ok", usage=dict(input_tokens=3, output_tokens=1)),
        usage=roomy,
    )
    assert (r["text"], r["tokens_in"], r["provider"]) == ("ok", 3, "opencode")


def test_run_refuses_what_a_cli_cannot_take_and_answers_that_are_not_answers():
    h = subscription.load(model(), "/m")
    with pytest.raises(RunError, match="takes one prompt"):
        subscription.run(h, dict(messages=[{"role": "user", "content": "hi"}]), call=lambda *a, **k: {}, usage=roomy)
    with pytest.raises(RunError, match="answered nothing"):
        subscription.run(h, dict(prompt="x"), call=lambda *a, **k: dict(text="  "), usage=roomy)
    with pytest.raises(RunError, match="no JSON answer"):
        subscription.run(
            h, dict(prompt="x", schema={"type": "object"}), call=lambda *a, **k: dict(text="nope"), usage=roomy
        )


def test_cli_failures_become_job_failures_and_a_quota_answer_rereads_the_allowance():
    h = subscription.load(model(), "/m")
    reads = []

    def usage(m):
        reads.append(m)
        return roomy(m)

    def raises(e):
        def call(*a, **k):
            raise e

        return call

    with pytest.raises(RunError, match="allowance is spent for now: agy: RESOURCE_EXHAUSTED"):
        subscription.run(h, dict(prompt="x"), call=raises(clis.QuotaError("agy: RESOURCE_EXHAUSTED")), usage=usage)
    with pytest.raises(RunError, match="agy exited 1"):
        subscription.run(h, dict(prompt="x"), call=raises(clis.CallError("agy exited 1 (ERROR)")), usage=usage)
    with pytest.raises(RunError, match="longer than 600 s"):
        subscription.run(h, dict(prompt="x"), call=raises(subprocess.TimeoutExpired("agy", 600)), usage=usage)
    assert len(reads) == 2  # read, quota (forgotten), read again, then cached for the timeout


def test_the_allowance_is_read_per_quota_group_at_most_every_ttl_and_a_low_one_stops_the_call(monkeypatch):
    reads = []

    def usage(m):
        reads.append(m)
        return [("Gemini Models 5h", 0.05 if m.startswith("gemini-3.8") else 0.5, "2026-11-30T12:00:00Z")]

    now = [1000.0]
    clock = lambda: now[0]
    assert subscription.buckets("agy", "gemini-3.8-flash-low", usage, clock)[0][1] == 0.05
    assert subscription.buckets("agy", "gemini-3.8-flash-high", usage, clock)[0][1] == 0.05  # same group: cached
    assert subscription.buckets("agy", "gemini-4-argon-medium", usage, clock)[0][1] == 0.5  # Argon has its own
    now[0] += subscription.ALLOWANCE_TTL_S + 1
    subscription.buckets("agy", "gemini-3.8-flash-high", usage, clock)
    assert reads == ["gemini-3.8-flash-low", "gemini-4-argon-medium", "gemini-3.8-flash-high"]

    called = []
    h = subscription.load(model(model="gemini-3.8-flash-low"), "/m")
    with pytest.raises(
        RunError, match=r"Gemini Models 5h has 5% left \(the reserve is 10%\), resets 2026-11-30T12:00:00Z"
    ):
        subscription.run(h, dict(prompt="x"), call=lambda *a, **k: called.append(1), usage=usage, now=clock)
    assert not called  # nothing is sent once the reserve is reached
    off = subscription.load(model(model="gemini-3.8-flash-low", min_left=0), "/m")
    assert subscription.run(off, dict(prompt="x"), call=lambda *a, **k: dict(text="ok"), usage=usage)["text"] == "ok"


def test_an_unreadable_allowance_is_not_spent_blind():
    h = subscription.load(model("codex-cli", model="gpt-6.1-sol"), "/m")

    def signed_out(m):
        raise clis.UsageError("codex app-server gave no rate limits")

    for usage, msg in (
        (signed_out, "could not read what is left of the plan"),
        (lambda m: [], "no readable allowance"),
    ):
        subscription.forget_allowance()
        with pytest.raises(RunError, match=msg):
            subscription.run(h, dict(prompt="x"), call=lambda *a, **k: dict(text="ok"), usage=usage)


def test_calls_of_one_cli_share_one_count_whatever_their_parallel():
    import threading

    g = subscription._gate("agy")
    assert subscription._gate("agy") is g and subscription._gate("codex") is not g
    started, release = threading.Event(), threading.Event()

    def hold():
        with g(1):
            started.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    assert started.wait(5)
    got = []

    def third():
        with g(1):
            got.append("in")

    u = threading.Thread(target=third)
    with g(2):  # a model allowing two counts the one already running: it gets the second place
        assert g.active == 2
        u.start()
        u.join(0.2)
        assert got == []  # a third, under a limit of one, waits
    release.set()
    t.join(5)
    u.join(5)
    assert got == ["in"] and g.active == 0
    h = subscription.load(model(), "/m")
    subscription.unload(h)
    assert h == {}


def test_a_job_that_waited_at_the_gate_reads_the_allowance_after_it():
    order = []
    h = subscription.load(model(), "/m")
    gate = subscription._gate("agy")

    def usage(m):
        order.append(("usage", gate.active))
        return roomy(m)

    subscription.run(h, dict(prompt="x"), call=lambda *a, **k: order.append("call") or dict(text="ok"), usage=usage)
    assert order == [("usage", 1), "call"]


def test_the_shipped_models_load_route_to_their_backends_and_match_their_offers():
    reg = registry.Registry.from_dict(registry.file_dict())
    live = [m for m in reg.models.values() if m.runtime in subscription.CLIS]
    assert {m.runtime for m in live} == {"agy-cli", "codex-cli", "opencode-cli"} and all(m.vram_gb == 0 for m in live)
    cat = routing.Catalogue.load()
    offers = {(o.backend, o.model) for o in cat.offers.values()}
    for m in live:
        assert m.served and runtimes.get(m.runtime) is subscription
        b = routing._backend_of(cat, m)
        assert b == {"agy-cli": "agy", "codex-cli": "codex", "opencode-cli": "opencode"}[m.runtime]
        assert (b, m.options["model"]) in offers, f"{m.key}: no catalogue offer for {m.options['model']} on {b}"
        subscription.load(m, "/m")  # its options are valid


def test_available_names_a_missing_cli(monkeypatch):
    monkeypatch.setattr(subscription, "binary", lambda cli: None if cli == "codex" else "/usr/bin/agy")
    got = runtimes.available()
    assert (
        got["agy-cli"] == []
        and got["codex-cli"] == ["the codex command, signed in to the plan"]
        and got["opencode-cli"] == []
    )
