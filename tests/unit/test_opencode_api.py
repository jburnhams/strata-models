"""The OpenCode Go/Zen API runtime (runtimes/opencodeapi.py), with the gateway faked."""

from types import SimpleNamespace

import pytest
from cloudfakes import Post, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import runtimes, spend
from stratamodels.runtimes import RunError, cloud, opencodeapi


def model(key="iceman", **options):
    return SimpleNamespace(key=key, options=options)


def reply(content="ok", finish="stop"):
    return dict(
        model="iceman-contributor-free",
        choices=[dict(message=dict(content=content), finish_reason=finish)],
        usage=dict(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=40)),
    )


def test_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for options, msg in (
        (dict(), "no OpenCode model id"),
        (dict(model="m", endpoint="mars"), "endpoint is one of"),
        (dict(model="m"), "OPENCODE_API_KEY"),
    ):
        key_file(tmp_path, monkeypatch)
        with pytest.raises(RunError, match=msg):
            opencodeapi.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    h = opencodeapi.load(model(model="iceman-contributor-free"), "/m")
    assert h["url"] == "https://opencode.ai/zen/go/v1/chat/completions"
    z = opencodeapi.load(model(model="m", endpoint="zen"), "/m")
    assert z["url"] == "https://opencode.ai/zen/v1/chat/completions"
    assert runtimes.get("opencode-api") is opencodeapi and runtimes.available()["opencode-api"] == []


def test_request_body(tmp_path):
    h = dict(model="iceman-contributor-free", effort=None)
    b = opencodeapi.body(h, cloud.parse(dict(prompt="what", system="s", schema={"type": "object"})))
    assert b["max_tokens"] == 2048 + opencodeapi.ROOM and "reasoning_effort" not in b
    assert b["messages"][0] == {"role": "system", "content": "s"}
    assert b["response_format"]["json_schema"] == {"name": "answer", "schema": {"type": "object"}}
    chat = dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], effort="low")
    b = opencodeapi.body(h, cloud.parse(chat))
    assert b["reasoning_effort"] == "low" and b["tools"] == [{"type": "function", "function": {"name": "f"}}]
    with pytest.raises(RunError, match="tools need a chat"):
        opencodeapi.body(h, cloud.parse(dict(prompt="x", tools=[{"name": "f"}])))
    link = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/a.png"}}]}]
    with pytest.raises(RunError, match="data: URIs"):
        opencodeapi.body(h, cloud.parse(dict(messages=link)))


def test_run_sends_a_session_header_counts_tokens_and_costs_nothing(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    h = opencodeapi.load(model(model="iceman-contributor-free"), "/m")
    post = Post(reply())
    out = opencodeapi.run(h, dict(prompt="hi"), post=post)
    headers = post.calls[0][2]
    assert headers["authorization"] == "Bearer oc_sk_0123456789" and headers["x-opencode-session"].startswith("sm-")
    assert out["provider"] == "opencode" and out["cost_usd"] == 0
    assert (out["tokens_in"], out["tokens_out"], out["finish"]) == (100, 10, "stop")
    assert spend.state("opencode")["calls"] == 1 and spend.state("opencode")["reserved"] == 0
    second = Post(reply())
    opencodeapi.run(h, dict(prompt="hi"), post=second)
    assert second.calls[0][2]["x-opencode-session"] != headers["x-opencode-session"]  # one session id per call
    tries = [cloud.HttpError(429, "limit")] * opencodeapi.TRIES
    with pytest.raises(RunError, match="OpenCode API 429"):
        opencodeapi.run(h, dict(prompt="hi"), post=Post(*tries), sleep=lambda s: None)


def test_a_plan_model_with_a_list_price_is_charged_nothing_but_listed_at_it(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    listed = []
    real = spend.record
    monkeypatch.setattr(spend, "record", lambda *a, **k: (listed.append(k.get("list_cost_usd")), real(*a, **k))[1])
    h = opencodeapi.load(model(model="glm-5.3", list_price=dict(input=1.40, output=4.40, cache_read=0.26)), "/m")
    out = opencodeapi.run(h, dict(prompt="hi"), post=Post(reply()))
    assert out["cost_usd"] == 0
    # 60 uncached in, 40 cached, 10 out
    expected = (60 * 1.40 + 40 * 0.26 + 10 * 4.40) / 1e6
    assert listed[-1] == pytest.approx(expected)
    assert out["list_cost_usd"] == pytest.approx(expected, abs=1e-6)  # what the chat answer reports
    plain = opencodeapi.load(model(model="glm-5.3"), "/m")
    opencodeapi.run(plain, dict(prompt="hi"), post=Post(reply()))
    assert listed[-1] == 0


def test_a_model_with_a_reserve_is_refused_when_the_go_windows_are_low(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    h = opencodeapi.load(model(model="glm-5.3", min_left=0.10), "/m")
    assert h["min_left"] == 0.10
    low = lambda _m: [("monthly", 0.05, "in 3 days")]
    plenty = lambda _m: [("monthly", 0.50, "in 3 days")]
    from stratamodels.runtimes import subscription

    subscription._allowance.clear()
    post = Post(reply())
    with pytest.raises(RunError, match="5% left"):
        opencodeapi.run(h, dict(prompt="hi"), post=post, usage=low)
    assert post.calls == []  # nothing was sent
    subscription._allowance.clear()
    assert opencodeapi.run(h, dict(prompt="hi"), post=post, usage=plenty)["provider"] == "opencode"
    subscription._allowance.clear()


def test_a_free_group_job_makes_one_call_at_a_429(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    h = opencodeapi.load(model(model="iceman-contributor-free"), "/m")
    post = Post(cloud.HttpError(429, "limit"), reply())
    token = cloud.FAST.set(True)
    try:
        with pytest.raises(RunError, match="OpenCode API 429"):
            opencodeapi.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
    finally:
        cloud.FAST.reset(token)
    assert len(post.calls) == 1


def test_flatten_tools_sends_tool_history_as_text():
    turns = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "file"}]},
    ]
    out = opencodeapi.flattened(turns)
    assert [t["role"] for t in out] == ["user", "assistant", "user"]
    assert "read" in out[1]["content"] and "tool_calls" not in out[1]
    assert "file" in out[2]["content"] and "c1" in out[2]["content"]


def test_flatten_tools_is_read_by_load_and_applied_by_body(tmp_path, monkeypatch):
    key_file(tmp_path, monkeypatch, OPENCODE_API_KEY="oc_sk_0123456789")
    assert opencodeapi.load(model(model="m", flatten_tools=True), "/m")["flatten_tools"] is True
    assert opencodeapi.load(model(model="m"), "/m")["flatten_tools"] is False
    history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "file"},
    ]
    job = cloud.parse(dict(messages=history))
    flat = opencodeapi.body(dict(model="m", effort=None, flatten_tools=True), job)["messages"]
    assert [t["role"] for t in flat] == ["user", "assistant", "user"] and flat[1]["content"].startswith(
        "ok[called read"
    )
    plain = opencodeapi.body(dict(model="m", effort=None), cloud.parse(dict(messages=history)))["messages"]
    assert plain[2]["role"] == "tool"
