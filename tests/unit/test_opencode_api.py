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
