"""The OpenRouter runtime (openrouter-api): request shape, the vendor routing it asks for, cost from what OpenRouter reports, and the vendor that served."""

import datetime
import json
from types import SimpleNamespace

import pytest
from cloudfakes import Post, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import keys, routing, runtimes, settings, spend
from stratamodels.registry import Registry
from stratamodels.runtimes import RunError, cloud, openrouter, sse

PRICE = dict(input=1.0, output=4.0, cache_read=0.1)


def model(key="m", **options):
    return SimpleNamespace(key=key, options=options)


def sonar(**extra):
    return model("sonar", **{"model": "perplexity/sonar", "price": PRICE, **extra})


def reply(content="ok", finish="stop", cost=None, provider="Perplexity", **msg):
    usage = dict(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=40))
    if cost is not None:
        usage["cost"] = cost
    return dict(
        model="perplexity/sonar-2026",
        provider=provider,
        choices=[dict(message=dict(content=content, **msg), finish_reason=finish)],
        usage=usage,
    )


def cut():
    """What sse.openai_chat gives when a stream went quiet before saying anything."""
    return dict(
        model="x", choices=[dict(message=dict(content=""), finish_reason=sse.CUT_FINISH)], cut="no data for 30 s"
    )


def test_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for options, msg in (
        (dict(price=PRICE), "no OpenRouter model id"),
        (dict(model="a/b"), "no price"),
        (dict(model="a/b", price=PRICE, effort="max"), "effort is one of"),
        (dict(model="a/b", price=PRICE, provider=dict(nope=1)), "provider takes"),
        (dict(model="a/b", price=PRICE, max_price_factor=-1), "0 .no ceiling. or more"),
        (dict(model="a/b", price=PRICE), "OPENROUTER_API_KEY"),
    ):
        with pytest.raises(RunError, match=msg):
            openrouter.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    h = openrouter.load(sonar(base_url="http://local/v1/", effort="low", limits=[dict(calls=20, per="minute")]), "/m")
    assert h["url"] == "http://local/v1/chat/completions" and h["limits"] == [(20, 60)]
    assert runtimes.get("openrouter-api") is openrouter and runtimes.available()["openrouter-api"] == []
    assert keys.NAMES["openrouter"] == "OPENROUTER_API_KEY" and "OPENROUTER_API_KEY" not in keys.redact("x")


def test_request_body_asks_for_cost_and_trusted_vendors(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    h = dict(model="perplexity/sonar", effort="low", price=PRICE, route={}, max_price_factor=2.0)
    b = openrouter.body(
        h, cloud.parse(dict(prompt="what", image=str(img), system="s", schema={"type": "object"})), now=0
    )
    assert b["model"] == "perplexity/sonar" and b["usage"] == {"include": True}
    assert b["reasoning"] == {"effort": "low"} and b["max_tokens"] == 2048 + openrouter.ROOM["low"]
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert b["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    # the vendors may not keep the prompt, may not charge past twice the listed rate, and must honour the schema
    assert b["provider"] == dict(
        data_collection="deny", max_price={"prompt": 2.0, "completion": 8.0}, require_parameters=True
    )
    assert b["response_format"]["type"] == "json_schema" and "temperature" not in b
    # no effort named: the model's own, no room added and no reasoning key
    bare = openrouter.body(dict(h, effort=None), cloud.parse(dict(prompt="x")), now=0)
    assert "reasoning" not in bare and bare["max_tokens"] == 2048 and "require_parameters" not in bare["provider"]
    # the model's own routing wins over the defaults; a factor of 0 sends no ceiling; tools and temperature pass through
    chat = dict(
        messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], temperature=0.2, tool_choice="required"
    )
    own = openrouter.body(
        dict(h, route=dict(data_collection="allow", order=["Perplexity"]), max_price_factor=0), cloud.parse(chat), now=0
    )
    assert own["provider"] == dict(data_collection="allow", order=["Perplexity"])
    assert own["tools"] == [{"type": "function", "function": {"name": "f"}}] and own["temperature"] == 0.2
    assert own["tool_choice"] == "required"
    assert "tools" not in openrouter.body(h, cloud.parse(dict(chat, tool_choice="none")), now=0)
    with pytest.raises(RunError, match="chat"):
        openrouter.body(h, cloud.parse(dict(prompt="x", tools=[{"name": "f"}])), now=0)


def test_the_ceiling_follows_the_price_in_force_and_its_tiers():
    day = lambda d: spend.clock() if d is None else __import__("datetime").datetime.fromisoformat(d).timestamp()
    price = [
        dict(**{"from": "2026-01-01"}, promo=True, input=0.0, output=0.0),
        dict(**{"from": "2026-12-14"}, input=0.5, output=2.0, input_over=1.0, output_over=3.0, over=1000),
    ]
    h = dict(price=price, max_price_factor=2.0)
    assert openrouter.ceiling(h, day("2026-12-12"))["output"] == 0.0  # free spell: only free endpoints
    c = openrouter.ceiling(h, day("2026-12-15"))
    assert (c["input"], c["output"]) == (2.0, 6.0)  # the dearer tier, doubled
    assert openrouter.ceiling(dict(h, max_price_factor=0), day("2026-12-15")) is None


def test_run_counts_what_openrouter_charged_and_records_who_served(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    h = openrouter.load(sonar(), "/m")
    with pytest.raises(spend.OverBudget, match="no budget is set for OpenRouter"):
        openrouter.run(h, dict(prompt="hi"), post=Post())
    settings.save(dict(openrouter_budget_usd=1.0))
    post = Post(reply(cost=0.00042))
    out = openrouter.run(h, dict(prompt="hi"), post=post)
    url, _sent, headers = post.calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions" and headers == {
        "authorization": "Bearer sk-or-0123456789"
    }
    assert out["cost_usd"] == 0.00042  # what OpenRouter says, not the price table
    table = spend.cost(PRICE, tokens_in=60, tokens_out=10, cache_read=40)
    assert out["list_cost_usd"] == round(table, 6) and table != 0.00042
    assert (out["served_by"], out["provider"], out["model"]) == ("Perplexity", "openrouter", "sonar")
    assert (out["tokens_in"], out["tokens_out"], out["text"]) == (100, 10, "ok")
    row = ledger.api_log()[0]
    assert (row["served_by"], row["provider"], row["model"], row["model_key"], row["ok"]) == (
        "Perplexity",
        "openrouter",
        "perplexity/sonar-2026",
        "sonar",
        True,
    )
    assert spend.state("openrouter")["spent"] == pytest.approx(0.00042, abs=1e-6)
    # no cost in the response: the price table prices it; a chat job also gets the chat shape back
    chat = openrouter.run(h, dict(messages=[{"role": "user", "content": "go"}]), post=Post(reply()))
    assert chat["cost_usd"] == round(table, 6) and chat["resolved_model"] == "perplexity/sonar-2026"
    assert chat["served_by"] == "Perplexity" and chat["usage"]["cache_read"] == 40


def test_failures_are_recorded_and_free_the_reservation(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    h = openrouter.load(sonar(), "/m")
    with pytest.raises(RunError, match="OpenRouter API 402"):
        openrouter.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(402, "insufficient credits")))
    waits = []
    out = openrouter.run(
        h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow", 2.0), reply()), sleep=waits.append
    )
    assert out["text"] == "ok" and waits == [2.0]
    # an error answered whole with a 200 (OpenRouter does this when a vendor fails)
    whole = dict(error=dict(code=502, message="upstream down"))
    with pytest.raises(RunError, match="OpenRouter API 502"):
        openrouter.run(h, dict(prompt="hi"), post=Post(whole))
    assert [c["ok"] for c in ledger.api_log()].count(False) == 2 and spend.state("openrouter")["reserved"] == 0
    settings.save(dict(openrouter_budget_usd=0.00001))
    with pytest.raises(spend.OverBudget):
        openrouter.run(h, dict(prompt="hi", max_tokens=1000), post=Post())


def test_the_budget_reserves_at_the_ceiling_not_the_listed_price(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    h = openrouter.load(sonar(), "/m")
    job = cloud.parse(dict(prompt="hi", max_tokens=100_000))
    b = openrouter.body(h, job)
    listed = spend.worst(PRICE, openrouter.input_bound(b), b["max_tokens"])
    # a budget that fits the listed price but not twice it refuses the call: a dearer vendor cannot overspend the key
    settings.save(dict(openrouter_budget_usd=round(listed * 1.5, 4)))
    with pytest.raises(spend.OverBudget):
        openrouter.run(h, dict(prompt="hi", max_tokens=100_000), post=Post())
    assert (
        openrouter.run(
            openrouter.load(sonar(max_price_factor=0), "/m"), dict(prompt="hi", max_tokens=100_000), post=Post(reply())
        )["text"]
        == "ok"
    )


def test_waits_its_turn_before_each_call(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    calls = []
    monkeypatch.setattr(cloud, "wait_turn", lambda k, limits, sleep=None, fetch=None: calls.append((k, limits)))
    h = openrouter.load(sonar(limits=[dict(calls=20, per="minute"), dict(calls=200, per="day")]), "/m")
    openrouter.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow"), reply()), sleep=lambda s: None)
    assert calls == [("openrouter-api:perplexity/sonar", [(20, 60), (200, 86400)])] * 2


def test_default_path_is_the_stream_and_keeps_the_serving_vendor(ledger, tmp_path, monkeypatch):  # noqa: F811
    from test_sse import Response, delta

    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    sent = []

    def urlopen(req, timeout=None):
        sent.append((req.full_url, json.loads(req.data)))
        first = dict(delta("po"), provider="DeepInfra")
        usage = dict(
            model="perplexity/sonar", choices=[], usage=dict(prompt_tokens=20, completion_tokens=5, cost=0.0001)
        )
        return Response(b": OPENROUTER PROCESSING\n", first, delta("ng", finish="stop"), usage, b"data: [DONE]\n")

    monkeypatch.setattr(sse.urllib.request, "urlopen", urlopen)
    out = openrouter.run(openrouter.load(sonar(), "/m"), dict(prompt="ping"))
    assert sent[0][1]["stream"] and sent[0][1]["stream_options"] == {"include_usage": True}
    assert (out["text"], out["served_by"], out["cost_usd"]) == ("pong", "DeepInfra", 0.0001)
    assert ledger.api_log()[0]["served_by"] == "DeepInfra"


def test_a_free_route_gives_up_at_the_first_429_and_never_pays(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    free = model("free", model="openrouter/free", price=dict(input=0.0, output=0.0), tries=1)
    h = openrouter.load(free, "/m")
    post = Post(cloud.HttpError(429, "free models are rate limited"), reply())
    with pytest.raises(RunError, match="OpenRouter API 429"):
        openrouter.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
    assert len(post.calls) == 1  # the group's next model takes over at once
    b = post.calls[0][1]
    assert b["provider"]["max_price"] == {"prompt": 0.0, "completion": 0.0}  # a paid endpoint is never chosen
    assert openrouter.load(sonar(), "/m")["tries"] == 3


def test_only_named_free_models_are_registered_never_the_random_router():
    """The `openrouter/free` router picks a different model per call, so a record cannot say which one answered and one may be a vendor whose
    endpoint publishes prompts: each free model is registered by name (Jonathan, 2026-12-12)."""
    reg = Registry.load()
    assert "openrouter-free-api" not in reg.models
    assert "openrouter-free" not in routing.Catalogue.load().offers
    routed = [m for m in reg.models.values() if m.runtime == "openrouter-api"]
    assert routed
    for m in routed:
        assert m.options["model"] != "openrouter/free"
        assert m.options["tries"] == 1 and m.options["price"] == dict(input=0.0, output=0.0)
        assert {"chat", "summarise"} <= set(m.roles) and m.options["limits"]
    assert spend.PROVIDERS["openrouter"]["budgeted"] and "openrouter" in settings.BUDGETED


def test_a_stall_gives_up_at_once_on_a_single_try_route_and_counts_as_unavailable(ledger, tmp_path, monkeypatch):  # noqa: F811
    from stratamodels import groups

    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    stall = cut()
    one = openrouter.load(model("free", model="openrouter/free", price=dict(input=0.0, output=0.0), tries=1), "/m")
    post = Post(stall, reply())
    with pytest.raises(sse.Stalled) as e:
        openrouter.run(one, dict(prompt="hi"), post=post)
    assert len(post.calls) == 1 and groups.is_capacity(e.value)  # the group's next model takes it
    # a route with the default tries still gets its second attempt after a stall
    assert openrouter.run(openrouter.load(sonar(), "/m"), dict(prompt="hi"), post=Post(stall, reply()))["text"] == "ok"


def test_an_error_answered_whole_is_redacted_before_the_ledger_keeps_it(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    h = openrouter.load(sonar(), "/m")
    leak = dict(error=dict(code=401, message="bad key sk-or-0123456789"))
    with pytest.raises(RunError, match="OpenRouter API 401") as e:
        openrouter.run(h, dict(prompt="hi"), post=Post(leak))
    assert "sk-or-0123456789" not in str(e.value)
    assert "sk-or-0123456789" not in ledger.api_log()[0]["error"] and "REDACTED" in ledger.api_log()[0]["error"]


def test_the_ceiling_is_built_for_each_attempt(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    price = [
        dict(**{"from": "2026-01-01"}, input=2.0, output=4.0),
        dict(**{"from": "2026-12-13"}, input=1.0, output=2.0),
    ]
    h = openrouter.load(sonar(price=price), "/m")
    post = Post(cut(), reply())
    day = lambda d: datetime.datetime(2026, 12, d, tzinfo=datetime.UTC).timestamp()
    monkeypatch.setattr(
        spend, "clock", lambda: day(12 if not post.calls else 14)
    )  # the price drops between the attempts
    openrouter.run(h, dict(prompt="hi"), post=post, sleep=lambda s: None)
    caps = [c[1]["provider"]["max_price"] for c in post.calls]
    assert caps == [{"prompt": 4.0, "completion": 8.0}, {"prompt": 2.0, "completion": 4.0}]


def test_a_free_group_job_makes_one_call_at_a_429(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="sk-or-0123456789")
    settings.save(dict(openrouter_budget_usd=1.0))
    h = openrouter.load(sonar(), "/m")  # tries 3 by default
    post = Post(cloud.HttpError(429, "slow"), reply())
    token = cloud.FAST.set(True)
    try:
        with pytest.raises(RunError, match="OpenRouter API 429"):
            openrouter.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
    finally:
        cloud.FAST.reset(token)
    assert len(post.calls) == 1
