"""The Vercel AI Gateway runtime (vercel-api) and the Token Pass allowance read from Vercel: requests pinned to the pass, what a call took from
the allowance, and refusing what the pass cannot cover."""

import datetime
import threading
from types import SimpleNamespace

import pytest
from cloudfakes import Post, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import keys, runtimes, spend, vercelplan
from stratamodels.registry import Registry
from stratamodels.runtimes import RunError, cloud, sse, vercel

PRICE = [dict(input=1.4, output=4.4), {"from": "2027-01-01", "promo": True, "input": 0.07, "output": 0.22}]
KEY = "vck_0123456789"  # gitleaks:allow (made up)


def at(text):
    return datetime.datetime.fromisoformat(text).timestamp()


NOW = at("2027-01-10T12:00:00+00:00")


def credits_reply(remaining="4", used="0.4", window_resets="2027-01-10T15:00:00.000Z"):
    return dict(
        balance="0",
        token_pass=dict(
            granted="5",
            remaining=remaining,
            resets_at="2027-02-02T08:00:00.000Z",
            window=dict(limit="1", resets_at=window_resets, used=used),
        ),
    )


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    vercelplan.forget()
    monkeypatch.setattr(spend, "clock", lambda: NOW)
    yield
    vercelplan.forget()


@pytest.fixture
def key(tmp_path, monkeypatch):
    key_file(tmp_path, monkeypatch, AI_GATEWAY_API_KEY=KEY)
    monkeypatch.setattr(vercelplan, "fetch", credits_reply)


def model(**options):
    return SimpleNamespace(key="glm", options=options)


def glm(**extra):
    return model(**{"model": "zai/glm-5.3", "price": PRICE, **extra})


def reply(content="ok", finish="stop", cost=0.00002, market=0.0004, **msg):
    usage = dict(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=40))
    if cost is not None:
        usage.update(cost=cost, market_cost=market)
    return dict(
        model="zai/glm-5.3",
        choices=[dict(message=dict(content=content, **msg), finish_reason=finish)],
        usage=usage,
    )


# ---- the pass --------------------------------------------------------------------------------------------------------------------------


def test_reads_the_pass_and_keeps_the_reading_until_it_is_old_or_its_window_ends(key, monkeypatch):
    reads = []
    monkeypatch.setattr(vercelplan, "fetch", lambda: reads.append(1) or credits_reply())
    st = vercelplan.status(NOW)
    assert (st["granted"], st["remaining"], st["window_limit"], st["window_used"]) == (5.0, 4.0, 1.0, 0.4)
    assert st["resets_at"] == at("2027-02-02T08:00:00+00:00") and st["checked_at"] == NOW
    assert vercelplan.status(NOW + 30) is st and len(reads) == 1
    vercelplan.status(NOW + vercelplan.TTL_S + 1)
    assert len(reads) == 2
    # a window that has ended since the reading is read again at once
    monkeypatch.setattr(
        vercelplan, "fetch", lambda: reads.append(1) or credits_reply(window_resets="2027-01-10T12:00:10Z")
    )
    vercelplan.forget()
    vercelplan.status(NOW)
    vercelplan.status(NOW + 11)
    assert len(reads) == 4


def test_an_unreadable_pass_is_unknown(tmp_path, monkeypatch):
    assert vercelplan.status(NOW) is None  # no key: nothing is fetched
    key_file(tmp_path, monkeypatch, AI_GATEWAY_API_KEY=KEY)

    def down():
        raise OSError("unreachable")

    monkeypatch.setattr(vercelplan, "fetch", down)
    vercelplan.forget()
    assert vercelplan.status(NOW) is None
    assert vercelplan.parse(dict(balance="3")) is None


def test_fetch_asks_vercel_with_the_key(tmp_path, monkeypatch):
    import io

    key_file(tmp_path, monkeypatch, AI_GATEWAY_API_KEY=KEY)
    seen = []

    def urlopen(req, timeout=None):
        seen.append((req.full_url, req.headers["Authorization"], timeout))
        return io.BytesIO(b'{"balance": "0"}')

    monkeypatch.setattr(vercelplan.urllib.request, "urlopen", urlopen)
    assert vercelplan.fetch() == dict(balance="0")
    assert seen == [(vercelplan.URL, f"Bearer {KEY}", vercelplan.TIMEOUT_S)]


def test_state_is_the_vendors_figures(ledger, key):  # noqa: F811
    st = spend.state("vercel")
    assert (st["budget"], st["spent"], st["left"], st["budgeted"]) == (
        5.0,
        1.0,
        0.6,
        True,
    )  # the window allows 0.6 more
    assert st["used_share"] == 0.2 and st["warn"] is None
    assert st["next_rollover"] == at("2027-02-02T08:00:00+00:00")
    assert st["period_start"] == at("2027-01-02T08:00:00+00:00")
    assert st["plan"]["window_resets_at"] == at("2027-01-10T15:00:00+00:00")


def test_state_without_a_pass_says_unknown(ledger):  # noqa: F811
    st = spend.state("vercel")
    assert (st["budget"], st["left"], st["plan"], st["period_start"]) == (None, None, None, None)


def test_a_call_the_window_or_month_cannot_cover_is_refused_with_when_it_comes_back(ledger, key, monkeypatch):  # noqa: F811
    with pytest.raises(spend.OverBudget, match="until 2027-01-10 15:00 UTC"):
        spend.reserve("vercel", 0.7)
    monkeypatch.setattr(vercelplan, "fetch", lambda: credits_reply(remaining="0", used="0"))
    vercelplan.forget()
    with pytest.raises(spend.OverBudget, match="until 2027-02-02 08:00 UTC"):
        spend.reserve("vercel", 0.001)
    # unknown: the request is pinned to the pass, so Vercel decides
    monkeypatch.setattr(vercelplan, "fetch", lambda: dict())
    vercelplan.forget()
    spend.release(spend.reserve("vercel", 100.0))
    spend.bind(None)
    with pytest.raises(spend.OverBudget, match="no spend ledger"):
        spend.reserve("vercel", 0.001)


def test_the_pass_is_read_without_holding_the_budget_lock(ledger, key, monkeypatch):  # noqa: F811
    held = []

    def fetch():
        t = threading.Thread(
            target=lambda: held.append(not spend._budget.acquire(timeout=0.5) or spend._budget.release())
        )
        t.start()
        t.join()
        return credits_reply()

    monkeypatch.setattr(vercelplan, "fetch", fetch)
    spend.release(spend.reserve("vercel", 0.001))
    assert held == [None]  # another thread could take the lock while Vercel was being asked


# ---- the runtime -----------------------------------------------------------------------------------------------------------------------


def test_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for options, msg in (
        (dict(price=PRICE), "no Vercel model id"),
        (dict(model="a/b"), "no price"),
        (dict(model="a/b", price=PRICE, effort="max"), "effort is one of"),
        (dict(model="a/b", price=PRICE), "AI_GATEWAY_API_KEY"),
    ):
        with pytest.raises(RunError, match=msg):
            vercel.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, AI_GATEWAY_API_KEY=KEY)
    h = vercel.load(glm(base_url="http://local/v1/", limits=[dict(calls=20, per="minute")]), "/m")
    assert h["url"] == "http://local/v1/chat/completions" and h["limits"] == [(20, 60)] and vercel.waits({})
    assert runtimes.get("vercel-api") is vercel and runtimes.available()["vercel-api"] == []
    assert KEY not in keys.redact(f"bad key {KEY}")
    vercel.unload(h)
    assert h == {}


def test_every_request_is_pinned_to_the_pass(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    h = dict(model="zai/glm-5.3", effort="low")
    b = vercel.body(h, cloud.parse(dict(prompt="what", image=str(img), system="s", schema={"type": "object"})))
    assert b["providerOptions"] == dict(gateway=dict(only=["token-pass"], disallowPromptTraining=True))
    assert b["reasoning"] == dict(effort="low") and b["max_tokens"] == 2048 + vercel.ROOM["low"]
    assert [m["role"] for m in b["messages"]] == ["system", "user"] and b["response_format"]["type"] == "json_schema"
    chat = dict(messages=[dict(role="user", content="go")], tools=[dict(name="f")], tool_choice="auto", temperature=0.2)
    b = vercel.body(dict(h, effort=None), cloud.parse(chat))
    assert b["tools"][0]["function"] == dict(name="f") and b["tool_choice"] == "auto" and b["temperature"] == 0.2
    assert "reasoning" not in b and b["max_tokens"] == 2048 + vercel.ROOM["medium"]  # it thinks anyway
    with pytest.raises(RunError, match="tools need a chat"):
        vercel.body(h, cloud.parse(dict(prompt="x", tools=[dict(name="f")])))


def test_counts_what_came_out_of_the_pass_and_the_list_price(ledger, key):  # noqa: F811
    h = vercel.load(glm(), "/m")
    post = Post(reply())
    out = vercel.run(h, dict(prompt="hi"), post=post)
    url, _, headers = post.calls[0]
    assert url == "https://ai-gateway.vercel.sh/v1/chat/completions" and headers["authorization"] == f"Bearer {KEY}"
    assert (out["cost_usd"], out["list_cost_usd"], out["provider"]) == (0.00002, 0.0004, "vercel")
    assert (out["tokens_in"], out["tokens_out"], out["text"]) == (100, 10, "ok")
    row = ledger.api_log()[0]
    assert (row["provider"], row["model"], row["model_key"], row["ok"]) == ("vercel", "zai/glm-5.3", "glm", True)
    assert spend.state("vercel")["reserved"] == 0 and spend.state("vercel")["calls"] == 1
    # a reply that does not say is priced from the table: the allowance rate, and the list rate beside it
    chat = vercel.run(h, dict(messages=[dict(role="user", content="go")]), post=Post(reply(cost=None)))
    usage = dict(tokens_in=60, tokens_out=10, cache_read=40)
    assert chat["cost_usd"] == round(spend.cost(PRICE, **usage, now=NOW), 6)
    assert chat["list_cost_usd"] == round(spend.list_cost(PRICE, **usage, now=NOW), 6) > chat["cost_usd"]
    assert chat["resolved_model"] == "zai/glm-5.3" and chat["tool_calls"] == [] and chat["stop_reason"] == "stop"


def test_failures_are_recorded_and_hold_nothing(ledger, key):  # noqa: F811
    h = vercel.load(glm(), "/m")
    waits = []
    out = vercel.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow", 2.0), reply()), sleep=waits.append)
    assert out["text"] == "ok" and waits == [2.0]
    for bad, msg in (
        (cloud.HttpError(400, "No available providers match the 'only' filter"), "Vercel AI Gateway 400"),
        (RunError("connection refused"), "connection refused"),
        (dict(error=dict(message="upstream down")), "Vercel AI Gateway 500"),
        (reply(content=""), "empty response"),
    ):
        with pytest.raises(RunError, match=msg):
            vercel.run(h, dict(prompt="hi"), post=Post(bad))
    assert [c["ok"] for c in ledger.api_log()].count(False) == 4 and spend.state("vercel")["reserved"] == 0


def test_a_stream_that_said_nothing_is_a_stall(ledger, key):  # noqa: F811
    h = vercel.load(glm(tries=1), "/m")
    cut = dict(
        model="x", choices=[dict(message=dict(content=""), finish_reason=sse.CUT_FINISH)], cut="no data for 30 s"
    )
    with pytest.raises(sse.Stalled):
        vercel.run(h, dict(prompt="hi"), post=Post(cut))
    assert ledger.api_log()[0]["tokens_in"] > 0


def test_the_registered_models_cost_less_of_the_allowance_than_their_list_price():
    models = [m for m in Registry.load().models.values() if m.runtime == "vercel-api"]
    assert len(models) == 7
    for m in models:
        price = m.options["price"]
        assert spend.price_now(price, NOW)["output"] < spend.list_price(price, NOW)["output"], m.key
