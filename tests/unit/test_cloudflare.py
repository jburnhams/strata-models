"""Cloudflare Workers AI (runtime cloudflare-api) and the free daily allowance of Neurons it is the first user of (spend.py), with the vendor faked."""

from types import SimpleNamespace

import pytest
from cloudfakes import Post, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import keys, runtimes, settings, spend
from stratamodels.runtimes import RunError, cloud, cloudflare, cloudflareembed

PRICE = dict(input=1.0, output=4.0)
DAY = 1_800_000_000.0  # a fixed instant (the ledger fixture's clock); 2027-01-15 08:00 UTC
NEURON = spend.NEURON_USD


def model(**options):
    return SimpleNamespace(key="llama", options=options)


def llama(**extra):
    return model(model="@cf/meta/llama-3.3-70b-instruct-fp8-fast", price=PRICE, **extra)


def reply(tin=100, tout=10, content="ok"):
    return dict(
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        choices=[dict(message=dict(content=content), finish_reason="stop")],
        usage=dict(prompt_tokens=tin, completion_tokens=tout),
    )


@pytest.fixture
def keyed(tmp_path, monkeypatch):
    for name in keys.NAMES.values():
        monkeypatch.delenv(name, raising=False)
    key_file(tmp_path, monkeypatch, CLOUDFLARE_API_TOKEN="cf-token-0123456789", CLOUDFLARE_ACCOUNT_ID="acct0123")
    monkeypatch.setattr(spend, "clock", lambda: DAY)


def test_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for name in keys.NAMES.values():
        monkeypatch.delenv(name, raising=False)
    for options, msg in (
        (dict(price=PRICE), "no Workers AI model id"),
        (dict(model="@cf/x"), "no price"),
        (dict(model="@cf/x", price=PRICE, effort="max"), "effort is one of"),
        (dict(model="@cf/x", price=PRICE, room=-1), "room is a number"),
        (dict(model="@cf/x", price=PRICE), "CLOUDFLARE_API_TOKEN"),
    ):
        key_file(tmp_path, monkeypatch)
        with pytest.raises(RunError, match=msg):
            cloudflare.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, CLOUDFLARE_API_TOKEN="cf-token-0123456789")  # the token alone is not enough
    with pytest.raises(RunError, match="CLOUDFLARE_ACCOUNT_ID"):
        cloudflare.load(llama(), "/m")


def test_endpoint_comes_from_the_account(keyed):
    h = cloudflare.load(llama(), "/m")
    assert cloudflare.url(h) == "https://api.cloudflare.com/client/v4/accounts/acct0123/ai/v1/chat/completions"
    h = cloudflare.load(llama(base_url="http://local/{account}/v1/"), "/m")
    assert cloudflare.url(h) == "http://local/acct0123/v1/chat/completions"
    assert runtimes.get("cloudflare-api") is cloudflare and runtimes.available()["cloudflare-api"] == []


def test_request_bodies(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    plain = dict(model="@cf/x", effort="low", room=0, efforts=False)
    b = cloudflare.body(plain, cloud.parse(dict(prompt="what", image=str(img), system="s", schema={"type": "object"})))
    assert b["max_tokens"] == 2048 and "max_completion_tokens" not in b and "reasoning_effort" not in b
    assert b["messages"][1]["content"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert b["response_format"]["json_schema"] == {"name": "answer", "schema": {"type": "object"}}
    assert cloudflare.IMAGE_TOKENS < cloudflare.input_bound(b) < cloudflare.IMAGE_TOKENS + 1000
    # a thinking model gets room for its thinking on top of the answer, and an effort only where its levels are known
    thinker = dict(plain, room=4096, efforts=True)
    chat = dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}])
    b = cloudflare.body(thinker, cloud.parse(dict(chat, effort="high", temperature=0.2)))
    assert (b["max_tokens"], b["reasoning_effort"], b["temperature"]) == (2048 + 4096, "high", 0.2)
    b = cloudflare.body(plain, cloud.parse(dict(chat, tool_choice="auto")))
    assert b["tools"] == [{"type": "function", "function": {"name": "f"}}] and b["tool_choice"] == "auto"
    assert "tools" not in cloudflare.body(plain, cloud.parse(dict(chat, tool_choice="none")))
    with pytest.raises(RunError, match="tools need a chat"):
        cloudflare.body(plain, cloud.parse(dict(prompt="x", tools=[{"name": "f"}])))


def test_free_neurons_pay_first_then_the_budget(ledger, keyed):  # noqa: F811
    # 1,000 free Neurons a day = $0.011; the call costs 100 x $1 + 10 x $4 per million = $0.00014 (about 12.7 Neurons)
    settings.save(dict(cloudflare_free_neurons=1000))
    h = cloudflare.load(llama(), "/m")
    out = cloudflare.run(h, dict(prompt="hi"), post=Post(reply()))
    assert out["cost_usd"] == 0.0 and out["list_cost_usd"] == pytest.approx(0.00014) and out["provider"] == "cloudflare"
    st = spend.state("cloudflare")
    assert st["free_neurons"] == 1000 and st["free_used_neurons"] == pytest.approx(0.00014 / NEURON, abs=0.01)
    assert st["spent"] == 0.0 and st["left"] == pytest.approx(0.011 - 0.00014, abs=1e-6) and st["warn"] is None
    assert st["free_resets"] == spend._day_start(DAY) + 86400.0

    # a call whose worst case (2,048 tokens out = $0.008) does not fit what is left of the day is refused with no paid budget
    spend.record(spend.hold("cloudflare", 0), "m", 0.0, list_cost_usd=0.0099)  # ... most of the day's allowance gone
    with pytest.raises(
        spend.OverBudget, match=r"free ones are left today .until \d\d:\d\d UTC.: set cloudflare_budget_usd"
    ):
        cloudflare.run(h, dict(prompt="hi"), post=Post(reply()))
    assert spend.state("cloudflare")["reserved"] == 0

    # with a paid budget the part past the allowance is charged to it, and only that part
    settings.save(dict(cloudflare_budget_usd=1.0))
    out = cloudflare.run(h, dict(prompt="hi"), post=Post(reply(tin=1_000_000, tout=0)))  # $1.00 listed
    left_of_free = 0.011 - 0.00014 - 0.0099
    assert out["list_cost_usd"] == pytest.approx(1.0) and out["cost_usd"] == pytest.approx(1.0 - left_of_free, abs=1e-5)
    st = spend.state("cloudflare")
    assert st["spent"] == pytest.approx(out["cost_usd"], abs=1e-5) and st["free_left_neurons"] == 0

    # the next day the allowance is back whole
    monkey_day = DAY + 86400.0
    spend.clock = lambda: monkey_day
    st = spend.state("cloudflare", monkey_day)
    assert st["free_used_neurons"] == 0 and st["free_left_neurons"] == 1000


def test_no_free_allowance_and_no_budget_refuses(ledger, keyed):  # noqa: F811
    settings.save(dict(cloudflare_free_neurons=0))
    h = cloudflare.load(llama(), "/m")
    with pytest.raises(spend.OverBudget, match="set cloudflare_budget_usd"):
        cloudflare.run(h, dict(prompt="hi"), post=Post(reply()))
    st = spend.state("cloudflare")
    assert st["free_neurons"] == 0 and st["warn"] == 1.0


def test_setting_free_neurons_is_validated(ledger):  # noqa: F811
    assert settings.free_neurons("cloudflare") == 10000
    settings.save(dict(cloudflare_free_neurons=2500))
    assert settings.free_neurons("cloudflare") == 2500 and settings.all_settings()["cloudflare_free_neurons"] == 2500
    for bad in ("many", -5):
        with pytest.raises(ValueError, match="neurons"):
            settings.save(dict(cloudflare_free_neurons=bad))


def test_keys_are_named_and_the_provider_is_budgeted():
    assert (
        keys.NAMES["cloudflare"] == "CLOUDFLARE_API_TOKEN"
        and keys.NAMES["cloudflare-account"] == "CLOUDFLARE_ACCOUNT_ID"
    )
    assert "cloudflare" in settings.BUDGETED and spend.PROVIDERS["cloudflare"]["budgeted"]


# ---- cloudflare-embed --------------------------------------------------------------------------------------------------------------------


def embedder(**extra):
    return model(model="@cf/baai/bge-m3", price=dict(input=0.012, output=0.0), **extra)


def vectors(*rows, tokens=7):
    return dict(data=[dict(index=i, embedding=r) for i, r in enumerate(rows)], usage=dict(prompt_tokens=tokens))


def test_embed_load_refuses_and_names_the_endpoint(keyed):
    for options, msg in ((dict(price=PRICE), "no Workers AI model id"), (dict(model="@cf/x"), "no price")):
        with pytest.raises(RunError, match=msg):
            cloudflareembed.load(model(**options), "/m")
    h = cloudflareembed.load(embedder(), "/m")
    assert cloudflareembed.url(h).endswith("/accounts/acct0123/ai/v1/embeddings")
    assert runtimes.get("cloudflare-embed") is cloudflareembed and runtimes.available()["cloudflare-embed"] == []


def test_embeddings_texts_pairs_cache_and_spend(ledger, keyed):  # noqa: F811
    settings.save(dict(cloudflare_free_neurons=10000))
    h = cloudflareembed.load(embedder(query_prefix="q: ", doc_prefix="d: "), "/m")
    post = Post(vectors([3.0, 4.0], [0.0, 2.0]))
    out = cloudflareembed.run(h, dict(texts=["a", "b"]), post=post)
    assert out["n"] == 2 and out["dim"] == 2 and out["vectors"] == [[0.6, 0.8], [0.0, 1.0]] and out["tokens_in"] == 7
    assert post.calls[0][1]["input"] == ["d: a", "d: b"] and post.calls[0][2] == {
        "authorization": "Bearer cf-token-0123456789"
    }
    assert (
        out["cost_usd"] == 0.0
        and out["list_cost_usd"] == pytest.approx(7 * 0.012 / 1e6)
        and out["provider"] == "cloudflare"
    )
    # retrieval pairs: the query is embedded, the documents (one already cached) are scored against it
    post = Post(vectors([1.0, 0.0]), vectors([1.0, 1.0]))
    out = cloudflareembed.run(h, dict(query="x", docs=["a", "c"]), post=post)
    assert out["scores"] == [
        pytest.approx(0.6, abs=1e-6),
        pytest.approx(0.707107, abs=1e-6),
    ]  # [1,0] against [0.6,0.8] and [1,1]/sqrt2
    assert [c[1]["input"] for c in post.calls] == [["q: x"], ["d: c"]]  # "d: a" came from the cache
    st = spend.state("cloudflare")
    assert st["calls"] == 3 and st["spent"] == 0.0 and st["free_used_neurons"] > 0


def test_embedding_refusals_and_failures(ledger, keyed):  # noqa: F811
    h = cloudflareembed.load(embedder(), "/m")
    for params, msg in (
        (dict(texts=["a"], nope=1), "unknown params"),
        (dict(), "give either texts"),
        (dict(query="q", docs=[]), "non-empty list"),
        (dict(texts="a"), "list of strings"),
        (dict(query="q", corpus="c.json", docs=["a"]), "not both"),
    ):
        with pytest.raises(RunError, match=msg):
            cloudflareembed.run(h, params, post=Post())
    with pytest.raises(RunError, match="Workers AI 401"):
        cloudflareembed.run(h, dict(texts=["a"]), post=Post(cloud.HttpError(401, "bad token")))
    with pytest.raises(RunError, match="1 embeddings for 2 texts"):
        cloudflareembed.run(h, dict(texts=["a", "b"]), post=Post(vectors([1.0])))
    waits = []
    out = cloudflareembed.run(
        h, dict(texts=["z"]), post=Post(cloud.HttpError(429, "slow"), vectors([1.0, 0.0])), sleep=waits.append
    )
    assert out["n"] == 1 and waits == [5.0]
    assert [c["ok"] for c in ledger.api_log()].count(False) == 2 and spend.state("cloudflare")["reserved"] == 0


def test_neurons_reported_by_the_vendor_are_what_is_counted(ledger, keyed):  # noqa: F811
    settings.save(dict(cloudflare_free_neurons=1000))
    h = cloudflare.load(llama(), "/m")
    r = reply()
    r["usage"]["neurons"] = 100.0  # the price table would say 12.7: the vendor's own count wins
    out = cloudflare.run(h, dict(prompt="hi"), post=Post(r))
    assert out["list_cost_usd"] == pytest.approx(100 * NEURON, abs=1e-6) and out["cost_usd"] == 0.0
    assert spend.state("cloudflare")["free_used_neurons"] == pytest.approx(100.0, abs=0.01)


def test_chat_edge_paths(ledger, keyed):  # noqa: F811
    settings.save(dict(cloudflare_free_neurons=100000))
    h = cloudflare.load(llama(), "/m")
    assert cloudflare.waits({}) is True
    # a retry after a 429, a reply with no usage (estimated), an unusable (empty) answer recorded as failed
    waits = []
    cut = dict(choices=[dict(message=dict(content="partial"), finish_reason="length")], model="m")
    out = cloudflare.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow"), cut), sleep=waits.append)
    assert waits == [5.0] and out["text"] == "partial" and out["tokens_out"] > 0
    with pytest.raises(RunError, match="empty response"):
        cloudflare.run(h, dict(prompt="hi"), post=Post(reply(content="")))
    with pytest.raises(RunError, match="Workers AI 500"):
        cloudflare.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(500, "boom")))
    # a chat job with tools returns them in the chat shape
    tools = dict(
        choices=[
            dict(
                message=dict(
                    content=None,
                    tool_calls=[dict(id="1", type="function", function=dict(name="f", arguments="{}"))],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=dict(prompt_tokens=5, completion_tokens=2),
    )
    out = cloudflare.run(h, dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}]), post=Post(tools))
    assert out["tool_calls"] and out["stop_reason"] == "tool_calls" and out["provider"] == "cloudflare"
    cloudflare.unload(h)
    assert h == {}


def test_the_default_post_is_streamed(ledger, keyed, monkeypatch):  # noqa: F811
    seen = {}

    def fake(url, body, headers, idle_s=None):
        seen.update(url=url, idle=idle_s)
        return reply()

    monkeypatch.setattr(cloudflare.sse, "openai_chat", fake)
    settings.save(dict(cloudflare_free_neurons=100000))
    cloudflare.run(cloudflare.load(llama(idle_timeout=30), "/m"), dict(prompt="hi"))
    assert seen["url"].endswith("/accounts/acct0123/ai/v1/chat/completions") and seen["idle"] == 30


def test_embedding_edge_paths(ledger, keyed, tmp_path, monkeypatch):  # noqa: F811
    settings.save(dict(cloudflare_free_neurons=100000))
    assert cloudflareembed.waits({}) is True
    key_file(tmp_path, monkeypatch, CLOUDFLARE_API_TOKEN="cf-token-0123456789")
    with pytest.raises(RunError, match="CLOUDFLARE_ACCOUNT_ID"):
        cloudflareembed.load(embedder(), "/m")
    key_file(tmp_path, monkeypatch, CLOUDFLARE_API_TOKEN="cf-token-0123456789", CLOUDFLARE_ACCOUNT_ID="acct0123")
    h = cloudflareembed.load(embedder(dim=1), "/m")
    out = cloudflareembed.run(h, dict(texts=["a"], out=str(tmp_path / "v.npz")), post=Post(vectors([3.0, 4.0])))
    assert out["out"] == str(tmp_path / "v.npz") and "vectors" not in out
    corpus = tmp_path / "c.json"
    corpus.write_text('["x", "y", "z"]')
    out = cloudflareembed.run(
        h,
        dict(query="q", corpus=str(corpus), pick=[0, 2]),
        post=Post(vectors([1.0, 0.0]), vectors([1.0, 0.0], [0.0, 1.0])),
    )
    assert len(out["scores"]) == 2
    # a failed key read mid-call is recorded; a full cache keeps its newest half
    monkeypatch.setattr(cloudflareembed.keys, "get", lambda p: (_ for _ in ()).throw(keys.MissingKey("no key")))
    with pytest.raises(RunError, match="no key"):
        cloudflareembed.run(h, dict(texts=["zz"]), post=Post(vectors([1.0])))
    monkeypatch.undo()
    key_file(tmp_path, monkeypatch, CLOUDFLARE_API_TOKEN="cf-token-0123456789", CLOUDFLARE_ACCOUNT_ID="acct0123")
    monkeypatch.setattr(cloudflareembed.llamaembed, "CACHE_MAX", 2)
    cloudflareembed.run(h, dict(texts=["a1", "a2", "a3"]), post=Post(vectors([1.0], [2.0], [3.0])))
    fresh = cloudflareembed.load(embedder(), "/m")
    cloudflareembed.run(fresh, dict(texts=["a1", "a2", "a3"]), post=Post(vectors([1.0], [2.0], [3.0], tokens=3)))
    assert list(fresh["cache"]) == ["a2", "a3"]  # over CACHE_MAX: the oldest half goes
    cloudflareembed.unload(fresh)
    assert fresh == {}
