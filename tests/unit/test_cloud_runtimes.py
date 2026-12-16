"""The cloud API runtimes (claude-api, gemini-api, nvidia-nim, meta-api, subq-api) and what they share (runtimes/cloud.py), with the vendors faked."""

import datetime
import io
import json
import urllib.error
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from cloudfakes import FakeAnthropic, Post, claude_reply, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import runtimes, settings, spend
from stratamodels.runtimes import RunError, anyapi, claude, cloud, gemini, groq, meta, nim, sse, subq, subqdecide


def model(key="m", **options):
    return SimpleNamespace(key=key, options=options)


# ---- cloud.py ----------------------------------------------------------------------------------------------------------------------------


def test_parse_prompt_preset_images_and_refusals(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    j = cloud.parse(
        dict(
            prompt="hi",
            system="be brief",
            image=str(img),
            max_tokens=10,
            effort="low",
            temperature=0.2,
            seed=1,
            think=False,
        )
    )
    assert (j["text"], j["system"], j["max_tokens"], j["effort"], j["schema"]) == ("hi", "be brief", 10, "low", None)
    assert j["images"] == [(str(img), "image/png", "iVBORw==")]
    assert cloud.logged(j) == dict(
        system="be brief", prompt="hi", images=[str(img)], schema=None, max_tokens=10, effort="low"
    )
    p = cloud.parse(dict(preset="photo-describe-v1", context={"year": 1990}, system_preset="image-prompt-bfl"))
    assert p["schema"] and "1990" in p["text"] and p["system"] and p["max_tokens"] == 2048
    assert cloud.parse(dict(preset="photo-describe-v1", schema=False))["schema"] is None
    for bad, msg in (
        (dict(prompt="x", nope=1), "unknown params"),
        (dict(), "give a prompt"),
        (dict(prompt="x", preset="photo-describe-v1"), "not both"),
        (dict(prompt="x", system="a", system_preset="image-prompt-bfl"), "not both"),
        (dict(prompt="x", images="a.png"), "list of paths"),
        (dict(prompt="x", image="/no/such.png"), "no such image"),
        (dict(prompt="x", effort="max"), "effort is one of"),
        (dict(prompt="x", max_tokens="lots"), "whole number"),
        (dict(prompt="x", max_tokens=200_000), "between 1 and 128000"),
    ):
        with pytest.raises(RunError, match=msg):
            cloud.parse(bad)


def test_answer_parses_json_only_with_a_schema():
    assert cloud.answer(dict(schema=None), '{"a": 1}') == {"text": '{"a": 1}'}
    assert cloud.answer(dict(schema={"type": "object"}), '{"a": 1}') == {"text": '{"a": 1}', "json": {"a": 1}}
    with pytest.raises(RunError, match="no JSON answer .finish max_tokens"):
        cloud.answer(dict(schema={"type": "object"}), '{"a": ', "max_tokens")
    assert cloud.answer(dict(schema=None), "plain") == {"text": "plain"}
    for empty in ("", "   \n"):
        with pytest.raises(RunError, match="empty response .finish max_tokens"):
            cloud.answer(dict(schema=None), empty, "max_tokens")


def test_post_success_http_error_and_unreachable(monkeypatch, tmp_path):
    key_file(tmp_path, monkeypatch, NVIDIA_API_KEY="nv-secret-0123456789")
    seen = {}

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def ok(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data), auth=req.get_header("Authorization"))
        return Reply(b'{"ok": true}')

    monkeypatch.setattr(cloud.urllib.request, "urlopen", ok)
    assert cloud.post("https://x/v1/chat", {"a": 1}, {"authorization": "Bearer k"}) == {"ok": True}
    assert seen == dict(url="https://x/v1/chat", body={"a": 1}, auth="Bearer k")

    def err(req, timeout):
        raise urllib.error.HTTPError(
            req.full_url, 429, "slow", {"retry-after": "3"}, io.BytesIO(b"echo nv-secret-0123456789")
        )  # type: ignore[arg-type]

    monkeypatch.setattr(cloud.urllib.request, "urlopen", err)
    with pytest.raises(cloud.HttpError) as e:
        cloud.post("https://x", {}, {})
    assert (
        e.value.status == 429
        and e.value.retry_after == 3.0
        and e.value.body == "echo [REDACTED]"
        and "HTTP 429" in str(e.value)
    )

    def down(req, timeout):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(cloud.urllib.request, "urlopen", down)
    with pytest.raises(RunError, match="could not reach https://x/a"):
        cloud.post("https://x/a?key=1", {}, {})


def test_registered_and_keys_reported_missing(monkeypatch, tmp_path):
    for rt in ("claude-api", "gemini-api", "nvidia-nim"):
        assert runtimes.get(rt).__name__ == runtimes.RUNTIMES[rt]
    av = runtimes.available()
    assert (
        any("ANTHROPIC_API_KEY" in m for m in av["claude-api"])
        and any("NVIDIA_API_KEY" in m for m in av["nvidia-nim"])
        and av["gemini-api"]
    )
    key_file(tmp_path, monkeypatch, ANTHROPIC_API_KEY="k" * 20, NVIDIA_API_KEY="n" * 20, GEMINI_FREE_API_KEY="g" * 20)
    av = runtimes.available()
    assert av["claude-api"] == [] and av["nvidia-nim"] == [] and av["gemini-api"] == []


# ---- claude-api --------------------------------------------------------------------------------------------------------------------------

PRICE = dict(input=1.0, output=5.0)


def test_claude_load_needs_model_price_and_key(monkeypatch):
    with pytest.raises(RunError, match="no Claude model id"):
        claude.load(model(price=PRICE), "/m")
    with pytest.raises(RunError, match="no price"):
        claude.load(model(model="claude-haiku-5-5"), "/m")
    with pytest.raises(RunError, match="no ANTHROPIC_API_KEY"):
        claude.load(model(model="claude-haiku-5-5", price=PRICE), "/m")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-0123456789")
    h = claude.load(model(model="claude-haiku-5-5", price=PRICE, effort="low"), "/m")
    assert isinstance(h["client"], anthropic.Anthropic) and h["effort"] == "low"
    claude.unload(h)
    assert h == {}


def test_claude_run_counts_reserves_and_records(ledger):  # noqa: F811
    settings.save(dict(claude_budget_usd=1.0))
    c = FakeAnthropic(count=1000, reply=claude_reply('{"a": 1}', tokens_in=900, tokens_out=50, cache_read=100))
    h = claude.load(model("haiku-api", model="claude-haiku-5-5", price=PRICE, effort="medium"), "/m", client=c)
    with spend.job("evals", 3):
        out = claude.run(h, dict(prompt="hi", system="s", schema={"type": "object"}, max_tokens=100))
    assert out == dict(
        text='{"a": 1}',
        json={"a": 1},
        tokens_in=1000,
        tokens_out=50,
        cost_usd=pytest.approx((900 + 250 + 10) / 1e6),
        list_cost_usd=pytest.approx((900 + 250 + 10) / 1e6),
        seconds=out["seconds"],
        model="haiku-api",
        provider="claude",
        finish="end_turn",
    )
    sent = c.messages.created[0]
    assert (
        sent["system"] == "s"
        and sent["max_tokens"] == 100
        and sent["output_config"]
        == {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    )
    row = ledger.api_call(ledger.api_log()[0]["id"])
    assert (
        row["app"],
        row["job_id"],
        row["model_key"],
        row["tokens_in"],
        row["cache_read"],
        row["response"],
        row["request"]["prompt"],
    ) == ("evals", 3, "haiku-api", 900, 100, '{"a": 1}', "hi")
    claude.unload(h)
    assert c.closed


def test_claude_refuses_a_call_that_does_not_fit(ledger):  # noqa: F811
    settings.save(dict(claude_budget_usd=0.001))
    c = FakeAnthropic(count=1000, reply=claude_reply())
    h = claude.load(model(model="claude-haiku-5-5", price=PRICE), "/m", client=c)
    with pytest.raises(spend.OverBudget, match="could cost"):
        claude.run(h, dict(prompt="hi", max_tokens=1000))  # 1000 in + 1000 out at $1/$5 per M = $0.006
    assert c.messages.created == [] and ledger.api_log() == []


def test_claude_refusal_and_errors_are_recorded(ledger):  # noqa: F811
    settings.save(dict(claude_budget_usd=1.0))
    h = claude.load(
        model(model="claude-haiku-5-5", price=PRICE),
        "/m",
        client=FakeAnthropic(reply=claude_reply("", stop="refusal", category="cyber")),
    )
    with pytest.raises(RunError, match="declined this request \\(refusal, cyber\\)"):
        claude.run(h, dict(prompt="hi"))
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx2.Response(429, request=req)
    for err, msg in (
        (anthropic.RateLimitError("slow down", response=resp, body=None), "Claude API 429: slow down"),
        (anthropic.APIConnectionError(request=req), "could not reach"),
    ):
        h = claude.load(model(model="claude-haiku-5-5", price=PRICE), "/m", client=FakeAnthropic(error=err))
        with pytest.raises(RunError, match=msg):
            claude.run(h, dict(prompt="hi"))
    assert [(c["ok"], c["error"][:7]) for c in ledger.api_log()][::-1] == [
        (False, "refused"),
        (False, "slow do"),
        (False, "Connect"),
    ]
    assert spend.state("claude")["reserved"] == 0.0
    h = claude.load(
        model(model="claude-haiku-5-5", price=PRICE),
        "/m",
        client=FakeAnthropic(count=anthropic.APIConnectionError(request=req)),
    )
    with pytest.raises(RunError, match="refused to count"):
        claude.run(h, dict(prompt="hi"))


# ---- gemini-api --------------------------------------------------------------------------------------------------------------------------

G = dict(input=1.0, output=10.0)


def reply(text="ok", finish="STOP", prompt=100, out=5, thoughts=20, cached=0):
    return {
        "candidates": [
            {"content": {"parts": [{"text": "thinking", "thought": True}, {"text": text}]}, "finishReason": finish}
        ],
        "usageMetadata": {
            "promptTokenCount": prompt,
            "candidatesTokenCount": out,
            "thoughtsTokenCount": thoughts,
            "cachedContentTokenCount": cached,
        },
        "modelVersion": "gemini-3.8-flash",
    }


def test_gemini_load_checks(tmp_path, monkeypatch):
    with pytest.raises(RunError, match="no Gemini model id"):
        gemini.load(model(), "/m")
    with pytest.raises(RunError, match="keys are among"):
        gemini.load(model(model="g", keys=["other"]), "/m")
    with pytest.raises(RunError, match="no price"):
        gemini.load(model(model="g", keys=["gemini-free", "gemini"]), "/m")
    with pytest.raises(RunError, match="no Google AI Studio key"):
        gemini.load(model(model="g", price=G), "/m")
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789")
    h = gemini.load(model(model="g"), "/m")
    assert h["keys"] == ["gemini-free"] and h["price"] is None  # the paid key only where a model names it
    gemini.unload(h)
    assert h == {}


def test_gemini_free_first_then_paid(ledger, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789", GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    h = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini-free", "gemini"]), "/m")
    post = Post(reply('{"ok": 1}', cached=40))
    out = gemini.run(h, dict(prompt="hi", system="s", effort="low", schema={"type": "object"}), post=post)
    assert (out["text"], out["provider"], out["cost_usd"], out["tokens_in"], out["tokens_out"]) == (
        '{"ok": 1}',
        "gemini-free",
        0.0,
        100,
        25,
    )
    url, body, hdr = post.calls[0]
    assert url.endswith("gemini-3.8-flash:generateContent") and hdr == {"x-goog-api-key": "free-0123456789"}
    assert body["systemInstruction"] == {"parts": [{"text": "s"}]} and body["generationConfig"] == dict(
        maxOutputTokens=2048,
        thinkingConfig={"thinkingLevel": "low"},
        responseMimeType="application/json",
        responseJsonSchema={"type": "object"},
    )
    post = Post(cloud.HttpError(429, "quota"), {"totalTokens": 100}, reply('{"a": 2}'))
    out = gemini.run(h, dict(prompt="hi", schema={"type": "object"}), post=post)
    assert (
        out["provider"] == "gemini"
        and out["json"] == {"a": 2}
        and out["cost_usd"] == pytest.approx((100 + 25 * 10) / 1e6)
    )
    assert [c[2]["x-goog-api-key"] for c in post.calls] == [
        "free-0123456789",
        "paid-0123456789",
        "paid-0123456789",
    ] and post.calls[1][0].endswith(":countTokens")
    assert [(c["provider"], c["ok"]) for c in ledger.api_log()] == [
        ("gemini", True),
        ("gemini-free", False),
        ("gemini-free", True),
    ]


def test_gemini_chat_answers_in_openai_words(ledger, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    h = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini"]), "/m")
    msgs = [{"role": "user", "content": "hi"}]
    out = gemini.run(h, dict(messages=msgs), post=Post({"totalTokens": 1}, reply("a", cached=40)))
    assert (out["finish"], out["stop_reason"], out["cache_read"]) == ("stop", "stop", 40)
    out = gemini.run(h, dict(messages=msgs), post=Post({"totalTokens": 1}, reply("a", finish="MAX_TOKENS")))
    assert (out["finish"], out["stop_reason"]) == ("length", "length")


def test_gemini_budget_errors_and_blocks(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=0.001))
    h = gemini.load(model(model="gemini-4-argon", price=G, keys=["gemini"]), "/m")
    with pytest.raises(spend.OverBudget):
        gemini.run(h, dict(prompt="hi"), post=Post({"totalTokens": 100}))  # 2048 tokens out at $10/M is $0.02
    with pytest.raises(RunError, match="refused to count the request \\(400\\)"):
        gemini.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(400, "bad")))
    settings.save(dict(gemini_budget_usd=1.0))
    with pytest.raises(RunError, match=r"Google AI Studio \(gemini\): HTTP 500"):
        gemini.run(h, dict(prompt="hi"), post=Post({"totalTokens": 1}, cloud.HttpError(500, "oops")))
    with pytest.raises(RunError, match="declined this request \\(SAFETY\\)"):
        gemini.run(h, dict(prompt="hi"), post=Post({"totalTokens": 1}, reply("", finish="SAFETY")))
    with pytest.raises(RunError, match="declined this request \\(OTHER\\)"):
        gemini.run(h, dict(prompt="hi"), post=Post({"totalTokens": 1}, {"promptFeedback": {"blockReason": "OTHER"}}))
    monkeypatch.delenv("STRATAMODELS_SECRETS")
    with pytest.raises(RunError, match="none is set"):
        gemini.run(h, dict(prompt="hi"), post=Post())


def test_gemini_free_only_runs_out(ledger, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789")
    h = gemini.load(model(model="g", keys=["gemini-free"]), "/m")
    with pytest.raises(
        RunError, match=r"free tier \(503\): HTTP 503: busy. The paid key is not tried for m: use a model"
    ):
        gemini.run(h, dict(prompt="hi", image=None), post=Post(cloud.HttpError(503, "busy")))


def test_gemini_sends_inline_audio(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789")
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFdemo")
    h = gemini.load(model(model="gemini-3.8-flash", keys=["gemini-free"]), "/m")
    post = Post(reply("ok"))
    r = gemini.run(h, dict(prompt="listen", audios=[str(wav)]), post=post)
    assert r["text"] == "ok"
    parts = post.calls[0][1]["contents"][0]["parts"]
    assert any(p.get("inline_data", {}).get("mime_type") in ("audio/x-wav", "audio/wav") for p in parts)
    # Batch API path also accepts inline audio
    b, _, log = gemini.batch_request(h, dict(prompt="listen", audios=[str(wav)]))
    assert log["audios"] == [str(wav)]
    assert any(
        p.get("inline_data", {}).get("mime_type") in ("audio/x-wav", "audio/wav") for p in b["contents"][0]["parts"]
    )


def per_minute(delay="7s"):
    return cloud.HttpError(
        429,
        json.dumps(
            {
                "error": {
                    "code": 429,
                    "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}],
                }
            }
        ),
    )


DAILY = cloud.HttpError(
    429,
    '{"error": {"code": 429, "message": "Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit exceeded on Free Tier."}}',
)


def test_gemini_never_falls_to_the_paid_key_unless_the_model_names_it(ledger, tmp_path, monkeypatch):  # noqa: F811
    """2026-11-15: a font-match trial sent 62 of 64 calls to the paid key, each after the free tier's daily 429. Now the paid key is a last
    resort a model chooses in models.toml; a per-minute 429 is waited out on the free key; a daily one is remembered until midnight Pacific."""
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789", GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    slept = []
    free = gemini.load(
        model("flash", model="gemini-3.8-flash", price=G), "/m"
    )  # both keys on file, the model names only the free one
    post = Post(per_minute("7s"), per_minute("0.5s"), reply("ok"))
    assert gemini.run(free, dict(prompt="hi"), post=post, sleep=slept.append)["provider"] == "gemini-free"
    assert slept == [8.0, 1.5] and [c[2]["x-goog-api-key"] for c in post.calls] == ["free-0123456789"] * 3
    post = Post(*[per_minute("1s")] * 4)
    with pytest.raises(
        RunError, match="free tier \\(429\\).*paid key is not tried"
    ):  # three waits, then it gives up: never the paid key
        gemini.run(free, dict(prompt="hi"), post=post, sleep=slept.append)
    assert len(post.calls) == 4
    with pytest.raises(RunError, match="free tier \\(429\\)"):  # a wait over a minute is not waited
        gemini.run(free, dict(prompt="hi"), post=Post(per_minute("3600s")), sleep=slept.append)
    post = Post(DAILY)
    with pytest.raises(RunError, match="paid key is not tried"):
        gemini.run(free, dict(prompt="hi"), post=post, sleep=slept.append)
    with pytest.raises(RunError, match="daily quota is spent"):  # remembered: no call is sent until Google's day ends
        gemini.run(free, dict(prompt="hi"), post=Post(), sleep=slept.append)
    both = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini-free", "gemini"]), "/m")
    post = Post(
        {"totalTokens": 10}, reply("paid")
    )  # a model that names the paid key goes straight to it while the free day is spent
    assert gemini.run(both, dict(prompt="hi"), post=post)["provider"] == "gemini"
    assert [c[2]["x-goog-api-key"] for c in post.calls] == ["paid-0123456789"] * 2
    t = 1_800_000_000.0
    gemini._mark_day_spent("x", now=t)
    assert gemini._day_spent("x", now=t) and not gemini._day_spent("x", now=t + 86_401)
    assert (
        gemini.free_wait(cloud.HttpError(503, "busy", retry_after=4.0)) == 4.0
        and gemini.free_wait(cloud.HttpError(429, "not json")) is None
    )


# ---- nvidia-nim --------------------------------------------------------------------------------------------------------------------------


def chat(text="ok"):
    return {
        "model": "nvidia/x",
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 21, "completion_tokens": 4},
    }


def test_nim_load_and_body(tmp_path, monkeypatch):
    with pytest.raises(RunError, match="no NIM model id"):
        nim.load(model(), "/m")
    with pytest.raises(RunError, match="no NVIDIA_API_KEY"):
        nim.load(model(model="nvidia/x"), "/m")
    key_file(tmp_path, monkeypatch, NVIDIA_API_KEY="nv-0123456789")
    h = nim.load(model(model="nvidia/x", base_url="http://local/v1/", extra={"top_k": 1}), "/m")
    assert h["url"] == "http://local/v1/chat/completions"
    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")
    b = nim.body(h, cloud.parse(dict(prompt="hi", system="s", image=str(img), schema={"type": "object"})))
    assert (
        b["messages"][0] == {"role": "system", "content": "s"}
        and b["messages"][1]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,eA=="
    )
    assert b["top_k"] == 1 and b["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert nim.body(h, cloud.parse(dict(prompt="hi")))["messages"] == [{"role": "user", "content": "hi"}]
    nim.unload(h)
    assert h == {}


def test_nim_chat_passes_tools_and_returns_parsed_calls(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, NVIDIA_API_KEY="nv-0123456789")
    h = nim.load(model("nem", model="nvidia/x"), "/m")
    tool = {"type": "function", "function": {"name": "read", "description": "d", "parameters": {"type": "object"}}}
    reply = {
        "model": "nvidia/x",
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}},
                        {"id": "c2", "type": "function", "function": {"name": "read", "arguments": "not json"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3},
    }
    post = Post(reply)
    out = nim.run(
        h, dict(system="s", messages=[{"role": "user", "content": "go"}], tools=[tool], tool_choice="auto"), post=post
    )
    sent = post.calls[0][1]
    assert sent["tools"] == [tool] and sent["tool_choice"] == "auto"
    assert sent["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    assert out["tool_calls"] == [
        {"id": "c1", "name": "read", "arguments": {"path": "a.py"}},
        {"id": "c2", "name": "read", "arguments": {}},
    ]
    assert out["stop_reason"] == "tool_calls" and out["text"] == ""
    b = nim.body(h, cloud.parse(dict(messages=[{"role": "user", "content": "go"}], schema={"type": "object"})))
    assert b["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_nim_run_retries_429_and_records(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, NVIDIA_API_KEY="nv-0123456789")
    h = nim.load(model("nem", model="nvidia/x"), "/m")
    waits = []
    post = Post(cloud.HttpError(429, "slow", retry_after=2.0), chat())
    out = nim.run(h, dict(prompt="hi"), post=post, sleep=waits.append)
    assert out == dict(
        text="ok",
        tokens_in=21,
        tokens_out=4,
        cost_usd=0.0,
        seconds=out["seconds"],
        model="nem",
        provider="nim",
        finish="stop",
    )
    assert waits == [2.0] and post.calls[0][2] == {"authorization": "Bearer nv-0123456789"}
    with pytest.raises(RunError, match="NVIDIA NIM 429"):
        nim.run(h, dict(prompt="hi"), post=Post(*[cloud.HttpError(429, "slow")] * 3), sleep=waits.append)
    assert waits[1:] == [5.0, 10.0]
    with pytest.raises(RunError, match="could not reach"):
        nim.run(h, dict(prompt="hi"), post=Post(RunError("could not reach x")))
    assert [(c["ok"], c["tokens_in"]) for c in ledger.api_log()] == [(False, 0), (False, 0), (True, 21)]


def test_groq_and_anyapi_run_like_nim_with_their_own_key_provider_and_limits(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GROQ_API_KEY="groq-test-key-1", ANYAPI_API_KEY="anyapi-test-key-1")
    for mod, name, label in ((groq, "groq", "Groq"), (anyapi, "anyapi", "AnyAPI")):
        h = mod.load(model("m-" + name, model="v/x", tries=1, limits=[{"calls": 5, "per": "minute"}]), "/m")
        post = Post(chat())
        out = mod.run(h, dict(prompt="hi"), post=post)
        assert (out["text"], out["provider"], out["cost_usd"]) == ("ok", name, 0.0)
        assert post.calls[0][2] == {
            "authorization": "Bearer " + ("groq-test-key-1" if name == "groq" else "anyapi-test-key-1"),
            "user-agent": "strata-models",
        }
        assert mod.BASE in post.calls[0][0]
        with pytest.raises(RunError, match=f"{label} 429"):
            mod.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow")), sleep=lambda s: None)
    assert [c["provider"] for c in ledger.api_log()][::-1][:2] == ["groq", "groq"]
    with pytest.raises(RunError, match="no Groq model id"):
        groq.load(model("x"), "/m")


def test_openaicompat_bodies_tools_stall_and_unload(ledger, tmp_path, monkeypatch):  # noqa: F811
    from stratamodels.runtimes import openaicompat

    key_file(tmp_path, monkeypatch, GROQ_API_KEY="groq-test-key-1")
    h = groq.load(model("g", model="v/x", base_url="http://local/v1/", extra={"top_k": 1}), "/m")
    assert h["url"] == "http://local/v1/chat/completions"
    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")
    b = openaicompat.body(h, cloud.parse(dict(prompt="hi", system="s", image=str(img), schema={"type": "object"})))
    assert b["messages"][1]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,eA==" and b["top_k"] == 1
    assert openaicompat.body(h, cloud.parse(dict(prompt="hi")))["messages"] == [{"role": "user", "content": "hi"}]
    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
    reply = {
        "model": "v/x",
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3},
    }
    post = Post(reply)
    out = groq.run(
        h,
        dict(
            system="s",
            messages=[{"role": "user", "content": "go"}],
            tools=[tool],
            tool_choice="auto",
            schema={"type": "object"},
        ),
        post=post,
    )
    assert post.calls[0][1]["tool_choice"] == "auto" and out["tool_calls"] == [
        {"id": "c1", "name": "read", "arguments": {}}
    ]
    with pytest.raises(RunError, match="could not reach"):
        groq.run(h, dict(prompt="hi"), post=Post(RunError("could not reach x")))
    stalled = {
        "model": "v/x",
        "choices": [{"message": {"content": ""}, "finish_reason": None}],
        "cut": "no data for 60 s",
    }
    with pytest.raises(sse.Stalled, match="Groq stalled"):
        groq.run(h, dict(prompt="hi"), post=Post(*[stalled] * 5))
    groq.unload(h)
    assert h == {}


def test_a_picture_over_the_limit_is_shrunk_and_a_small_one_sent_as_it_is(tmp_path, monkeypatch):
    import base64
    import io

    from PIL import Image

    from stratamodels.runtimes import cloud

    small = tmp_path / "small.png"
    Image.new("L", (100, 150), 255).save(small)
    assert cloud.encode(str(small)) == ("image/png", base64.b64encode(small.read_bytes()).decode())
    big = tmp_path / "page.png"
    Image.effect_noise((3000, 4500), 120).save(big)  # noise does not compress: a strata-scan page's size
    mime, b64 = cloud.encode(str(big))
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert (
        len(b64) < cloud.MAX_B64
        and max(im.size) == cloud.LONG_EDGE
        and im.mode == "L"
        and mime in ("image/png", "image/jpeg")
    )
    monkeypatch.setattr(cloud, "MAX_B64", 100_000)  # even the scaled PNG is too big: JPEG
    colour = tmp_path / "photo.png"
    Image.merge("RGB", [Image.effect_noise((400, 300), 100)] * 3).save(colour)
    mime, b64 = cloud.encode(str(colour))
    assert mime == "image/jpeg" and Image.open(io.BytesIO(base64.b64decode(b64))).mode == "RGB"


def test_schemas_sent_to_a_vendor_lose_their_bounds_but_keep_their_shape():
    import json

    from stratamodels.runtimes import cloud, llama

    s = dict(
        type="object",
        properties=dict(
            n=dict(type="integer", minimum=0, maximum=3),
            minimum=dict(type="string", pattern="^a", maxLength=4),  # a field named like a keyword stays
            tags=dict(type="array", items=dict(type="string", format="x"), minItems=3, maxItems=8),
            one=dict(type="array", items=dict(type="string"), minItems=1),
            kind={"enum": [{"format": "png"}, {"format": "jpeg"}]},  # literal values are data: their keys stay
            fixed={"const": {"maxLength": 2}},
        ),
        required=["n", "minimum"],
        additionalProperties=False,
    )
    assert cloud.portable(s) == dict(
        type="object",
        properties=dict(
            n=dict(type="integer"),
            minimum=dict(type="string"),
            tags=dict(type="array", items=dict(type="string")),
            one=dict(type="array", items=dict(type="string"), minItems=1),
            kind={"enum": [{"format": "png"}, {"format": "jpeg"}]},
            fixed={"const": {"maxLength": 2}},
        ),
        required=["n", "minimum"],
        additionalProperties=False,
    )
    photo = json.dumps(
        cloud.portable(llama.preset("photo-describe-v1")[1])
    )  # the schema the cloud describe-photos candidates failed on
    assert '"minimum"' not in photo and '"maxItems"' not in photo and '"additionalProperties": false' in photo
    ctx_prompt, ctx_schema = llama.preset("photo-context-v1")
    assert "side" in ctx_prompt and ctx_schema is not None
    ctx_portable = cloud.portable(ctx_schema)
    assert set(ctx_portable["required"]) == {"side", "era", "medium", "lighting", "setting", "issues"}
    assert ctx_portable["additionalProperties"] is False
    cor_prompt, cor_schema = llama.preset("photo-corners-v1")
    assert "tl" in cor_prompt and "0..1000" in cor_prompt and cor_schema is not None
    cor_portable = cloud.portable(cor_schema)
    assert set(cor_portable["required"]) == {"tl", "tr", "br", "bl"}
    assert cor_portable["additionalProperties"] is False
    for corner in ("tl", "tr", "br", "bl"):
        assert cor_schema["properties"][corner]["items"] == {"type": "integer", "minimum": 0, "maximum": 1000}
        assert cor_portable["properties"][corner] == {"type": "array", "items": {"type": "integer"}}
    back_prompt, back_schema = llama.preset("photo-back-v1")
    assert "NEVER guess" in back_prompt and "`date`" in back_prompt and "1800..2100" in back_prompt
    assert back_schema is not None
    back_portable = cloud.portable(back_schema)
    assert set(back_portable["required"]) == {"transcription", "date", "location", "people", "notes"}
    assert back_portable["additionalProperties"] is False
    date_props = back_portable["properties"]["date"]["properties"]
    assert set(back_portable["properties"]["date"]["required"]) == {"year", "quarter", "season", "month", "day", "raw"}
    assert date_props["month"] == {"type": ["integer", "null"]}
    assert back_schema["properties"]["date"]["properties"]["month"] == {
        "type": ["integer", "null"],
        "minimum": 1,
        "maximum": 12,
    }
    assert date_props["season"]["enum"] == ["spring", "summer", "autumn", "winter", None]


def test_a_picture_is_sent_as_the_type_its_bytes_are_not_its_name(tmp_path):
    """The Claude API refused a book export named .png that held a JPEG ("specified using the image/png media type"); a TIFF or BMP,
    which no vendor takes as it is, is redrawn as PNG."""
    import base64

    from PIL import Image

    from stratamodels.runtimes import cloud

    liar = tmp_path / "plate.png"
    Image.new("RGB", (40, 30), (200, 10, 10)).save(liar, "JPEG")
    assert cloud.encode(str(liar)) == ("image/jpeg", base64.b64encode(liar.read_bytes()).decode())
    for fmt, name in (("GIF", "a.jpg"), ("WEBP", "b.jpg"), ("PNG", "c.jpg")):
        Image.new("RGB", (8, 8)).save(tmp_path / name, fmt)
        assert cloud.encode(str(tmp_path / name))[0] == f"image/{fmt.lower()}"
    tif = tmp_path / "scan.tif"
    Image.new("L", (20, 20), 128).save(tif)
    mime, b64 = cloud.encode(str(tif))
    assert mime == "image/png" and base64.b64decode(b64).startswith(b"\x89PNG")
    assert cloud.sniff(b"nothing") is None


# ---- meta-api ----------------------------------------------------------------------------------------------------------------------------

MUSE_PRICE = dict(input=1.0, output=4.0, cache_read=0.1)


def muse(**extra):
    return model("muse", model="muse-x", price=MUSE_PRICE, **extra)


def muse_reply(content="ok", finish="stop", **msg):
    return dict(
        model="muse-x-1",
        choices=[dict(message=dict(content=content, **msg), finish_reason=finish)],
        usage=dict(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=40)),
    )


def test_meta_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for options, msg in (
        (dict(price=MUSE_PRICE), "no Meta model id"),
        (dict(model="muse-x"), "no price"),
        (dict(model="muse-x", price=MUSE_PRICE, effort="max"), "effort is one of"),
        (dict(model="muse-x", price=MUSE_PRICE), "META_MODEL_API_KEY"),
    ):
        with pytest.raises(RunError, match=msg):
            meta.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, META_MODEL_API_KEY="LLM_0123456789")
    assert meta.load(muse(base_url="http://local/v1/"), "/m")["url"] == "http://local/v1/chat/completions"
    assert runtimes.get("meta-api") is meta and runtimes.available()["meta-api"] == []


def test_meta_request_bodies(tmp_path):
    h = dict(model="muse-x", effort="low")
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    b = meta.body(h, cloud.parse(dict(prompt="what", image=str(img), system="s", schema={"type": "object"})))
    assert (
        b["max_completion_tokens"] == 2048 + meta.ROOM["low"]
        and "max_tokens" not in b
        and b["reasoning_effort"] == "low"
    )
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert b["messages"][1]["content"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert b["response_format"]["json_schema"] == {"name": "answer", "schema": {"type": "object"}}
    # a picture counts as IMAGE_TOKENS, not as its base64
    assert meta.IMAGE_TOKENS < meta.input_bound(b) < meta.IMAGE_TOKENS + 1000

    chat = dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], effort="high", temperature=0.2)
    b = meta.body(h, cloud.parse(dict(chat, tool_choice="auto")))
    assert b["tools"] == [{"type": "function", "function": {"name": "f"}}] and b["tool_choice"] == "auto"
    assert (b["reasoning_effort"], b["temperature"]) == ("high", 0.2)
    assert "tools" not in meta.body(h, cloud.parse(dict(chat, tool_choice="none")))
    bare = meta.body(dict(model="m", effort=None), cloud.parse(dict(prompt="x")))
    assert "reasoning_effort" not in bare and bare["max_completion_tokens"] == 2048 + meta.ROOM["high"]
    with pytest.raises(RunError, match="tools need a chat"):
        meta.body(h, cloud.parse(dict(prompt="x", tools=[{"name": "f"}])))


def test_meta_run_prices_the_usage_and_records(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, META_MODEL_API_KEY="LLM_0123456789")
    h = meta.load(muse(), "/m")
    with pytest.raises(spend.OverBudget, match="no budget is set for Meta"):
        meta.run(h, dict(prompt="hi"), post=Post())
    settings.save(dict(meta_budget_usd=1.0))
    waits = []
    post = Post(cloud.HttpError(429, "slow", retry_after=2.0), muse_reply())
    out = meta.run(h, dict(prompt="hi"), post=post, sleep=waits.append)
    usd = (60 * 1.0 + 10 * 4.0 + 40 * 0.1) / 1e6
    assert out == dict(
        text="ok",
        tokens_in=100,
        tokens_out=10,
        cost_usd=round(usd, 6),
        list_cost_usd=round(usd, 6),
        seconds=out["seconds"],
        model="muse",
        provider="meta",
        finish="stop",
    )
    assert waits == [2.0] and post.calls[0][2] == {"authorization": "Bearer LLM_0123456789"}
    assert spend.state("meta")["spent"] == pytest.approx(usd, abs=1e-6)

    call = dict(id="c1", function=dict(name="f", arguments='{"a": 1}'))
    out = meta.run(
        h,
        dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}]),
        post=Post(muse_reply("", "tool_calls", tool_calls=[call])),
    )
    assert out["tool_calls"] == [dict(id="c1", name="f", arguments={"a": 1})]
    assert (out["stop_reason"], out["resolved_model"], out["cache_read"]) == ("tool_calls", "muse-x-1", 40)

    with pytest.raises(RunError, match="Meta Model API 400"):
        meta.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(400, "bad")))
    with pytest.raises(RunError, match="could not reach"):
        meta.run(h, dict(prompt="hi"), post=Post(RunError("could not reach x")))
    assert [c["ok"] for c in ledger.api_log()].count(False) == 2 and spend.state("meta")["reserved"] == 0

    for choice in ("required", {"type": "function", "function": {"name": "f"}}):
        with pytest.raises(RunError, match="tool_choice auto or none"):
            meta.run(h, dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], tool_choice=choice))
    with pytest.raises(AttributeError):  # a 200 that is not a completion
        meta.run(h, dict(prompt="hi"), post=Post([]))
    assert spend.state("meta")["reserved"] == 0

    settings.save(dict(meta_budget_usd=0.001))
    with pytest.raises(spend.OverBudget):
        meta.run(h, dict(prompt="hi", max_tokens=1000), post=Post())


# ---- subq-api ----------------------------------------------------------------------------------------------------------------------------


def savant(**extra):
    return model("savant", model="subq-savant-1.4", price=dict(input=1.0, output=4.0, cache_read=0.1), **extra)


def test_subq_load_refuses_what_it_cannot_serve(tmp_path, monkeypatch):
    for options, msg in (
        (dict(price=MUSE_PRICE), "no SubQ model id"),
        (dict(model="s"), "no price"),
        (dict(model="s", price=MUSE_PRICE, effort="none"), "effort is one of"),
        (dict(model="s", price=MUSE_PRICE), "SUBQ_API_KEY"),
    ):
        key_file(tmp_path, monkeypatch)
        with pytest.raises(RunError, match=msg):
            subq.load(model(**options), "/m")
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    h = subq.load(savant(base_url="http://local/v1/", effort="max"), "/m")
    assert h["url"] == "http://local/v1/chat/completions" and h["effort"] == "max"
    assert runtimes.get("subq-api") is subq and runtimes.available()["subq-api"] == []


def test_subq_request_bodies(tmp_path):
    h = dict(model="subq-savant-1.4", effort="low")
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    b = subq.body(h, cloud.parse(dict(prompt="what", image=str(img), system="s", schema={"type": "object"})))
    # SubQ's limit is max_tokens (it counts the reasoning), and thinking cannot be switched off
    assert (
        b["max_tokens"] == 2048 + subq.ROOM["low"]
        and "max_completion_tokens" not in b
        and b["reasoning_effort"] == "low"
    )
    assert b["messages"][1]["content"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert b["response_format"]["json_schema"] == {"name": "answer", "schema": {"type": "object"}}
    assert subq.IMAGE_TOKENS < subq.input_bound(b) < subq.IMAGE_TOKENS + 1000

    # medium is sent as SubQ maps it (high); max is its own; temperature is fixed at 1, so a job's is not sent
    chat = dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], temperature=0.2)
    b = subq.body(h, cloud.parse(dict(chat, effort="medium", tool_choice="auto")))
    assert b["tools"] == [{"type": "function", "function": {"name": "f"}}] and b["tool_choice"] == "auto"
    assert (b["reasoning_effort"], "temperature" in b) == ("high", False)
    assert subq.body(dict(model="m", effort="max"), cloud.parse(dict(prompt="x")))["reasoning_effort"] == "max"
    assert "tools" not in subq.body(h, cloud.parse(dict(chat, tool_choice="none")))
    bare = subq.body(dict(model="m", effort=None), cloud.parse(dict(prompt="x")))
    assert "reasoning_effort" not in bare and bare["max_tokens"] == 2048 + subq.ROOM["high"]
    with pytest.raises(RunError, match="tools need a chat"):
        subq.body(h, cloud.parse(dict(prompt="x", tools=[{"name": "f"}])))


def test_subq_run_prices_the_usage_and_records(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    h = subq.load(savant(), "/m")
    with pytest.raises(spend.OverBudget, match="no budget is set for SubQ"):
        subq.run(h, dict(prompt="hi"), post=Post())
    settings.save(dict(subq_budget_usd=1.0))
    waits = []
    post = Post(cloud.HttpError(429, "slow"), muse_reply())
    out = subq.run(h, dict(prompt="hi"), post=post, sleep=waits.append)
    usd = (60 * 1.0 + 10 * 4.0 + 40 * 0.1) / 1e6
    assert out["cost_usd"] == round(usd, 6) and out["provider"] == "subq" and out["model"] == "savant"
    assert (out["tokens_in"], out["tokens_out"], out["finish"]) == (100, 10, "stop")
    assert waits == [5.0] and post.calls[0][2] == {"authorization": "Bearer sq_0123456789"}
    assert spend.state("subq")["spent"] == pytest.approx(usd, abs=1e-6)

    with pytest.raises(RunError, match="SubQ API 402"):
        subq.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(402, "insufficient_credits")))
    with pytest.raises(RunError, match="tool_choice auto or none"):
        subq.run(h, dict(messages=[{"role": "user", "content": "go"}], tools=[{"name": "f"}], tool_choice="required"))
    assert [c["ok"] for c in ledger.api_log()].count(False) == 1 and spend.state("subq")["reserved"] == 0

    settings.save(dict(subq_budget_usd=0.001))
    with pytest.raises(spend.OverBudget):
        subq.run(h, dict(prompt="hi", max_tokens=1000), post=Post())


def test_a_gemini_model_can_name_its_default_effort(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="g" * 20)
    with pytest.raises(RunError, match="effort is one of"):
        gemini.load(model(model="gemini-x", effort="max"), "/m")
    h = gemini.load(model(model="gemini-x", effort="high"), "/m")
    for params, level in ((dict(prompt="hi"), "high"), (dict(prompt="hi", effort="low"), "low")):
        post = Post(reply())
        gemini.run(h, params, post=post)
        assert post.calls[0][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": level}


def _tiny_png_b64(w=16, h=12):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), (180, 90, 40)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_gemini_image_generation_saves_image_and_bills_image_output(ledger, tmp_path, monkeypatch):  # noqa: F811
    import os

    from stratamodels import registry

    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=10.0))
    h = gemini.load(
        model(
            key="gemini-nano-banana-3-api",
            model="gemini-nano-banana-3",
            mode="image",
            max_image_size="8K",
            keys=["gemini"],
            price=dict(input=1.50, output=7.50, image_output=30.00),
        ),
        "/m",
    )
    ref = tmp_path / "ref.png"
    from PIL import Image

    Image.new("RGB", (8, 8), (10, 20, 30)).save(ref)
    img_b64 = _tiny_png_b64(24, 16)
    resp = dict(
        candidates=[
            dict(
                finishReason="STOP",
                content=dict(
                    parts=[
                        dict(thought=True, inlineData=dict(mimeType="image/png", data=_tiny_png_b64(4, 4))),
                        dict(text="Here is your fox."),
                        dict(inlineData=dict(mimeType="image/png", data=img_b64)),
                    ]
                ),
            )
        ],
        usageMetadata=dict(
            promptTokenCount=1000,
            candidatesTokenCount=1690,
            thoughtsTokenCount=10,
            candidatesTokensDetails=[
                dict(modality="TEXT", tokenCount=10),
                dict(modality="IMAGE", tokenCount=1680),
            ],
        ),
    )
    post = Post(dict(totalTokens=1000), resp)
    out = gemini.run(
        h,
        dict(
            prompt="a red fox",
            width=1920,
            height=1080,
            refs=[str(ref)],
            steps=4,
            guidance=3.5,
            expand=True,
            seed=42,
            out_dir=str(tmp_path / "out"),
        ),
        post=post,
    )
    req = post.calls[1][1]
    assert req["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]
    assert req["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}
    assert req["generationConfig"]["seed"] == 42
    assert os.path.isfile(out["path"]) and (out["width"], out["height"]) == (24, 16)
    assert out["image_tokens_out"] == 1680 and len(out["images"]) == 1
    # 1000 * 1.50 + (10 + 10) * 7.50 + 1680 * 30.00 = 1500 + 150 + 50400 = 52050 / 1e6 = 0.05205
    assert out["cost_usd"] == pytest.approx(0.05205, abs=1e-6)

    # Batch request includes imageConfig and image_output worst-case reserve
    b, worst, log = gemini.batch_request(h, dict(prompt="a fox", aspect_ratio="1:1", image_size="8K"))
    assert b["generationConfig"]["imageConfig"] == {"aspectRatio": "1:1", "imageSize": "8K"}
    assert log["image_config"] == {"aspectRatio": "1:1", "imageSize": "8K"}
    assert worst >= 0.17  # 11340 * 30 / 1e6 * 0.5 = 0.1701

    # max_image_size cap is enforced
    h4 = gemini.load(
        model(
            key="gemini-nano-banana-2.1-api",
            model="gemini-nano-banana-2.1",
            mode="image",
            max_image_size="4K",
            keys=["gemini"],
            price=dict(input=1.50, output=7.50, image_output=30.00),
        ),
        "/m",
    )
    with pytest.raises(RunError, match="from 1K to 4K"):
        gemini.run(h4, dict(prompt="a fox", image_size="8K"), post=post)

    # Shipped models.toml registers all four Nano Banana API models on image-generate
    reg = registry.Registry.from_dict(registry.file_dict())
    for k in (
        "gemini-nano-banana-3-api",
        "gemini-nano-banana-2.1-api",
        "gemini-3.1-flash-image-api",
        "gemini-3-pro-image-api",
    ):
        assert "image-generate" in reg.models[k].roles


def test_gemini_explicit_context_cache_and_auto_cache(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=10.0))
    monkeypatch.setattr(gemini, "_caches", {})
    h = gemini.load(
        model(model="gemini-3.8-flash", keys=["gemini"], price=dict(input=0.75, output=3.75, cache_read=0.075)), "/m"
    )

    # Direct create_cache + delete_cache
    post = Post(dict(name="cachedContents/abc123", expireTime="2026-12-10T11:00:00Z"))
    created = gemini.create_cache(h, system="long instructions", ttl_s=1800, display_name="sys", post=post)
    assert created["name"] == "cachedContents/abc123"
    assert post.calls[0][0] == gemini.CACHES_URL
    assert post.calls[0][1]["model"] == "models/gemini-3.8-flash" and post.calls[0][1]["ttl"] == "1800s"

    deleted = []
    gemini.delete_cache(
        "cachedContents/abc123", send=lambda url, **kw: deleted.append((url, kw["method"])) or (200, b"")
    )
    assert deleted == [(f"{gemini.HOST}/v1beta/cachedContents/abc123", "DELETE")]

    # Direct cached_content pass-through refuses redundant system/tools
    with pytest.raises(RunError, match="cached_content cannot be combined"):
        gemini.run(h, dict(prompt="hi", system="sys", cached_content="cachedContents/abc123"), post=Post(reply()))

    # cache_ttl creates once and reuses on second call
    calls = []

    def multi_post(url, data, headers):
        calls.append((url, data))
        if url == gemini.CACHES_URL:
            return dict(name="cachedContents/auto1")
        if url.endswith(":countTokens"):
            return dict(totalTokens=50)
        return reply("cached-ok", prompt=50, cached=40)

    r1 = gemini.run(h, dict(prompt="q1", system="big system prompt", cache_ttl=600), post=multi_post)
    r2 = gemini.run(h, dict(prompt="q2", system="big system prompt", cache_ttl=600), post=multi_post)
    assert r1["text"] == "cached-ok" and r2["text"] == "cached-ok"
    cache_creates = [c for c in calls if c[0] == gemini.CACHES_URL]
    assert len(cache_creates) == 1  # second call reused the cachedContents resource
    gen_reqs = [c[1] for c in calls if c[0].endswith(":generateContent")]
    assert all(
        req.get("cachedContent") == "cachedContents/auto1" and "systemInstruction" not in req for req in gen_reqs
    )


def test_gemini_image_and_cache_edge_cases_and_validation(ledger, tmp_path, monkeypatch):  # noqa: F811
    import os

    from PIL import Image

    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=10.0))
    monkeypatch.setattr(gemini, "_caches", {})

    # load() option validation
    with pytest.raises(RunError, match="mode"):
        gemini.load(model(model="g", mode="video", keys=["gemini"], price=dict(input=1, output=1)), "/m")
    with pytest.raises(RunError, match="min_image_size"):
        gemini.load(
            model(model="g", mode="image", min_image_size="16K", keys=["gemini"], price=dict(input=1, output=1)), "/m"
        )
    with pytest.raises(RunError, match="max_image_size"):
        gemini.load(
            model(model="g", mode="image", max_image_size="16K", keys=["gemini"], price=dict(input=1, output=1)), "/m"
        )
    with pytest.raises(RunError, match="cannot exceed"):
        gemini.load(
            model(
                model="g",
                mode="image",
                min_image_size="4K",
                max_image_size="1K",
                keys=["gemini"],
                price=dict(input=1, output=1),
            ),
            "/m",
        )

    # _size_from_dims clamps to [min_size, max_size] and _image_out_tokens is model-specific
    assert gemini._size_from_dims(8192, 8192, "4K") == "4K"
    assert gemini._size_from_dims(8192, 8192, "8K") == "8K"
    assert gemini._size_from_dims(512, 512, "8K", "1K") == "1K"
    assert gemini._size_from_dims(512, 512, "4K", "512") == "512"
    assert gemini._image_out_tokens("gemini-3-pro-image", "4K") == 2000
    assert gemini._image_out_tokens("gemini-3.1-flash-image", "512") == 747
    assert gemini._image_out_tokens("gemini-nano-banana-3", "4K") == 3780

    h = gemini.load(
        model(
            key="gemini-nb3",
            model="gemini-nano-banana-3",
            mode="image",
            max_image_size="8K",
            keys=["gemini"],
            price=dict(input=1.50, output=7.50, image_output=30.00),
        ),
        "/m",
    )

    # _prepare() param validation errors (including invalid width with explicit aspect_ratio and below-min image_size)
    for bad, msg in (
        (dict(prompt="x", audios="not-a-list"), "audios is a list"),
        (dict(prompt="x", audios=[str(tmp_path / "missing.wav")]), "audio file does not exist"),
        (dict(prompt="x", seed="nope"), "seed is a whole number"),
        (dict(prompt="x", cached_content="bad-prefix"), "cachedContents/"),
        (dict(prompt="x", cache_ttl="nope"), "cache_ttl is a whole number"),
        (dict(prompt="x", cache_ttl=10), "at least 60"),
        (dict(prompt="x", response_modalities=[]), "response_modalities"),
        (dict(prompt="x", aspect_ratio="99:1"), "aspect_ratio"),
        (dict(prompt="x", width="bad", height=100), "width and height"),
        (dict(prompt="x", aspect_ratio="1:1", width="bad", height=100), "width and height"),
        (dict(prompt="x", width=0, height=100), "must be positive"),
        (dict(prompt="x", image_size="16K"), "image_size is one of"),
        (dict(prompt="x", image_size="512"), "supports image_size from 1K to 8K"),
    ):
        with pytest.raises(RunError, match=msg):
            gemini.run(h, bad, post=Post(reply()))

    # Image mode with no candidatesTokensDetails falls back to billing candidatesTokenCount as image_tokens_out,
    # and returning no image raises RunError on live and batch _finish
    no_img_resp = dict(
        candidates=[dict(finishReason="STOP", content=dict(parts=[dict(text="sorry")]))],
        usageMetadata=dict(promptTokenCount=10, candidatesTokenCount=1120, thoughtsTokenCount=5),
    )
    assert gemini._usage(no_img_resp, image_mode=True)["image_tokens_out"] == 1120
    with pytest.raises(RunError, match="returned no image"):
        gemini.run(h, dict(prompt="a fox"), post=Post(dict(totalTokens=10), no_img_resp))

    # Batch round-trip through batch_request -> batch_answer preserves out_dir and refuses missing image
    img_b64 = _tiny_png_b64(12, 10)
    batch_img_resp = dict(
        candidates=[
            dict(
                finishReason="STOP",
                content=dict(parts=[dict(inlineData=dict(mimeType="image/png", data=img_b64))]),
            )
        ],
        usageMetadata=dict(
            promptTokenCount=100,
            candidatesTokenCount=1120,
            candidatesTokensDetails=[dict(modality="IMAGE", tokenCount=1120)],
        ),
    )
    bout_dir = tmp_path / "bout"
    _, _, blog = gemini.batch_request(h, dict(prompt="a fox", out_dir=str(bout_dir)))
    assert blog["out_dir"] == str(bout_dir)
    ticket = spend.reserve("gemini", 0.1)
    bout = gemini.batch_answer(h, blog, dict(response=batch_img_resp), ticket, "batches/7", 1.0)
    assert (
        os.path.isfile(bout["path"])
        and os.path.dirname(bout["path"]) == str(bout_dir)
        and (bout["width"], bout["height"]) == (12, 10)
        and bout["batch"] == "batches/7"
    )

    ticket2 = spend.reserve("gemini", 0.1)
    with pytest.raises(RunError, match="returned no image"):
        gemini.batch_answer(h, blog, dict(response=no_img_resp), ticket2, "batches/7", 1.0)

    # create_cache with tools, messages, images, audios, and error paths; delete_cache validation & error
    h_txt = gemini.load(
        model(model="gemini-3.8-flash", keys=["gemini"], price=dict(input=0.75, output=3.75, cache_read=0.075)), "/m"
    )
    with pytest.raises(RunError, match="at least 60"):
        gemini.create_cache(h_txt, system="x", ttl_s=10)
    img = tmp_path / "c.png"
    Image.new("RGB", (8, 8)).save(img)
    wav = tmp_path / "c.wav"
    wav.write_bytes(b"RIFFdemo")
    tools = [dict(type="function", function=dict(name="ping", description="p", parameters=dict(type="object")))]
    p_media = Post(dict(name="cachedContents/media1"))
    gemini.create_cache(
        h_txt, text="hi", images=[str(img)], audios=[str(wav)], tools=tools, tool_choice="auto", post=p_media
    )
    assert len(p_media.calls[0][1]["contents"][0]["parts"]) == 3 and "tools" in p_media.calls[0][1]
    p_msgs = Post(dict(name="cachedContents/msgs1"))
    gemini.create_cache(h_txt, messages=[dict(role="system", content="s"), dict(role="user", content="u")], post=p_msgs)
    assert p_msgs.calls[0][1]["systemInstruction"]["parts"][0]["text"] == "s"
    with pytest.raises(RunError, match="refused cachedContents"):
        gemini.create_cache(h_txt, system="x", post=Post(cloud.HttpError(400, "too small")))
    with pytest.raises(RunError, match="cachedContents/"):
        gemini.delete_cache("bad")
    with pytest.raises(RunError, match="refused delete cache"):
        gemini.delete_cache(
            "cachedContents/x", send=lambda *a, **k: (_ for _ in ()).throw(cloud.HttpError(404, "gone"))
        )

    # _maybe_auto_cache gracefully falls back on RunError
    def fail_cache(url, data, headers):
        if url == gemini.CACHES_URL:
            raise cloud.HttpError(400, "too small")
        if url.endswith(":countTokens"):
            return dict(totalTokens=10)
        return reply("fallback-ok")

    r_fb = gemini.run(h_txt, dict(prompt="q", system="tiny", cache_ttl=600), post=fail_cache)
    assert r_fb["text"] == "fallback-ok"

    # _maybe_auto_cache merges top-level + message-level system instructions and strips them on both miss and hit
    cache_posts = []

    def ok_cache(url, data, headers):
        if url == gemini.CACHES_URL:
            cache_posts.append(data)
            return dict(name="cachedContents/merged1", usageMetadata=dict(totalTokenCount=2048))
        if url.endswith(":countTokens"):
            return dict(totalTokens=10)
        assert data["cachedContent"] == "cachedContents/merged1"
        assert "systemInstruction" not in data
        return reply("merged-ok")

    chat_params = dict(
        system="top sys",
        messages=[dict(role="system", content="msg sys"), dict(role="user", content="hello")],
        cache_ttl=600,
    )
    assert gemini.run(h_txt, chat_params, post=ok_cache)["text"] == "merged-ok"
    assert gemini.run(h_txt, chat_params, post=ok_cache)["text"] == "merged-ok"
    assert len(cache_posts) == 1
    assert cache_posts[0]["systemInstruction"]["parts"][0]["text"] == "top sys\n\nmsg sys"

    # Exhausted budget refuses auto-cache POST (no billable cache created before OverBudget)
    settings.save(dict(gemini_budget_usd=0.0))
    posted_urls = []

    def spy_post(url, data, headers):
        posted_urls.append(url)
        return dict(totalTokens=10)

    with pytest.raises(RunError, match="no budget"):
        gemini.run(h_txt, dict(prompt="q", system="brand new prefix", cache_ttl=600), post=spy_post)
    assert gemini.CACHES_URL not in posted_urls


def test_limits_are_read_from_the_options():
    assert cloud.limits_of({}) == []
    assert cloud.limits_of(dict(rpm=250)) == [(250, 60)]
    got = cloud.limits_of(
        dict(limits=[dict(calls=10, per="hour"), dict(calls=100, per="day"), dict(calls=3, per=2.5)], rpm=5)
    )
    assert got == [(10, 3600), (100, 86400), (3, 2.5), (5, 60)]
    for bad in (dict(calls=0, per="day"), dict(calls=1, per="fortnight"), dict(per="day"), dict(calls=1, per=0)):
        with pytest.raises(RunError, match="limit"):
            cloud.limits_of(dict(limits=[bad]))


def test_rate_gate_holds_a_call_that_would_pass_a_limit(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cloud, "clock", lambda: now[0])
    key, naps = "x:gate", []

    def nap(s):
        naps.append(s)
        now[0] += s

    limits = [(3, 60)]
    for _ in range(3):
        cloud.wait_turn(key, limits, nap)
    assert naps == [] and cloud.used(key) == 3 and cloud.share(key, limits) == 1.0
    cloud.wait_turn(key, limits, nap)  # the fourth waits for the first to leave the minute
    assert naps and 59.9 < sum(naps) <= 60.1 and cloud.used(key) == 1  # the first three have left the minute
    cloud.wait_turn(key, [], nap)  # no limit: counted, never held
    assert cloud.used(key) == 2


def test_a_long_window_fails_as_a_rate_limit_instead_of_holding_the_job(monkeypatch):
    from stratamodels import groups

    now = [0.0]
    monkeypatch.setattr(cloud, "clock", lambda: now[0])
    key, limits = "x:day", [(2, 86400), (100, 60)]
    cloud.wait_turn(key, limits, lambda s: None)
    cloud.wait_turn(key, limits, lambda s: None)
    now[0] = 3600.0
    with pytest.raises(RunError, match="rate limit") as e:
        cloud.wait_turn(key, limits, lambda s: pytest.fail("held"))
    assert (
        groups.is_capacity(e.value) and cloud.used(key, 86400) == 2
    )  # a group moves on; the refused call was not counted
    now[0] = 86401.0
    cloud.wait_turn(key, limits, lambda s: pytest.fail("held"))  # the day has passed


def test_subq_waits_its_turn_before_each_call(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=1.0))
    calls = []
    monkeypatch.setattr(cloud, "wait_turn", lambda k, limits, sleep=None, fetch=None: calls.append((k, limits)))
    h = subq.load(savant(limits=[dict(calls=250, per="minute"), dict(calls=9000, per="day")]), "/m")
    subq.run(h, dict(prompt="hi"), post=Post(cloud.HttpError(429, "slow"), muse_reply()), sleep=lambda s: None)
    assert calls == [("subq-api:subq-savant-1.4", [(250, 60), (9000, 86400)])] * 2  # the retry after a 429 counts too


def test_subq_refuses_picture_links_and_estimates_tool_calls(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=1.0))
    h = subq.load(savant(), "/m")
    link = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/a.png"}}]}]
    with pytest.raises(RunError, match="data: URIs"):
        subq.run(h, dict(messages=link), post=Post())
    uri = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
    assert subq.body(h, cloud.parse(dict(messages=uri)))["messages"] == uri


def test_subq_default_path_is_the_stream(ledger, tmp_path, monkeypatch):  # noqa: F811
    """Without an injected `post` the call goes through sse.openai_chat: a streamed request with usage asked for, put back together."""
    from test_sse import Response, delta

    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=1.0))
    sent = []

    def urlopen(req, timeout=None):
        sent.append((req.full_url, json.loads(req.data), dict(req.header_items())))
        usage = dict(model="subq-savant-1.4", choices=[], usage=dict(prompt_tokens=20, completion_tokens=5))
        return Response(delta("po"), delta("ng", finish="stop"), usage, b"data: [DONE]\n")

    monkeypatch.setattr(sse.urllib.request, "urlopen", urlopen)
    out = subq.run(subq.load(savant(), "/m"), dict(prompt="ping"))
    url, body, headers = sent[0]
    assert (
        url == "https://api.subq.ai/v1/chat/completions"
        and body["stream"]
        and body["stream_options"] == {"include_usage": True}
    )
    assert "max_completion_tokens" not in body and headers["Authorization"] == "Bearer sq_0123456789"
    assert (out["text"], out["tokens_in"], out["tokens_out"]) == ("pong", 20, 5)


# ---- subq-decide -------------------------------------------------------------------------------------------------------------------------

QUESTIONS = {
    "escalate": {"type": "noul", "instructions": "Should a nurse see this today?"},
    "queue": {"type": "choice", "instructions": "Where?", "criteria": {"nurse": "phone", "pharmacy": None}},
    "acuity": {"type": "score", "instructions": "How urgent?", "criteria": ["week", "day", "hour"]},
}


def snap(**extra):
    return model("snap", model="subq-snap-1.3", price=dict(input=0.5, output=0.0), **extra)


def test_decide_checks_its_params_before_a_call_is_made(tmp_path, monkeypatch):
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    h = subqdecide.load(snap(), "/m")
    assert h["url"] == "https://api.subq.ai/v1/systemone" and h["gate"] == "subq-decide:subq-snap-1.3"
    for params, msg in (
        (dict(questions=QUESTIONS), "give a state"),
        (dict(state="x"), "1 to 256"),
        (dict(state="x", questions=QUESTIONS, prompt="y"), "unknown params"),
        (dict(state="x", questions={"q": {"type": "maybe", "instructions": "i"}}), "type is one of"),
        (dict(state="x", questions={"q": {"type": "noul"}}), "instructions"),
        (
            dict(state="x", questions={"q": {"type": "choice", "instructions": "i", "criteria": {"a": None}}}),
            "2 to 2,500",
        ),
        (dict(state="x", questions={"q": {"type": "score", "instructions": "i", "criteria": ["a"]}}), "2 to 10"),
        (dict(state="x", questions=QUESTIONS, images=["a"] * 17), "up to 16"),
    ):
        with pytest.raises(RunError, match=msg):
            subqdecide.body(h, params)


def test_decide_sends_pictures_as_media_type_and_base64(tmp_path, monkeypatch):
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    h = subqdecide.load(snap(), "/m")
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    b = subqdecide.body(h, dict(state={"a": 1}, questions=QUESTIONS, images=[str(png)]))
    assert b["images"] == [dict(mediaType="image/png", base64="iVBORw==")] and b["state"] == {"a": 1}
    assert subqdecide.IMAGE_TOKENS < subqdecide.input_bound(b) < subqdecide.IMAGE_TOKENS + 1500


def test_decide_prices_input_tokens_only_and_records(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    h = subqdecide.load(snap(), "/m")
    with pytest.raises(spend.OverBudget, match="no budget is set for SubQ"):
        subqdecide.run(h, dict(state="x", questions=QUESTIONS), post=Post())
    settings.save(dict(subq_budget_usd=1.0))
    reply = dict(
        model="subq-snap-1.3",
        answers={"escalate": {"type": "noul", "noul": 0.9}},
        usage=dict(input_tokens=2000, output_tokens=0),
    )
    post = Post(cloud.HttpError(429, "slow"), reply)
    out = subqdecide.run(h, dict(state="x", questions=QUESTIONS), post=post, sleep=lambda s: None)
    assert out["answers"]["escalate"]["noul"] == 0.9 and out["json"]["escalate"]["answer"] == {"value": True}
    assert (out["tokens_in"], out["tokens_out"], out["provider"], out["model"]) == (2000, 0, "subq", "snap")
    assert out["cost_usd"] == pytest.approx(2000 * 0.5 / 1e6) and spend.state("subq")["calls"] == 1
    assert post.calls[0][2] == {"authorization": "Bearer sq_0123456789"}
    with pytest.raises(RunError, match="SubQ Decisions API 422"):
        subqdecide.run(h, dict(state="x", questions=QUESTIONS), post=Post(cloud.HttpError(422, "not a decision model")))
    with pytest.raises(RunError, match="without `answers`"):
        subqdecide.run(h, dict(state="x", questions=QUESTIONS), post=Post(dict(model="m")))
    assert spend.state("subq")["reserved"] == 0


def test_the_limit_counts_again_from_the_ledger_after_a_restart(ledger, monkeypatch):  # noqa: F811
    """Every call is a ledger row: the first use of a model after a start fills its windows from them, so a daily cap survives a restart."""
    wall = 1_000_000.0
    monkeypatch.setattr(cloud.time, "time", lambda: wall)
    monkeypatch.setattr(cloud, "clock", lambda: 5000.0)
    for ago in (
        100.0,
        3600.0,
        90_000.0,
    ):  # inside the minute? no: 100 s ago is outside it, 3600 s inside the day, 90,000 s outside
        spend.record(spend.reserve("nim", 0.0, now=wall), "vendor-model", now=wall - ago, model_key="mine")
    spend.record(spend.reserve("nim", 0.0, now=wall), "other-model", now=wall - 10, model_key="other")
    key, limits = "x:seeded", [(5, 60), (2, 86400)]
    fetch = lambda since: spend.call_times("nim", since, "vendor-model", "mine")
    cloud.seed(key, limits, fetch)
    assert (
        cloud.used(key, 60) == 0 and cloud.used(key, 86400) == 2
    )  # the day's two, not the third nor the other model's
    cloud.seed(key, limits, fetch)  # once only
    assert cloud.used(key, 86400) == 2
    with pytest.raises(
        RunError, match="rate limit"
    ):  # the day's cap is reached, 3,600 s in: the oldest leaves in about 82,800 s
        cloud.wait_turn(key, limits, lambda s: None, fetch)


def test_decide_prices_a_call_with_pictures_at_the_image_rate(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=1.0))
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    price = dict(input=0.04, image_input=0.08, output=0.0)
    h = subqdecide.load(model("snap", model="subq-snap-1.3", price=price), "/m")
    reply = dict(answers={"q": {"type": "noul", "noul": 0.5}}, usage=dict(input_tokens=1_000_000, output_tokens=0))
    text = subqdecide.run(h, dict(state="x", questions=QUESTIONS), post=Post(reply))
    pic = subqdecide.run(h, dict(state="x", questions=QUESTIONS, images=[str(png)]), post=Post(reply))
    assert (text["cost_usd"], pic["cost_usd"]) == (0.04, 0.08)


def test_subq_records_an_empty_answer_as_a_failed_call_and_keeps_the_charge(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=1.0))
    h = subq.load(savant(), "/m")
    with pytest.raises(RunError, match="empty response"):
        subq.run(h, dict(prompt="hi"), post=Post(muse_reply("", "length")))
    row = ledger.api_log()[0]
    assert (
        row["ok"] is False and "empty response" in row["error"] and row["cost_usd"] > 0
    )  # charged, and shown as a failure
    with pytest.raises(RunError, match="no JSON answer"):
        subq.run(h, dict(prompt="hi", schema={"type": "object"}), post=Post(muse_reply("not json")))
    assert [c["ok"] for c in ledger.api_log()] == [False, False]


def test_a_price_change_during_a_call_does_not_change_its_price_basis(ledger, tmp_path, monkeypatch):  # noqa: F811
    """Reserved at the price of the minute the call began, recorded at the same: a call that ends after the free spell does not go over."""
    key_file(tmp_path, monkeypatch, SUBQ_API_KEY="sq_0123456789")
    settings.save(dict(subq_budget_usd=0.001))
    price = [
        dict(**{"from": "2026-01-01"}, promo=True, input=0.0, output=0.0),
        dict(**{"from": "2026-12-14"}, input=1.0, output=5.0),
    ]
    h = subq.load(model("savant", model="subq-savant-1.4", price=price), "/m")
    day = [datetime.datetime(2026, 12, 13, 23, 59, 59, tzinfo=datetime.UTC).timestamp()]
    monkeypatch.setattr(spend, "clock", lambda: day[0])

    def slow(url, body, headers):
        day[0] += 5  # the call ends after midnight
        return muse_reply()

    out = subq.run(h, dict(prompt="hi"), post=slow)
    assert out["cost_usd"] == 0.0  # priced as the call began


def test_a_free_group_job_makes_one_call_at_a_429_in_every_runtime_that_retries(ledger, tmp_path, monkeypatch):  # noqa: F811
    """cloud.FAST (set by the scheduler for a free-group job with other models left) turns the wait-and-retry at a 429 into an immediate failure."""
    key_file(tmp_path, monkeypatch, META_MODEL_API_KEY="LLM_0123456789", SUBQ_API_KEY="sq_fake_test_key")
    settings.save(dict(meta_budget_usd=1.0, subq_budget_usd=1.0))
    for mod, h, label in (
        (meta, meta.load(muse(), "/m"), "Meta Model"),
        (subq, subq.load(savant(), "/m"), "SubQ"),
    ):
        post = Post(cloud.HttpError(429, "slow"), muse_reply())
        token = cloud.FAST.set(True)
        try:
            with pytest.raises(RunError, match=f"{label} API 429"):
                mod.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
        finally:
            cloud.FAST.reset(token)
        assert len(post.calls) == 1
        again = Post(cloud.HttpError(429, "slow"), muse_reply())  # without the flag the call is tried again
        assert mod.run(h, dict(prompt="hi"), post=again, sleep=lambda s: None)["text"] == "ok" and len(again.calls) == 2
    assert cloud.tries(3) == 3


def test_a_free_group_job_never_falls_to_the_paid_gemini_key(ledger, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789", GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    h = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini-free", "gemini"]), "/m")
    post = Post(cloud.HttpError(429, "quota"), {"totalTokens": 100}, reply('{"a": 2}'))
    token = cloud.FAST.set(True)
    try:
        with pytest.raises(RunError):
            gemini.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
    finally:
        cloud.FAST.reset(token)
    assert [c[2]["x-goog-api-key"] for c in post.calls] == ["free-0123456789"]  # the paid key was not tried


def test_a_free_group_job_never_uses_the_paid_gemini_key_even_when_the_free_day_is_spent_or_it_is_the_last_model(
    ledger,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """cloud.FREE_ONLY (set for every call of a free-group job, the group's last model too) takes the paid key out of the queue: the spent-day skip and the
    429 retry both used to fall to it (Gemini models in the free group spent $6 on the paid key in a day)."""
    monkeypatch.setattr(gemini, "_day_spent_until", {})
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789", GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    h = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini-free", "gemini"]), "/m")
    token = cloud.FREE_ONLY.set(True)
    try:
        post = Post(
            cloud.HttpError(429, "quota"), {"totalTokens": 100}, reply('{"a": 2}')
        )  # a 429 without FAST: the last model of the group
        with pytest.raises(RunError):
            gemini.run(h, dict(prompt="hi"), post=post, sleep=lambda s: None)
        assert {c[2]["x-goog-api-key"] for c in post.calls} == {"free-0123456789"}
        gemini._mark_day_spent("gemini-3.8-flash")  # the free key's day is spent: the paid key is still not taken
        post = Post(reply('{"a": 2}'))
        with pytest.raises(RunError):
            gemini.run(h, dict(prompt="hi"), post=post, sleep=lambda s: None)
        assert post.calls == []
        paid = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini"]), "/m")
        with pytest.raises(RunError, match="free group"):
            gemini.run(paid, dict(prompt="hi"), post=Post(reply("{}")), sleep=lambda s: None)
    finally:
        cloud.FREE_ONLY.reset(token)
    post = Post({"totalTokens": 100}, reply('{"a": 2}'))  # outside a free group the paid key still answers
    assert gemini.run(paid, dict(prompt="hi"), post=post, sleep=lambda s: None)["cost_usd"] > 0
    assert post.calls[0][2]["x-goog-api-key"] == "paid-0123456789"


def test_a_free_group_job_does_not_create_a_paid_key_context_cache(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_FREE_API_KEY="free-0123456789", GEMINI_API_KEY="paid-0123456789")
    settings.save(dict(gemini_budget_usd=1.0))
    h = gemini.load(model("flash", model="gemini-3.8-flash", price=G, keys=["gemini-free", "gemini"]), "/m")
    job = dict(system="s" * 100, cache_ttl=300, messages=None)
    made = []
    monkeypatch.setattr(gemini, "create_cache", lambda *a, **k: made.append(1) or {"name": "cachedContents/x"})
    token = cloud.FREE_ONLY.set(True)
    try:
        assert gemini._maybe_auto_cache(h, job, Post()) is job
    finally:
        cloud.FREE_ONLY.reset(token)
    assert made == []


def test_sse_retrying_does_not_repeat_a_stalled_call_in_a_free_group_job():
    calls = []

    def once():
        calls.append(1)
        raise sse.Stalled("stalled")

    with pytest.raises(sse.Stalled):
        sse.retrying(once)
    assert len(calls) == 2
    calls.clear()
    token = cloud.FAST.set(True)
    try:
        with pytest.raises(sse.Stalled):
            sse.retrying(once)
    finally:
        cloud.FAST.reset(token)
    assert len(calls) == 1


def test_nim_makes_one_call_at_a_429_in_a_free_group_job(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, NVIDIA_API_KEY="nv-0123456789")
    h = nim.load(model("nem", model="nvidia/x"), "/m")
    post = Post(cloud.HttpError(429, "slow"), chat())
    token = cloud.FAST.set(True)
    try:
        with pytest.raises(RunError, match="429"):
            nim.run(h, dict(prompt="hi"), post=post, sleep=lambda s: pytest.fail("waited"))
    finally:
        cloud.FAST.reset(token)
    assert len(post.calls) == 1
