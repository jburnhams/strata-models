"""Multi-turn chat + tool-calling support in claude-api (direct and batched) and POST /v1/chat/completions."""

import json
import threading
import time
from types import SimpleNamespace

import pytest
from cloudfakes import FakeAnthropic, ledger  # noqa: F401
from fastapi.testclient import TestClient

from stratamodels import settings, spend
from stratamodels.registry import Model, Registry, Role
from stratamodels.runtimes import RunError, claude, cloud
from stratamodels.scheduler import Scheduler
from stratamodels.server.app import create_app


def _tool_reply(text="calling tool", tool_calls=(), model="claude-haiku-5-5-20261101", stop="tool_use"):
    content = []
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    for tc_id, name, inp in tool_calls:
        content.append(SimpleNamespace(type="tool_use", id=tc_id, name=name, input=inp))
    return SimpleNamespace(
        model=model,
        stop_reason=stop,
        content=content,
        usage=SimpleNamespace(
            input_tokens=300,
            output_tokens=40,
            cache_read_input_tokens=200,
            cache_creation_input_tokens=100,
        ),
    )


def test_claude_multi_turn_messages_vision_tools_and_batch(ledger):  # noqa: F811
    settings.save(dict(claude_budget_usd=10.0))
    fake = FakeAnthropic(
        count=300,
        reply=_tool_reply(text="", tool_calls=[("tc_1", "inspect", {"region": "r1"})]),
    )
    m = SimpleNamespace(
        key="claude-haiku-5-5-api",
        options=dict(model="claude-haiku-5-5", price=dict(input=0.10, output=0.50)),
    )
    handle = claude.load(m, ".", client=fake)
    params = dict(
        messages=[
            {"role": "system", "content": "Pick clean vectors."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this crop"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw=="}},
                ],
            },
            {
                "role": "assistant",
                "content": "Checking",
                "tool_calls": [
                    {"id": "old_1", "type": "function", "function": {"name": "inspect", "arguments": '{"id": 1}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "old_1", "content": "crop ok"},
            {"role": "tool", "tool_call_id": "old_2", "content": "second result"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "inspect",
                    "description": "Inspect region",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
        max_tokens=256,
    )

    out = claude.run(handle, params)
    assert out["resolved_model"] == "claude-haiku-5-5-20261101"
    assert out["tool_calls"] == [{"id": "tc_1", "name": "inspect", "arguments": {"region": "r1"}}]
    assert out["cache_read"] == 200
    assert out["cache_write"] == 100
    assert out["usage"]["tokens_in"] == 600

    # Consecutive tool messages were grouped into one Anthropic user message; base64 was redacted in ledger log.
    sent = fake.messages.created[-1]
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert len(sent["messages"][-1]["content"]) == 2
    assert sent["messages"][-1]["content"][0]["type"] == "tool_result"
    # A rolling breakpoint on the last block of the history, and only there (system + tools + this = 3 of the 4 allowed).
    assert sent["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in sent["messages"][-1]["content"][0]
    assert sum("cache_control" in b for m in sent["messages"][:-1] for b in m["content"]) == 0

    # Same params work identically through batch_request / batch_answer (half price).
    _body, worst, log = claude.batch_request(handle, params)
    assert worst > 0
    assert log["tool_count"] == 1
    assert log["messages"][1]["content"][1]["image_url"]["url"] == "[image]"
    ticket = spend.reserve("claude", worst)
    batched = claude.batch_answer(
        handle,
        log,
        SimpleNamespace(type="succeeded", message=_tool_reply(text="done", stop="end_turn")),
        ticket,
        "msgbatch_99",
        1.2,
    )
    assert batched["batch"] == "msgbatch_99"
    assert batched["batch_id"] == "msgbatch_99"
    assert batched["text"] == "done"

    # tool_choice="none" translates explicitly to Anthropic {"type": "none"} for both direct and batched calls.
    body_none, _w2, _l2 = claude.batch_request(handle, dict(params, tool_choice="none"))
    assert body_none["tool_choice"] == {"type": "none"}

    # Only runtimes that return tool calls hold the chat role in models.toml (claude-api, and NIM through its OpenAI-style tools).
    reg_default = Registry.load()
    chat_models = [m for m in reg_default.models.values() if "chat" in m.roles]
    assert chat_models and all(
        m.runtime
        in (
            "claude-api",
            "gemini-api",
            "nvidia-nim",
            "meta-api",
            "subq-api",
            "openrouter-api",
            "groq-api",
            "anyapi-api",
            "vercel-api",
            "opencode-api",
            "cloudflare-api",
            "llama-server",
        )
        for m in chat_models
    )

    with pytest.raises(RunError, match="non-empty list"):
        cloud.parse({"messages": []})
    with pytest.raises(RunError, match="only base64 data:"):
        claude.run(
            handle,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
                    }
                ]
            },
        )


def test_openai_compatible_chat_completions_endpoint(ledger, tmp_path, monkeypatch):  # noqa: F811
    seen: list[dict] = []

    class FakeChatRuntime:
        def load(self, model, models_dir):
            return {"model": model.key}

        def run(self, handle, params):
            first = params["messages"][0]["content"]
            seen.append(params)
            if first == "overflow":
                raise RunError("prompt is too long: maximum context length exceeded")
            if first == "boom":
                raise RunError("provider exploded")
            if first == "plain":  # a text answer ending as Claude says it: `end_turn`
                return {"text": "fine", "tokens_in": 7, "tokens_out": 2, "finish": "end_turn", "resolved_model": "m"}
            return {
                "text": "ok",
                "tool_calls": [{"id": "c1", "name": "Complete", "arguments": {"status": "done"}}],
                "resolved_model": "claude-haiku-5-5-20261101",
                "tokens_in": 120,
                "tokens_out": 15,
                "cache_read": 80,
                "cache_write": 40,
                "cost_usd": 0.001,
                "finish": "tool_use",
            }

        def unload(self, handle):
            return None

    reg = Registry(
        roles={"chat": Role(key="chat", model="fake-chat", description="chat")},
        models={
            "fake-chat": Model(
                key="fake-chat",
                runtime="fake",
                name="Fake Chat",
                vram_gb=0.0,
                roles=["chat"],
            ),
            "fake-text": Model(key="fake-text", runtime="fake", name="Fake Text", vram_gb=0.0, roles=["text"]),
        },
    )
    fake_rt = FakeChatRuntime()
    sched = Scheduler(ledger, reg, str(tmp_path), get_runtime=lambda _name: fake_rt)
    client = TestClient(create_app(sched))

    def step_worker(n: int) -> threading.Thread:
        def go():
            end = time.monotonic() + 10
            done = 0
            while done < n and time.monotonic() < end:
                time.sleep(0.01)
                if sched.step() is not None:
                    done += 1

        t = threading.Thread(target=go)
        t.start()
        return t

    monkeypatch.setattr("stratamodels.server.app.KEEPALIVE_S", 0.01)
    t = step_worker(10)
    try:
        # A bulk-priority stream is answered at once and held with comments; the result, or the failure, follows.
        for content, ending in (("plain", "data: [DONE]"), ("boom", "provider exploded")):
            held = client.post(
                "/v1/chat/completions",
                headers={"X-Strata-Priority": "low"},
                json={"messages": [{"role": "user", "content": content}], "stream": True},
            )
            assert held.status_code == 200  # even for a failure: the stream had started
            assert ending in held.text
            assert ('"error"' in held.text) == (content == "boom")
        r = client.post(
            "/v1/chat/completions",
            headers={"X-Strata-App": "strata-agent"},
            json={
                "model": "fake-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "Complete", "parameters": {}}}],
                "tool_choice": "auto",
                "max_tokens": 128,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "claude-haiku-5-5-20261101"
        assert body["strata"].pop("run_s") >= 0  # the model's own time
        assert body["strata"] == {"model": "fake-chat", "group": None, "tried": []}  # the registry model that served it
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Complete"
        assert body["usage"]["cache_read_input_tokens"] == 80
        assert body["usage"]["cost_usd"] == 0.001
        assert body["usage"]["list_cost_usd"] == 0.001  # a runtime that gives no list price: what was charged

        plain = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "plain"}]})
        assert plain.json()["choices"][0]["finish_reason"] == "stop"  # OpenAI's word, not Claude's `end_turn`

        streamed = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "plain"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert streamed.headers["content-type"].startswith("text/event-stream")
        events = [e[len("data: ") :] for e in streamed.text.split("\n\n") if e.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        assert chunks[0]["object"] == "chat.completion.chunk"
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": "fine"}
        assert [c["choices"][0]["finish_reason"] for c in chunks[:2]] == [None, "stop"]
        assert chunks[2]["choices"] == [] and chunks[2]["usage"]["prompt_tokens"] == 7

        streamed_tools = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}
        )
        first = json.loads(streamed_tools.text.split("\n\n")[0][len("data: ") :])
        call = first["choices"][0]["delta"]["tool_calls"][0]
        assert (call["index"], call["function"]["name"]) == (0, "Complete")
        assert "usage" not in streamed_tools.text  # asked for no usage chunk

        # What the caller sets reaches the job: either token field, the thinking level, the temperature; an unset limit is 8192, not 2048.
        client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "plain"}],
                "max_completion_tokens": 32000,
                "reasoning_effort": "low",
                "temperature": 0.3,
            },
        )
        assert (seen[-1]["max_tokens"], seen[-1]["effort"], seen[-1]["temperature"]) == (32000, "low", 0.3)
        client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "plain"}]})
        assert seen[-1]["max_tokens"] == 8192
        assert "effort" not in seen[-1]
        bad = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "plain"}], "reasoning_effort": "max"}
        )
        assert bad.status_code == 400
        assert "reasoning_effort" in bad.json()["detail"]
        jobs_before = len(seen)
        notime = client.post(
            "/v1/chat/completions",
            headers={"X-Strata-Timeout": "abc"},
            json={"messages": [{"role": "user", "content": "plain"}]},
        )
        assert notime.status_code == 400  # refused before a job is queued
        assert len(seen) == jobs_before
        # A lower priority is how a caller asks for the batch API (header or field); a word that is no priority is an error.
        assert (
            client.post(
                "/v1/chat/completions",
                headers={"X-Strata-Priority": "sideways"},
                json={"messages": [{"role": "user", "content": "plain"}]},
            ).status_code
            == 400
        )

        ov = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "overflow"}]})
        assert ov.status_code == 400
        assert "too long" in ov.json()["detail"]

        fail = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "boom"}]})
        assert fail.status_code == 422

        # A model that is unknown or has no chat role is an error naming the choices, never a quiet fallback.
        for name, why in (("fake-text", "does not have the chat role"), ("no-such-model", "is not in the registry")):
            bad = client.post(
                "/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "hi"}]}
            )
            assert bad.status_code == 400
            assert why in bad.json()["detail"]
            assert "chat models:" in bad.json()["detail"]

        # A size group is passed on to the scheduler, not refused as an unknown model: this service has no groups set up, so the
        # scheduler's own refusal comes back (a service with them runs the job on the group's first chat model).
        grp = client.post(
            "/v1/chat/completions", json={"model": "small", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert grp.status_code == 400
        assert "not set up" in grp.json()["detail"]
        pref = client.post(  # a group with a preferred model reaches the scheduler the same way (not "not in the registry")
            "/v1/chat/completions", json={"model": "small:fake-chat", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert pref.status_code == 400
        assert "not set up" in pref.json()["detail"]
        unlike = client.post(  # and so does a group with a model to avoid
            "/v1/chat/completions", json={"model": "small:-fake-chat", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert unlike.status_code == 400
        assert "not set up" in unlike.json()["detail"]
    finally:
        t.join(timeout=5)


@pytest.mark.parametrize(
    ("raw", "calls", "want"),
    [
        ("end_turn", False, "stop"),
        ("STOP", False, "stop"),
        ("max_tokens", False, "length"),
        ("MAX_TOKENS", False, "length"),
        ("tool_use", False, "tool_calls"),
        ("end_turn", True, "tool_calls"),  # a call the model made wins whatever the provider called the ending
        ("refusal", False, "content_filter"),
        ("SAFETY", False, "content_filter"),
        (None, False, "stop"),
        ("something_new", False, "stop"),
    ],
)
def test_chat_finish_reason_is_openais(raw, calls, want):
    from stratamodels.server.app import chat_finish_reason

    assert chat_finish_reason(raw, calls) == want


def test_a_chat_jobs_temperature_and_effort_reach_the_vendor_request():
    from stratamodels.runtimes import gemini

    job = cloud.parse({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.4, "effort": "low"})
    assert job["temperature"] == 0.4
    gc = gemini.body(job)["generationConfig"]
    assert gc["temperature"] == 0.4
    assert gc["thinkingConfig"] == {"thinkingLevel": "low"}
    handle = {"model": "m", "effort": None}
    req, oc, _log = claude._request(handle, dict(job, effort=None))
    assert (
        "temperature" not in req
    )  # the Anthropic SDK has no such argument (messages.create, count_tokens): Claude answers at its own
    assert oc == {}
    assert claude._request(handle, job)[1]["effort"] == "low"
    # A prompt job keeps ignoring it, as the cloud runtimes always did (a preset's llama temperature must not reach Claude).
    assert cloud.parse({"prompt": "hi", "temperature": 0.2})["temperature"] is None
    with pytest.raises(RunError, match="between 0 and 2"):
        cloud.parse({"messages": [{"role": "user", "content": "hi"}], "temperature": 3})
