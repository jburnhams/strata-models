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
        m.runtime in ("claude-api", "gemini-api", "nvidia-nim", "llama-server") for m in chat_models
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
    class FakeChatRuntime:
        def load(self, model, models_dir):
            return {"model": model.key}

        def run(self, handle, params):
            first = params["messages"][0]["content"]
            self.params = params
            if first in ("end_turn", "max_tokens", "refusal", "STOPPED"):  # a plain answer that ended this way
                return {"text": "hello", "finish": first, "tokens_in": 3, "tokens_out": 2}
            if first == "overflow":
                raise RunError("prompt is too long: maximum context length exceeded")
            if first == "boom":
                raise RunError("provider exploded")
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
    monkeypatch.setattr("stratamodels.server.app.KEEPALIVE_S", 0.01)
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

    t = step_worker(14)
    try:
        # reasoning_effort reaches the job as the runtime's effort word
        client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "end_turn"}], "reasoning_effort": "xhigh"},
        )
        assert fake_rt.params["effort"] == "high"
        for bad_body, bad_headers in (({"reasoning_effort": "lots"}, {}), ({}, {"X-Strata-Priority": "soon"})):
            refused = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], **bad_body},
                headers=bad_headers,
            )
            assert refused.status_code == 400

        # Low priority streams: queued in bulk, then the same chunks; a failure is an `error` event inside the stream.
        for content, last in (("end_turn", "hello"), ("boom", "provider exploded")):
            held = client.post(
                "/v1/chat/completions",
                headers={"X-Strata-Priority": "low"},
                json={"messages": [{"role": "user", "content": content}], "stream": True},
            )
            assert held.status_code == 200
            events = [line for line in held.text.split("\n\n") if line.startswith("data: {")]
            assert last in events[0]
            assert ('"error"' in events[0]) == (content == "boom")
        low = client.post(
            "/v1/chat/completions",
            headers={"X-Strata-Priority": "low"},
            json={"messages": [{"role": "user", "content": "end_turn"}]},
        )
        assert low.json()["choices"][0]["message"]["content"] == "hello"

        # The vendor's reason becomes OpenAI's word; one with no equivalent passes through.
        for reason, word in (
            ("end_turn", "stop"),
            ("max_tokens", "length"),
            ("refusal", "content_filter"),
            ("STOPPED", "STOPPED"),
        ):
            plain = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": reason}], "max_completion_tokens": 64},
            )
            assert plain.json()["choices"][0]["finish_reason"] == word
            assert fake_rt.params["max_tokens"] == 64

        # stream: the same answer as server-sent events, tool calls indexed, usage only when asked for.
        for include_usage in (True, False):
            sr = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": include_usage},
                },
            )
            assert sr.headers["content-type"].startswith("text/event-stream")
            lines = [line.removeprefix("data: ") for line in sr.text.split("\n\n") if line]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(line) for line in lines[:-1]]
            assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
            delta = chunks[0]["choices"][0]["delta"]
            assert (delta["role"], delta["content"], delta["tool_calls"][0]["index"]) == ("assistant", "ok", 0)
            assert chunks[1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
            if include_usage:
                assert chunks[2]["choices"] == []
                assert (chunks[2]["usage"]["total_tokens"], chunks[2]["usage"]["cost_usd"]) == (135, 0.001)
            else:
                assert len(chunks) == 2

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
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Complete"
        assert body["usage"]["cache_read_input_tokens"] == 80
        assert body["usage"]["cost_usd"] == 0.001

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
    finally:
        t.join(timeout=5)


def test_a_chat_turn_with_no_limit_gets_the_larger_default():
    chat = {"messages": [{"role": "user", "content": "hi"}]}
    assert cloud.parse(chat, cloud.CHAT_MAX_TOKENS)["max_tokens"] == cloud.CHAT_MAX_TOKENS
    assert cloud.parse({**chat, "max_tokens": 50}, cloud.CHAT_MAX_TOKENS)["max_tokens"] == 50
    assert cloud.parse({"prompt": "hi"}, cloud.CHAT_MAX_TOKENS)["max_tokens"] == 2048
